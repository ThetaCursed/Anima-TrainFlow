"""Anima Trainflow Compare - separate app, does not modify TrainFlow."""
import csv, html, itertools, json, os, random, re, shutil, subprocess, sys, threading, uuid
from datetime import datetime
from pathlib import Path
import gradio as gr

_here = Path(__file__).resolve().parent
# Bundled under compare/ in the TrainFlow repo, or placed in the root.
ROOT = _here.parent if (_here.parent / "training").is_dir() else _here
OUTPUT = ROOT / "training" / "output"
COMPARE = ROOT / "compare"
SETTINGS = ROOT / "training" / "settings.json"
CONFIG_TXT = ROOT / "compare_settings.txt"       # tab-separated, one setting per line
RESULTS = COMPARE / "results.jsonl"
PROGRESS_FILE = COMPARE / "generation_progress.txt"
# Current candidate definition (2026-12-19): norm30-95 in 5% steps + final
# (15 candidates) generated; judging is two-phase (coarse all-pairs, then
# the winner's +-5/+-10 neighbourhood). d-plateau is NOT a candidate and
# its image is not generated; its position is only logged in summary.jsonl
# against the top 4. EMA is not a candidate either. Images left over from
# an older candidate definition (d_plateau, norm25/50/75, ema_s020, ...)
# must never enter judging, or pairs mix two different definitions.
CANDIDATE_LABELS = tuple(f"norm{p}" for p in range(30, 100, 5)) + ("final", "top4ema")
COARSE_LABELS = ("norm40", "norm55", "norm70", "norm85", "final")

def load_settings():
    try: return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception: return {}

def projects():
    if not OUTPUT.exists(): return []
    return sorted(p.name for p in OUTPUT.iterdir() if p.is_dir())

def project_choices():
    """(label, value) pairs; projects without checkpoints are marked."""
    out = []
    for name in projects():
        has_ckpt = any((OUTPUT / name).glob("*.safetensors"))
        out.append((name if has_ckpt else f"{name} (no checkpoints)", name))
    return out

def blind_choices():
    """Projects that actually have comparison images (compare/<Project>),
    for the Blind Test tab. Generate lists training/output instead."""
    if not COMPARE.exists(): return []
    out = []
    for p in sorted(COMPARE.iterdir()):
        if p.is_dir() and any(p.glob("*/*.png")):
            out.append(p.name)
    return out

def parse_log(proj):
    """Return list of (step, d, max_norm) from train.log progress lines."""
    log = OUTPUT / proj / "train.log"
    rows = {}
    if log.exists():
        text = log.read_text(encoding="utf-8", errors="ignore")
        # train.log is appended across runs; use only the last run so a
        # retrained project does not mix metrics from the previous run.
        text = text.rsplit("===== run", 1)[-1]
        for m in re.finditer(r"(\d+)/(\d+) \[.*?d=([\d.eE+-]+).*?max_norm=([\d.]+)",
                             text):
            rows[int(m.group(1))] = (float(m.group(3)), float(m.group(4)))
    return sorted((s, d, n) for s, (d, n) in rows.items())

def checkpoints(proj):
    out = {}
    for f in (OUTPUT / proj).glob("*.safetensors"):
        m = re.search(r"-step0*(\d+)$", f.stem)
        if m: out[int(m.group(1))] = f
    return out

def extract_candidates(proj):
    """15 candidates: norm30-95 in 5% steps, final."""
    ck = checkpoints(proj); rows = parse_log(proj)
    cands = []
    if rows and ck:
        nref = rows[-1][2]  # final max_norm
        def nearest(step): return min(ck, key=lambda s: abs(s - step))
        points = [
            (f"norm{pct}", next((s for s, _, n in rows if n >= nref * pct / 100), rows[-1][0]))
            for pct in range(30, 100, 5)]
        for label, step in points:
            s = nearest(step); cands.append((label, ck[s], s))
        # The bare <Project>.safetensors is the true final checkpoint; the
        # highest -stepNNNN checkpoint can be earlier when save_steps does
        # not divide the total steps.
        ema_file = OUTPUT / proj / f"{proj}_top4ema.safetensors"
        if ema_file.exists():
            cands.append(("top4ema", ema_file, None))
        bare = OUTPUT / proj / f"{proj}.safetensors"
        if bare.exists():
            cands.append(("final", bare, rows[-1][0]))
        else:
            final_step = max(ck); cands.append(("final", ck[final_step], final_step))
    # dedupe same file keeping first label
    seen, uniq = set(), []
    for c in cands:
        if c[1] not in seen: seen.add(c[1]); uniq.append(c)
    return uniq

def read_config():
    """Tab-separated: prompt [negative width height steps cfg seed]"""
    s = load_settings(); rows = []
    if not CONFIG_TXT.exists(): return rows
    for line in CONFIG_TXT.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"): continue
        c = line.split("\t")
        # TrainFlow settings.json keys: neg_prompt / width / height /
        # sample_steps_gen / sample_cfg / sample_seed.
        def _int(i, key, default):
            v = c[i].strip() if len(c) > i else ""
            return int(float(v)) if v else int(float(s.get(key, default)))
        def _float(i, key, default):
            v = c[i].strip() if len(c) > i else ""
            return float(v) if v else float(s.get(key, default))
        rows.append({
            "prompt": c[0],
            "negative": c[1] if len(c) > 1 and c[1].strip() else s.get("neg_prompt", ""),
            "width": _int(2, "width", 1024),
            "height": _int(3, "height", 1024),
            "steps": _int(4, "sample_steps_gen", 30),
            "cfg": _float(5, "sample_cfg", 4.0),
            "seed": _int(6, "sample_seed", 42),
        })
    return rows

def _generate(selected):
    s = load_settings(); cfgs = read_config()
    if not cfgs: yield "compare_settings.txt is empty"; return
    if not selected: yield "No project selected"; return
    missing = [k for k in ("dit_path", "vae_path", "qwen_path")
               if not s.get(k) or not Path(s[k]).exists()]
    infer = ROOT / "training/sd-scripts/anima_minimal_inference.py"
    if missing or not infer.exists():
        yield ("Cannot generate: check TrainFlow settings.json "
               f"(missing/unreadable: {', '.join(missing) or 'anima_minimal_inference.py'})")
        return
    COMPARE.mkdir(exist_ok=True)
    (COMPARE / "compare_settings_used.txt").write_text(
        CONFIG_TXT.read_text(encoding="utf-8"), encoding="utf-8")
    total = done = 0
    plan = []
    for proj in selected:
        cands = extract_candidates(proj)
        desc = ", ".join(f"{label}@{step}" if step is not None else label
                         for label, _, step in cands)
        expected = 15 + (1 if any(l == "top4ema" for l, _, _ in cands) else 0)
        warn = "" if len(cands) == expected else \
            f"  WARNING: {len(cands)} candidates (expected {expected}; merged duplicates or unreadable train.log)"
        yield f"{proj}: candidates = {desc}{warn}"
        obsolete = sorted({p.name for d in (COMPARE / proj).glob("*")
                           if d.is_dir() for p in d.glob("*.png")
                           if p.stem not in CANDIDATE_LABELS})
        if obsolete:
            yield (f"{proj}: ignoring {len(obsolete)} image(s) from an older "
                   f"candidate definition in judging: {', '.join(obsolete)} "
                   f"(not deleted)")
        for i, cfg in enumerate(cfgs, 1):
            for label, lora, step in cands:
                plan.append((proj, i, cfg, label, lora, step))
    total = len(plan)
    # Batch per candidate (LoRA): model loaded once per LoRA, settings in
    # one --from_file run. Verified identical output to single mode.
    from collections import OrderedDict
    groups = OrderedDict()
    for item in plan:
        groups.setdefault((item[0], item[3], str(item[4])), []).append(item)
    for (proj, label, lora), items in groups.items():
        todo = []
        for proj_, i, cfg, label_, lora_, step in items:
            out_dir = COMPARE / proj / f"{i:03d}"; out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / f"{label}.png"
            if dest.exists():
                done += 1; yield f"{done}/{total} skip {proj} {i:03d} {label}"
            else:
                todo.append((i, cfg, dest))
        if not todo: continue
        tmp_dir = COMPARE / proj / ".gen_tmp"; tmp_dir.mkdir(parents=True, exist_ok=True)
        for old in tmp_dir.glob("*.png"): old.unlink()
        lines = []
        for i, cfg, dest in todo:
            lines.append(f"{cfg['prompt']} --n {cfg['negative']} --w {cfg['width']} "
                         f"--h {cfg['height']} --s {cfg['steps']} --g {cfg['cfg']} "
                         f"--d {cfg['seed']}")
        prompts_file = tmp_dir / "prompts.txt"
        prompts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [sys.executable, str(infer),
               "--dit", s.get("dit_path", ""), "--vae", s.get("vae_path", ""),
               "--text_encoder", s.get("qwen_path", ""),
               "--lora_weight", lora, "--lora_multiplier", "1.0",
               "--flow_shift", "3.0", "--attn_mode", "sdpa",
               "--qwen_image_vae_2d", "--from_file", str(prompts_file),
               "--save_path", str(tmp_dir)]
        env = dict(os.environ); env.pop("PYTHONSAFEPATH", None)
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        new = sorted(tmp_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
        for (i, cfg, dest), src in zip(todo, new):
            src.rename(dest)
        for i, cfg, dest in todo:
            done += 1
            yield f"{done}/{total} {proj} {i:03d} {label} {'OK' if dest.exists() else 'FAIL: ' + r.stderr[-300:]}"
    yield f"Generation complete {total}枚"

# One generation at a time, across tabs and devices (PC + phone via
# remote access): a second Start while one is running must not load a
# second model on the same GPU or fight over the same output files.
_generation_lock = threading.Lock()
_ALREADY_RUNNING = ("Generation already running; not starting a second one. "
                    "Progress is shown above and survives a browser reload.")

def generate(selected):
    """Locked entry point (e.g. top4-EMA image generation)."""
    if not _generation_lock.acquire(blocking=False):
        yield _ALREADY_RUNNING
        return
    try:
        yield from _generate(selected)
    finally:
        _generation_lock.release()

_progress_lines = []
def _write_progress():
    try:
        COMPARE.mkdir(exist_ok=True)
        tmp = PROGRESS_FILE.with_suffix(".tmp")
        tmp.write_text("\n".join(_progress_lines), encoding="utf-8")
        tmp.replace(PROGRESS_FILE)  # atomic: polling never sees a partial file
    except Exception:
        pass

def generate_with_progress(selected):
    """Persist progress to a file so a browser reload can pick it up
    again via the polling timer; the last lines are kept, not just the
    current one. A second Start while running keeps the running
    progress instead of resetting it."""
    global _progress_lines
    if not _generation_lock.acquire(blocking=False):
        yield (read_progress() + "\n" + _ALREADY_RUNNING).strip()
        return
    try:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _progress_lines = [f"[{stamp}] generation started"]
        _write_progress()
        yield "\n".join(_progress_lines)
        for line in _generate(selected):
            _progress_lines = _progress_lines + [line]
            if len(_progress_lines) > 50:  # keep the start-time header
                _progress_lines = [_progress_lines[0]] + _progress_lines[-49:]
            _write_progress()
            yield "\n".join(_progress_lines)
    finally:
        _generation_lock.release()

def read_progress():
    try:
        return PROGRESS_FILE.read_text(encoding="utf-8")
    except Exception:
        return ""

def judged_keys():
    keys = set()
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line); keys.add((r["project"], r["setting"], r["a"], r["b"]))
            except Exception: pass
    return keys

def _pct(label):
    if label == "final": return 100
    if label == "top4ema": return 101  # sorts after final; not a norm point
    return int(label[4:])

def build_pairs(proj, phase3_only=False):
    """Return (phase, pairs): phase 1 = coarse all-pairs still unjudged,
    phase 2 = winner neighbourhood, phase 0 = nothing left to judge."""
    done = judged_keys(); base = COMPARE / proj
    if not base.exists(): return 0, []
    settings = []
    for setting_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        imgs = {p.stem: p for p in setting_dir.glob("*.png") if p.stem in CANDIDATE_LABELS}
        if imgs: settings.append((setting_dir.name, imgs))
    def unjudged(setting, a, b):
        return (proj, setting, a, b) not in done and (proj, setting, b, a) not in done
    # Phase 1: coarse all-pairs
    pairs = []
    for setting, imgs in settings:
        coarse = [imgs[l] for l in COARSE_LABELS if l in imgs]
        for a, b in itertools.combinations(coarse, 2):
            if unjudged(setting, a.stem, b.stem): pairs.append((setting, a, b))
    if pairs:
        if phase3_only: return 0, []  # phase 1 not finished yet
        random.shuffle(pairs)
        return 1, [(s, a, b) if random.random() < 0.5 else (s, b, a) for s, a, b in pairs]
    # Phase 2: winner neighbourhood (+-5, +-10)
    wins = {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("project") != proj: continue
            # top4ema (phase 3) must not become the phase-2/3 "winner":
            # its opponent is the phase-1/2 winner, decided without it.
            if "top4ema" in (r["a"], r["b"]): continue
            if r["result"] == "A": wins[r["a"]] = wins.get(r["a"], 0) + 1
            elif r["result"] == "B": wins[r["b"]] = wins.get(r["b"], 0) + 1
            else:
                wins[r["a"]] = wins.get(r["a"], 0) + 0.5
                wins[r["b"]] = wins.get(r["b"], 0) + 0.5
    if not wins: return 0, []
    winner = max(wins, key=wins.get); wp = _pct(winner)
    pairs = []
    for setting, imgs in settings:
        for delta in (-10, -5, 5, 10):
            pct = wp + delta
            if pct < 30 or pct > 100: continue
            label = "final" if pct == 100 else f"norm{pct}"
            if winner in imgs and label in imgs and unjudged(setting, winner, label):
                pairs.append((setting, imgs[winner], imgs[label]))
    if pairs:
        if phase3_only: return 0, []  # phase 2 not finished yet
        random.shuffle(pairs)
        return 2, [(s, a, b) if random.random() < 0.5 else (s, b, a) for s, a, b in pairs]
    # Phase 3: top4ema vs winner / final (only if top4ema images exist)
    pairs = []
    for setting, imgs in settings:
        if "top4ema" not in imgs: continue
        for other in {winner, "final"}:
            if other != "top4ema" and other in imgs and unjudged(setting, "top4ema", other):
                pairs.append((setting, imgs["top4ema"], imgs[other]))
    if not pairs: return 0, []
    random.shuffle(pairs)
    return 3, [(s, a, b) if random.random() < 0.5 else (s, b, a) for s, a, b in pairs]

def tally(proj):
    """(wins, matches) per label from results.jsonl for one project."""
    wins, matches = {}, {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("project") != proj: continue
            for label in (r["a"], r["b"]):
                matches[label] = matches.get(label, 0) + 1
            if r["result"] == "A": wins[r["a"]] = wins.get(r["a"], 0) + 1
            elif r["result"] == "B": wins[r["b"]] = wins.get(r["b"], 0) + 1
            else:
                wins[r["a"]] = wins.get(r["a"], 0) + 0.5
                wins[r["b"]] = wins.get(r["b"], 0) + 0.5
    return wins, matches

STATE = {"proj": None, "pairs": [], "idx": 0, "total": 0, "phase3_only": False}

def start_test(proj, phase3_only=False):
    phase, pairs = build_pairs(proj, phase3_only=phase3_only)
    if phase == 3 and not phase3_only:
        phase, pairs = 0, []  # Start / Resume is phase 1+2 only
    STATE.update(proj=proj, pairs=pairs, idx=0, phase=phase,
                 summary_done=False, phase3_only=phase3_only)
    STATE["total"] = len(pairs)
    return show_pair()

def _blind_copy(src, tmp):
    dest = tmp / f"{uuid.uuid4().hex}.png"
    shutil.copyfile(src, dest)
    return str(dest)


def make_top4_ema(proj, top4):
    """Weighted-average top-4 checkpoints (weights = win rates, so a
    phase-2 neighbour judged 3 times is not drowned by coarse candidates
    judged 12+ times). Only when their steps are close (within 20% of
    total steps); otherwise averaging distant checkpoints just blurs."""
    cand = {label: (path, step) for label, path, step in extract_candidates(proj)}
    items = [(label, weight, cand[label][0], cand[label][1])
             for label, weight in top4 if label in cand and cand[label][1] is not None]
    if len(items) < 2: return None, None
    rows = parse_log(proj); total = rows[-1][0] if rows else max(i[3] for i in items)
    # Winner-neighbourhood: top-4 by win rate mixes distant coarse
    # candidates and always failed the spread gate (9/9 skipped).
    # Keep only candidates within +-10% of total steps around the winner.
    winner_step = items[0][3]
    items = [i for i in items if abs(i[3] - winner_step) <= total * 0.1]
    if len(items) < 1: return None, None
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
    except Exception as e:
        return f"failed (safetensors unavailable: {e})", None
    # Expand material to neighbouring checkpoints (+-1 save interval).
    # Decay adapts to peak sharpness: concentrated win rates (sharp peak)
    # decay neighbours strongly; even win rates (flat peak) take them in.
    weights = [w for _, w, _, _ in items]
    concentration = max(weights) / (sum(weights) / len(weights)) if weights else 1.0
    decay = max(0.2, min(0.8, 1.3 - 0.5 * concentration))
    all_ck = checkpoints(proj); ck_steps = sorted(all_ck)
    # step -> [weight, path]. Keep each candidate's own path: the bare
    # final checkpoint's step need not be a -stepNNNN checkpoint (when
    # the save interval does not divide the total steps), and rebuilding
    # the material from checkpoints() alone would silently drop it --
    # possibly the winner -- from the average.
    expanded = {}
    def add(step, weight, path):
        entry = expanded.setdefault(step, [0.0, path])
        entry[0] += weight
    for label, weight, path, step in items:
        add(step, weight, path)
        # Nearest checkpoint on each side, within ~1.5 save intervals
        # (adjacent checkpoints of a candidate that is one itself).
        diffs = [b - a for a, b in zip(ck_steps, ck_steps[1:])]
        interval = sorted(diffs)[len(diffs) // 2] if diffs else None
        below = [s for s in ck_steps if s < step]
        above = [s for s in ck_steps if s > step]
        for ns in (below[-1:] + above[:1]):
            if interval is None or abs(ns - step) <= interval * 1.5:
                add(ns, weight * decay, all_ck[ns])
    items = [(f"step{step}", w, path, step)
             for step, (w, path) in sorted(expanded.items())]
    weight_sum = sum(w for _, w, _, _ in items) or 1.0
    detail = {"decay": round(decay, 3),
              "concentration": round(concentration, 3),
              "material": [{"step": step, "weight": round(w / weight_sum, 4)}
                           for _, w, _, step in items]}
    acc, dtypes, metadata = None, {}, None
    for label, weight, path, step in items:
        sd = load_file(str(path)); w = weight / weight_sum
        if acc is None:
            with safe_open(str(path), framework="pt") as f:
                metadata = f.metadata()
            dtypes = {k: v.dtype for k, v in sd.items()}
            acc = {k: v.float() * w for k, v in sd.items()}
        else:
            for k in acc: acc[k] += sd[k].float() * w
    out = OUTPUT / proj / f"{proj}_top4ema.safetensors"
    # Cast back to each tensor's original dtype (not forced bf16) and keep
    # the source metadata, so the averaged LoRA matches the originals.
    save_file({k: v.to(dtypes[k]) for k, v in acc.items()}, str(out),
              metadata=metadata)
    return str(out), detail

def write_summary(proj):
    """Log top-4 candidates vs d-plateau position for later analysis.
    Ranked by win rate (wins/matches), not raw wins: phase-2 neighbours
    are judged far fewer times than coarse candidates, so raw wins would
    fill the top 4 with distant coarse checkpoints and the step-spread
    gate would then almost always skip the top4 EMA."""
    wins, matches = tally(proj)
    n_judged = sum(matches.values()) // 2
    if not n_judged: return None
    summary_file = COMPARE / "summary.jsonl"
    if summary_file.exists():
        for line in summary_file.read_text(encoding="utf-8").splitlines():
            try: old = json.loads(line)
            except Exception: continue
            if old.get("project") == proj and old.get("judgments") == n_judged:
                return old  # already recorded for this judgment count
    ranked = sorted(matches, key=lambda l: (-(wins.get(l, 0) / matches[l]),
                                            -wins.get(l, 0)))
    top4 = [(l, wins.get(l, 0) / matches[l]) for l in ranked[:4]]
    rows = parse_log(proj); plateau_info = None
    if rows:
        dmax = max(d for _, d, _ in rows); nref = rows[-1][2]
        step, d, n = next((r for r in rows if r[1] >= dmax * 0.98), rows[-1])
        plateau_info = {"step": step, "d": d, "norm_pct": round(n / nref * 100, 1) if nref else None}
    ema_result = None; ema_detail = None
    try: ema_result, ema_detail = make_top4_ema(proj, top4)
    except Exception as e: ema_result = f"failed: {e}"
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "project": proj,
           "judgments": n_judged,
           "top4": [{"label": l, "wins": wins.get(l, 0), "matches": matches[l],
                     "win_rate": round(rate, 3)} for l, rate in top4],
           "d_plateau": plateau_info, "top4_ema": ema_result,
           # What actually went into the average (decay, concentration,
           # per-checkpoint normalized weights), for later calibration.
           "top4_ema_detail": ema_detail}
    COMPARE.mkdir(exist_ok=True)
    with summary_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec

def _summary_record(proj):
    """Latest summary.jsonl record for one project, or None."""
    summary_file = COMPARE / "summary.jsonl"
    rec = None
    if summary_file.exists():
        for line in summary_file.read_text(encoding="utf-8").splitlines():
            try: old = json.loads(line)
            except Exception: continue
            if old.get("project") == proj: rec = old
    return rec

def result_html(proj):
    """Result screen for one project: winner, win-rate bars in norm order,
    head-to-head vs the winner, d-plateau position, and warnings.
    Returns (html, recommended_checkpoint_path)."""
    if not proj:
        return "<p>Select a project.</p>", ""
    wins, matches = tally(proj)
    n_judged = sum(matches.values()) // 2
    if not n_judged:
        return f"<p>{html.escape(proj)}: no judgments yet.</p>", ""
    # Per-setting same counts and head-to-head records.
    same_by_setting, total_by_setting, h2h = {}, {}, {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("project") != proj: continue
            total_by_setting[r["setting"]] = total_by_setting.get(r["setting"], 0) + 1
            if r["result"] == "same":
                same_by_setting[r["setting"]] = same_by_setting.get(r["setting"], 0) + 1
            elif r["result"] in ("A", "B"):
                w = r["a"] if r["result"] == "A" else r["b"]
                l = r["b"] if r["result"] == "A" else r["a"]
                h2h[(w, l)] = h2h.get((w, l), 0) + 1
    n_same = sum(same_by_setting.values())
    ranked = sorted(matches, key=lambda l: (-(wins.get(l, 0) / matches[l]),
                                            -wins.get(l, 0)))
    winner = ranked[0]
    cand = {label: (path, step) for label, path, step in extract_candidates(proj)}
    win_path, win_step = cand.get(winner, (None, None))
    rec = _summary_record(proj)
    plateau = (rec or {}).get("d_plateau")
    if plateau is None:
        rows = parse_log(proj)
        if rows:
            dmax = max(d for _, d, _ in rows); nref = rows[-1][2]
            step, d, n = next((r for r in rows if r[1] >= dmax * 0.98), rows[-1])
            plateau = {"step": step, "d": d,
                       "norm_pct": round(n / nref * 100, 1) if nref else None}
    complete = build_pairs(proj)[0] == 0
    esc = html.escape
    out = ['<div style="max-width:900px">']
    out.append(f"<h2>{esc(proj)} — {'Result' if complete else 'Result (partial)'}</h2>")
    out.append(f"<p>{n_judged} judgments / same {n_same} "
               f"({n_same / n_judged * 100:.0f}%)"
               + (f" / d-plateau norm{plateau['norm_pct']}% "
                  f"(step {plateau['step']})" if plateau else "") + "</p>")
    win_rate = wins.get(winner, 0) / matches[winner] * 100
    out.append(f"<p style='font-size:1.25em'>Winner: <b>{esc(winner)}</b>"
               + (f" (step {win_step})" if win_step is not None else "")
               + f" — win rate {win_rate:.1f}% "
                 f"({wins.get(winner, 0):g}/{matches[winner]})</p>")
    if win_path:
        out.append(f"<p>Recommended checkpoint: <code>{esc(win_path.name)}</code></p>")
    # Win-rate bars in norm order, so the peak position/shape is visible.
    # Phase-2 neighbours only faced the phase-1 winner (few matches), so
    # they are drawn lighter and read by head-to-head, not by rank.
    for label in sorted(matches, key=_pct):
        rate = wins.get(label, 0) / matches[label] * 100
        phase2 = label not in COARSE_LABELS
        color = "#9ca3af" if label == "final" else "#f97316"
        opacity = "0.45" if phase2 else "1"
        step = cand.get(label, (None, None))[1]
        out.append(
            "<div style='display:flex;align-items:center;gap:8px;margin:3px 0'>"
            f"<span style='width:64px;text-align:right'>{esc(label)}</span>"
            "<span style='flex:1;background:#e5e7eb;border-radius:4px;height:16px'>"
            f"<span style='display:block;width:{rate:.0f}%;height:100%;"
            f"background:{color};opacity:{opacity};border-radius:4px'></span></span>"
            f"<span style='width:170px'>{rate:.1f}% ({wins.get(label, 0):g}/"
            f"{matches[label]}){' P2' if phase2 else ''}"
            f"{f' step {step}' if step is not None else ''}</span></div>")
    if plateau and plateau.get("norm_pct") is not None:
        # d-plateau position on the norm30-100 axis under the bars.
        pos = max(0.0, min(100.0, (plateau["norm_pct"] - 30) / 70 * 100))
        out.append(
            "<div style='display:flex;gap:8px;margin:2px 0'>"
            "<span style='width:64px;text-align:right'>d-plateau</span>"
            "<span style='flex:1;position:relative;height:18px'>"
            f"<span style='position:absolute;left:{pos:.1f}%;color:#2563eb'>"
            f"▼ norm{plateau['norm_pct']}%</span></span>"
            "<span style='width:170px'></span></div>")
    # Head-to-head against the winner (decisive games only).
    rows_h2h = []
    for label in sorted(matches, key=_pct):
        if label == winner: continue
        w, l = h2h.get((winner, label), 0), h2h.get((label, winner), 0)
        if w or l:
            rows_h2h.append(f"{esc(label)}: {w}W-{l}L")
    if rows_h2h:
        out.append(f"<p>{esc(winner)} head-to-head: " + " / ".join(rows_h2h) + "</p>")
    out.append("<p style='color:#6b7280'>P2 = phase 2 (only faced the phase-1 "
               "winner, few matches); read by head-to-head, not by rank.</p>")
    # Warnings: settings that did not discriminate, top4-EMA outcome.
    for setting in sorted(total_by_setting):
        total = total_by_setting[setting]
        same = same_by_setting.get(setting, 0)
        if total and same / total >= 0.5:
            out.append(f"<p style='color:#dc2626'>Warning: setting {esc(setting)} "
                       f"was 'same' in {same}/{total} judgments — that setting "
                       f"may not show the LoRA difference.</p>")
    if rec is not None:
        out.append(f"<p>top4-EMA: {esc(str(rec.get('top4_ema')))}</p>")
    out.append("</div>")
    return "".join(out), str(win_path) if win_path else ""


def show_pair():
    if STATE["idx"] >= len(STATE["pairs"]):
        # Phase 1 exhausted -> move straight into phase 2 in the same
        # session; only when build_pairs has nothing left is judging
        # complete and the summary/top4-EMA written (once).
        phase, pairs = build_pairs(STATE["proj"],
                                   phase3_only=STATE.get("phase3_only", False)) \
            if STATE.get("proj") else (0, [])
        if phase == 3 and not STATE.get("phase3_only"):
            phase, pairs = 0, []  # never roll a Start session into phase 3
        if pairs:
            STATE.update(pairs=pairs, idx=0, phase=phase)
            STATE["total"] = len(pairs)
        else:
            wins, matches = tally(STATE["proj"]) if STATE.get("proj") else ({}, {})
            if not matches:
                return (None, None,
                        f"{STATE['proj']}: No comparison images yet — "
                        "generate them on the Generate tab first "
                        "(checkpoints must exist).", "", "")
            if (STATE.get("proj") and not STATE.get("summary_done")
                    and not STATE.get("phase3_only")):
                STATE["summary_done"] = True
                try: write_summary(STATE["proj"])
                except Exception: pass
            panel, path = result_html(STATE["proj"])
            return None, None, f"{STATE['proj']}: Judging complete", panel, path
    setting, a, b = STATE["pairs"][STATE["idx"]]
    # Serve opaque-named copies: the original filenames are candidate
    # labels (final.png, norm40.png, ...) and would leak through the
    # image URL, breaking the blind.
    tmp = COMPARE / ".blind_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    for old in tmp.glob("*.png"):
        try: old.unlink()
        except OSError: pass
    return (_blind_copy(a, tmp), _blind_copy(b, tmp),
            f"{STATE['proj']}  Phase {STATE.get('phase', 1)}  Setting {setting}  {STATE['idx']+1}/{STATE['total']}",
            "", "")

def judge(result):
    if STATE["idx"] < len(STATE["pairs"]):
        setting, a, b = STATE["pairs"][STATE["idx"]]
        rec = {"time": datetime.now().isoformat(timespec="seconds"),
               "project": STATE["proj"], "setting": setting,
               "a": a.stem, "b": b.stem, "result": result}
        COMPARE.mkdir(exist_ok=True)
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        export_csv()
        STATE["idx"] += 1
    return show_pair()

def export_csv():
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    with (COMPARE / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["time", "project", "setting", "a", "b", "result"])
        w.writeheader(); w.writerows(rows)


def config_rows():
    rows = []
    if CONFIG_TXT.exists():
        for line in CONFIG_TXT.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"): continue
            c = line.split("\t"); c += [""] * (7 - len(c))
            rows.append(c[:7])
    return rows or [["", "", "", "", "", "", ""]]

def save_config(table):
    lines = ["# prompt\tnegative\twidth\theight\tsteps\tcfg\tseed"]
    rows = table.values.tolist() if hasattr(table, "values") else table
    for r in rows:
        cells = ["" if v is None else str(v).strip() for v in r]
        for i in (2, 3, 4, 6):
            if i < len(cells) and re.fullmatch(r"\d+\.0+", cells[i]):
                cells[i] = cells[i].split(".")[0]
        if any(cells): lines.append("\t".join(cells))
    CONFIG_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return plan_summary([], config_rows()) + "  (saved)"

def plan_summary(selected, table):
    rows = table.values.tolist() if hasattr(table, "values") else (table or [])
    n_cfg = sum(1 for r in rows if any(str(v).strip() for v in r if v is not None))
    n_proj = len(selected or [])
    # 15 candidates generated; judging max 14/setting (phase 1: 10 coarse
    # pairs, phase 2: up to 4 winner-neighbour pairs; fewer if the winner
    # is final or duplicates merged).
    return (f"**{n_proj} project(s) x {n_cfg} setting(s) x 15 candidates "
            f"= {n_proj * n_cfg * 15} images**, max {n_cfg * 14} judgments/project "
            f"({n_proj * n_cfg * 14} total)")

CSS = ".blind-img img { width: 100% !important; height: 78vh !important; object-fit: contain !important; }"
HEAD = """<style>
@media (pointer: coarse) and (hover: none), (max-width: 1000px) {
  .gradio-container, .gradio-container .main, .gradio-container .wrap,
  .gradio-container .contain, .gradio-container .tabs, .gradio-container .tabitem,
  .gradio-container .column, .gradio-container .form {
    padding-left: 0 !important; padding-right: 0 !important;
    margin-left: 0 !important; margin-right: 0 !important;
    max-width: 100vw !important; width: 100% !important; }
  .gradio-container .block { padding: 2px !important; }
  .gradio-container .row { gap: 4px !important; }
  .blind-img img { height: 72vh !important; }
}
</style>"""
with gr.Blocks(title="Anima Trainflow Compare", fill_width=True) as ui:
    gr.Markdown("# Anima Trainflow Compare")
    with gr.Tab("Generate"):
        proj_check = gr.CheckboxGroup(choices=project_choices(), label="Project", show_select_all=True)
        refresh_btn = gr.Button("Refresh Projects")
        cfg_table = gr.Dataframe(
            headers=["prompt", "negative", "width", "height", "steps", "cfg", "seed"],
            value=config_rows(), interactive=True, label="Generation Settings (tab-separated file)",
            wrap=True)
        with gr.Row():
            save_cfg_btn = gr.Button("Save Settings")
            plan_text = gr.Markdown(plan_summary([], config_rows()))
        gen_btn = gr.Button("Start Generation", variant="primary")
        gen_log = gr.Textbox(label="Progress", lines=10, value=read_progress())
        progress_timer = gr.Timer(2)
        progress_timer.tick(read_progress, outputs=gen_log)
        save_cfg_btn.click(save_config, inputs=cfg_table, outputs=plan_text)
        proj_check.change(lambda sel, tbl: plan_summary(sel, tbl), inputs=[proj_check, cfg_table], outputs=plan_text)
        cfg_table.change(lambda sel, tbl: plan_summary(sel, tbl), inputs=[proj_check, cfg_table], outputs=plan_text)
        gen_btn.click(generate_with_progress, inputs=proj_check, outputs=gen_log)
    with gr.Tab("Blind Test"):
        proj_dd = gr.Dropdown(choices=blind_choices(), label="Project")
        refresh_btn2 = gr.Button("Refresh Projects")
        start_btn = gr.Button("Start / Resume Test", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            img_a = gr.Image(label="A", type="filepath", elem_classes=["blind-img"])
            img_b = gr.Image(label="B", type="filepath", elem_classes=["blind-img"])
        with gr.Row():
            btn_a = gr.Button("A is more similar")
            btn_same = gr.Button("About the same")
            btn_b = gr.Button("B is more similar")
        result_btn = gr.Button("Show Results")
        with gr.Row():
            ema_btn = gr.Button("Make Top4 EMA (from results)")
            ema_cmp_btn = gr.Button("Top4 EMA Compare")
        result_panel = gr.HTML()
        result_path = gr.Textbox(label="Recommended checkpoint (full path)", interactive=False)
        outputs = [img_a, img_b, status, result_panel, result_path]
        start_btn.click(start_test, inputs=proj_dd, outputs=outputs)
        btn_a.click(lambda: judge("A"), outputs=outputs)
        btn_same.click(lambda: judge("same"), outputs=outputs)
        btn_b.click(lambda: judge("B"), outputs=outputs)
        result_btn.click(result_html, inputs=proj_dd,
                         outputs=[result_panel, result_path])
        def make_ema_only(proj):
            if not proj: return "", "No project selected"
            wins, matches = tally(proj)
            if not matches: return "", "No judgments yet"
            ranked = sorted(((k, wins[k] / matches[k]) for k in matches
                             if k != "top4ema"),
                            key=lambda kv: -kv[1])[:4]
            result, detail = make_top4_ema(proj, ranked)
            log = [f"top4_ema: {result} detail={detail}"]
            if result and not str(result).startswith(("skipped", "failed")):
                for stale in (COMPARE / proj).glob("*/top4ema.png"):
                    stale.unlink()  # regenerate from the new checkpoint
                for line in generate([proj]):
                    log.append(line)
            return "", "\n".join(log)
        ema_btn.click(make_ema_only, inputs=proj_dd,
                      outputs=[result_panel, result_path])
        ema_cmp_btn.click(lambda proj: start_test(proj, phase3_only=True),
                          inputs=proj_dd, outputs=outputs)
        def refresh_projects(sel, dd):
            ch = project_choices()
            names = [v for _, v in ch]
            blind = blind_choices()
            return (gr.update(choices=ch, value=[s for s in (sel or []) if s in names]),
                    gr.update(choices=blind, value=dd if dd in blind else None))
        refresh_btn.click(refresh_projects, inputs=[proj_check, proj_dd],
                          outputs=[proj_check, proj_dd])
        refresh_btn2.click(refresh_projects, inputs=[proj_check, proj_dd],
                           outputs=[proj_check, proj_dd])

if __name__ == "__main__":
    # Remote access (e.g. phone via Tailscale) is opt-in only, shared
    # with TrainFlow: set ANIMA_REMOTE_ACCESS=1 before launching.
    # Default binds localhost only. No authentication when on.
    if os.environ.get("ANIMA_REMOTE_ACCESS") == "1":
        print("Remote access ON: http://0.0.0.0:7861 "
              "(ANIMA_REMOTE_ACCESS=1, no authentication)")
        ui.launch(inbrowser=True, theme=gr.themes.Soft(),
                  server_name="0.0.0.0", server_port=7861,
                  css=CSS, head=HEAD)
    else:
        ui.launch(inbrowser=True, theme=gr.themes.Soft(),
                  server_port=7861, css=CSS, head=HEAD)
