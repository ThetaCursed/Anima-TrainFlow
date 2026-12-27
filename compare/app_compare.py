"""Anima TrainFlow Compare - separate app, does not modify TrainFlow."""
import csv, html, itertools, json, os, queue, random, re, shutil, subprocess, sys, threading, traceback, uuid, warnings
from datetime import datetime
from pathlib import Path
# Gradio/Starlette version skew floods the console with this warning on
# every queue join; a flooded/blocked console can stall generation.
warnings.filterwarnings("ignore", message=".*HTTP_422_UNPROCESSABLE_ENTITY.*")
try:
    from starlette.exceptions import StarletteDeprecationWarning
    warnings.filterwarnings("ignore", category=StarletteDeprecationWarning)
except Exception:
    pass
import gradio as gr

ROOT = Path(__file__).resolve().parent          # place in TrainFlow root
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

# Compare images are display-side (shown in the browser for judging),
# so the format is png|webp only -- browsers cannot show JPEG XL.
# ANIMA_DISPLAY_IMAGE_FORMAT=webp saves lossless WebP; default png.
# Existing images in either format are detected and skipped.
DISPLAY_EXTS = (".png", ".webp")
def display_image_format():
    fmt = os.environ.get("ANIMA_DISPLAY_IMAGE_FORMAT", "png").strip().lower()
    return fmt if fmt in ("png", "webp") else "png"

def _candidate_images(setting_dir):
    imgs = {}
    for ext in DISPLAY_EXTS:
        for p in setting_dir.glob(f"*{ext}"):
            if p.stem in CANDIDATE_LABELS:
                imgs.setdefault(p.stem, p)
    return imgs

def _convert_to_display(src_png, dest):
    """Inference writes PNG; convert to the display format if needed."""
    if dest.suffix.lower() == ".png":
        Path(src_png).replace(dest)
    else:
        from PIL import Image
        with Image.open(src_png) as img:
            img.save(str(dest), lossless=True)
        Path(src_png).unlink()

COARSE_LABELS = ("norm40", "norm55", "norm70", "norm85", "final")

def load_settings():
    try: return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception: return {}

def projects():
    if not OUTPUT.exists(): return []
    return sorted(p.name for p in OUTPUT.iterdir()
                  if p.is_dir() and not p.name.startswith("."))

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
        if (p.is_dir() and not p.name.startswith(".")
                and any(p.glob(f"*/*{ext}") for ext in DISPLAY_EXTS)):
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
        warn = "" if len(cands) == 15 else \
            f"  WARNING: {len(cands)} candidates (expected 15; merged duplicates or unreadable train.log)"
        yield f"{proj}: candidates = {desc}{warn}"
        obsolete = sorted({p.name for d in (COMPARE / proj).glob("*")
                           if d.is_dir() for ext in DISPLAY_EXTS
                           for p in d.glob(f"*{ext}")
                           if p.stem not in CANDIDATE_LABELS})
        if obsolete:
            yield (f"{proj}: ignoring {len(obsolete)} image(s) from an older "
                   f"candidate definition in judging: {', '.join(obsolete)} "
                   f"(not deleted)")
        for i, cfg in enumerate(cfgs, 1):
            for label, lora, step in cands:
                plan.append((proj, i, cfg, label, lora, step))
    total = len(plan)
    from collections import OrderedDict
    groups = OrderedDict()
    for item in plan:
        groups.setdefault((item[0], item[3], str(item[4])), []).append(item)
    by_proj = OrderedDict()
    for (proj, label, lora), items in groups.items():
        by_proj.setdefault(proj, []).append((label, lora, items))
    resident = os.environ.get("ANIMA_COMPARE_RESIDENT", "1") != "0"
    # Per project: scan (skip existing) then generate the missing ones, so
    # progress reads "001/002 skip -> 003 generate" project by project
    # instead of all skips first. Resident worker (default) loads the base
    # model once per project and swaps LoRAs by restore+re-merge,
    # bit-identical to the per-LoRA process method. ANIMA_COMPARE_RESIDENT=0
    # falls back to per-LoRA processes.
    for proj, proj_groups in by_proj.items():
        todo_groups = []
        for label, lora, items in proj_groups:
            todo = []
            for proj_, i, cfg, label_, lora_, step in items:
                out_dir = COMPARE / proj / f"{i:03d}"
                dest = out_dir / f"{label}.{display_image_format()}"
                if any((out_dir / f"{label}{ext}").exists()
                       for ext in DISPLAY_EXTS):
                    done += 1; yield f"{done}/{total} skip {proj} {i:03d} {label}"
                else:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    todo.append((i, cfg, dest))
            if todo:
                todo_groups.append((proj, label, lora, todo))
        if not todo_groups:
            continue
        if resident:
            yield from _generate_resident_project(s, todo_groups, total, done)
            done += sum(len(g[3]) for g in todo_groups)
            continue
        for proj_, label, lora, todo in todo_groups:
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
                _convert_to_display(src, dest)
            for i, cfg, dest in todo:
                done += 1
                yield f"{done}/{total} {proj} {i:03d} {label} {'OK' if dest.exists() else 'FAIL: ' + r.stderr[-300:]}"
    yield f"Generation complete {total}枚"

# ---- Resident generation worker -------------------------------------------
# One worker process per project: base DiT/VAE/text-encoder loaded once,
# LoRA applied by restoring snapshotted base weights and re-merging with the
# exact bf16 math of sd-scripts library/lora_utils.py. Verified bit-identical
# to the per-LoRA process method (compare_swap_test, 2026-12-22).
# Set ANIMA_COMPARE_RESIDENT=0 to fall back to the per-LoRA process method.
# The worker is a subprocess so GPU memory is released when generation ends;
# the Gradio process itself never holds the model.

def _resident_worker(job_path):
    # Diagnostic log written by the worker itself, independent of the
    # GUI/pipe, so a stall or silent exit leaves its last stage behind.
    import faulthandler
    _wlog_f = open(COMPARE / "worker_log.txt", "a", encoding="utf-8")
    faulthandler.enable(file=_wlog_f)
    def wlog(msg):
        _wlog_f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
        _wlog_f.flush()
    wlog("worker start")
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    s, groups = job["settings"], job["groups"]
    sys.path.insert(0, str(ROOT / "training" / "sd-scripts"))
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import anima_minimal_inference as mi

    first_cfg = groups[0]["items"][0]["cfg"]
    sys.argv = ["anima_minimal_inference.py",
                "--dit", s["dit_path"], "--vae", s["vae_path"],
                "--text_encoder", s["qwen_path"],
                "--flow_shift", "3.0", "--attn_mode", "sdpa",
                "--qwen_image_vae_2d", "--save_path", str(COMPARE),
                "--prompt", first_cfg["prompt"]]
    args = mi.parse_args()
    args.device = "cuda"
    gen_settings = mi.get_generation_settings(args)
    device = gen_settings.device
    mi.strategy_base.TokenizeStrategy.set_strategy(
        mi.strategy_anima.AnimaTokenizeStrategy(
            qwen3_path=args.text_encoder, t5_tokenizer_path=None,
            qwen3_max_length=512, t5_max_length=512))
    mi.strategy_base.TextEncodingStrategy.set_strategy(
        mi.strategy_anima.AnimaTextEncodingStrategy())

    print("Loading base model (resident)...", flush=True)
    wlog("loading base model")
    anima = mi.load_dit_model(args, device, gen_settings.dit_weight_dtype)
    wlog("base model loaded")
    params = dict(anima.named_parameters())

    # Union of LoRA-targeted params across all groups; snapshot base values.
    targets = {}
    for g in groups:
        with safe_open(g["lora"], framework="pt") as f:
            keys = set(f.keys())
        for name in params:
            if not name.endswith(".weight") or name in targets:
                continue
            lora_name = "lora_unet_" + name[:-len(".weight")].replace(".", "_")
            if (lora_name + ".lora_down.weight") in keys:
                targets[name] = lora_name
    snapshot = {n: params[n].detach().to("cpu", copy=True) for n in targets}
    # Cached text embeddings are only safe if no LoRA touches the LLM adapter
    # (prepare_text_inputs runs anima._preprocess_text_embeds).
    cache_text = not any(n.startswith("llm_adapter") for n in targets)

    vae = mi.anima_train_utils.load_qwen_image_vae(args, device="cpu", disable_mmap=True)
    vae.to(torch.bfloat16); vae.eval()
    text_encoder = mi.load_text_encoder(args, dtype=torch.bfloat16,
                                        device=torch.device("cpu"))
    shared = {"text_encoder": text_encoder, "conds_cache": {}}
    text_cache = {}

    def apply_lora(sd):
        with torch.no_grad():
            for name, lora_name in targets.items():
                p = params[name]
                p.data.copy_(snapshot[name].to(p.device))
                down_key = lora_name + ".lora_down.weight"
                up_key = lora_name + ".lora_up.weight"
                if down_key not in sd or up_key not in sd:
                    continue
                down = sd[down_key].to(p.device)
                up = sd[up_key].to(p.device)
                dim = down.size()[0]
                scale = sd.get(lora_name + ".alpha", dim) / dim
                if len(p.size()) == 2:
                    if len(up.size()) == 4:
                        up = up.squeeze(3).squeeze(2)
                        down = down.squeeze(3).squeeze(2)
                    p.data = p.data + 1.0 * (up @ down) * scale
                elif down.size()[2:4] == (1, 1):
                    p.data = p.data + 1.0 * (
                        up.squeeze(3).squeeze(2) @ down.squeeze(3).squeeze(2)
                    ).unsqueeze(2).unsqueeze(3) * scale
                else:
                    conved = torch.nn.functional.conv2d(
                        down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)
                    p.data = p.data + 1.0 * conved * scale
        torch.cuda.synchronize()

    wlog("vae/text encoder loaded; entering generation loop")
    for g in groups:
        wlog(f"apply_lora start {g.get('label', '?')}")
        sd = {k: v for k, v in load_file(g["lora"]).items()
              if k.startswith("lora_unet_")}
        apply_lora(sd)
        del sd
        wlog(f"apply_lora done {g.get('label', '?')}")
        for item in g["items"]:
            cfg, dest = item["cfg"], Path(item["dest"])
            wlog(f"item start {dest}")
            args.prompt = cfg["prompt"]
            args.negative_prompt = cfg["negative"]
            args.image_size = [cfg["height"], cfg["width"]]
            args.infer_steps = cfg["steps"]
            args.guidance_scale = cfg["cfg"]
            args.seed = cfg["seed"]
            args.save_path = str(dest.parent)
            key = (cfg["prompt"], cfg["negative"])
            if cache_text and key in text_cache:
                text_data = text_cache[key]
            else:
                shared["conds_cache"] = {}
                context, context_null = mi.prepare_text_inputs(
                    args, device, anima, shared)
                text_data = {"context": context, "context_null": context_null}
                if cache_text:
                    text_cache[key] = text_data
            wlog(f"text prepared {dest.name}")
            with torch.no_grad():
                latent = mi.generate(args, gen_settings, {"model": anima}, text_data)
            wlog(f"generated {dest.name}")
            before = set(dest.parent.glob("*.png"))
            mi.save_output(args, vae, latent, device)
            wlog(f"saved {dest.name}")
            vae.to("cpu")
            new = [p for p in dest.parent.glob("*.png") if p not in before]
            if new:
                _convert_to_display(
                    max(new, key=lambda p: p.stat().st_mtime), dest)
            print(f"RESULT {dest} {'OK' if dest.exists() else 'FAIL'}", flush=True)

def _generate_resident_project(s, groups, total, done):
    job = {"settings": {k: s[k] for k in ("dit_path", "vae_path", "qwen_path")},
           "groups": [{"proj": proj, "label": label, "lora": lora,
                       "items": [{"i": i, "cfg": cfg, "dest": str(dest)}
                                 for i, cfg, dest in todo]}
                      for proj, label, lora, todo in groups]}
    COMPARE.mkdir(exist_ok=True)
    job_path = COMPARE / ".resident_job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    cmd = [sys.executable, str(Path(__file__).resolve()),
           "--resident-worker", str(job_path)]
    env = dict(os.environ); env.pop("PYTHONSAFEPATH", None)
    env["TQDM_DISABLE"] = "1"  # progress bars only fill the pipe
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env)
    meta = {}
    for proj, label, lora, todo in groups:
        for i, cfg, dest in todo:
            meta[str(dest)] = (proj, i, label)
    # Drain the worker pipe on its own thread: if the GUI event loop
    # stalls (e.g. console selection mode blocking a warning write),
    # the pipe must not fill up and block the worker mid-generation.
    lines_q = queue.Queue()
    def _drain():
        try:
            for raw in proc.stdout:
                lines_q.put(raw)
        except Exception:
            pass
        lines_q.put(None)
    threading.Thread(target=_drain, daemon=True).start()
    tail = []
    while True:
        raw = lines_q.get()
        if raw is None:
            break
        line = raw.rstrip()
        if line.startswith("RESULT "):
            dest = line[len("RESULT "):].rsplit(" ", 1)[0]
            proj, i, label = meta.get(dest, ("?", 0, "?"))
            done += 1
            yield f"{done}/{total} {proj} {i:03d} {label} " \
                  f"{'OK' if Path(dest).exists() else 'FAIL'}"
        elif line:
            tail.append(line)
            if "Loading base model" in line:
                yield f"Loading base model (resident, {groups[0][0]})..."
    proc.wait()
    if proc.returncode != 0:
        yield "Resident worker failed: " + " | ".join(tail[-5:])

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
    if label == "top4ema": return 101
    return int(label[4:])

def build_pairs(proj, phase3_only=False):
    """Return (phase, pairs): phase 1 = coarse all-pairs still unjudged,
    phase 2 = winner neighbourhood, phase 0 = nothing left to judge."""
    done = judged_keys(); base = COMPARE / proj
    if not base.exists(): return 0, []
    settings = []
    for setting_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        imgs = _candidate_images(setting_dir)
        if imgs: settings.append((setting_dir.name, imgs))
    def unjudged(setting, a, b):
        return (proj, setting, a, b) not in done and (proj, setting, b, a) not in done
    # Phase 1: coarse all-pairs
    pairs = []
    for setting, imgs in settings:
        coarse = [imgs[l] for l in COARSE_LABELS if l in imgs]
        for a, b in itertools.combinations(coarse, 2):
            if unjudged(setting, a.stem, b.stem): pairs.append((setting, a, b))
    if pairs and not phase3_only:
        random.shuffle(pairs)
        return 1, [(s, a, b) if random.random() < 0.5 else (s, b, a) for s, a, b in pairs]
    # Phase 2: winner neighbourhood (+-5, +-10). Winner by win RATE
    # (same basis as summary/result ranking), not raw wins: coarse
    # candidates are judged far more often than phase-2 neighbours.
    # Phase-3 pairs (vs top4ema) are excluded, as in the summary.
    wins, matches = {}, {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("project") != proj: continue
            if "top4ema" in (r["a"], r["b"]): continue
            for k in (r["a"], r["b"]):
                matches[k] = matches.get(k, 0) + 1
            if r["result"] == "A": wins[r["a"]] = wins.get(r["a"], 0) + 1
            elif r["result"] == "B": wins[r["b"]] = wins.get(r["b"], 0) + 1
            else:
                wins[r["a"]] = wins.get(r["a"], 0) + 0.5
                wins[r["b"]] = wins.get(r["b"], 0) + 0.5
    if not matches: return 0, []
    winner = max(matches, key=lambda k: (wins.get(k, 0) / matches[k],
                                         wins.get(k, 0)))
    wp = _pct(winner)
    pairs = []
    for setting, imgs in settings:
        for delta in (-10, -5, 5, 10):
            pct = wp + delta
            if pct < 30 or pct > 100: continue
            label = "final" if pct == 100 else f"norm{pct}"
            if winner in imgs and label in imgs and unjudged(setting, winner, label):
                pairs.append((setting, imgs[winner], imgs[label]))
    if pairs and not phase3_only:
        random.shuffle(pairs)
        return 2, [(s, a, b) if random.random() < 0.5 else (s, b, a) for s, a, b in pairs]
    # Phase 3: top4ema vs winner / final (only if top4ema images exist)
    pairs = []
    for setting, imgs in settings:
        if "top4ema" not in imgs: continue
        for other in {winner, "final"}:
            if other != "top4ema" and other in imgs and unjudged(setting, "top4ema", other):
                pairs.append((setting, imgs["top4ema"], imgs[other]))
    random.shuffle(pairs)
    return 3, [(s, a, b) if random.random() < 0.5 else (s, b, a) for s, a, b in pairs]

def tally(proj, exclude_top4ema=False):
    """(wins, matches) per label from results.jsonl for one project.
    exclude_top4ema drops phase-3 pairs so the main win rates stay
    comparable with the pre-EMA result."""
    wins, matches = {}, {}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("project") != proj: continue
            if exclude_top4ema and "top4ema" in (r["a"], r["b"]): continue
            for label in (r["a"], r["b"]):
                matches[label] = matches.get(label, 0) + 1
            if r["result"] == "A": wins[r["a"]] = wins.get(r["a"], 0) + 1
            elif r["result"] == "B": wins[r["b"]] = wins.get(r["b"], 0) + 1
            else:
                wins[r["a"]] = wins.get(r["a"], 0) + 0.5
                wins[r["b"]] = wins.get(r["b"], 0) + 0.5
    return wins, matches

def judging_complete(proj):
    """Phase 1+2 fully judged for this project (phase 3 may remain)."""
    if not proj:
        return False
    _wins, matches = tally(proj, exclude_top4ema=True)
    if not matches:
        return False
    phase, pairs = build_pairs(proj)
    return phase == 3 or not pairs

def top4ema_ready(proj):
    """top4ema checkpoint and at least one generated image exist, so
    phase-3 judging can actually start."""
    if not proj:
        return False
    if not (OUTPUT / proj / f"{proj}_top4ema.safetensors").exists():
        return False
    base = COMPARE / proj
    return base.exists() and any(
        "top4ema" in _candidate_images(d)
        for d in base.iterdir() if d.is_dir())

def button_states(proj):
    """(Make Top4 EMA, Top4 EMA Compare) updates: Make unlocks (primary
    colour) once judging is complete; Compare unlocks once the top4ema
    checkpoint + images exist. Both stay grey/disabled before that."""
    make = judging_complete(proj)
    compare = make and top4ema_ready(proj)
    return (gr.update(interactive=make,
                      variant="primary" if make else "secondary"),
            gr.update(interactive=compare,
                      variant="primary" if compare else "secondary"))

STATE = {"proj": None, "pairs": [], "idx": 0, "total": 0}

def start_test(proj, phase3_only=False):
    try:
        return _start_test(proj, phase3_only)
    except Exception:
        tb = traceback.format_exc()
        try:
            COMPARE.mkdir(exist_ok=True)
            (COMPARE / "ema_error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        return (None, None,
                "ERROR (also saved to compare/ema_error.log):\n" + tb,
                "", "", *button_states(proj))

def _start_test(proj, phase3_only=False):
    phase, pairs = build_pairs(proj, phase3_only=phase3_only)
    if phase == 3 and not phase3_only:
        phase, pairs = 0, []
    STATE.update(proj=proj, pairs=pairs, idx=0, phase=phase, summary_done=False)
    STATE["total"] = len(pairs)
    return show_pair()

def _blind_copy(src, tmp):
    dest = tmp / f"{uuid.uuid4().hex}{Path(src).suffix.lower()}"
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
    wins, matches = tally(proj, exclude_top4ema=True)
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
    wins, matches = tally(proj, exclude_top4ema=True)
    n_judged = sum(matches.values()) // 2
    if not n_judged:
        return f"<p>{html.escape(proj)}: no judgments yet.</p>", ""
    # Per-setting same counts and head-to-head records.
    same_by_setting, total_by_setting, h2h = {}, {}, {}
    p3 = {}  # other label -> [top4ema wins, same, losses]
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: continue
            if r.get("project") != proj: continue
            if "top4ema" in (r["a"], r["b"]):
                other = r["b"] if r["a"] == "top4ema" else r["a"]
                rec3 = p3.setdefault(other, [0, 0, 0])
                if r["result"] == "same": rec3[1] += 1
                elif (r["result"] == "A") == (r["a"] == "top4ema"): rec3[0] += 1
                else: rec3[2] += 1
                continue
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
    complete = not build_pairs(proj)[1]
    esc = html.escape
    out = ['<div style="max-width:900px">']
    out.append(f"<h2>{esc(proj)} — {'Result' if complete else 'Result (partial)'}</h2>")
    n_p3 = sum(sum(v) for v in p3.values())
    out.append(f"<p>{n_judged} judgments"
               + (f" (+{n_p3} top4-EMA)" if n_p3 else "")
               + f" / same {n_same} "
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
        # Colour deepens with win rate (pale -> deep orange), scaled to
        # the winner, so the peak shape reads at a glance.
        t = (rate / 100) / (win_rate / 100) if win_rate else 0
        lo, hi = (255, 237, 213), (234, 88, 12)
        color = "#%02x%02x%02x" % tuple(
            round(a + (b - a) * max(0.0, min(1.0, t))) for a, b in zip(lo, hi))
        opacity = "1"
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
    if p3:
        # Phase 3 answers one question: adopt the averaged checkpoint or
        # keep the winner? Lead with that verdict, then the raw record.
        w3, s3, l3 = p3.get(winner, [0, 0, 0])
        if w3 > l3:
            verdict, color = (f"Adopt top4ema — it beat the winner {esc(winner)} "
                              f"head-to-head ({w3}W-{s3}same-{l3}L)."), "#16a34a"
        elif w3 < l3:
            verdict, color = (f"Keep the winner {esc(winner)} — top4ema lost "
                              f"head-to-head ({w3}W-{s3}same-{l3}L)."), "#dc2626"
        else:
            verdict, color = (f"Even with the winner {esc(winner)} "
                              f"({w3}W-{s3}same-{l3}L) — either is fine; "
                              "the averaged one may be more stable."), "#6b7280"
        bars3 = ""
        for o, v in sorted(p3.items(), key=lambda kv: _pct(kv[0])):
            tot3 = sum(v) or 1
            seg = "".join(
                f"<span style='display:block;height:100%;width:{c / tot3 * 100:.0f}%;"
                f"background:{col}'></span>"
                for c, col in zip(v, ("#16a34a", "#9ca3af", "#dc2626")) if c)
            bars3 += (
                "<div style='display:flex;align-items:center;gap:8px;margin:4px 0'>"
                f"<span style='width:150px;text-align:right'>top4ema vs {esc(o)}</span>"
                "<span style='flex:1;display:flex;background:#e5e7eb;"
                f"border-radius:4px;height:16px;overflow:hidden'>{seg}</span>"
                f"<span style='width:170px'>{v[0]}W / {v[1]} same / {v[2]}L</span></div>")
        bars3 += ("<p style='color:#6b7280;margin:2px 0 6px'>"
                  "<span style='color:#16a34a'>■</span> top4ema wins&nbsp; "
                  "<span style='color:#9ca3af'>■</span> same&nbsp; "
                  "<span style='color:#dc2626'>■</span> top4ema loses</p>")
        out.append(
            "<div style='border:1px solid #4b5563;border-radius:8px;"
            "padding:10px 14px;margin:10px 0'>"
            "<p style='font-size:1.15em;margin:0 0 6px'><b>Top4 EMA "
            f"(phase 3):</b> <span style='color:{color}'><b>{verdict}</b>"
            "</span></p>"
            f"{bars3}"
            "<p style='color:#6b7280;margin:6px 0 0'>Phase-3 pairs are not "
            "counted in the win-rate bars above.</p></div>")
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
        phase, pairs = build_pairs(STATE["proj"]) if STATE.get("proj") else (0, [])
        if pairs:
            STATE.update(pairs=pairs, idx=0, phase=phase)
            STATE["total"] = len(pairs)
        else:
            wins, matches = tally(STATE["proj"]) if STATE.get("proj") else ({}, {})
            if not matches:
                return (None, None,
                        f"{STATE['proj']}: No comparison images yet — "
                        "generate them on the Generate tab first "
                        "(checkpoints must exist).", "", "",
                        *button_states(STATE["proj"]))
            if STATE.get("proj") and not STATE.get("summary_done"):
                STATE["summary_done"] = True
                try: write_summary(STATE["proj"])
                except Exception: pass
            panel, path = result_html(STATE["proj"])
            return (None, None, f"{STATE['proj']}: Judging complete",
                    panel, path, *button_states(STATE["proj"]))
    setting, a, b = STATE["pairs"][STATE["idx"]]
    # Serve opaque-named copies: the original filenames are candidate
    # labels (final.png, norm40.png, ...) and would leak through the
    # image URL, breaking the blind.
    tmp = COMPARE / ".blind_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    for old in [q for ext in DISPLAY_EXTS for q in tmp.glob(f"*{ext}")]:
        try: old.unlink()
        except OSError: pass
    return (_blind_copy(a, tmp), _blind_copy(b, tmp),
            f"{STATE['proj']}  Phase {STATE.get('phase', 1)}  Setting {setting}  {STATE['idx']+1}/{STATE['total']}",
            "", "", *button_states(STATE["proj"]))

def reset_project(proj):
    """Delete one project's judgments (results/summary) and its derived
    top4ema checkpoint/images, keeping the generated candidate images.
    A timestamped backup of results.jsonl is kept first."""
    if not proj:
        return None, None, "No project selected", "", "", *button_states(None)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    removed = 0
    if RESULTS.exists():
        lines = RESULTS.read_text(encoding="utf-8").splitlines()
        keep = []
        for line in lines:
            try: r = json.loads(line)
            except Exception: keep.append(line); continue
            if r.get("project") == proj: removed += 1
            else: keep.append(line)
        if removed:
            (COMPARE / f"results-backup-{stamp}.jsonl").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
            RESULTS.write_text("\n".join(keep) + ("\n" if keep else ""),
                               encoding="utf-8")
    summary_file = COMPARE / "summary.jsonl"
    if summary_file.exists():
        keep = []
        for line in summary_file.read_text(encoding="utf-8").splitlines():
            try: r = json.loads(line)
            except Exception: keep.append(line); continue
            if r.get("project") != proj: keep.append(line)
        summary_file.write_text("\n".join(keep) + ("\n" if keep else ""),
                                encoding="utf-8")
    export_csv()
    # Derived top4ema artifacts belong to the deleted judgments.
    for p in (OUTPUT / proj).glob(f"{proj}_top4ema.safetensors"):
        try: p.unlink()
        except OSError: pass
    for ext in DISPLAY_EXTS:
        for p in (COMPARE / proj).glob(f"*/top4ema{ext}"):
            try: p.unlink()
            except OSError: pass
    STATE.update(proj=None, pairs=[], idx=0, total=0, summary_done=False)
    return (None, None,
            f"{proj}: reset done ({removed} judgments deleted; "
            f"backup results-backup-{stamp}.jsonl). "
            "Candidate images kept — Start / Resume Test to judge again.",
            "", "", *button_states(proj))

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

def reload_config(selected):
    """Re-read compare_settings.txt into the table (external edits)."""
    rows = config_rows()
    return rows, plan_summary(selected, rows) + "  (reloaded)"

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

if "--resident-worker" in sys.argv:
    _resident_worker(sys.argv[sys.argv.index("--resident-worker") + 1])
    sys.exit(0)

# All image sizing lives in HEAD, not launch css=: Gradio rewrites css=
# selectors to higher specificity, which made the 78vh base rule beat the
# phone rules below (frame stayed tall; a container cap then clipped the
# image). In one stylesheet, later rules win at equal specificity.
CSS = ""
HEAD = """<style>
.blind-img img { width: 100% !important; height: 78vh !important;
  object-fit: contain !important; }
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
  /* Judge buttons: keep A / same / B on one line (Gradio wraps B below
     on narrow screens because of the buttons' minimum width). */
  .judge-row { flex-wrap: nowrap !important; }
  .judge-row > * { flex: 1 1 0 !important; min-width: 0 !important; }
  .judge-btn { min-width: 0 !important; width: 100% !important;
    padding: 10px 2px !important; font-size: 13px !important;
    line-height: 1.25 !important; white-space: normal !important; }
}
/* Portrait phones: the two images sit side by side at ~half the screen
   width each, so a 72vh frame is mostly empty letterbox. Cap the frame
   at 76vw (a portrait 832x1216 image in a half-width column needs
   ~73vw of height, so the image itself does not shrink) and 40vh. */
@media (pointer: coarse) and (hover: none) and (orientation: portrait),
       (max-width: 600px) and (orientation: portrait) {
  .blind-img, .blind-img > div, .blind-img .image-container {
    min-height: 0 !important; }
  .blind-img img { height: min(40vh, 76vw) !important; }
}
</style>"""
with gr.Blocks(title="Anima TrainFlow Compare", fill_width=True) as ui:
    gr.Markdown("# Anima TrainFlow Compare")
    with gr.Tab("Generate"):
        proj_check = gr.CheckboxGroup(choices=project_choices(), label="Project", show_select_all=True)
        refresh_btn = gr.Button("Refresh Projects")
        cfg_table = gr.Dataframe(
            headers=["prompt", "negative", "width", "height", "steps", "cfg", "seed"],
            value=config_rows(), interactive=True, label="Generation Settings (tab-separated file)",
            wrap=True)
        with gr.Row():
            save_cfg_btn = gr.Button("Save Settings")
            reload_cfg_btn = gr.Button("Reload Settings")
            plan_text = gr.Markdown(plan_summary([], config_rows()))
        gen_btn = gr.Button("Start Generation", variant="primary")
        gen_log = gr.Textbox(label="Progress", lines=10, value=read_progress())
        progress_timer = gr.Timer(2)
        progress_timer.tick(read_progress, outputs=gen_log)
        save_cfg_btn.click(save_config, inputs=cfg_table, outputs=plan_text)
        reload_cfg_btn.click(reload_config, inputs=proj_check,
                             outputs=[cfg_table, plan_text])
        proj_check.change(lambda sel, tbl: plan_summary(sel, tbl), inputs=[proj_check, cfg_table], outputs=plan_text)
        cfg_table.change(lambda sel, tbl: plan_summary(sel, tbl), inputs=[proj_check, cfg_table], outputs=plan_text)
        gen_btn.click(generate_with_progress, inputs=proj_check, outputs=gen_log)
    with gr.Tab("Blind Test"):
        proj_dd = gr.Dropdown(choices=blind_choices(), label="Project")
        refresh_btn2 = gr.Button("Refresh Projects")
        reset_btn = gr.Button("Reset Results (selected project)",
                              variant="stop")
        start_btn = gr.Button("Start / Resume Test", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            img_a = gr.Image(label="A", type="filepath", elem_classes=["blind-img"])
            img_b = gr.Image(label="B", type="filepath", elem_classes=["blind-img"])
        with gr.Row(elem_classes=["judge-row"]):
            btn_a = gr.Button("A is more similar", elem_classes=["judge-btn"])
            btn_same = gr.Button("About the same", elem_classes=["judge-btn"])
            btn_b = gr.Button("B is more similar", elem_classes=["judge-btn"])
        result_btn = gr.Button("Show Results")
        with gr.Row():
            # Gated by button_states(): Make unlocks when judging is
            # complete, Compare when top4ema checkpoint+images exist.
            ema_btn = gr.Button("Make Top4 EMA (from results)",
                                variant="secondary", interactive=False)
            ema_cmp_btn = gr.Button("Top4 EMA Compare",
                                    variant="secondary", interactive=False)
        result_panel = gr.HTML()
        result_path = gr.Textbox(label="Recommended checkpoint (full path)", interactive=False)
        outputs = [img_a, img_b, status, result_panel, result_path,
                   ema_btn, ema_cmp_btn]
        proj_dd.change(button_states, inputs=proj_dd,
                       outputs=[ema_btn, ema_cmp_btn])
        start_btn.click(start_test, inputs=proj_dd, outputs=outputs)
        btn_a.click(lambda: judge("A"), outputs=outputs)
        btn_same.click(lambda: judge("same"), outputs=outputs)
        btn_b.click(lambda: judge("B"), outputs=outputs)
        def show_results(proj):
            panel, path = result_html(proj)
            return panel, path, *button_states(proj)
        result_btn.click(show_results, inputs=proj_dd,
                         outputs=[result_panel, result_path,
                                  ema_btn, ema_cmp_btn])
        def make_ema_only(proj):
            # Generator: stream each stage to the screen instead of
            # leaving a spinner until everything finishes.
            if not proj:
                yield "", "No project selected", *button_states(None); return
            log = []
            def show(running=False):
                # While making/generating, both buttons stay locked;
                # on completion button_states() unlocks Top4 EMA
                # Compare (primary) if checkpoint+images now exist.
                if running:
                    states = (gr.update(interactive=False,
                                        variant="primary"),
                              gr.update(interactive=False,
                                        variant="secondary"))
                else:
                    states = button_states(proj)
                return "", "\n".join(log), *states
            try:
                wins, matches = tally(proj)
                if not matches:
                    yield "", "No judgments yet", *button_states(proj); return
                ranked = sorted(((k, wins.get(k, 0) / matches[k]) for k in matches
                                 if k != "top4ema"),
                                key=lambda kv: -kv[1])[:4]
                log.append(f"[{proj}] averaging top-4 checkpoints: "
                           + ", ".join(k for k, _ in ranked) + " ...")
                yield show(running=True)
                result, detail = make_top4_ema(proj, ranked)
                log.append(f"top4_ema: {result} detail={detail}")
                if result and not str(result).startswith(("skipped", "failed")):
                    yield show(running=True)
                    log.append(f"[{proj}] generating top4ema images "
                               "(existing candidate images are skipped) ...")
                    yield show(running=True)
                    for line in generate([proj]):
                        log.append(line)
                        yield show(running=True)
                    log.append(f"[{proj}] done. Use 'Top4 EMA Compare' "
                               "for phase-3 judging.")
                    yield show()
                else:
                    yield show()
            except Exception:
                tb = traceback.format_exc()
                try:
                    COMPARE.mkdir(exist_ok=True)
                    (COMPARE / "ema_error.log").write_text(tb, encoding="utf-8")
                except Exception:
                    pass
                log.append("ERROR (also saved to compare/ema_error.log):\n" + tb)
                yield show()
        ema_btn.click(make_ema_only, inputs=proj_dd,
                      outputs=[result_panel, result_path,
                               ema_btn, ema_cmp_btn])
        ema_cmp_btn.click(lambda proj: start_test(proj, phase3_only=True),
                          inputs=proj_dd, outputs=outputs)
        def refresh_projects(sel, dd):
            ch = project_choices()
            names = [v for _, v in ch]
            blind = blind_choices()
            return (gr.update(choices=ch, value=[s for s in (sel or []) if s in names]),
                    gr.update(choices=blind, value=dd if dd in blind else None),
                    *button_states(dd if dd in blind else None))
        refresh_btn.click(refresh_projects, inputs=[proj_check, proj_dd],
                          outputs=[proj_check, proj_dd,
                                   ema_btn, ema_cmp_btn])
        refresh_btn2.click(refresh_projects, inputs=[proj_check, proj_dd],
                           outputs=[proj_check, proj_dd,
                                    ema_btn, ema_cmp_btn])
        reset_btn.click(reset_project, inputs=proj_dd, outputs=outputs)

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
