"""Watch a TrainFlow project output folder and refresh Post-Hoc EMA LoRAs
every time a new checkpoint appears.

Usage:
    python post_hoc_ema_watch.py <project_output_folder> [--sigma-rel 0.2 0.1]
                                  [--interval 10]

Each time a new stable checkpoint is detected, all checkpoints so far are
re-merged with sd-scripts' networks/lora_post_hoc_ema.py, writing
<project>_ema_latest_s020.safetensors / _s010.safetensors next to them.
Re-merging from scratch keeps the result identical to running Post-Hoc EMA
after training; the cost is a few seconds per checkpoint.
Stop with Ctrl+C.
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

def _find_root(start: Path):
    for d in [start, *start.parents]:
        if (d / "python_embeded" / "python.exe").is_file() and \
                (d / "training" / "sd-scripts" / "networks" / "lora_post_hoc_ema.py").is_file():
            return d
    return start


ROOT = _find_root(Path(__file__).resolve().parent)
TOOL = ROOT / "training" / "sd-scripts" / "networks" / "lora_post_hoc_ema.py"
EMA_RE = re.compile(r"_ema(_latest)?(_s\d+)?$")


def collect(folder: Path):
    files = [p for p in folder.glob("*.safetensors") if not EMA_RE.search(p.stem)]
    if not files:
        return None, []
    groups = {}
    for p in files:
        groups.setdefault(re.sub(r"-(step)?\d+$", "", p.stem), []).append(p)
    # Project whose newest checkpoint is most recent wins.
    project, ckpts = max(groups.items(), key=lambda kv: max(p.stat().st_mtime for p in kv[1]))
    ckpts.sort(key=lambda p: p.stat().st_mtime)
    step_ckpts = [p for p in ckpts if re.search(r"-step\d+$", p.stem)]
    if len(step_ckpts) >= 2:
        ckpts = step_ckpts
    return project, ckpts


def signature(ckpts):
    return tuple((p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in ckpts)


def merge(project, ckpts, folder, sigma_list):
    for sigma in sigma_list:
        tag = f"s{int(round(sigma * 100)):03d}"
        out = folder / f"{project}_ema_latest_{tag}.safetensors"
        cmd = [sys.executable, str(TOOL)] + [str(p) for p in ckpts] + [
            "--output_file", str(out),
            "--sigma_rel", repr(sigma),
            "--no_sort",
        ]
        print(f"  sigma_rel={sigma} -> {out.name}", flush=True)
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"  WARNING: merge failed (exit {result.returncode}); will retry on next checkpoint", flush=True)
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Refresh Post-Hoc EMA LoRAs as checkpoints appear")
    parser.add_argument("folder", help="Project output folder, e.g. training/output/<project>")
    parser.add_argument("--sigma-rel", type=float, nargs="+", default=[0.2, 0.1])
    parser.add_argument("--interval", type=float, default=10.0, help="Polling interval in seconds")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    if not TOOL.is_file():
        sys.exit(f"lora_post_hoc_ema.py not found: {TOOL} (sd-scripts v0.13.1 required)")

    print(f"Watching {folder} every {args.interval:g}s. Ctrl+C to stop.", flush=True)
    pending_sig = None   # signature seen once, waiting for stability
    done_sig = None      # signature already merged
    while True:
        try:
            project, ckpts = collect(folder)
            sig = signature(ckpts) if len(ckpts) >= 2 else None
            if sig is not None and sig != done_sig:
                if sig == pending_sig:
                    # Same size/mtime across two polls: writing has finished.
                    print(f"New checkpoint set: {project} x{len(ckpts)} (latest {ckpts[-1].name})", flush=True)
                    if merge(project, ckpts, folder, args.sigma_rel):
                        done_sig = sig
                    pending_sig = None
                else:
                    pending_sig = sig
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
            return


if __name__ == "__main__":
    main()
