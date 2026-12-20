#!/usr/bin/env python3
"""Update the bundled sd-scripts to a pinned upstream release.

TrainFlow vendors kohya-ss/sd-scripts under training/sd-scripts. Updating
it by hand is error-prone, so this script automates the whole procedure:

1. Download the pinned release ZIP from GitHub (or use a local ZIP).
2. Back up the current training/sd-scripts (timestamped, never deleted).
3. Replace it with the downloaded release.
4. Re-apply the small TrainFlow compatibility shims (sys.path insertion
   in anima_train_network.py / anima_minimal_inference.py, which the
   embedded Python needs because it does not add the script folder to
   sys.path).
5. Record the installed version in SD_SCRIPTS_VERSION.txt.

Usage:
    python update_sd_scripts.py            # pinned version below
    python update_sd_scripts.py --version v0.13.1
    python update_sd_scripts.py --zip path/to/sd-scripts-v0.13.1.zip
    python update_sd_scripts.py --dry-run  # show what would happen
    python update_sd_scripts.py --with-hybrid-cache
        # also apply the optional hybrid disk/RAM cache patch
        # (patches/hybrid-cache.patch; off by default)
"""

import argparse
import datetime
import re
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

PINNED_VERSION = "v0.13.1"
DOWNLOAD_URL = "https://github.com/kohya-ss/sd-scripts/archive/refs/tags/{version}.zip"

ROOT = Path(__file__).resolve().parent
SD_DIR = ROOT / "training" / "sd-scripts"
VERSION_FILE = ROOT / "SD_SCRIPTS_VERSION.txt"

SHIM = """# TrainFlow overlay patch: embedded Python does not put this script's
# folder on sys.path, so add it explicitly (matches the old bundled copy).
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
"""
SHIM_TARGETS = ["anima_train_network.py", "anima_minimal_inference.py"]
SHIM_MARKER = "TrainFlow overlay patch"
HYBRID_CACHE_PATCH = ROOT / "patches" / "hybrid-cache.patch"
METRIC_LOGGING_PATCH = ROOT / "patches" / "metric-logging.patch"


def apply_shims(sd_dir: Path) -> list[str]:
    applied = []
    for name in SHIM_TARGETS:
        target = sd_dir / name
        if not target.is_file():
            continue
        text = target.read_text(encoding="utf-8")
        if SHIM_MARKER in text:
            continue
        target.write_text(SHIM + text, encoding="utf-8")
        applied.append(name)
    return applied


def _parse_unified_diff(patch_text):
    """Parse a unified diff into {relative_path: [hunks]}.

    Each hunk is (old_start, old_lines, new_lines) where old_lines are the
    context+removed lines and new_lines the context+added lines.
    """
    files = {}
    current_path = None
    hunk = None
    for line in patch_text.splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            current_path = path
            files.setdefault(current_path, [])
            hunk = None
        elif line.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m and current_path is not None:
                hunk = (int(m.group(1)), [], [])
                files[current_path].append(hunk)
            else:
                hunk = None
        elif hunk is not None and line[:1] in (" ", "+", "-"):
            tag, content = line[0], line[1:]
            if tag in (" ", "-"):
                hunk[1].append(content)
            if tag in (" ", "+"):
                hunk[2].append(content)
        elif line.startswith("\\"):
            continue
        else:
            hunk = None
    return files


def _find_block(lines, block, hint):
    """Index of block in lines, preferring near hint; -1 if absent."""
    if not block:
        return min(hint, len(lines))
    best = -1
    for i in range(len(lines) - len(block) + 1):
        if lines[i:i + len(block)] == block:
            if best < 0 or abs(i - hint) < abs(best - hint):
                best = i
    return best


def apply_unified_diff(patch_path: Path, root: Path) -> str:
    """Apply a unified diff under root without external patch/git tools.

    Returns a status string: "applied", "already applied", or
    "FAILED: ..." (the caller warns and continues).
    """
    try:
        patch_text = patch_path.read_text(encoding="utf-8")
    except OSError as e:
        return f"FAILED: cannot read {patch_path}: {e}"
    files = _parse_unified_diff(patch_text)
    if not files:
        return f"FAILED: no hunks found in {patch_path.name}"
    for rel_path, hunks in files.items():
        target = root / rel_path
        if not target.is_file():
            return f"FAILED: {rel_path} not found"
        text = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        lines = text.split("\n")
        # Already applied? Every hunk's new side present verbatim.
        if all(_find_block(lines, new, old_start - 1) >= 0
               for old_start, _old, new in hunks):
            return "already applied"
        offset = 0
        for old_start, old, new in hunks:
            idx = _find_block(lines, old, old_start - 1 + offset)
            if idx < 0:
                return (f"FAILED: context mismatch in {rel_path} "
                        f"near line {old_start} (upstream changed?)")
            lines[idx:idx + len(old)] = new
            offset += len(new) - len(old)
        target.write_text("\n".join(lines), encoding="utf-8")
    return "applied"


def extract_release(zip_bytes: bytes, dest: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        # GitHub archives wrap everything in sd-scripts-<version>/
        prefix = names[0].split("/")[0] + "/"
        for name in names:
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            rel = name[len(prefix):]
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(name))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=PINNED_VERSION)
    parser.add_argument("--zip", dest="zip_path", help="local release ZIP instead of downloading")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--with-metric-logging", action="store_true",
                        help="also apply patches/metric-logging.patch "
                             "(optional; d/norm/grad/VRAM/effective-epoch "
                             "progress logging)")
    parser.add_argument("--with-hybrid-cache", action="store_true",
                        help="also apply patches/hybrid-cache.patch "
                             "(optional; preloads disk caches into RAM)")
    args = parser.parse_args()

    if not (ROOT / "app.py").is_file():
        print(f"ERROR: app.py not found next to this script ({ROOT}). "
              "Place update_sd_scripts.py in the TrainFlow root.")
        return 1

    url = DOWNLOAD_URL.format(version=args.version)
    print(f"sd-scripts {args.version}")
    print(f"  source : {args.zip_path or url}")
    print(f"  target : {SD_DIR}")
    print(f"  hybrid cache patch: "
          f"{'apply ' + str(HYBRID_CACHE_PATCH) if args.with_hybrid_cache else 'not applied (default)'}")
    if args.dry_run:
        print("Dry run: nothing changed.")
        return 0

    if args.zip_path:
        zip_bytes = Path(args.zip_path).read_bytes()
    else:
        print("Downloading...")
        with urllib.request.urlopen(url) as resp:
            zip_bytes = resp.read()
    print(f"  archive: {len(zip_bytes) / 1e6:.1f} MB")

    staging = ROOT / "training" / ".sd-scripts-staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    extract_release(zip_bytes, staging)
    if not (staging / "anima_train_network.py").is_file():
        shutil.rmtree(staging)
        print("ERROR: archive does not look like sd-scripts (anima_train_network.py missing).")
        return 1

    if SD_DIR.exists():
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = ROOT / "training" / f"sd-scripts-backup-{stamp}"
        suffix = 2
        while backup.exists():
            backup = ROOT / "training" / f"sd-scripts-backup-{stamp}-{suffix}"
            suffix += 1
        SD_DIR.rename(backup)
        print(f"  backup : {backup.name} (delete manually once verified)")
    staging.rename(SD_DIR)

    applied = apply_shims(SD_DIR)
    print(f"  shims  : {', '.join(applied) if applied else 'already present'}")
    if args.with_metric_logging:
        status = apply_unified_diff(METRIC_LOGGING_PATCH, ROOT)
        if status.startswith("FAILED"):
            print(f"  WARNING: metric logging patch {status}")
            print("           Continuing without it; training is unaffected.")
        else:
            print(f"  metric logging patch: {status}")
    if args.with_hybrid_cache:
        status = apply_unified_diff(HYBRID_CACHE_PATCH, ROOT)
        if status.startswith("FAILED"):
            print(f"  WARNING: hybrid cache patch {status}")
            print("           Continuing without it; training is unaffected.")
        else:
            print(f"  hybrid cache patch: {status}")
    VERSION_FILE.write_text(
        f"kohya-ss/sd-scripts {args.version}\n"
        f"installed {datetime.datetime.now().isoformat(timespec='seconds')} "
        f"by update_sd_scripts.py"
        + (" with hybrid cache patch" if args.with_hybrid_cache else "")
        + (" with metric logging patch" if args.with_metric_logging else "")
        + "\n",
        encoding="utf-8",
    )
    print(f"Done. Version recorded in {VERSION_FILE.name}.")
    print("Note: caption text-encoder caches (*_anima_te.npz) from the old "
          "version may be stale; delete them if captions or trigger handling changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
