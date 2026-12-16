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
"""

import argparse
import datetime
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
    args = parser.parse_args()

    if not (ROOT / "app.py").is_file():
        print(f"ERROR: app.py not found next to this script ({ROOT}). "
              "Place update_sd_scripts.py in the TrainFlow root.")
        return 1

    url = DOWNLOAD_URL.format(version=args.version)
    print(f"sd-scripts {args.version}")
    print(f"  source : {args.zip_path or url}")
    print(f"  target : {SD_DIR}")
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
        SD_DIR.rename(backup)
        print(f"  backup : {backup.name} (delete manually once verified)")
    staging.rename(SD_DIR)

    applied = apply_shims(SD_DIR)
    print(f"  shims  : {', '.join(applied) if applied else 'already present'}")
    VERSION_FILE.write_text(
        f"kohya-ss/sd-scripts {args.version}\n"
        f"installed {datetime.datetime.now().isoformat(timespec='seconds')} "
        f"by update_sd_scripts.py\n",
        encoding="utf-8",
    )
    print(f"Done. Version recorded in {VERSION_FILE.name}.")
    print("Note: caption text-encoder caches (*_anima_te.npz) from the old "
          "version may be stale; delete them if captions or trigger handling changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
