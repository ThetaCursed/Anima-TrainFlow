import os
import re
import json
import platform
import subprocess
import atexit
import toml
import glob
import math
from collections import deque
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore", message=".*HTTP_422_UNPROCESSABLE_ENTITY.*")
try:
    from starlette.exceptions import StarletteDeprecationWarning
    warnings.filterwarnings("ignore", category=StarletteDeprecationWarning)
except Exception:
    pass
import gradio as gr
import psutil
from PIL import Image
import torch
import numpy as np
import onnxruntime as rt
import pandas as pd
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import shutil
from typing import Generator, List, Tuple

# Mobile full-width (touch devices / narrow windows). In head= because
# Gradio rewrites css= selectors and breaks @media there.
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
}
</style>"""

# JPEG XL dataset support is opt-in: sd-scripts enables .jxl only when
# pillow-jxl-plugin is installed (GPL-3.0; not bundled, install it
# yourself). Importing it here only registers the Pillow codec.
try:
    import pillow_jxl  # noqa: F401
    _JXL_AVAILABLE = True
except Exception:
    _JXL_AVAILABLE = False

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.jxl'}

def output_image_format():
    """Format for training-side generated images (Smart Crop output).
    ANIMA_TRAIN_IMAGE_FORMAT=png|webp|jxl, default png (legacy).
    webp/jxl are written lossless. Display-side images (Compare
    candidates, previews) use ANIMA_DISPLAY_IMAGE_FORMAT instead,
    png|webp only, since browsers cannot show JPEG XL."""
    fmt = (os.environ.get("ANIMA_TRAIN_IMAGE_FORMAT")
           or os.environ.get("ANIMA_OUTPUT_IMAGE_FORMAT", "png")).strip().lower()
    return fmt if fmt in ("png", "webp", "jxl") else "png"

def display_image_format():
    """Format for display-side generated images (previews, EMA test
    image). ANIMA_DISPLAY_IMAGE_FORMAT=png|webp, default png."""
    fmt = os.environ.get("ANIMA_DISPLAY_IMAGE_FORMAT", "png").strip().lower()
    return fmt if fmt in ("png", "webp") else "png"

def read_image_bgr(path):
    """cv2.imread with a Pillow fallback (JPEG XL has no cv2 codec)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def write_image_bgr(path, img_bgr, fmt):
    if fmt == "webp":
        # OpenCV: quality 101 = lossless WebP.
        ok = cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])
        if not ok:
            raise IOError(f"failed to write {path}")
    elif fmt == "jxl":
        if not _JXL_AVAILABLE:
            raise IOError("JPEG XL output needs pillow-jxl-plugin "
                          "(pip install pillow-jxl-plugin)")
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(str(path), lossless=True)
    else:
        ok = cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 4])
        if not ok:
            raise IOError(f"failed to write {path}")


CSS = """
/* Batch queue accent: teal, distinct from the indigo default theme */
button.batch-primary {
    background: #0f766e !important;
    border-color: #0f766e !important;
    color: #ffffff !important;
}
button.batch-primary:hover {
    background: #115e59 !important;
    border-color: #115e59 !important;
}
button.batch-secondary {
    background: #134e4a !important;
    border-color: #0f766e !important;
    color: #ccfbf1 !important;
}
button.batch-secondary:hover {
    background: #115e59 !important;
}
.ema-group { border: 1px solid #312e81; border-radius: 8px; padding: 4px 8px; }
.dit-chip { background: #4f46e5; color: #fff; font-weight: 700; border-radius: 6px; padding: 3px 10px; display: inline-block; line-height: 18px; margin-right: 8px; }
.batch-field label {
    background: transparent !important;
}
.batch-field label > span {
    background: #0f766e !important;
    color: #ffffff !important;
    display: inline-block !important;
    width: fit-content !important;
}
.equal-btns > * { flex: 1 1 0 !important; min-width: 0 !important; }
.equal-btns button { white-space: nowrap !important; width: 100% !important; }
div.mini-check.block { background: transparent !important; border: none !important; box-shadow: none !important; }
.mini-check label { white-space: nowrap !important; font-size: 12px !important; }
.tf-chip { margin-left: -6px; background: #0f766e; color: #fff; font-weight: 700; border-radius: 6px; padding: 4px 10px; white-space: nowrap; display: inline-block; line-height: 18px; font-size: 14px; }
.no-gap { gap: 0 !important; justify-content: flex-start !important; background: var(--block-background-fill) !important; align-items: center !important; }
.no-gap .block { border-radius: 0 !important; border: none !important; box-shadow: none !important; background: transparent !important; outline: none !important; padding: 0 8px !important; }
.chip-row { height: 24px !important; max-height: 24px !important; margin-bottom: 2px !important; }
div.purpose-dd.block { background: var(--block-background-fill) !important; }
.purpose-box { background: transparent !important; }
.top-box { min-height: 100px !important; }
div.tall-box.block { min-height: 112px !important; }
.no-gap .form { background: transparent !important; border: none !important; box-shadow: none !important; }

.gradio-container {
    position: relative !important;
}

#main-header {
    margin-bottom: -10px !important;
}

.attribution {
    position: absolute;
    right: 25px;
    top: 5px;
    z-index: 99999;
    pointer-events: none;
}

.author-text {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 16px;
    font-weight: 700;
    text-shadow: 0 0 15px rgba(187, 154, 247, 0.6);
    letter-spacing: 0.5px;
}

#log-container textarea {
    font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', 'Consolas', monospace !important;
    font-size: 14px !important;
    line-height: 1.3 !important;
    white-space: pre-wrap !important;
    overflow-x: hidden !important;
    height: 385px !important;
    border: 1px solid #2f334d !important;
}

*::-webkit-scrollbar {
    width: 6px !important;
    height: 6px !important;
}
*::-webkit-scrollbar-track {
    background: rgba(0, 0, 0, 0.1) !important;
}
*::-webkit-scrollbar-thumb {
    background: #7aa2f7 !important;
    border-radius: 10px !important;
}
*::-webkit-scrollbar-thumb:hover {
    background: #bb9af7 !important;
}

footer {
    display: none !important;
}

"""

JS_SCROLL = """
function() {
    setTimeout(() => {
        const el = document.querySelector('#log-container textarea');
        if (el) {
            el.scrollTop = el.scrollHeight;
        }
    }, 50);
}
"""


LOG_BLACKLIST = [
    "triton not found",
    "flop counting will not work",
    "Lib\\site-packages\\torch\\utils\\flop_counter.py"
]


LOG_BOX__MAX_LINES = 16
GALLERY_HEIGHT = 440
MAX_LOG_LINES = 500
MAX_GALLERY_IMAGES = 24
STEP_RE = re.compile(r"(\d+)/(\d+)")

# How often the UI generator refreshes its view of the running trainer.
UI_POLL_SECONDS = 0.5
# If the trainer prints nothing for this long we say so in the log, so a slow
# sampling/saving phase is not mistaken for a frozen process.
STALL_WARN_SECONDS = 90


ROOT = Path(__file__).resolve().parent
PORTABLE_PYTHON = ROOT / "python_embeded" / "python.exe"

TRAIN_BASE = ROOT / "training"
OUTPUT_BASE = TRAIN_BASE / "output"
SETTINGS_FILE = TRAIN_BASE / "settings.json"
QUEUE_FILE = ROOT / "queue.txt"  # batch queue, kept at the TrainFlow root for easy editing

TRAIN_DIR = TRAIN_BASE / "sd-scripts" 
TRAIN_SCRIPT = TRAIN_DIR / "anima_train_network.py"

for d in [TRAIN_BASE, OUTPUT_BASE]:
    d.mkdir(parents=True, exist_ok=True)


DEFAULT_SETTINGS = {
    "trigger_word": "",
    "dataset_path": "",
    "dit_path": str(ROOT / "models" / "anima" / "dit" / "anima-preview.safetensors"),
    "qwen_path": str(ROOT / "models" / "anima" / "text_encoder" / "qwen_3_06b_base.safetensors"),
    "vae_path": str(ROOT / "models" / "anima" / "vae" / "qwen_image_vae.safetensors"),
    "network_rank": 32,
    "learning_rate": "1.0", # Prodigy default
    "optimizer": "Prodigy", # Prodigy default
    "training_steps": 2400,
    "save_steps": 300,
    "sample_steps": 300,
    "pos_prompt": "",
    "neg_prompt": "worst quality, low quality, score_1, score_2, score_3, artist name",
    "width": 1024,
    "height": 1024,
    "sample_steps_gen": 30,
    "sample_cfg": 4.0,
    "sample_seed": 42,
    "train_seed": 42,
    "train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "ema_enabled": True,
    "ema_sigma_rel": 0.2,
    "trigger_enabled": False,
    "auto_enabled": False,
    "train_purpose": "Style(ep=8)",
    "manual_save_steps": 300,
    "side_min": 512,
    "side_max": 768,
    "tagger_gen_thresh": 0.35,
    "tagger_char_thresh": 0.85,
    "tagger_overwrite": False
}
def load_settings():
    settings = DEFAULT_SETTINGS.copy()
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            settings.update(data)
            # Style coefficient was recalibrated 7 -> 8 epochs (2026-12-20);
            # a settings.json saved before that holds the old label, which
            # is no longer a dropdown choice.
            if settings.get("train_purpose") == "Style(ep=7)":
                settings["train_purpose"] = "Style(ep=8)"
            if "manual_save_steps" not in data:
                # Settings saved before the Post-Hoc EMA UI: the old
                # save_steps value is the user's manual interval.
                settings["manual_save_steps"] = data.get(
                    "save_steps", settings["save_steps"])
        except Exception:
            pass
    return settings

def save_settings(settings_dict):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings_dict, f, indent=4)

def auto_save_state(*args):
    keys = list(DEFAULT_SETTINGS.keys())
    current_state = dict(zip(keys, args))
    save_settings(current_state)


HIDDEN_SETTINGS = {
    "lr_scheduler": "cosine",
    "mixed_precision": "bf16",
    "save_precision": "bf16",
    "gradient_checkpointing": True,
    "network_module": "networks.lora_anima",
    "network_train_unet_only": True,
    "timestep_sampling": "sigmoid",
    "discrete_flow_shift": 1.0,
    "weighting_scheme": "logit_normal",
    "cache_latents": True,
    "cache_latents_to_disk": True,
    "cache_text_encoder_outputs_to_disk": True,
    "cache_text_encoder_outputs": True,
    "sdpa": True,
    # 0 workers: sd-scripts then loads batches in the main process. On Windows a
    # spawn-based DataLoader worker can stall forever inside next(train_dataloader)
    # with no error and freeze the step counter at a random step. Latents and text
    # encoder outputs are cached to disk, so a worker buys no measurable speed.
    "max_data_loader_n_workers": 0,
    "persistent_data_loader_workers": False,
    "max_grad_norm": 1.0,
    "vae_batch_size": 1,
    "blocks_to_swap": 0,
    "sigmoid_scale": 1.3,
}


def detect_dit_blocks(dit_path):
    """Count DiT blocks from a safetensors header (28 = Anima 2B, 40 = 2.9B).

    Reads only the JSON header, so it is fast even for multi-GB files.
    Returns None when the file cannot be read or has no block keys.
    """
    try:
        with open(dit_path, "rb") as f:
            header_len = int.from_bytes(f.read(8), "little")
            if header_len <= 0 or header_len > 100_000_000:
                return None
            header = json.loads(f.read(header_len))
    except Exception:
        return None
    max_index = -1
    for key in header:
        k = key
        for prefix in ("net.", "model.diffusion_model."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        if k.startswith("blocks."):
            try:
                max_index = max(max_index, int(k.split(".")[1]))
            except (IndexError, ValueError):
                pass
    return max_index + 1 if max_index >= 0 else None


def dit_header_html(dit_path):
    return f'<span class="dit-chip">DiT</span>{dit_model_label(dit_path)}'


def dit_model_label(dit_path):
    blocks = detect_dit_blocks(dit_path)
    if blocks is None:
        return "DiT model: unknown (file not readable yet)"
    name = {28: "Anima 2B", 40: "Anima 2.9B"}.get(blocks, "Anima (custom)")
    return f"DiT model: {name} ({blocks} blocks)"


def estimate_gc_skip_blocks(base_res, batch_size, dit_path=None):
    """Estimate a conservative --gradient_checkpointing_skip_blocks value.

    Partial gradient checkpointing keeps the activations of the last N DiT
    blocks instead of recomputing them in the backward pass. The math is
    identical; the only cost is VRAM. Upstream sd-scripts measurements
    (Anima, about 1MP, batch 1) put the cost at roughly 0.48 GB per skipped
    block, scaling with image area and batch size.

    This deliberately targets only about 2.6 GB of extra VRAM (measured usage at
    skip_blocks=4 is 10.0/12.0 GB, so N=5 keeps a
    wide margin for preview generation and the desktop), and clamps N to
    0..14. Examples at batch 1: 512px -> 10, 640px -> 6, 768px -> 4,
    1024px -> 4.

    Set the ANIMA_GC_SKIP_BLOCKS environment variable (before launching
    TrainFlow) to override the estimate; 0 disables partial checkpointing
    and restores the previous behavior.

    Returns (n_blocks, estimated_extra_vram_gb, source_description).
    """
    area_ratio = (float(base_res) ** 2 / 1048576.0) * max(1, int(batch_size))
    per_block_gb = 0.48 * area_ratio

    env_value = os.environ.get("ANIMA_GC_SKIP_BLOCKS")
    if env_value is not None and env_value.strip() != "":
        try:
            n_blocks = int(env_value)
        except ValueError:
            n_blocks = None
        if n_blocks is not None:
            n_blocks = max(0, min(detect_dit_blocks(dit_path) or 28, n_blocks))
            return n_blocks, n_blocks * per_block_gb, "ANIMA_GC_SKIP_BLOCKS override"

    if per_block_gb <= 0:
        return 0, 0.0, "auto (safe)"
    # Larger DiT variants (2.9B = 40 blocks vs 2B = 28) carry roughly
    # 0.15GB of extra BF16 weights per additional block; subtract most
    # of that from the budget so total VRAM stays in the same range
    # (2.9B at 1024px/batch 1 -> N=1, expected around 10GB on 12GB).
    # Lower resolutions use far less activation memory, so part of the
    # budget is handed back there.
    blocks = detect_dit_blocks(dit_path) if dit_path else None
    extra_weight_gb = max(0, (blocks or 28) - 28) * 0.10
    handback_gb = max(0.0, 1.0 - min(area_ratio, 1.0)) * 2.6 if extra_weight_gb else 0.0
    budget_gb = max(0.0, 2.6 - extra_weight_gb + handback_gb)
    n_blocks = int(budget_gb // per_block_gb)
    n_blocks = max(0, min(14, n_blocks))
    source = f"auto (~{budget_gb:.1f}GB budget"
    source += f", {blocks} blocks)" if blocks else ")"
    return n_blocks, n_blocks * per_block_gb, source


def caption_prefix_enabled(trigger_enabled=None):
    """Whether to pass caption_prefix (the trigger word) to sd-scripts.

    The bundled sd-scripts 0.10.5 had a bug where caption_prefix was not
    applied when text encoder outputs were cached, so the trigger word was
    effectively never prepended to training captions (unless it was already
    in the caption .txt files). Upstream fixed this in 0.12.1. To keep the
    training behavior identical to the bundled version after updating
    sd-scripts, caption_prefix is NOT passed by default. The trigger word
    is still used as the project/output name and is still prepended to the
    preview sample prompt, exactly as before.

    Set ANIMA_APPLY_CAPTION_PREFIX=1 (before launching TrainFlow) to opt
    into the fixed upstream behavior, where the trigger word is prepended
    to every training caption. Note that if the caption .txt files already
    contain the trigger word, it will then appear twice.
    """
    if trigger_enabled is not None:
        return bool(trigger_enabled)
    return os.environ.get("ANIMA_APPLY_CAPTION_PREFIX", "0") == "1"


def resolve_torch_compile():
    """Whether to enable per-block torch.compile for this training run.

    Opt-in only: set ANIMA_COMPILE=1 (before launching TrainFlow). The
    default (unset, or any other value) leaves the training config
    completely unchanged. Per-block torch.compile is implemented upstream
    (sd-scripts >= 0.11.1, library/compile_utils.py) and needs Triton
    (triton-windows on Windows) installed in this same python_embeded.

    TrainFlow and the trainer subprocess share python_embeded, so checking
    whether the triton package is findable from here is a valid pre-check
    for the trainer. find_spec only locates the package without importing
    it; if it is missing, compile is disabled with a warning instead of
    letting the trainer fail later. A present-but-broken Triton install
    can still fail inside the trainer; unset ANIMA_COMPILE to fall back.

    Returns (enabled, log_message_or_None).
    """
    if os.environ.get("ANIMA_COMPILE", "0") != "1":
        return False, None
    import importlib.util
    try:
        triton_spec = importlib.util.find_spec("triton")
    except Exception:
        triton_spec = None
    if triton_spec is None:
        return False, (
            "⚠️ torch.compile requested (ANIMA_COMPILE=1) but triton is not "
            "installed in python_embeded; continuing WITHOUT torch.compile. "
            "Install triton-windows (see README) to enable it."
        )
    return True, (
        "⚡ torch.compile enabled (ANIMA_COMPILE=1): per-block compile, "
        "first epoch will be slower due to compilation"
    )

def analyze_dataset_resolution(dataset_path: str) -> Tuple[int, int]:
    path = Path(dataset_path)
    if not path.exists(): return 512, 768

    valid_exts = IMAGE_EXTS
    image_files = [f for f in path.glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
    if not image_files: return 512, 768

    max_area = 0
    max_side = 0

    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                max_area = max(max_area, w * h)
                max_side = max(max_side, w, h)
        except Exception: continue

    # Calculate the side of the square that covers the area of the largest bucket
    # If the largest is 512x768, this yields 640.
    base_res = int(math.ceil(math.sqrt(max_area) / 64.0) * 64)
    max_bucket = int(math.ceil(max_side / 64.0) * 64)

    return base_res, max_bucket


def create_sample_prompts(project_name, trigger_word, pos_prompt, neg_prompt, width, height, steps_gen, cfg, seed, out_dir, trigger_enabled=False):
    prompt_path = out_dir / f"{project_name}_prompts.txt"
    trigger = trigger_word.strip() if trigger_enabled else ""
    user_prompt = pos_prompt.strip().replace("\n", " ")
    
    if trigger and not user_prompt.startswith(trigger):
        actual_pos = f"{trigger}, {user_prompt}" if user_prompt else trigger
    else:
        actual_pos = user_prompt if user_prompt else trigger

    actual_neg = neg_prompt.strip().replace("\n", " ")
    prompt_str = f"{actual_pos} --n {actual_neg} --w {int(width)} --h {int(height)} --l {float(cfg)} --s {int(steps_gen)} --d {int(seed)}"
    with open(prompt_path, "w", encoding="utf-8") as f: f.write(prompt_str)
    return str(prompt_path)

def _link_or_copy(src, dst):
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def invalidate_stale_te_cache(dataset_path, trigger_word, trigger_enabled=False):
    """Delete TE-output caches built under a different trigger condition.

    sd-scripts validates *_anima_te.npz caches by existence/keys only, not
    by caption content, so toggling Trigger Word (or changing the word
    while it is on) would silently reuse text-encoder outputs encoded
    without/with the old trigger. Record the caption_prefix actually
    applied in .anima_te_cache_trigger.json inside the dataset folder;
    when it changes, delete only the TE caches (latent caches are
    unaffected) so they are rebuilt. A missing marker means the caches
    predate this check and were built with no prefix (legacy behavior).
    Returns a log line, or None when nothing was deleted.
    """
    path = Path(dataset_path)
    if not path.is_dir():
        return None
    prefix = f"{trigger_word.strip()}, " if caption_prefix_enabled(trigger_enabled) and trigger_word.strip() else ""
    marker = path / ".anima_te_cache_trigger.json"
    previous = ""
    try:
        previous = json.loads(marker.read_text(encoding="utf-8")).get("caption_prefix", "")
    except Exception:
        previous = ""
    log_line = None
    if prefix != previous:
        deleted = failed = 0
        for cache in path.glob("*_anima_te.npz"):
            try:
                cache.unlink()
                deleted += 1
            except OSError:
                failed += 1
        log_line = f"🧹 Trigger condition changed: deleted {deleted} stale TE cache file(s); they will be rebuilt"
        if failed:
            log_line += f" ({failed} could not be deleted; remove *_anima_te.npz manually)"
    try:
        marker.write_text(json.dumps({"caption_prefix": prefix}), encoding="utf-8")
    except OSError:
        if log_line is None:
            log_line = "⚠️ Could not write .anima_te_cache_trigger.json in the dataset folder; delete *_anima_te.npz manually when toggling Trigger Word"
    return log_line


def create_dataset_toml(project_name, dataset_path, trigger_word, base_res, max_bucket, out_dir, max_steps, batch_size, grad_acc, trigger_enabled=False):
    """Build the dataset TOML, with optional per-image weights.

    Images whose filename starts with w2_..w5_ (e.g. w3_img01.png with
    w3_img01.txt) are trained that many times as often
    as unmarked images, via separate subsets with scaled num_repeats.
    Marked images are staged into weighted_dataset/wN folders under the
    project output dir as hardlinks (copies if hardlinking fails), so the
    original dataset folder is untouched. Returns (config_path, log_line).
    """
    config_path = out_dir / f"{project_name}_dataset.toml"
    # Legacy behavior (bundled sd-scripts 0.10.5): caption_prefix was not
    # applied to cached text encoder outputs, so the trigger word did not
    # enter training captions. Keep that by not passing caption_prefix at
    # all, unless ANIMA_APPLY_CAPTION_PREFIX=1 opts into the fixed
    # upstream behavior. See caption_prefix_enabled().
    if caption_prefix_enabled(trigger_enabled) and trigger_word.strip():
        prefix = f"{trigger_word.strip()}, "
    else:
        prefix = None

    path = Path(dataset_path)
    valid_exts = IMAGE_EXTS
    images = sorted(f for f in path.glob('*') if f.is_file() and f.suffix.lower() in valid_exts)

    groups = {}
    auto_images = []
    for img in images:
        if img.stem.startswith("wA_"):
            auto_images.append(img)
            continue
        m = re.search(r"^w([2-5])_", img.stem)
        weight = int(m.group(1)) if m else 1
        groups.setdefault(weight, []).append(img)

    auto_log = None
    if auto_images:
        # wA_ images get a weight that makes them ~8% of total training
        # exposure: w = p * other_weighted / ((1 - p) * M), clamped 1..10.
        try:
            target = float(os.environ.get("ANIMA_WEIGHT_TARGET_PCT", "8")) / 100.0
        except ValueError:
            target = 0.08
        target = min(max(target, 0.01), 0.5)
        other_weighted = sum(w * len(imgs) for w, imgs in groups.items())
        raw = target * other_weighted / ((1 - target) * len(auto_images)) if other_weighted else 1
        auto_weight = max(1, min(10, round(raw)))
        groups.setdefault(auto_weight, []).extend(auto_images)
        share = auto_weight * len(auto_images) / (other_weighted + auto_weight * len(auto_images)) * 100
        auto_log = f"wA_ x{len(auto_images)} -> weight {auto_weight} (~{share:.1f}% of training)"

    weighted_count = sum(w * len(imgs) for w, imgs in groups.items()) or 1
    effective_batch = int(batch_size) * int(grad_acc)
    base_repeats = max(1, math.ceil((int(max_steps) * effective_batch) / weighted_count))

    def subset(image_dir, repeats):
        return {
            "image_dir": Path(image_dir).resolve().as_posix(),
            "caption_extension": ".txt",
            "num_repeats": repeats,
            "caption_prefix": prefix,
            "keep_tokens": 1,
            "caption_dropout_rate": 0.05,
        }

    log_line = None
    if len(groups) == 1 and 1 in groups:
        subsets = [subset(dataset_path, base_repeats)]
        if auto_log:
            log_line = f"⚖️ {auto_log} (already at target share, no boost needed)"
    else:
        staging_root = out_dir.parent / "weighted_dataset"
        subsets = []
        for weight in sorted(groups):
            stage_dir = staging_root / f"w{weight}"
            stage_dir.mkdir(parents=True, exist_ok=True)
            wanted = set()
            for img in groups[weight]:
                for src in [img, img.with_suffix(".txt"),
                            img.with_name(img.stem + "_anima.npz"),
                            img.with_name(img.stem + "_anima_te.npz")]:
                    if src.is_file():
                        _link_or_copy(src, stage_dir / src.name)
                        wanted.add(src.name)
            for stale in stage_dir.iterdir():
                if stale.is_file() and stale.name not in wanted:
                    stale.unlink()
            subsets.append(subset(stage_dir, base_repeats * weight))
        summary = ", ".join(f"w{w}: {len(groups[w])} images" for w in sorted(groups))
        log_line = f"⚖️ Weighted dataset ({summary}); repeats scale with weight, total steps unchanged"
        if auto_log:
            log_line += f" | {auto_log}"

    dataset_config = {
        "general": {
            "enable_bucket": True,
            "min_bucket_reso": 256,
            "max_bucket_reso": max_bucket,
            "bucket_reso_steps": 64,
            "bucket_no_upscale": True
        },
        "datasets": [{
            "resolution": base_res,
            "subsets": subsets
        }]
    }
    with open(config_path, "w", encoding="utf-8") as f:
        toml.dump(dataset_config, f)
    return str(config_path), log_line


def create_training_toml(project_name, config_save_dir, actual_output_dir, rank, lr, optimizer, max_steps, save_steps, sample_steps, models, prompt_path, train_seed, batch_size, grad_acc, gc_skip_blocks=0, torch_compile=False):
    config_path = config_save_dir / f"{project_name}_training.toml"

    network_rank = int(rank)
    network_alpha = network_rank
    
    opt_args = ["weight_decay=0.01"]
    if optimizer == "Prodigy":
        scheduler = "constant"
        opt_args = ["decouple=True", "weight_decay=0.01", "d_coef=1.0", "use_bias_correction=True", "safeguard_warmup=True", "betas=0.9,0.99"]
    else:
        scheduler = "cosine"

    training_config = {
        "pretrained_model_name_or_path": Path(models["dit_path"]).resolve().as_posix(),
        "qwen3": Path(models["qwen_path"]).resolve().as_posix(),
        "vae": Path(models["vae_path"]).resolve().as_posix(),
        "network_module": HIDDEN_SETTINGS["network_module"],
        "network_dim": int(rank),
        "network_alpha": network_alpha,
        "network_train_unet_only": HIDDEN_SETTINGS["network_train_unet_only"],
        "gradient_checkpointing": HIDDEN_SETTINGS["gradient_checkpointing"],
        # Partial gradient checkpointing (upstream sd-scripts >= 0.13.0):
        # keep activations of the last N blocks instead of recomputing them.
        # N is estimated conservatively in estimate_gc_skip_blocks().
        "gradient_checkpointing_skip_blocks": int(gc_skip_blocks),
        # TF32 for FP32 matmuls (upstream sd-scripts). VRAM-neutral; numerics
        # are not bit-identical to full FP32, but the difference is at
        # rounding-error level for the parts that still run in FP32.
        "cuda_allow_tf32": True,
        "max_grad_norm": 1.0,
        "learning_rate": float(lr),
        "optimizer_type": optimizer,
        "optimizer_args": opt_args,
        "lr_scheduler": scheduler,
        "max_train_steps": int(max_steps),
        "train_batch_size": int(batch_size),
        "gradient_accumulation_steps": int(grad_acc),
        "mixed_precision": HIDDEN_SETTINGS["mixed_precision"],
        "output_dir": actual_output_dir.resolve().as_posix(),
        "output_name": project_name,
        "sample_sampler": "euler",
        "timestep_sampling": HIDDEN_SETTINGS["timestep_sampling"],
        "discrete_flow_shift": HIDDEN_SETTINGS["discrete_flow_shift"],
        "sigmoid_scale": HIDDEN_SETTINGS["sigmoid_scale"],
        "weighting_scheme": HIDDEN_SETTINGS["weighting_scheme"],
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "cache_text_encoder_outputs": True,
        "cache_text_encoder_outputs_to_disk": True,
        "attn_mode": "sdpa",
        "save_model_as": "safetensors",
        "save_precision": "bf16",
        "max_data_loader_n_workers": HIDDEN_SETTINGS["max_data_loader_n_workers"],
        # Image-only 2D Qwen-Image VAE (upstream sd-scripts): roughly 2x
        # faster encode/decode at about 1/3 of the peak VRAM, with latents
        # numerically equivalent to the 3D VAE for single images.
        # vae_chunk_size / vae_disable_cache are intentionally no longer
        # set: with the 2D VAE the chunk size has little further effect on
        # the memory peak and vae_disable_cache is a no-op (there is no
        # temporal cache), per the upstream Anima training documentation.
        "qwen_image_vae_2d": True,
        "seed": int(train_seed),
    }

    # 0 is NOT a valid value for these: sd-scripts evaluates `global_step % n` and
    # `steps % n`, so a 0 crashes with ZeroDivisionError at the first step. Only
    # write the key when the user actually wants periodic previews/checkpoints.
    if int(sample_steps) > 0:
        training_config["sample_every_n_steps"] = int(sample_steps)
    if int(save_steps) > 0:
        training_config["save_every_n_steps"] = int(save_steps)
    if torch_compile:
        # Per-block torch.compile (upstream sd-scripts, Anima only).
        # compile_dynamic is intentionally not set: "true" would require
        # the MSVC C++ compiler on Windows, and bucket-shape
        # recompilation in the first epoch is acceptable instead.
        training_config.update({
            "compile": True,
            "compile_mode": "default",
            "compile_cache_size_limit": 32,
        })
    training_config["sample_prompts"] = Path(prompt_path).resolve().as_posix()
    with open(config_path, "w", encoding="utf-8") as f: toml.dump(training_config, f)
    return str(config_path)


def get_latest_images(sample_dir):
    if not sample_dir.exists(): return []
    images = glob.glob(str(sample_dir / "*.png")) + glob.glob(str(sample_dir / "*.jpg")) + glob.glob(str(sample_dir / "*.webp"))
    images.sort(key=os.path.getmtime, reverse=True)
    
    return [(img, Path(img).name) for img in images[:MAX_GALLERY_IMAGES]]


# ==========================================
# CROPPER CLASS (U2Net Head-First + Buckets)
# ==========================================
class SmartCropper:
    def __init__(self) -> None:
        self.session: rt.InferenceSession | None = None
        self.model_path: Path = ROOT / "models" / "u2net" / "u2net.onnx"

    def load_model(self) -> str:
        if self.session is not None: 
            return "Already loaded"
        providers = [('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']
        self.session = rt.InferenceSession(str(self.model_path), providers=providers)
        return "GPU" if "CUDA" in self.session.get_providers()[0] else "CPU"

    def get_valid_buckets(self, side_min: int, side_max: int) -> List[Tuple[int, int]]:
        s_min, s_max = int(side_min), int(side_max)
        buckets = {(s_min, s_min)} 
        for s in range(s_min + 64, s_max + 64, 64):
            buckets.add((s_min, s))
            buckets.add((s, s_min))
        return sorted(list(buckets), key=lambda x: (x[0] * x[1]))

    def get_best_bucket(self, w: int, h: int, buckets: List[Tuple[int, int]]) -> Tuple[Tuple[int, int], str]:
        orig_ar = w / h
        log_orig = math.log(orig_ar)
        best_b = buckets[0]
        min_diff = float('inf')
        
        for b in buckets:
            b_ar = b[0] / b[1]
            diff = abs(math.log(b_ar) - log_orig)
            if diff < min_diff:
                min_diff = diff
                best_b = b
        
        reason = f"AR: {orig_ar:.2f} -> {best_b[0]/best_b[1]:.2f}"
        return best_b, reason

    def process_image(self, original_img: np.ndarray, tw: int, th: int) -> np.ndarray:
        h_orig, w_orig = original_img.shape[:2]
        
        if abs((w_orig / h_orig) - (tw / th)) < 0.01:
            return cv2.resize(original_img, (tw, th), interpolation=cv2.INTER_AREA)

        low_res_scale = 1024 / max(h_orig, w_orig)
        img_sm = cv2.resize(original_img, (int(w_orig*low_res_scale), int(h_orig*low_res_scale)), interpolation=cv2.INTER_AREA)
        
        input_size = 320
        img_inp = cv2.resize(img_sm, (input_size, input_size), interpolation=cv2.INTER_AREA)
        img_inp = img_inp.astype(np.float32) / 255.0
        img_inp -= [0.485, 0.456, 0.406]
        img_inp /= [0.229, 0.224, 0.225]
        input_tensor = np.expand_dims(np.transpose(img_inp, (2, 0, 1)), 0)
        
        mask = self.session.run(None, {self.session.get_inputs()[0].name: input_tensor})[0][0][0]
        mask = cv2.resize(mask, (img_sm.shape[1], img_sm.shape[0]))
        
        y_idx, x_idx = np.where(mask > 0.15)
        if len(y_idx) > 0:
            top_y = int(np.min(y_idx) / low_res_scale)
            center_x = int(np.mean(x_idx) / low_res_scale)
        else:
            top_y, center_x = h_orig // 4, w_orig // 2

        scale = max(tw / w_orig, th / h_orig)
        cw, ch = int(tw / scale), int(th / scale)
        y1 = max(0, min(top_y - int(ch * 0.05), h_orig - ch))
        x1 = max(0, min(center_x - cw // 2, w_orig - cw))

        return cv2.resize(original_img[y1:y1+ch, x1:x1+cw], (tw, th), interpolation=cv2.INTER_AREA)

    def unload_model(self) -> None:
        self.session = None

smart_cropper = SmartCropper()

def generate_bucket_summary(bucket_counts: dict) -> List[str]:
    """Generates a nicely formatted text report on image distribution."""
    if not bucket_counts:
        return []
        
    lines = ["", "📊 Bucket Distribution Summary:"]
    total = 0
    # Sort keys (WxH tuples) by area for pretty printing
    for bkt in sorted(bucket_counts.keys(), key=lambda x: x[0] * x[1]):
        count = bucket_counts[bkt]
        total += count
        lines.append(f"  ├─ {bkt[0]}x{bkt[1]}: {count} images")
    lines.append(f"  └─ Total Dataset Size: {total} images")
    lines.append("")
    return lines

def run_smart_crop_ui(dataset_dir: str, side_min: float, side_max: float, current_logs: str) -> Generator[str, None, None]:
    log_lines = current_logs.split('\n') if current_logs else []
    path = Path(dataset_dir)
    
    if not dataset_dir or not path.exists():
        log_lines.append("❌ Error: Dataset path invalid!")
        yield "\n".join(log_lines)
        return

    backup_dir = path / "original_images"
    backup_dir.mkdir(parents=True, exist_ok=True)
    valid_exts = IMAGE_EXTS
    out_fmt = output_image_format()
    if out_fmt == "jxl" and not _JXL_AVAILABLE:
        log_lines.append("❌ Error: ANIMA_TRAIN_IMAGE_FORMAT=jxl needs "
                         "pillow-jxl-plugin (pip install pillow-jxl-plugin)")
        yield "\n".join(log_lines)
        return
    log_lines.append(f"🖼️ Output format: {out_fmt} "
                     "(ANIMA_TRAIN_IMAGE_FORMAT, lossless)")

    available_buckets = smart_cropper.get_valid_buckets(int(side_min), int(side_max))
    log_lines.append(f"📋 Buckets configured: {len(available_buckets)}")
    yield "\n".join(log_lines)

    # 1. Move new original images
    for f in path.glob('*'):
        if f.is_file() and f.suffix.lower() in valid_exts and f.parent != backup_dir:
            try:
                if f.suffix.lower() == f'.{out_fmt}':
                    with Image.open(f) as img:
                        if img.size in available_buckets:
                            continue
            except Exception: pass
            shutil.move(str(f), str(backup_dir / f.name))

    # 2. Task preparation (Idempotency + Statistics collection)
    originals = [f for f in backup_dir.glob('*') if f.suffix.lower() in valid_exts]
    tasks = []
    bucket_counts = {}
    skipped = 0

    for orig in originals:
        try:
            with Image.open(orig) as img:
                w, h = img.size
            (tw, th), reason = smart_cropper.get_best_bucket(w, h, available_buckets)
            out_p = path / f"{orig.stem}.{out_fmt}"
            
            if out_p.exists():
                with Image.open(out_p) as check:
                    if check.size == (tw, th):
                        skipped += 1
                        bucket_counts[(tw, th)] = bucket_counts.get((tw, th), 0) + 1
                        continue
            tasks.append((orig, out_p, tw, th))
        except Exception: continue

    if not tasks:
        log_lines.append(f"✅ All {skipped} images are already bucketed correctly.")
        log_lines.extend(generate_bucket_summary(bucket_counts))
        yield "\n".join(log_lines)
        return

    # 3. Multi-threaded inference
    try:
        log_lines.append(f"🚀 Model: {smart_cropper.load_model()}")
        log_lines.append(f"⚙️ Processing {len(tasks)} images (Skipped: {skipped})...")
        yield "\n".join(log_lines)

        processed = 0
        lock = threading.Lock()

        def worker(task_data: Tuple[Path, Path, int, int]) -> str | None:
            in_p, out_p, tw, th = task_data
            nonlocal processed
            try:
                img = read_image_bgr(in_p)
                if img is not None:
                    res = smart_cropper.process_image(img, tw, th)
                    write_image_bgr(out_p, res, out_fmt)
                
                with lock:
                    processed += 1
                    # Add successful crop to statistics
                    bucket_counts[(tw, th)] = bucket_counts.get((tw, th), 0) + 1
                return None
            except Exception as e:
                return f"⚠️ {in_p.name}: {str(e)}"

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(worker, t) for t in tasks]
            
            for future in as_completed(futures):
                err = future.result()
                if err: log_lines.append(err)
                
                if processed % 5 == 0 or processed == len(tasks):
                    msg = f"🔄 Progress: {processed}/{len(tasks)}"
                    if "Progress:" in log_lines[-1]: log_lines[-1] = msg
                    else: log_lines.append(msg)
                    yield "\n".join(log_lines)

        log_lines.append(f"✅ Done! Processed: {processed}")
        
    except Exception as e:
        log_lines.append(f"❌ Error: {str(e)}")
    finally:
        smart_cropper.unload_model()
        log_lines.extend(generate_bucket_summary(bucket_counts))
        yield "\n".join(log_lines)


# ==========================================
# TAGGER CLASS (WD14)
# ==========================================
class WDTagger:
    def __init__(self):
        self.model = None
        self.tag_names = []
        self.general_indexes = []
        self.character_indexes = []
        self.target_size = 448
        self.model_dir = ROOT / "models" / "wd-eva02-large-tagger-v3"
        self.model_path = self.model_dir / "model.onnx"
        self.csv_path = self.model_dir / "selected_tags.csv"
        self.kaomojis = ["0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||"]

    def load_model(self):
        if self.model is not None:
            return "Already loaded"
            
        if not self.model_path.exists() or not self.csv_path.exists():
            raise FileNotFoundError(f"Model or CSV not found in {self.model_dir}.")

        df = pd.read_csv(self.csv_path)
        name_series = df["name"].map(lambda x: str(x).replace("_", " ") if pd.notna(x) and str(x) not in self.kaomojis else str(x))
        self.tag_names = name_series.tolist()
        self.general_indexes = list(np.where(df["category"] == 0)[0])
        self.character_indexes = list(np.where(df["category"] == 4)[0])

        providers = [
            ('CUDAExecutionProvider', {
                'device_id': 0,
                'arena_extend_strategy': 'kNextPowerOfTwo',
                'cudnn_conv_algo_search': 'EXHAUSTIVE',
                'do_copy_in_default_stream': True,
            }),
            'CPUExecutionProvider',
        ]
        
        self.model = rt.InferenceSession(str(self.model_path), providers=providers)
        current_provider = self.model.get_providers()[0]
        return "GPU (CUDA)" if "CUDA" in current_provider else "CPU (Slow Mode)"

    def preprocess(self, image):
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image.convert("RGBA"))
        image = canvas.convert("RGB")
        max_dim = max(image.size)
        pad_left = (max_dim - image.size[0]) // 2
        pad_top = (max_dim - image.size[1]) // 2
        padded_image = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        padded_image.paste(image, (pad_left, pad_top))
        if max_dim != self.target_size:
            padded_image = padded_image.resize((self.target_size, self.target_size), Image.BICUBIC)
        image_array = np.asarray(padded_image, dtype=np.float32)
        image_array = image_array[:, :, ::-1] # BGR
        return np.expand_dims(image_array, axis=0)

    def predict(self, image, gen_thresh, char_thresh):
        image_array = self.preprocess(image)
        input_name = self.model.get_inputs()[0].name
        outputs = self.model.run(None, {input_name: image_array})
        preds = outputs[0][0]
        
        general_tags = [self.tag_names[i] for i in self.general_indexes if i < len(preds) and preds[i] > gen_thresh]
        char_tags = [self.tag_names[i] for i in self.character_indexes if i < len(preds) and preds[i] > char_thresh]
        
        char_tags = [char.replace("(", r"\(").replace(")", r"\)") for char in char_tags]
        general_tags = sorted(general_tags, key=lambda x: preds[self.tag_names.index(x)], reverse=True)
        
        final_list = []
        if char_tags: final_list.append(", ".join(char_tags))
        if general_tags: final_list.append(", ".join(general_tags).replace("(", r"\(").replace(")", r"\)"))
        return ", ".join(final_list)

    def unload_model(self):
        import gc
        import torch
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()    

wd_tagger = WDTagger()

# ==========================================
# GUI EXECUTOR FUNCTIONS
# ==========================================

def run_auto_tagging(dataset_dir, gen_thresh, char_thresh, overwrite, current_logs):
    log_lines = current_logs.split('\n') if current_logs else []
    
    if not dataset_dir or not os.path.exists(dataset_dir):
        log_lines.append("❌ Tagger Error: Dataset path invalid!")
        yield "\n".join(log_lines)
        return

    valid_exts = IMAGE_EXTS
    all_files = [f for f in Path(dataset_dir).glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
    
    image_files = []
    skipped = 0
    for f in all_files:
        if f.with_suffix('.txt').exists() and not overwrite:
            skipped += 1
        else:
            image_files.append(f)

    if not image_files and skipped == 0:
        log_lines.append("❌ Tagger Error: No images found!")
        yield "\n".join(log_lines)
        return
        
    if not image_files and skipped > 0:
        log_lines.append(f"ℹ️ All images already have captions. Skipped: {skipped}")
        yield "\n".join(log_lines)
        return

    log_lines.append(f"🏷️ Initializing WD-Tagger (Multi-threaded)...")
    yield "\n".join(log_lines)
    
    try:
        mode = wd_tagger.load_model()
        log_lines.append(f"🚀 Model loaded using: {mode}")
        log_lines.append(f"⚙️ Processing {len(image_files)} images in 4 threads... (Skipped: {skipped})")
        yield "\n".join(log_lines)

        processed_count = 0
        total_to_process = len(image_files)
        lock = threading.Lock()

        def process_single_image(img_path):
            nonlocal processed_count
            try:
                with Image.open(img_path) as img:
                    tags = wd_tagger.predict(img, gen_thresh, char_thresh)
                with open(img_path.with_suffix('.txt'), 'w', encoding='utf-8') as f:
                    f.write(tags)
                with lock:
                    processed_count += 1
                return None
            except Exception as e:
                return f"⚠️ Error {img_path.name}: {str(e)}"

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(process_single_image, path) for path in image_files]
            
            for future in as_completed(futures):
                error_msg = future.result()
                if error_msg: log_lines.append(error_msg)
                
                if processed_count % 5 == 0 or processed_count == total_to_process:
                    msg = f"🔄 Tag Progress: {processed_count}/{total_to_process} images."
                    if "Tag Progress:" in log_lines[-1]: log_lines[-1] = msg
                    else: log_lines.append(msg)
                    yield "\n".join(log_lines)

        log_lines.append(f"✅ Tagging complete! Processed: {processed_count} | Skipped: {skipped}")
        
    except Exception as e:
        log_lines.append(f"❌ Critical Tagger Error: {str(e)}")
        
    finally:
        wd_tagger.unload_model()
        log_lines.append("🧹 VRAM cleared.")
        yield "\n".join(log_lines)


def open_dataset_folder_ui(dataset_dir, current_logs):
    log_lines = current_logs.split('\n') if current_logs else []
    if not dataset_dir or not os.path.exists(dataset_dir):
        log_lines.append("❌ Error: Dataset path invalid or empty!")
        return "\n".join(log_lines)
    
    target_dir = Path(dataset_dir)
    if platform.system() == "Windows": os.startfile(target_dir)
    else: subprocess.Popen(["xdg-open", str(target_dir)])
    
    log_lines.append(f"📁 Opened Dataset folder.")
    return "\n".join(log_lines)


# ==========================================
# TRAINING SESSION (decoupled from the web UI)
# ==========================================
# The trainer subprocess is NOT read from inside the Gradio generator anymore.
#
# Old behaviour (the freeze the user reported):
#   the generator did `for line in iter(proc.stdout.readline, "")` and yielded the
#   whole log on every single line. The generator only advances while the browser
#   keeps consuming it, so as soon as the tab was hidden/reloaded/slow, or the
#   Gradio queue pushed back, nothing drained the child's stdout pipe. The pipe
#   buffer (64 KB on Windows) fills up, the child blocks forever inside write()
#   and the step counter just stops - no traceback, no error, GPU idle.
#   On top of that the global `training_process` was set to None on generator
#   exit, so the zombie became unreachable and the next "Start Training" happily
#   stacked a second job on the same GPU.
#
# New behaviour:
#   a dedicated daemon thread always drains stdout into a rolling buffer, while
#   the Gradio generator only *polls* that buffer. Killing the browser tab can no
#   longer stall training, and reloading the page re-attaches to the live session.

TRAIN_SESSION = None


def _kill_process_tree(pid):
    """Kill a process together with its children (taskkill /T on Windows)."""
    if not pid:
        return
    if platform.system() == "Windows":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                timeout=20,
            )
            return
        except Exception:
            pass  # fall through to psutil
    try:
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            try: child.kill()
            except psutil.NoSuchProcess: pass
        try: parent.kill()
        except psutil.NoSuchProcess: pass
    except psutil.NoSuchProcess:
        pass


def find_stray_trainers() -> List[psutil.Process]:
    """Leftover trainer processes (accelerate -> anima_train_network.py).

    A leftover silently keeps VRAM occupied and makes the next run look 2x slower
    or freeze outright, which is why stale processes have to be cleaned up.
    """
    strays = []
    own_pid = os.getpid()
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            if proc.pid == own_pid:
                continue
            cmdline = proc.info.get("cmdline") or []
            joined = " ".join(cmdline)
            if "anima_train_network.py" in joined or "anima_train.py" in joined:
                strays.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return strays


class TrainingSession:
    """Owns the trainer subprocess and its log buffer, independent of the UI."""

    def __init__(self, sample_dir: Path):
        self.sample_dir = sample_dir
        self.process = None
        self.log_lines = deque(maxlen=MAX_LOG_LINES)
        self.log_file = None
        self.stopping = False
        self.returncode = None
        self.started_at = time.time()
        self.last_output_at = time.time()
        self._lock = threading.Lock()
        self._reader = None

    # ---------- state ----------
    def is_alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def log(self, line: str):
        self._push(line)

    def _push(self, line: str, to_file: bool = True):
        with self._lock:
            self.last_output_at = time.time()
            # drop a trailing "still alive" marker, real output replaced it
            while self.log_lines and self.log_lines[-1].startswith("⏳"):
                self.log_lines.pop()
            # tqdm writes one line per step: keep only the newest one in the box
            if "steps:" in line and STEP_RE.search(line) and self.log_lines and self.log_lines[-1].startswith("steps:"):
                self.log_lines[-1] = line
            else:
                self.log_lines.append(line)
            if to_file and self.log_file is not None:
                try:
                    self.log_file.write(line + "\n")
                    self.log_file.flush()
                except Exception:
                    pass

    def snapshot(self):
        """Return (log text, gallery images) for the current state."""
        now = time.time()
        silent_for = now - self.last_output_at
        with self._lock:
            if self.is_alive() and silent_for > STALL_WARN_SECONDS:
                msg = (
                    f"⏳ Trainer is alive, no output for {int(silent_for // 60)} min "
                    f"(sampling / saving / slow step) - still working"
                )
                while self.log_lines and self.log_lines[-1].startswith("⏳"):
                    self.log_lines.pop()
                self.log_lines.append(msg)
            log_text = "\n".join(self.log_lines)
        return log_text, get_latest_images(self.sample_dir)

    # ---------- lifecycle ----------
    def start(self, cmd, env, cwd, log_path: Path, first_lines: List[str]):
        with self._lock:
            self.log_lines.extend(first_lines)
        try:
            self.log_file = open(log_path, "a", encoding="utf-8", errors="ignore")
            self.log_file.write("\n\n===== run %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
            for ln in first_lines:
                self.log_file.write(ln + "\n")
            self.log_file.flush()
        except Exception:
            self.log_file = None

        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            universal_newlines=True,
            bufsize=1,
            cwd=str(cwd),
            env=env,
            encoding="utf-8",
            errors="ignore",
        )
        self.started_at = self.last_output_at = time.time()
        self._reader = threading.Thread(target=self._read_loop, name="trainer-stdout", daemon=True)
        self._reader.start()

    def _read_loop(self):
        """Always drain stdout. Blocks on readline, never on the browser."""
        proc = self.process
        try:
            for raw in iter(proc.stdout.readline, ""):
                line = raw.replace("\r", "").strip()
                if not line:
                    continue
                if any(skip_word in line for skip_word in LOG_BLACKLIST):
                    continue
                self._push(line)
        except Exception as exc:
            self._push(f"❌ Log reader error: {exc}")
        finally:
            try: proc.stdout.close()
            except Exception: pass
            try:
                self.returncode = proc.wait(timeout=10)
            except Exception:
                self.returncode = proc.poll()
            with self._lock:
                self.last_output_at = time.time()

    def stop(self) -> str:
        if self.process is None:
            return "ℹ️ Not running."
        if not self.is_alive():
            self.cleanup_files()
            return "ℹ️ Process already finished."
        self.stopping = True
        self.log("🛑 Stopping training... (clearing VRAM)")
        _kill_process_tree(self.process.pid)
        try:
            self.process.wait(timeout=20)
        except Exception:
            pass
        # make sure nothing survived (accelerate children / dataloader workers)
        for stray in find_stray_trainers():
            _kill_process_tree(stray.pid)
        self.cleanup_files()
        self.log("🛑 Training stopped. VRAM should be free now.")
        return "🛑 Training stopped. VRAM should be free now."

    def cleanup_files(self):
        with self._lock:
            if self.log_file is not None:
                try: self.log_file.close()
                except Exception: pass
                self.log_file = None


@atexit.register
def _shutdown_training_session():
    """Never leave an orphaned trainer behind that keeps the GPU busy."""
    if TRAIN_SESSION is not None and TRAIN_SESSION.is_alive():
        try:
            TRAIN_SESSION.stop()
        except Exception:
            pass


# ==========================================
# TRAINING FUNCTIONS
# ==========================================

def auto_ema_save_steps(total_steps):
    """Save interval targeting ~30 checkpoints for Post-Hoc EMA."""
    try:
        total = int(total_steps)
    except (TypeError, ValueError):
        total = 0
    raw = total / 30 if total > 0 else 150
    nice = [25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500]
    best = min(nice, key=lambda v: abs(v - raw))
    return max(50, min(500, best))


def ema_ui_update(enabled, total_steps, manual_save_steps):
    """Sync Save/sigma fields with the Post-Hoc EMA checkbox."""
    if enabled:
        return (
            gr.update(value=auto_ema_save_steps(total_steps), interactive=False),
            gr.update(interactive=True),
            manual_save_steps,
        )
    return (
        gr.update(value=int(manual_save_steps or 300), interactive=True),
        gr.update(interactive=False),
        manual_save_steps,
    )


def run_post_hoc_ema(project_out_dir, project_name, sigma_rel=0.2):
    """Merge all checkpoints of a finished run with Post-Hoc EMA.

    Runs automatically after a successful training (single or queue job).
    Set ANIMA_POST_HOC_EMA=0 to disable. Returns a log line.
    """
    if os.environ.get("ANIMA_POST_HOC_EMA", "1") == "0":
        return None, None
    tool = TRAIN_DIR / "networks" / "lora_post_hoc_ema.py"
    if not tool.is_file():
        return "⚠️ Post-Hoc EMA skipped: lora_post_hoc_ema.py not found (sd-scripts v0.13.1 required).", None
    ckpts = [f for f in project_out_dir.glob("*.safetensors")
             if not re.search(r"_ema(_latest)?(_s\d+)?$", f.stem)]
    ckpts.sort(key=lambda f: f.stat().st_mtime)
    step_ckpts = [f for f in ckpts if re.search(r"-step\d+$", f.stem)]
    if len(step_ckpts) >= 2:
        ckpts = step_ckpts  # bare final file duplicates the last step
    if len(ckpts) < 2:
        return f"⚠️ Post-Hoc EMA skipped: only {len(ckpts)} checkpoint(s) found.", None
    out = project_out_dir / f"{project_name}_ema_s{int(round(float(sigma_rel) * 100)):03d}.safetensors"
    cmd = [str(PORTABLE_PYTHON.resolve()), str(tool.resolve())] + [str(f.resolve()) for f in ckpts] + [
        "--output_file", str(out.resolve()), "--sigma_rel", str(sigma_rel), "--no_sort",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    except Exception as e:
        return f"⚠️ Post-Hoc EMA failed to run: {e}", None
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        return "⚠️ Post-Hoc EMA failed: " + " / ".join(tail), None
    return f"🧬 Post-Hoc EMA (sigma_rel={sigma_rel}) merged {len(ckpts)} checkpoints -> {out.name}", out




def auto_steps_value(dataset_path, train_purpose, batch_size, grad_acc):
    """Auto steps from dataset image count; None if not computable."""
    if not dataset_path or not os.path.exists(dataset_path):
        return None
    exts = IMAGE_EXTS
    files = [f for f in Path(dataset_path).glob('*')
             if f.is_file() and f.suffix.lower() in exts]
    if not files:
        return None
    # Weighted count: w2_-w5_ prefixes count as their weight; wA_ gets
    # the same auto weight create_dataset_toml assigns (~8% exposure).
    groups, auto_n = {}, 0
    for f in files:
        if f.stem.startswith("wA_"):
            auto_n += 1
            continue
        m = re.match(r"w([2-5])_", f.stem)
        w = int(m.group(1)) if m else 1
        groups[w] = groups.get(w, 0) + 1
    count = sum(w * n for w, n in groups.items())
    if auto_n:
        try:
            target = float(os.environ.get("ANIMA_WEIGHT_TARGET_PCT", "8")) / 100
        except ValueError:
            target = 0.08
        target = min(0.5, max(0.01, target))
        raw = target * count / ((1 - target) * auto_n) if count else 1
        count += max(1, min(10, round(raw))) * auto_n
    eff = max(1, int(batch_size or 1) * int(grad_acc or 1))
    ep, lo, hi = {'Style(ep=8)': (8, 2700, None),
                  'Chara(ep=14)': (14, 1500, 4500),
                  'Costume(ep=10)': (10, 1500, 4000),
                  'Pose(ep=10)': (10, 1500, 4000)}.get(train_purpose, (8, 2700, None))
    raw = round(count * ep / eff / 50) * 50
    return int(max(lo, raw if hi is None else min(hi, raw)))

def start_training(trigger_word, dataset_path, dit_p, qwen_p, vae_p, rank, lr, optimizer, t_steps, save_steps, sample_steps, pos, neg, w, h, s_steps_gen, s_cfg, s_seed, train_seed, batch_size, grad_acc, ema_enabled=True, ema_sigma_rel=0.2, trigger_enabled=False, auto_enabled=False, train_purpose="Style(ep=8)"):
    global TRAIN_SESSION

    # Re-attach FIRST: the page may have been reloaded while a run is going on, and
    # in that case the form values must not be re-validated or re-submitted.
    if TRAIN_SESSION is not None and TRAIN_SESSION.is_alive():
        # The page was reloaded / the tab was switched while training kept going.
        # Re-attach to the live session instead of refusing or, worse, starting a
        # second job on the same GPU.
        session = TRAIN_SESSION
        session.log("🔁 Re-attached to the training that is already running.")
        last_text, last_key = None, None
        while session.is_alive():
            text, images = session.snapshot()
            key = tuple(name for _, name in images)
            if text != last_text or key != last_key:
                last_text, last_key = text, key
                yield text, (images if key else gr.update())
            time.sleep(UI_POLL_SECONDS)
        text, images = session.snapshot()
        yield text, images
        return

    if auto_enabled:
        _auto = auto_steps_value(dataset_path, train_purpose, batch_size, grad_acc)
        if _auto:
            t_steps = _auto
    if ema_enabled:
        try:
            ema_sigma_rel = float(ema_sigma_rel)
        except (TypeError, ValueError):
            ema_sigma_rel = -1
        if not (0.01 <= ema_sigma_rel <= 1.0):
            yield "❌ sigma_rel must be between 0.01 and 1.0.", gr.update()
            return
        save_steps = auto_ema_save_steps(t_steps)

    model_errors = []
    if not dit_p or not os.path.isfile(dit_p): model_errors.append(f"❌ DiT file not found: {dit_p}")
    if not qwen_p or not os.path.isfile(qwen_p): model_errors.append(f"❌ Qwen3 file not found: {qwen_p}")
    if not vae_p or not os.path.isfile(vae_p): model_errors.append(f"❌ VAE file not found: {vae_p}")
    
    dataset_errors = []
    if not dataset_path or not os.path.exists(dataset_path): 
        dataset_errors.append(f"❌ Dataset path not found: {dataset_path}")
    else:
        valid_exts = IMAGE_EXTS
        dataset_path_obj = Path(dataset_path)
        image_files = [f for f in dataset_path_obj.glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
        
        if not image_files:
            dataset_errors.append(f"❌ No valid images found in the dataset path.")
        else:
            # Check for missing text files (captions)
            missing_captions = [img.name for img in image_files if not img.with_suffix('.txt').exists()]
            if missing_captions:
                dataset_errors.append(f"❌ Error: Found {len(missing_captions)} images without .txt captions. Please use the 'Auto-Caption Dataset' tool first.")
            
            # Check for oversized images
            oversized_images = []
            for img_path in image_files:
                try:
                    with Image.open(img_path) as img:
                        w_img, h_img = img.size
                        if w_img >= 2048 or h_img >= 2048:
                            oversized_images.append(img.name)
                except Exception:
                    pass
            
            if oversized_images:
                dataset_errors.append(f"❌ Error: Found {len(oversized_images)} images that are too large (>= 2048px). Please use the 'Smart Aspect Ratio Bucketing' tool to resize them before training.")

    if model_errors or dataset_errors:
        full_error = ""
        if model_errors:
            full_error += "\n".join(model_errors)
            full_error += "\n\n⚠️ ERROR: Please check and set the correct model paths in the section:\n'🔧 Paths to Models <- Set Once'\n\n"
        if dataset_errors:
            full_error += "\n".join(dataset_errors)
            
        yield full_error.strip(), gr.update()
        return

    if not torch.cuda.is_available():
        cuda_error = (
            "❌ ERROR: NVIDIA GPU not detected or CUDA drivers are not installed!\n\n"
            "Technical details:\n"
            "- PyTorch cannot initialize CUDA.\n"
            "- Training on CPU is extremely slow and is not supported by this script.\n\n"
            "Please update your NVIDIA drivers and restart the app."
        )
        yield cuda_error, gr.update()
        return

    project_name = re.sub(r'[^a-zA-Z0-9]', '_', trigger_word.strip()).strip('_') or "untitled"

    project_out_dir = OUTPUT_BASE / project_name
    sample_dir = project_out_dir / "sample"
    project_configs_dir = project_out_dir / "configs"

    for d in [project_out_dir, sample_dir, project_configs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    log_lines = [f"🚀 Preparing: {project_name}..."]

    yield "\n".join(log_lines), gr.update()

    # A leftover trainer from a killed run keeps VRAM busy and makes the new run
    # freeze or crawl, so clean the GPU before starting.
    strays = find_stray_trainers()
    if strays:
        pids = ", ".join(str(p.pid) for p in strays)
        log_lines.append(f"🧹 Killing leftover trainer process(es) from a previous run: {pids}")
        yield "\n".join(log_lines), gr.update()
        for stray in strays:
            _kill_process_tree(stray.pid)
        time.sleep(3)

    log_lines.append(f"🔍 Analyzing dataset images...")
    base_res, max_bucket = analyze_dataset_resolution(dataset_path)
    log_lines.append(f"📐 Auto-Resolution Set: Base {base_res}px, Max Bucket {max_bucket}px")

    models = {"dit_path": dit_p, "qwen_path": qwen_p, "vae_path": vae_p}
    prompt_path = create_sample_prompts(project_name, trigger_word, pos, neg, w, h, s_steps_gen, s_cfg, s_seed, project_configs_dir, trigger_enabled)
    te_cache_log = invalidate_stale_te_cache(dataset_path, trigger_word, trigger_enabled)
    if te_cache_log:
        log_lines.append(te_cache_log)
    dataset_toml, weight_log = create_dataset_toml(project_name, dataset_path, trigger_word, base_res, max_bucket, project_configs_dir, t_steps, batch_size, grad_acc, trigger_enabled)
    if weight_log:
        log_lines.append(weight_log)
    if caption_prefix_enabled(trigger_enabled):
        log_lines.append("🏷️ Trigger ON: trigger word is prepended to training captions and preview/EMA prompts")
    else:
        log_lines.append("🏷️ Trigger OFF: project name only; not prepended to training captions or preview/EMA prompts")
    gc_skip_blocks, gc_extra_gb, gc_source = estimate_gc_skip_blocks(base_res, batch_size, dit_path=dit_p)
    log_lines.append(f"🧱 {dit_model_label(dit_p)}")
    log_lines.append(
        f"⚡ Partial gradient checkpointing: skip_blocks={gc_skip_blocks} ({gc_source}), "
        f"estimated extra VRAM ~{gc_extra_gb:.2f}GB"
    )
    torch_compile, compile_log = resolve_torch_compile()
    if compile_log:
        log_lines.append(compile_log)
    training_toml = create_training_toml(project_name, project_configs_dir, project_out_dir, rank, lr, optimizer, t_steps, save_steps, sample_steps, models, prompt_path, train_seed, batch_size, grad_acc, gc_skip_blocks=gc_skip_blocks, torch_compile=torch_compile)

    cmd = [
        str(PORTABLE_PYTHON.resolve()), "-m", "accelerate.commands.launch", "--num_processes=1", "--mixed_precision=bf16", "--dynamo_backend=no",
        TRAIN_SCRIPT.resolve().as_posix(), 
        "--config_file", Path(training_toml).resolve().as_posix(), 
        "--dataset_config", Path(dataset_toml).resolve().as_posix()
    ]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(TRAIN_DIR.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("PYTHONSAFEPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONWARNINGS"] = "ignore"
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_CPP_LOG_LEVEL"] = "ERROR"
    env["KMP_WARNINGS"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["ACCELERATE_USE_CPU"] = "False"

    session = TrainingSession(sample_dir)
    TRAIN_SESSION = session

    log_lines.append("⏳ Launching trainer... (full log is also written to train.log in the checkpoint folder)")

    try:
        session.start(cmd, env, TRAIN_DIR, project_out_dir / "train.log", log_lines)
    except Exception as e:
        session.log(f"❌ Could not start the trainer: {e}")
        session.cleanup_files()
        yield session.snapshot()
        return

    # Poll the buffer instead of driving the training loop from this request:
    # the browser can now be closed, hidden or reloaded without stalling training.
    last_text, last_key = None, None
    while session.is_alive():
        text, images = session.snapshot()
        key = tuple(name for _, name in images)
        if text != last_text or key != last_key:
            last_text, last_key = text, key
            yield text, (images if key else gr.update())
        time.sleep(UI_POLL_SECONDS)

    session.cleanup_files()
    returncode = session.process.poll() if session.process is not None else None
    if session.stopping:
        pass  # stop() already logged the message
    elif returncode == 0:
        session.log("✅ Training finished. LoRA saved to the checkpoint folder.")
        ema_log, ema_path = (run_post_hoc_ema(project_out_dir, project_name, sigma_rel=ema_sigma_rel)
                             if ema_enabled else (None, None))
        if ema_log:
            session.log(ema_log)
        if ema_path is not None:
            gen_log = run_ema_test_generation(
                ema_path, project_name, trigger_word, pos, neg, w, h,
                s_steps_gen, s_cfg, s_seed, models, sample_dir, trigger_enabled,
            )
            if gen_log:
                session.log(gen_log)
    else:
        session.log(
            f"❌ Training process exited with code {returncode}. Check the log above "
            f"or {project_out_dir / 'train.log'} for details."
        )
    text, images = session.snapshot()
    yield text, images


def run_ema_test_generation(ema_path, project_name, trigger_word, pos, neg, w, h, steps_gen, cfg, seed, models, sample_dir, trigger_enabled=False):
    """Generate one test image with the EMA LoRA, same settings as previews."""
    if os.environ.get("ANIMA_EMA_TEST_GEN", "1") == "0":
        return None
    script = TRAIN_DIR / "anima_minimal_inference.py"
    if not script.is_file():
        return "⚠️ EMA test generation skipped: anima_minimal_inference.py not found."
    trigger = trigger_word.strip() if trigger_enabled else ""
    user_prompt = pos.strip().replace("\n", " ")
    if trigger and not user_prompt.startswith(trigger):
        actual_pos = f"{trigger}, {user_prompt}" if user_prompt else trigger
    else:
        actual_pos = user_prompt if user_prompt else trigger
    sample_dir.mkdir(parents=True, exist_ok=True)
    before = {f.name for f in sample_dir.glob("*.png")}
    cmd = [
        str(PORTABLE_PYTHON.resolve()), str(script.resolve()),
        "--dit", str(Path(models["dit_path"]).resolve()),
        "--text_encoder", str(Path(models["qwen_path"]).resolve()),
        "--vae", str(Path(models["vae_path"]).resolve()),
        "--lora_weight", str(ema_path.resolve()),
        "--lora_multiplier", "1.0",
        "--prompt", actual_pos,
        "--negative_prompt", neg.strip().replace("\n", " "),
        "--image_size", str(int(h)), str(int(w)),
        "--infer_steps", str(int(steps_gen)),
        "--guidance_scale", str(float(cfg)),
        "--flow_shift", "3.0",
        "--seed", str(int(seed)),
        "--attn_mode", "sdpa",
        "--qwen_image_vae_2d",
        "--save_path", str(sample_dir.resolve()),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(TRAIN_DIR.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("PYTHONSAFEPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, env=env, cwd=str(TRAIN_DIR))
    except Exception as e:
        return f"⚠️ EMA test generation failed to run: {e}"
    gen_log_path = sample_dir / "ema_test_gen.log"
    try:
        gen_log_path.write_text(
            "CMD: " + " ".join(cmd) + "\n\n--- stdout ---\n" + (result.stdout or "")
            + "\n--- stderr ---\n" + (result.stderr or ""),
            encoding="utf-8",
        )
    except Exception:
        pass
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-3:]
        return "⚠️ EMA test generation failed: " + " / ".join(tail) + f" (full log: sample/{gen_log_path.name})"
    new_images = [f for f in sample_dir.glob("*.png") if f.name not in before]
    if not new_images:
        return "⚠️ EMA test generation finished but no image was found."
    newest = max(new_images, key=lambda f: f.stat().st_mtime)
    # EMA test image lands in the preview gallery: display-side format.
    disp_fmt = display_image_format()
    target = sample_dir / f"{ema_path.stem}_seed{int(seed)}.{disp_fmt}"
    try:
        if disp_fmt == "webp":
            with Image.open(newest) as img:
                img.save(str(target), lossless=True)
            newest.unlink()
        else:
            newest.replace(target)
    except Exception:
        target = newest
    return f"🖼️ EMA test image generated -> sample/{target.name}"


def load_queue_file():
    try:
        return QUEUE_FILE.read_text(encoding="utf-8")
    except Exception:
        return ""


def save_queue_file(queue_text):
    try:
        QUEUE_FILE.write_text(queue_text or "", encoding="utf-8")
    except Exception:
        pass


def mark_queue_line(line_index, status):
    """Append '| complete' / '| failed' (+ timestamp) to a queue.txt line.

    Written immediately after each job so an abnormal termination still
    shows how far the queue got. Completed lines are skipped next run.
    """
    try:
        lines = QUEUE_FILE.read_text(encoding="utf-8").splitlines()
        if 0 <= line_index < len(lines):
            stamp = time.strftime("%Y-%m-%d %H:%M")
            lines[line_index] = lines[line_index].rstrip() + f" | {status} {stamp}"
            QUEUE_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass


def append_current_to_queue(queue_text, trigger_word, dataset_path, steps,
                            auto_enabled=False):
    """Append the current trigger/dataset/steps as a new queue line.

    With Auto on, only trigger|dataset is written (no steps), so each
    queue job recalculates its steps from its own dataset at run time
    instead of freezing the number shown for the current dataset.
    Returns (queue update, visible state). Exact duplicate unmarked lines
    are not appended again. The queue area is shown so the result is
    visible immediately.
    """
    trigger = (trigger_word or "").strip()
    dataset = (dataset_path or "").strip()
    text = queue_text or ""
    if trigger and dataset:
        line = (f"{trigger} | {dataset}" if auto_enabled
                else f"{trigger} | {dataset} | {int(steps)}")
        existing = [l.strip() for l in text.splitlines()]
        if line not in existing:
            text = text.rstrip("\n")
            text = f"{text}\n{line}\n" if text else f"{line}\n"
            save_queue_file(text)
    return gr.update(value=text), gr.update(open=True)


def parse_training_queue(queue_text):
    """Parse queue lines: trigger | dataset_path [| steps] [| complete ...].

    Returns (line_index, trigger, dataset, steps) for jobs not yet marked
    complete. Lines marked '| failed' are retried.
    """
    jobs = []
    for line_index, raw in enumerate((queue_text or "").splitlines()):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if any(part.startswith("complete") for part in parts[2:]):
            continue
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid queue line (need 'trigger | dataset_path'): {line}")
        steps = None
        if len(parts) >= 3 and parts[2] and not parts[2].startswith(("complete", "failed")):
            steps = int(parts[2])
            if steps <= 0:
                raise ValueError(f"Steps must be positive: {line}")
        jobs.append((line_index, parts[0], parts[1], steps))
    return jobs


def start_queue(queue_text, *training_args):
    """Run several datasets sequentially with the shared UI settings.

    The queue is saved to queue.txt at the TrainFlow root before starting,
    and each finished job gets '| complete <timestamp>' appended to its
    line (failed jobs get '| failed ...' and are retried next run).
    Completed lines are skipped, so re-running after an abnormal
    termination resumes from the first unfinished job.
    """
    save_queue_file(queue_text)
    try:
        jobs = parse_training_queue(queue_text)
    except ValueError as e:
        yield f"❌ Queue error: {e}", gr.update()
        return
    if not jobs:
        yield "❌ Queue is empty (or all jobs already complete). Add lines like: trigger | C:/Images/Dataset | 4500", gr.update()
        return

    results = [f"📋 Queue file: {QUEUE_FILE}"]
    for index, (line_index, trigger, dataset, steps) in enumerate(jobs, 1):
        args = list(training_args)
        args[0], args[1] = trigger, dataset
        if steps is not None:
            args[8] = steps  # steps_input position in training_inputs
            # An explicit steps value on the queue line wins over Auto;
            # lines without steps recalculate per dataset when Auto is on.
            args[24] = False  # auto_enabled_input position
        header = f"📋 Queue {index}/{len(jobs)}: {trigger}  ({dataset})"
        last_text = ""
        for text, images in start_training(*args):
            last_text = text
            prefix = "\n".join(results + [header])
            yield f"{prefix}\n{text}", images
        session = TRAIN_SESSION
        if session is not None and session.stopping:
            results.append(f"🛑 Queue stopped during {trigger}. (line left unmarked; it will run again next time)")
            yield "\n".join(results), gr.update()
            return
        failed = "❌" in last_text
        mark_queue_line(line_index, "failed" if failed else "complete")
        results.append(f"{'❌' if failed else '✅'} {index}/{len(jobs)} {trigger}")
    yield "\n".join(results + ["🏁 Queue finished. Completed lines stay in queue.txt and are skipped next run; delete the '| complete ...' marks to run them again."]), gr.update()


def stop_training():
    if TRAIN_SESSION is not None and TRAIN_SESSION.is_alive():
        return TRAIN_SESSION.stop()

    # Nothing tracked, but a zombie from a crashed/reloaded run may still hold VRAM.
    strays = find_stray_trainers()
    for stray in strays:
        _kill_process_tree(stray.pid)
    if strays:
        return f"🧹 Killed {len(strays)} leftover trainer process(es). VRAM should be free."
    return "ℹ️ Not running."

def open_output_folder(trigger_word):
    proj = re.sub(r'[^a-zA-Z0-9]', '_', trigger_word.strip()).strip('_')
    target_dir = OUTPUT_BASE / proj if proj else OUTPUT_BASE
    if not target_dir.exists(): target_dir = OUTPUT_BASE
    if platform.system() == "Windows": os.startfile(target_dir)
    else: subprocess.Popen(["xdg-open", str(target_dir)])
    return "📁 Folder opened."

def handle_optimizer_change(opt, current_lr, saved_adam_lr):
    if opt == "Prodigy": return "1.0", current_lr
    return (saved_adam_lr if current_lr == "1.0" else current_lr), saved_adam_lr


# ==========================================
# UI BUILDER
# ==========================================
cs = load_settings()

with gr.Blocks(title="Anima TrainFlow: Easy LoRA Trainer for Anima 2B") as ui:
    gr.Markdown(
        "# Anima TrainFlow\n"
        '<div class="attribution"><span class="author-text">Created by ThetaCursed</span></div>',
        elem_id="main-header"
    )
    
    saved_adam_lr = gr.State(value="0.00005")

    with gr.Group():
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Row():
                    with gr.Column(scale=2, min_width=0, elem_classes=["no-gap", "top-box"]):
                        with gr.Row(elem_classes=["no-gap"]):
                            gr.HTML('<span class="tf-chip">Project Name</span>', min_width=130)
                            trigger_enabled_input = gr.Checkbox(label="Trigger Word", value=cs.get("trigger_enabled", False), scale=1, min_width=0, container=False, elem_classes=["mini-check"])
                        trigger_word = gr.Textbox(label="", show_label=False, value=cs.get("trigger_word", ""), placeholder="e.g., unique_style", min_width=0, elem_classes=["batch-field"])
                    with gr.Column(scale=2, min_width=0, elem_classes=["no-gap", "top-box"]):
                        with gr.Row(elem_classes=["no-gap"]):
                            gr.HTML('<span class="tf-chip">Dataset Path (Images + .txt)</span>', min_width=230)
                        dataset_path = gr.Textbox(label="", show_label=False, value=cs.get("dataset_path", ""), placeholder="C:/Images/MyDataset", min_width=0, elem_classes=["batch-field"])
                with gr.Accordion("🔧 Paths to Models <- Set Once", open=False):
                    dit_header = gr.HTML(dit_header_html(cs.get("dit_path", "")))
                    dit_input = gr.Textbox(label="DiT", show_label=False, value=cs.get("dit_path", ""))
                    qwen_input = gr.Textbox(label="Qwen3", value=cs.get("qwen_path", ""))
                    vae_input = gr.Textbox(label="VAE", value=cs.get("vae_path", ""))
                with gr.Row(elem_classes=["equal-btns"]):
                    start_btn = gr.Button("🚀 Start Training", variant="primary", scale=1, min_width=0)
                    stop_btn = gr.Button("🛑 Stop", variant="stop", scale=1, min_width=0)
                    folder_btn = gr.Button("📁 Checkpoint Folder", variant="secondary", scale=1, min_width=0)
                with gr.Row(elem_classes=["equal-btns"]):
                    queue_btn = gr.Button("📋 Start Batch", variant="primary", scale=1, min_width=0, elem_classes=["batch-primary"])
                    queue_toggle_btn = gr.Button("➕ Queue", variant="secondary", scale=1, min_width=0, elem_classes=["batch-secondary"])
                    queue_reload_btn = gr.Button("🔄 Reload Queue", variant="secondary", scale=1, min_width=0, elem_classes=["batch-secondary"])
                queue_visible = gr.State(False)
                with gr.Accordion("Queue (queue.txt at TrainFlow root): Project Name | dataset_path | steps", open=False) as queue_accordion:
                    queue_input = gr.Textbox(
                        label="Queue (queue.txt at TrainFlow root): Project Name | dataset_path | steps",
                        show_label=False,
                        value=load_queue_file(),
                        lines=5,
                        placeholder="char_a | C:/Images/CharA | 4500\nchar_b | C:/Images/CharB",
                        elem_classes=["batch-field"],
                    )
            with gr.Column(scale=1):
                with gr.Row():
                    rank_input = gr.Number(label="Network Rank", value=cs.get("network_rank", 16), precision=0, scale=1, min_width=0)
                    lr_input = gr.Textbox(label="Learning Rate", value=cs.get("learning_rate", "1.0"), scale=1, min_width=0)
                    optimizer_input = gr.Dropdown(label="Optimizer", choices=["Prodigy", "AdamW8bit", "AdamW"], value=cs.get("optimizer", "Prodigy"), scale=1, min_width=0)
                    train_seed_val = gr.Number(value=cs.get("train_seed", 42), visible=False)
                    batch_size_input = gr.Number(label="Batch Size", value=cs.get("train_batch_size", 1), precision=0, scale=1, min_width=0)
                with gr.Row():
                    save_steps_input = gr.Number(
                        label="Save Every n Steps",
                        value=(auto_ema_save_steps(cs.get("training_steps", 2400)) if cs.get("ema_enabled", True)
                               else cs.get("save_steps", 300)),
                        precision=0, scale=1, min_width=0, elem_classes=["tall-box"],
                        interactive=not bool(cs.get("ema_enabled", True)),
                    )
                    manual_save_steps_state = gr.State(cs.get("manual_save_steps", cs.get("save_steps", 300)))
                    sample_steps_input = gr.Number(label="Preview Every n Steps", value=cs.get("sample_steps", 300), precision=0, scale=1, min_width=0, elem_classes=["tall-box"])
                    grad_acc_input = gr.Number(label="Gradient Accumulation", value=cs.get("gradient_accumulation_steps", 1), precision=0, scale=1, min_width=0, elem_classes=["tall-box"])
                with gr.Row():
                    with gr.Column(scale=1, min_width=0, elem_classes=["no-gap"]):
                        with gr.Row(elem_classes=["no-gap", "chip-row"]):
                            gr.HTML('<span class="tf-chip">TrainSteps</span>', min_width=90, scale=1)
                            auto_enabled_input = gr.Checkbox(label="Auto", value=cs.get("auto_enabled", False), scale=1, min_width=0, container=False, elem_classes=["mini-check"])
                        steps_input = gr.Number(label="", show_label=False, value=cs.get("training_steps", 2400), precision=0, min_width=0, elem_classes=["batch-field"])
                    purpose_input = gr.Dropdown(choices=["Style(ep=8)", "Chara(ep=14)", "Costume(ep=10)", "Pose(ep=10)"], value=cs.get("train_purpose", "Style(ep=8)"), label="Train Purpose", scale=1, min_width=0, elem_classes=["purpose-dd"])
                    with gr.Column(scale=1, min_width=0, elem_classes=["no-gap"]):
                        with gr.Row(elem_classes=["no-gap", "chip-row"]):
                            gr.HTML('<span class="tf-chip" style="background:#4f46e5">sigmarel</span>', min_width=70, scale=1)
                            ema_enabled_input = gr.Checkbox(label="PH_EMA", value=cs.get("ema_enabled", True), scale=1, min_width=0, container=False, elem_classes=["mini-check"])
                        ema_sigma_input = gr.Number(label="", show_label=False, value=cs.get("ema_sigma_rel", 0.2), step=0.01, min_width=0,
                                                     interactive=bool(cs.get("ema_enabled", True)))

    with gr.Row():
        with gr.Column(scale=1):
            output_log = gr.Textbox(label="Logs", lines=LOG_BOX__MAX_LINES, max_lines=LOG_BOX__MAX_LINES, interactive=False, autoscroll=True, elem_id="log-container")
            
            with gr.Group():
                gr.Markdown("### Smart Aspect Ratio Bucketing")
                with gr.Row():
                    side_min_input = gr.Number(label="Min Side (Base)", value=cs.get("side_min", 512), precision=0)
                    side_max_input = gr.Number(label="Max Side (Limit)", value=cs.get("side_max", 768), precision=0)
                with gr.Row():
                    crop_btn = gr.Button("✂️ Start Bucketing", variant="secondary")
                    open_ds_btn = gr.Button("📂 Open Dataset", variant="secondary")
                    
            # --- AUTO CAPTION ---
            with gr.Group():
                gr.Markdown("### Auto-Caption Dataset")
                with gr.Row():
                    tagger_gen_thresh = gr.Slider(0.0, 1.0, value=cs.get("tagger_gen_thresh", 0.35), step=0.01, label="General Tags Threshold")
                    tagger_char_thresh = gr.Slider(0.0, 1.0, value=cs.get("tagger_char_thresh", 0.85), step=0.01, label="Character Tags Threshold")
                with gr.Row():
                    tagger_btn = gr.Button("Create .txt captions", variant="secondary")        
                    tagger_overwrite = gr.Checkbox(label="Overwrite existing .txt", value=cs.get("tagger_overwrite", False)) 
                
                
        with gr.Column(scale=1):
            preview_gallery = gr.Gallery(label="Previews", columns=2, rows=2, height=GALLERY_HEIGHT, object_fit="contain")
            with gr.Group():
                pos_prompt = gr.Textbox(label="Prompt (Trigger word added automatically)", lines=2, value=cs.get("pos_prompt", ""))
                neg_prompt = gr.Textbox(label="Negative Prompt", lines=1, value=cs.get("neg_prompt", ""))
                with gr.Row():
                    width_input = gr.Number(label="Width", value=cs.get("width", 1024), precision=0, min_width=80)
                    height_input = gr.Number(label="Height", value=cs.get("height", 1024), precision=0, min_width=80)
                    sample_steps_gen_input = gr.Number(label="Steps", value=cs.get("sample_steps_gen", 30), precision=0, min_width=80)
                    sample_cfg_input = gr.Number(label="CFG", value=cs.get("sample_cfg", 4.0), min_width=80)
                    sample_seed_input = gr.Number(label="Seed", value=cs.get("sample_seed", 42), precision=0, min_width=80)

    training_inputs = [
        trigger_word, dataset_path, dit_input, qwen_input, vae_input,
        rank_input, lr_input, optimizer_input, 
        steps_input, save_steps_input, sample_steps_input,
        pos_prompt, neg_prompt, width_input, height_input,
        sample_steps_gen_input, sample_cfg_input, sample_seed_input, train_seed_val, batch_size_input, grad_acc_input,
        ema_enabled_input, ema_sigma_input, trigger_enabled_input, auto_enabled_input, purpose_input
    ]

    all_settings_list = training_inputs + [
        manual_save_steps_state,
        side_min_input, side_max_input, tagger_gen_thresh, tagger_char_thresh, tagger_overwrite
    ]

    def _live_auto_steps(auto_on, ds, purpose, batch, grad, current):
        if not auto_on:
            return gr.update()
        v = auto_steps_value(ds, purpose, batch, grad)
        return gr.update(value=v) if v else gr.update()
    for _comp in (auto_enabled_input, dataset_path, purpose_input,
                  batch_size_input, grad_acc_input):
        _comp.change(_live_auto_steps,
                     inputs=[auto_enabled_input, dataset_path, purpose_input,
                             batch_size_input, grad_acc_input, steps_input],
                     outputs=steps_input)

    def load_state_on_refresh():
        current_settings = load_settings()
        values = [current_settings.get(k, DEFAULT_SETTINGS[k]) for k in DEFAULT_SETTINGS.keys()]
        keys = list(DEFAULT_SETTINGS.keys())
        if current_settings.get("auto_enabled"):
            # Show the Auto value for the saved dataset as it stands now,
            # not the steps saved last session (files may have changed).
            _auto = auto_steps_value(
                current_settings.get("dataset_path"),
                current_settings.get("train_purpose", "Style(ep=8)"),
                current_settings.get("train_batch_size", 1),
                current_settings.get("gradient_accumulation_steps", 1))
            if _auto:
                values[keys.index("training_steps")] = _auto
                current_settings["training_steps"] = _auto
        if current_settings.get("ema_enabled", True):
            # The saved save_steps may be a pre-EMA-UI manual value; while
            # EMA is on the field must show the auto interval.
            values[keys.index("save_steps")] = auto_ema_save_steps(
                current_settings.get("training_steps", 2400))
        return values

    ui.load(fn=load_state_on_refresh, inputs=None, outputs=all_settings_list)    

    output_log.change(None, None, None, js=JS_SCROLL)
    optimizer_input.change(fn=handle_optimizer_change, inputs=[optimizer_input, lr_input, saved_adam_lr], outputs=[lr_input, saved_adam_lr])
    
    for comp in all_settings_list: 
        comp.change(fn=auto_save_state, inputs=all_settings_list)

    dit_input.change(fn=dit_header_html, inputs=[dit_input], outputs=[dit_header])
    ema_enabled_input.change(
        fn=ema_ui_update,
        inputs=[ema_enabled_input, steps_input, manual_save_steps_state],
        outputs=[save_steps_input, ema_sigma_input, manual_save_steps_state],
    )
    steps_input.change(
        fn=ema_ui_update,
        inputs=[ema_enabled_input, steps_input, manual_save_steps_state],
        outputs=[save_steps_input, ema_sigma_input, manual_save_steps_state],
    )
    save_steps_input.change(
        fn=lambda enabled, value, manual: value if not enabled else manual,
        inputs=[ema_enabled_input, save_steps_input, manual_save_steps_state],
        outputs=[manual_save_steps_state],
    )

    crop_btn.click(
        fn=run_smart_crop_ui,
        inputs=[dataset_path, side_min_input, side_max_input, output_log],
        outputs=[output_log]
    )
    
    open_ds_btn.click(
        fn=open_dataset_folder_ui,
        inputs=[dataset_path, output_log],
        outputs=[output_log]
    )
    
    tagger_btn.click(
        fn=run_auto_tagging,
        inputs=[dataset_path, tagger_gen_thresh, tagger_char_thresh, tagger_overwrite, output_log],
        outputs=[output_log]
    )
    
    start_btn.click(fn=start_training, inputs=training_inputs, outputs=[output_log, preview_gallery])
    queue_btn.click(fn=start_queue, inputs=[queue_input] + training_inputs, outputs=[output_log, preview_gallery])
    queue_input.change(fn=save_queue_file, inputs=[queue_input], outputs=None)
    queue_reload_btn.click(fn=load_queue_file, inputs=None, outputs=[queue_input])
    queue_toggle_btn.click(
        fn=append_current_to_queue,
        inputs=[queue_input, trigger_word, dataset_path, steps_input,
                auto_enabled_input],
        outputs=[queue_input, queue_accordion],
    )
    stop_btn.click(fn=stop_training, outputs=output_log)
    folder_btn.click(fn=open_output_folder, inputs=[trigger_word], outputs=output_log)

if __name__ == "__main__":
     # Remote access (e.g. phone via Tailscale) is opt-in only:
    # set ANIMA_REMOTE_ACCESS=1 before launching. Default binds
    # localhost only. Note: no authentication; anyone who can reach
    # the port (tailnet / LAN) can operate the trainer.
    if os.environ.get("ANIMA_REMOTE_ACCESS") == "1":
        print("Remote access ON: http://0.0.0.0:7860 "
              "(ANIMA_REMOTE_ACCESS=1, no authentication)")
        ui.launch(inbrowser=True, theme=gr.themes.Soft(), css=CSS,
                  head=HEAD, server_name="0.0.0.0", server_port=7860)
    else:
        ui.launch(inbrowser=True, theme=gr.themes.Soft(), css=CSS,
                  head=HEAD)
