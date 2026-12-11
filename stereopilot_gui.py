# -*- coding: utf-8 -*-
"""
StereoPilot GUI (portable): converts 2D video to 3D (SBS / TB / anaglyph).
The same file also runs as the inference worker (--worker)
and the scene-cut detector (--detect).
"""
from __future__ import annotations

import os
import sys
import json
import math
import re
import time
import uuid
import shutil
import subprocess
import tempfile
import zipfile
import tarfile
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # GUI source folder (<install>/stereopilot-gui): config, logs, weights, ffmpeg
# Install folder = where run.bat, python-embed, git-portable and StereoPilot live.
# Layout: <install>/stereopilot-gui/stereopilot_gui.py  (parent = install folder)
# Falls back to the GUI folder itself when StereoPilot sits next to this script (old flat layout).
APP_DIR = ROOT.parent if (ROOT.parent / "StereoPilot" / "sample.py").exists() or not (ROOT / "StereoPilot" / "sample.py").exists() else ROOT
PROJ = APP_DIR / "StereoPilot"
CKPT = PROJ / "ckpt"
CONFIG_PATH = ROOT / "stereopilot_gui_config.json"
WORK_ROOT = ROOT / "_work"

# Scene-cut settings (hard-coded). Same meaning as VSM's Threshold / Min length / End offset.
SCENE = {"threshold": 50, "min_len": 1, "end_offset": 0, "merge_min": 81}
# min_len        : Minimum length at the detection stage. Kept at 1 so that cut positions stay accurate.
# merge_min      : Target conversion length (model frames, based on output FPS). Adjacent scenes are joined by length only so each clip is as close to this length as possible. Adjustable in the UI (this value is the default).
TN_WEIGHTS = ROOT / "transnetv2-pytorch-weights.pth"   # TransNetV2 PyTorch weights (the GUI downloads them automatically if missing)
TN_URL = "https://huggingface.co/Sn4kehead/TransNetV2/resolve/main/transnetv2-pytorch-weights.pth"
TN_MIN_BYTES = 5_000_000        # Same size check as Install-SceneCut.bat

MODEL_W, MODEL_H, MODEL_FPS, CHUNK_FRAMES = 832, 480, 16, 81   # CHUNK_FRAMES = default value (training length)
# The RoPE frame table of Wan2.1-T2V-1.3B covers up to 1024 latent frames (VAE temporal compression 4x, temporal patch size 1),
# so the maximum input is (1024-1)*4+1 = 4093 frames. In practice VRAM/RAM/time run out first.
CHUNK_MIN, CHUNK_MAX = 21, 4093
CHUNK_PRESETS = (81,)     # UI drop-down choices (values can also be typed)
CHUNK_DEFAULT = 81               # UI default
# 1280x720 (Offload + Tiled decode): measured max chunk (frames) = 101 at 14 GB, 121 at 16 GB. Beyond that the run does not
# fail but stalls (no progress). Between the two points: linear (10 frames per GB, rounded down to 4n+1); 16 GB and more: 121.
CHUNK_720_AT_14, CHUNK_720_AT_16 = 101, 121


def chunk_cap_720(vram_gb: float) -> int:
    """Chunk limit (frames) for 1280x720 at the given usable VRAM (GiB)."""
    if vram_gb <= 14.0:
        return CHUNK_720_AT_14
    if vram_gb >= 16.0:
        return CHUNK_720_AT_16
    v = int(CHUNK_720_AT_14 + (vram_gb - 14.0) * (CHUNK_720_AT_16 - CHUNK_720_AT_14) / 2.0)
    return max(CHUNK_720_AT_14, (v - 1) // 4 * 4 + 1)


VRAM_LIMIT_MIN, VRAM_LIMIT_MAX = 4, 128   # allowed range of a typed VRAM limit (GB); 0 = No limit
SCENE_OFF = "off"                # UI "Off": disable scene-cut detection (process the whole video as one clip)
SCENE_DEFAULT = 50               # UI default
SCENE_PRESETS = ("Off", "50")   # UI drop-down choices (values can also be typed, 1-99)
MERGE_PRESETS = (81,)       # merge_min drop-down choices (values can also be typed)
MERGE_MIN, MERGE_MAX = 1, CHUNK_MAX   # Allowed range for a typed merge_min
CHUNK_AUTO = "auto"              # UI "Auto": choose the chunk size from the frame count of each clip (scene)
CHUNK_AUTO_LABEL = "Auto (Scene cut)"   # text shown for the Auto choice in the UI (the internal / saved value stays "auto")
CHUNK_AUTO_MAX = CHUNK_MAX         # Upper limit of one chunk in Auto mode = model maximum (4093). Longer clips are split evenly


def norm_chunk(v) -> int:
    """Round the chunk frame count to the 4k+1 form the model accepts (e.g. 100 -> 97). Out-of-range values are clamped."""
    try:
        v = int(v)
    except Exception:
        v = CHUNK_FRAMES
    v = max(CHUNK_MIN, min(CHUNK_MAX, v))
    return (v - 1) // 4 * 4 + 1


def is_chunk_auto(v) -> bool:
    """True for the internal value "auto" and for the UI text "Auto (Scene cut)" (or a bare "Auto")."""
    return str(v).strip().lower().startswith(CHUNK_AUTO)


def parse_chunk(v):
    """UI/config value -> "auto" or a 4n+1 integer."""
    if is_chunk_auto(v):
        return CHUNK_AUTO
    return norm_chunk(v)


def parse_scene(v):
    """UI/config value -> "off" or an integer from 1 to 99."""
    if str(v).strip().lower() == SCENE_OFF:
        return SCENE_OFF
    try:
        return max(1, min(99, int(float(str(v).strip()))))
    except Exception:
        return SCENE_DEFAULT


def parse_merge(v) -> int:
    """UI/config value -> merge_min integer. Empty or invalid values give the default; out-of-range values are clamped."""
    try:
        return max(MERGE_MIN, min(MERGE_MAX, int(float(str(v).strip()))))
    except Exception:
        return SCENE["merge_min"]


# --- Auto chunk limit: safe range fitted to VRAM --------------------------------------------
# Measured (RTX 16GB, fixed 832x480 input, peak VRAM of one job): 85f 8.8, 217f 9.1, 585f 14.4, 641f 15.6 GiB, 701f ran out of memory.
# The increase grows with length, so use a quadratic through (217, 585, 641):  GiB = A*n^2 + B*n + C
# Beyond the measured range (~641f) this is extrapolation and uncertain, so keep a conservative margin of 6.25% of VRAM (at least 1 GiB).
_MEM_A, _MEM_B, _MEM_C = 1.65717e-05, 1.11168e-03, 8.07842
AUTO_CHUNK_TABLE = {12: 397, 16: 613}     # Hand-picked values (12GB / 16GB limits). Other limits use the formula below
VRAM_FALLBACK_GB = 12.0                   # Conservative assumption when the limit is 0 (none) and GPU VRAM cannot be read


def vram_chunk_cap(vram_gb: float) -> int:
    """Safe maximum frame count of one chunk for the given VRAM (GiB) (4n+1, CHUNK_FRAMES to CHUNK_MAX)."""
    key = int(round(vram_gb))
    if abs(vram_gb - key) < 1e-6 and key in AUTO_CHUNK_TABLE:
        return AUTO_CHUNK_TABLE[key]
    margin = max(1.0, 0.0625 * vram_gb)
    t = vram_gb - margin - _MEM_C
    if t <= 0:
        return CHUNK_FRAMES
    n = (-_MEM_B + math.sqrt(_MEM_B ** 2 + 4 * _MEM_A * t)) / (2 * _MEM_A)
    cap = (int(n) - 1) // 4 * 4 + 1            # Round down to 4n+1
    return max(CHUNK_FRAMES, min(CHUNK_MAX, cap))


def _nvsmi_exe() -> str:
    """Location of nvidia-smi (PATH first, otherwise the default location used by the driver)."""
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    pfiles = os.environ.get("ProgramFiles", r"C:\Program Files")
    for cand in (Path(sysroot) / "System32" / "nvidia-smi.exe",
                 Path(pfiles) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"):
        if cand.is_file():
            return str(cand)
    return "nvidia-smi"


def _python_exe() -> str:
    py = Path(sys.executable)
    pyc = py.with_name("python.exe")
    return str(pyc if pyc.exists() else py)


def list_cuda_gpus(use_torch: bool = False) -> list:
    """List of NVIDIA (CUDA) GPUs on this PC [(index, name, VRAM GiB), ...].
        Indices follow PCI bus order (nvidia-smi order); the conversion process uses CUDA_DEVICE_ORDER=PCI_BUS_ID to match.
        If nvidia-smi fails and use_torch=True, check again with PyTorch (slow)."""
    gpus = []
    try:
        r = subprocess.run([_nvsmi_exe(), "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=8, creationflags=NOWIN)
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3 and parts[0].isdigit():
                    gpus.append((int(parts[0]), ",".join(parts[1:-1]).strip(), float(parts[-1]) / 1024.0))
    except Exception:
        pass
    if gpus or not use_torch:
        return gpus
    code = ("import json,torch;print(json.dumps([[i,torch.cuda.get_device_name(i),"
            "torch.cuda.get_device_properties(i).total_memory/2**30] for i in range(torch.cuda.device_count())]))")
    try:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        r = subprocess.run([_python_exe(), "-c", code], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120, env=env, creationflags=NOWIN)
        if r.returncode == 0 and r.stdout.strip():
            for i, n, v in json.loads(r.stdout.strip().splitlines()[-1]):
                gpus.append((int(i), str(n), float(v)))
    except Exception:
        pass
    return gpus


_COMPILE_TEST_CODE = r"""
import sys, os
try:
    import triton
except Exception as e:
    print("TC_FAIL triton is not importable: %s" % e); sys.exit(2)
if os.name == "nt":
    from pathlib import Path
    pyd = Path(sys.executable).resolve().parent
    if not (pyd / "include" / "Python.h").exists() or not list((pyd / "libs").glob("python3*.lib")):
        print("TC_FAIL Python include/libs folders are missing in %s" % pyd); sys.exit(3)
import torch
if not torch.cuda.is_available():
    print("TC_FAIL CUDA is not available"); sys.exit(4)
try:
    m = torch.nn.Linear(32, 32, bias=False).eval().cuda()
    m.weight.data.zero_()
    cm = torch.compile(m)
    f = torch.compile(lambda x: x + 1.0)
    with torch.inference_mode():
        cm(torch.zeros((1, 32), device="cuda"))
        f(torch.zeros((32,), device="cuda"))
    print("TC_OK")
except Exception as e:
    print("TC_FAIL %s: %s" % (type(e).__name__, str(e)[:300])); sys.exit(5)
"""


def check_compile_support_subprocess(gpu_index=None) -> tuple:
    """(ok, reason): a real tiny torch.compile in the worker's python (same idea as check_compile_support in DepthLive3D)."""
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["PYTHONUTF8"] = "1"
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    _tc = ROOT / "_tc"
    for _sub, _var in (("i", "TORCHINDUCTOR_CACHE_DIR"), ("t", "TRITON_CACHE_DIR")):
        try:
            (_tc / _sub).mkdir(parents=True, exist_ok=True)
            env[_var] = str(_tc / _sub)
        except Exception:
            pass
    try:
        r = subprocess.run([_python_exe(), "-c", _COMPILE_TEST_CODE], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300, env=env, creationflags=NOWIN)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    out = (r.stdout or "").splitlines()
    if any(l.strip() == "TC_OK" for l in out):
        return True, ""
    fails = [l.strip()[8:] for l in out if l.strip().startswith("TC_FAIL")]
    if fails:
        return False, fails[-1]
    err = (r.stderr or "").strip().splitlines()
    return False, (err[-1][:300] if err else f"exit code {r.returncode}")


def pick_gpu(gpus: list, idx, name: str):
    """Find the saved selection (index + name); otherwise the index of the GPU with the most VRAM. None if gpus is empty."""
    if not gpus:
        return None
    for i, n, _v in gpus:
        if i == idx and n == name:
            return i
    if name:
        for i, n, _v in gpus:
            if n == name:
                return i
    return max(gpus, key=lambda g: g[2])[0]


def detect_vram_gb(gpu) -> float | None:
    """Read the total VRAM (GiB) of the GPU with nvidia-smi. None on failure."""
    try:
        r = subprocess.run([_nvsmi_exe(), f"--id={gpu}", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=8, creationflags=NOWIN)
        if r.returncode != 0:
            return None
        mib = float(r.stdout.strip().splitlines()[0])
        return mib / 1024.0 if mib > 0 else None
    except Exception:
        return None


def effective_vram_gb(limit_gb: int, gpu) -> tuple:
    """VRAM (GiB) the AI process can actually use, plus a description of the source.
        Limit > 0: the limit (capped at the card's capacity). 0: card capacity (conservative default if unreadable)."""
    total = detect_vram_gb(gpu)
    if limit_gb > 0:
        if total and limit_gb > total:
            return total, f"limit {limit_gb} GB > card {total:.1f} GB -> card"
        return float(limit_gb), f"limit {limit_gb} GB"
    if total:
        return total, f"no limit -> card {total:.1f} GB"
    return VRAM_FALLBACK_GB, f"no limit, card VRAM unreadable -> assume {VRAM_FALLBACK_GB:g} GB"


def auto_cap_for(vram_gb: float) -> int:
    """Auto-mode chunk limit: the VRAM-based safe limit only (follows the VRAM limit option)."""
    return max(CHUNK_FRAMES, vram_chunk_cap(vram_gb))


def auto_chunk(n_frames: int, cap: int | None = None) -> int:
    """Chunk size matching the clip frame count (4n+1, at least 81).
        71 -> 81, 150 -> 153 (smallest 4n+1 not below 150). Clips longer than cap (safe VRAM limit) are split into equal sizes
        to avoid a nearly empty, padded last chunk (e.g. 909 frames with cap 613 -> 457 x 2)."""
    cap = max(CHUNK_FRAMES, min(CHUNK_AUTO_MAX, int(cap))) if cap else CHUNK_AUTO_MAX
    n = max(1, int(n_frames))
    k = max(1, math.ceil(n / cap))
    v = max(CHUNK_FRAMES, math.ceil(n / k))
    v = (v - 1 + 3) // 4 * 4 + 1          # Round up to 4n+1
    return min(v, cap, CHUNK_MAX)
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# Intermediate right-eye file (f*_c*_R.mp4) save settings (written by the worker).
# The model output is sent to ffmpeg as RGB and stored as H.264 4:4:4 (no chroma subsampling).
# Lower CRF = higher quality / bigger temp files (0 = lossless). Raise to 8-10 if the _work folder gets too large.
R_SAVE_CRF = 6
R_SAVE_PRESET = "fast"
R_SAVE_SLAB = 8        # frames converted to uint8 and sent to ffmpeg at a time (keeps RAM low)


def _encode_rgb_pipe(slabs, w: int, h: int, fps: float, out_path: str) -> bool:
    """Encode an iterable of uint8 RGB arrays (N,H,W,3) into out_path with ffmpeg. Returns True on success."""
    import subprocess as _sp
    import tempfile as _tf
    ff = os.environ.get("SP_FFMPEG", "").strip()
    if not ff or not os.path.isfile(ff):
        ff = shutil.which("ffmpeg") or ""
    if not ff:
        print("[worker] ffmpeg not found for high-quality save.", flush=True)
        return False
    cmd = [ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", R_SAVE_PRESET,
           "-crf", str(int(R_SAVE_CRF)), "-pix_fmt", "yuv444p", out_path]
    err = _tf.TemporaryFile()
    proc = _sp.Popen(cmd, stdin=_sp.PIPE, stdout=_sp.DEVNULL, stderr=err,
                     creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0))
    ok = True
    try:
        for arr in slabs:
            proc.stdin.write(arr.tobytes())
    except Exception as e:
        ok = False
        print(f"[worker] high-quality save: pipe error: {e}", flush=True)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        rc = proc.wait()
    if rc != 0 or not ok:
        try:
            err.seek(0)
            print("[worker] ffmpeg: " + err.read().decode("utf-8", "replace")[-500:], flush=True)
        except Exception:
            pass
        ok = False
    err.close()
    return ok and os.path.exists(out_path) and os.path.getsize(out_path) > 0


def _save_right_hq(video, out_path: str, fps: float) -> bool:
    """video: model output tensor [C,T,H,W] in [-1,1]. Saves it as high-quality H.264 4:4:4. True on success."""
    if video.dim() != 4 or video.size(0) != 3:
        print(f"[worker] high-quality save skipped: unexpected shape {tuple(video.shape)}", flush=True)
        return False
    _, T, H, W = video.shape

    def slabs():
        for t0 in range(0, T, R_SAVE_SLAB):
            x = video[:, t0:t0 + R_SAVE_SLAB].float().clamp(-1, 1)
            x = ((x + 1.0) * 127.5).round().to(dtype=__import__("torch").uint8)
            yield x.permute(1, 2, 3, 0).contiguous().cpu().numpy()   # (n,H,W,3)

    return _encode_rgb_pipe(slabs(), W, H, fps, out_path)


# =============================================================================
# Worker mode (runs inside a separate python.exe process; no Qt imported here)
# =============================================================================
def _encode_texts_lowvram(te, prompts, device, out_dtype):
    """Convert prompts to embeddings without loading all of UMT5-XXL (about 11GB in bf16) into RAM/VRAM.
        - Weights are opened with mmap, so only the needed parts are read from disk (minimal RAM use).
        - Blocks are moved to the GPU one at a time and then discarded to meta (not moved back to CPU, so RAM does not grow).
        All prompts are processed in one batch, so the model is traversed only once."""
    import torch
    m = te.model
    ids, mask = te.tokenizer(prompts, return_mask=True, add_special_tokens=True)
    seq_lens = mask.gt(0).sum(dim=1).long()
    with torch.no_grad():
        x = m.token_embedding(ids.to("cpu")).to(device)      # Look up only the needed embedding rows on CPU (mmap)
        mask_d = mask.to(device)
        for blk in m.blocks:
            blk.to(device)
            x = blk(x, mask_d, pos_bias=None)
            blk.to("meta")
        m.norm.to(device)
        x = m.norm(x)
    return {pr: [x[i, :int(seq_lens[i])].to(out_dtype).cpu()] for i, pr in enumerate(prompts)}


class _NoT5:
    """Empty placeholder inserted so the pipeline does not load T5 again."""
    def __init__(self, *a, **k):
        self.model = None


def _make_sdpa_attention():
    """Fallback attention used when flash-attn (no official Windows wheel) is unavailable.
        Only PyTorch SDPA memory-efficient kernels are allowed, preventing O(L^2) memory use (math kernel)."""
    import torch
    import torch.nn.functional as F

    def attn(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None,
             q_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
             dtype=torch.bfloat16, version=None):
        out_dtype = q.dtype
        if q_scale is not None:
            q = q * q_scale
        q = q.transpose(1, 2).to(dtype)
        k = k.transpose(1, 2).to(dtype)
        v = v.transpose(1, 2).to(dtype)
        try:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p,
                                                   is_causal=causal, scale=softmax_scale)
        except RuntimeError:
            # If no efficient kernel is usable: compute heads in groups to avoid a memory blow-up
            outs = []
            for i in range(0, q.size(1), 2):
                outs.append(F.scaled_dot_product_attention(
                    q[:, i:i + 2], k[:, i:i + 2], v[:, i:i + 2], attn_mask=None,
                    dropout_p=dropout_p, is_causal=causal, scale=softmax_scale))
            o = torch.cat(outs, dim=1)
        return o.transpose(1, 2).contiguous().to(out_dtype)
    return attn


def _tiled_decode(torch, decode, zs, overlap=8):
    """VAE decode in 2x2 overlapping spatial tiles (latent units, 8x upscale), blended with linear ramps."""
    results = []
    for z in zs:                                      # z: [C, T, h, w]
        h, w = z.shape[-2:]
        th, tw = (h + overlap + 1) // 2, (w + overlap + 1) // 2
        acc = weight = None
        for top in (0, h - th):
            for left in (0, w - tw):
                part = decode([z[..., top:top + th, left:left + tw]])[0].float().cpu()
                ph, pw = part.shape[-2:]
                if acc is None:
                    acc = torch.zeros(*part.shape[:-2], h * 8, w * 8)
                    weight = torch.zeros(h * 8, w * 8)
                my, mx = torch.ones(ph), torch.ones(pw)
                for m, start, size, full in ((my, top, th, h), (mx, left, tw, w)):
                    n = (2 * size - full) * 8         # overlapping pixels
                    ramp = torch.linspace(0, 1, n + 2)[1:-1]
                    if start > 0:
                        m[:n] = ramp
                    else:
                        m[-n:] = ramp.flip(0)
                mask = my[:, None] * mx[None, :]
                y, x = top * 8, left * 8
                acc[..., y:y + ph, x:x + pw] += part * mask
                weight[y:y + ph, x:x + pw] += mask
                del part
        results.append((acc / weight).to(z.device))
    return results


def _wrap_stage(obj, name, tag):
    """After each stage (VAE encode / transformer / VAE decode), log the peak VRAM and
        clear the cache so the VRAM shown in Task Manager stays close to actual use."""
    import torch
    orig = getattr(obj, name)

    def f(*a, **k):
        t0 = time.perf_counter()
        r = orig(*a, **k)
        torch.cuda.synchronize()
        print(f"[time] {tag}: {time.perf_counter() - t0:.2f} s", flush=True)
        print(f"[mem] {tag}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
              f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB", flush=True)
        torch.cuda.empty_cache()
        return r
    setattr(obj, name, f)


def _make_plain_sdpa_attention():
    """Attention for torch.compile: plain PyTorch SDPA (no context manager / try-except / flash-attn call, which would
        break the compiled graph). PyTorch itself picks the flash / memory-efficient kernel for bf16 without a mask."""
    import torch
    import torch.nn.functional as F

    def attn(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None,
             q_scale=None, causal=False, window_size=(-1, -1), deterministic=False,
             dtype=torch.bfloat16, version=None):
        out_dtype = q.dtype
        if q_scale is not None:
            q = q * q_scale
        q = q.transpose(1, 2).to(dtype)
        k = k.transpose(1, 2).to(dtype)
        v = v.transpose(1, 2).to(dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p,
                                           is_causal=causal, scale=softmax_scale)
        return o.transpose(1, 2).contiguous().to(out_dtype)
    return attn


def _torch_compile_ready():
    """(ok, reason). torch.compile on Windows needs triton-windows and the Python include/libs folders (install_torch_compile.bat)."""
    try:
        import triton  # noqa: F401
    except Exception as e:
        return False, f"triton is not importable ({type(e).__name__}); run StereoPilot-install_torch_compile.bat"
    if os.name == "nt":
        pyd = Path(sys.executable).resolve().parent
        if not (pyd / "include" / "Python.h").exists() or not list((pyd / "libs").glob("python3*.lib")):
            return False, f"Python include/libs folders are missing in {pyd}; run StereoPilot-install_torch_compile.bat"
    return True, ""


def _build_rope_table(fr_real, f, h, w):
    """RoPE cos/sin table of one latent grid (f, h, w) as float32 [f*h*w, c, 2] (same layout rule as wan rope_apply).
        fr_real: the model's complex freqs table [1024, c] seen as real [1024, c, 2] (cos, sin)."""
    c = fr_real.size(1)
    p = fr_real.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    t = __import__("torch").cat([
        p[0][:f].view(f, 1, 1, -1, 2).expand(f, h, w, -1, 2),
        p[1][:h].view(1, h, 1, -1, 2).expand(f, h, w, -1, 2),
        p[2][:w].view(1, 1, w, -1, 2).expand(f, h, w, -1, 2)], dim=3)
    return t.reshape(f * h * w, c, 2).contiguous()


def _rope_apply_fast(x, grid_sizes, freqs):
    """Real-valued RoPE (no complex64/float64, no .tolist()): x [B, L, n, d], freqs = table [s, d/2, 2] of the current grid."""
    import torch
    B, L, n, d = x.shape
    s = freqs.shape[0]
    xf = x[:, :s].float().reshape(B, s, n, d // 2, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    cos, sin = freqs[:, None, :, 0], freqs[:, None, :, 1]
    out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(3)
    if s < L:
        out = torch.cat([out, x[:, s:].float()], dim=1)
    return out


def _install_fast_forward(torch, transformer, wm, device, use_compile, max_shapes=3):
    """1) Real-valued RoPE, computed once per chunk instead of 2x per block in float64 (also faster without compile).
        2) Optional torch.compile of every transformer block (dynamic=False). Every new chunk size recompiles, so at most
           max_shapes different sizes are compiled; other sizes run eager. Any compile failure falls back to eager."""
    import gc
    import traceback
    fr_c = transformer.freqs.to(device)
    if not torch.is_complex(fr_c):
        print("[worker] fast RoPE skipped: unexpected freqs table.", flush=True)
        return
    fr_real = torch.view_as_real(fr_c).to(torch.float32).contiguous()
    orig_rope = wm.rope_apply

    # Self-check against the original implementation on a small grid; keep the original if it does not match.
    f0, h0, w0, n0, d0 = 3, 4, 5, 2, 2 * fr_c.size(1)
    xt = torch.randn(1, f0 * h0 * w0, n0, d0, device=device, dtype=torch.bfloat16)
    gs = torch.tensor([[f0, h0, w0]], dtype=torch.long)
    ref = orig_rope(xt, gs, fr_c)
    got = _rope_apply_fast(xt, gs, _build_rope_table(fr_real, f0, h0, w0))
    err = float((ref.float() - got.float()).abs().max().item())
    if not (err < 1e-3):
        print(f"[worker] fast RoPE self-check failed (max error {err:.2e}) -> original RoPE kept.", flush=True)
        return
    print(f"[worker] fast RoPE enabled (self-check max error {err:.1e}).", flush=True)

    def rope_dispatch(x, grid_sizes, freqs):
        if torch.is_complex(freqs):
            return orig_rope(x, grid_sizes, freqs)
        return _rope_apply_fast(x, grid_sizes, freqs)
    wm.rope_apply = rope_dispatch

    ps = tuple(getattr(transformer, "patch_size", (1, 2, 2)))
    orig_blocks = list(transformer.blocks)
    comp_blocks = None
    if use_compile:
        import torch._dynamo as dyn
        dyn.config.cache_size_limit = max(int(dyn.config.cache_size_limit), 512)
        if hasattr(dyn.config, "accumulated_cache_size_limit"):
            dyn.config.accumulated_cache_size_limit = max(int(dyn.config.accumulated_cache_size_limit), 8192)
        comp_blocks = [torch.compile(b, dynamic=False) for b in orig_blocks]
        print(f"[worker] torch.compile enabled for {len(comp_blocks)} transformer blocks "
              f"(compiles on the first chunk of each size; cached on disk afterwards).", flush=True)
    state = {"keys": set(), "tables": {}, "compile": comp_blocks is not None, "warned": False}

    def _use(blocks):
        for i, b in enumerate(blocks):
            transformer.blocks[i] = b

    inner = transformer.forward

    def fwd(*a, **k):
        try:
            u = (a[0] if a else k["x"])[0]
            key = (int(u.shape[1]) // ps[0], int(u.shape[2]) // ps[1], int(u.shape[3]) // ps[2])
        except Exception:
            return inner(*a, **k)
        t = state["tables"].get(key)
        if t is None:
            state["tables"].clear()
            t = _build_rope_table(fr_real, *key)
            state["tables"][key] = t
        use_c = state["compile"] and (key in state["keys"] or len(state["keys"]) < max_shapes)
        if state["compile"] and not use_c and not state["warned"]:
            state["warned"] = True
            print(f"[worker] torch.compile: {len(state['keys'])} chunk sizes are already compiled; other sizes run without it.", flush=True)
        if comp_blocks is not None:
            _use(comp_blocks if use_c else orig_blocks)
        if use_c and key not in state["keys"]:
            print(f"[worker] torch.compile: compiling for chunk grid {key} (slow only the first time) ...", flush=True)
        saved = transformer.freqs
        transformer.freqs = t
        try:
            out = inner(*a, **k)
            if use_c:
                state["keys"].add(key)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            if not use_c:
                raise
            traceback.print_exc()
            print("[worker] torch.compile failed -> running without it for the rest of this run.", flush=True)
            state["compile"] = False
            _use(orig_blocks)
            try:
                torch._dynamo.reset()
            except Exception:
                pass
            gc.collect()
            torch.cuda.empty_cache()
            return inner(*a, **k)
        finally:
            transformer.freqs = saved
    transformer.forward = fwd


def _worker_main():
    global MODEL_W, MODEL_H
    import argparse
    import traceback

    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guide", type=float, default=5.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tdtype", default="float8")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--memmode", default="auto", choices=["auto", "off", "offload", "tiled"])
    ap.add_argument("--frames", type=int, default=CHUNK_FRAMES)
    ap.add_argument("--compile", type=int, default=0)
    a = ap.parse_args()
    MODEL_W, MODEL_H = a.width, a.height

    os.chdir(PROJ)
    sys.path.insert(0, str(PROJ))

    import torch
    from utils.common import DTYPE_MAP, cache_video

    with open(a.jobs, "r", encoding="utf-8") as f:
        jobs = json.load(f)

    use_compile = bool(a.compile)
    if use_compile:
        _ok, _why = _torch_compile_ready()
        if not _ok:
            print(f"[worker] torch.compile unavailable: {_why}. Running without it.", flush=True)
            use_compile = False
        elif a.tdtype != "bfloat16":
            print("[worker] torch.compile: transformer weights are loaded as bfloat16 (float8 weights do not compile well).", flush=True)
            a.tdtype = "bfloat16"

    ck = str(CKPT / "StereoPilot.safetensors")
    cfg = {"model": {
        "type": "stereopilot",
        "ckpt_path": str(CKPT / "Wan2.1-T2V-1.3B"),
        "transformer_path": ck,
        "pretrained_path": ck,
        "dtype": DTYPE_MAP["bfloat16"],
        "transformer_dtype": DTYPE_MAP[a.tdtype],
    }}

    print("[worker] Loading model...", flush=True)
    from models import StereoPilot
    import models.wan as _mw
    import wan.modules.attention as _wa
    import wan.modules.model as _wm
    from wan import configs as _wcfg
    if use_compile:
        _sdpa = _make_plain_sdpa_attention()
        _wa.flash_attention = _sdpa
        _wm.flash_attention = _sdpa
        print("[worker] torch.compile: plain PyTorch SDPA attention.", flush=True)
    elif not (_wa.FLASH_ATTN_2_AVAILABLE or _wa.FLASH_ATTN_3_AVAILABLE):
        _sdpa = _make_sdpa_attention()
        _wa.flash_attention = _sdpa
        _wm.flash_attention = _sdpa
        print("[worker] flash-attn not found -> using PyTorch SDPA (memory-efficient) attention.", flush=True)
    torch.set_grad_enabled(False)

    import gc
    device = "cuda:0"

    # For testing: SP_VRAM_LIMIT_GB=12 limits this process to 12GB
    # (simulates a 12GB card on a 16GB card). OOM occurs if that is really not enough.
    _lim = os.environ.get("SP_VRAM_LIMIT_GB", "").strip()
    if _lim:
        try:
            _tot = torch.cuda.get_device_properties(0).total_memory / 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, float(_lim) / _tot))
            print(f"[worker] VRAM limit simulated: {_lim} GiB (card: {_tot:.1f} GiB)", flush=True)
        except Exception as e:
            print(f"[worker] VRAM limit failed: {e}", flush=True)

    # --- Low RAM / low VRAM handling ---------------------------------------------------
    # The original pipeline reads the transformer while T5 (11GB) is in RAM, so peak RAM exceeds 20GB.
    # Therefore (1) open T5 with mmap, turn the prompts into embeddings first and discard it,
    #       (2) block the pipeline from loading T5 again and load only the transformer/VAE.
    print("[worker] Encoding prompts (low-RAM/VRAM: mmap + layer-by-layer)...", flush=True)
    _wc = _wcfg.t2v_1_3B
    _ckdir = CKPT / "Wan2.1-T2V-1.3B"
    _orig_load = torch.load

    def _mmap_load(*aa, **kk):
        kk.setdefault("mmap", True)
        try:
            return _orig_load(*aa, **kk)
        except Exception:
            kk.pop("mmap", None)
            return _orig_load(*aa, **kk)
    torch.load = _mmap_load
    try:
        _te = _mw.T5EncoderModel(text_len=_wc.text_len, dtype=DTYPE_MAP["bfloat16"], device="cpu",
                                 checkpoint_path=str(_ckdir / _wc.t5_checkpoint),
                                 tokenizer_path=str(_ckdir / _wc.t5_tokenizer), shard_fn=None)
    finally:
        torch.load = _orig_load
    ctx_cache = _encode_texts_lowvram(_te, sorted({j["prompt"] for j in jobs}), device,
                                      DTYPE_MAP["bfloat16"])
    del _te
    gc.collect()
    torch.cuda.empty_cache()
    _mw.T5EncoderModel = _NoT5               # Skip T5 loading when the pipeline is created later

    model = StereoPilot.StereoPilotPipeline(cfg)
    model.load_diffusion_model()
    model.register_custom_op()
    model.transformer.eval()
    gc.collect()

    # The official StereoPilot.sample() hard-codes size_bucket=(832, 480, 81) in preprocessing and uses only 81 frames.
    # Wrap the preprocessor so it always uses a.frames frames, making the chunk length configurable.
    # The chunk length can differ per job (Auto mode), so keep a holder with the current value and update it before each job.
    _cur_frames = [a.frames]
    _pp_orig = model.get_preprocess_media_file_fn

    class _PP:
        def __init__(self, pp):
            self.pp = pp

        def __call__(self, spec, mask_filepath=None, size_bucket=None, is_control=False):
            return self.pp(spec, mask_filepath=mask_filepath,
                           size_bucket=(MODEL_W, MODEL_H, _cur_frames[0]), is_control=is_control)
    model.get_preprocess_media_file_fn = lambda: _PP(_pp_orig())
    print(f"[worker] Chunk length: default {_cur_frames[0]} frames (per-job override supported).", flush=True)

    model.transformer.to(device)
    model.vae.model.to(device)
    model.vae.mean = model.vae.mean.to(device)
    model.vae.std = model.vae.std.to(device)
    if a.memmode != "off":
        # Run the VAE in bf16 (half the weight/activation memory of fp32). Encoding calls the model directly, so wrap it in autocast.
        model.vae.model.to(torch.bfloat16)
        model.vae.dtype = torch.bfloat16
        _enc = model.vae.model.encode

        def _enc_bf16(x, scale):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return _enc(x.to(torch.bfloat16), scale)
        model.vae.model.encode = _enc_bf16
        print("[worker] Low-VRAM mode: VAE in bf16.", flush=True)
    try:
        _install_fast_forward(torch, model.transformer, _wm, device, use_compile)
    except Exception:
        traceback.print_exc()
        print("[worker] fast forward setup failed -> original forward is used.", flush=True)
    _wrap_stage(model.vae.model, "encode", "VAE encode")
    _wrap_stage(model.transformer, "forward", "transformer")
    # "tiled" (auto: 8GB or less): decode in spatial tiles (the full-frame decode does not fit)
    _gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    try:
        _gb = min(_gb, float(_lim)) if _lim else _gb
    except ValueError:
        pass
    _mode = a.memmode
    if _mode == "auto":
        _mode = "tiled" if _gb <= 8.5 else "offload" if _gb <= 12.5 else "off"
    if _mode == "tiled":
        _full_decode = model.vae.decode
        model.vae.decode = lambda zs: _tiled_decode(torch, _full_decode, zs)
        print("[worker] Low-VRAM mode: VAE decode in 2x2 tiles.", flush=True)
    _wrap_stage(model.vae, "decode", "VAE decode")
    # "offload" / "tiled": keep the transformer in RAM while the VAE encodes / decodes
    if _mode in ("offload", "tiled"):
        def _place_transformer(obj, name, where):
            orig = getattr(obj, name)

            def run(*aa, **kk):
                model.transformer.to(where)
                if where == "cpu":
                    gc.collect()
                    torch.cuda.empty_cache()
                return orig(*aa, **kk)
            setattr(obj, name, run)
        _place_transformer(model.vae.model, "encode", "cpu")
        _place_transformer(model.transformer, "forward", device)
        _place_transformer(model.vae, "decode", "cpu")
        model.transformer.to("cpu")
        torch.cuda.empty_cache()
        print("[worker] Low-VRAM mode: transformer is offloaded to RAM during VAE encode/decode.", flush=True)
    try:
        free, total = torch.cuda.mem_get_info()
        print(f"[worker] VRAM after load: {(total - free) / 2**30:.1f} / {total / 2**30:.1f} GiB", flush=True)
    except Exception:
        pass
    print("[worker] Model ready.", flush=True)

    n = len(jobs)
    failed = 0
    for i, job in enumerate(jobs, 1):
        print(f"[JOB_START] {i} {n}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        try:
            ctx = ctx_cache[job["prompt"]]
            _f = int(job.get("frames", a.frames))
            _cur_frames[0] = _f
            print(f"[worker] job {i}: chunk {_f} frames", flush=True)
            video = model.sample(
                prompt=None,
                context=ctx,
                context_lens=[c.size(0) for c in ctx],
                video_condition=job["video"],
                size=(MODEL_W, MODEL_H),
                frame_num=_f,
                shift=a.shift,
                sample_solver="unipc",
                sampling_steps=a.steps,
                guide_scale=a.guide,
                n_prompt="",
                seed=a.seed,
                domain_label=1,
            )
            saved_hq = False
            try:
                saved_hq = _save_right_hq(video, job["out"], MODEL_FPS)
            except Exception:
                traceback.print_exc()
            if not saved_hq:
                print("[worker] high-quality save unavailable; using default cache_video.", flush=True)
                cache_video(tensor=video[None], save_file=job["out"], fps=MODEL_FPS,
                            nrow=1, normalize=True, value_range=(-1, 1))
            if not os.path.exists(job["out"]):
                raise RuntimeError("output video was not written")
            del video
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[JOB_DONE] {i} {n}", flush=True)
        except Exception:
            failed += 1
            traceback.print_exc()
            print(f"[JOB_FAIL] {i} {n}", flush=True)
            try:
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
    print(f"[worker] Finished. failed={failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
    sys.exit(0)

# =============================================================================
# Scene-cut detector mode (separate process so TensorFlow never touches the GUI /
# StereoPilot VRAM; the process exits right after detection)
# =============================================================================

def _make_transnetv2_class():
    """PyTorch port of TransNetV2 (soCzech/TransNetV2 inference-pytorch structure). Layer names must match the .pth keys.
        Defined inside a function so that torch is imported only in the detection process."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_

    class Conv3DConfigurable(nn.Module):
        def __init__(self, in_filters, filters, dilation_rate, separable=True, use_bias=True):
            super().__init__()
            if separable:
                self.layers = nn.ModuleList([
                    nn.Conv3d(in_filters, 2 * filters, kernel_size=(1, 3, 3),
                              dilation=(1, 1, 1), padding=(0, 1, 1), bias=False),
                    nn.Conv3d(2 * filters, filters, kernel_size=(3, 1, 1),
                              dilation=(dilation_rate, 1, 1), padding=(dilation_rate, 0, 0), bias=use_bias)])
            else:
                self.layers = nn.ModuleList([
                    nn.Conv3d(in_filters, filters, kernel_size=3,
                              dilation=(dilation_rate, 1, 1), padding=(dilation_rate, 1, 1), bias=use_bias)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class DilatedDCNNV2(nn.Module):
        def __init__(self, in_filters, filters, batch_norm=True, activation=None):
            super().__init__()
            self.Conv3D_1 = Conv3DConfigurable(in_filters, filters, 1, use_bias=not batch_norm)
            self.Conv3D_2 = Conv3DConfigurable(in_filters, filters, 2, use_bias=not batch_norm)
            self.Conv3D_4 = Conv3DConfigurable(in_filters, filters, 4, use_bias=not batch_norm)
            self.Conv3D_8 = Conv3DConfigurable(in_filters, filters, 8, use_bias=not batch_norm)
            self.bn = nn.BatchNorm3d(filters * 4, eps=1e-3) if batch_norm else None
            self.activation = activation

        def forward(self, x):
            x = torch.cat([self.Conv3D_1(x), self.Conv3D_2(x), self.Conv3D_4(x), self.Conv3D_8(x)], dim=1)
            if self.bn is not None:
                x = self.bn(x)
            if self.activation is not None:
                x = self.activation(x)
            return x

    class StackedDDCNNV2(nn.Module):
        def __init__(self, in_filters, n_blocks, filters, shortcut=True, pool_type="avg"):
            super().__init__()
            self.shortcut = shortcut
            self.DDCNN = nn.ModuleList([
                DilatedDCNNV2(in_filters if i == 1 else filters * 4, filters,
                              activation=F_.relu if i != n_blocks else None) for i in range(1, n_blocks + 1)])
            self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2)) if pool_type == "max" else nn.AvgPool3d(kernel_size=(1, 2, 2))

        def forward(self, x):
            shortcut = None
            for block in self.DDCNN:
                x = block(x)
                if shortcut is None:
                    shortcut = x
            x = F_.relu(x)
            if self.shortcut is not None:
                x = x + shortcut
            return self.pool(x)

    def _lookup(sim, lookup_window):
        b, t = sim.shape[0], sim.shape[1]
        pad = (lookup_window - 1) // 2
        sim = F_.pad(sim, (pad, pad))
        bi = torch.arange(0, b, device=sim.device).view([b, 1, 1]).repeat([1, t, lookup_window])
        ti = torch.arange(0, t, device=sim.device).view([1, t, 1]).repeat([b, 1, lookup_window])
        li = torch.arange(0, lookup_window, device=sim.device).view([1, 1, lookup_window]).repeat([b, t, 1]) + ti
        return sim[bi, ti, li]

    class FrameSimilarity(nn.Module):
        def __init__(self, in_filters, similarity_dim=128, lookup_window=101, output_dim=128, use_bias=False):
            super().__init__()
            self.projection = nn.Linear(in_filters, similarity_dim, bias=use_bias)
            self.fc = nn.Linear(lookup_window, output_dim)
            self.lookup_window = lookup_window

        def forward(self, inputs):
            x = torch.cat([torch.mean(x, dim=[3, 4]) for x in inputs], dim=1)
            x = torch.transpose(x, 1, 2)
            x = F_.normalize(self.projection(x), p=2, dim=2)
            sim = torch.bmm(x, x.transpose(1, 2))
            return F_.relu(self.fc(_lookup(sim, self.lookup_window)))

    class ColorHistograms(nn.Module):
        def __init__(self, lookup_window=101, output_dim=None):
            super().__init__()
            self.fc = nn.Linear(lookup_window, output_dim) if output_dim is not None else None
            self.lookup_window = lookup_window

        @staticmethod
        def compute_color_histograms(frames):
            b, t, h, w, c = frames.shape
            flat = frames.reshape(b * t, h * w, 3).to(torch.int32)   # Shifting uint8 would overflow, so compute in int32
            R, G, B = flat[:, :, 0], flat[:, :, 1], flat[:, :, 2]
            binned = ((R >> 5) << 6) + ((G >> 5) << 3) + (B >> 5)
            prefix = (torch.arange(0, b * t, device=frames.device) << 9).view(-1, 1)
            binned = (binned + prefix).view(-1)
            hist = torch.zeros(b * t * 512, dtype=torch.int32, device=frames.device)
            hist.scatter_add_(0, binned.long(), torch.ones(len(binned), dtype=torch.int32, device=frames.device))
            return F_.normalize(hist.view(b, t, 512).float(), p=2, dim=2)

        def forward(self, inputs):
            x = self.compute_color_histograms(inputs)
            sim = _lookup(torch.bmm(x, x.transpose(1, 2)), self.lookup_window)
            return F_.relu(self.fc(sim)) if self.fc is not None else sim

    class TransNetV2(nn.Module):
        def __init__(self, F=16, L=3, S=2, D=1024):
            super().__init__()
            self.SDDCNN = nn.ModuleList(
                [StackedDDCNNV2(in_filters=3, n_blocks=S, filters=F)] +
                [StackedDDCNNV2(in_filters=(F * 2 ** (i - 1)) * 4, n_blocks=S, filters=F * 2 ** i) for i in range(1, L)])
            self.frame_sim_layer = FrameSimilarity(sum([(F * 2 ** i) * 4 for i in range(L)]),
                                                   lookup_window=101, output_dim=128, similarity_dim=128, use_bias=True)
            self.color_hist_layer = ColorHistograms(lookup_window=101, output_dim=128)
            self.dropout = nn.Dropout(0.5)
            self.fc1 = nn.Linear(((F * 2 ** (L - 1)) * 4) * 3 * 6 + 128 + 128, D)
            self.cls_layer1 = nn.Linear(D, 1)
            self.cls_layer2 = nn.Linear(D, 1)
            self.eval()

        def forward(self, inputs):          # inputs: uint8 [B, T, 27, 48, 3]
            x = inputs.permute([0, 4, 1, 2, 3]).float().div_(255.)
            feats = []
            for block in self.SDDCNN:
                x = block(x)
                feats.append(x)
            x = x.permute(0, 2, 3, 4, 1)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = torch.cat([self.frame_sim_layer(feats), x], 2)
            x = torch.cat([self.color_hist_layer(inputs), x], 2)
            x = F_.relu(self.fc1(x))
            x = self.dropout(x)
            return self.cls_layer1(x), {"many_hot": self.cls_layer2(x)}

    return TransNetV2


def _detect_main():
    import argparse
    import traceback
    ap = argparse.ArgumentParser()
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--args", required=True)
    a = ap.parse_args()
    with open(a.args, "r", encoding="utf-8") as f:
        p = json.load(f)

    import numpy as np
    try:
        # 1) Extract 48x27 RGB frames (TransNetV2 input format)
        cmd = [p["ffmpeg"], "-v", "error"] + list(p["pre"]) + ["-i", p["src"], "-an",
               "-vf", f"fps={p['fps']},scale=48:27", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NOWIN)
        frames = np.frombuffer(r.stdout, np.uint8)
        frames = frames[: len(frames) // (27 * 48 * 3) * (27 * 48 * 3)].reshape([-1, 27, 48, 3])
        total = int(len(frames))
        if total == 0:
            raise RuntimeError("no frames decoded: " + r.stderr.decode("utf-8", "replace")[-300:])
        print(f"[detect] frames: {total}", flush=True)

        # 2) TransNetV2 (PyTorch port). Same windowing as the original predict_frames: 100-frame window, step of 50,
        #    only the middle [25:75] is used (ends are padded by repeating the first/last frame)
        import torch
        wpath = str(TN_WEIGHTS)
        if not os.path.isfile(wpath):
            raise FileNotFoundError(f"TransNetV2 weights not found: {wpath} (run Install-SceneCut.bat)")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = _make_transnetv2_class()()
        model.load_state_dict(torch.load(wpath, map_location="cpu"))
        model.eval().to(dev)
        print(f"[detect] TransNetV2 (PyTorch) on {dev}", flush=True)

        pad_s = 25
        pad_e = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)
        padded = np.concatenate([np.expand_dims(frames[0], 0)] * pad_s + [frames]
                                + [np.expand_dims(frames[-1], 0)] * pad_e, 0)
        preds, ptr = [], 0
        with torch.inference_mode():
            while ptr + 100 <= len(padded):
                inp = torch.from_numpy(np.ascontiguousarray(padded[ptr:ptr + 100][np.newaxis])).to(dev)
                ptr += 50
                logits, _d = model(inp)
                preds.append(torch.sigmoid(logits).cpu().numpy()[0, 25:75, 0])
                if len(preds) % 20 == 0:
                    print(f"[detect] {min(len(preds) * 50, total)}/{total}", flush=True)
        single = np.concatenate(preds)[:total]

        thr = max(0.01, min(0.99, float(p["threshold"]) / 100.0))
        pb = (single > thr).astype(np.uint8)
        raw, t, t_prev, start = [], -1, 0, 0
        for i, t in enumerate(pb):
            if t_prev == 1 and t == 0:
                start = i
            if t_prev == 0 and t == 1 and i != 0:
                raw.append([start, i])
            t_prev = t
        if t == 0:
            raw.append([start, i])
        if not raw:
            raw = [[0, total - 1]]

        # 3) Tidy the VSM scene list (joined without gaps)
        min_len, end_off = int(p["min_len"]), int(p["end_offset"])
        scenes, prev_end = [], 0
        for _s, end_f in raw:
            s0 = prev_end
            e0 = int(end_f) + 1 + end_off
            if e0 <= s0:
                continue
            if (e0 - s0) < min_len:
                e0 = s0 + min_len
            e0 = min(e0, total)
            scenes.append((s0, e0))
            prev_end = e0
        if not scenes:
            scenes = [(0, total)]
        elif scenes[-1][1] < total:
            scenes[-1] = (scenes[-1][0], total)
        with open(p["out"], "w", encoding="utf-8") as f:
            json.dump({"total": total, "scenes": scenes}, f)
        print(f"[detect] scenes: {len(scenes)}", flush=True)
        sys.exit(0)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        print("[detect] FAILED", flush=True)
        sys.exit(2)


if __name__ == "__main__" and "--detect" in sys.argv:
    _detect_main()
    sys.exit(0)



# =============================================================================
# GUI mode
# =============================================================================
import numpy as np
import cv2

try:
    from PySide6.QtCore import Qt, QThread, Signal, QTime, QEventLoop, QRegularExpression, QTimer, QEvent
    from PySide6.QtGui import QDesktopServices, QIntValidator, QRegularExpressionValidator, QFontMetrics
    from PySide6.QtCore import QUrl
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
        QLabel, QComboBox, QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox, QTimeEdit,
        QCheckBox, QRadioButton, QButtonGroup, QGroupBox, QTextEdit, QFileDialog, QProgressBar, QMessageBox,
        QListWidget, QAbstractItemView, QProgressDialog, QToolTip,
    )
except ImportError:
    print("[Error] PySide6 is required: python-embed\\python.exe -m pip install PySide6-Essentials")
    sys.exit(1)

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".mpg", ".mpeg"}

# ---- ffmpeg: use the program folder, then system PATH; download automatically if missing (same as conversion3d)
_FFMPEG = None
FFMPEG_BUILDS_API_URL = "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest"


def _exe_name(name: str) -> str:
    return name + (".exe" if os.name == "nt" else "")


def find_executable(name: str) -> str | None:
    local = ROOT / _exe_name(name)
    if local.is_file():
        return str(local)
    return shutil.which(name)


def ffmpeg_exe() -> str:
    global _FFMPEG
    if _FFMPEG and Path(_FFMPEG).is_file():
        return _FFMPEG
    found = find_executable("ffmpeg")
    if found:
        _FFMPEG = found
        return found
    return "ffmpeg"


def ffmpeg_missing() -> bool:
    return find_executable("ffmpeg") is None


def _ffmpeg_asset_name() -> str | None:
    if os.name == "nt":
        return "ffmpeg-master-latest-win64-gpl.zip"
    if sys.platform.startswith("linux"):
        return "ffmpeg-master-latest-linux64-gpl.tar.xz"
    return None


def download_and_install_ffmpeg(progress_cb=None, cancel_cb=None) -> tuple[bool, str]:
    asset_name = _ffmpeg_asset_name()
    if asset_name is None:
        return False, "No matching ffmpeg build for this platform."
    try:
        req = urllib.request.Request(FFMPEG_BUILDS_API_URL, headers={
            "User-Agent": "stereopilot-ffmpeg-installer", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return False, f"Failed to query the latest release info: {e}"
    url = next((a.get("browser_download_url") for a in data.get("assets", []) if a.get("name") == asset_name), None)
    if not url:
        return False, "Could not find a matching ffmpeg build for this platform."

    tmp_dir = Path(tempfile.mkdtemp(prefix="ffmpeg_dl_"))
    arc = tmp_dir / asset_name

    def _hook(block_num, block_size, total_size):
        if progress_cb is not None and total_size > 0:
            progress_cb(min(100, int(block_num * block_size * 100 / total_size)))
        if cancel_cb is not None and cancel_cb():
            raise RuntimeError("Download cancelled by user.")

    try:
        urllib.request.urlretrieve(url, str(arc), reporthook=_hook)
        ex = tmp_dir / "extracted"
        if asset_name.endswith(".zip"):
            with zipfile.ZipFile(arc) as zf:
                zf.extractall(ex)
        else:
            with tarfile.open(arc) as tf:
                tf.extractall(ex)
        src_ff = next(ex.rglob(_exe_name("ffmpeg")), None)
        src_fp = next(ex.rglob(_exe_name("ffprobe")), None)
        if src_ff is None:
            return False, "Downloaded archive did not contain the ffmpeg executable."
        for src in (src_ff, src_fp):
            if src is not None:
                dst = ROOT / src.name
                shutil.copy2(src, dst)
                if os.name != "nt":
                    os.chmod(dst, 0o755)
        return True, ""
    except Exception as e:
        return False, str(e)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class FFmpegDownloadWorker(QThread):
    progress = Signal(int)
    done = Signal(bool, str)

    def __init__(self):
        super().__init__()
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        ok, err = download_and_install_ffmpeg(self.progress.emit, lambda: self._cancelled)
        self.done.emit(ok, err)


def ensure_ffmpeg_available(parent, t: dict, log=None) -> bool:
    """True if ffmpeg exists. Otherwise, with user consent, download and install it into the program folder."""
    global _FFMPEG
    if not ffmpeg_missing():
        return True
    if QMessageBox.question(parent, t["ffmpeg_title"], t["ffmpeg_lic_msg"],
                            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) != QMessageBox.Yes:
        QMessageBox.warning(parent, t["ffmpeg_title"], t["ffmpeg_missing_msg"].format(dir=ROOT))
        return False
    if log:
        log("[Info] ffmpeg not found. Downloading FFmpeg (GPL v3) from FFmpeg-Builds...")
    dlg = QProgressDialog(t["ffmpeg_dl_msg"], "Cancel", 0, 100, parent)
    dlg.setWindowTitle(t["ffmpeg_title"])
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setValue(0)
    worker = FFmpegDownloadWorker()
    result = {"ok": False, "err": ""}

    def _done(ok, err):
        result["ok"], result["err"] = ok, err
        dlg.close()

    worker.progress.connect(dlg.setValue)
    worker.done.connect(_done)
    dlg.canceled.connect(worker.cancel)
    loop = QEventLoop()
    worker.done.connect(loop.quit)
    worker.start()
    loop.exec()
    worker.wait()
    _FFMPEG = None
    if result["ok"] and not ffmpeg_missing():
        if log:
            log(f"[Info] FFmpeg installed to: {ROOT}")
        return True
    QMessageBox.critical(parent, t["ffmpeg_title"], t["ffmpeg_fail"].format(
        err=result["err"] or "Downloaded files were not recognized.", dir=ROOT))
    return False


def tn_weights_valid(path: Path = TN_WEIGHTS) -> bool:
    """Check the weights file: size + header (PyTorch zip 'PK' or pickle 0x80). Filters out error pages (HTML) and the like."""
    try:
        if path.stat().st_size < TN_MIN_BYTES:
            return False
        with open(path, "rb") as f:
            head = f.read(4)
        return head[:2] == b"PK" or head[:1] == b"\x80"
    except OSError:
        return False


def download_tn_weights(progress_cb=None, cancel_cb=None) -> tuple[bool, str]:
    """Download the TransNetV2 weights and save them as TN_WEIGHTS. (success, error message)"""
    part = TN_WEIGHTS.with_name(TN_WEIGHTS.name + ".part")
    try:
        req = urllib.request.Request(TN_URL, headers={"User-Agent": "Mozilla/5.0 StereoPilot-GUI"})
        got, total = 0, 0
        with urllib.request.urlopen(req, timeout=30) as resp, open(part, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                if cancel_cb is not None and cancel_cb():
                    raise RuntimeError("Download cancelled by user.")
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
                got += len(buf)
                if progress_cb is not None and total > 0:
                    progress_cb(min(99, int(got * 100 / total)))
        if total and got != total:
            raise RuntimeError(f"incomplete download ({got}/{total} bytes)")
        if not tn_weights_valid(part):
            raise RuntimeError("downloaded file is not a valid weights file")
        os.replace(part, TN_WEIGHTS)
        return True, ""
    except Exception as e:
        return False, str(e)
    finally:
        try:
            part.unlink()
        except OSError:
            pass


class TNDownloadWorker(QThread):
    progress = Signal(int)
    done = Signal(bool, str)

    def __init__(self):
        super().__init__()
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        ok, err = download_tn_weights(self.progress.emit, lambda: self._cancelled)
        self.done.emit(ok, err)


def ensure_tn_weights(parent, t: dict, log=None) -> str:
    """"ok" if the scene-cut model exists. Otherwise download it automatically and return "ok".
        On failure, ask whether to continue without scene cut: "off" (disabled for this run only) or "cancel"."""
    if tn_weights_valid():
        return "ok"
    try:
        TN_WEIGHTS.unlink()          # If a broken file exists, delete it and download again
    except OSError:
        pass
    if log:
        log("[Info] Scene-cut model not found. Downloading TransNetV2 weights...")
    dlg = QProgressDialog(t["tn_dl_msg"], "Cancel", 0, 100, parent)
    dlg.setWindowTitle(t["tn_title"])
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setValue(0)
    worker = TNDownloadWorker()
    result = {"ok": False, "err": ""}

    def _done(ok, err):
        result["ok"], result["err"] = ok, err
        dlg.close()

    worker.progress.connect(dlg.setValue)
    worker.done.connect(_done)
    dlg.canceled.connect(worker.cancel)
    loop = QEventLoop()
    worker.done.connect(loop.quit)
    worker.start()
    loop.exec()
    worker.wait()
    if result["ok"] and tn_weights_valid():
        if log:
            log(f"[Info] Scene-cut model saved: {TN_WEIGHTS}")
        return "ok"
    if log:
        log(f"[Warn] Scene-cut model download failed: {result['err']}")
    ans = QMessageBox.question(parent, t["tn_title"],
                               t["tn_fail"].format(err=result["err"] or "unknown", url=TN_URL, path=TN_WEIGHTS),
                               QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
    return "off" if ans == QMessageBox.Yes else "cancel"


def probe_duration(src: str) -> float:
    try:
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", src], stderr=subprocess.PIPE,
                           stdout=subprocess.DEVNULL, creationflags=NOWIN)
        txt = r.stderr.decode("utf-8", "replace")
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    except Exception:
        pass
    return 0.0


def probe_fps(src: str) -> float:
    """FPS of the source video. 0.0 on failure"""
    try:
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", src], stderr=subprocess.PIPE,
                           stdout=subprocess.DEVNULL, creationflags=NOWIN)
        txt = r.stderr.decode("utf-8", "replace")
        m = re.search(r"(\d+(?:\.\d+)?)\s*fps", txt)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return 0.0


def probe_size(src: str) -> tuple[int, int]:
    """(width, height) of the source video, accounting for rotation metadata. (0, 0) on failure"""
    try:
        r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", src], stderr=subprocess.PIPE,
                           stdout=subprocess.DEVNULL, creationflags=NOWIN)
        txt = r.stderr.decode("utf-8", "replace")
        m = re.search(r"Video:[^\n]*?,\s*(\d{2,5})x(\d{2,5})", txt)
        if m:
            w, h = int(m.group(1)), int(m.group(2))
            rot = re.search(r"rotation of (-?\d+(?:\.\d+)?) degrees", txt)
            if rot and int(round(abs(float(rot.group(1))))) % 180 == 90:
                w, h = h, w
            return w, h
    except Exception:
        pass
    return 0, 0


def fps_expr(f: float) -> str:
    """FPS string to pass to ffmpeg (exact fraction for NTSC rates)."""
    for num, val in (("24000/1001", 23.976), ("30000/1001", 29.97), ("60000/1001", 59.94)):
        if abs(f - val) < 0.02:
            return num
    return f"{f:.3f}".rstrip("0").rstrip(".")


def fps_value(expr: str) -> float:
    if "/" in expr:
        a, b = expr.split("/")
        return float(a) / float(b)
    return float(expr)


def kill_tree(proc: subprocess.Popen | None):
    if proc is None or proc.poll() is not None:
        return
    try:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NOWIN)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---- stereo packing (all frames are BGR uint8) --------------------------------
VR_NAMES = {"hsbs": "LR_Half_SBS", "fsbs": "LRF_Full_SBS", "tb": "TB_Half_TB",
            "ftb": "TBF_Full_TB", "anaglyph": "anaglyph", "half-anaglyph": "half-anaglyph"}


SHARPEN_AMOUNT = 0.5     # unsharp-mask strength applied to the clip-L (model input) file when the "Sharpen" option is checked
SHARPEN_SIGMA = 1.0      # blur radius of the unsharp mask (pixels)


def _sharpen(img: np.ndarray, amount: float = SHARPEN_AMOUNT, sigma: float = SHARPEN_SIGMA) -> np.ndarray:
    """Unsharp mask: out = img + amount * (img - blur(img)). Used on the intermediate clip-L file (model input, after the gamma)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def pack_frame(left: np.ndarray, right: np.ndarray, fmt: str) -> np.ndarray:
    h, w = left.shape[:2]
    if fmt == "fsbs":
        return np.hstack([left, right])
    if fmt == "hsbs":
        l = cv2.resize(left, (w // 2, h), interpolation=cv2.INTER_AREA)
        r = cv2.resize(right, (w // 2, h), interpolation=cv2.INTER_AREA)
        return np.hstack([l, r])
    if fmt == "ftb":
        return np.vstack([left, right])
    if fmt == "tb":
        l = cv2.resize(left, (w, h // 2), interpolation=cv2.INTER_AREA)
        r = cv2.resize(right, (w, h // 2), interpolation=cv2.INTER_AREA)
        return np.vstack([l, r])
    if fmt in ("anaglyph", "half-anaglyph"):
        out = np.empty_like(left)
        out[:, :, 2] = left[:, :, 2] if fmt == "anaglyph" else cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        out[:, :, 1] = right[:, :, 1]
        out[:, :, 0] = right[:, :, 0]
        return out
    raise ValueError(f"Unsupported format: {fmt}")


# ---- Dark-scene input brightening (model input only) -------------------------------------------
# The model can break down on dark input (noisy shapes, vertical streaks). When "Auto Gamma" is on, each
# model input chunk whose average brightness (black bars excluded) is below BRIGHT_DARK_THRESHOLD is brightened
# with a fixed luma gamma (BRIGHT_DARK_GAMMA). Brighter chunks are left untouched.
# The final left eye is the original video, so the brightening never reaches the output; the model right eye
# is converted back (inverse gamma) before it is blended in.
BRIGHT_ENABLE = True
BRIGHT_DARK_THRESHOLD = 0.32   # chunk average luma (0-1) below this = "dark scene" (raise to catch more scenes, lower to catch fewer)
BRIGHT_DARK_GAMMA = 1.9        # gamma applied to dark chunks (higher = brighter model input)
BRIGHT_SAMPLES = 8             # frames sampled per chunk to measure brightness
BRIGHT_MODE = "all"            # "all" = brighten every chunk (pure black excepted); "auto" = only the chunks picked by the rules below
BRIGHT_CURVE = "shadow"        # "shadow" = lift only the dark tones (highlights/midtones barely change; far less side effect
                               # if a bright scene is brightened by mistake). "gamma" = the old plain gamma curve.
BRIGHT_LIFT_POWER = 2.5        # shadow curve: highlight protection (higher = highlights/midtones touched even less)
# Extra rules (mean luma alone cannot tell these scenes apart):
BRIGHT_VERY_DARK = 0.15        # mean luma below this = always brightened, whatever the colours
BRIGHT_DARK_MAX_SAT = 0.36     # a dark-ish chunk (mean < BRIGHT_DARK_THRESHOLD) with MORE colour saturation than this is left alone
                               # (warm, strongly lit stage scenes with black clothes; they are fine for the model)
BRIGHT_FLAT_MAX_SAT = 0.22     # flat scene rule: low saturation ...
BRIGHT_FLAT_MAX_STD = 0.15     # ... and low contrast (luma std) ...
BRIGHT_FLAT_MAX_MEAN = 0.60    # ... and not a bright/white scene -> brightened even though the average is mid-range
_LUMA_LUTS = {}


def _luma_gamma(img: np.ndarray, g: float, inverse: bool = False) -> np.ndarray:
    """Brighten the luma only (chroma untouched). g = strength (same scale as a gamma value). inverse=True undoes the brightening.
    BRIGHT_CURVE="shadow": y = x + (x^(1/g) - x) * (1-x)^BRIGHT_LIFT_POWER  (dark tones lifted like gamma g, highlights ~unchanged);
    the inverse is the numerically inverted curve, so a round trip is exact to <1 level."""
    key = (round(float(g), 4), bool(inverse), BRIGHT_CURVE, float(BRIGHT_LIFT_POWER))
    lut = _LUMA_LUTS.get(key)
    if lut is None:
        x = np.arange(256, dtype=np.float64) / 255.0
        if BRIGHT_CURVE == "shadow":
            y = x + (np.power(x, 1.0 / float(g)) - x) * np.power(1.0 - x, float(BRIGHT_LIFT_POWER))
            y = np.maximum.accumulate(np.clip(y, 0.0, 1.0))
            f = np.interp(x, y, x) if inverse else y
        else:
            f = np.power(x, float(g) if inverse else 1.0 / float(g))
        lut = np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)
        _LUMA_LUTS[key] = lut
    ycc = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.LUT(ycc[..., 0], lut)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def _chunk_mean_luma(frames) -> float:
    """Average luma (0-1) of a model chunk, measured on BRIGHT_SAMPLES frames with black bars excluded."""
    n = len(frames)
    idx = sorted({int(round(i * (n - 1) / max(1, BRIGHT_SAMPLES - 1))) for i in range(BRIGHT_SAMPLES)})
    grays = []
    for i in idx:
        a = np.frombuffer(frames[i], np.uint8).reshape(MODEL_H, MODEL_W, 3)
        grays.append(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY))
    g = np.stack(grays)
    rows = g.max(axis=(0, 2)) > 24         # skip black bars (letterbox / pillarbox)
    cols = g.max(axis=(0, 1)) > 24
    if rows.sum() >= MODEL_H // 5 and cols.sum() >= MODEL_W // 5:
        g = g[:, rows][:, :, cols]
    return float(g.mean()) / 255.0


def _chunk_stats(frames):
    """(mean luma 0-1, luma std 0-1, mean HSV saturation 0-1) of a model chunk; same samples/black-bar exclusion as _chunk_mean_luma."""
    n = len(frames)
    idx = sorted({int(round(i * (n - 1) / max(1, BRIGHT_SAMPLES - 1))) for i in range(BRIGHT_SAMPLES)})
    imgs = [np.frombuffer(frames[i], np.uint8).reshape(MODEL_H, MODEL_W, 3) for i in idx]
    g = np.stack([cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in imgs])
    sat = np.stack([cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[..., 1] for a in imgs])
    rows = g.max(axis=(0, 2)) > 24
    cols = g.max(axis=(0, 1)) > 24
    if rows.sum() >= MODEL_H // 5 and cols.sum() >= MODEL_W // 5:
        g = g[:, rows][:, :, cols]
        sat = sat[:, rows][:, :, cols]
    gf = g.astype(np.float32) / 255.0
    return float(gf.mean()), float(gf.std()), float(sat.mean()) / 255.0


def _bright_decide(frames):
    """Returns (gamma, mean, std, sat, reason). gamma 1.0 = leave as is."""
    m, sd, sat = _chunk_stats(frames)
    if m <= 0.005:                                         # (almost) pure black (fade etc.)
        return 1.0, m, sd, sat, "black"
    if BRIGHT_MODE == "all":
        return float(BRIGHT_DARK_GAMMA), m, sd, sat, "all"
    if m < BRIGHT_VERY_DARK:
        return float(BRIGHT_DARK_GAMMA), m, sd, sat, "very dark"
    if m < BRIGHT_DARK_THRESHOLD:
        if sat > BRIGHT_DARK_MAX_SAT:
            return 1.0, m, sd, sat, "dark but strongly coloured"
        return float(BRIGHT_DARK_GAMMA), m, sd, sat, "dark"
    if m < BRIGHT_FLAT_MAX_MEAN and sat < BRIGHT_FLAT_MAX_SAT and sd < BRIGHT_FLAT_MAX_STD:
        return float(BRIGHT_DARK_GAMMA), m, sd, sat, "flat/low-contrast"
    return 1.0, m, sd, sat, "bright"


def _bright_gamma(frames, enabled: bool = True) -> float:
    """frames: list of raw bgr24 frames (bytes) of one model chunk. Returns the gamma to brighten it (1.0 = leave as is).
    Everything stays 1.0 when enabled=False. See _bright_decide for the rules."""
    if not enabled or not BRIGHT_ENABLE or not frames:
        return 1.0
    return _bright_decide(frames)[0]


# =============================================================================
# Tiling: the (cropped) source is cut into 2x2 overlapping 832x480 tiles, each tile is converted by the model,
# and the tiles are stitched back (seam disparity compensation + cosine blend). Fixed settings (verified by eye).
# =============================================================================
TILE_COLS, TILE_ROWS = 2, 2
TILE_OV_PCT = 3.0            # overlap between neighbouring tiles (% of the tile size)
TILE_COMP_RANGE = 50         # seam disparity compensation range (% of the tile size)
TILE_COMP_MARGIN = 3         # margin that avoids optical-flow errors at the tile border (px)
TILE_COMP_BAND = 24          # width of the strip compared on each side of a narrow overlap (px)
TILE_COMP_MAXSHIFT = 15.0    # largest disparity difference allowed at one seam (px)
TILE_COMP_SIGMA = 16.0       # smoothing along the seam (px)
TILE_COMP_EMA = 0.5          # temporal smoothing of the seam shift (weight of the previous frame)
# Global depth reference: besides the tiles, the whole frame is converted once at 832x480. Every tile only sees a part of
# the scene, so the model decides its depth range per tile (a building cut by a tile border can lean forward at the top
# and backward at the bottom). The tile disparity is therefore fitted to the whole-frame disparity: gain (strength) +
# slowly varying offset (position), while the fine structure of the tile is kept.
TILE_GLOBAL_REF = True       # False: tiles only (4 jobs per chunk), seam compensation only
TILE_GLOBAL_STEP = 8         # sampling step of the fit (px)
TILE_GLOBAL_SIGMA = 100.0    # smoothness of the offset field (px); larger = closer to one constant offset per tile
TILE_GLOBAL_LAMBDA = 1.0     # pulls the gain toward 1 where a tile has (almost) no disparity variation (px^2)
TILE_GLOBAL_GAIN = (0.4, 1.6)   # allowed gain range
TILE_GLOBAL_MAXSHIFT = 40.0  # largest shift applied to the right eye by this correction (px)
TILE_GLOBAL_EMA = 0.5        # temporal smoothing of gain / offset (weight of the previous frame)


def tile_canvas_size(mw: int | None = None, mh: int | None = None) -> tuple:
    """Size of the stitched canvas (the source is center-cropped to this size): 1640x946 for 2x2 tiles with 3% overlap.
    mw / mh = model size; default = the current run's size (MODEL_W / MODEL_H). The GUI labels pass 832x480 explicitly,
    because the globals still hold the size of the previous run (e.g. 1280x720) until the next run starts."""
    mw = MODEL_W if mw is None else mw
    mh = MODEL_H if mh is None else mh
    ov_x = int(round(mw * TILE_OV_PCT / 100.0 / 2)) * 2 if TILE_COLS > 1 else 0
    ov_y = int(round(mh * TILE_OV_PCT / 100.0 / 2)) * 2 if TILE_ROWS > 1 else 0
    return (mw * TILE_COLS - ov_x * (TILE_COLS - 1), mh * TILE_ROWS - ov_y * (TILE_ROWS - 1))


def _paths(x) -> list:
    """A chunk entry is one Path (normal) or a list of Paths (one per tile)."""
    return [x] if isinstance(x, Path) else list(x)


def _r_path(lp):
    """Right-eye (model output) path of a left-eye (model input) chunk path, or a list of them for tiles."""
    def one(p: Path) -> Path:
        return p.with_name(p.name[:-len("_L.mp4")] + "_R.mp4")
    return one(lp) if isinstance(lp, Path) else [one(p) for p in lp]


def _smooth1d(v: np.ndarray, sigma: float) -> np.ndarray:
    k = int(sigma * 6) | 1
    return cv2.GaussianBlur(v.reshape(-1, 1).astype(np.float32), (1, k), sigmaX=0, sigmaY=sigma).reshape(-1)


def _taper_ramp(n: int, length: float) -> np.ndarray:
    """1 at the end (n-1), falling smoothly to 0 at `length` px away from it."""
    x = np.arange(n, dtype=np.float32)
    t = np.clip(1.0 - (n - 1 - x) / max(float(length), 1.0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _band_slices(ov: int, size: int):
    """Strips of the two neighbouring tiles (own coordinates) whose disparity is compared at a seam."""
    m = TILE_COMP_MARGIN
    if ov >= 24:
        return slice(size - ov + m, size - m), slice(m, ov - m)
    return slice(size - m - TILE_COMP_BAND, size - m), slice(m, m + TILE_COMP_BAND)


class TileStitcher:
    """Stitches the converted tiles of one frame into a full canvas.
    1) per seam, the disparity difference of the two neighbouring tiles (measured on their right eyes) is removed by
       shifting both right eyes half-way in opposite directions (the shift fades out toward the tile interior);
    2) the tiles are blended in the overlap with cosine weights. The left eye is never shifted."""

    def __init__(self):
        self.cols, self.rows = TILE_COLS, TILE_ROWS
        self.ov_x = int(round(MODEL_W * TILE_OV_PCT / 100.0 / 2)) * 2 if self.cols > 1 else 0
        self.ov_y = int(round(MODEL_H * TILE_OV_PCT / 100.0 / 2)) * 2 if self.rows > 1 else 0
        self.W, self.H = tile_canvas_size()
        self.tiles = [{"r": r, "c": c, "x0": c * (MODEL_W - self.ov_x), "y0": r * (MODEL_H - self.ov_y)}
                      for r in range(self.rows) for c in range(self.cols)]      # row-major: same order as the tile files
        self.weights = [self._weight(t["r"], t["c"])[..., None] for t in self.tiles]
        wsum = np.zeros((self.H, self.W), np.float32)
        for t, w in zip(self.tiles, self.weights):
            wsum[t["y0"]:t["y0"] + MODEL_H, t["x0"]:t["x0"] + MODEL_W] += w[..., 0]
        self.wsum3 = np.maximum(wsum, 1e-6)[..., None]
        self.seams = []
        for i, t in enumerate(self.tiles):
            if t["c"] + 1 < self.cols:
                self.seams.append({"id": f"H{i}", "kind": "H", "a": i, "b": i + 1})
            if t["r"] + 1 < self.rows:
                self.seams.append({"id": f"V{i}", "kind": "V", "a": i, "b": i + self.cols})
        self.frac = TILE_COMP_RANGE / 100.0
        self.state = {}
        self.gstate = {}         # per tile: smoothed (gain, offset field) of the global depth fit
        self.dis = None
        if hasattr(cv2, "DISOpticalFlow_create"):
            try:
                self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            except Exception:
                self.dis = None
        self.xs = np.tile(np.arange(MODEL_W, dtype=np.float32)[None, :], (MODEL_H, 1))
        self.ys = np.tile(np.arange(MODEL_H, dtype=np.float32)[:, None], (1, MODEL_W))

    def _weight(self, r: int, c: int) -> np.ndarray:
        wx = np.ones(MODEL_W, np.float32)
        wy = np.ones(MODEL_H, np.float32)
        ox, oy = self.ov_x, self.ov_y
        if ox > 0:
            up = (0.5 - 0.5 * np.cos(np.pi * (np.arange(ox) + 0.5) / ox)).astype(np.float32)
            if c > 0:
                wx[:ox] = up
            if c < self.cols - 1:
                wx[MODEL_W - ox:] = np.minimum(wx[MODEL_W - ox:], up[::-1])
        if oy > 0:
            up = (0.5 - 0.5 * np.cos(np.pi * (np.arange(oy) + 0.5) / oy)).astype(np.float32)
            if r > 0:
                wy[:oy] = up
            if r < self.rows - 1:
                wy[MODEL_H - oy:] = np.minimum(wy[MODEL_H - oy:], up[::-1])
        return (wy[:, None] * wx[None, :]).astype(np.float32)

    def _flow(self, a, b):
        if self.dis is not None:
            return self.dis.calc(a, b, None)
        return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)

    def _global_fit(self, i: int, Dt: np.ndarray, Wti: np.ndarray, Dref: np.ndarray, Wref: np.ndarray):
        """Fit the disparity of tile i to the whole-frame disparity: Dref ~ g * Dt + o(x, y).
        Returns (shift field to apply to the right eye, corrected tile disparity)."""
        t = self.tiles[i]
        k = TILE_GLOBAL_STEP
        ys, xs = slice(t["y0"], t["y0"] + MODEL_H), slice(t["x0"], t["x0"] + MODEL_W)
        Ds = cv2.GaussianBlur(Dt, (0, 0), 2.0)
        x = Ds[::k, ::k]
        y = Dref[ys, xs][::k, ::k]
        w = Wti[::k, ::k] * Wref[ys, xs][::k, ::k]
        sw = float(w.sum())
        if sw < 1e-3 * w.size:                   # no texture to measure on -> leave this tile alone
            return None, Dt
        mx, my = float((w * x).sum()) / sw, float((w * y).sum()) / sw
        cov = float((w * (x - mx) * (y - my)).sum())
        var = float((w * (x - mx) ** 2).sum())
        lam = TILE_GLOBAL_LAMBDA * sw
        g = float(np.clip((cov + lam) / (var + lam), TILE_GLOBAL_GAIN[0], TILE_GLOBAL_GAIN[1]))
        e = y - g * x
        sg = TILE_GLOBAL_SIGMA / k
        eps = 0.1 * float(w.mean())
        emean = float((w * e).sum()) / sw
        num = cv2.GaussianBlur((w * e).astype(np.float32), (0, 0), sg)
        den = cv2.GaussianBlur(w.astype(np.float32), (0, 0), sg)
        o8 = ((num + eps * emean) / (den + eps)).astype(np.float32)
        prev = self.gstate.get(i)
        if prev is not None and prev[1].shape == o8.shape:
            a = TILE_GLOBAL_EMA
            g = a * prev[0] + (1.0 - a) * g
            o8 = (a * prev[1] + (1.0 - a) * o8).astype(np.float32)
        self.gstate[i] = (g, o8)
        o = cv2.resize(o8, (MODEL_W, MODEL_H), interpolation=cv2.INTER_LINEAR)
        s = np.clip((1.0 - g) * Ds - o, -TILE_GLOBAL_MAXSHIFT, TILE_GLOBAL_MAXSHIFT).astype(np.float32)
        return s, (g * Dt + o).astype(np.float32)

    def _compensate(self, L: list, R: list) -> list:
        """L / R: the tiles (row-major) and, optionally, the whole-frame 832x480 pair as the last entry.
        Returns the corrected right eyes of the tiles."""
        n = len(self.tiles)
        D, Wt = [], []
        for l, r in zip(L, R):
            gl = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY)
            gr = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
            D.append(cv2.medianBlur(self._flow(gr, gl)[..., 0].astype(np.float32), 3))
            glf = gl.astype(np.float32)
            mag = np.abs(cv2.Sobel(glf, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(glf, cv2.CV_32F, 0, 1, ksize=3))
            Wt.append(np.clip(mag / 80.0, 0.0, 1.0))       # confidence = texture of the left eye
        # 1) global depth fit to the whole-frame conversion (tile px == canvas px, reference px are MODEL_W / W times smaller)
        G = [None] * n
        if len(L) > n:
            Dref = cv2.resize(D[n], (self.W, self.H), interpolation=cv2.INTER_LINEAR) * (self.W / float(MODEL_W))
            Wref = cv2.resize(Wt[n], (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            for i in range(n):
                G[i], D[i] = self._global_fit(i, D[i], Wt[i], Dref, Wref)
        # 2) seams: what is still different between neighbouring tiles
        S = [np.zeros((MODEL_H, MODEL_W), np.float32) for _ in self.tiles]
        Lx, Ly = MODEL_W * self.frac, MODEL_H * self.frac
        for s in self.seams:
            a, b = s["a"], s["b"]
            if s["kind"] == "H":
                sa, sb = _band_slices(self.ov_x, MODEL_W)
                dd = D[a][:, sa] - D[b][:, sb]
                ww = np.minimum(Wt[a][:, sa], Wt[b][:, sb])
                axis = 1
            else:
                sa, sb = _band_slices(self.ov_y, MODEL_H)
                dd = D[a][sa, :] - D[b][sb, :]
                ww = np.minimum(Wt[a][sa, :], Wt[b][sb, :])
                axis = 0
            num = _smooth1d((dd * ww).sum(axis=axis), TILE_COMP_SIGMA)
            den = _smooth1d(ww.sum(axis=axis), TILE_COMP_SIGMA)
            delta = np.clip(num / (den + 0.1 * dd.shape[axis]), -TILE_COMP_MAXSHIFT, TILE_COMP_MAXSHIFT).astype(np.float32)
            prev = self.state.get(s["id"])
            if prev is not None and prev.shape == delta.shape:
                delta = (TILE_COMP_EMA * prev + (1.0 - TILE_COMP_EMA) * delta).astype(np.float32)
            self.state[s["id"]] = delta
            if s["kind"] == "H":
                tp = _taper_ramp(MODEL_W, Lx)
                S[a] += (delta / 2)[:, None] * tp[None, :]
                S[b] -= (delta / 2)[:, None] * tp[::-1][None, :]
            else:
                tp = _taper_ramp(MODEL_H, Ly)
                S[a] += (delta / 2)[None, :] * tp[:, None]
                S[b] -= (delta / 2)[None, :] * tp[::-1][:, None]
        # 3) one remap per tile with both corrections (shifting the content right by s changes the disparity to d - s)
        out = []
        for r, sh, gs in zip(R[:n], S, G):
            if gs is not None:
                sh = sh + gs
            if float(np.abs(sh).max()) < 0.02:
                out.append(r)
            else:
                out.append(cv2.remap(r, self.xs - sh, self.ys, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
        return out

    def stitch(self, frames: list, gams: list):
        """frames: [(left, right)] per tile (row-major, 832x480 BGR) + optionally the whole-frame 832x480 pair as the last
        entry (global depth reference); gams: Auto Gamma of each clip (undone here).
        Returns the stitched (left, right) canvas pair."""
        Ls, Rs = [], []
        for (l, r), g in zip(frames, gams):
            if g > 1.0:
                l, r = _luma_gamma(l, g, True), _luma_gamma(r, g, True)
            Ls.append(l)
            Rs.append(r)
        if self.seams or len(Ls) > len(self.tiles):
            Rs = self._compensate(Ls, Rs)
        accL = np.zeros((self.H, self.W, 3), np.float32)
        accR = np.zeros((self.H, self.W, 3), np.float32)
        for t, w, l, r in zip(self.tiles, self.weights, Ls, Rs):
            ys, xs = slice(t["y0"], t["y0"] + MODEL_H), slice(t["x0"], t["x0"] + MODEL_W)
            accL[ys, xs] += l.astype(np.float32) * w
            accR[ys, xs] += r.astype(np.float32) * w
        return (np.clip(accL / self.wsum3, 0, 255).astype(np.uint8),
                np.clip(accR / self.wsum3, 0, 255).astype(np.uint8))


class WarpComposer:
    """Original-resolution right eye.

    The model output (832x480 pair) is used only to estimate a horizontal disparity map.
    The ORIGINAL-resolution left eye is shifted by that disparity to build the right eye.
    Where the warp is unreliable (occlusions, flow errors) the upscaled model right eye is used.
    """
    FB_THRESH = 1.0        # forward/backward flow error tolerated (px at 480p)
    PHOTO_THRESH = 10.0    # low-frequency colour difference tolerated vs the model output (0-255)
    PHOTO_BLUR = 2.5       # blur sigma (480p px) applied before comparing: ignores the model's smeared detail (faces)
    FEATHER = 2.0          # blur sigma of the blend mask (px at 480p)
    TSMOOTH = 0.3          # temporal smoothing of the disparity (0 = off)
    CONV_PCT = (5.0, 95.0) # Percentile used to measure the disparity range (excludes outliers)
    CONV_RNG_EMA = 0.15    # Temporal smoothing factor of the disparity range (smaller is smoother)
    CONV_MAX_PX = 60.0     # Upper limit of the convergence shift (px at width 832)
    BORDER_RATIO = 1.5     # Screen border protection: width of the ramp strip = ratio * shift (conversion3d: 0.75 / 0.5)
    EDGE_PROTECT = True    # Screen border protection for the WARP itself (disparity ramps to 0 at the left/right screen edges)
    PHOTO_HP_SIGMA = 12.0  # blur sigma (480p px): the colour comparison for the mask uses the detail left after removing this low-frequency colour
    PHOTO_DC_W = 0.2       # weight of the remaining low-frequency colour difference in the mask (0 = ignore blotches: colour match fixes them; 1 = old behaviour)
    FLAT_T0 = 3.0          # flat (texture-less) areas such as sky / water: local gradient where the warp is fully trusted / no longer trusted
    FLAT_T1 = 8.0
    FLAT_WIN = 15          # window (480p px) of the local gradient measurement
    FLAT_TRUST = 1.0       # 0 = off. How strongly the original (warp) is preferred over the model in flat areas
    COLOR_MATCH = 1.0      # 0 = off. Strength of the colour match of the model right eye to the warped original (removes blotchy colour patches)
    COLOR_DIV = 8          # the colour difference is measured on an image 1/COLOR_DIV the size (fast, low frequency only)
    COLOR_SIGMA = 4.0      # blur radius (px of that small image): larger = smoother / more global correction
    STRETCH_T0 = 0.25      # extra stretch of the warp map (from disp_scale > 1) where the mask starts / is full
    STRETCH_T1 = 0.75

    def __init__(self, out_w: int, out_h: int, disp_scale: float = 1.0,
                 conv: float = 0.5, conv_edge: str = "replicate", fit: str = "crop",
                 mw: int = MODEL_W, mh: int = MODEL_H):
        self.W, self.H = out_w, out_h
        # Size of the "model view" the disparity is measured on: 832x480, or the stitched tile canvas when Tiling is on.
        # Pixel-based constants below are defined at 832 px width, so they are scaled by self.f for a larger view.
        self.f = mw / 832.0   # fixed reference width (the model size can be 1280x720)
        self._k5 = max(5, int(round(5 * self.f)) | 1)
        # Area that the model frame (832x480) occupies within the output frame (out_w x out_h).
        # If the output aspect ratio differs from 832:480 (e.g. original resolution), crop/pad makes the model view
        # and output view differ, so disparity/mask/model right eye must be mapped to the correct positions.
        if fit == "stretch":
            sxm, sym = out_w / mw, out_h / mh
        else:
            ratio = (out_w / mw, out_h / mh)
            sxm = sym = min(ratio) if fit == "crop" else max(ratio)
        self.sx = sxm                                   # 1 model px = sxm output px (horizontal)
        self._ox = (out_w - mw * sxm) / 2.0
        self._oy = (out_h - mh * sym) / 2.0
        _xx, _yy = np.mgrid[0:out_h, 0:out_w].astype(np.float32)[::-1]
        self.map_u = ((_xx - self._ox) / sxm).astype(np.float32)   # Output coordinates -> model coordinates
        self.map_v = ((_yy - self._oy) / sym).astype(np.float32)
        # Horizontal range of the model view that contains real video (excluding black bars in pad mode)
        self.cx0 = float(max(0.0, self.map_u.min()))
        self.cx1 = float(min(mw - 1.0, self.map_u.max()))
        self.in_model = ((self.map_u >= -0.5) & (self.map_u <= mw - 0.5) &
                         (self.map_v >= -0.5) & (self.map_v <= mh - 0.5))[..., None]
        self.disp_scale = float(disp_scale)   # Disparity scale (1.0 = original model disparity)
        self.conv = min(1.0, max(0.0, float(conv)))   # Convergence 0.0 (forward) to 0.5 (model default) to 1.0 (backward)
        self.conv_edge = conv_edge            # "protect" (screen border protection) | "replicate" (repeat edge) | "crop" (zoom and crop)
        self._conv_t = 0.0                    # Convergence shift of the current frame (px at width 832, + is forward)
        self._rng = None                      # Temporally smoothed disparity range (width) (px at width 832)
        self._bmax = None                     # Temporally smoothed large disparity (px at width 832): sets the border strip width
        self.dis = None
        if hasattr(cv2, "DISOpticalFlow_create"):
            try:
                self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            except Exception:
                self.dis = None
        self.yy, self.xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
        self.yyH, self.xxH = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
        self.d_prev = None
        self.g_prev = None
        self.restore_gamma = 1.0   # >1: the model chunk was brightened by this gamma; undo it on the model right eye

    def _flow(self, a, b):
        """Flow f with a(x) ~= b(x + f(x)); a, b are uint8 gray."""
        if self.dis is not None:
            return self.dis.calc(a, b, None)
        return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)

    def _update_convergence(self, d: np.ndarray, cut: bool):
        """Convergence (0-1) -> shift (px). Converted by measuring this frame's disparity range (width).
            0.5 = 0px (model default), 0.0 = +range/2 (forward), 1.0 = -range/2 (backward).
            The range is smoothed over time with an EMA and reset at scene changes, so values do not jitter between frames."""
        if abs(self.conv - 0.5) < 1e-6:
            self._conv_t = 0.0
            return
        par = -(d[::4, ::4]) * self.disp_scale          # Disparity = -d (px at 480p), with the warping scale applied
        lo, hi = np.percentile(par, self.CONV_PCT)
        rng = float(max(0.0, hi - lo))
        if self._rng is None or cut:
            self._rng = rng
        else:
            a = self.CONV_RNG_EMA
            self._rng = a * rng + (1.0 - a) * self._rng
        t = (0.5 - self.conv) * self._rng
        cmax = self.CONV_MAX_PX * self.f
        self._conv_t = float(min(cmax, max(-cmax, t)))

    def converge(self, left: np.ndarray, right: np.ndarray):
        """Convergence (zero-parallax plane) adjustment: shift the left and right eyes horizontally in opposite directions.
            _conv_t > 0: the whole scene moves in front of the screen (left eye right, right eye left); < 0: behind.
            Empty edges are filled by edge replication or by zoom-cropping the common area, depending on conv_edge."""
        if self.conv_edge == "protect":
            tf = float(self._conv_t) * self.sx
            if abs(tf) < 0.05:
                return left, right
            return self._shift_protect(left, tf / 2.0), self._shift_protect(right, -tf / 2.0)
        t = int(round(self._conv_t * self.sx))
        if t == 0:
            return left, right
        tl = int(round(t / 2.0))
        tr = -(t - tl)
        H, W = left.shape[:2]

        def shift(img, dx):
            if dx == 0:
                return img
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_REPLICATE)
        l2, r2 = shift(left, tl), shift(right, tr)
        if self.conv_edge == "crop":
            m = max(abs(tl), abs(tr))
            my = int(round(m * H / float(W)))
            if 2 * m < W and 2 * my < H:
                l2 = cv2.resize(l2[my:H - my, m:W - m], (W, H), interpolation=cv2.INTER_LANCZOS4)
                r2 = cv2.resize(r2[my:H - my, m:W - m], (W, H), interpolation=cv2.INTER_LANCZOS4)
        return l2, r2

    def _shift_protect(self, img: np.ndarray, dx: float) -> np.ndarray:
        """Screen border protection (same idea as conversion3d's "Screen Border Protection").
            The horizontal shift is ramped linearly from 0 at the left/right screen edges to the full value
            (strip width = BORDER_RATIO * |dx|). The edge pixels therefore never move, nothing is left empty and
            no pixel is repeated: the image is only slightly squeezed/stretched inside the strip.
            Output(x) = img(x - dx * w(x)); w is 0 at the edges and 1 in the middle. Sub-pixel shifts are supported."""
        H, W = img.shape[:2]
        a = abs(float(dx))
        if a < 0.05:
            return img
        B = int(math.ceil(a * self.BORDER_RATIO)) + 1          # B > a keeps the mapping monotonic (no folding)
        B = max(2, min(B, W // 2))
        ramp = np.linspace(0.0, 1.0, B, dtype=np.float32)
        w = np.ones(W, np.float32)
        w[:B] = ramp
        w[W - B:] = np.minimum(w[W - B:], ramp[::-1])
        mx = (np.arange(W, dtype=np.float32) - np.float32(dx) * w)
        mx = np.ascontiguousarray(np.tile(mx[None, :], (H, 1)))
        if self.yyH.shape == (H, W):
            my = self.yyH
        else:
            my = np.ascontiguousarray(np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W)))
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _edge_weight(self, bm: int) -> np.ndarray:
        """(1, MODEL_W) weight: 0 at the visible left/right screen edges, rising linearly to 1 over bm px."""
        x = self.xx[0]
        den = float(max(bm - 1, 1))
        wl = np.clip((x - self.cx0) / den, 0.0, 1.0)
        wr = np.clip((self.cx1 - x) / den, 0.0, 1.0)
        return np.minimum(wl, wr).astype(np.float32)[None, :]

    def _scale_model_right(self, r480: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Re-render the model right eye (disparity d) at disparity d * disp_scale, so it matches the scaled warp.
            Wanted: R_s(x) = L(x + s*d(x)); the model gives R(y) = L(y + d(y)), so y + d(y) = x + s*d(x).
            y0 = x + (s-1)*d(x) is the first guess, refined once with the disparity at y0."""
        s = self.disp_scale
        y0 = self.xx + (s - 1.0) * d
        d_y = cv2.remap(d, y0, self.yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y1 = self.xx + s * d - d_y
        # keep the refinement close to the first guess (avoids jumps across depth edges)
        y1 = np.clip(y1, y0 - 2.0 * abs(s - 1.0) * 8.0 - 2.0, y0 + 2.0 * abs(s - 1.0) * 8.0 + 2.0)
        return cv2.remap(r480, y1, self.yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _color_match(self, up: np.ndarray, warp: np.ndarray, m_hr: np.ndarray) -> np.ndarray:
        """Shift the colour of the model right eye (up) toward the warped original (warp), using a smooth low-frequency
        difference measured only where the warp is trusted (mask ~ 0). Where the model output is used (mask ~ 1) the
        correction is extrapolated from the neighbouring trusted areas, so the model patches no longer differ in colour."""
        H, W = up.shape[:2]
        sw, sh = max(16, W // self.COLOR_DIV), max(16, H // self.COLOR_DIV)
        us = cv2.resize(up, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ws = cv2.resize(warp, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ms = cv2.resize(np.ascontiguousarray(m_hr[..., 0], dtype=np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        wt = np.clip(1.0 - ms, 0.0, 1.0) ** 2
        diff = (ws - us) * wt[..., None]
        num = cv2.GaussianBlur(diff, (0, 0), self.COLOR_SIGMA)
        den = cv2.GaussianBlur(wt, (0, 0), self.COLOR_SIGMA)
        gm = diff.sum(axis=(0, 1)) / max(float(wt.sum()), 1e-3)      # global mean difference (fallback far from trusted areas)
        eps = 0.05
        corr = (num + eps * gm) / (den[..., None] + eps)
        corr = cv2.resize(corr, (W, H), interpolation=cv2.INTER_LINEAR)
        return np.clip(up.astype(np.float32) + self.COLOR_MATCH * corr, 0.0, 255.0)

    def compose(self, l480: np.ndarray, r480: np.ndarray, lhr: np.ndarray) -> np.ndarray:
        gl = cv2.cvtColor(l480, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(r480, cv2.COLOR_BGR2GRAY)
        f_rl = self._flow(gr, gl)      # R(x) ~ L(x + f_rl): backward map for warping L into the right view
        f_lr = self._flow(gl, gr)
        d = cv2.medianBlur(f_rl[..., 0].astype(np.float32), 3)

        cut = self.g_prev is None or \
            float(np.abs(gl.astype(np.float32) - self.g_prev.astype(np.float32)).mean()) > 20.0
        if self.TSMOOTH > 0 and self.d_prev is not None and self.g_prev is not None and not cut:
            d = self.TSMOOTH * self.d_prev + (1.0 - self.TSMOOTH) * d
        self.d_prev, self.g_prev = d, gl
        self._update_convergence(d, cut)

        # Screen border protection (conversion3d "preserve_screen_border" idea): the disparity used for warping is ramped
        # to 0 at the left/right screen edges. The right eye then never samples outside the left eye frame there, so no
        # repeated / smeared edge pixels and no unreliable model pixels are needed at the edges.
        sc = self.disp_scale
        wb = None
        d_b = d
        if self.EDGE_PROTECT:
            dm = float(np.percentile(np.abs(d[::4, ::4]) * sc, 98.0))
            if self._bmax is None or cut:
                self._bmax = dm
            else:
                self._bmax = self.CONV_RNG_EMA * dm + (1.0 - self.CONV_RNG_EMA) * self._bmax
            bm = int(math.ceil(self._bmax * self.BORDER_RATIO)) + 1
            bm = max(2, min(bm, int((self.cx1 - self.cx0) // 4)))
            wb = self._edge_weight(bm)
            d_b = d * wb

        mx = self.xx + d
        fb = np.abs(d + cv2.remap(f_lr[..., 0].astype(np.float32), mx, self.yy, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE))
        sc = self.disp_scale
        if sc != 1.0:
            # Model right eye re-rendered at the same disparity scale as the warp (fills holes at the right depth)
            r_s = self._scale_model_right(r480, d)
            mxs = self.xx + sc * d_b
        else:
            r_s, mxs = r480, self.xx + d_b
        w480 = cv2.remap(l480, mxs, self.yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # compare only low frequencies, so detail the model smeared (faces, textures) does not
        # make the mask choose the smeared model output over the sharp warped original
        bw = cv2.GaussianBlur(w480.astype(np.float32), (0, 0), self.PHOTO_BLUR * self.f)
        br = cv2.GaussianBlur(r_s.astype(np.float32), (0, 0), self.PHOTO_BLUR * self.f)
        # Blotchy colour patches of the model (sky / water) are a LOW-frequency colour offset. They must not push the mask to
        # "use the model": the colour match fixes them. So the mask compares the detail (high-pass) and only weakly the offset.
        if self.PHOTO_DC_W < 1.0:
            s_hp = max(1.0, self.PHOTO_HP_SIGMA * self.f)
            lw = cv2.GaussianBlur(bw, (0, 0), s_hp)
            lr = cv2.GaussianBlur(br, (0, 0), s_hp)
            pe_hp = np.abs((bw - lw) - (br - lr)).mean(axis=2)
            pe_lo = np.abs(lw - lr).mean(axis=2)
            pe = cv2.blur(pe_hp + self.PHOTO_DC_W * pe_lo, (self._k5, self._k5))
        else:
            pe = cv2.blur(np.abs(bw - br).mean(axis=2), (self._k5, self._k5))
        m = np.maximum((fb - self.FB_THRESH * self.f) / (1.5 * self.f), (pe - self.PHOTO_THRESH) / 20.0)
        if self.FLAT_TRUST > 0:
            # Flat areas (blue sky, open water): optical flow is unreliable there, but warping a flat colour cannot go wrong,
            # so the original is used instead of the model's blotchy output.
            glf = gl.astype(np.float32)
            tex = np.abs(cv2.Sobel(glf, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(glf, cv2.CV_32F, 0, 1, ksize=3))
            kw = max(5, int(round(self.FLAT_WIN * self.f)) | 1)
            tex = cv2.blur(tex / 8.0, (kw, kw))
            flat = np.clip((self.FLAT_T1 - tex) / (self.FLAT_T1 - self.FLAT_T0), 0.0, 1.0)
            m = m * (1.0 - self.FLAT_TRUST * flat)
        if sc > 1.0:
            # A larger scale stretches the warp where disparity changes quickly (depth edges): holes grow there
            gx = np.abs(cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)) / 8.0
            extra = (sc - 1.0) * gx
            m = np.maximum(m, (extra - self.STRETCH_T0) / (self.STRETCH_T1 - self.STRETCH_T0))
        m[(mxs < self.cx0) | (mxs > self.cx1)] = 1.0
        m = np.clip(m, 0.0, 1.0).astype(np.float32)
        k = max(5, int(round(5 * sc * self.f)) | 1)          # dilation / feather grow with the disparity scale
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
        if self.FEATHER > 0:
            m = cv2.GaussianBlur(m, (0, 0), self.FEATHER * self.f * max(1.0, sc))
        if wb is not None:
            m = m * wb          # at the screen edges always use the (ramped) warp of the original left eye

        W, H = self.W, self.H
        # The disparity scale applies to warping only. The occlusion mask was already computed above from the original disparity (d).
        d_hr = cv2.remap(d_b, self.map_u, self.map_v, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE) * (self.sx * self.disp_scale)
        warp = cv2.remap(lhr, self.xxH + d_hr, self.yyH, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        r_up = _luma_gamma(r_s, self.restore_gamma, True) if self.restore_gamma > 1.0 else r_s
        up = cv2.remap(r_up, self.map_u, self.map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m_hr = cv2.remap(m, self.map_u, self.map_v, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)[..., None]
        m_hr = m_hr * self.in_model   # Outside the model view (edges cut by crop) there is no model right eye, so use warping only
        up_f = self._color_match(up, warp, m_hr) if self.COLOR_MATCH > 0 else up.astype(np.float32)
        out = warp.astype(np.float32) * (1.0 - m_hr) + up_f * m_hr
        return np.clip(out, 0, 255).astype(np.uint8)


def safe_stem(path: Path) -> str:
    bad = set('\\/:*?"<>|') | {chr(c) for c in range(32)}
    s = "".join(c for c in path.stem if c not in bad).strip().strip(".")
    return (s or "video")[:100]


def unique_path(folder: Path, stem: str, label: str, ext: str = ".mp4") -> Path:
    p = folder / f"{stem}_{label}{ext}"
    i = 1
    while p.exists():
        p = folder / f"{stem}_{label}_({i}){ext}"
        i += 1
    return p


def _readexact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = stream.read(n - len(buf))
        if not part:
            break
        buf += part
    return bytes(buf)


def codec_args(vcodec: str, preset: str, quality: int) -> list:
    """Encoding options per codec (same approach as build_ffmpeg_encode_cmd in conversion3d)."""
    if "nvenc" in vcodec:
        return ["-c:v", vcodec, "-rc", "vbr", "-preset", preset, "-cq", str(quality),
                "-rc-lookahead", "20", "-multipass", "qres", "-bufsize", "50M", "-surfaces", "8",
                "-spatial-aq", "1", "-temporal-aq", "1", "-aq-strength", "8"]
    return ["-c:v", vcodec, "-preset", preset, "-crf", str(quality)]


def _open_encoder(path: Path, w: int, h: int, fps: float, quality: int, preset: str = "fast",
                  vcodec: str = "libx264"):
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an"] + codec_args(vcodec, preset, quality) + \
          ["-pix_fmt", "yuv420p", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=NOWIN)


# =============================================================================
# Translations
# =============================================================================
TR = {
    "en": {
        "title": "StereoPilot GUI  |  © 2026 Wake-82",
        "io_grp": "Input / Output",
        "in_label": "Input", "add_files": "Select File...",
        "in_hint": "One video file or a folder", "add_folder": "Select Folder...", "select_folder": "Select a folder with videos", "no_video_dir": "No video files found in the folder:\n", "no_path": "Input path not found:\n",
        "not_file": "Not a video file or folder:\n",
        "out_label": "Output Folder", "out_btn": "Select Folder...", "open_out": "Open Output Folder", "open_scene": "Open Temp Folder",
        "prompt_grp": "Prompt (short English description of the video; used for every chunk)",
        "prompt_default": "A high quality video.",
        "opt_grp": "Conversion Options", "preset_default": "Default", "preset_custom": "Custom",
        "tip_preset_default": "Resets the conversion and encoding options to the program defaults (paths, start/end time, GPU, VRAM limit and Torch.compile are kept).",
        "tip_preset_custom": "Shown when the options match no preset. To change values, edit the options or pick Default.", "enc_grp": "Encoding Options", "proc_grp": "Processor Options", "vcodec": "Codec", "preset": "Preset", "cq": "Quality", "pad169": "Pad 16:9", "auto_gamma": "Gamma", "lowres_comp": "Low-Res Composite", "sharpen": "Sharpen", "save_log": "Save log",
        "tip_vcodec": "Video encoder for the saved file.\nlibx264 / libx265: CPU encoders (H.264 / H.265); smaller files at the same quality, slower. H.265 (default) is smaller than H.264 but some players cannot play it.\nh264_nvenc / hevc_nvenc: NVIDIA GPU encoders; much faster, files are somewhat larger at the same quality.",
        "tip_preset_x264": "Encoding speed vs. file size (CPU encoders).\nFaster presets (ultrafast, default) encode quickly but make larger files; slower presets (slow, veryslow) make smaller files at the same quality but take longer.",
        "tip_preset_nvenc": "Encoding speed vs. quality (NVIDIA encoders).\np1 = fastest, p7 = slowest with the best compression. p4 is a balanced choice.",
        "tip_crf": "Quality (CRF) for libx264 / libx265. Lower = better quality and larger file (0-51; 16 is the default, about 18 is visually near-lossless).",
        "tip_cq": "Quality (CQ) for the NVIDIA encoders. Lower = better quality and larger file (0-51; 16 is the default).",
        "tip_pad169": "Adds black bars so that each eye (left / right) is exactly 16:9 (sides for narrower videos, top and bottom for wider ones). Applied after convergence, before the eyes are packed into the output format.", "tip_save_log": "Checked: the log window content is also saved to stereopilot_gui.log. Unchecked (default): nothing is written to the log file.",
        "adv_options": "Enable Advanced Options",
        "tip_adv_options": "Shows the Gamma, Sharpen, Low-Res Composite and Scene cut options.\n"
                           "Gamma / Sharpen / Low-Res Composite keep their values while hidden (all ON by default).\n"
                           "The Scene cut settings (threshold 50, min clip 81 by default) also keep their values while hidden. Pick the Default preset to restore the defaults.",
        "native": "Model Resolution", "mres_480": "480P (Native) - Fast", "mres_720": "720P (Tiled) - VRAM 16GB or more", "mres_tiling": "{h}P (Tiling) - Very slow",
        "tip_compile": "Off on first run; your choice is then remembered and presets do not change it. Compiles the transformer blocks with torch.compile (needs triton-windows + Python include/libs: run StereoPilot-install_torch_compile.bat).\n"
                       "The first chunk of each chunk size compiles for a while (cached afterwards); the transformer runs in bf16 while this is on.\n"
                       "When checked, a real test compile is run on this PC; the option turns itself off if it is not supported.",
        "compile_unsupported": "Torch.compile is not supported on this PC (triton-windows / Python include+libs / compiler toolchain is missing or broken). The option has been turned off automatically.\nRun StereoPilot-install_torch_compile.bat to set it up.",
        "tip_lowres_comp": "Checked (default): the original / high-resolution video is warped with the model's disparity (Output Height selectable).\nUnchecked: plain model output at the native size (832x480, or the tile canvas with Tiling); 3D Strength / Convergence are not applied.",
        "tip_sharpen": "Light sharpen (unsharp mask) on the model input clip. The final output is not sharpened directly. Default: ON.",
        "tip_auto_gamma": "Brightens the dark tones of the model input to avoid broken shapes in dark videos. It is undone before blending, so the output brightness is unchanged. May not help in every video. Default: ON.",
        "ffmpeg_title": "ffmpeg Not Found",
        "ffmpeg_lic_msg": "ffmpeg was not found in the program folder or system PATH.\n\nThe latest official FFmpeg build (GPL v3, https://ffmpeg.org) can be downloaded automatically from FFmpeg-Builds (https://github.com/BtbN/FFmpeg-Builds) and installed in the program folder.\n\nDownload and install ffmpeg now?",
        "ffmpeg_missing_msg": "ffmpeg is required to run this feature.\nPlease download ffmpeg/ffprobe manually and place them in:\n{dir}",
        "ffmpeg_dl_msg": "Downloading ffmpeg (FFmpeg-Builds, GPL v3)...",
        "ffmpeg_fail": "Could not download or install ffmpeg automatically.\nReason: {err}\n\nPlease download it manually from:\nhttps://github.com/BtbN/FFmpeg-Builds/releases\nand place ffmpeg/ffprobe in:\n{dir}",
        "ffmpeg_ok": "FFmpeg recognized: ", "ffmpeg_none": "FFmpeg not found. It will be downloaded automatically when you press Start.",
        "prompt": "Prompt", "tip_prompt": "Text prompt for the model. Default: \"A high quality video.\" (empty = default).", "fmt": "Output Format", "height": "Output", "chunk": "Chunk (frames)", "scene": "Scene cut threshold", "scale": "Fit Mode", "start_time": "Start Time", "end_time": "End Time", "err_time_order": "Start time must be earlier than end time.",
        "steps": "Sampling Steps", "guide": "Guidance", "shift": "Shift", "seed": "Seed (-1=random)", "disp": "3D Strength", "conv": "Convergence", "cedge": "Convergence edge handling",
        "ce_replicate": "Replicate edges", "ce_crop": "Zoom & crop",
        "tdtype": "Transformer Precision", "vramlimit": "VRAM Mode", "vram_nolimit": "No limit", "gpu": "GPU", "crf": "Quality",
        "fps": "Fps", "fps_16": "16", "fps_src": "Original",
        "tip_fps": "Frame rate of the output video.\nOriginal (default): keeps the source frame rate (max 60 fps).\n16: the model's own frame rate; faster, but motion is less smooth.",
        "audio": "Keep original audio", "compile": "Torch.compile", "console": "Show console window (next launch)",
        "fmt_fsbs": "Full SBS (side by side, 2x width)", "fmt_hsbs": "Half SBS (side by side, half width)",
        "fmt_ftb": "Full TB (top/bottom, 2x height)", "fmt_tb": "Half TB (top/bottom, half height)",
        "fmt_anaglyph": "Anaglyph (red-cyan color)", "fmt_half-anaglyph": "Anaglyph (red-cyan half color)",
        "h_orig": "Original", "h_native": "832x480", "h_720": "720p", "h_1080": "1080p",
        "sc_crop": "Center crop (fill)", "sc_pad": "Add black bars (keep all)", "sc_stretch": "Stretch (ignore ratio)",
        "start": "Start", "stop": "Stop",
        "ready": "Ready", "stopping": "Stopping...", "stopped": "Stopped.",
        "done": "Finished.", "failed": "Failed: ",
        "done_title": "Completed", "done_msg": "Conversion completed.\n\n{}", "all_files_processed": "All files processed.",
        "done_partial": "Conversion finished, but {n} file(s) failed.\n\nSee the log for details.",
        "no_input": "Please select an input file.", "no_output": "Please select an output folder.",
        "no_proj": "StereoPilot folder not found:\n", "no_ckpt": "Checkpoints are missing. Re-run the installer:\n",
        "select_video": "Select videos",
        "chk_ok": "Environment check OK.", "tip_note": "The model output (832x480) is only used to estimate disparity; the original left eye is warped into the right eye (occluded areas fall back to the model output). Disparity scale above ~1.5x may look unnatural. Videos are converted in 81-frame chunks, so depth may shift slightly at chunk boundaries.",
        "st_prep": "Preparing", "st_infer": "AI conversion", "st_pack": "Packing / encoding", "eta": "ETA about", "eta_calc": "ETA calculating...", "eta_pack": "+ packing", "eta_lt1": "less than 1 min",
        "st_split": "Detecting scene cuts", "st_cut": "Cutting scenes", "st_merge": "Merging scenes",
        "no_tn": "TransNetV2 weights are missing (needed for scene cuts):\n",
        "tn_title": "Scene-cut model", "tn_dl_msg": "Downloading the scene-cut model (TransNetV2, about 30 MB)...",
        "tn_auto": "Scene-cut model not found. It will be downloaded automatically when you press Start.",
        "tn_fail": "Could not download the scene-cut model.\nReason: {err}\n\nYou can also download it manually from:\n{url}\nand save it as:\n{path}\n\nContinue WITHOUT scene cut for this run?",
        "no_gpu": "No NVIDIA (CUDA) graphics card was found.\nInstall or update the NVIDIA graphics driver, then restart the program.",
        "no_gpu_item": "No CUDA GPU found",
        "tip_gpu": "NVIDIA (CUDA) card used for the conversion. Default: the card with the most VRAM.",
    },
}

PROMPT_DEFAULT = "A high quality video."   # default prompt (best quality); used when the field is empty

# Defaults of the options adjustable in the UI (as in the screenshot)
DEFAULTS = {
    "output_dir": "",
    "last_in_dir": "", "last_out_dir": "",   # last folder used in the input / output pickers
    "fmt": "fsbs", "height": 480, "out_fps": "src", "use_start": False, "start_str": "00:00:00", "use_end": False, "end_str": "00:00:00", "vcodec": "libx265", "preset": "ultrafast", "quality": 16, "pad_16_9": True, "auto_gamma": True, "lowres_composite": True, "tiling": False, "sharpen": True, "adv_options": False, "save_log": False, "mem_mode": "auto", "native_h": 480, "torch_compile": False, "prompt": PROMPT_DEFAULT, "gpu": 0, "gpu_name": "", "vram_limit": 14, "conv": 0.5, "disp_scale": 1.0, "chunk_frames": CHUNK_DEFAULT, "scene_threshold": SCENE_DEFAULT, "merge_min": SCENE["merge_min"],
}

# Options removed from the UI and fixed in code (edit the values here to change them)
HARD = {
    "scale": "crop",            # Input fit mode: center crop (fill)
    "steps": 30,                # Sampling steps
    "guide": 5.0,               # Guidance
    "shift": 5.0,               # Shift
    "seed": 42,                 # Seed (-1 = random)
    "tdtype": "float8",         # Transformer precision (forced to bfloat16 while torch.compile is active)
    "fps": "src",               # (unused: Output FPS is chosen in the UI "Fps" option; saved as out_fps)
    "conv_edge": "protect",     # Convergence edge handling: protect (screen border protection) | replicate | crop
    "audio": True,              # Include the original audio
    "show_console": False,      # Show console window
}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    cfg.update(HARD)
    return cfg


def save_config(cfg: dict):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


# =============================================================================
# ETA helper (frame-weighted, rolling window)
# =============================================================================
class EtaTracker:
    """Rolling speed (units/sec) over the last few samples. The first sample of a stage is treated as
    warm-up (model load / decoder start) and is dropped once a second sample exists."""
    WINDOW = 5

    def __init__(self):
        self.samples = []          # [(units, seconds)]
        self._t = None

    def begin(self):
        self._t = time.time()

    def finish(self, units: float):
        if self._t is None or units <= 0:
            return
        self.samples.append((float(units), max(1e-3, time.time() - self._t)))
        self._t = None

    def remaining(self, units_left: float):
        """Seconds left, or None while there is no usable sample yet."""
        use = self.samples[1:] if len(self.samples) >= 2 else self.samples
        use = use[-self.WINDOW:]
        if not use:
            return None
        u = sum(a for a, _ in use)
        sec = sum(b for _, b in use)
        return None if u <= 0 else max(0.0, units_left) * sec / u


def fmt_eta(sec: float, t: dict) -> str:
    """Minutes only (no seconds, to avoid false precision)."""
    m = int(round(sec / 60.0))
    if sec < 60 or m < 1:
        return t["eta_lt1"]
    if m < 60:
        return f"{m} min"
    return f"{m // 60} h {m % 60:02d} min"


# =============================================================================
# Conversion pipeline thread
# =============================================================================
class ConvertWorker(QThread):
    log = Signal(str)
    status = Signal(str)
    progress = Signal(int)
    finished_ok = Signal(bool, str)   # (success, message)
    scene_dir = Signal(str)           # Temporary working folder of the file being converted (exists only during conversion)

    def __init__(self, params: dict, lang: str):
        super().__init__()
        self.p = params
        ck = parse_chunk(params.get("chunk", CHUNK_FRAMES))
        self.chunk_auto = (ck == CHUNK_AUTO)
        self.chunk = CHUNK_FRAMES if self.chunk_auto else ck   # In Auto mode this is the worker default (the real value is job["frames"] per clip)
        self.auto_cap = auto_cap_for(VRAM_FALLBACK_GB)       # Auto chunk limit (recomputed from VRAM when a run starts)
        self.chunk_of = {}   # Clip index -> chunk frame count
        self.chunk_gamma = {}   # Model chunk file path -> brightening gamma (1.0 = none)
        self.t = TR[lang]
        self._stop = False
        self._proc = None
        self._pack_procs = []        # ffmpeg processes owned by the packing thread
        self._tick_lock = threading.Lock()    # _tick is called by the inference and packing threads
        self._infer_running = False  # While True, the status line belongs to inference
        self._pack_abort = False     # Set when the inference side failed: the packing thread must quit
        self._units_done = 0
        self._units_total = 1
        self.fps_of = {}     # Clip index -> ffmpeg FPS string
        self._file_pfx = ""      # [k/N] prefix added to status text during folder batch conversion
        self._prog_base, self._prog_span = 0.0, 100.0   # Portion of the overall progress taken by the current file
        self._pack_eta = None    # ETA state of the packing stage {tracker, total, done, base}
        self._use_range = True   # False: processing scene clips (range options are already applied in the clip cuts)

    # ---- control
    def request_stop(self):
        self._stop = True
        kill_tree(self._proc)
        for pr in list(self._pack_procs):
            kill_tree(pr)

    def _check(self):
        if self._stop:
            raise InterruptedError()

    def _track(self, proc):
        """Register the running child process so the Stop button can kill it.
        If Stop was pressed while the process was being started (before it was registered), kill it right away."""
        self._proc = proc
        if self._stop:
            kill_tree(proc)
        return proc

    def _st(self, text: str):
        self.status.emit(self._file_pfx + text)

    def _emit_prog(self, pct: float):
        self.progress.emit(int(self._prog_base + self._prog_span * pct / 100.0))

    def _tick(self, n=1):
        with self._tick_lock:
            self._units_done += n
            self._emit_prog(min(99, self._units_done * 100 / max(1, self._units_total)))

    # ---- stages
    def _model_fit(self, src: Path) -> str:
        """Fit mode used for the model input (832x480).
            For original-resolution output with an aspect ratio far from 16:9 (4:3, 21:9, etc.), crop shows the model only part of the picture.
            The unseen edges (12% top and bottom each for 4:3) then have no disparity information, so disparity breaks and stretches
            at the boundary. In that case use pad so the whole picture enters the model (the output stays as the original)."""
        fit = self.p["scale"]
        if fit != "crop" or int(self.p.get("height", 0)) != 0:
            return fit
        sw, sh = probe_size(str(src))
        if sw <= 0 or sh <= 0:
            return fit
        r = (sw / sh) / (MODEL_W / MODEL_H)
        return "pad" if (r < 0.9 or r > 1.1) else fit

    def _fit_vf(self, w: int, h: int, mode: str | None = None) -> str:
        """ffmpeg filter that fits the source into w x h with the selected fit mode."""
        return {
            "crop": f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
            "pad": f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                   f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black",
            "stretch": f"scale={w}:{h}",
        }[mode or self.p["scale"]]

    def _range_args(self) -> list:
        """Range options placed before the input: start time (-ss) and duration (-t)."""
        a = []
        if not self._use_range:
            return a
        st = float(self.p.get("start_sec", 0) or 0) if self.p.get("use_start") else 0.0
        if st > 0:
            a += ["-ss", str(st)]
        if self.p.get("use_end"):
            dur = float(self.p.get("end_sec", 0)) - st
            if dur > 0:
                a += ["-t", str(dur)]
        return a

    def _open_hr_decoder(self, src: Path, idx: int, w: int, h: int):
        """Decode the ORIGINAL video at w x h with exactly the same fps/fit chain as the chunks."""
        cmd = [ffmpeg_exe(), "-v", "error"] + self._range_args() + ["-i", str(src)]
        cmd += ["-an", "-vf", f"fps={self.fps_of[idx]},{self._fit_vf(w, h)},setsar=1",
                "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NOWIN)

    def _count_frames(self, src: Path, idx: int) -> int:
        """Frame count of the clip after resampling to the output FPS (decode only, discard). Estimated as duration x FPS on failure."""
        fps = self.fps_of[idx]
        n = 0
        try:
            cmd = [ffmpeg_exe(), "-v", "error", "-i", str(src), "-an", "-vf", f"fps={fps}",
                   "-f", "null", "-progress", "pipe:1", "-nostats", "-"]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    text=True, creationflags=NOWIN)
            self._track(proc)
            try:
                out = proc.communicate()[0] or ""
            finally:
                self._proc = None
            self._check()
            m = re.findall(r"frame=(\d+)", out)
            if m:
                n = int(m[-1])
        except InterruptedError:
            raise
        except Exception:
            n = 0
        if n <= 0:
            n = int(round(probe_duration(str(src)) * fps_value(fps)))
        return n

    def _clip_chunk(self, src: Path, idx: int) -> int:
        """Chunk size for this clip. The manual value if set; in Auto mode, decided by the clip frame count."""
        if not self.chunk_auto:
            c = self.chunk
        else:
            n = self._count_frames(src, idx)
            c = auto_chunk(n, self.auto_cap) if n > 0 else CHUNK_FRAMES
            self.log.emit(f"[Auto] {src.name}: {n} frames -> chunk {c}")
        self.chunk_of[idx] = c
        return c

    def _write_model_clip(self, path: Path, frames: list):
        """Write one 832x480 model-input clip: Auto Gamma -> Sharpen -> CRF encode (same as the gamma preview)."""
        # The model preprocessor resamples the input clip on a 16fps basis, so the chunk file's timing
        # is always written as 16fps regardless of the real FPS (so that all 81 frames are used).
        gam = _bright_gamma(frames, bool(self.p.get("auto_gamma", True)))
        self.chunk_gamma[str(path)] = gam
        enc = _open_encoder(path, MODEL_W, MODEL_H, MODEL_FPS, 10)
        sharp = bool(self.p.get("sharpen"))
        for fr in frames:
            if gam > 1.0 or sharp:
                img = np.frombuffer(fr, np.uint8).reshape(MODEL_H, MODEL_W, 3)
                if gam > 1.0:
                    img = _luma_gamma(img, gam)
                if sharp:
                    img = _sharpen(img)
                fr = np.ascontiguousarray(img).tobytes()
            enc.stdin.write(fr)
        enc.stdin.close()
        enc.wait()
        if not path.exists():
            raise RuntimeError("ffmpeg failed to write a chunk")

    def _prepare(self, src: Path, tmp: Path, idx: int):
        """Normalise to 832x480@16fps and cut into N-frame chunks (N = this clip's chunk size). Returns [(path, valid_frames)].
        Tiling on: the clip is normalised to the tile canvas instead and every chunk is cut into tiles (+ one whole-frame
        reference clip); the chunk entry is then ([tile paths row-major, reference path], valid_frames)."""
        chunk = self._clip_chunk(src, idx)
        tiler = TileStitcher() if self.p.get("tiling") else None
        dw, dh = (tiler.W, tiler.H) if tiler else (MODEL_W, MODEL_H)
        vf = self._fit_vf(dw, dh, self._model_fit(src))
        cmd = [ffmpeg_exe(), "-v", "error"] + self._range_args() + ["-i", str(src)]
        cmd += ["-an", "-vf", f"fps={self.fps_of[idx]},{vf},setsar=1", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
        dec = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NOWIN)
        self._track(dec)
        fb = dw * dh * 3
        chunks, buf, k = [], [], 0

        def flush(frames, valid):
            nonlocal k
            while len(frames) < chunk:
                frames.append(frames[-1])
            if tiler is None:
                path = tmp / f"f{idx}_c{k:04d}_L.mp4"
                self._write_model_clip(path, frames)
                chunks.append((path, valid))
            else:
                paths = []
                for t in tiler.tiles:
                    tf = []
                    for fr in frames:
                        a = np.frombuffer(fr, np.uint8).reshape(dh, dw, 3)
                        tf.append(np.ascontiguousarray(a[t["y0"]:t["y0"] + MODEL_H, t["x0"]:t["x0"] + MODEL_W]).tobytes())
                    path = tmp / f"f{idx}_c{k:04d}_t{t['r']}{t['c']}_L.mp4"
                    self._write_model_clip(path, tf)
                    paths.append(path)
                    self._check()
                if TILE_GLOBAL_REF:       # whole frame at 832x480 = global depth reference (the last entry of the list)
                    rf = [np.ascontiguousarray(cv2.resize(np.frombuffer(fr, np.uint8).reshape(dh, dw, 3), (MODEL_W, MODEL_H),
                                                          interpolation=cv2.INTER_AREA)).tobytes() for fr in frames]
                    path = tmp / f"f{idx}_c{k:04d}_ref_L.mp4"
                    self._write_model_clip(path, rf)
                    paths.append(path)
                    self._check()
                chunks.append((paths, valid))
            k += 1
            self._tick()

        try:
            while True:
                self._check()
                fr = _readexact(dec.stdout, fb)
                if len(fr) < fb:
                    break
                buf.append(fr)
                if len(buf) == chunk:
                    flush(buf, chunk)
                    buf = []
            if buf:
                flush(buf, len(buf))
        finally:
            kill_tree(dec)
            self._proc = None
        if not chunks:
            raise RuntimeError(f"Could not decode video: {src}")
        return chunks

    def _infer(self, jobs: list, tmp: Path, on_job=None):
        py = Path(sys.executable)
        pyc = py.with_name("python.exe")
        exe = str(pyc if pyc.exists() else py)
        jobs_file = tmp / "jobs.json"
        with open(jobs_file, "w", encoding="utf-8") as f:
            json.dump(jobs, f, ensure_ascii=False)
        cmd = [exe, str(Path(__file__).resolve()), "--worker", "--jobs", str(jobs_file),
               "--steps", str(self.p["steps"]), "--guide", str(self.p["guide"]),
               "--shift", str(self.p["shift"]), "--seed", str(self.p["seed"]),
               "--tdtype", self.p["tdtype"], "--memmode", str(self.p.get("mem_mode", "auto")),
               "--width", str(MODEL_W), "--height", str(MODEL_H),
               "--frames", str(self.chunk),
               "--compile", "1" if self.p.get("torch_compile") else "0"]
        env = dict(os.environ)
        env.update({"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "CUDA_VISIBLE_DEVICES": str(self.p["gpu"]),
                    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
                    "PYTORCH_CUDA_ALLOC_CONF": "garbage_collection_threshold:0.8,max_split_size_mb:256"})
        env["SP_FFMPEG"] = ffmpeg_exe()
        if self.p.get("torch_compile"):
            # Persistent compile caches next to the GUI (short path: Windows long-path limits hurt torch.compile)
            _tc = ROOT / "_tc"
            for _sub, _var in (("i", "TORCHINDUCTOR_CACHE_DIR"), ("t", "TRITON_CACHE_DIR")):
                try:
                    (_tc / _sub).mkdir(parents=True, exist_ok=True)
                    env[_var] = str(_tc / _sub)
                except Exception:
                    pass
            self.log.emit("[Info] torch.compile is on: the first chunk of each size compiles for a while (cached afterwards).")
        if int(self.p.get("vram_limit", 0)) > 0:
            env["SP_VRAM_LIMIT_GB"] = str(int(self.p["vram_limit"]))
        gitbin = [str(APP_DIR / "git-portable" / d) for d in ("cmd", "bin", "usr\\bin")]
        env["PATH"] = os.pathsep.join(gitbin + [env.get("PATH", "")])
        self._st(self.t["st_infer"] + " (model loading...)")
        proc = subprocess.Popen(cmd, cwd=str(PROJ), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", creationflags=NOWIN)
        self._track(proc)
        done = 0
        n = len(jobs)
        frames_of = [int(j.get("frames", self.chunk)) for j in jobs]
        total_f = sum(frames_of)
        done_f = 0
        tracker = EtaTracker()
        eta_txt = ""

        def _eta_text():
            if done >= n:
                return ""
            sec = tracker.remaining(total_f - done_f)
            if sec is None:
                return f"  |  {self.t['eta_calc']}"
            return f"  |  {self.t['eta']} {fmt_eta(sec, self.t)} {self.t['eta_pack']}"

        try:
            for line in proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                self.log.emit(line)
                m = re.match(r"\[JOB_START\] (\d+) (\d+)", line)
                if m:
                    tracker.begin()
                    self._st(f"{self.t['st_infer']} {m.group(1)}/{n}{eta_txt}")
                if line.startswith("[JOB_DONE]") or line.startswith("[JOB_FAIL]"):
                    fr = frames_of[done] if done < n else 0
                    if line.startswith("[JOB_DONE]"):
                        tracker.finish(fr)
                    else:
                        tracker._t = None          # failed job: not a speed sample
                    jm = re.match(r"\[JOB_(DONE|FAIL)\] (\d+)", line)
                    if jm and on_job:
                        on_job(int(jm.group(2)) - 1, jm.group(1) == "DONE")
                    done += 1
                    done_f += fr
                    self._tick(fr)
                    eta_txt = _eta_text()
                    if done < n:
                        self._st(f"{self.t['st_infer']} {done}/{n}{eta_txt}")
        finally:
            proc.wait()
            self._proc = None
        self._check()
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"worker exited with code {proc.returncode}")

    def _assemble(self, src: Path, chunks: list, rights: list, tmp: Path, outdir: Path, idx: int,
                  dest: Path | None = None, wait=None) -> Path:
        fmt = self.p["fmt"]
        use_warp = bool(self.p.get("lowres_composite", True))   # Off: plain 480p model output (no warp / composite)
        tile_st = TileStitcher() if self.p.get("tiling") else None      # Tiling: the "model pair" is the stitched tile canvas
        mw, mh = (tile_st.W, tile_st.H) if tile_st else (MODEL_W, MODEL_H)
        oh = self.p["height"] if use_warp else MODEL_H                  # MODEL_H = "native" (model size / tile canvas)
        if oh == 0:   # Original resolution (rounded to even)
            sw, sh = probe_size(str(src))
            if sw <= 0 or sh <= 0:
                self.log.emit("[Warn] could not read source resolution; using 1080p.")
                oh = 1080
                ow = int(round(mw * oh / mh / 2)) * 2
            else:
                ow, oh = sw // 2 * 2, sh // 2 * 2
                self.log.emit(f"[Info] output resolution: original {ow}x{oh}")
        elif oh == MODEL_H:
            ow, oh = mw, mh
        else:
            ow = int(round(mw * oh / mh / 2)) * 2
        # 16:9 padding: add black bars so that each eye (left/right) is 16:9 (after convergence, before packing).
        # Both eyes get bars at the same positions, so their disparity is 0.
        pad_box = None            # (top, bottom, left, right)
        pw, ph = ow, oh
        if self.p.get("pad169"):
            if ow * 9 < oh * 16:                       # Narrower than 16:9 -> bars on the sides
                pw = int(round(oh * 16 / 9 / 2)) * 2
            elif ow * 9 > oh * 16:                     # Wider than 16:9 -> bars on top and bottom
                ph = int(round(ow * 9 / 16 / 2)) * 2
            if (pw, ph) != (ow, oh):
                px, py = ((pw - ow) // 4) * 2, ((ph - oh) // 4) * 2    # Start at an even position
                pad_box = (py, ph - oh - py, px, pw - ow - px)
                self.log.emit(f"[Info] pad to 16:9: {ow}x{oh} -> {pw}x{ph} per eye")
        sample_w, sample_h = {
            "fsbs": (pw * 2, ph), "hsbs": (pw, ph), "ftb": (pw, ph * 2), "tb": (pw, ph),
        }.get(fmt, (pw, ph))
        vid = tmp / f"f{idx}_packed.mp4"
        enc = _open_encoder(vid, sample_w, sample_h, self.fps_of[idx], int(self.p["quality"]),
                            self.p["preset"], self.p["vcodec"])
        composer, hr_dec, hr_warned = None, None, False
        if use_warp:
            composer = WarpComposer(ow, oh, float(self.p.get("disp_scale", 1.0)),
                                    float(self.p.get("conv", 0.5)), self.p.get("conv_edge", "replicate"),
                                    self._model_fit(src), mw, mh)
            hr_dec = self._open_hr_decoder(src, idx, ow, oh)
            self._pack_procs.append(hr_dec)
            if self._stop:
                kill_tree(hr_dec)
        hr_bytes = ow * oh * 3
        try:
            for k, ((lp, valid), rp) in enumerate(zip(chunks, rights)):
                self._check()
                if wait is not None:
                    wait(k)          # Block until the model has written this chunk
                if self._pack_eta:
                    self._pack_eta["tracker"].begin()
                lps, rps = _paths(lp), _paths(rp)
                gams = [float(self.chunk_gamma.get(str(q), 1.0)) for q in lps]
                # Tiling: Auto Gamma is undone per tile while stitching, so nothing is left to undo afterwards
                g_chunk = 1.0 if tile_st is not None else gams[0]
                if composer is not None:
                    composer.restore_gamma = g_chunk
                caps = [(cv2.VideoCapture(str(a)), cv2.VideoCapture(str(b))) for a, b in zip(lps, rps)]
                if not all(ca.isOpened() and cb.isOpened() for ca, cb in caps):
                    raise RuntimeError(f"Cannot open chunk video: {rps[0].name}")
                for _ in range(valid):
                    pairs, ok_all = [], True
                    for ca, cb in caps:
                        okl, l_ = ca.read()
                        okr, r_ = cb.read()
                        if not (okl and okr):
                            ok_all = False
                            break
                        pairs.append((l_, r_))
                    if not ok_all:
                        break
                    if tile_st is not None:
                        l, r = tile_st.stitch(pairs, gams)
                    else:
                        l, r = pairs[0]
                    if use_warp:
                        lhr = None
                        raw = _readexact(hr_dec.stdout, hr_bytes)
                        if len(raw) == hr_bytes:
                            lhr = np.frombuffer(raw, np.uint8).reshape(oh, ow, 3)
                        if lhr is not None:
                            r = composer.compose(l, r, lhr)
                            l = lhr
                        else:
                            # original frame unavailable: fall back to plain upscaling
                            if not hr_warned:
                                self.log.emit("[Warn] original frames ran out; falling back to upscaling.")
                                hr_warned = True
                            if g_chunk > 1.0:
                                l = _luma_gamma(l, g_chunk, True)
                                r = _luma_gamma(r, g_chunk, True)
                            l = cv2.resize(l, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
                            r = cv2.resize(r, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
                    else:
                        # Composite off: model input (left) and model output (right) as they are
                        if g_chunk > 1.0:             # undo Auto Gamma brightening
                            l = _luma_gamma(l, g_chunk, True)
                            r = _luma_gamma(r, g_chunk, True)
                    if composer is not None:
                        l, r = composer.converge(l, r)
                    if pad_box is not None:
                        t_, b_, l_, r_ = pad_box
                        l = cv2.copyMakeBorder(l, t_, b_, l_, r_, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                        r = cv2.copyMakeBorder(r, t_, b_, l_, r_, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                    enc.stdin.write(np.ascontiguousarray(pack_frame(l, r, fmt)).tobytes())
                for ca, cb in caps:
                    ca.release()
                    cb.release()
                self._tick(valid)
                pe = self._pack_eta
                if pe:
                    pe["tracker"].finish(valid)
                    pe["done"] += valid
                    sec = pe["tracker"].remaining(pe["total"] - pe["done"])
                    if pe["done"] < pe["total"] and not self._infer_running:
                        tail = self.t['eta_calc'] if sec is None else f"{self.t['eta']} {fmt_eta(sec, self.t)}"
                        self._st(f"{pe['base']}  |  {tail}")
        finally:
            kill_tree(hr_dec)
            if hr_dec in self._pack_procs:
                self._pack_procs.remove(hr_dec)
            try:
                enc.stdin.close()
            except Exception:
                pass
            enc.wait()
        if not vid.exists() or vid.stat().st_size == 0:
            raise RuntimeError("encoding failed")

        if dest is not None:      # Scene clip: save video only to the temporary folder (audio and final name come at the merge stage)
            shutil.move(str(vid), str(dest))
            return dest

        final = unique_path(outdir, safe_stem(src), VR_NAMES.get(fmt, fmt))
        if self.p["audio"]:
            cmd = [ffmpeg_exe(), "-y", "-v", "error", "-i", str(vid)] + self._range_args() + ["-i", str(src)]
            cmd += ["-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(final)]
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NOWIN)
            if r.returncode == 0 and final.exists():
                return final
            self.log.emit("[Warn] audio mux failed, saving without audio.")
        shutil.move(str(vid), str(final))
        return final

    # ---- scene cut: detect -> cut -> (convert) -> merge
    def _detect_scenes(self, src: Path, cut_fps: str, tmp: Path):
        """Run TransNetV2 in a separate process to get [(start_frame, end_frame), ...]."""
        self._check()
        py = Path(sys.executable)
        pyc = py.with_name("python.exe")
        exe = str(pyc if pyc.exists() else py)
        out_json = tmp / "scenes.json"
        args_json = tmp / "detect_args.json"
        with open(args_json, "w", encoding="utf-8") as f:
            json.dump({"src": str(src), "out": str(out_json), "ffmpeg": ffmpeg_exe(), "fps": cut_fps,
                       "pre": self._range_args(), "threshold": self.p.get("scene_threshold", SCENE["threshold"]),
                       "min_len": SCENE["min_len"], "end_offset": SCENE["end_offset"]}, f)
        env = dict(os.environ)
        env.update({"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(self.p["gpu"])})
        proc = subprocess.Popen([exe, str(Path(__file__).resolve()), "--detect", "--args", str(args_json)],
                                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", creationflags=NOWIN)
        self._track(proc)
        tail = []
        try:
            for line in proc.stdout:
                line = line.rstrip()
                if not line:
                    continue
                tail = (tail + [line])[-12:]
                if line.startswith("[detect]"):
                    self.log.emit(line)
        finally:
            proc.wait()
            self._proc = None
        self._check()
        if proc.returncode != 0 or not out_json.exists():
            raise RuntimeError("scene detection failed:\n" + "\n".join(tail))
        with open(out_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        return [(int(a), int(b)) for a, b in d["scenes"]]

    @staticmethod
    def _merge_short_scenes(scenes: list, fval: float, out_fps: float, merge_min: int) -> list:
        """Join neighbouring scenes into clips whose length is as close as possible to merge_min (the target).
            Scenes are added to the current clip while the added scene brings the total closer to the target;
            as soon as it would move the total farther away, the clip is closed. Example (target 241):
            24+60+150=234 (adding 80 -> 314 is farther), 80+200=280 (adding 250 -> 530 is farther), 250 stays alone.
            A clip shorter than min(81, target) frames is joined with the neighbour that gives the length closest to the target.
            Only the length matters (no colour/similarity check). Scenes are contiguous, so only the (start, end)
            ranges need merging. Cut positions stay exact, and a merged clip may still contain cuts.
            Length is counted in frames at the output FPS."""
        n = len(scenes)
        if n <= 1:
            return [(a, b) for a, b in scenes]
        target = float(merge_min)
        k = out_fps / fval            # 1 cut frame -> number of model frames
        lens = [(e0 - s0) * k for s0, e0 in scenes]
        groups = []                   # [first scene index, last scene index, total model frames]
        i = 0
        while i < n:
            total, j = lens[i], i + 1
            while j < n and abs(total + lens[j] - target) < abs(total - target):
                total += lens[j]
                j += 1
            groups.append([i, j - 1, total])
            i = j
        floor = min(float(CHUNK_FRAMES), target)
        while len(groups) > 1:
            short = [gi for gi, g in enumerate(groups) if g[2] < floor]
            if not short:
                break
            gi = min(short, key=lambda x: groups[x][2])          # the shortest clip first
            cands = []                # (length distance to target, left index of the pair)
            if gi > 0:
                cands.append((abs(groups[gi - 1][2] + groups[gi][2] - target), gi - 1))
            if gi < len(groups) - 1:
                cands.append((abs(groups[gi][2] + groups[gi + 1][2] - target), gi))
            lo = min(cands)[1]
            groups[lo] = [groups[lo][0], groups[lo + 1][1], groups[lo][2] + groups[lo + 1][2]]
            del groups[lo + 1]
        return [(scenes[g[0]][0], scenes[g[1]][1]) for g in groups]

    def _cut_scenes(self, src: Path, scenes: list, cut_fps: str, fval: float, tmp: Path, fi: int) -> list:
        """Re-encode each scene frame-accurately and save it to the temporary folder (no audio)."""
        cdir = tmp / f"scenes_{fi}"
        cdir.mkdir(parents=True, exist_ok=True)
        st0 = float(self.p.get("start_sec", 0) or 0) if self.p.get("use_start") else 0.0
        clips = []
        for k, (s0, e0) in enumerate(scenes):
            self._check()
            path = cdir / f"scene_{k:04d}.mp4"
            ss = max(0.0, st0 + (s0 - 0.5) / fval)     # Half a frame before the frame boundary (avoids floating-point error)
            cmd = [ffmpeg_exe(), "-y", "-v", "error"]
            if ss > 0:
                cmd += ["-ss", f"{ss:.6f}"]
            cmd += ["-i", str(src), "-an",
                    "-vf", f"fps={cut_fps},scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
                    "-frames:v", str(e0 - s0), "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                    "-pix_fmt", "yuv420p", str(path)]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NOWIN)
            self._track(proc)
            try:
                proc.wait()
            finally:
                self._proc = None
            self._check()
            if not path.exists() or path.stat().st_size == 0:
                raise RuntimeError(f"failed to cut scene {k + 1}/{len(scenes)}")
            clips.append(path)
            self._tick()
        return clips

    def _merge(self, src: Path, parts: list, tmp: Path, outdir: Path) -> Path:
        """Merge the converted scene clips into one file and add the original audio (VSM merge method)."""
        fmt = self.p["fmt"]
        final = unique_path(outdir, safe_stem(src), VR_NAMES.get(fmt, fmt))
        lst = tmp / "concat.txt"
        with open(lst, "w", encoding="utf-8") as f:
            for q in parts:
                f.write("file '" + str(q).replace("\\", "/").replace("'", "'\\''") + "'\n")
        want_audio = bool(self.p["audio"])

        def build(copy: bool, audio: bool) -> list:
            cmd = [ffmpeg_exe(), "-y", "-v", "error", "-fflags", "+genpts",
                   "-f", "concat", "-safe", "0", "-i", str(lst)]
            if audio:
                cmd += self._range_args() + ["-i", str(src)]
            cmd += ["-map", "0:v:0"]
            if audio:
                cmd += ["-map", "1:a:0?"]
            if copy:
                cmd += ["-c:v", "copy"]
            else:
                cmd += codec_args(self.p["vcodec"], self.p["preset"], int(self.p["quality"])) + ["-pix_fmt", "yuv420p"]
            if audio:
                cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
            return cmd + ["-movflags", "+faststart", str(final)]

        # All clips use the same codec/resolution/FPS, so first concatenate without re-encoding (no quality loss).
        attempts = [(True, want_audio), (False, want_audio)] + ([(True, False)] if want_audio else [])
        for n, (copy, audio) in enumerate(attempts):
            self._check()
            try:
                final.unlink()
            except Exception:
                pass
            proc = subprocess.Popen(build(copy, audio), stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, creationflags=NOWIN)
            self._track(proc)
            try:
                proc.wait()
            finally:
                self._proc = None
            self._check()
            if proc.returncode == 0 and final.exists() and final.stat().st_size > 0:
                if want_audio and not audio:
                    self.log.emit("[Warn] audio mux failed, saved without audio.")
                return final
            self.log.emit(f"[Warn] merge attempt {n + 1} failed"
                          + (", retrying with re-encode." if n + 1 < len(attempts) else "."))
        raise RuntimeError("merge failed")

    # ---- main
    def run(self):
        try:
            outdir = Path(self.p["output_dir"])
            outdir.mkdir(parents=True, exist_ok=True)
            files = [Path(f) for f in self.p["files"]]
            _sc = parse_scene(self.p.get("scene_threshold", SCENE_DEFAULT))
            scene_on = (_sc != SCENE_OFF)
            if not scene_on and self.chunk_auto:      # Auto is unavailable when Off -> default chunk
                self.chunk_auto = False
                self.chunk = CHUNK_DEFAULT
            elif scene_on and not self.chunk_auto:    # Only Auto is used when scene cut is On
                self.chunk_auto = True
                self.chunk = CHUNK_FRAMES
                self.log.emit("[Info] scene cut is on -> chunk length forced to Auto")
            self.progress.emit(0)
            # 1280x720 (Offload + Tiled decode): longer chunks run out of VRAM or stall -> hard cap that follows the usable VRAM
            # (limit, or the card when No limit).
            _hard = 0
            if MODEL_H == 720:
                _v720, _w720 = effective_vram_gb(int(self.p.get("vram_limit", 0) or 0), self.p.get("gpu", 0))
                _hard = chunk_cap_720(_v720)
            if self.chunk_auto:
                _vram, _why = effective_vram_gb(int(self.p.get("vram_limit", 0) or 0), self.p.get("gpu", 0))
                self.auto_cap = auto_cap_for(_vram)
                self.log.emit(f"[Info] chunk length: Auto (per clip, min {CHUNK_FRAMES}, max {self.auto_cap} for VRAM {_vram:.1f} GB [{_why}])")
                if _hard and self.auto_cap > _hard:
                    self.auto_cap = _hard
                    self.log.emit(f"[Info] 1280x720: chunk length capped at {_hard} frames (VRAM {_v720:.1f} GB)")
            else:
                if _hard and self.chunk > _hard:
                    self.log.emit(f"[Info] 1280x720: chunk length {self.chunk} -> {_hard} frames (VRAM {_v720:.1f} GB)")
                    self.chunk = _hard
                if self.chunk != CHUNK_FRAMES:
                    self.log.emit(f"[Info] chunk length: {self.chunk} frames")

            # Process files one at a time: create temp folder -> process all -> save -> delete temp folder
            n_files = len(files)
            results, errors = [], []
            for k, f in enumerate(files):
                self._check()
                self._file_pfx = f"[{k + 1}/{n_files}] " if n_files > 1 else ""
                self._prog_base = 100.0 * k / n_files
                self._prog_span = 100.0 / n_files
                if n_files > 1:
                    self.log.emit(f"[Batch] {k + 1}/{n_files}: {f.name}")
                tmp = WORK_ROOT / uuid.uuid4().hex[:12]
                try:
                    tmp.mkdir(parents=True, exist_ok=True)
                    self.scene_dir.emit(str(tmp))          # "Open Temp Folder" opens this one (scene cut on or off)
                    r, e = self._convert_one(f, tmp, outdir, scene_on)
                    results += r
                    errors += e
                except InterruptedError:
                    raise
                except Exception as ex:
                    self.log.emit(f"[Error] {f.name}: {ex}")
                    errors.append(f.name)
                finally:
                    kill_tree(self._proc)
                    shutil.rmtree(tmp, ignore_errors=True)    # Delete this file's temporary folder
            self._file_pfx = ""
            self.progress.emit(100)
            if errors and not results:
                self.finished_ok.emit(False, ", ".join(errors))
            else:
                msg = self.t["done"] + (f"  ({len(errors)} failed)" if errors else "")
                self.finished_ok.emit(True, msg)
        except InterruptedError:
            self.finished_ok.emit(False, "__stopped__")
        except Exception as e:
            self.log.emit(f"[Error] {e}")
            self.finished_ok.emit(False, str(e))
        finally:
            kill_tree(self._proc)
            try:
                WORK_ROOT.rmdir()
            except Exception:
                pass

    def _convert_one(self, f: Path, tmp: Path, outdir: Path, scene_on: bool):
        """Process one video completely and save to outdir. Returns: (list of saved files, list of failed file names)."""
        files = [f]
        self.chunk_of, self.fps_of, self._pack_eta = {}, {}, None
        self._use_range = True
        self._units_total = 1
        self._units_done = 0
        self._emit_prog(0)

        # 1) Detect scene cuts + save a clip per scene (temporary folder)
        groups = []        # (source, [clip paths], [global clip indices])
        gidx = 0
        for fi, f in enumerate(files):
            self._check()
            sf = probe_fps(str(f)) or 25.0
            if sf > 60:
                self.log.emit(f"[Info] {f.name}: source {sf:g} fps -> capped to 60 fps")
            fval = min(max(sf, 8.0), 60.0)
            cut_fps = fps_expr(fval)
            sel = str(self.p.get("fps", "16"))
            out_expr = cut_fps if sel == "src" else sel
            self.log.emit(f"[Info] {f.name}: output {fps_value(out_expr):g} fps")

            if not scene_on:
                # Scene cut Off: no detection/cutting, the whole source is one clip (range options apply at each stage)
                self.log.emit("[Scene] off: whole video is processed as one clip")
                clips = [f]
            else:
                self._st(f"{self.t['st_split']} {fi + 1}/{len(files)}: {f.name}")
                self.log.emit(f"[Scene] detecting cuts: {f}")
                scenes = self._detect_scenes(f, cut_fps, tmp)
                self.log.emit(f"[Scene] {len(scenes)} scenes "
                              f"(threshold {self.p.get('scene_threshold', SCENE_DEFAULT)}, min length {SCENE['min_len']}, "
                              f"end offset {SCENE['end_offset']})")

                n_det = len(scenes)
                merge_min = parse_merge(self.p.get("merge_min", SCENE["merge_min"]))
                scenes = self._merge_short_scenes(scenes, fval, fps_value(out_expr), merge_min)
                self.log.emit(f"[Scene] scenes joined toward {merge_min} frames per clip: "
                              f"{n_det} -> {len(scenes)} clips")
                est = sum(max(1, math.ceil((e0 - s0) / fval * fps_value(out_expr) / self.chunk)) for s0, e0 in scenes)
                self._units_total += len(scenes) + 3 * est + 1
                self._st(f"{self.t['st_cut']} {fi + 1}/{len(files)}: {f.name}")
                clips = self._cut_scenes(f, scenes, cut_fps, fval, tmp, fi)
            ids = []
            for _ in clips:
                self.fps_of[gidx] = out_expr
                ids.append(gidx)
                gidx += 1
            groups.append((f, clips, ids))

        # 2) Prepare all scene clips as StereoPilot chunks (range options are off, already applied in the cuts)
        self._use_range = not scene_on     # Scene clips already have the range applied / when Off, apply directly to the source
        prepared, jobs = [], {}
        all_jobs = []
        for fi, (f, clips, ids) in enumerate(groups):
            for clip, cid in zip(clips, ids):
                self._check()
                self._st(f"{self.t['st_prep']} {cid + 1}/{gidx}: {clip.name}")
                chunks = self._prepare(clip, tmp, cid)
                rights = []
                for j, (lp, _v) in enumerate(chunks):
                    rp = _r_path(lp)
                    rights.append(rp)
                    for lq, rq in zip(_paths(lp), _paths(rp)):          # Tiling: one model job per tile
                        all_jobs.append({"video": str(lq), "prompt": self.p["prompt"], "out": str(rq),
                                         "frames": self.chunk_of.get(cid, self.chunk)})
                prepared.append((f, clip, cid, chunks, rights, fi))
        real = len(all_jobs)
        _inf_f = sum(int(j["frames"]) for j in all_jobs)
        _pack_f = sum(v for (_f, _c, _i, ch, rs, _fi) in prepared for (_lp, v) in ch)
        self._units_total = gidx + real + _inf_f + _pack_f + len(groups)   # frame-weighted
        self._units_done = gidx + real

        # 3) + 4) Inference and 3D packing overlap: the model runs in its own process (GPU) while a thread
        #         packs each chunk (CPU) as soon as all of its model outputs are written.
        parts_of = {fi: [] for fi in range(len(groups))}
        failed = set()
        job_ok = {}                      # Job index -> True (done) / False (failed)
        cond = threading.Condition()
        closed = False                   # True once the model process has ended
        pack_error = []                  # Exception that stopped the packing thread
        self._pack_abort = False
        self._infer_running = True
        self._pack_eta = {"tracker": EtaTracker(), "total": _pack_f, "done": 0, "base": ""}

        def on_job(j, ok):
            with cond:
                job_ok[j] = ok
                cond.notify_all()

        def wait_jobs(ids):
            with cond:
                while True:
                    if self._stop or self._pack_abort:
                        raise InterruptedError()
                    if any(job_ok.get(j) is False for j in ids):
                        break
                    if all(job_ok.get(j) for j in ids):
                        return
                    if closed:
                        break
                    cond.wait(0.2)
            raise RuntimeError("inference output missing")

        def pack_all():
            first = 0                    # Index of this clip's first job in all_jobs
            try:
                for f, clip, cid, chunks, rights, fi in prepared:
                    chunk_jobs = []
                    for lp, _v in chunks:
                        n_jobs = len(_paths(lp))
                        chunk_jobs.append(range(first, first + n_jobs))
                        first += n_jobs
                    self._check()
                    _base = f"{self.t['st_pack']} {cid + 1}/{gidx}: {clip.name}"
                    self._pack_eta["base"] = _base
                    if not self._infer_running:
                        self._st(_base)
                    _cf = sum(v for _lp, v in chunks)
                    if fi in failed:
                        self._tick(_cf)
                        continue
                    try:
                        dest = tmp / f"out_{cid:04d}.mp4"
                        self._assemble(clip, chunks, rights, tmp, outdir, cid, dest=dest,
                                       wait=lambda k: wait_jobs(chunk_jobs[k]))
                        parts_of[fi].append(dest)
                    except InterruptedError:
                        raise
                    except Exception as e:
                        failed.add(fi)
                        self.log.emit(f"[Error] {clip.name}: {e}")
                        continue         # The model may still be reading this clip's files (tmp is removed later)
                    # Save disk space: delete intermediate files of finished clips
                    for q in [x for lp, _v in chunks for x in _paths(lp)] + [x for rp in rights for x in _paths(rp)] + ([clip] if scene_on else []):
                        try:
                            q.unlink()
                        except Exception:
                            pass
            except BaseException as e:
                pack_error.append(e)

        packer = threading.Thread(target=pack_all, name="packer", daemon=True)
        packer.start()
        try:
            self._infer(all_jobs, tmp, on_job)
        except BaseException:
            self._pack_abort = True
            raise
        finally:
            with cond:
                closed = True
                cond.notify_all()
            self._infer_running = False
            if not self._pack_abort and not self._stop and self._pack_eta["base"]:
                self._st(self._pack_eta["base"])
            packer.join()                # Never delete tmp while the packing thread is still using it
        self._check()
        if pack_error:
            raise pack_error[0]

        # 5) Merge (including original audio) -> one final file
        results, errors = [], []
        for fi, (f, clips, ids) in enumerate(groups):
            self._check()
            if fi in failed or not parts_of[fi]:
                errors.append(f.name)
                continue
            self._st(f"{self.t['st_merge']} {fi + 1}/{len(groups)}: {f.name}")
            self._use_range = True      # The audio range (-ss/-t) is applied to the source at merge time
            try:
                out = self._merge(f, parts_of[fi], tmp, outdir)
                results.append(out)
                self.log.emit(f"[Saved] {out}")
            except InterruptedError:
                raise
            except Exception as e:
                errors.append(f.name)
                self.log.emit(f"[Error] {f.name}: {e}")
            finally:
                self._use_range = not scene_on
            self._tick()
        return results, errors


# =============================================================================
# Main window
# =============================================================================
# Same as conversion3d: use the default Qt style and only set combo boxes to white background / black text
STYLE = """
QComboBox { background-color: #ffffff; color: #000000; }
QComboBox:disabled { background-color: #ffffff; color: #808080; }
QComboBox:!editable { padding-left: 5px; }   /* same left margin as the editable boxes and spin boxes */
QComboBox QAbstractItemView { background-color: #ffffff; color: #000000; }
"""


class StereoPilotGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self._first_run = not CONFIG_PATH.exists()      # no saved settings yet = first launch
        self.cfg = load_config()
        self.worker: ConvertWorker | None = None
        self.setAcceptDrops(True)
        self.resize(860, 460)
        self.setStyleSheet(STYLE)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(8)

        self.lbls = {}

        # --- I/O group
        self.io_grp = QGroupBox()
        g = QGridLayout(self.io_grp)
        self.lbl_in = QLabel()
        self.edt_in = QLineEdit()
        self.btn_add = QPushButton(); self.btn_add.clicked.connect(self._pick_file)
        inb = QHBoxLayout()
        inb.addWidget(self.btn_add)
        self.btn_dir = QPushButton(); self.btn_dir.clicked.connect(self._pick_dir)
        inb.addWidget(self.btn_dir)
        g.addWidget(self.lbl_in, 0, 0)
        g.addWidget(self.edt_in, 0, 1)
        g.addLayout(inb, 0, 2)
        self.lbl_out = QLabel()
        self.edt_out = QLineEdit(self.cfg["output_dir"])
        self.btn_out = QPushButton(); self.btn_out.clicked.connect(self._pick_out)
        g.addWidget(self.lbl_out, 1, 0)
        g.addWidget(self.edt_out, 1, 1)
        g.addWidget(self.btn_out, 1, 2)
        g.setColumnStretch(1, 1)
        root.addWidget(self.io_grp)

        # --- options
        self.opt_grp = QGroupBox()
        o = QGridLayout(self.opt_grp)

        def row(r, c, key, widget):
            lab = QLabel()
            self.lbls[key] = lab
            o.addWidget(lab, r, c * 2)
            o.addWidget(widget, r, c * 2 + 1)

        self.cmb_fmt = QComboBox()
        self.cmb_height = QComboBox()
        self.cmb_chunk = QComboBox()
        self.cmb_chunk.setEditable(True)
        self.cmb_chunk.addItems([CHUNK_AUTO_LABEL] + [str(v) for v in CHUNK_PRESETS])
        _auto_re = "|".join(re.escape(CHUNK_AUTO_LABEL[:_i]) for _i in range(1, len(CHUNK_AUTO_LABEL) + 1))   # every prefix of the label can be typed
        self.cmb_chunk.setValidator(QRegularExpressionValidator(
            QRegularExpression(r"(?i)^(\d{0,4}|" + _auto_re + r")$"), self))
        self.cmb_chunk.setInsertPolicy(QComboBox.NoInsert)
        self.cmb_chunk.lineEdit().editingFinished.connect(self._normalize_chunk)
        self.cmb_chunk.activated.connect(lambda _i: self._normalize_chunk())   # A number was picked from the drop-down
        self.cmb_chunk.setToolTip(
            f"Auto (Scene cut) = chunk size picked per clip (min 81, 4n+1), split by the VRAM-based limit (e.g. {AUTO_CHUNK_TABLE[16]} frames at 16 GB).\n"
            f"Or type a fixed value (presets: {', '.join(map(str, CHUNK_PRESETS))}; {CHUNK_MIN}-{CHUNK_MAX}, rounded down to 4n+1). "
            "Larger = fewer chunk boundaries but more VRAM and time.\n"
            "A number turns Scene cut Off; Auto (Scene cut) turns it back On.")
        self.cmb_vram = QComboBox()
        self.cmb_vram.setEditable(True)           # pick from the list or type a number (GB)
        for _v in (22, 14, 10, 7, 0):
            self.cmb_vram.addItem(str(_v) if _v else self.t["vram_nolimit"], _v)
        self.cmb_vram.setValidator(QRegularExpressionValidator(
            QRegularExpression(r"(?i)^(\d{0,3}|[a-z ]{0,8})$"), self))
        self.cmb_vram.setInsertPolicy(QComboBox.NoInsert)
        self._vram_last = 14                      # last valid limit (GB)
        self.cmb_vram.lineEdit().editingFinished.connect(self._normalize_vram)
        self.cmb_vram.activated.connect(lambda _i: self._normalize_vram())   # picked from the drop-down
        self.cmb_mem = QComboBox()
        for _k, _n in (("auto", "Auto"), ("off", "Off"), ("offload", "Offload"), ("tiled", "Offload + Tiled decode")):
            self.cmb_mem.addItem(_n, _k)
        self.cmb_mem.setToolTip("Memory saving method\n"
                                "Auto: chosen from the VRAM / limit (recommended)\n"
                                "Off: original fp32 VAE (VRAM 23GB~)\n"
                                "Offload: model waits in RAM during VAE (VRAM 10~12GB)\n"
                                "Offload + Tiled decode: also decodes in tiles (VRAM 8GB)\n"
                                "Except Off, the VAE runs in bf16.")
        vram_box = QWidget()
        _vl = QHBoxLayout(vram_box)
        _vl.setContentsMargins(0, 0, 0, 0)
        _vl.addWidget(self.cmb_mem, 1)
        _vl.addWidget(self.cmb_vram, 1)
        for _w in (self.cmb_mem, self.cmb_vram):
            _w.setMinimumWidth(0)
            _w.setSizePolicy(_w.sizePolicy().Policy.Ignored, _w.sizePolicy().verticalPolicy())
        self.cmb_vram.setToolTip(f"VRAM the AI process may use (GB, default 14). Pick from the list or type a number ({VRAM_LIMIT_MIN}-{VRAM_LIMIT_MAX}). No limit (0) = the card's VRAM.\n"
                                 f"With 1280x720 (Tiled), chunks are cut to at most {CHUNK_720_AT_14} frames at 14 GB, {CHUNK_720_AT_16} at 16 GB (No limit = the card's VRAM).")
        self.spn_conv = QDoubleSpinBox(); self.spn_conv.setRange(0.0, 1.0); self.spn_conv.setSingleStep(0.1)
        self.spn_conv.setDecimals(1)
        self.spn_conv.setToolTip("0.5 = no shift. Toward 0.0 the scene moves toward the viewer, toward 1.0 away.")
        self.spn_disp = QDoubleSpinBox(); self.spn_disp.setRange(1.0, 1.5); self.spn_disp.setSingleStep(0.1)
        self.spn_disp.setDecimals(1)
        self.spn_disp.setToolTip("1.0 = original 3D depth, 1.5 = 1.5x disparity. Larger values may make occlusion edges look unnatural.")
        row(0, 0, "fmt", self.cmb_fmt)
        # --- Preset (right of Output Format): Default resets the options, Custom = anything else
        self.rad_preset = {k: QRadioButton() for k in ("default", "custom")}
        self.grp_preset = QButtonGroup(self)
        self._preset_applying = False
        pbox = QHBoxLayout()
        for k, rb in self.rad_preset.items():
            self.grp_preset.addButton(rb)
            pbox.addWidget(rb)
            rb.clicked.connect(lambda _c=False, k=k: self._on_preset_clicked(k))
        self.chk_adv = QCheckBox()               # Enable Advanced Options (right of Custom): shows Gamma / Sharpen / Low-Res Composite
        pbox.addSpacing(12)
        pbox.addWidget(self.chk_adv)
        pbox.addStretch(1)
        o.addLayout(pbox, 0, 2, 1, 2)
        # --- Prompt (right below Output Format): text prompt fed to the model; default = best quality
        self.edt_prompt = QComboBox()             # editable drop-down: pick a preset or type your own prompt
        self.edt_prompt.setEditable(True)
        self.edt_prompt.addItem(PROMPT_DEFAULT)
        self.edt_prompt.setInsertPolicy(QComboBox.NoInsert)
        self.edt_prompt.lineEdit().setPlaceholderText(PROMPT_DEFAULT)
        lab_prompt = QLabel(); self.lbls["prompt"] = lab_prompt
        o.addWidget(lab_prompt, 1, 0)
        o.addWidget(self.edt_prompt, 1, 1, 1, 3)
        row(2, 0, "disp", self.spn_disp);     row(2, 1, "conv", self.spn_conv)
        self.cmb_gpu = QComboBox()
        self.cmb_gpu.setToolTip(self.t["tip_gpu"])
        self._gpus = []
        # --- Auto Gamma (right below the GPU option): gamma-corrects the intermediate model files of dark scenes only
        self.chk_autogamma = QCheckBox()
        self.chk_autogamma.setChecked(True)
        # --- Low-Res Composite (right next to Sharpen): warp + composite onto the original / high-resolution video
        self.chk_lowres = QCheckBox()
        self.chk_lowres.setChecked(True)
        self.chk_sharpen = QCheckBox()            # Sharpen (right of Auto Gamma): unsharp mask on the clip-L file
        chk_box = QHBoxLayout()
        chk_box.addWidget(self.chk_autogamma)
        chk_box.addWidget(self.chk_sharpen)
        chk_box.addWidget(self.chk_lowres)
        self.chk_savelog = QCheckBox()            # Save log (right of Low-Res Composite): default off
        self.chk_savelog.setChecked(False)
        chk_box.addWidget(self.chk_savelog)
        chk_box.addStretch(1)                     # keep the checkboxes together on the left
        self.chk_compile = QCheckBox()            # Torch.compile (Processor Options): default off, verified when checked
        self.chk_compile.setChecked(False)
        self.chk_compile.toggled.connect(self._on_compile_toggled)
        # --- Model Resolution (below GPU): 480P (Native) / 720P (Tiled) / 946P (Tiling). The list is built by _update_mem_state
        self.cmb_native = QComboBox()
        self.cmb_native.setToolTip("Model Resolution: the resolution the AI model converts at.\n"
                                   "480P (Native): the model's training size (832x480); faster, stronger 3D.\n"
                                   "720P (Tiled): 1280x720 decoded in tiles; sharper, weaker 3D, slower. Shown only with VRAM Mode = Offload + Tiled decode "
                                   f"and a VRAM limit of 14 GB or more (chunks are cut to at most {CHUNK_720_AT_14} (14 GB) - {CHUNK_720_AT_16} (16 GB) frames).\n"
                                   "946P (Tiling): 832x480 converted as 2x2 overlapping tiles for more detail (about 5x slower). Not available with Tiled decode.\n"
                                   "Use it only for parts that look wrong or lack detail (set Start / End time).")
        row(4, 0, "native", self.cmb_native)
        self.chk_adv.toggled.connect(self._update_adv_visibility)
        o.addLayout(chk_box, 4, 2, 1, 2)      # right below Scene cut: Gamma / Sharpen / Low-Res Composite (visible with Advanced Options)
        self.cmb_scene = QComboBox()
        self.cmb_scene.setEditable(True)
        self.cmb_scene.addItems(list(SCENE_PRESETS))
        self.cmb_scene.setValidator(QRegularExpressionValidator(
            QRegularExpression(r"(?i)^(\d{0,2}|o|of|off)$"), self))
        self.cmb_scene.setInsertPolicy(QComboBox.NoInsert)
        self.cmb_scene.lineEdit().editingFinished.connect(self._normalize_scene)
        self.cmb_scene.currentTextChanged.connect(self._update_chunk_auto)
        self.cmb_scene.setToolTip("Scene-cut threshold (1-99, default 50; lower = more cuts). Off = the whole video is one clip.\n"
                                  "A value forces chunk Auto (Scene cut).")
        self._scene_tip_base = self.cmb_scene.toolTip()
        self._scene_locked = False                # True while Fps=16 forces scene cut Off
        self._scene_prev = None                   # scene-cut value before Fps=16 forced it Off
        self.cmb_merge = QComboBox()
        self.cmb_merge.setEditable(True)
        self.cmb_merge.addItems([str(v) for v in MERGE_PRESETS])
        self.cmb_merge.setValidator(QIntValidator(0, 9999, self))
        self.cmb_merge.setInsertPolicy(QComboBox.NoInsert)
        self.cmb_merge.lineEdit().editingFinished.connect(self._normalize_merge)
        self.cmb_merge.setToolTip("Target clip length in frames; neighbouring scenes are joined to get close to it.\n"
                                  f"Presets: {', '.join(map(str, MERGE_PRESETS))}; {MERGE_MIN}-{MERGE_MAX}, default {SCENE['merge_min']}. "
                                  "Used only when Scene cut is on.")
        scene_box = QWidget()                     # Split the scene cut cell in two: [threshold][merge_min]
        self.scene_box = scene_box                # hidden unless Enable Advanced Options is checked
        sb = QHBoxLayout(scene_box)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.addWidget(self.cmb_scene, 1)
        sb.addWidget(self.cmb_merge, 1)
        row(3, 0, "chunk", self.cmb_chunk);   row(3, 1, "scene", scene_box)
        for _w in (self.lbls["scene"], scene_box):   # Keep the space of the Scene cut row while it is hidden, so Convergence / VRAM Mode keep their position and width
            _sp = _w.sizePolicy(); _sp.setRetainSizeWhenHidden(True); _w.setSizePolicy(_sp)
        o.setColumnStretch(1, 1)
        o.setColumnStretch(3, 1)
        root.addWidget(self.opt_grp)

        # --- Processor options (a group separate from conversion options): GPU / VRAM Mode / Torch.compile
        self.proc_grp = QGroupBox()
        pg = QGridLayout(self.proc_grp)
        lab_gpu = QLabel(); self.lbls["gpu"] = lab_gpu
        lab_vram = QLabel(); self.lbls["vramlimit"] = lab_vram
        pg.addWidget(lab_gpu, 0, 0);          pg.addWidget(self.cmb_gpu, 0, 1)
        pg.addWidget(lab_vram, 0, 2);         pg.addWidget(vram_box, 0, 3)
        pg.addWidget(self.chk_compile, 0, 4)
        pg.setColumnStretch(1, 1)
        pg.setColumnStretch(3, 1)
        root.addWidget(self.proc_grp)

        # --- Encoding options (a group separate from conversion options)
        self.enc_grp = QGroupBox()
        e = QGridLayout(self.enc_grp)
        self.lbl_vcodec = QLabel(); self.lbl_preset = QLabel(); self.lbl_quality = QLabel()
        self.cmb_vcodec = QComboBox(); self.cmb_vcodec.addItems(["libx264", "libx265", "h264_nvenc", "hevc_nvenc"])
        self.cmb_preset = QComboBox()
        self.spn_quality = QSpinBox(); self.spn_quality.setRange(0, 51)
        self.lbl_fps = QLabel()                   # Fps (right of Quality): Original = source FPS, 16 = model native FPS
        self.cmb_fps = QComboBox()
        self.chk_pad169 = QCheckBox()
        self.cmb_vcodec.currentTextChanged.connect(self._update_codec_options)
        self.cmb_fps.currentIndexChanged.connect(self._update_scene_for_fps)
        lbl_height = QLabel(); self.lbls["height"] = lbl_height      # Translations are updated in the self.lbls loop
        self.cmb_height.setToolTip("Output height: the size of the saved video (each eye).\n"
                                   "With Low-Res Composite the converted result is used to build the 3D at this size.\n"
                                   "It does not change the Model Resolution.")
        e.addWidget(lbl_height, 0, 0);       e.addWidget(self.cmb_height, 0, 1)
        e.addWidget(self.lbl_vcodec, 0, 2);  e.addWidget(self.cmb_vcodec, 0, 3)
        e.addWidget(self.lbl_preset, 0, 4);  e.addWidget(self.cmb_preset, 0, 5)
        e.addWidget(self.lbl_quality, 0, 6); e.addWidget(self.spn_quality, 0, 7)
        e.addWidget(self.lbl_fps, 0, 8);     e.addWidget(self.cmb_fps, 0, 9)
        e.addWidget(self.chk_pad169, 0, 10)
        e.setColumnStretch(11, 1)                 # Spare space goes to the right edge so the unified widths stay fixed
        root.addWidget(self.enc_grp)
        self.chk_lowres.toggled.connect(self._update_height_state)
        for _sig in (self.cmb_mem.currentIndexChanged, self.chk_lowres.toggled, self.cmb_gpu.currentIndexChanged):
            _sig.connect(self._update_mem_state)
        self.cmb_native.activated.connect(self._on_model_res_activated)

        # --- Start/end time (above the log window)
        self.chk_start = QCheckBox()
        self.time_start = QTimeEdit(); self.time_start.setDisplayFormat("HH:mm:ss"); self.time_start.setEnabled(False)
        self.chk_start.toggled.connect(self.time_start.setEnabled)
        self.chk_end = QCheckBox()
        self.time_end = QTimeEdit(); self.time_end.setDisplayFormat("HH:mm:ss"); self.time_end.setEnabled(False)
        self.chk_end.toggled.connect(self.time_end.setEnabled)
        tl = QHBoxLayout()
        tl.addWidget(self.chk_start); tl.addWidget(self.time_start, 1)
        tl.addWidget(self.chk_end); tl.addWidget(self.time_end, 1)
        root.addLayout(tl)

        # --- run controls
        rl = QHBoxLayout()
        self.btn_start = QPushButton()
        self.btn_start.setMinimumHeight(36)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop = QPushButton()
        self.btn_stop.setMinimumHeight(36)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_scene = QPushButton()
        self.btn_scene.setMinimumHeight(36)
        self.btn_scene.setEnabled(False)
        self.btn_scene.clicked.connect(self._open_scene_dir)
        self._scene_dir = None
        rl.addWidget(self.btn_start); rl.addWidget(self.btn_stop); rl.addWidget(self.btn_scene)
        root.addLayout(rl)

        self.bar = QProgressBar(); self.bar.setRange(0, 100)
        root.addWidget(self.bar)
        self.lbl_status = QLabel()
        root.addWidget(self.lbl_status)
        self.txt_log = QTextEdit(); self.txt_log.setReadOnly(True)
        self.txt_log.document().setMaximumBlockCount(3000)
        self._fit_log_height()                    # About 2 lines, sized from the font / DPI (not a fixed pixel pad)
        root.addWidget(self.txt_log)

        self._load_values()
        self._refresh_gpus()
        self._auto_vram_first_run()
        self._apply_lang()
        self._update_scene_for_fps()
        for _sig in (self.cmb_fmt.currentIndexChanged, self.cmb_height.currentIndexChanged, self.cmb_vcodec.currentTextChanged,
                     self.cmb_preset.currentTextChanged, self.spn_quality.valueChanged, self.cmb_fps.currentIndexChanged,
                     self.chk_pad169.toggled, self.chk_autogamma.toggled, self.chk_sharpen.toggled, self.chk_lowres.toggled,
                     self.chk_compile.toggled, self.edt_prompt.editTextChanged, self.cmb_mem.currentIndexChanged,
                     self.spn_conv.valueChanged, self.spn_disp.valueChanged, self.cmb_chunk.currentTextChanged,
                     self.cmb_scene.currentTextChanged, self.cmb_merge.currentTextChanged):
            _sig.connect(self._sync_preset_radio)
        self._sync_preset_radio()              # Fps list is filled by _apply_lang: apply the Fps 16 -> scene cut lock
        self._update_height_state(self.chk_lowres.isChecked())
        self._update_mem_state()
        self._unify_enc_widths()
        self._check_env()
        QTimer.singleShot(0, self._fit_height)    # start with a height that fits the visible options
        QApplication.instance().installEventFilter(self)   # wraps long tooltips (see eventFilter)

    # ---- helpers
    def _fit_log_height(self, lines=2):
        """Fix the log window to `lines` text lines. Font metrics, document margin, frame and contents margins are all
        taken from the live widget, so the height follows the screen DPI / font scale instead of a hard-coded pixel padding."""
        t = self.txt_log
        cm = t.contentsMargins()
        h = (t.fontMetrics().lineSpacing() * lines + 2 * t.document().documentMargin()
             + 2 * t.frameWidth() + cm.top() + cm.bottom())
        t.setFixedHeight(int(round(h)))

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange) and hasattr(self, "txt_log"):
            self._fit_log_height()

    def _unify_enc_widths(self):
        """Give every Encoding Options input (Height/Codec/Preset/Quality/Fps) the same width."""
        ws = [self.cmb_height, self.cmb_vcodec, self.cmb_preset, self.spn_quality, self.cmb_fps]
        for w in ws:
            w.setMinimumWidth(0); w.setMaximumWidth(16777215)
        # Widest content among them; preset list is filled for the current codec only, so measure all preset names too.
        fm = self.cmb_preset.fontMetrics()
        extra = max(fm.horizontalAdvance(n) for n in ["ultrafast", "superfast", "veryfast", "p1", "p7"]) + 36
        width = max(max(w.sizeHint().width() for w in ws), extra, 96)
        for w in ws:
            w.setFixedWidth(width)

    @property
    def t(self):
        return TR["en"]

    def _load_values(self):
        c = self.cfg
        self.chk_start.setChecked(bool(c.get("use_start", False)))
        ts = QTime.fromString(c.get("start_str", "00:00:00"), "HH:mm:ss")
        if ts.isValid(): self.time_start.setTime(ts)
        self.chk_end.setChecked(bool(c.get("use_end", False)))
        te = QTime.fromString(c.get("end_str", "00:00:00"), "HH:mm:ss")
        if te.isValid(): self.time_end.setTime(te)
        self.cmb_vcodec.blockSignals(True)
        self.cmb_vcodec.setCurrentText(c.get("vcodec", "libx265"))
        self.cmb_vcodec.blockSignals(False)
        self._update_codec_options(self.cmb_vcodec.currentText())
        self.cmb_preset.setCurrentText(c.get("preset", "ultrafast"))
        self.spn_quality.setValue(int(c.get("quality", 16)))
        self.cmb_fps.setCurrentIndex(max(0, self.cmb_fps.findData(str(c.get("out_fps", "src")))))
        self.chk_pad169.setChecked(bool(c.get("pad_16_9", True)))
        self.chk_autogamma.setChecked(bool(c.get("auto_gamma", True)))
        self.chk_sharpen.setChecked(bool(c.get("sharpen", False)))
        self.chk_savelog.setChecked(bool(c.get("save_log", False)))
        self.chk_lowres.blockSignals(True)        # applied after _apply_lang() has filled the height list
        self.chk_lowres.setChecked(bool(c.get("lowres_composite", True)))
        self.chk_lowres.blockSignals(False)
        self.cmb_mem.setCurrentIndex(max(0, self.cmb_mem.findData(c.get("mem_mode", "auto"))))
        self.chk_compile.blockSignals(True)       # no test compile at start-up (the worker re-checks before using it)
        self.chk_compile.setChecked(bool(c.get("torch_compile", False)))
        self.chk_compile.blockSignals(False)
        self.chk_adv.blockSignals(True)
        self.chk_adv.setChecked(bool(c.get("adv_options", False)))
        self.chk_adv.blockSignals(False)
        self._apply_adv_visibility()
        self.edt_prompt.setEditText(str(c.get("prompt", PROMPT_DEFAULT)))
        self.spn_conv.setValue(float(c.get("conv", 0.5)))
        self.spn_disp.setValue(min(1.5, max(1.0, float(c.get("disp_scale", 1.0)))))
        try:
            vl = max(0, int(c.get("vram_limit", 14)))
        except Exception:
            vl = 14
        self._set_vram(vl)
        _ck = parse_chunk(c.get("chunk_frames", CHUNK_DEFAULT))
        self.cmb_chunk.setCurrentText(CHUNK_AUTO_LABEL if _ck == CHUNK_AUTO else str(_ck))
        _sc = parse_scene(c.get("scene_threshold", SCENE_DEFAULT))
        _mg = parse_merge(c.get("merge_min", SCENE["merge_min"]))
        self.cmb_scene.setCurrentText("Off" if _sc == SCENE_OFF else str(_sc))
        self.cmb_merge.setCurrentText(str(_mg))
        self._update_chunk_auto()
        self._scene_locked = False                # re-evaluate from the loaded Fps value
        self._update_scene_for_fps()

    def _refresh_native_label(self):
        """The 'native' Output Height item is 832x480 normally and the tile canvas size while Tiling is on."""
        i = self.cmb_height.findData(480)
        if i >= 0:
            w, h = tile_canvas_size(832, 480)     # Tiling is only possible at 832x480 (not with Offload + Tiled decode)
            self.cmb_height.setItemText(i, f"{w}x{h}" if self._tiling_on() else
                                        "480p" if self.cmb_native.currentData() == 720 and self._tiled_decode_active() else self.t["h_native"])

    def _on_compile_toggled(self, checked: bool):
        """Like DepthLive3D: when the user checks Torch.compile, run a real tiny compile in the worker's python
        (triton-windows + Python include/libs + compiler). If it fails, uncheck again and tell the user."""
        if not checked:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.chk_compile.setEnabled(False)
        try:
            QApplication.processEvents()
            g = self._selected_gpu()
            ok, why = check_compile_support_subprocess(g[0] if g else None)
        finally:
            QApplication.restoreOverrideCursor()
            self.chk_compile.setEnabled(True)
        if ok:
            return
        self.chk_compile.blockSignals(True)
        self.chk_compile.setChecked(False)
        self.chk_compile.blockSignals(False)
        self._sync_preset_radio()
        QMessageBox.information(self, self.t["title"], self.t["compile_unsupported"] + (f"\n\n({why})" if why else ""))

    def _tiling_on(self) -> bool:
        """True when Model Resolution = 946P (Tiling)."""
        return self.cmb_native.currentData() == "tiling"

    def _on_model_res_activated(self, _i: int):
        """The user picked a Model Resolution: remember it (Tiling = 946P, otherwise the native height 480 / 720)."""
        data = self.cmb_native.currentData()
        self.cfg["tiling"] = (data == "tiling")
        if data != "tiling":
            self.cfg["native_h"] = data
        self._sync_output_height()
        self._unify_enc_widths()
        self._sync_preset_radio()

    def _tiled_decode_active(self) -> bool:
        """Offload + Tiled decode chosen, or Auto resolving to it (8GB or less)."""
        mode = self.cmb_mem.currentData()
        if mode == "auto":
            g = self._selected_gpu()
            return effective_vram_gb(self._read_vram(), g[0] if g else 0)[0] <= 8.5
        return mode == "tiled"

    def _update_mem_state(self, *_):
        """Rebuild the Model Resolution list: 480P (Native) always; 720P (Tiled) only with Offload + Tiled decode and a
        VRAM limit of 14 GB or more; 946P (Tiling) only while tiled decode is not active (the two cannot be combined)."""
        tiled = self._tiled_decode_active()
        composite = self.chk_lowres.isChecked()
        big = False
        if tiled and self.cmb_mem.currentData() == "tiled":
            g = self._selected_gpu()
            big = effective_vram_gb(self._read_vram(), g[0] if g else 0)[0] >= 13.5
        if tiled:
            self.cfg["tiling"] = False               # Tiling cannot be used with tiled decode
        t = self.t
        self.cmb_native.blockSignals(True)
        self.cmb_native.clear()
        self.cmb_native.addItem(t["mres_480"], 480)
        if big:
            self.cmb_native.addItem(t["mres_720"], 720)
        if not tiled:
            self.cmb_native.addItem(t["mres_tiling"].format(h=tile_canvas_size(832, 480)[1]), "tiling")
        want = "tiling" if self.cfg.get("tiling") else int(self.cfg.get("native_h", 480))
        self.cmb_native.setCurrentIndex(max(0, self.cmb_native.findData(want)))
        self.cmb_native.blockSignals(False)
        self.cmb_native.setEnabled(self.cmb_native.count() > 1)
        self.lbls["height"].setEnabled(tiled or composite)
        self._sync_output_height()
        self._sync_preset_radio()

    def _sync_output_height(self, *_):
        """Low-Res Composite off: Output Height follows the conversion size and cannot be changed."""
        self._refresh_native_label()
        i720 = self.cmb_height.findData(720)
        big = self.cmb_native.currentData() == 720
        composite = self.chk_lowres.isChecked()
        if i720 >= 0:
            self.cmb_height.setItemText(i720, "1280x720" if big and not composite else self.t["h_720"])
        if not composite:
            self.cmb_height.blockSignals(True)
            self.cmb_height.setCurrentIndex(max(0, self.cmb_height.findData(720 if big else 480)))
            self.cmb_height.blockSignals(False)
        self.cmb_height.setEnabled(composite)

    def _update_height_state(self, composite: bool):
        """Low-Res Composite off: Output Height is disabled and shows the native size (832x480, or the tile canvas with Tiling). On: enabled, previous choice restored."""
        if composite:
            i = self.cmb_height.findData(int(self.cfg.get("height", 480)))
        else:
            if self.cmb_height.isEnabled():       # remember the user's choice before showing 480p
                self.cfg["height"] = self.cmb_height.currentData()
            i = self.cmb_height.findData(480)
        self.cmb_height.setCurrentIndex(max(0, i))
        self.cmb_height.setEnabled(composite)
        self.lbls["height"].setEnabled(composite)
        # 3D Strength / Convergence are only applied when composite is on
        for w in (self.spn_disp, self.spn_conv):
            w.setEnabled(composite)
        for k in ("disp", "conv"):
            self.lbls[k].setEnabled(composite)

    def _update_adv_visibility(self, *_):
        """The user toggled Enable Advanced Options. Prompt / Gamma / Sharpen / Low-Res Composite / Save log / Scene cut only change
        visibility: their values are kept while hidden and still used for the conversion (the Default preset restores the defaults)."""
        self._apply_adv_visibility()
        QTimer.singleShot(0, self._fit_height)    # grow / shrink the window height to fit the visible options
        QTimer.singleShot(80, self._fit_height)   # once more after pending layout events have been processed

    @staticmethod
    def _wrap_tip(text: str, fm, max_w: int) -> str:
        """Word-wrap a plain-text tooltip so that no line is wider than max_w pixels (existing line breaks are kept)."""
        out = []
        for para in text.split("\n"):
            line = ""
            for word in para.split(" "):
                cand = word if not line else line + " " + word
                if not line or fm.horizontalAdvance(cand) <= max_w:
                    line = cand
                else:
                    out.append(line)
                    line = word
            out.append(line)
        return "\n".join(out)

    def eventFilter(self, obj, ev):
        """Tooltips: wrap long plain-text tooltips to about 70% of the window width instead of one very wide line."""
        if ev.type() == QEvent.ToolTip and isinstance(obj, QWidget):
            text = obj.toolTip()
            if text and not text.lstrip().startswith("<"):
                max_w = max(240, int(self.width() * 0.7))
                QToolTip.showText(ev.globalPos(), self._wrap_tip(text, QFontMetrics(QToolTip.font()), max_w), obj)
                return True
        return super().eventFilter(obj, ev)

    def _fit_height(self):
        """Resize the window height to exactly fit its contents (width is kept). Skipped while maximized / full screen."""
        if self.isMaximized() or self.isFullScreen():
            return
        cw = self.centralWidget()
        lay = cw.layout()
        lay.invalidate(); lay.activate()
        want = lay.sizeHint().height()                      # content height with the currently visible widgets
        if self.layout() is not None:
            self.layout().invalidate(); self.layout().activate()
        self.setMinimumHeight(0)                            # drop the minimum left over from the taller (advanced) layout
        extra = max(0, self.height() - cw.height())         # window frame parts outside the central widget (menu bar etc.)
        self.resize(self.width(), want + extra)

    def _apply_adv_visibility(self):
        """Show / hide the advanced options: Prompt, Gamma, Sharpen, Low-Res Composite, Save log and the Scene cut settings."""
        on = self.chk_adv.isChecked()
        for w in (self.chk_autogamma, self.chk_sharpen, self.chk_lowres, self.chk_savelog, self.lbls["scene"], self.scene_box,
                  self.lbls["prompt"], self.edt_prompt):
            w.setVisible(on)

    # ---- presets (Default / Custom)
    def _preset_expected(self, name: str) -> dict:
        d = dict(DEFAULTS)
        d["vram_limit"] = self._vram_last         # the VRAM limit is a hardware setting: the Default preset keeps it
        return d

    def _preset_snapshot(self, d: dict | None = None) -> dict:
        """Comparable state of the preset-controlled options: from the widgets (d is None) or from a preset dict."""
        if d is None:
            scene = self._scene_prev if (self._scene_locked and self._scene_prev) else self.cmb_scene.currentText().strip()
            low = self.chk_lowres.isChecked()
            return {
                "fmt": self.cmb_fmt.currentData(), "height": self.cmb_height.currentData() if low else None,
                "out_fps": self.cmb_fps.currentData() or "src", "vcodec": self.cmb_vcodec.currentText(),
                "preset": self.cmb_preset.currentText(), "quality": self.spn_quality.value(),
                "pad": self.chk_pad169.isChecked(), "gamma": self.chk_autogamma.isChecked(),
                "sharpen": self.chk_sharpen.isChecked(), "lowres": low, "tiling": self._tiling_on(), "mem": self.cmb_mem.currentData(),
                "prompt": self.edt_prompt.currentText().strip() or PROMPT_DEFAULT, "vram": self._read_vram(),
                "conv": round(self.spn_conv.value(), 1), "disp": round(self.spn_disp.value(), 1),
                "scene": parse_scene(scene), "merge": parse_merge(self.cmb_merge.currentText()),
                "chunk": CHUNK_AUTO if is_chunk_auto(self.cmb_chunk.currentText()) else self.cmb_chunk.currentText().strip().lower(),
            }
        low = bool(d["lowres_composite"])
        scene_off = str(d["out_fps"]) == "16"          # Fps 16 turns scene cut Off (chunk becomes a number)
        return {
            "fmt": d["fmt"], "height": int(d["height"]) if low else None, "out_fps": str(d["out_fps"]),
            "vcodec": d["vcodec"], "preset": d["preset"], "quality": int(d["quality"]),
            "pad": bool(d["pad_16_9"]), "gamma": bool(d["auto_gamma"]), "sharpen": bool(d["sharpen"]),
            "lowres": low, "tiling": bool(d["tiling"]), "mem": d["mem_mode"], "prompt": d["prompt"] or PROMPT_DEFAULT,
            "vram": int(d["vram_limit"]), "conv": round(float(d["conv"]), 1), "disp": round(float(d["disp_scale"]), 1),
            "scene": parse_scene(d["scene_threshold"]), "merge": parse_merge(d["merge_min"]),
            "chunk": str(CHUNK_DEFAULT) if scene_off else CHUNK_AUTO,
        }

    def _sync_preset_radio(self, *_):
        """Select Default when the options match it exactly, otherwise Custom."""
        if getattr(self, "_preset_applying", False) or not hasattr(self, "rad_preset"):
            return
        try:
            cur = self._preset_snapshot()
        except Exception:
            return
        key = "custom"
        for k in ("default",):
            if cur == self._preset_snapshot(self._preset_expected(k)):
                key = k
                break
        self.rad_preset[key].setChecked(True)

    def _on_preset_clicked(self, key: str):
        if key == "custom":
            self._sync_preset_radio()             # Custom is a status: it cannot be chosen by hand
            return
        self._apply_preset(key)

    def _apply_preset(self, name: str):
        v = self._preset_expected(name)
        self._preset_applying = True
        try:
            # release the Fps 16 scene-cut lock first so the scene/chunk values can be set freely
            self.cmb_fps.setCurrentIndex(max(0, self.cmb_fps.findData("src")))
            self.cmb_fmt.setCurrentIndex(max(0, self.cmb_fmt.findData(v["fmt"])))
            self.cmb_vcodec.setCurrentText(v["vcodec"])            # refills the preset list for this codec
            self.cmb_preset.setCurrentText(v["preset"])
            self.spn_quality.setValue(int(v["quality"]))
            self.chk_pad169.setChecked(bool(v["pad_16_9"]))
            self.chk_autogamma.setChecked(bool(v["auto_gamma"]))
            self.chk_sharpen.setChecked(bool(v["sharpen"]))
            self.cmb_mem.setCurrentIndex(max(0, self.cmb_mem.findData(v["mem_mode"])))
            self.cfg["tiling"] = bool(v["tiling"])      # Model Resolution list is rebuilt by _update_mem_state() below
            self._refresh_native_label()
            low = bool(v["lowres_composite"])
            self.chk_lowres.blockSignals(True); self.chk_lowres.setChecked(low); self.chk_lowres.blockSignals(False)
            if low:
                self.cfg["height"] = int(v["height"]); self._update_height_state(True)
            else:
                self._update_height_state(False); self.cfg["height"] = int(v["height"])
            self.edt_prompt.setEditText(v["prompt"])
            vl = int(v["vram_limit"])
            self._set_vram(vl)
            self.spn_conv.setValue(float(v["conv"])); self.spn_disp.setValue(float(v["disp_scale"]))
            self.cmb_scene.setCurrentText("Off" if parse_scene(v["scene_threshold"]) == SCENE_OFF else str(parse_scene(v["scene_threshold"])))
            self.cmb_merge.setCurrentText(str(parse_merge(v["merge_min"])))
            self._update_chunk_auto()
            self.cmb_chunk.setCurrentText(CHUNK_AUTO_LABEL if self._read_scene() != SCENE_OFF else str(CHUNK_DEFAULT))
            self.cmb_fps.setCurrentIndex(max(0, self.cmb_fps.findData(str(v["out_fps"]))))   # Fps 16 -> scene cut Off + locked
            self._update_chunk_auto()
            self._update_mem_state()
        finally:
            self._preset_applying = False
        self._sync_preset_radio()

    _SCENE_LOCK_TIP = ("\n\n[Fps 16] Scene cut is locked Off (per-clip resampling causes audio sync drift). "
                       "Use Fps 'Original' to use it.")

    def _update_scene_for_fps(self, *_):
        """Fps 16 -> scene cut forced Off and locked (sync drift). Fps Original -> unlocked, previous value restored."""
        is16 = self.cmb_fps.currentData() == "16"
        if is16 and not self._scene_locked:
            self._scene_prev = self.cmb_scene.currentText().strip() or str(SCENE_DEFAULT)
            self._scene_locked = True
            self.cmb_scene.setCurrentText("Off")
            self.cmb_scene.setEnabled(False)
            self.cmb_merge.setEnabled(False)
        elif not is16 and self._scene_locked:
            self._scene_locked = False
            self.cmb_scene.setEnabled(True)
            self.cmb_scene.setCurrentText(self._scene_prev or str(SCENE_DEFAULT))
            self._scene_prev = None
        tip = self._scene_tip_base + (self._SCENE_LOCK_TIP if is16 else "")
        self.cmb_scene.setToolTip(tip)
        self.cmb_merge.setToolTip(self.cmb_merge.toolTip().split("\n\n[Fps 16]")[0] + (self._SCENE_LOCK_TIP if is16 else ""))
        self.lbls["scene"].setToolTip(tip) if "scene" in self.lbls else None
        self._update_chunk_auto()

    def _normalize_merge(self) -> int:
        """Clamp the merge_min input to the allowed range and write it back to the field."""
        v = parse_merge(self.cmb_merge.currentText())
        if self.cmb_merge.currentText().strip() != str(v):
            self.cmb_merge.setCurrentText(str(v))
        return v

    def _read_scene(self):
        """Scene-cut input -> "off" or 1-99. Empty or invalid values give the default."""
        txt = self.cmb_scene.currentText().strip()
        if not txt:
            return SCENE_DEFAULT
        return parse_scene(txt)

    def _normalize_scene(self):
        v = self._read_scene()
        shown = "Off" if v == SCENE_OFF else str(v)
        if self.cmb_scene.currentText().strip() != shown:
            self.cmb_scene.setCurrentText(shown)
        self._update_chunk_auto()
        return v

    def _update_chunk_auto(self, *_):
        """Link Scene cut and chunk (scene-cut change side).
            - Scene cut 1-99 (On)  -> chunk is always Auto. The value is remembered as the 'last used scene-cut value'.
            - Scene cut Off        -> if chunk was Auto, set it to the default number (Auto is unavailable when Off)"""
        txt = self.cmb_scene.currentText().strip()
        off = txt.lower() == SCENE_OFF
        self.cmb_merge.setEnabled(not off)        # merge_min is not used when scene cut is Off
        cur_auto = is_chunk_auto(self.cmb_chunk.currentText())
        if txt.isdigit() and 1 <= int(txt) <= 99:
            self._last_scene = int(txt)
        if off and cur_auto:
            self.cmb_chunk.setCurrentText(str(CHUNK_DEFAULT))
        elif txt.isdigit() and not cur_auto:
            self.cmb_chunk.setCurrentText(CHUNK_AUTO_LABEL)

    def _normalize_chunk(self):
        """Fit the typed chunk value to 4n+1 / the allowed range and write it back. Returns "auto" for Auto."""
        txt = self.cmb_chunk.currentText().strip()
        if txt.isdigit() or is_chunk_auto(txt):
            v = parse_chunk(txt)
        else:   # Empty or invalid input: Auto if scene cut is On, the default number if Off
            v = CHUNK_AUTO if self._read_scene() != SCENE_OFF else CHUNK_DEFAULT
        if v == CHUNK_AUTO and self._scene_locked:
            # Auto needs scene cut, which is locked Off at Fps 16: switch Fps to Original to unlock it
            self.cmb_fps.setCurrentIndex(max(0, self.cmb_fps.findData("src")))
        if v == CHUNK_AUTO and self._read_scene() == SCENE_OFF:
            # Choosing Auto for chunk turns scene cut back On: the user's last value, or the default
            last = getattr(self, "_last_scene", None)
            self.cmb_scene.setCurrentText(str(last if last else SCENE_DEFAULT))
        shown = CHUNK_AUTO_LABEL if v == CHUNK_AUTO else str(v)
        if txt != shown:
            self.cmb_chunk.setCurrentText(shown)
        # If the user sets a numeric chunk, scene cut goes Off (scene cut On is Auto only)
        if v != CHUNK_AUTO and self._read_scene() != SCENE_OFF:
            self.cmb_scene.setCurrentText("Off")
        return v

    def _refresh_gpus(self, use_torch: bool = False):
        """Fill the combo with the NVIDIA (CUDA) GPUs actually detected and select the saved one (else the card with the most VRAM)."""
        self._gpus = list_cuda_gpus(use_torch)
        cmb = self.cmb_gpu
        cmb.blockSignals(True)
        cmb.clear()
        if not self._gpus:
            cmb.addItem(self.t["no_gpu_item"], -1)
            cmb.setEnabled(False)
        else:
            for i, n, v in self._gpus:
                cmb.addItem(f"GPU {i}: {n} ({v:.0f} GB)", i)
            cmb.setEnabled(True)
            sel = pick_gpu(self._gpus, int(self.cfg.get("gpu", 0) or 0), str(self.cfg.get("gpu_name", "") or ""))
            cmb.setCurrentIndex(max(0, cmb.findData(sel)))
        cmb.blockSignals(False)

    @staticmethod
    def _auto_vram_limit(total_gb: float):
        """Recommended VRAM limit (GB) for a card of this size; None = no recommendation (keep the default)."""
        if total_gb >= 22: return 22      # 24 GB card
        if total_gb >= 15: return 14      # 16 GB card
        if total_gb >= 11: return 10      # 12 GB card
        if total_gb >= 9:  return 7       # 10 GB card
        return None

    def _auto_vram_first_run(self):
        """First launch only: detect the GPU and set the VRAM limit from its VRAM. Afterwards the user's own value is kept."""
        if self.cfg.get("vram_auto_done"):
            return
        if not self._first_run:                   # settings from an earlier version already exist: never overwrite them
            self.cfg["vram_auto_done"] = True
            return
        g = self._selected_gpu()
        if not g:                                 # no GPU detected: try again at the next launch
            return
        v = self._auto_vram_limit(g[2])
        if v is not None:
            self.cfg["vram_limit"] = v
            self._set_vram(v)
        self.cfg["vram_auto_done"] = True
        save_config(self.cfg)

    def _selected_gpu(self):
        """(index, name, VRAM GiB) or None"""
        idx = self.cmb_gpu.currentData()
        for g in self._gpus:
            if g[0] == idx:
                return g
        return None

    def _gpu_problem(self) -> str:
        """GPU check before conversion starts. If nvidia-smi found nothing, check again with PyTorch."""
        if not self._gpus:
            self.setCursor(Qt.WaitCursor)
            try:
                self._refresh_gpus(use_torch=True)
            finally:
                self.unsetCursor()
        return "" if self._selected_gpu() else self.t["no_gpu"]

    def _parse_vram_text(self, txt):
        """Typed / picked text -> VRAM limit in GB (0 = No limit), or None if it cannot be read."""
        txt = str(txt).strip()
        if txt.isdigit():
            v = int(txt)
            return 0 if v == 0 else max(VRAM_LIMIT_MIN, min(VRAM_LIMIT_MAX, v))
        if txt[:1].lower() == "n" or (txt and txt.lower() == str(self.t["vram_nolimit"]).strip().lower()):
            return 0
        return None

    def _vram_label(self, v: int) -> str:
        return str(v) if v > 0 else str(self.t["vram_nolimit"])

    def _read_vram(self) -> int:
        """VRAM limit (GB); 0 = no limit."""
        v = self._parse_vram_text(self.cmb_vram.currentText())
        return self._vram_last if v is None else v

    def _normalize_vram(self):
        """Fit the typed VRAM limit to the allowed range (empty / invalid -> the last valid value), write it back, refresh dependants."""
        v = self._parse_vram_text(self.cmb_vram.currentText())
        if v is None:
            v = self._vram_last
        shown = self._vram_label(v)
        if self.cmb_vram.currentText() != shown:
            self.cmb_vram.setEditText(shown)
        self._vram_last = v
        self._update_mem_state()
        self._sync_preset_radio()

    def _set_vram(self, v):
        """Programmatic change (config load / preset). Refreshes dependants only when the value changed."""
        try:
            v = int(v)
        except Exception:
            v = 14
        v = 0 if v <= 0 else max(VRAM_LIMIT_MIN, min(VRAM_LIMIT_MAX, v))
        changed = (v != self._vram_last)
        self._vram_last = v
        self.cmb_vram.setEditText(self._vram_label(v))
        if changed:
            self._update_mem_state()
            self._sync_preset_radio()

    def _collect_cfg(self):
        c = self.cfg
        c.update({
            "output_dir": self.edt_out.text().strip(),
            "fmt": self.cmb_fmt.currentData(),
            "height": self.cmb_height.currentData() if self.chk_lowres.isChecked() else int(c.get("height", 480)),
            "lowres_composite": self.chk_lowres.isChecked(),
            "tiling": self._tiling_on(),
            "adv_options": self.chk_adv.isChecked(), "save_log": self.chk_savelog.isChecked(),
            "mem_mode": self.cmb_mem.currentData(),
            "torch_compile": self.chk_compile.isChecked(),
            "prompt": self.edt_prompt.currentText().strip() or PROMPT_DEFAULT,
            "use_start": self.chk_start.isChecked(), "start_str": self.time_start.time().toString("HH:mm:ss"),
            "use_end": self.chk_end.isChecked(), "end_str": self.time_end.time().toString("HH:mm:ss"),
            "vcodec": self.cmb_vcodec.currentText(), "preset": self.cmb_preset.currentText(),
            "quality": self.spn_quality.value(),
            "out_fps": self.cmb_fps.currentData() or "src",
            "pad_16_9": self.chk_pad169.isChecked(),
            "auto_gamma": self.chk_autogamma.isChecked(),
            "sharpen": self.chk_sharpen.isChecked(),
            "vram_limit": self._read_vram(), "conv": round(self.spn_conv.value(), 1), "disp_scale": round(self.spn_disp.value(), 1),
            "chunk_frames": self._normalize_chunk(),
            "scene_threshold": (parse_scene(self._scene_prev) if self._scene_locked and self._scene_prev else self._read_scene()),
            "merge_min": self._normalize_merge(),
        })
        g = self._selected_gpu()
        if g:
            c["gpu"], c["gpu_name"] = g[0], g[1]
        c.update(HARD)
        save_config(c)

    def _update_codec_options(self, codec: str):
        self.cmb_preset.clear()
        if "nvenc" in codec:
            self.cmb_preset.addItems(["p1", "p2", "p3", "p4", "p5", "p6", "p7"])
            self.cmb_preset.setCurrentText("p4")
        else:
            self.cmb_preset.addItems(["ultrafast", "superfast", "veryfast", "faster", "fast",
                                      "medium", "slow", "slower", "veryslow"])
            self.cmb_preset.setCurrentText("ultrafast")
        self.lbl_quality.setText(self.t["cq"] if "nvenc" in codec else self.t["crf"])
        self._update_enc_tips(codec)

    def _update_enc_tips(self, codec: str | None = None):
        """Tooltips of the Encoding Options (the Preset / Quality texts depend on the codec family)."""
        t = self.t
        codec = codec if codec is not None else self.cmb_vcodec.currentText()
        nv = "nvenc" in codec
        for w in (self.lbl_vcodec, self.cmb_vcodec):
            w.setToolTip(t["tip_vcodec"])
        for w in (self.lbl_preset, self.cmb_preset):
            w.setToolTip(t["tip_preset_nvenc" if nv else "tip_preset_x264"])
        for w in (self.lbl_quality, self.spn_quality):
            w.setToolTip(t["tip_cq" if nv else "tip_crf"])
        self.chk_pad169.setToolTip(t["tip_pad169"])

    def _fill_combo(self, cmb, items, current):
        cmb.blockSignals(True)
        cmb.clear()
        for key, text in items:
            cmb.addItem(text, key)
        i = cmb.findData(current)
        cmb.setCurrentIndex(max(0, i))
        cmb.blockSignals(False)

    def _apply_lang(self):
        t = self.t
        self.setWindowTitle(t["title"])
        self.io_grp.setTitle(t["io_grp"]); self.opt_grp.setTitle(t["opt_grp"]); self.enc_grp.setTitle(t["enc_grp"]); self.proc_grp.setTitle(t["proc_grp"])
        self.lbl_in.setText(t["in_label"]); self.edt_in.setPlaceholderText(t["in_hint"])
        self.btn_add.setText(t["add_files"]); self.btn_dir.setText(t["add_folder"])
        self.lbl_out.setText(t["out_label"]); self.btn_out.setText(t["out_btn"])
        for k, lab in self.lbls.items():
            lab.setText(t[k])
        self.edt_prompt.setToolTip(t["tip_prompt"])
        self._fill_combo(self.cmb_fmt, [(k, t["fmt_" + k]) for k in
                         ("fsbs", "hsbs", "ftb", "tb", "anaglyph", "half-anaglyph")], self.cfg["fmt"])
        self._fill_combo(self.cmb_height, [(480, t["h_native"]), (720, t["h_720"]), (1080, t["h_1080"]), (0, t["h_orig"])],
                         int(self.cfg["height"]))
        self._refresh_native_label()
        self.lbl_vcodec.setText(t["vcodec"]); self.lbl_preset.setText(t["preset"])
        self.lbl_fps.setText(t["fps"]); self.lbl_fps.setToolTip(t["tip_fps"]); self.cmb_fps.setToolTip(t["tip_fps"])
        self._fill_combo(self.cmb_fps, [("src", t["fps_src"]), ("16", t["fps_16"])],
                         self.cmb_fps.currentData() or str(self.cfg.get("out_fps", "src")))
        for _k, _rb in self.rad_preset.items():
            _rb.setText(t["preset_" + _k]); _rb.setToolTip(t["tip_preset_" + _k])
        self.chk_adv.setText(t["adv_options"]); self.chk_adv.setToolTip(t["tip_adv_options"])
        self.chk_pad169.setText(t["pad169"])
        self._update_enc_tips()
        self.chk_autogamma.setText(t["auto_gamma"]); self.chk_autogamma.setToolTip(t["tip_auto_gamma"])
        self.chk_lowres.setText(t["lowres_comp"]); self.chk_lowres.setToolTip(t["tip_lowres_comp"])
        self.chk_compile.setText(t["compile"]); self.chk_compile.setToolTip(t["tip_compile"])
        self.chk_sharpen.setText(t["sharpen"]); self.chk_sharpen.setToolTip(t["tip_sharpen"])
        self.chk_savelog.setText(t["save_log"]); self.chk_savelog.setToolTip(t["tip_save_log"])
        self.lbl_quality.setText(t["cq"] if "nvenc" in self.cmb_vcodec.currentText() else t["crf"])
        self.chk_start.setText(t["start_time"]); self.chk_end.setText(t["end_time"])
        self.btn_start.setText(t["start"]); self.btn_stop.setText(t["stop"])
        self.btn_scene.setText(t["open_scene"])
        if self.worker is None:
            self.lbl_status.setText(t["ready"])

    def _log(self, s: str):
        self.txt_log.append(s)
        if not (hasattr(self, "chk_savelog") and self.chk_savelog.isChecked()):
            return                                # Save log is off: the log window is not written to a file
        try:
            with open(ROOT / "stereopilot_gui.log", "a", encoding="utf-8") as f:
                f.write(s + "\n")
        except Exception:
            pass

    def _env_problem(self) -> str:
        if not (PROJ / "sample.py").exists():
            return self.t["no_proj"] + str(PROJ)
        need = [CKPT / "StereoPilot.safetensors", CKPT / "Wan2.1-T2V-1.3B" / "diffusion_pytorch_model.safetensors"]
        miss = [str(p) for p in need if not p.exists()]
        if miss:
            return self.t["no_ckpt"] + "\n".join(miss)
        return ""

    def _check_env(self):
        prob = self._env_problem()
        self._log(("[Warn] " + prob) if prob else "[OK] " + self.t["chk_ok"])
        if self._read_scene() != SCENE_OFF and not tn_weights_valid():
            self._log("[Info] " + self.t["tn_auto"])
        if ffmpeg_missing():
            self._log("[Warn] " + self.t["ffmpeg_none"])
        else:
            self._log("[Info] " + self.t["ffmpeg_ok"] + ffmpeg_exe())

    # ---- input (single file)
    def _set_input(self, path: str):
        p = Path(path)
        self.edt_in.setText(str(p))
        self._remember_dir("last_in_dir", str(p if p.is_dir() else p.parent))
        if not self.edt_out.text().strip():
            self.edt_out.setText(str((p if p.is_dir() else p.parent) / "StereoPilot_out"))

    def _remember_dir(self, key: str, d: str):
        """Remember the last used folder (saved to the config file immediately)."""
        if d and os.path.isdir(d) and self.cfg.get(key) != d:
            self.cfg[key] = d
            save_config(self.cfg)

    def _start_dir(self, key: str, current: str = "") -> str:
        """Folder a picker opens in: the current field value if valid, else the last used folder, else empty."""
        cur = (current or "").strip().strip('"')
        if cur:
            p = Path(cur)
            if p.is_file():
                p = p.parent
            if p.is_dir():
                return str(p)
        last = str(self.cfg.get(key, "") or "")
        return last if last and os.path.isdir(last) else ""

    def _pick_file(self):
        f, _ = QFileDialog.getOpenFileName(self, self.t["select_video"], self._start_dir("last_in_dir", self.edt_in.text()),
                                           "Video (" + " ".join("*" + e for e in sorted(VIDEO_EXTS)) + ");;All (*.*)")
        if f:
            self._set_input(f)

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, self.t["select_folder"], self._start_dir("last_in_dir", self.edt_in.text()))
        if d:
            self._set_input(d)

    def _resolve_inputs(self):
        """Input field -> (list of video files, error message). One file or a folder (all videos in it, by name)."""
        raw = self.edt_in.text().strip().strip('"')
        if not raw:
            return [], self.t["no_input"]
        p = Path(raw)
        if not p.exists():
            return [], self.t["no_path"] + raw
        if p.is_dir():
            vids = sorted((q for q in p.iterdir() if q.is_file() and q.suffix.lower() in VIDEO_EXTS),
                          key=lambda q: q.name.lower())
            if not vids:
                return [], self.t["no_video_dir"] + raw
            return [str(q) for q in vids], ""
        if not p.is_file():
            return [], self.t["not_file"] + raw
        return [str(p)], ""

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, self.t["out_btn"], self._start_dir("last_out_dir", self.edt_out.text()))
        if d:
            self.edt_out.setText(d)
            self._remember_dir("last_out_dir", d)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            self._set_input(urls[0].toLocalFile())

    # ---- run
    def _set_running(self, running: bool):
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_scene.setEnabled(running)    # enabled when conversion starts, disabled when it stops / ends
        if not running:                       # The temporary folder is deleted when conversion ends
            self._scene_dir = None
        for w in (self.io_grp, self.opt_grp, self.proc_grp, self.enc_grp):
            w.setEnabled(not running)

    def _on_scene_dir(self, path: str):
        self._scene_dir = path

    def _open_scene_dir(self):
        d = self._scene_dir
        if not (d and Path(d).exists()):      # before the first folder exists / between two files: open the work root instead
            d = str(WORK_ROOT) if WORK_ROOT.exists() else None
        if d:
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def _start(self):
        t = self.t
        files, err = self._resolve_inputs()
        if err:
            QMessageBox.warning(self, t["title"], err); return
        if not self.edt_out.text().strip():
            QMessageBox.warning(self, t["title"], t["no_output"]); return
        prob = self._env_problem()
        if prob:
            QMessageBox.critical(self, t["title"], prob); return
        gprob = self._gpu_problem()
        if gprob:
            QMessageBox.critical(self, t["title"], gprob); return
        if not ensure_ffmpeg_available(self, t, self._log):
            return
        scene_off_run = False
        if self._read_scene() != SCENE_OFF:
            r_tn = ensure_tn_weights(self, t, self._log)
            if r_tn == "cancel":
                return
            scene_off_run = (r_tn == "off")
        self._normalize_vram()
        self._collect_cfg()
        c = self.cfg
        _sec = lambda q: q.hour() * 3600 + q.minute() * 60 + q.second()
        start_sec, end_sec = _sec(self.time_start.time()), _sec(self.time_end.time())
        if c["use_end"] and end_sec <= (start_sec if c["use_start"] else 0):
            QMessageBox.warning(self, t["title"], t["err_time_order"]); return
        global MODEL_W, MODEL_H
        big = (self._tiled_decode_active() and self.cmb_native.currentData() == 720)
        MODEL_W, MODEL_H = (1280, 720) if big else (832, 480)
        params = {
            "files": files,
            "output_dir": c["output_dir"], "prompt": (str(c.get("prompt", "")).strip() or PROMPT_DEFAULT),
            "fmt": c["fmt"], "height": int(c["height"]) if c["lowres_composite"] else MODEL_H,
            "lowres_composite": bool(c["lowres_composite"]), "tiling": bool(c.get("tiling", False)), "scale": HARD["scale"], "use_start": bool(c["use_start"]), "start_sec": start_sec,
            "use_end": bool(c["use_end"]), "end_sec": end_sec,
            "steps": HARD["steps"], "guide": HARD["guide"], "shift": HARD["shift"],
            "seed": HARD["seed"], "tdtype": HARD["tdtype"], "torch_compile": bool(c.get("torch_compile", False)), "gpu": int(c["gpu"]),
            "vcodec": c["vcodec"], "preset": c["preset"], "quality": int(c["quality"]), "pad169": bool(c.get("pad_16_9", True)), "auto_gamma": bool(c.get("auto_gamma", True)), "sharpen": bool(c.get("sharpen", False)), "audio": HARD["audio"], "mem_mode": c.get("mem_mode", "auto"),
            "vram_limit": int(c["vram_limit"]), "fps": (str(c.get("out_fps", "src")) if str(c.get("out_fps", "src")) in ("src", "16") else "src"),
            "disp_scale": min(1.5, max(1.0, float(c.get("disp_scale", 1.0)))),
            "conv": float(c.get("conv", 0.5)), "conv_edge": HARD["conv_edge"],
            "chunk": parse_chunk(c["chunk_frames"]),
            "scene_threshold": SCENE_OFF if (scene_off_run or str(c.get("out_fps", "src")) == "16") else parse_scene(c["scene_threshold"]),
            "merge_min": parse_merge(c["merge_min"]),
        }
        self._log(f"[Info] model conversion size: {MODEL_W}x{MODEL_H}")
        _g = self._selected_gpu()
        if _g:
            self._log(f"[Info] GPU {_g[0]}: {_g[1]} ({_g[2]:.0f} GB)")
        if params["tiling"]:
            _tw, _th = tile_canvas_size()
            self._log(f"[Info] Tiling on: {TILE_COLS}x{TILE_ROWS} tiles, overlap {TILE_OV_PCT:g}%, seam compensation {TILE_COMP_RANGE}%, global depth reference {'on' if TILE_GLOBAL_REF else 'off'}, "
                      f"canvas {_tw}x{_th} (conversion takes about {TILE_COLS * TILE_ROWS + (1 if TILE_GLOBAL_REF else 0)}x longer).")
        if not params["lowres_composite"]:
            _nat = "x".join(map(str, tile_canvas_size())) if params["tiling"] else f"{MODEL_W}x{MODEL_H}"
            self._log(f"[Info] Low-Res Composite off: {_nat} conversion only (3D Strength / Convergence are not applied).")
        if scene_off_run:
            self._log("[Warn] scene cut is off for this run (model download failed).")
        self.bar.setValue(0)
        self._set_running(True)
        self.worker = ConvertWorker(params, "en")
        self.worker.log.connect(self._log)
        self.worker.scene_dir.connect(self._on_scene_dir)
        self.worker.status.connect(self.lbl_status.setText)
        self.worker.progress.connect(self.bar.setValue)
        self.worker.finished_ok.connect(self._finished)
        self.worker.finished.connect(self._worker_done)
        self.worker.start()

    def _stop(self):
        if self.worker:
            self.lbl_status.setText(self.t["stopping"])
            self.btn_stop.setEnabled(False)
            self.btn_scene.setEnabled(False)
            self.worker.request_stop()

    def _worker_done(self):
        # Release the reference only after QThread.run() has fully finished.
        # (Destroying the object while the thread is cleaning up crashes the whole program)
        w = self.worker
        if w is not None:
            w.wait()
            self.worker = None

    def _show_box(self, icon, title: str, text: str):
        """Result dialog: shown at the center of the main window; flashes the taskbar if the window is behind others."""
        try:
            QApplication.alert(self)
        except Exception:
            pass
        box = QMessageBox(icon, title, text, QMessageBox.Ok, self)
        box.setWindowModality(Qt.WindowModal)
        geo = box.frameGeometry()
        geo.moveCenter(self.frameGeometry().center())
        box.move(geo.topLeft())
        return box.exec()

    def _finished(self, ok: bool, msg: str):
        self._set_running(False)
        if ok:
            self.bar.setValue(100)
            self.lbl_status.setText(msg)
            m = re.search(r"\((\d+) failed\)", msg)
            if m:       # Only some files failed
                self._show_box(QMessageBox.Warning, self.t["title"], self.t["done_partial"].format(n=m.group(1)))
            else:
                self._show_box(QMessageBox.Information, self.t["done_title"],
                               self.t["done_msg"].format(self.t["all_files_processed"]))
        elif msg == "__stopped__":
            self.lbl_status.setText(self.t["stopped"])
        else:
            self.lbl_status.setText(self.t["failed"] + msg)
            self._show_box(QMessageBox.Critical, self.t["title"], self.t["failed"] + msg)

    def closeEvent(self, e):
        self._collect_cfg()
        if self.worker:
            self.worker.request_stop()
            self.worker.wait(5000)
        e.accept()


def _bring_to_front(w):
    """Keep the window from starting minimized or hidden behind other windows."""
    w.setWindowState((w.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
            u.SetForegroundWindow.argtypes = [wintypes.HWND]
            u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, wintypes.UINT]
            hwnd = int(w.winId())
            if u.IsIconic(wintypes.HWND(hwnd)) or not u.IsWindowVisible(wintypes.HWND(hwnd)):
                u.ShowWindow(hwnd, 9)                   # SW_RESTORE
            flags = 0x0001 | 0x0002 | 0x0040            # NOSIZE | NOMOVE | SHOWWINDOW
            u.SetWindowPos(hwnd, -1, 0, 0, 0, 0, flags)  # Raise to topmost briefly,
            u.SetWindowPos(hwnd, -2, 0, 0, 0, 0, flags)  # then release it right away
            u.SetForegroundWindow(hwnd)
        except Exception:
            pass
    w.raise_()
    w.activateWindow()


def main():
    def _hook(et, ev, tb):
        import traceback
        try:
            with open(ROOT / "gui_error.log", "a", encoding="utf-8") as f:
                f.write("".join(traceback.format_exception(et, ev, tb)) + "\n")
        except Exception:
            pass
        if sys.__stderr__:
            sys.__excepthook__(et, ev, tb)
    sys.excepthook = _hook

    app = QApplication(sys.argv)
    w = StereoPilotGUI()
    w.show()
    QTimer.singleShot(0, lambda: _bring_to_front(w))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
