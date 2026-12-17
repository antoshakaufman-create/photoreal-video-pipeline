"""Deterministic photo restoration on Modal - Phase A of the Photoreal plan.

Purpose
-------
Replace the failed v1/v2 route (SDXL + ControlNet-Tile + ffmpeg grain) with a
*conservative* restoration stack that can only preserve detail, never invent
it:

  1. optional de-JPEG  (FBCNN, scale 1)
  2. super-resolution  (ESRGAN family, scale 4), tiled and feathered
  3. resize back to the requested output box (LANCZOS)

No grain, no vignette, no diffusion, no prompt. Text therefore survives by
construction, and the caller verifies that with ``pipeline/tools/restore_gates.py``.

The run returns the model's native super-resolved image; the local client
derives both the 4K deliverable and the source-sized image used for the gates
from that single artefact.

Deploy:
    modal deploy photoreal_restore_app.py

Call:
    POST <url>?token=...&model=esrnet_x4[&dejpeg=true][&out=native]
    body = raw image bytes, response = image/png

NOTE: this is a separate Modal app from the live ``photoreal-finish`` app in
this directory; that app is intentionally left untouched.
"""

from __future__ import annotations

import io
import os
from typing import Optional, TypedDict

import fastapi
import modal

APP_NAME = "photoreal-restore"
MODELZOO = "/modelzoo"
DEFAULT_GPU = os.environ.get("RESTORE_GPU", "A10G")
SCALEDOWN_SECONDS = 5 * 60

# Every URL below was HEAD-checked (HTTP 200) before it was written here.
MODELS: dict[str, str] = {
    # Real-ESRGAN family - RRDB backbone, x4.
    "esrnet_x4": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/"
        "RealESRNet_x4plus.pth"
    ),  # PSNR-oriented: the fidelity channel
    "esrgan_x4": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
        "RealESRGAN_x4plus.pth"
    ),  # GAN: the crisp channel
    "esrgan_df2k_x4": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/"
        "ESRGAN_SRx4_DF2KOST_official-ff704c30.pth"
    ),
    # SwinIR realSR - trained on real degradation (incl. JPEG), x4.
    "swinir_l_psnr_x4": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_PSNR.pth"
    ),
    "swinir_l_gan_x4": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth"
    ),
    # SwinIR classical - bicubic prior, the reference "safe" baseline.
    "swinir_m_x4": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth"
    ),
    # De-JPEG (scale 1), colour.
    "fbcnn_color": (
        "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth"
    ),
}

SR_MODELS = tuple(k for k in MODELS if k != "fbcnn_color")
DEJPEG_MODEL = "fbcnn_color"

# Output boxes. "native" keeps the model's own scale, "source" returns the input
# size (what the PSNR gate needs), "4k" is the delivery resolution.
OUT_CHOICES = ("native", "source", "4k")
OUTPUT_CHOICES = ("png", "jpeg")

# Modal runs builder commands with /bin/sh, so no bash-only `pipefail` here.
_DOWNLOAD_CMD = "set -eu; mkdir -p " + MODELZOO + "; " + "; ".join(
    f"curl -fsSL --retry 3 --retry-delay 2 -o {MODELZOO}/{key}.pth '{url}'"
    for key, url in MODELS.items()
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "spandrel==0.4.2",
        "pillow",
        "numpy",
        "fastapi[standard]",
        "python-multipart",
        "certifi",
    )
    .run_commands(_DOWNLOAD_CMD)
    .add_local_python_source("tiling")
)

app = modal.App(APP_NAME, image=image)


class RestoreRequest(TypedDict, total=False):
    model: str
    dejpeg: bool
    out: str
    tile: int
    overlap: int
    half: bool
    max_side: int
    output: str
    quality: int

# =============================================================================
# Pure helpers (no torch / no modal) - unit-testable locally
# =============================================================================
def fit_box(width: int, height: int, box_w: int = 3840, box_h: int = 2160) -> tuple[int, int]:
    """Largest size with the input aspect that still fits inside ``box_w``x``box_h``."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    scale = min(box_w / width, box_h / height)
    out_w = max(1, int(round(width * scale)))
    out_h = max(1, int(round(height * scale)))
    return out_w, out_h


def resolve_output_size(
    mode: str, native: tuple[int, int], source: tuple[int, int]
) -> tuple[int, int]:
    """Target size for ``mode``: native (model scale), source, or 4k."""
    if mode not in OUT_CHOICES:
        raise ValueError(f"unknown out {mode!r}; expected {sorted(OUT_CHOICES)}")
    if mode == "native":
        return native
    if mode == "source":
        return source
    return fit_box(*native)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# The live photoreal-finish app already defines this secret; reusing it keeps a
# single client token instead of a second credential to manage.
secret = modal.Secret.from_name("photoreal-finish", required_keys=["PHOTOREAL_TOKEN"])


@app.cls(
    gpu=DEFAULT_GPU,
    timeout=30 * 60,
    scaledown_window=SCALEDOWN_SECONDS,
    secrets=[secret],
)
class PhotoRestorer:
    """spandrel-backed tiled de-JPEG + super-resolution.

    Deliberately contains no generative step: every pixel either comes from the
    source or from a deterministic filter trained to reconstruct it.
    """

    @modal.enter()
    def boot(self) -> None:
        self._models: dict[tuple[str, bool], object] = {}
        self._torch = None

    def torch_mod(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def get_model(self, key: str, half: bool):
        """Load (once) and return ``(descriptor, use_half)`` for ``key``."""
        from spandrel import ModelLoader

        if key not in MODELS:
            raise ValueError(f"unknown model {key!r}; expected {sorted(MODELS)}")
        cache_key = (key, half)
        cached = self._models.get(cache_key)
        if cached is not None:
            return cached

        path = os.path.join(MODELZOO, f"{key}.pth")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"weights missing: {path}")
        model = ModelLoader().load_from_file(path).cuda().eval()
        use_half = bool(half) and bool(model.supports_half)
        if use_half:
            model.half()
        self._models[cache_key] = (model, use_half)
        print(
            f"[load] {key} arch={model.architecture.name} scale={model.scale} "
            f"purpose={model.purpose} half={use_half} params="
            f"{sum(p.numel() for p in model.model.parameters()) / 1e6:.1f}M",
            flush=True,
        )
        return model, use_half

    @staticmethod
    def tiled(model, arr, tile: int, overlap: int, use_half: bool, torch):
        """Run ``model`` over ``arr`` (float32 [0,1], HxWx3) with feathered tiles.

        Offsets and overlaps are mapped into the model's output space so the
        blend never shows tile seams.
        """
        import numpy as np

        from tiling import blend_accumulate, tile_starts

        scale = int(model.scale)
        height, width = arr.shape[:2]
        out_h, out_w = height * scale, width * scale
        accumulator = np.zeros((out_h, out_w, 3), dtype="float32")
        weight_sum = np.zeros((out_h, out_w), dtype="float32")
        overlap_out = overlap * scale
        dtype = torch.float16 if use_half else torch.float32

        y_starts = tile_starts(height, tile, overlap)
        x_starts = tile_starts(width, tile, overlap)
        for y0 in y_starts:
            for x0 in x_starts:
                tile_w = min(tile, width - x0)
                tile_h = min(tile, height - y0)
                patch = np.ascontiguousarray(arr[y0 : y0 + tile_h, x0 : x0 + tile_w])
                tensor = torch.from_numpy(patch.transpose(2, 0, 1))
                tensor = tensor.unsqueeze(0).to(device="cuda", dtype=dtype)
                with torch.inference_mode():
                    out = model(tensor)
                # spandrel marks its models with @inference_mode, so the result
                # is an *inference tensor*: only out-of-place ops are legal on
                # it once we have left the block. Copying to CPU also gives us a
                # normal tensor, which matters for the fp32-only architectures
                # where .float() would otherwise be a no-op.
                out_np = out[0].detach().to(device="cpu", dtype=torch.float32)
                out_np = out_np.clamp(0.0, 1.0).numpy().transpose(1, 2, 0)
                blend_accumulate(
                    accumulator,
                    weight_sum,
                    out_np.astype("float32"),
                    x0 * scale,
                    y0 * scale,
                    overlap_out,
                    out_w,
                    out_h,
                )
                del tensor, out, out_np
        torch.cuda.empty_cache()

        merged = accumulator / np.maximum(weight_sum, 1e-6)[:, :, None]
        return np.clip(merged, 0.0, 1.0)

    # ------------------------------------------------------------------
    @modal.method()
    def run(self, image_bytes: bytes, **params) -> bytes:
        """de-JPEG? -> super-resolution -> requested output box -> PNG/JPEG."""
        import numpy as np

        from PIL import Image

        torch = self.torch_mod()

        model_key = str(params.get("model", "esrnet_x4"))
        dejpeg = bool(params.get("dejpeg", False))
        out_mode = str(params.get("out", "native"))
        tile = int(params.get("tile", 512))
        overlap = int(params.get("overlap", 64))
        half = bool(params.get("half", True))
        max_side = int(params.get("max_side", 4096))
        output = str(params.get("output", "png")).lower()
        quality = int(params.get("quality", 95))

        if out_mode not in OUT_CHOICES:
            raise ValueError(f"unknown out {out_mode!r}; expected {sorted(OUT_CHOICES)}")
        if output not in OUTPUT_CHOICES:
            raise ValueError(
                f"unknown output {output!r}; expected {sorted(OUTPUT_CHOICES)}"
            )
        if overlap >= tile:
            raise ValueError("overlap must be smaller than tile")

        source = Image.open(io.BytesIO(image_bytes))
        source.load()
        source = source.convert("RGB")
        source_size = source.size

        work = source
        if max(work.size) > max_side:
            ratio = max_side / max(work.size)
            work = work.resize(
                (max(1, round(work.width * ratio)), max(1, round(work.height * ratio))),
                Image.LANCZOS,
            )
        arr = np.asarray(work, dtype="float32") / 255.0
        print(
            f"[run] in={source_size} work={work.size} model={model_key} "
            f"dejpeg={dejpeg} tile={tile}/{overlap} half={half}",
            flush=True,
        )

        if dejpeg:
            dejpeg_model, dejpeg_half = self.get_model(DEJPEG_MODEL, half)
            arr = self.tiled(dejpeg_model, arr, tile, overlap, dejpeg_half, torch)
        sr_model, sr_half = self.get_model(model_key, half)
        arr = self.tiled(sr_model, arr, tile, overlap, sr_half, torch)

        result = Image.fromarray(
            np.clip(arr * 255.0, 0.0, 255.0).astype("uint8"), "RGB"
        )
        native_size = result.size
        target = resolve_output_size(out_mode, native_size, source_size)
        if result.size != target:
            result = result.resize(target, Image.LANCZOS)

        buffer = io.BytesIO()
        if output == "jpeg":
            result.save(buffer, format="JPEG", quality=int(clamp(quality, 70, 100)))
        else:
            result.save(buffer, format="PNG", optimize=True)
        payload = buffer.getvalue()
        print(
            f"[run] native={native_size} out={result.size} format={output} "
            f"bytes={len(payload)}",
            flush=True,
        )
        return payload

    # ------------------------------------------------------------------
    @modal.fastapi_endpoint(method="POST", docs=True)
    async def web(
        self,
        request: fastapi.Request,
        token: str = "",
        model: str = "esrnet_x4",
        dejpeg: bool = False,
        out: str = "native",
        tile: int = 512,
        overlap: int = 64,
        half: bool = True,
        max_side: int = 4096,
        output: str = "png",
        quality: int = 95,
    ) -> fastapi.Response:
        """POST raw image bytes -> restored image. Auth via the `token` query param."""
        import secrets as _secrets

        expected = os.environ.get("PHOTOREAL_TOKEN", "")
        if not expected:
            return fastapi.Response(
                status_code=500, content="PHOTOREAL_TOKEN is not configured"
            )
        if not _secrets.compare_digest(token, expected):
            return fastapi.Response(status_code=401, content="unauthorized")

        image_bytes = await request.body()
        if not image_bytes:
            return fastapi.Response(status_code=400, content="empty request body")
        if model not in MODELS:
            return fastapi.Response(
                status_code=400,
                content=f"unknown model {model!r}; expected {sorted(MODELS)}",
            )
        if out not in OUT_CHOICES:
            return fastapi.Response(
                status_code=400, content=f"unknown out {out!r}; expected {list(OUT_CHOICES)}"
            )

        params: RestoreRequest = {
            "model": model,
            "dejpeg": bool(dejpeg),
            "out": out,
            "tile": max(128, min(1024, int(tile))),
            "overlap": max(0, min(256, int(overlap))),
            "half": bool(half),
            "max_side": max(512, min(8192, int(max_side))),
            "output": output,
            "quality": quality,
        }
        try:
            payload = self.run.local(image_bytes, **params)
        except Exception as exc:  # pragma: no cover - container only
            import traceback

            traceback.print_exc()
            return fastapi.Response(
                status_code=500,
                content=f"restore failed: {type(exc).__name__}: {exc}"[:800],
            )
        media_type = "image/jpeg" if str(output).lower() == "jpeg" else "image/png"
        return fastapi.Response(content=payload, media_type=media_type)

