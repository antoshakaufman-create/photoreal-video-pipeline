"""
Photoreal finish pipeline for AI-generated images (Modal backend).

Two stages, one HTTP call, one resulting PNG:

  Stage 1 (GPU, SDXL img2img + ControlNet-Tile, tiled):
      Regenerates micro-texture and repairs over-smoothed / "waxy" AI areas
      while ControlNet-Tile keeps the composition and colour locked.
  Stage 2 (CPU, ffmpeg):
      The locally validated photoreal finish
      (lanczos -> yuv444p10le -> deband x2 -> cas -> vignette -> grain -> lut mask).

Deploy:
    modal deploy photoreal_app.py

Call:
    POST <url>  multipart/form-data
      file "image_bytes": the source image
      query "token":      shared secret (PHOTOREAL_TOKEN)

The endpoint always returns image/png. On internal failure it returns a
non-2xx status so the caller can fall back to the untouched original.
"""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
from typing import Annotated, Optional, TypedDict

import modal

APP_NAME = "photoreal-finish"

# ============================================================================
# Validated ffmpeg filter graph (identical to pipeline/filters/*_neutral.txt)
# ============================================================================
# NOTE: a literal ";" is the chain separator. A newline is NOT.
BASE_BODY = (
    "scale=iw:ih:flags=lanczos,format=yuv444p10le,"
    "deband=1thr=0.010:2thr=0.010:3thr=0.010:4thr=0.010:range=15:blur=1,"
    "deband=1thr=0.006:2thr=0.006:3thr=0.006:4thr=0.006:range=8:blur=0,"
    "cas=strength=0.35,vignette=PI/16"
)

# Luma of input 0 (the refinement) is kept, chroma of input 1 (the original) is
# re-attached. The diffusion re-renders texture but drifts colour, and the
# composition is pinned by ControlNet-Tile, so the original chroma lines up
# almost perfectly with the refined luma.
# NOTE: setsar=1 normalises the pixel-aspect ratio on both branches — mergeplanes
# rejects inputs whose SAR differs (the source PNG can carry a pHYs chunk while
# the refined PNG has none, giving 1:1 vs 0:1).
LOCK_GRAPH = (
    "[0:v]format=yuv444p10le,setsar=1,extractplanes=y[yr];"
    "[1:v]format=yuv444p10le,setsar=1,split=2[s1][s2];"
    "[s1]extractplanes=u[cu];"
    "[s2]extractplanes=v[cv];"
    "[yr][cu][cv]mergeplanes=0x001020:format=yuv444p10le[lk]"
)

FINISH_FILTER_NEUTRAL = (
    "[base]format=yuv444p10le,cas=strength=0.15,"
    "split=2[cA][cB];"
    "[cA]noise=c0s=14:c0f=u:all_seed=1111[g2];"
    "[cB][g2]lut2=c0=x+(y-x)*(0.92-0.80*min(1\\,max(0\\,(x-700)/280)))[out]"
)

# Base stage only -> passthrough, used when finish is disabled.
FINISH_FILTER_NONE = "[base]null[out]"

FINISH_FILTERS = {
    "neutral": FINISH_FILTER_NEUTRAL,
    "none": FINISH_FILTER_NONE,
}

# ============================================================================
# Models
# ============================================================================
SDXL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET_TILE_ID = "xinsir/controlnet-tile-sdxl-1.0"

PROMPT = (
    "RAW photograph, natural foliage, crisp leaf venation, fine botanical surface "
    "texture, sharp micro detail, realistic daylight, high dynamic range, "
    "8k detail, professional nature photography"
)
NEGATIVE_PROMPT = (
    "waxy, plastic, smooth, blurred, melted, smudged, painting, illustration, "
    "3d render, cartoon, oversaturated, deformed leaves, fused leaves, artifacts, "
    "oversharpened, hazy, low detail"
)

# ============================================================================
# Container image
# ============================================================================
CACHE_DIR = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "pillow",
        "numpy",
        "huggingface_hub[hf_transfer]",
        "fastapi[standard]",
        "python-multipart",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_DIR}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

hf_cache = modal.Volume.from_name("photoreal-hf-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


# ============================================================================
# Pure helpers (no torch / no modal) - unit-testable locally
# ============================================================================
def tile_starts(total: int, tile: int, overlap: int) -> list[int]:
    """Offset of every tile along one axis.

    Tiles are ``tile`` long. The number of tiles is the smallest one that still
    guarantees `overlap` shared pixels between neighbours, and the offsets are
    spread evenly so no two tiles are near-duplicates and no pixel is missed.
    """
    if tile <= 0:
        raise ValueError("tile must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if total <= tile:
        return [0]
    if overlap >= tile:
        raise ValueError("overlap must be smaller than tile")
    span = total - tile  # distance between the first and the last tile start
    stride = tile - overlap  # largest allowed step between two starts
    gaps = -(-span // stride)  # ceil division
    if gaps <= 1:
        return [0, span]
    step = span / gaps
    starts = [int(round(i * step)) for i in range(gaps + 1)]
    starts[0], starts[-1] = 0, span
    # guard against rounding collisions
    deduped = [starts[0]]
    for value in starts[1:]:
        if value > deduped[-1]:
            deduped.append(value)
    return deduped


def feather_weights(length: int, overlap: int, left_edge: bool, right_edge: bool):
    """1-D blend weights for one tile: smoothstep ramps on non-border sides."""
    import numpy as np

    weights = np.ones(length, dtype="float32")
    if overlap > 0 and not left_edge:
        ramp = np.linspace(0.0, 1.0, overlap, dtype="float32")
        weights[:overlap] = ramp * ramp * (3.0 - 2.0 * ramp)
    if overlap > 0 and not right_edge:
        ramp = np.linspace(1.0, 0.0, overlap, dtype="float32")
        weights[-overlap:] = ramp * ramp * (3.0 - 2.0 * ramp)
    return weights


def blend_accumulate(
    accumulator,
    weight_sum,
    tile_rgb,
    x0: int,
    y0: int,
    overlap: int,
    full_w: int,
    full_h: int,
) -> None:
    """Feather ``tile_rgb`` into the running accumulator (in place)."""
    import numpy as np

    h, w = tile_rgb.shape[:2]
    wx = feather_weights(w, overlap, left_edge=(x0 == 0), right_edge=(x0 + w >= full_w))
    wy = feather_weights(h, overlap, left_edge=(y0 == 0), right_edge=(y0 + h >= full_h))
    mask = wy[:, None] * wx[None, :]
    accumulator[y0 : y0 + h, x0 : x0 + w] += tile_rgb * mask[:, :, None]
    weight_sum[y0 : y0 + h, x0 : x0 + w] += mask


def round_to_multiple(value: int, multiple: int = 8) -> int:
    """Largest multiple of ``multiple`` that is <= value (and >= multiple)."""
    result = max(multiple, (value // multiple) * multiple)
    return result


def build_filter_graph(
    finish: str = "neutral", vignette: bool = True, input_label: str = "[0:v]"
) -> str:
    """Assemble the ffmpeg filtergraph with the literal ';' chain separator.

    ``input_label`` is the stream the base stage consumes: ``[0:v]`` for a plain
    run, ``[lk]`` when a colour lock is prepended in front of it.
    """
    if finish not in FINISH_FILTERS:
        raise ValueError(f"unknown finish {finish!r}; expected one of {sorted(FINISH_FILTERS)}")
    body = BASE_BODY
    if not vignette:
        body = body.replace(",vignette=PI/16", "")
    base = f"{input_label}{body}[base]"
    return base + ";" + FINISH_FILTERS[finish]


def ffmpeg_finish(
    png_bytes: bytes,
    finish: str = "neutral",
    vignette: bool = True,
    lock_source_png: Optional[bytes] = None,
    timeout: int = 180,
) -> bytes:
    """Run the photoreal finish over ``png_bytes`` and return PNG bytes.

    With ``lock_source_png`` set, input 1 supplies the chroma planes so the
    result keeps the original colour while the refinement keeps its new luma.
    """
    input_label = "[lk]" if lock_source_png else "[0:v]"
    graph = build_filter_graph(finish=finish, vignette=vignette, input_label=input_label)
    with tempfile.TemporaryDirectory() as work_dir:
        src = os.path.join(work_dir, "src.png")
        dst = os.path.join(work_dir, "dst.png")
        with open(src, "wb") as handle:
            handle.write(png_bytes)
        command = ["ffmpeg", "-y", "-v", "error", "-i", src]
        if lock_source_png:
            lock_path = os.path.join(work_dir, "lock.png")
            with open(lock_path, "wb") as handle:
                handle.write(lock_source_png)
            command += ["-i", lock_path]
            graph = LOCK_GRAPH + ";" + graph
        command += [
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-update",
            "1",
            "-compression_level",
            "3",
            dst,
        ]
        completed = subprocess.run(
            command, capture_output=True, timeout=timeout, check=False
        )
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", "replace")[-1500:]
            raise RuntimeError(f"ffmpeg finish failed (rc={completed.returncode}): {stderr}")
        with open(dst, "rb") as handle:
            return handle.read()


class FinishRequest(TypedDict, total=False):
    denoise: float
    steps: int
    tile: int
    overlap: int
    guidance: float
    cn_scale: float
    max_side: int
    finish: str
    vignette: bool
    color_lock: bool


# ============================================================================
# Modal class: the model is loaded once per container and stays warm
# ============================================================================
import fastapi  # noqa: E402  (container installs fastapi[standard])

DEFAULT_GPU = os.environ.get("PHOTOREAL_GPU", "A10G")
SCALEDOWN_SECONDS = int(os.environ.get("PHOTOREAL_SCALEDOWN", "300"))
CONTROLNET_SCALE = float(os.environ.get("PHOTOREAL_CONTROLNET_SCALE", "0.72"))

secret = modal.Secret.from_name("photoreal-finish", required_keys=["PHOTOREAL_TOKEN"])


def try_call_first(target, *method_names: str) -> Optional[str]:
    """Call the first of ``method_names`` that exists on ``target``.

    diffusers moves these helpers between the pipeline and its submodules across
    releases (e.g. ``pipe.enable_vae_tiling`` vs ``pipe.vae.enable_tiling``), so
    every optimisation is attempted defensively instead of assumed.
    """
    if target is None:
        return None
    for name in method_names:
        method = getattr(target, name, None)
        if callable(method):
            try:
                method()
                return name
            except Exception as exc:  # pragma: no cover - container only
                print(f"[warn] {type(target).__name__}.{name} failed: {exc}")
    return None


@app.cls(
    gpu=DEFAULT_GPU,
    timeout=15 * 60,
    scaledown_window=SCALEDOWN_SECONDS,
    volumes={CACHE_DIR: hf_cache},
    secrets=[secret],
)
class PhotorealFinisher:
    """Tiled SDXL refinement followed by the validated ffmpeg finish."""

    @modal.enter()
    def load(self) -> None:
        import torch
        from diffusers import (
            ControlNetModel,
            StableDiffusionXLControlNetImg2ImgPipeline,
            StableDiffusionXLImg2ImgPipeline,
        )

        self.torch = torch
        dtype = torch.float16
        self.use_controlnet = True
        try:
            controlnet = ControlNetModel.from_pretrained(
                CONTROLNET_TILE_ID, torch_dtype=dtype
            )
            self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                SDXL_ID,
                controlnet=controlnet,
                torch_dtype=dtype,
                add_watermarker=False,
            )
            print(f"[load] SDXL + ControlNet-Tile ready on {torch.cuda.get_device_name(0)}")
        except Exception as exc:  # pragma: no cover - container only
            print(f"[load] ControlNet unavailable ({exc}); falling back to plain img2img")
            self.use_controlnet = False
            self.pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                SDXL_ID, torch_dtype=dtype, add_watermarker=False
            )
        self.pipe.to("cuda")
        self._apply_optimisations()
        hf_cache.commit()

    def _apply_optimisations(self) -> None:
        """Best-effort performance flags; none of them may take the container down."""
        vae = getattr(self.pipe, "vae", None)
        tiling = try_call_first(self.pipe, "enable_vae_tiling") or try_call_first(
            vae, "enable_tiling"
        )
        slicing = try_call_first(self.pipe, "enable_vae_slicing") or try_call_first(
            vae, "enable_slicing"
        )
        attention = try_call_first(
            self.pipe, "enable_xformers_memory_efficient_attention"
        )
        try:
            self.pipe.set_progress_bar_config(disable=True)
        except Exception as exc:  # pragma: no cover - container only
            print(f"[warn] set_progress_bar_config failed: {exc}")
        print(
            f"[load] vae tiling={tiling or 'n/a'} slicing={slicing or 'n/a'} "
            f"attention={attention or 'default'}"
        )

    # ------------------------------------------------------------------
    def _working_size(self, width: int, height: int, max_side: int) -> tuple[int, int]:
        """Diffusion works on a size-capped copy; the result is scaled back later."""
        scale = min(1.0, max_side / max(width, height))
        return (
            round_to_multiple(max(8, int(width * scale))),
            round_to_multiple(max(8, int(height * scale))),
        )

    def _refine(self, pil_image, params: FinishRequest):
        """Tiled img2img refinement; returns (PIL image at original size, seed)."""
        import numpy as np
        from PIL import Image

        torch = self.torch
        denoise = float(params.get("denoise", 0.35))
        steps = int(params.get("steps", 30))
        tile = int(params.get("tile", 1024))
        overlap = int(params.get("overlap", 128))
        guidance = float(params.get("guidance", 5.0))
        cn_scale = float(params.get("cn_scale", 0.72))
        max_side = int(params.get("max_side", 2048))
        seed = params.get("seed")
        seed = (
            int(seed)
            if seed is not None
            else int(torch.randint(0, 2**31 - 1, (1,)).item())
        )

        original_size = pil_image.size
        work_size = self._working_size(*original_size, max_side)
        work = pil_image.convert("RGB").resize(work_size, Image.LANCZOS)
        width, height = work.size

        accumulator = np.zeros((height, width, 3), dtype="float32")
        weight_sum = np.zeros((height, width), dtype="float32")
        x_starts = tile_starts(width, tile, overlap)
        y_starts = tile_starts(height, tile, overlap)
        generator = torch.Generator(device="cuda").manual_seed(seed)

        tiles = 0
        for y0 in y_starts:
            for x0 in x_starts:
                tile_w = round_to_multiple(min(tile, width - x0))
                tile_h = round_to_multiple(min(tile, height - y0))
                patch = work.crop((x0, y0, x0 + tile_w, y0 + tile_h))
                call = {
                    "prompt": PROMPT,
                    "negative_prompt": NEGATIVE_PROMPT,
                    "image": patch,
                    "strength": denoise,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "generator": generator,
                }
                if self.use_controlnet:
                    call["control_image"] = patch
                    call["controlnet_conditioning_scale"] = cn_scale
                refined = self.pipe(**call).images[0]
                array = np.asarray(refined.convert("RGB"), dtype="float32") / 255.0
                blend_accumulate(
                    accumulator, weight_sum, array, x0, y0, overlap, width, height
                )
                tiles += 1
                del refined, array
                torch.cuda.empty_cache()

        merged = accumulator / np.maximum(weight_sum, 1e-6)[:, :, None]
        merged = np.clip(merged * 255.0, 0.0, 255.0).astype("uint8")
        result = Image.fromarray(merged, "RGB")
        if result.size != original_size:
            result = result.resize(original_size, Image.LANCZOS)
        print(
            f"[refine] tiles={tiles} work={work_size} out={result.size} seed={seed} "
            f"denoise={denoise} cn_scale={cn_scale} controlnet={self.use_controlnet}"
        )
        return result, seed

    # ------------------------------------------------------------------
    @modal.method()
    def run(self, image_bytes: bytes, **params) -> bytes:
        """Full pipeline: GPU refinement -> ffmpeg photoreal finish -> PNG bytes."""
        import io as _io

        from PIL import Image

        source = Image.open(_io.BytesIO(image_bytes))
        source.load()
        refined, seed = self._refine(source, params)

        buffer = _io.BytesIO()
        refined.save(buffer, format="PNG")
        refined_png = buffer.getvalue()

        finish = str(params.get("finish", "neutral"))
        vignette = bool(params.get("vignette", True))
        color_lock = bool(params.get("color_lock", True))
        output = str(params.get("output", "png")).lower()
        quality = int(params.get("quality", 95))
        lock_source = image_bytes if color_lock else None
        finished = ffmpeg_finish(
            refined_png, finish=finish, vignette=vignette, lock_source_png=lock_source
        )
        if output not in ("png", "jpeg"):
            raise ValueError(f"unknown output {output!r}; expected 'png' or 'jpeg'")
        if output == "jpeg":
            from PIL import Image as _Image

            finished_image = _Image.open(_io.BytesIO(finished)).convert("RGB")
            reencoded = _io.BytesIO()
            finished_image.save(
                reencoded, format="JPEG", quality=max(70, min(100, quality)), optimize=True
            )
            finished = reencoded.getvalue()
        print(
            f"[run] seed={seed} refined={len(refined_png)}B finished={len(finished)}B "
            f"finish={finish} vignette={vignette} color_lock={color_lock} output={output}"
        )
        return finished

    # ------------------------------------------------------------------
    @modal.fastapi_endpoint(method="POST", docs=True)
    async def web(
        self,
        request: fastapi.Request,
        token: str = "",
        denoise: float = 0.35,
        steps: int = 30,
        tile: int = 1024,
        overlap: int = 128,
        guidance: float = 5.0,
        cn_scale: float = 0.72,
        max_side: int = 4096,
        finish: str = "neutral",
        vignette: bool = True,
        color_lock: bool = True,
        output: str = "png",
        quality: int = 95,
        seed: Optional[int] = None,
    ) -> fastapi.Response:
        """POST raw image bytes -> finished PNG. Auth via the `token` query param."""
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
        if finish not in FINISH_FILTERS:
            return fastapi.Response(
                status_code=400,
                content=f"unknown finish {finish!r}; expected {sorted(FINISH_FILTERS)}",
            )

        params: FinishRequest = {
            "denoise": max(0.05, min(0.95, float(denoise))),
            "steps": max(4, min(80, int(steps))),
            "tile": max(256, min(1536, int(tile))),
            "overlap": max(0, min(256, int(overlap))),
            "guidance": max(1.0, min(12.0, float(guidance))),
            "cn_scale": max(0.0, min(1.5, float(cn_scale))),
            "max_side": max(512, min(8192, int(max_side))),
            "finish": finish,
            "vignette": bool(vignette),
            "color_lock": bool(color_lock),
            "output": output,
            "quality": quality,
            "seed": seed,
        }

        try:
            payload = self.run.local(image_bytes, **params)
        except Exception as exc:  # pragma: no cover - container only
            import traceback

            traceback.print_exc()
            return fastapi.Response(
                status_code=500,
                content=f"photoreal pipeline failed: {type(exc).__name__}: {exc}"[:800],
            )

        media_type = "image/png" if str(output).lower() != "jpeg" else "image/jpeg"
        return fastapi.Response(content=payload, media_type=media_type)
