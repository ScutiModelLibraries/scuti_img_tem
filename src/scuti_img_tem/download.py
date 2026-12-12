"""Download the TEM-XL/2 checkpoint, model code and VAE into a folder."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

from .model import (
    CHECKPOINT_FILE,
    CHECKPOINT_SHA256,
    CODE_DIR,
    TEM_SHA256,
    VAE_DIR,
)

# TEM model code (github.com/int-lee/TEM, no upstream license): fetched at a pinned
# commit and checked by SHA-256. Never stored in this repository.
TEM_URL = "https://raw.githubusercontent.com/int-lee/TEM/7e28035f522882e7acf0aed6d04f65604945e41f/tem.py"

# TEM-XL/2 ImageNet EMA checkpoint published by the authors on Google Drive.
CHECKPOINT_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1xBJOjGM-Wrdr-hEUNAdLt9Kj__TKzLHs&export=download&confirm=t"
)

# Stable Diffusion VAE (MSE) that decodes the 32x32x4 latents into a 256x256 image.
VAE_REPO = "stabilityai/sd-vae-ft-mse"
VAE_REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"
VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")

BUILDS = ("ema",)
DEFAULT_BUILD = "ema"


async def download(folder: str | os.PathLike, build: str = DEFAULT_BUILD) -> Path:
    """Download the TEM weights and model code into ``folder``.

    Saves ``folder/TEM-XL-2_imagenet256_ema.pth``, ``folder/code/tem.py`` and
    ``folder/vae/{config.json,diffusion_pytorch_model.safetensors}``, then returns
    ``Path(folder)``. ``build`` must be one of :data:`BUILDS` (else
    :class:`ValueError`).

    Each HTTP file is streamed to a ``.part`` file in chunks (writes off the event
    loop) and moved into place with :func:`os.replace`; a hash mismatch removes the
    file and raises :class:`RuntimeError`. Files already present are skipped.
    """
    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    await _download_file(CHECKPOINT_URL, folder / CHECKPOINT_FILE, CHECKPOINT_SHA256)
    await _download_file(TEM_URL, folder / CODE_DIR / "tem.py", TEM_SHA256)
    try:
        await asyncio.to_thread(_download_vae, folder)
    except Exception as exc:
        raise RuntimeError("download of the VAE failed") from exc
    return folder


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


async def _download_file(url: str, target: Path, expected_sha256: str) -> None:
    import httpx

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and await asyncio.to_thread(_sha256, target) == expected_sha256:
        return
    part = target.with_name(target.name + ".part")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            async with client.stream("GET", url, follow_redirects=True) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise RuntimeError(
                        f"download of {target.name} failed: "
                        f"{exc.response.status_code} {exc.response.reason_phrase}"
                    ) from exc
                with part.open("wb") as handle:
                    async for chunk in response.aiter_bytes():
                        await asyncio.to_thread(handle.write, chunk)
        if await asyncio.to_thread(_sha256, part) != expected_sha256:
            raise RuntimeError(
                f"{target.name} does not match the published SHA-256; download it again"
            )
        os.replace(part, target)
    except Exception as exc:
        try:
            part.unlink()
        except OSError:
            pass
        raise RuntimeError(f"download of {target.name} failed") from exc


def _download_vae(folder: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        VAE_REPO,
        revision=VAE_REVISION,
        local_dir=str(folder / VAE_DIR),
        allow_patterns=list(VAE_FILES),
    )
