"""Load and run TEM-XL/2 class-conditional ImageNet image generation on the GPU.

``import`` stays fast: ``torch``, ``diffusers`` and ``PIL`` are imported inside
functions. The blocking load (weights, VAE) and each generation (Langevin sampling
plus VAE decode) run in a worker thread via :func:`asyncio.to_thread`; one
generation runs at a time per :class:`Tem` (an :class:`asyncio.Lock` guards
inference).

The TEM model code (``tem.py``, github.com/int-lee/TEM at a pinned commit, no
upstream license) is never part of this repository. ``load`` checks its SHA-256,
then imports it from ``<folder>/code/tem.py`` by file path with importlib — never
by adding the code directory to ``sys.path``.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import os
import secrets
import sys
from pathlib import Path
from typing import Any

CHECKPOINT_FILE = "TEM-XL-2_imagenet256_ema.pth"
CHECKPOINT_SHA256 = "02eee5f8d90a633055ae0441559ee5ae89928bc1cb4dfa931ae3bae2ba55e4f8"
TEM_SHA256 = "6de9611ef395fd8e8995a41477215271934d61938835dacd0966132417b6124f"
CODE_DIR = "code"
VAE_DIR = "vae"

# The old service's sampling constants, kept verbatim.
VAE_SCALE = 0.18215
LATENT_SIZE, LATENT_CHANNELS = 32, 4
NOISE_STD, CLIP_NORM = 0.05, 100.0  # the paper's values for 256 px
STEPS, STEP_SIZE = 60, 500.0
NUM_CLASSES = 1000

EXAMPLE_CLASS_IDS = (207, 933, 779)  # golden retriever, school bus, volcano


def _class_names() -> list[str]:
    """The 1000 ImageNet class names, in label order (ids always work as a fallback)."""
    try:
        from torchvision.models._meta import _IMAGENET_CATEGORIES

        names = list(_IMAGENET_CATEGORIES)
    except Exception:
        return [f"class {i}" for i in range(NUM_CLASSES)]
    if len(names) != NUM_CLASSES:
        raise RuntimeError(f"expected {NUM_CLASSES} ImageNet class names, got {len(names)}")
    return names


def _resolve_class(prompt: str, classes: list[str]) -> int:
    """The class id for a numeric id 0 to 999 or a class label, matched case-insensitively.

    A label matches one comma part exactly first, else the one class that contains
    the text. 0 or several matches is a :class:`ValueError`.
    """
    text = prompt.strip()
    if text.isascii() and text.isdigit():
        class_id = int(text)
        if class_id < len(classes):
            return class_id
        raise ValueError(f"class id must be 0 to {len(classes) - 1}")

    needle = text.lower()
    exact = [
        i
        for i, name in enumerate(classes)
        if needle in {part.strip().lower() for part in name.split(",")}
    ]
    found = exact or [i for i, name in enumerate(classes) if needle and needle in name.lower()]
    examples = ", ".join(f"{i} ({classes[i]})" for i in EXAMPLE_CLASS_IDS)
    if not found:
        raise ValueError(
            "TEM is class-conditional: the prompt must be one of the 1000 ImageNet classes "
            f"or a class id 0 to 999, not free text. Examples: {examples}.",
        )
    if len(found) > 1:
        listed = ", ".join(classes[i] for i in found[:5])
        raise ValueError(
            f"{prompt!r} matches {len(found)} ImageNet classes ({listed}, ...); "
            "send the numeric class id instead.",
        )
    return found[0]


def _load_blocking(folder: Path) -> tuple[tuple[Any, Any], list[str]]:
    """Blocking load of the TEM model and VAE from the downloaded weights folder."""
    import torch
    from diffusers import AutoencoderKL

    code_path = folder / CODE_DIR / "tem.py"
    if not code_path.is_file():
        raise FileNotFoundError(f"model code missing: {CODE_DIR}/tem.py is not under {folder}")
    checkpoint = folder / CHECKPOINT_FILE
    if not checkpoint.is_file():
        raise FileNotFoundError(f"weights missing: {CHECKPOINT_FILE} is not under {folder}")

    # Re-check both hashes before importing the code or reading the checkpoint.
    with code_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != TEM_SHA256:
            raise RuntimeError("tem.py does not match the published SHA-256; download it again")
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise RuntimeError(
                "the TEM checkpoint does not match the published SHA-256; download it again"
            )

    if not torch.cuda.is_available():
        raise RuntimeError("TEM needs an NVIDIA GPU (CUDA is unavailable)")

    vae_dir = folder / VAE_DIR
    vae_ok = (vae_dir / "config.json").is_file() and (
        (vae_dir / "diffusion_pytorch_model.safetensors").is_file()
        or (vae_dir / "diffusion_pytorch_model.bin").is_file()
    )
    if not vae_ok:
        raise FileNotFoundError("weights missing: the VAE files are not under the model folder")

    # Import the pinned model code from its file path (never add the folder to sys.path).
    spec = importlib.util.spec_from_file_location("scuti_img_tem.tem", code_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import the TEM model code from {code_path}")
    tem_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tem_module  # dataclasses look their module up while it is imported
    spec.loader.exec_module(tem_module)

    data = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = {key.removeprefix("module."): value for key, value in data["ema_model_state_dict"].items()}
    heads = tuple(data["head_layers"]) if data.get("head_layers") is not None else None
    model = tem_module.build_tem(
        "XL",
        input_size=LATENT_SIZE,
        in_channels=LATENT_CHANNELS,
        num_classes=state["y_embedder.embedding_table.weight"].shape[0],
        patch_size=2,
        num_energy_heads=3,
        head_layers=heads,
    )
    model.load_state_dict(state)
    model = model.to("cuda").eval().requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(str(vae_dir), local_files_only=True).to("cuda").eval().requires_grad_(False)
    return (model, vae), _class_names()


def _generate_blocking(model: Any, vae: Any, class_id: int, seed: int | None) -> bytes:
    """Blocking Langevin sampling and VAE decode; returns 256x256 PNG bytes."""
    import numpy as np
    import torch
    from PIL import Image

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(secrets.randbelow(2**32) if seed is None else seed)
    x = torch.randn(1, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE, device=dev, generator=gen)
    label = torch.tensor([class_id], device=dev)
    for step in range(STEPS):
        x.requires_grad_(True)
        if step < STEPS - 1:  # the last step is noise-free
            x = x + torch.randn(x.shape, device=dev, generator=gen) * NOISE_STD
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            energy = model(x, label)
        grad = torch.autograd.grad(energy.sum(), x)[0]
        x = x - STEP_SIZE * grad
        norm = x.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        x = (x * torch.clamp(CLIP_NORM / norm, max=1.0)).detach()
    with torch.no_grad():
        pixels = (vae.decode(x / VAE_SCALE).sample * 127.5 + 128.0).clamp(0, 255)
    array = pixels[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buffer, "PNG")
    return buffer.getvalue()


class Tem:
    """One loaded TEM model that makes one 256x256 PNG for an ImageNet class at a time."""

    def __init__(
        self,
        model: Any,
        vae: Any,
        classes: tuple[str, ...],
    ) -> None:
        self._model = model
        self._vae = vae
        self._classes = classes
        self._lock = asyncio.Lock()
        self._unloaded = False

    @property
    def classes(self) -> tuple[str, ...]:
        """The 1000 ImageNet class names, in label order."""
        return self._classes

    @classmethod
    async def load(cls, folder: str | os.PathLike, build: str = "ema") -> "Tem":
        """Load the downloaded TEM weights and VAE in ``folder`` onto the GPU.

        Raises :class:`ValueError` for an unknown build, :class:`FileNotFoundError`
        when the checkpoint, model code or VAE files are missing, and
        :class:`RuntimeError` when no NVIDIA GPU is available or a SHA-256 does not
        match. Returns a fresh :class:`Tem`.
        """
        from .download import BUILDS

        if build not in BUILDS:
            raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
        folder = Path(folder)
        try:
            (model, vae), names = await asyncio.to_thread(_load_blocking, folder)
        except (ValueError, FileNotFoundError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError("TEM failed to load") from exc
        return cls(model, vae, tuple(names))

    async def generate(self, prompt: str, *, n: int = 1, seed: int | None = None) -> list[bytes]:
        """Make ``n`` 256x256 PNGs for ``prompt`` (a class label or id 0 to 999).

        ``n`` must be 1 to 4. When ``seed`` is ``None`` each image gets fresh noise;
        otherwise image ``i`` uses ``seed + i``. One generation runs at a time.
        """
        if self._unloaded:
            raise RuntimeError("TEM is not loaded; call load() first")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string: an ImageNet class label or id 0 to 999")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 4:
            raise ValueError("n must be an integer between 1 and 4")
        class_id = _resolve_class(prompt, list(self._classes))

        async with self._lock:
            if self._unloaded:
                raise RuntimeError("TEM is not loaded; call load() first")
            images: list[bytes] = []
            for i in range(n):
                image_seed = None if seed is None else seed + i
                try:
                    images.append(
                        await asyncio.to_thread(_generate_blocking, self._model, self._vae, class_id, image_seed)
                    )
                except Exception as exc:
                    raise RuntimeError("TEM generation failed") from exc
            return images

    async def unload(self) -> None:
        """Drop the model and free GPU memory. Calls on the instance afterwards raise
        :class:`RuntimeError`."""
        async with self._lock:  # wait for a running generation
            self._unloaded = True
            self._model = None
            self._vae = None
        import torch

        torch.cuda.empty_cache()
