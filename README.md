# scuti_img_tem

TEM image generation as a library: load local TEM-XL/2 weights and make 256x256 PNGs
for one of the 1000 ImageNet classes ("volcano", "golden retriever") on an **NVIDIA
GPU**. No web server, no tokens, no settings — other projects install it and call it.

TEM (Transformer Energy Model) is class-conditional: you name one of the 1000
ImageNet classes, it runs Langevin sampling in the Stable Diffusion VAE latent space
and decodes one 256x256 image. **There are no text prompts.** Each instance makes one
generation at a time (about 4 GB of GPU memory, ~7 s per image on an RTX 4050).

The TEM model code (`tem.py`, github.com/int-lee/TEM at a pinned commit, no stated
license) is never stored in this repository. `download()` fetches it and the weights,
each checked by SHA-256; `load()` re-checks the hashes before the code is imported or
the checkpoint is read.

## Install

```bash
uv add "scuti-img-tem @ git+https://github.com/ScutiModelLibraries/scuti_img_tem.git"
```

Torch must come from the CUDA 12.6 index, or you get a CPU-only build. These two
blocks do **not** carry over to a project that installs this library, so repeat them
in the consuming project's `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
torchvision = { index = "pytorch-cu126" }
```

## Example

```python
import asyncio

from scuti_img_tem import DEFAULT_BUILD, download, Tem

async def main() -> None:
    await download("tem-weights", DEFAULT_BUILD)
    tem = await Tem.load("tem-weights")
    pngs = await tem.generate("volcano", n=1, seed=42)
    print(len(pngs), "images, first is", len(pngs[0]), "bytes of PNG")
    await tem.unload()

asyncio.run(main())
```

## Interface

`BUILDS = ("ema",)` and `DEFAULT_BUILD = "ema"`.

```python
await download(folder, build=DEFAULT_BUILD)
```

Fetch `folder/TEM-XL-2_imagenet256_ema.pth`, `folder/code/tem.py` and
`folder/vae/{config.json, diffusion_pytorch_model.safetensors}`, then return
`Path(folder)`. `build` must be one of `BUILDS` (else `ValueError`). Each file is
streamed to a `.part` file and moved into place on success; a SHA-256 mismatch removes
the file and raises `RuntimeError`. Existing files are skipped.

```python
tem = await Tem.load(folder, build=DEFAULT_BUILD)
tem.classes  # -> tuple of the 1000 ImageNet class names
pngs = await tem.generate(prompt, *, n=1, seed=None)   # -> list[bytes] of 256x256 PNGs
await tem.unload()
```

`load()` raises `ValueError` for an unknown `build`, `FileNotFoundError` when the
checkpoint, model code or VAE files are missing, and `RuntimeError` when no NVIDIA GPU
is available or a SHA-256 does not match. `generate()` takes a class label or a class
id 0 to 999 (`ValueError` when none or several classes match), `n` between 1 and 4
(`seed` makes image *i* use `seed + i`, else fresh noise per image), and returns one
PNG per image. `unload()` drops the model and frees GPU memory; calls afterwards raise
`RuntimeError`. Calls on one instance run one at a time.

## Notes

- ImageNet classes only, 256x256 only (the authors published no 512 checkpoint).
- Each call starts from fresh noise (no shared replay buffer), so images can differ
  from the paper's FID setup.
