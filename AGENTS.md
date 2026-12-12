# scuti_img_tem

TEM-XL/2 class-conditional ImageNet image generation library (NVIDIA GPU). Load local
TEM weights and make 256x256 PNGs for one of the 1000 ImageNet classes on the GPU.
No web server, admin page, tokens, settings files or Docker. Other projects install it
and call it.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src
  layout; only the dependencies this task names. Torch comes from the CUDA 12.6 index
  (`[[tool.uv.index]]` + `[tool.uv.sources]`), which must also be shown in the README.
- `src/scuti_img_tem/__init__.py` — exports the public names (`__all__`); code lives in
  `download.py` and `model.py` beside it
- `README.md` — what it does, how to install with `uv add`, one runnable asyncio example
- `AGENTS.md` and `CLAUDE.md` (exactly `@AGENTS.md`); `CHANGELOG.md` with the `0.1.0`
  entry
- `LICENSE` and `.gitignore` stay as they are

## Rules

- Public calls that load, infer or download are `async`. Run blocking work (the weight
  load, each generation) with `asyncio.to_thread`.
- A `Tem` instance guards inference with one `asyncio.Lock`, so calls on it run one at a
  time.
- Import heavy model packages (`torch`, `diffusers`, `PIL`) inside functions, so
  importing the package stays fast.
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights or
  model code, `RuntimeError` the engine failed (no GPU, hash mismatch). Messages hold no
  secrets. Chain the cause.
- No shared base package and no imports from LocalRouter.
- `tem.py` (github.com/int-lee/TEM, no upstream license) is never stored in this
  repository. `download` fetches it into `folder/code/` and `load` imports it from that
  path with importlib — never by adding the code directory to `sys.path`. Both the
  checkpoint and `tem.py` are checked by SHA-256 in `download` and again in `load`.
- `download(folder, build)` has no `client` argument. The VAE comes from Hugging Face
  via `huggingface_hub.snapshot_download` inside `asyncio.to_thread`; the checkpoint and
  `tem.py` come from their URLs, streamed to a `.part` file then `os.replace`d, with
  `follow_redirects=True`.

## Do not

Write or run tests, commit, create a branch or worktree, or touch files outside this
library.
