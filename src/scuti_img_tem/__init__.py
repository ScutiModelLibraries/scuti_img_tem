"""scuti_img_tem: TEM-XL/2 class-conditional ImageNet image generation library (NVIDIA GPU).

``import scuti_img_tem`` stays fast: heavy packages are imported inside functions.
Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`, :func:`download` and
:class:`Tem`.

TEM (Transformer Energy Model) makes a 256x256 PNG for one of the 1000 ImageNet
classes by Langevin sampling in the Stable Diffusion VAE latent space, then a VAE
decode. One generation runs at a time per :class:`Tem`; calls on one instance are
serialized with an :class:`asyncio.Lock`.

The model code (github.com/int-lee/TEM at a pinned commit, no upstream license) is
never stored in this repository: :func:`download` fetches ``folder/code/tem.py`` and
checks its SHA-256, and :meth:`Tem.load` imports it from that path with importlib.
"""

from __future__ import annotations

from .download import BUILDS, DEFAULT_BUILD, download
from .model import Tem

__all__ = ["BUILDS", "DEFAULT_BUILD", "Tem", "download"]
