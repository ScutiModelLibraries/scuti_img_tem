import asyncio
import hashlib
import sys
import types
from pathlib import Path

import httpx
import pytest

import scuti_img_tem
from scuti_img_tem import Tem, model

download_module = sys.modules["scuti_img_tem.download"]

# A dataclass needs its module to be registered while it is imported.
TEM_CODE = b"""
from dataclasses import dataclass

@dataclass
class Net:
    size: int = 1
    def load_state_dict(self, state): pass
    def to(self, device): return self
    def eval(self): return self
    def requires_grad_(self, flag): return self

def build_tem(*args, **kwargs):
    return Net()
"""
CHECKPOINT = b"weights"


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    for module in (model, download_module):
        monkeypatch.setattr(module, "TEM_SHA256", hashlib.sha256(TEM_CODE).hexdigest())
        monkeypatch.setattr(module, "CHECKPOINT_SHA256", hashlib.sha256(CHECKPOINT).hexdigest())

    def handler(request):
        return httpx.Response(200, content=TEM_CODE if request.url.path.endswith("tem.py") else CHECKPOINT)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    def snapshot_download(repo, *, local_dir, allow_patterns, **kw):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        for name in allow_patterns:
            (Path(local_dir) / name).write_bytes(b"x")

    class Vae:
        @classmethod
        def from_pretrained(cls, *a, **kw):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def requires_grad_(self, flag):
            return self

    state = {"module.y_embedder.embedding_table.weight": types.SimpleNamespace(shape=(1001,))}
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
        load=lambda *a, **kw: {"ema_model_state_dict": state},
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)))
    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(AutoencoderKL=Vae))
    monkeypatch.setitem(sys.modules, "torchvision", None)  # class names fall back to "class N"


def test_download_load_and_generate(monkeypatch, tmp_path):
    seeds = []
    monkeypatch.setattr(model, "_generate_blocking", lambda m, v, cls, seed: seeds.append((cls, seed)) or b"png")

    async def go():
        with pytest.raises(FileNotFoundError):
            await Tem.load(tmp_path)
        folder = await scuti_img_tem.download(tmp_path)
        assert (folder / "code" / "tem.py").read_bytes() == TEM_CODE
        # a damaged file is fetched again
        (folder / model.CHECKPOINT_FILE).write_bytes(b"broken")
        with pytest.raises(RuntimeError):
            await Tem.load(folder)
        await scuti_img_tem.download(folder)
        tem = await Tem.load(folder)
        assert await tem.generate("207", n=2, seed=5) == [b"png", b"png"]
        assert seeds == [(207, 5), (207, 6)]
        for kwargs in ({"prompt": "a dog on a beach"}, {"prompt": "1", "n": 5}, {"prompt": " "}):
            with pytest.raises(ValueError):
                await tem.generate(**kwargs)
        await tem.unload()
        await tem.unload()
        with pytest.raises(RuntimeError):
            await tem.generate("1")

    asyncio.run(go())


def test_wrong_download_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(download_module, "CHECKPOINT_SHA256", "0" * 64)
    with pytest.raises(RuntimeError):
        asyncio.run(scuti_img_tem.download(tmp_path))
    assert not list(tmp_path.glob("*.pth*"))
