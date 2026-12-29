"""Reference upscale mode: what each refine tile is given.

Runs the real refine_tiled with a stand-in sampler. Needs torch, no ComfyUI,
checkpoints or GPU.

    python tests/_reference_torch_test.py
"""

import os
import sys
import types

try:
    import torch
except ImportError:
    print("SKIP: needs torch")
    sys.exit(0)

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Nested:
    def __init__(self, tensors):
        self.tensors = tuple(tensors)

    def to(self, *a, **k):
        return self


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    parent, _, leaf = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], leaf, m)


SEEN = []


class Guider:
    model_patcher = None

    def __init__(self, model):
        pass

    def inner_set_conds(self, conds):
        self.cond = conds["positive"]

    def sample(self, noise, latent, sampler, sigmas, denoise_mask=None, **k):
        SEEN.append((latent.tensors[0].clone(), self.cond, denoise_mask))
        return latent


stub("comfy")
stub("comfy.model_management", intermediate_device=lambda: "cpu",
     soft_empty_cache=lambda: None)
stub("comfy.nested_tensor", NestedTensor=Nested)
stub("comfy.samplers", CFGGuider=Guider)
stub("comfy.utils", PROGRESS_BAR_ENABLED=False)
stub("latent_preview", prepare_callback=lambda *a: None)
stub("h3mc_ref")
sys.modules["h3mc_ref"].__path__ = [_PKG]
from h3mc_ref.chain_upscale import refine_tiled  # noqa: E402

T, LH, LW = 37, 30, 54


def field(h, w):
    """A latent whose every cell says where in the picture it is, 0 to 1."""
    y = ((torch.arange(h) + 0.5) / h).view(1, 1, 1, h, 1).expand(1, 12, T, h, w)
    x = ((torch.arange(w) + 0.5) / w).view(1, 1, 1, 1, w).expand(1, 12, T, h, w)
    return torch.cat((y, x), dim=1).contiguous()


def run(budget, reference=True, held=None):
    SEEN.clear()
    low = field(LH, LW)
    picture = {"kind": "image", "latent": torch.zeros(1, 24, 1, 8, 8),
               "latent_h": 8, "latent_w": 8}
    sound = {"kind": "audio", "ref_audio_t": 4,
             "audio_latent": torch.zeros(1, 32, 2, 4)}
    cond = [[torch.zeros(1, 5, 8), {"minimax_refs": [picture, sound]}]]
    big = field(LH * 2, LW * 2)
    out = refine_tiled(object(), cond, "euler", torch.tensor([0.8, 0.5, 0.0]),
                       big, torch.zeros(1, 32, 2, 207), 1, 2, 30, 7, budget,
                       64, 256, held=held,
                       **({"reference": low} if reference else {}))
    assert cond[0][1]["minimax_refs"] == [picture, sound], "cond was changed"
    return big, out


for budget in (80000, 34000):
    big, out = run(budget)
    assert torch.allclose(out, big, atol=1e-4)
    tiles = len(SEEN) // 2
    assert (tiles > 1) == (budget == 34000), tiles
    for video, cond, _ in SEEN:
        refs = cond[0][1]["minimax_refs"]
        assert [r["kind"] for r in refs] == ["image", "video", "audio"]
        ref = refs[1]
        part = ref["latent"]
        assert tuple(part.shape[2:]) == (T, ref["latent_h"], ref["latent_w"])
        assert ref["latent_t"] == T and ref["ref_audio_t"] == 0
        assert ref["latent_h"] % 2 == 0 and ref["latent_w"] % 2 == 0
        assert ref["latent_h"] * 2 == video.shape[3]
        assert ref["latent_w"] * 2 == video.shape[4]
        # same place in the picture: both average to the same position
        for a in (0, 12):
            assert abs(float(part[:, a].mean() - video[:, a].mean())) < 1e-4
    print("ok: %d tile(s), each with its own part of the low-res clip" % tiles)

run(80000, reference=False)
assert all(len(c[0][1]["minimax_refs"]) == 2 for _, c, _ in SEEN)
print("ok: without a reference nothing is added")

held = torch.full((1, 24, 7, LH * 2, LW * 2), 9.0)
_, out = run(34000, held=held)
assert bool((out[:, :, :7] == 9).all()) and float(out[:, :, 7:].max()) < 2
assert all(float(m.tensors[0][:, :, :7].max()) == 0 for _, _, m in SEEN)
print("ok: a continued clip keeps its held frames")

try:
    refine_tiled(object(), [[torch.zeros(1, 1, 8), {}]], "euler",
                 torch.tensor([0.8, 0.0]), field(60, 108),
                 torch.zeros(1, 32, 2, 207), 1, 1, 0, 7, 80000, 64, 256,
                 reference=field(LH, LW)[:, :, :20])
    raise AssertionError("a reference of another length must stop")
except ValueError as error:
    assert "low-res clip" in str(error)
print("reference upscale test passed")
