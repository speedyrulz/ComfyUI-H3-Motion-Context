"""The refine's tiles: what each one is given in Reference mode, that the
picture a normal run makes stays the same, and the retry with smaller tiles
after running out of graphics memory.

Runs the real refine_tiled with a stand-in sampler. Needs torch, no ComfyUI,
checkpoints or GPU.

    python tests/_reference_torch_test.py
"""

import os
import sys
import types
import weakref
from unittest.mock import patch

try:
    import torch
except ImportError:
    print("SKIP: needs torch")
    sys.exit(0)
torch.set_num_threads(1)    # other tests run beside this one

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
STAND_IN = [None]       # what the sampler does instead of nothing


class Guider:
    model_patcher = None

    def __init__(self, model):
        self.model = model

    def inner_set_conds(self, conds):
        self.cond = conds["positive"]

    def sample(self, noise, latent, sampler, sigmas, denoise_mask=None, **k):
        if STAND_IN[0] is not None:
            return STAND_IN[0](self, noise.tensors[0], latent, sigmas)
        SEEN.append((latent.tensors[0].clone(), self.cond, denoise_mask))
        return latent


class OutOfMemory(RuntimeError):
    pass


CLEARED = []            # once for every time the card was emptied
stub("comfy")
stub("comfy.model_management", intermediate_device=lambda: "cpu",
     soft_empty_cache=lambda: None, OOM_EXCEPTION=OutOfMemory,
     throw_exception_if_processing_interrupted=lambda: None,
     unload_all_models=lambda: CLEARED.append(1))
stub("comfy.nested_tensor", NestedTensor=Nested)
stub("comfy.samplers", CFGGuider=Guider)
stub("comfy.utils", PROGRESS_BAR_ENABLED=False)
stub("latent_preview", prepare_callback=lambda *a: None)
stub("h3mc_ref")
sys.modules["h3mc_ref"].__path__ = [_PKG]
from h3mc_ref import chain_upscale, vram  # noqa: E402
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


# ---------------------------------------------------------------------------
# the picture a normal run makes
# ---------------------------------------------------------------------------

def place(video):
    """(row, column) of a tile, read from the two channels the stand-in
    sampler leaves alone."""
    return (round(float(video[0, 0, -1, 0, 0]) * LH * 2 - 0.5),
            round(float(video[0, 12, -1, 0, 0]) * LW * 2 - 0.5))


def redraw(calls, before=None):
    """A sampler whose result depends on the noise, the sigma, the pinned
    pictures and where in its tile a cell is, so another cut of the picture
    gives another result. before(number of the call, guider, video, noise)
    runs first."""
    def sample(guider, noise, latent, sigmas):
        video = latent.tensors[0]
        h, w = video.shape[3:]
        calls.append((round(float(sigmas[0]), 2), *place(video), h, w))
        if before is not None:
            before(len(calls), guider, video, noise)
        out = video * 0.5 + float(sigmas[0]) * 0.3 * noise
        out += torch.arange(h).view(1, 1, 1, h, 1) * 0.01
        out += torch.arange(w).view(1, 1, 1, 1, w) * 0.001
        extra = guider.cond[0][1]
        for block in (extra.get("minimax_refs") or []) \
                + (extra.get("minimax_keyframes") or []):
            out += float(block["latent"].mean()) * 0.1
        out[:, [0, 12]] = video[:, [0, 12]]
        return Nested((out, latent.tensors[1]))
    return sample


def refine(before=None, budget=34000, kind="plain", **extra):
    """(result, calls) of one refine of a clip of three steps."""
    calls, options = [], {"video": field(LH * 2, LW * 2),
                          "sigmas": (0.8, 0.5, 0.25, 0.0)}
    cond = [[torch.zeros(1, 1, 8), {}]]
    if kind != "plain":
        cond[0][1]["minimax_keyframes"] = [{"latent": torch.cat(
            (field(LH * 2, LW * 2)[:, :12, :2],) * 2, dim=1)}]
        options["held"] = torch.full((1, 24, 7, LH * 2, LW * 2), 9.0)
    if kind == "reference":
        options["reference"] = field(LH, LW)
    options.update(extra)
    STAND_IN[0] = redraw(calls, before)
    try:
        out = refine_tiled(
            options.pop("model", None) or object(), cond, "euler",
            torch.tensor(options.pop("sigmas")), options.pop("video"),
            torch.zeros(1, 32, 2, 207), 1, 2, 30, 7, budget, 64, 256,
            **options)
    finally:
        STAND_IN[0] = None
    return out, calls


SPOTS = ((3, 7, 0, 0), (3, 8, 29, 53), (5, 20, 30, 54), (9, 36, 59, 107),
         (14, 12, 33, 60), (20, 30, 15, 27), (23, 9, 44, 50), (7, 25, 28, 90))


# (kind, its tiles, the value at each of SPOTS and the mean of the whole)
PINNED = (
    ("plain", [(0, 0, 60, 56), (0, 52, 60, 56)],
     (0.05467, 0.69389, 0.61975, 1.28364, 0.59915, 0.38646, 0.92162,
      0.54795, 0.61631)),
    ("continued", [(0, 0, 60, 56), (0, 52, 60, 56)],
     (0.14217, 0.78139, 0.70725, 1.37114, 0.68665, 0.47396, 1.00912,
      0.63545, 2.26743)),
    ("reference", [(0, 0, 60, 44), (0, 32, 60, 44), (0, 64, 60, 44)],
     (0.20374, 0.8335, 0.80914, 1.46357, 0.80915, 0.53554, 1.04062,
      0.72788, 2.32466)),
)


def test_a_normal_run_is_unchanged():
    """The values were written down before the retry was built. Nothing else
    notices when an update changes the picture of finished chains."""
    for kind, grid, values in PINNED:
        out, calls = refine(kind=kind)
        assert calls == [(sigma, *tile) for sigma in (0.8, 0.5, 0.25)
                         for tile in grid], (kind, calls)
        got = [float(out[(0, *spot)]) for spot in SPOTS] + [float(out.mean())]
        assert torch.allclose(torch.tensor(got), torch.tensor(values),
                              atol=1e-4), (kind, got)
        if kind != "plain":
            assert bool((out[:, :, :7] == 9).all())


# ---------------------------------------------------------------------------
# out of graphics memory: the step again, with smaller tiles
# ---------------------------------------------------------------------------

def fail_at(*numbers, error=OutOfMemory):
    def before(n, *_):
        if n in numbers:
            raise error("call %d" % n)
    return before


def smaller_budget(kind):
    """What the tiles of the first retry use, so a run with this budget
    gives the same tiles."""
    extra = ({"low_size": (LH, LW)} if kind == "reference" else {})
    steps = (LH * 2, LW * 2), T, 0 if kind == "plain" else 2, 64
    _, tokens = chain_upscale.refine_grid(*steps, 34000, 256, **extra)
    return chain_upscale.smaller_refine_grid(*steps, tokens, 256, **extra)[1]


def test_a_step_that_ran_out_of_memory_is_done_again_smaller():
    for kind in ("plain", "continued", "reference"):
        grid = refine(kind=kind)[1]
        grid = [c[1:] for c in grid[:len(grid) // 3]]
        small = smaller_budget(kind)
        want, less = refine(kind=kind, budget=small)
        less = [c[1:] for c in less[:len(less) // 3]]
        assert len(less) > len(grid), (grid, less)

        # the very first step: the same as with those tiles all along, so
        # the noise is the same too, cut at the new places
        told = []
        CLEARED.clear()
        out, calls = refine(fail_at(2), kind=kind,
                            smaller=lambda: told.append(1))
        assert torch.equal(out, want), kind
        assert calls == [(0.8, *tile) for tile in grid[:2]] + [
            (sigma, *tile) for sigma in (0.8, 0.5, 0.25) for tile in less]
        assert len(told) == len(CLEARED) == 1

        # the second step: the first is kept, and the rest continues from
        # its picture with the smaller tiles
        n = len(grid)
        out, calls = refine(fail_at(n + 2), kind=kind)
        assert calls == [(0.8, *tile) for tile in grid] \
            + [(0.5, *tile) for tile in grid[:2]] \
            + [(sigma, *tile) for sigma in (0.5, 0.25) for tile in less], calls
        first, _ = refine(kind=kind, sigmas=(0.8, 0.5))
        with patch.object(chain_upscale.ChainNoise, "_video",
                          lambda self, video: torch.zeros_like(video)):
            rest, _ = refine(kind=kind, video=first, budget=small,
                             sigmas=(0.5, 0.25, 0.0))
        assert torch.equal(out, rest), kind
        if kind != "plain":
            assert bool((out[:, :, :7] == 9).all()), "held frames stay exact"


def test_the_noise_is_the_same_picture_cut_again():
    full = chain_upscale.ChainNoise(1, 2, 30, 7)._video(field(LH * 2, LW * 2))
    cuts = []

    def before(n, guider, video, noise):
        r0, c0 = place(video)
        h, w = video.shape[3:]
        cuts.append(torch.equal(noise, full[:, :, :, r0:r0 + h, c0:c0 + w]))
        fail_at(2)(n)
    _, calls = refine(before)
    first = [c for c in calls if c[0] == 0.8]
    assert len(first) > 4 and all(cuts[:len(first)])


def test_other_errors_and_stop_are_not_tried_again():
    class Stopped(Exception):
        pass
    tried = []
    bug = ValueError("a real bug")

    def before(n, *_):
        tried.append(n)
        raise bug
    try:
        refine(before)
        raise AssertionError("the error is gone")
    except ValueError as error:
        assert error is bug and tried == [1]

    def stop():
        raise Stopped

    def count(n, *_):
        tried.append(n)
        fail_at(2)(n)
    del tried[:]
    CLEARED.clear()
    with patch.object(sys.modules["comfy.model_management"],
                      "throw_exception_if_processing_interrupted", stop):
        try:
            refine(count)
            raise AssertionError("Stop did nothing")
        except Stopped:
            assert tried == [1, 2] and not CLEARED


def test_the_memory_error_comes_out_when_nothing_smaller_is_left():
    raised, sizes = [], []

    def before(n, guider, video, noise):
        sizes.append(video.shape[3] * video.shape[4])
        raised.append(OutOfMemory("try %d" % n))
        raise raised[-1]
    told = []
    try:
        refine(before, smaller=lambda: told.append(1))
        raise AssertionError("the error is gone")
    except OutOfMemory as error:
        assert error is raised[-1]
    assert sizes == sorted(set(sizes), reverse=True), sizes
    assert 1 < len(raised) <= 8 and len(told) == len(raised) - 1
    assert chain_upscale.smaller_refine_grid(
        (LH * 2, LW * 2), T, 0, 64, sizes[-1] // 4 * T, 256) is None


def test_the_failed_step_lets_go_before_the_clean_up():
    """The errors are kept by the test, as a log or a debugger would, so
    only emptying their frames frees the tensors. The protection's model
    copy has to outlive the clean-up: dropped while loaded, its weights
    would stay on the card."""
    kept, tensors, models, seen = [], [], [], []

    class Copy:
        pass

    class Guard:
        def start(self, model, held):
            return model, held

        def tile(self, model, mask, *where):
            copy = Copy()
            models.append(weakref.ref(copy))
            return copy, mask

    def before(n, guider, video, noise):
        if n in (2, 5):
            tensors[:] = [weakref.ref(video), weakref.ref(noise)]
            kept.append(OutOfMemory("full"))
            raise kept[-1]

    def look(*_):
        seen.append(([ref() is None for ref in tensors],
                     models[-1]() is not None))
    with patch.object(vram, "between_steps", look), \
            patch.object(sys.modules["comfy.model_management"],
                         "unload_all_models", look):
        refine(before, kind="continued", protection=Guard())
    assert len(kept) == 2
    assert seen == [([True, True], True)] * 4, seen


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
        print("ok", name)
print("refine tiles test passed")
