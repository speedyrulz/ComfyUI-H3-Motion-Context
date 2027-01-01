"""Tiling, time-window, resume and audio-fit math for the upscale and
disk decode nodes. Pure Python, no ComfyUI or torch needed.

    python tests/_disk_plan_test.py
"""

import importlib.util
import math
import os

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                    "tile_plan.py")
spec = importlib.util.spec_from_file_location("tile_plan", path)
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)

# H3 VAE constants, as derived in comfy/ldm/minimax/vae.py
CLIP, DROP, RATIO = 17, 3, 4
PRE = (-CLIP) % RATIO
CHUNK = math.ceil(CLIP / RATIO)
OVER = (-DROP) % CHUNK
STEP = CHUNK * RATIO - PRE
CLIP_LENGTHS = (73, 124, 175, 226, 277, 328, 379)


def tokens(frames):
    groups, rest = divmod(frames, 17)
    assert rest == 5
    return groups * 5 + 2


def chunks(z_len):
    total = z_len + DROP
    pad = (-total) % CHUNK
    total += pad
    count = total // CHUNK - 1
    if count < 1:
        pad += CHUNK
        count += 1
    return pad, count


def writes(frames, start):
    """Frames each chunk writes, as (first, end, was_blended)."""
    pad, count = chunks(tokens(frames))
    position = start * STEP
    overlap = False
    out = []
    for i in range(start, count):
        size = min(STEP, frames - position)
        out.append((position, position + size, overlap))
        position += size
        overlap = True
    if position < frames:
        out.append((position, frames, True))
    return out


def test_every_clip_is_fully_covered():
    for frames in CLIP_LENGTHS:
        spans = writes(frames, 0)
        assert spans[0][0] == 0 and spans[-1][1] == frames
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_resume_only_writes_blended_frames():
    for frames in CLIP_LENGTHS:
        for saved in range(frames):
            start = plan.decode_resume_chunk(saved, STEP)
            spans = writes(frames, start)
            assert spans[0][0] <= saved
            for first, end, blended in spans:
                # a chunk with no overlap to blend must be entirely skipped,
                # unless it is the true start of the clip
                if not blended and first != 0:
                    assert end <= saved
            assert start * STEP <= saved


def test_tiles_cover_each_axis_with_overlap():
    for size in (16, 42, 48, 84, 96, 168, 192, 336):
        for tile in (16, 24, 44, 64, 128):
            overlap = plan.overlap_for_tile(tile)
            starts = plan.axis_tiles(size, tile, overlap)
            length = min(tile, size)
            assert starts[0] == 0 and starts[-1] + length == size
            for a, b in zip(starts, starts[1:]):
                assert a + length - b >= overlap


def test_windows_stay_on_the_cycle():
    for frames in CLIP_LENGTHS:
        total = tokens(frames)
        windows = plan.temporal_windows(total)
        assert windows[0][0] == 0 and windows[-1][1] == total
        for start, end in windows:
            assert start % 5 == 0
            assert end - start <= plan.MAX_WINDOW_TOKENS
        for a, b in zip(windows, windows[1:]):
            assert a[1] - b[0] >= plan.WINDOW_TAIL


def test_tile_sizes():
    assert plan.tile_for_free_memory(0, 4) == plan.MIN_TILE
    for h, w, scale in ((30, 54, 2), (54, 30, 1.5), (68, 120, 4)):
        need = plan.memory_for_whole(h, w, scale)
        assert plan.tile_for_free_memory(need, scale) >= max(h, w)
        assert plan.tile_for_free_memory(need * 0.8, scale) < max(h, w)
    fit = plan.tile_for_free_memory(7 * 1024 ** 3, 4)
    assert plan.MIN_TILE < fit < 64 and fit % 2 == 0
    tile = fit
    while tile is not None:
        last = tile
        tile = plan.smaller_tile(tile)
    assert last == plan.MIN_TILE


def test_fractional_targets_stay_on_the_grid():
    for size in (32, 42, 48, 84, 96, 168):
        for hundredths in range(100, 401):
            scale = hundredths / 100.0
            out = plan.target_size(size, scale)
            assert out % 2 == 0
            assert size <= out <= size * 4
            assert abs(out - size * scale) <= 1.0


def test_fractional_tiles_cover_the_output():
    for size in (42, 48, 84, 96, 168):
        for hundredths in range(101, 401, 7):
            out = plan.target_size(size, hundredths / 100.0)
            for tile in (16, 24, 44, 64):
                overlap = plan.overlap_for_tile(tile)
                length = min(tile, size)
                spans = [plan.output_span(start, length, size, out)
                         for start in plan.axis_tiles(size, tile, overlap)]
                assert spans[0][0] == 0 and spans[-1][1] == out
                for a, b in zip(spans, spans[1:]):
                    assert b[0] < a[1], "tiles must overlap"
                for first, last in spans:
                    assert last > first


def test_fractional_tile_sizes():
    for hundredths in (101, 150, 225, 333, 400):
        fit = plan.tile_for_free_memory(7 * 1024 ** 3, hundredths / 100.0)
        assert fit >= plan.MIN_TILE and fit % 2 == 0


def test_refine_grid():
    # 1088x1920 at 37 latent steps, the shape of a 2x upscaled 124 frame
    # clip from 544x960
    got = plan.solve_grid(1088, 1920, 37, 64, 52224, 256)
    assert got == (2, 1, 1088, 992, 0, 64), got
    assert plan.tokens_per_forward(1088, 992, 37) <= 52224
    rows, cols, tw, th, _, _ = plan.solve_grid(1088, 1920, 37, 64, 4096, 256)
    assert plan.tokens_per_forward(tw, th, 37) <= 4096
    assert tw % 32 == 0 and th % 32 == 0 and min(tw, th) >= 256
    assert plan.solve_grid(1088, 1920, 37, 64, 100, 256) is None
    assert plan.TOKEN_CEILING == 74898


def test_reference_grid():
    # 864x480 to 1728x960, 37 steps: whole picture, plus the low-res clip
    full = ((1728, 960), (864, 480), 37, 64)
    got, total = plan.solve_reference_grid(*full, 80000, 256)
    assert got == (1, 1, 1728, 960, 0, 0), got
    assert total == 54 * 30 * 37 + 27 * 15 * 37 == 74925, total
    # smaller budgets: each tile and its part of the low-res clip fit, and
    # the low-res part covers the same picture exactly
    for frame, low in (((1728, 960), (864, 480)), ((1312, 736), (864, 480)),
                       ((1088, 1920), (544, 960)), ((864, 480), (864, 480)),
                       ((960, 544), (864, 480)), ((3456, 1920), (864, 480))):
        for budget in (20000, 34000, 50176):
            solved = plan.solve_reference_grid(frame, low, 37, 64, budget, 256)
            if solved is None:
                continue
            (rows, cols, tw, th, ow, oh), total = solved
            assert total <= budget
            most = 0
            for i in range(rows):
                for j in range(cols):
                    y, x = i * (th - oh), j * (tw - ow)
                    assert y + th <= frame[1] or rows == 1
                    sides = []
                    for at, tile, size, small in (
                            (y, th, frame[1], low[1]), (x, tw, frame[0], low[0])):
                        a, n = plan.reference_window(
                            at // 16, tile // 16, size // 16, small // 16)
                        assert n % 2 == 0 and a >= 0 and a + n <= small // 16
                        # never less than what is under the tile
                        assert a * size <= at // 16 * small
                        assert (a + n) * size >= (at + tile) // 16 * small
                        sides.append(n // 2)
                    most = max(most, sides[0] * sides[1] * 37)
            assert plan.tokens_per_forward(tw, th, 37) + most <= total
    # at 2x every tile sits exactly on whole low-res tokens
    (r, c, tw, th, ow, oh), _ = plan.solve_reference_grid(*full, 34000, 256)
    assert r * c > 1 and not any(v % 64 for v in (tw, th, ow, oh)), (tw, th)
    assert plan.solve_reference_grid(*full, 100, 256) is None


def refusal(*args):
    try:
        plan.refine_grid(*args)
    except ValueError as error:
        return str(error)
    raise AssertionError("not refused: %s" % (args,))


def test_refine_tiles_or_why_not():
    size, low = (60, 108), (30, 54)
    assert plan.refine_grid(size, 37, 0, 64, 52224, 256) == (
        plan.solve_grid(1728, 960, 37, 64, 52224, 256),
        plan.tokens_per_forward(864 + 32, 960, 37))
    # the same with the low-res clip as a reference, height and width apart
    assert plan.refine_grid(size, 37, 0, 64, 80000, 256, low) == \
        plan.solve_reference_grid((1728, 960), (864, 480), 37, 64, 80000, 256)
    # pinned steps count: they can be what does not fit
    whole = plan.tokens_per_forward(1728, 960, 37)
    assert plan.refine_grid(size, 37, 0, 64, whole, 960)[0][:2] == (1, 1)
    assert "(7 pinned)" in refusal(size, 37, 7, 64, whole, 960)
    assert "no grid up to 9x9" in refusal(size, 37, 0, 64, 100, 256)
    assert "no grid up to 9x9" in refusal(size, 37, 0, 64, 100, 256, low)
    assert "multiples of 32" in refusal(size, 37, 0, 48, 52224, 256)
    assert "multiples of 32" in refusal(size, 37, 0, 64, 52224, 250)


def test_smaller_refine_tiles_after_a_memory_failure():
    def shrink(size, steps, pinned, tokens, smallest=256, low=None):
        """Every grid the retries go through, down to the floor."""
        seen = []
        while True:
            got = plan.smaller_refine_grid(size, steps, pinned, 64, tokens,
                                           smallest, low)
            if got is None:
                return seen
            (rows, cols, tw, th, _, _), now = got
            assert now < tokens, "a retry must ask for less"
            assert min(tw, th) >= smallest and max(rows, cols) <= 9
            own = plan.tokens_per_forward(tw, th, steps + pinned)
            assert now == own if low is None else now > own
            tokens = now
            seen.append((tw, th))

    # 1280x1280, 37 steps, from the budget's own grid to 256 px tiles
    size, low = (80, 80), (40, 40)
    _, first = plan.refine_grid(size, 37, 0, 64, 70000, 256)
    went = shrink(size, 37, 0, first)
    assert 1 < len(went) <= 7 and went[-1] == (256, 256), went
    assert went[0][0] * went[0][1] <= 1280 * 1280 * 2 // 3
    # a higher smallest tile stops sooner; it is the node's own setting
    assert shrink(size, 37, 0, first, 640)[-1] == (672, 672)
    # pinned steps and the low-res clip are counted
    assert shrink(size, 37, 7, plan.refine_grid(
        size, 37, 7, 64, 70000, 256)[1])
    assert shrink(size, 37, 0, plan.refine_grid(
        size, 37, 0, 64, 70000, 256, low)[1], low=low)
    # a third less does not fit here, a little less does
    assert plan.smaller_refine_grid(size, 37, 0, 64, 20000, 640) == (
        (2, 2, 672, 672, 64, 64), 21 * 21 * 37)
    # nothing smaller: 9x9 tiles already, or the smallest tile
    assert plan.refine_grid((640, 640), 37, 0, 64, 59200, 64)[0][:2] == (9, 9)
    assert plan.smaller_refine_grid((640, 640), 37, 0, 64, 59200, 64) is None
    assert plan.smaller_refine_grid(size, 37, 0, 64, 2368, 256) is None


def test_audio_fit():
    assert plan.fit_audio_samples(66240, 22, 102, 32000) == (29333, 136000)


if __name__ == "__main__":
    for name, value in list(globals().items()):
        if name.startswith("test_"):
            value()
            print("ok", name)
    print("disk plan test passed")
