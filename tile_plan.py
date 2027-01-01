"""Pure planning math for H3 Chain Upscale (the tiled upscale and the
refine tiles) and for H3 Disk Decode.

Nothing here imports torch, so the arithmetic can be tested on its own
(tests/_disk_plan_test.py).
"""

import math

WINDOW_TOKENS = 20
WINDOW_HOP = 15
WINDOW_TAIL = 5
MAX_WINDOW_TOKENS = WINDOW_TOKENS + WINDOW_TAIL - 1

# The upscaler holds several 512-channel feature maps at fp16 at once.
BYTES_PER_OUTPUT_VOXEL = 512 * 2 * 5
MODEL_RESERVE_BYTES = 1024 ** 3
USABLE_FRACTION = 0.6
MIN_TILE = 16

# INT8 fast kernels fault above roughly this many tokens in one refine
# forward.
TOKEN_CEILING = 74898


def axis_tiles(size, tile, overlap):
    """Tile start positions covering one axis, with the last tile flush."""
    if size <= 0:
        raise ValueError("axis size must be positive")
    if tile <= overlap:
        raise ValueError("tile must be larger than overlap")
    if size <= tile:
        return [0]
    step = tile - overlap
    count = math.ceil((size - overlap) / step)
    return [min(i * step, size - tile) for i in range(count)]


def temporal_windows(total):
    """Overlapping latent-token windows that start on the 5-token H3 cycle."""
    if total <= 0:
        raise ValueError("latent must have at least one token")
    windows = []
    start = 0
    while True:
        end = start + WINDOW_TOKENS
        if total - end < WINDOW_TAIL:
            end = total
        windows.append((start, end))
        if end == total:
            return windows
        start += WINDOW_HOP


def even(value):
    return int(value) & ~1


def target_size(size, scale):
    """Output latent side for a scale, on H3's even latent grid.

    H3 needs canvases on a 32 pixel grid, which is 2 latent cells.
    """
    return int(size * scale / 2.0 + 0.5) * 2


def output_span(start, length, size, out_size):
    """Output start and end for one input tile on one axis.

    Rounding both edges from the same mapping keeps neighboring tiles
    contiguous at fractional scales.
    """
    first = int(start * out_size / size + 0.5)
    last = int((start + length) * out_size / size + 0.5)
    return first, last


def tile_for_free_memory(free_bytes, scale):
    """Largest even input tile side expected to fit the free VRAM."""
    usable = max(0.0, (free_bytes - MODEL_RESERVE_BYTES) * USABLE_FRACTION)
    voxels = usable / (MAX_WINDOW_TOKENS * BYTES_PER_OUTPUT_VOXEL)
    side_out = int(math.sqrt(voxels))
    return max(MIN_TILE, even(side_out / scale))


def memory_for_whole(height, width, scale):
    """Free bytes with which tile_for_free_memory gives one tile for a whole
    picture of this latent size, so more would not be used."""
    side_out = (even(max(height, width) + 1) + 1) * scale
    return MODEL_RESERVE_BYTES + side_out ** 2 * (
        MAX_WINDOW_TOKENS * BYTES_PER_OUTPUT_VOXEL) / USABLE_FRACTION


def overlap_for_tile(tile):
    return max(4, even(tile // 4))


def smaller_tile(tile):
    """Next tile size after a VRAM failure, or None at the floor."""
    if tile <= MIN_TILE:
        return None
    return max(MIN_TILE, even(tile / 1.5))


def decode_resume_chunk(saved_raw_frames, frames_per_chunk):
    """First decoder chunk to run when resuming.

    A chunk's first frames blend with the previous chunk's overlap, so the
    last finished chunk is decoded again to rebuild that overlap. Frames
    already on disk are skipped, so the output is unchanged.
    """
    finished = saved_raw_frames // frames_per_chunk
    return max(0, finished - 1)


def fit_audio_samples(length, trim_frames, kept_frames, sample_rate, fps=24):
    """Return (samples_to_cut, final_length) for picture-locked audio."""
    cut = int(round(trim_frames / float(fps) * sample_rate))
    want = int(round(kept_frames / float(fps) * sample_rate))
    if cut >= length:
        raise ValueError("audio is shorter than the trim")
    return cut, want


# ===========================================================================
# refine tiles (H3 Chain Upscale's refine; ported, see chain_upscale.py)
# ===========================================================================

def tokens_per_forward(tile_w_px, tile_h_px, video_steps):
    """H3 patches 2x2 latent cells (32px), once per latent step."""
    return (int(tile_w_px) // 32) * (int(tile_h_px) // 32) * int(video_steps)


def solve_equal_tiles(total_px, count, overlap_px, granularity=32):
    """Tile size and overlap so `count` equal tiles cover total_px exactly."""
    g = int(granularity)
    if count <= 1:
        return -(-int(total_px) // g) * g, 0
    start = -(-((int(total_px) + (count - 1) * int(overlap_px)) // count) // g) * g
    upper = int(total_px) - g * (count - 1)
    if start > upper:
        raise ValueError("no room for %d tiles over %dpx" % (count, total_px))
    for s in range(start, upper + 1, g):
        num = count * s - int(total_px)
        if num % (count - 1) == 0:
            o = num // (count - 1)
            if o % g == 0 and 0 <= o <= s - g:
                return s, o
    raise ValueError("no equal-tile solution for %d tiles over %dpx"
                     % (count, total_px))


def solve_grid(frame_w_px, frame_h_px, video_steps, overlap_px, budget,
               min_tile_px, max_side=9, grain=32):
    """Fewest equal tiles that fit the budget; long side split first. Tile
    sides and overlaps are multiples of grain pixels."""
    for total in range(1, max_side * max_side + 1):
        best = None
        for gr in range(1, max_side + 1):
            if total % gr:
                continue
            gc = total // gr
            if gc > max_side:
                continue
            try:
                tw, ow = solve_equal_tiles(frame_w_px, gc, overlap_px,
                                           grain)
                th, oh = solve_equal_tiles(frame_h_px, gr, overlap_px,
                                           grain)
            except ValueError:
                continue
            if tw < min_tile_px or th < min_tile_px:
                continue
            if tokens_per_forward(tw, th, video_steps) > budget:
                continue
            long_split = gr if frame_h_px >= frame_w_px else gc
            rank = (-long_split, abs(gr - gc))
            if best is None or rank < best[0]:
                best = (rank, gr, gc, tw, th, ow, oh)
        if best is not None:
            return best[1:]
    return None


# ===========================================================================
# reference tiles (Reference upscale mode: the low-res clip rides along as a
# reference video, each tile with its own part of it)
# ===========================================================================

def reference_window(start, length, size, low_size):
    """(start, length) of the low-res cells under a tile's cells, on one
    axis. H3 patches 2x2 cells, so the length is even; a part that does not
    come out even is widened to the next cells, never cut."""
    first = start * low_size // size
    end = -(-(start + length) * low_size // size)
    if (end - first) % 2:
        if end < low_size:
            end += 1
        elif first > 0:
            first -= 1
    return first, end - first


def reference_tokens(tile_w_px, tile_h_px, frame, low, video_steps):
    """The most tokens one tile's part of the low-res clip adds to a
    forward. frame and low are (width, height) in pixels."""
    sides = []
    for tile, size, small in ((tile_w_px, frame[0], low[0]),
                              (tile_h_px, frame[1], low[1])):
        cells = -(-int(tile) * int(small) // (int(size) * 16))
        sides.append(min(-(-int(small) // 32), cells // 2 + 1)
                     if tile < size else -(-int(small) // 32))
    return sides[0] * sides[1] * int(video_steps)


def _reference_grain(frame, low):
    """The tile step in pixels at which a tile covers a whole, even number of
    low-res cells, so the reference sits exactly under it; 32 when no step
    up to 128 does."""
    for grain in (32, 64, 96, 128):
        if all(size % grain == 0 and grain * small % (32 * size) == 0
               for size, small in zip(frame, low)):
            return grain
    return 32


def solve_reference_grid(frame, low, video_steps, overlap_px, budget,
                         min_tile_px):
    """solve_grid with each tile's part of the low-res clip counted in the
    budget. Returns (grid, tokens per forward), or None."""
    grains = [_reference_grain(frame, low)]
    if grains[0] != 32:
        grains.append(32)
    for grain in grains:
        room = int(budget)
        while room > 0:
            got = solve_grid(frame[0], frame[1], video_steps, overlap_px,
                             room, min_tile_px, grain=grain)
            if got is None:
                break
            own = tokens_per_forward(got[2], got[3], video_steps)
            total = own + reference_tokens(got[2], got[3], frame, low,
                                           video_steps)
            if total <= int(budget):
                return got, total
            # the next smaller tiles, until the reference fits too
            room = own - 1
    return None


# ===========================================================================
# a refine's tiles, asked before an old upscale is thrown away for a new one
# and by the refine itself
# ===========================================================================

def keyframe_steps(cond):
    """Latent steps the conditioning's pinned keyframes add to every
    forward: each one's own time length."""
    most = 0
    for _, d in cond:
        total = 0
        for kf in d.get("minimax_keyframes") or []:
            lt = kf.get("latent")
            if lt is not None and getattr(lt, "ndim", 0) == 5:
                total += int(lt.shape[2])
        most = max(most, total)
    return most


def refine_grid(size, video_steps, pinned_steps, overlap_px, budget,
                min_tile_px, low_size=None):
    """(grid, tokens per forward) for a clip of size (height, width) in
    latent cells, pinned keyframe steps counted in the budget. low_size is
    the low-res clip's size when it rides along as a reference video. A
    ValueError says why the clip cannot be tiled."""
    prefix = "h3_motion_context: chain upscale"
    overlap_px, budget = int(overlap_px), int(budget)
    min_tile_px = int(min_tile_px)
    if overlap_px % 32 or min_tile_px % 32:
        raise ValueError("%s: tile_overlap and min_tile_size must be "
                         "multiples of 32" % prefix)
    h, w = size
    steps = video_steps + pinned_steps
    if low_size is not None:
        solved = solve_reference_grid(
            (w * 16, h * 16), (int(low_size[1]) * 16, int(low_size[0]) * 16),
            steps, overlap_px, budget, min_tile_px)
        got, tokens = solved or (None, 0)
    else:
        got = solve_grid(w * 16, h * 16, steps, overlap_px, budget,
                         min_tile_px)
        tokens = tokens_per_forward(got[2], got[3], steps) if got else 0
    if got is None:
        raise ValueError(
            "%s: no grid up to 9x9 fits %d tokens on a %dx%dpx clip of %d "
            "latent steps (%d pinned). Raise token_budget or lower "
            "min_tile_size." % (prefix, budget, w * 16, h * 16, steps,
                                pinned_steps))
    return got, tokens


def smaller_refine_grid(size, video_steps, pinned_steps, overlap_px, tokens,
                        min_tile_px, low_size=None):
    """The next smaller (grid, tokens per forward) after a memory failure,
    or None at the floor. tokens is what the failed grid really used, not
    the budget, so every answer is smaller and the retries end."""
    for budget in (tokens * 2 // 3, tokens - 1):
        try:
            return refine_grid(size, video_steps, pinned_steps, overlap_px,
                               budget, min_tile_px, low_size)
        except ValueError:
            continue
    return None
