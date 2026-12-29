"""The whole music video as one file.

The picture is put together frame by frame from the clips' own videos and
written once; the song is laid under it once, cut from the original file at
the first shot's start. No clip's own sound is used.

WHICH FRAMES

Low-res clip videos already meet inside a run: the held head and the Geiru
drop were cut off when they were made. A run's first clip still has its lead
(the frames sampled before the shot starts), so that is left out, and each
clip gives exactly its shot's frames.

Upscaled clip videos hold every sampled frame. Inside a run they are cut the
way Chain Upscale cuts its own movie (upscale_plan.picture_spans): the next
clip's head is kept, because it was refined to fit what follows, and the
previous clip's tail is dropped. Then the lead comes off the front, and the
run gives as many frames as its shots have. At 48 fps every frame counts
twice.

The number of frames is worked out from the shot list first, checked against
every file before anything is written, and checked again on the finished
movie: a movie that is one frame off has every later shot out of time.
"""

import logging
import os
import re
import tempfile

from . import mv_render
from . import nexus_registry as reg
from . import nexus_song as tracks
from . import nexus_view as view
from . import upscale_plan as plan_of

log = logging.getLogger("h3_motion_context")

FPS = int(reg.FPS)
SUB = "movie"               # in the project's output folder
# the low-res movie is a preview: H.264, good quality, quick to write
LOW = {"codec": "H.264", "crf": 16, "encoder_speed": "medium"}
TOLD_EVERY = 24             # frames between two progress events


class Piece:
    """Frames first to first + count of one clip's video."""

    def __init__(self, shot, path, frames, first, count):
        self.shot, self.path, self.frames = shot, path, frames
        self.first, self.count = first, count


# ---------------------------------------------------------------------------
# which frames
# ---------------------------------------------------------------------------

def low_pieces(rows, made):
    """The pieces of the low-res movie, one a shot."""
    out = []
    for r in rows:
        lead = r["head"] if r["first"] else 0
        out.append(Piece(r["id"], view.clip_video(r["chain"], r["clip"]),
                         int(made[r["id"]]["frames"]), lead, r["kept"]))
    return out


def run_spans(run, frames, hold, drop):
    """[(shot id, first, count)] of one run's upscaled clips. run: its layout
    rows, frames: how many each clip's video has, at 24 fps."""
    spans = plan_of.picture_spans(frames, hold, drop) if len(run) > 1 \
        else [(0, frames[0])]
    skip, left = run[0]["head"], sum(r["kept"] for r in run)
    out = []
    for r, (first, end) in zip(run, spans):
        cut = min(skip, end - first)
        skip -= cut
        count = min(left, end - first - cut)
        left -= count
        if count > 0:
            out.append((r["id"], first + cut, count))
    if left:
        raise ValueError("[Music Video] The run's upscaled clips are %d "
                         "frames too short." % left)
    return out


def _runs(rows):
    runs = []
    for r in rows:
        if r["first"]:
            runs.append([])
        runs[-1].append(r)
    return runs


def upscaled(row, made):
    """(video, frames at 24 fps, 1 or 2) of a shot's upscale, or None when
    there is none, or it was made from another take or another clip before
    it."""
    root = os.path.join(view.output_dir(),
                        *reg.upscale_rel(row["chain"]).split("/"))
    clip = row["clip"]
    m = plan_of.read_json(os.path.join(plan_of.clip_dir(root, clip),
                                       "manifest.json"))
    video = plan_of.clip_video(root, clip, manifest=m)
    if not (m.get("latent_done") and m.get("mp4_done")
            and os.path.isfile(video)
            and m.get("source") == plan_of.stamp(
                mv_render._slot(row["chain"], clip))
            and int(m.get("frames") or 0) == made["sampled"]):
        return None
    if clip > 1 and not (m.get("blended") and m.get("previous")
                         == plan_of.stamp(plan_of.clip_latent(root, clip - 1))):
        return None
    return video, int(m["frames"]), 2 if m.get("fps") == 2 * FPS else 1


def upscales(plan, progress):
    """{shot id: a mark, or None}. None means that the shot is not finished,
    not upscaled, or changed since. The mark is another one when the upscale
    was made again: it is the stamp of Chain Upscale's record, which is
    written last. Settings are not compared: only Chain Upscale knows which of
    them make a clip out of date."""
    from . import mv_shots
    rows, out = mv_shots.layout(plan), {}
    now = mv_render.current(plan, progress, rows)
    for r in rows:
        state, made = now[r["id"]]
        got = upscaled(r, made) if state in mv_render.USABLE else None
        out[r["id"]] = None if got is None else plan_of.stamp(os.path.join(
            os.path.dirname(got[0]), "manifest.json"))
    return out


def up_pieces(rows, made, hold, drop):
    """(pieces, 1 or 2 for 48 fps) of the upscaled movie."""
    found = {r["id"]: upscaled(r, made[r["id"]]) for r in rows}
    none = [k for k, v in found.items() if v is None]
    if none:
        raise ValueError("[Music Video] %s not upscaled, or changed since. "
                         "Upscale, then make the movie again."
                         % mv_render.labels(rows, none))
    mults = {v[2] for v in found.values()}
    if len(mults) > 1:
        slow = [k for k, v in found.items() if v[2] == 1]
        raise ValueError("[Music Video] Some shots are upscaled at 24 fps and "
                         "some at 48. Upscale again: %s at 24."
                         % mv_render.labels(rows, slow))
    mult = mults.pop()
    out = []
    for run in _runs(rows):
        frames = [found[r["id"]][1] for r in run]
        for shot, first, count in run_spans(run, frames, hold, drop):
            out.append(Piece(shot, found[shot][0], found[shot][1] * mult,
                             first * mult, count * mult))
    return out, mult


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def _check_files(rows, pieces, fps):
    """Every file has the frames, the size and the rate it should have."""
    size = None
    for p in pieces:
        name = mv_render.label(rows, p.shot)
        try:
            got = view.probe(p.path)
        except Exception as e:
            raise ValueError("[Music Video] %s's video cannot be read (%s). "
                             "Make it again." % (name, e))
        if got["frames"] != p.frames or p.first + p.count > got["frames"]:
            raise ValueError(
                "[Music Video] %s's video has %d frames, %d are expected and "
                "the movie needs %d to %d. Make it again."
                % (name, got["frames"], p.frames, p.first + 1,
                   p.first + p.count))
        if abs(got["fps"] - fps) > 0.01:
            raise ValueError("[Music Video] %s's video is %.3f fps, the movie "
                             "is %d. Make it again." % (name, got["fps"], fps))
        here = (got["width"], got["height"])
        if size is None:
            size = here
        elif here != size:
            raise ValueError(
                "[Music Video] %s is %dx%d, the shots before it are %dx%d. "
                "One movie needs one size: make it again."
                % ((name,) + here + size))


def read_frames(path, first, count):
    """Frames first to first + count of a video, as RGB uint8 arrays. The
    pack writes its videos as BT.709, so they are read as that."""
    import av
    from av.video.reformatter import Colorspace
    got = 0
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        for k, frame in enumerate(container.decode(stream)):
            if k < first:
                continue
            if got == count:
                break
            yield frame.reformat(
                format="rgb24", src_colorspace=Colorspace.ITU709).to_ndarray()
            got += 1
    if got != count:
        raise RuntimeError("[Music Video] %s ended %d frames early."
                           % (os.path.basename(path), count - got))


# ---------------------------------------------------------------------------
# the movie
# ---------------------------------------------------------------------------

def _next_path(folder, slug, upscaled, ext):
    """The next free number: a movie is never written over."""
    stem = slug + ("_upscaled" if upscaled else "")
    want = re.compile(r"^%s_(\d+)\." % re.escape(stem))
    used = [int(m.group(1)) for m in map(want.match, os.listdir(folder)) if m]
    return os.path.join(folder, "%s_%03d.%s" % (
        stem, max(used + [0]) + 1, ext))


def _snapshot(pieces, work):
    """Under view._LOCK: the clips as they are now, linked into work, so a
    take picked or made while the movie is written does not get into it."""
    seen = {}
    for p in pieces:
        if p.path not in seen:
            dst = os.path.join(work, "%d.partial%s" % (
                len(seen), os.path.splitext(p.path)[1]))
            view._link_or_copy(p.path, dst)
            seen[p.path] = dst
        p.path = seen[p.path]


def _check_shots(rows, now):
    """Every shot usable, else named. -> warnings about how some look."""
    by = {}
    for r in rows:
        by.setdefault(now[r["id"]][0], []).append(r["id"])
    parts = []
    if by.get(mv_render.MISSING):
        parts.append("%s not rendered" % mv_render.labels(
            rows, by[mv_render.MISSING]))
    if by.get(mv_render.HARD):
        parts.append("%s changed since rendered" % mv_render.labels(
            rows, by[mv_render.HARD]))
    if parts:
        raise ValueError("[Music Video] The movie cannot be made yet: %s. "
                         "Render first." % "; ".join(parts))
    look = by.get(mv_render.LOOK)
    return ["%s made with an earlier prompt or earlier settings."
            % mv_render.labels(rows, look)] if look else []


def build(plan_id, upscaled=False, send=mv_render._quiet):
    """Make the movie from the finished shots. -> {path, filename, subfolder,
    type, frames, seconds, warnings}."""
    from . import mv_project
    from . import nexus_pipeline as pipe
    from . import video_out
    plan = mv_project.load(plan_id)
    rows = mv_render.rows_of(plan)
    wave, rate = mv_render.check_song(plan)
    kept = sum(r["kept"] for r in rows)
    first = rows[0]["start"]
    if kept != rows[-1]["end"] - first:
        raise RuntimeError("[Music Video] The shot list has a gap.")
    folder = os.path.join(mv_render.project_dir(plan_id), SUB)
    os.makedirs(folder, exist_ok=True)
    send(stage="movie", state="live", note="Checking the clips", fraction=0.0)
    # beside the movie, so the links never cross a disk
    with view._MOVIE_LOCK, tempfile.TemporaryDirectory(
            prefix=".movie_", dir=folder, ignore_cleanup_errors=True) as work:
        # read first: whoever holds both locks takes the project's before the
        # view's (mv_farm.py has the whole order)
        progress = mv_project.load_progress(plan_id)
        with view._LOCK:
            now = mv_render.current(plan, progress, rows)
            warnings = _check_shots(rows, now)
            made = {k: v[1] for k, v in now.items()}
            if upscaled:
                hold, drop = mv_render._holds(plan)
                pieces, mult = up_pieces(rows, made, hold, drop)
            else:
                pieces, mult = low_pieces(rows, made), 1
            _snapshot(pieces, work)
        total = kept * mult
        if sum(p.count for p in pieces) != total:
            raise RuntimeError("[Music Video] The clips add up to %d frames, "
                               "the song needs %d."
                               % (sum(p.count for p in pieces), total))
        _check_files(rows, pieces, FPS * mult)
        u = pipe.upscale_settings(plan.get("settings")) if upscaled else LOW
        encoder, ext = plan_of.CODECS[u["codec"]]
        path = _next_path(folder, re.sub(r"-[0-9a-f]{6}$", "", plan_id),
                          upscaled, ext)
        sound = tracks.cut(wave, rate, first / float(FPS), kept / float(FPS))
        order = {r["id"]: n for n, r in enumerate(rows, 1)}
        reading = []

        def read(p):
            reading.append(read_frames(p.path, p.first, p.count))
            return reading[-1]

        def pictures():
            n = 0
            for p in pieces:
                for picture in read(p):
                    if n % TOLD_EVERY == 0:
                        send(stage="movie", state="live", shot=p.shot,
                             n=order[p.shot], of=len(rows),
                             fraction=n / float(total),
                             note="Frame %d of %d" % (n, total))
                    n += 1
                    yield picture

        info = {}
        try:
            written = video_out.write_video(
                pictures, sound, rate, path, encoder, u["crf"],
                u["encoder_speed"], audio_bitrate=tracks.KBPS,
                gpu=pipe.gpu_encode(u["codec"]), info=info, fps=FPS * mult)
        finally:
            # Stop leaves a clip open, and Windows keeps an open file
            for r in reading:
                r.close()
        found = view.probe(path)["frames"]
        if written != total or found != total:
            view._remove(path)
            raise RuntimeError("[Music Video] The movie came out with %d "
                               "frames, wanted %d." % (found, total))
    sub, name = view.where(path)
    log.info("[Music Video] %s: %d shots, %d frames (%.2fs), %s.", name,
             len(rows), total, kept / float(FPS), info.get("encoder"))
    return {"path": path, "filename": name, "subfolder": sub,
            "type": "output", "frames": total, "fps": FPS * mult,
            "seconds": round(kept / float(FPS), 3), "warnings": warnings}
