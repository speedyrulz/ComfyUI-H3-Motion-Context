"""The finished music video (mv_movie.py), from real clip videos over a real
song. Every picture carries, in big black and white blocks, the song frame it
shows and the shot it was made for, so the movie's frames can be read back
one by one: frame j has to show song frame j, made for the shot the list has
there. The song is a sweep, so its place can be measured. Needs numpy and
PyAV. No torch, no ComfyUI, no graphics card.

    python tests/_mv_movie_test.py
"""

import os
import sys
import tempfile

import av
import numpy as np

import _mv_render_test as base
from _mv_render_test import RATE, World, check, install, raises

CELL = 8                        # 96x64: 12 x 8 blocks
BITS = 13                       # song frame, twice over for 48 fps


def picture(half_frame, shot):
    """RGB picture of half frame n (24 fps frame n / 2) of a shot. Row 0 and
    2 hold the number, row 1 and 3 its opposite, row 4 the shot."""
    bits = [half_frame >> i & 1 for i in range(BITS)]
    bits += [shot >> i & 1 for i in range(24 - BITS)]
    grid = np.array(bits, np.uint8).reshape(2, 12)
    cells = np.concatenate([grid[:1], 1 - grid[:1], grid[1:], 1 - grid[1:],
                            np.zeros((4, 12), np.uint8)])
    img = np.kron(cells * 215 + 20, np.ones((CELL, CELL), np.uint8))
    img = np.repeat(img[..., None], 3, axis=2).astype(np.uint8)
    img[40:, :] = (180, 60, 30)     # a colour that has to survive
    return img


def read(img):
    """(half frame, shot) of a decoded picture; fails on a smeared one."""
    cell = img.shape[0] // 8
    mid = img[..., 1].astype(int)[cell // 2:4 * cell:cell, cell // 2::cell]
    grid = mid > 127
    if (grid[0] == grid[1]).any() or (grid[2] == grid[3]).any():
        return None
    bits = np.concatenate([grid[0], grid[2]]).astype(int)
    n = sum(int(b) << i for i, b in enumerate(bits[:BITS]))
    return n, sum(int(b) << i for i, b in enumerate(bits[BITS:]))


def movie_of(path):
    """([(half frame, shot)], colour error, wave (2, n), first sample's time)"""
    shows, worst, chunks, zero = [], 0, [], None
    with av.open(path) as c:
        v = next(s for s in c.streams if s.type == "video")
        want = np.array((180, 60, 30))
        times = []
        for f in c.decode(v):
            img = f.reformat(format="rgb24", src_colorspace=1).to_ndarray()
            shows.append(read(img))
            times.append(f.time)
            worst = max(worst, int(np.abs(img[img.shape[0] * 13 // 16, 48].astype(int)
                                          - want).max()))
        fps = float(v.average_rate)
    even = all(abs(t - times[0] - k / fps) < 1e-3
               for k, t in enumerate(times))
    with av.open(path) as c:
        a = next(s for s in c.streams if s.type == "audio")
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        for f in c.decode(a):
            if zero is None:
                zero = f.time
            chunks += [g.to_ndarray() for g in rs.resample(f)]
    return shows, worst, np.concatenate(chunks, 1), zero - times[0], fps, even


def lag(a, b, reach=6000):
    """How many samples b is late against a, and how alike they are there."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    size = 1 << (2 * n - 1).bit_length()
    c = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    near = np.concatenate([c[-reach:], c[:reach + 1]])
    at = int(near.argmax()) - reach
    return at, float(near.max() / (np.linalg.norm(a) * np.linalg.norm(b)))


def number(shot_id):
    return int(shot_id[1:]) if shot_id[1:].isdigit() else 0


class Movies(World):
    """Clip videos with readable pictures, low-res and upscaled, trimmed the
    way the pack trims each kind."""

    def __init__(self, root, load):
        World.__init__(self, root, load)
        self.M = load("mv_movie")
        self.frames = self.low
        self.P.run_upscale = self.up
        self.fast = "24"

    def who(self, st_prompt):
        return int(st_prompt.rsplit(" ", 1)[-1])

    def low(self, path, s, tr, hold, kept):
        """Low-res: the held head and the Geiru drop are off. The song frame
        comes from the place nexus_song gave the clip, not from the test."""
        at = int(round(tr["at"] * 24)) + hold
        self.vo.write_video(
            [picture(2 * (at + k), self.who(s["prompt"]))
             for k in range(kept)],
            self.S.cut(tr["wave"], tr["rate"], at / 24.0, kept / 24.0),
            tr["rate"], path, "libx264", 16, "veryfast")

    def up(self, st, graph=None, unique_id=None, clip=None, movie=False,
           send=None):
        """Upscaled: every sampled frame, held head and tail included, twice
        the size, and Chain Upscale's own record beside it."""
        plan, s = self.plan_of, self.P.settings(st)
        root = os.path.join(self.root, "output", "Nexus",
                            *s["chain"].split("/"), "upscale")
        folder = plan.clip_dir(root, clip)
        os.makedirs(folder, exist_ok=True)
        row = self.S.report(s["chain"])[clip - 1]
        at, mult = int(round(row["at"] * 24)), 2 if self.fast == "48" else 1
        shot = self.who(s["prompt"])
        big = [np.repeat(np.repeat(picture(2 * at + k * 2 // mult, shot),
                                   2, 0), 2, 1)
               for k in range(row["frames"] * mult)]
        self.vo.write_video(big, None, 0, plan.clip_video(root, clip, "mp4"),
                            "libx264", 16, "veryfast", fps=24 * mult)
        with open(plan.clip_latent(root, clip), "wb") as f:
            f.write(os.urandom(32))
        plan.write_json(os.path.join(folder, "manifest.json"), {
            "latent_done": True, "mp4_done": True, "frames": row["frames"],
            "fps": 24 * mult, "file": "clip_%05d.mp4" % clip,
            "source": plan.stamp(self.R._slot(s["chain"], clip)),
            "blended": clip > 1, "previous": plan.stamp(
                plan.clip_latent(root, clip - 1)) if clip > 1 else None})
        return {}

    def expect(self, mult, upscaled=False):
        """What the movie has to show, from the shot list alone. Upscaled,
        the frames a continuation holds are shown from the continuation, so
        the last ones of the shot before it carry the next shot's number."""
        plan = self.J.load(self.id)
        hold = plan["settings"]["context_length"] if upscaled else 0
        out, shots = [], plan["shots"]
        for s, after in zip(shots, shots[1:] + [None]):
            join = after is not None and after["join"] == "continue"
            for f in range(s["start"], s["end"]):
                by = after if join and f >= s["end"] - hold else s
                out += [(2 * f + k, self.who(by["prompt"]))
                        for k in range(mult)]
        return out

    def build(self, upscaled):
        self.told = []
        return self.M.build(self.id, upscaled,
                            lambda **kw: self.told.append(kw))


def movie_check(w, tag, upscaled, mult=1):
    out = w.build(upscaled)
    plan = w.J.load(w.id)
    first = plan["shots"][0]["start"]
    total = plan["shots"][-1]["end"] - first
    shows, worst, wave, off, fps, even = movie_of(out["path"])
    want = w.expect(mult, upscaled)
    bad = [(k, a, b) for k, (a, b) in enumerate(zip(shows, want)) if a != b]
    check("%s: every frame shows its own place in the song, from its own "
          "clip" % tag, shows == want, (len(shows), len(want), bad[:4]))
    check("%s: evenly spaced at %d fps, %d frames" % (tag, 24 * mult,
                                                      total * mult),
          fps == 24 * mult and even and out["frames"] == total * mult)
    song = w.wave[:, int(round(first / 24.0 * RATE)):][
        :, :int(round(total / 24.0 * RATE))]
    late, like = lag(song[0], wave[0])
    late += off * RATE
    check("%s: the song starts where the first shot does, within 25 ms" % tag,
          abs(late) < 0.025 * RATE and like > 0.99, (late, like))
    # every part matches its own part of the song: no drift, no joins
    at = int(round(late - off * RATE))
    shifted = wave[:, at:] if at >= 0 else np.pad(wave, ((0, 0), (-at, 0)))
    n = min(shifted.shape[1], song.shape[1])
    bits = [float(np.corrcoef(song[0][i:i + 8000], shifted[0][i:i + 8000])
                  [0, 1]) for i in range(0, n - 12000, 8000)]
    check("%s: and stays there to the end" % tag, min(bits) > 0.99
          and abs(wave.shape[1] - song.shape[1]) < 3000,
          (min(bits), wave.shape, song.shape))
    check("%s: colours survive" % tag, worst <= 12, worst)
    return out


# runs of three and two, single shots, cuts at any frame
CUTS = [(0, "cut", {}), (60, "continue", {}), (110, "continue", {}),
        (183, "cut", {}), (241, "cut", {}), (300, "cut", {}),
        (371, "continue", {}), (437, "cut", {})]


def frame_checks(w):
    cases = (
        ("Geiru off, song start", CUTS, {}, 0),
        ("Geiru on, song start", CUTS, {"geiru_drop": True}, 0),
        ("Geiru on, hold 22, start at frame 7", CUTS,
         {"geiru_drop": True, "context_length": 22, "max_frames": 158}, 7),
        ("Geiru off, start at frame 100", [
            (100, "cut", {}), (171, "cut", {}), (239, "continue", {}),
            (310, "cut", {}), (380, "cut", {})], {}, 100))
    ends = set()
    for tag, cuts, settings, start in cases:
        cuts = [(max(start, c[0]),) + c[1:] for c in cuts]
        plan = w.project(cuts, settings, start=start,
                         end=460 if start == 100 else 480)
        rows = w.R.rows_of(plan)
        w.render()
        leads = {r["head"] for r in rows if r["first"]}
        runs = [sum(1 for r in rows if r["chain"] == c)
                for c in sorted({r["chain"] for r in rows})]
        check("%s: the case has a run, a single shot and lead %d" % (
            tag, min(start, 12)), max(runs) > 1 and 1 in runs
            and min(start, 12) in leads and rows[0]["head"] == min(start, 12),
            (leads, runs))
        ends.update((bool(settings.get("geiru_drop")), m["last"]) for m in
                    w.J.load_progress(w.id)["shots"].values())
        movie_check(w, tag + ", low-res", False)
        w.R.upscale(w.id)
        movie_check(w, tag + ", upscaled", True)
    check("with Geiru on, the cases had both clips that lose their last "
          "frames and one that keeps them at the song's end",
          {(True, True), (True, False)} <= ends, ends)
    w.fast = "48"
    w.project(CUTS, {"geiru_drop": True})
    w.render()
    w.R.upscale(w.id)
    out = movie_check(w, "Geiru on, upscaled at 48", True, 2)
    check("the file goes into the project's movie folder, numbered",
          out["subfolder"] == "Nexus/MusicVideo/%s/movie" % w.id
          and out["filename"] == "test_song_upscaled_001.mp4"
          and out["type"] == "output" and out["warnings"] == [], out)
    w.fast = "24"


def list_checks(w):
    """Upscaling by a list of shots, as two servers share the work."""
    J, R = w.J, w.R
    plan = J.load(w.id)

    def marks():
        return w.M.upscales(J.load(w.id), J.load_progress(w.id))

    def some(*shots):
        return R.upscale(w.id, shots=list(shots), revision=plan["revision"])
    was = marks()
    check("every upscaled shot has a mark, and it stays",
          None not in was.values() and len(set(was.values())) == len(was)
          and marks() == was, was)
    some("s1")
    now = marks()
    check("an upscale made again has another mark, and the shot that was "
          "refined onto the old one has none", now["s1"] not in (None, was["s1"])
          and now["s2"] is None and all(now[k] == was[k] for k in was
                                        if k not in ("s1", "s2")), now)
    said = raises(ValueError, some, "s3")
    check("a shot waits for the upscale it carries on from",
          "Shot 3 carries on from Shot 2, which has to be upscaled first"
          in said and marks() == now, said)
    some("s2")
    some("s3")
    check("one after the other they are whole again",
          None not in marks().values(), marks())
    movie_check(w, "upscaled shot by shot", True)
    check("a project without a shot list has none",
          w.M.upscales(dict(plan, shots=[]), J.load_progress(w.id)) == {})


def refuse_checks(w):
    J, R = w.J, w.R
    folder = os.path.join(R.project_dir(w.id), "movie")
    a, b = w.build(False), w.build(False)
    check("a second movie never replaces the first",
          [a["filename"], b["filename"]]
          == ["test_song_001.mp4", "test_song_002.mp4"])
    check("progress says which shot and how far", any(
        t.get("shot") == "s3" and t["n"] == 3 and t["of"] == 8
        and 0 < t["fraction"] < 1 for t in w.told), w.told[:3])
    # taking up a shorter shot: the clip is longer than its shot now
    w.change(lambda p: w.shots.edit(p, {"op": "move", "id": "s5",
                                        "start": 230}))
    w.render()
    check("only the shot whose start moved is made again",
          w.made() == ["prompt 5"], w.made())
    movie_check(w, "a cut moved after rendering", False)
    err = raises(ValueError, w.build, True)
    check("a shot that is not upscaled since is refused by name",
          "Shot 5 not upscaled" in err, err)
    w.R.upscale(w.id)
    movie_check(w, "a cut moved after rendering, upscaled", True)
    w.change(lambda p: p["settings"].update(codec="ProRes"))
    out = movie_check(w, "upscaled to ProRes", True)
    check("a ProRes movie is a .mov, and a new codec undoes no clip",
          out["filename"] == "test_song_upscaled_003.mov"
          and out["warnings"] == [], out)
    w.change(lambda p: p["settings"].update(codec="H.264"))
    # clip 1 of a run upscaled again: its next clip was refined onto the old
    row = R.rows_of(J.load(w.id))[0]
    w.up(R.state_for(J.load(w.id), row, J.load(w.id)["shots"][0]), clip=1)
    err = raises(ValueError, w.build, True)
    check("an upscale onto a clip that was redone is refused",
          "Shot 2 not upscaled" in err, err)
    w.R.upscale(w.id)
    list_checks(w)

    before = sorted(os.listdir(folder))
    w.change(lambda p: w.shot(p, "s4").update(prompt="brighter 4"))
    out = w.build(False)
    check("a shot that only looks old is a warning", out["warnings"] == [
        "Shot 4 made with an earlier prompt or earlier settings."],
        out["warnings"])
    os.remove(out["path"])
    w.change(lambda p: w.shot(p, "s4").update(sound="free"))
    os.remove(R._slot(*w.slot("s8")))
    err = raises(ValueError, w.build, False)
    check("missing and changed shots are refused by name",
          "Shot 8 not rendered" in err
          and "Shot 4 changed since rendered" in err, err)
    w.render()

    # a clip video cut short, whatever the records say
    path = w.view.clip_video(*w.slot("s3"))
    keep = path + ".keep"
    os.rename(path, keep)
    w.vo.write_video([picture(k, 3) for k in range(30)], None, 0, path,
                     "libx264", 16, "veryfast")
    err = raises(ValueError, w.build, False)
    check("a clip video with too few frames is refused by name",
          "Shot 3's video has 30 frames" in err, err)
    os.remove(path)
    w.vo.write_video([np.zeros((32, 32, 3), np.uint8)] * J.load_progress(
        w.id)["shots"]["s3"]["frames"], None, 0, path, "libx264", 16,
        "veryfast")
    err = raises(ValueError, w.build, False)
    check("one of another size too", "Shot 3 is 32x32" in err, err)
    os.remove(path)
    os.rename(keep, path)

    def stop(**kw):
        if kw.get("fraction", 0) > 0.4:
            base.STOP[0] = True
    err = raises(base.Interrupted, w.M.build, w.id, False, stop)
    base.STOP[0] = False
    check("Stop leaves no half movie and no working folder", err
          and sorted(os.listdir(folder)) == before,
          (err, before, sorted(os.listdir(folder))))
    # a take picked while the movie is written does not get into it
    w.render()
    w.render(["s4"])
    chain, clip = w.slot("s4")

    def pick(**kw):
        if kw.get("shot") == "s2":
            w.view.pick_take(chain, clip, 1)
    out = w.M.build(w.id, False, pick)
    check("another take picked meanwhile does not change the movie",
          movie_of(out["path"])[0] == w.expect(1))


def main(root):
    load = install(root)
    w = Movies(root, load)
    for n in (0, 1, 959, 2 ** BITS - 1):
        if read(picture(n, 9)) != (n, 9):
            check("the test's own pictures can be read", False)
    frame_checks(w)
    refuse_checks(w)
    print()
    print("FAILED: %s" % ", ".join(base.FAILS) if base.FAILS
          else "All music video movie checks pass.")
    sys.exit(1 if base.FAILS else 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        main(folder)
