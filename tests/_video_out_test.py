"""Writing and reading video files for H3 Chain Upscale and Disk Decode.

Real encodes through PyAV, so it needs PyAV (ComfyUI ships it), numpy and
Pillow. No ComfyUI, torch or GPU.

    python tests/_video_out_test.py
"""

import io
import os
import re
import sys
import tempfile
import types
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from PIL import Image

pkg = types.ModuleType("vo_pkg")
pkg.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["vo_pkg"] = pkg
from vo_pkg import video_out as vo  # noqa: E402

import av  # noqa: E402

W, H, N, RATE = 64, 48, 30, 32000


def frames(folder):
    """N PNG frames, each a different shade, so frame order can be read."""
    paths = []
    for i in range(N):
        p = os.path.join(folder, "%08d.png" % i)
        Image.fromarray(np.full((H, W, 3), i * 8, np.uint8)).save(p)
        paths.append(p)
    return paths


def moving_frames(folder, count, seed):
    """count PNG frames of a pattern that drifts a little each frame, the
    kind of picture x264 codes with B-frames. A bar's shade says which
    frame it is."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (H, W * 2, 3), dtype=np.uint8)
    os.makedirs(folder, exist_ok=True)
    paths = []
    for i in range(count):
        img = np.ascontiguousarray(base[:, i % W:i % W + W])
        img[:8, :] = (i * 2) % 256
        p = os.path.join(folder, "%08d.png" % i)
        Image.fromarray(img).save(p)
        paths.append(p)
    return paths


def probe(p):
    with av.open(p) as c:
        v = next(s for s in c.streams if s.type == "video")
        a = next((s for s in c.streams if s.type == "audio"), None)
        count = sum(1 for _ in c.decode(v))
        return {"codec": v.codec_context.name, "frames": count,
                "size": (v.codec_context.width, v.codec_context.height),
                "audio": a.codec_context.name if a else None,
                "tag": v.codec_tag}


def shades(p):
    with av.open(p) as c:
        return [int(f.to_ndarray(format="gray").mean())
                for f in c.decode(video=0)]


def bars(p):
    """The frame number each decoded frame carries in its top bar."""
    with av.open(p) as c:
        return [int(round(f.to_ndarray(format="gray")[:8].mean()))
                for f in c.decode(video=0)]


def x264_options(p):
    """The settings x264 writes into every file it makes."""
    with open(p, "rb") as handle:
        data = handle.read()
    m = re.search(rb"options: ([^\x00]+)", data)
    return m.group(1).decode("latin-1") if m else ""


def reordered(p):
    """True when some frame is decoded before a frame shown ahead of it,
    which only happens with B-frames."""
    _, _, _, frames = vo._scan(p)
    shown = [f[0] for f in sorted(frames, key=lambda f: f[1])]
    return shown != sorted(shown)


def copy_join(d, wave):
    """Clips written with a keyframe where the movie cuts them join by
    copying: frame-exact, no decode, no second compression."""
    paths = frames(d)
    long_wave = np.concatenate([wave, wave], axis=1)[:, :int(52 / 24.0 * RATE)]
    for codec, ext, tag in (("libx264", "mp4", "avc1"),
                            ("libx265", "mp4", "hvc1"),
                            ("prores_ks", "mov", None)):
        a = os.path.join(d, "ca_%s.%s" % (codec, ext))
        b = os.path.join(d, "cb_%s.%s" % (codec, ext))
        # clip a is cut at 22, clip b kept whole: 22 + 30 frames
        # keyframes where the movie may cut: frame 23, and the last frame
        # so a clip kept whole ends cleanly
        vo.write_video(paths, wave, RATE, a, codec, 18, "veryfast",
                       keyframes=[22, 29])
        vo.write_video(list(reversed(paths)), wave, RATE, b, codec, 18,
                       "veryfast", keyframes=[22, 29])
        movie = os.path.join(d, "movie." + ext)
        got = vo.join_copies([(a, 0, 22), (b, 0, None)], long_wave, RATE,
                             movie, pcm=codec == "prores_ks")
        assert got == 52, got
        p = probe(movie)
        assert p["frames"] == 52 and p["audio"] == (
            "pcm_s16le" if codec == "prores_ks" else "aac"), p
        if tag:
            assert p["tag"] == tag, p
        # picture: clip a's first 22 frames, then all of clip b, unchanged
        want = shades(a)[:22] + shades(b)
        have = shades(movie)
        assert max(abs(x - y) for x, y in zip(want, have)) <= 1, (want, have)
        with av.open(movie) as c:
            secs = float(c.duration) / av.time_base
        assert abs(secs - 52 / 24.0) < 0.1, secs
        # the other way round: clip a whole, clip b from its frame 23,
        # where the movie cuts a clip whose head holds the previous clip's
        movie2 = os.path.join(d, "movie2." + ext)
        got = vo.join_copies([(a, 0, None), (b, 22, None)], None, 0, movie2)
        assert got == 38, got
        want = shades(a) + shades(b)[22:]
        have = shades(movie2)
        assert len(have) == 38 and max(
            abs(x - y) for x, y in zip(want, have)) <= 1, (want, have)
    print("copy join: H.264, H.265 (hvc1) and ProRes clips join frame-exact, "
          "untouched, with new sound, cut at either end of a clip")

    # refused, with nothing written, when a clip cannot be cut or the clips
    # were encoded differently
    plain = os.path.join(d, "plain.mp4")
    # same settings as clip a, but its only extra keyframe is at frame 6
    vo.write_video(paths, wave, RATE, plain, "libx264", 18, "veryfast",
                   keyframes=[5])
    other = os.path.join(d, "other.mp4")
    vo.write_video(paths, None, 0, other, "libx264", 30, "veryfast",
                   keyframes=[22])
    a = os.path.join(d, "ca_libx264.mp4")
    for parts, needle in (([(plain, 0, 22), (a, 0, None)],
                           "no keyframe at frame 23"),
                          ([(a, 0, None), (plain, 22, None)],
                           "no keyframe at frame 23"),
                          ([(a, 0, 22), (other, 0, None)],
                           "encoded differently"),
                          ([(a, 0, 40), (a, 0, None)],
                           "30 frames, frames 1 to 40 are wanted"),
                          ([(other, 0, None), (a, 22, None)],
                           "does not end on a keyframe")):
        movie = os.path.join(d, "refused.mp4")
        try:
            vo.join_copies(parts, None, 0, movie)
        except vo.CopyRefused as e:
            assert needle in str(e), (needle, str(e))
        else:
            raise AssertionError("joined: %s" % needle)
        assert not os.path.exists(movie) and \
            not os.path.exists(movie + ".partial")
    print("copy join refused, nothing written: no keyframe at the cut, "
          "different encoder settings, too few frames")


def bframe_join(d):
    """Clips the way Chain Upscale writes them: B-frames on, one keyframe
    where the movie cuts each clip but the last. Three clips of 124
    frames, a 22 frame pin and a 17 frame Geiru drop, so each cut is at
    frame 85. The movie has to be every kept frame, in order, untouched."""
    count, cut = 124, 124 - 22 - 17
    for codec in ("libx264", "libx265"):
        clips = []
        for k in range(3):
            paths = moving_frames(os.path.join(d, "bf_%s_%d" % (codec, k)),
                                  count, seed=k)
            clip = os.path.join(d, "bf_%s_%d.mp4" % (codec, k))
            vo.write_video(paths, None, 0, clip, codec, 18, "veryfast",
                           keyframes=[cut] if k < 2 else [])
            clips.append(clip)
        assert reordered(clips[0]), "%s used no B-frames" % codec
        if codec == "libx264":
            opts = x264_options(clips[0])
            assert "sliced_threads=0" in opts, opts
            assert re.search(r"\bslices=", opts) is None or \
                "slices=1 " in opts or "slices=0" in opts, opts
            assert re.search(r"\bbframes=[1-9]", opts), opts
        movie = os.path.join(d, "bf_%s_movie.mp4" % codec)
        parts = [(clips[0], 0, cut), (clips[1], 0, cut), (clips[2], 0, None)]
        got = vo.join_copies(parts, None, 0, movie)
        assert got == cut * 2 + count, got
        want = bars(clips[0])[:cut] + bars(clips[1])[:cut] + bars(clips[2])
        have = bars(movie)
        assert len(have) == len(want), (len(have), len(want))
        assert max(abs(x - y) for x, y in zip(want, have)) <= 1, \
            [(i, x, y) for i, (x, y) in enumerate(zip(want, have))
             if abs(x - y) > 1][:5]
    print("B-frames: H.264 and H.265 clips use them, x264 runs without "
          "sliced threads, and a 3-clip movie copies frame-exact across "
          "the cuts")


def moving_arrays(count, seed):
    """count frames handed over as arrays, not PNGs, the way 48 fps frames
    reach the writer. The top bar's shade is the frame number."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (H, W * 2, 3), dtype=np.uint8)
    for i in range(count):
        img = np.ascontiguousarray(base[:, i % W:i % W + W])
        img[:8, :] = i % 256
        yield img


def rate_48(d, wave):
    """48 fps: frames handed over as arrays, the movie cut twice as far in,
    copied frame-exact, the same length as at 24, sound in sync."""
    count, cut = 62, 62 - 22 - 17          # 24 fps clip, Geiru drop on
    clips = []
    for k in range(3):
        clip = os.path.join(d, "r48_%d.mp4" % k)
        got = vo.write_video(lambda k=k: moving_arrays(count * 2, k), wave,
                             RATE, clip, "libx264", 18, "veryfast",
                             keyframes=[cut * 2] if k < 2 else [], fps=48)
        assert got == count * 2, got
        clips.append(clip)
    with av.open(clips[0]) as c:
        v = next(s for s in c.streams if s.type == "video")
        assert int(round(float(v.average_rate))) == 48, v.average_rate
        secs = float(c.duration) / av.time_base
    assert abs(secs - count / 24.0) < 0.1, secs
    assert reordered_at(clips[0], 48), "no B-frames at 48 fps"
    movie = os.path.join(d, "r48_movie.mp4")
    parts = [(clips[0], 0, cut * 2), (clips[1], 0, cut * 2),
             (clips[2], 0, None)]
    got = vo.join_copies(parts, None, 0, movie, fps=48)
    assert got == (cut * 2) * 2 + count * 2, got
    want = bars(clips[0])[:cut * 2] + bars(clips[1])[:cut * 2] + \
        bars(clips[2])
    have = bars(movie)
    assert len(have) == len(want) and max(
        abs(x - y) for x, y in zip(want, have)) <= 1
    with av.open(movie) as c:
        secs = float(c.duration) / av.time_base
    assert abs(secs - (cut * 2 + count) / 24.0) < 0.1, secs
    # 48 fps clips are not joined as if they were 24
    try:
        vo.join_copies(parts, None, 0, os.path.join(d, "r48_bad.mp4"))
    except vo.CopyRefused as e:
        assert "24 fps grid" in str(e), str(e)
    else:
        raise AssertionError("48 fps clips joined on a 24 fps grid")
    try:
        vo.write_video([np.zeros((H, W, 3), np.uint8)], None, 0,
                       os.path.join(d, "r30.mp4"), "libx264", 18,
                       "veryfast", fps=30)
    except ValueError as e:
        assert "24, 48" in str(e), str(e)
    else:
        raise AssertionError("30 fps accepted")
    try:
        vo.write_video([np.zeros((H, W), np.uint8)], None, 0,
                       os.path.join(d, "rgray.mp4"), "libx264", 18,
                       "veryfast")
    except ValueError as e:
        assert "RGB uint8" in str(e), str(e)
    else:
        raise AssertionError("a gray frame accepted")
    print("48 fps: frames as arrays, %d frame clips at 48, a 3-clip movie "
          "copied frame-exact at twice the cut, same length as 24, other "
          "rates refused" % (count * 2))


def reordered_at(p, fps):
    _, _, _, frames = vo._scan(p, fps)
    shown = [f[0] for f in sorted(frames, key=lambda f: f[1])]
    return shown != sorted(shown)


class FullDisk:
    """A container on a disk that fills up: after `room` packets every write
    fails, and so does closing, which writes too."""

    def __init__(self, real, room):
        self.real, self.room = real, room

    def __getattr__(self, name):
        return getattr(self.real, name)

    def mux(self, packets):
        self.room -= 1
        if self.room < 0:
            raise OSError(28, "No space left on device")
        self.real.mux(packets)

    def close(self):
        self.real.close()
        raise OSError(28, "No space left on device")


def full_disk(d, paths, wave):
    clip = os.path.join(d, "fd_clip.mp4")
    vo.write_video(paths, wave, RATE, clip, "libx264", 18, "veryfast",
                   keyframes=[22, 29])
    out = os.path.join(d, "fd.mp4")
    real = av.open

    def write():
        vo.write_video(paths, wave, RATE, out, "libx264", 18, "veryfast")

    def join():
        vo.join_copies([(clip, 0, None), (clip, 0, None)], wave, RATE, out)
    for work in (write, join):
        for room in (35, 10 ** 6):      # partway, and only at the very end
            def opened(file, mode=None, **kw):
                c = real(file, mode=mode, **kw)
                return FullDisk(c, room) if mode == "w" else c
            with patch.object(av, "open", opened):
                try:
                    work()
                except OSError as e:
                    assert e.errno == 28, e
                else:
                    raise AssertionError("a full disk went unnoticed")
            left = [n for n in os.listdir(d) if n.startswith("fd.")]
            assert not left, (work.__name__, room, left)
    print("full disk: an error, and no unfinished file is left behind")


def foreign(p, count, rate, w=W, h=H, codec="libx264", sound=0, pix="yuv420p",
            tags=(), shade=None):
    """A video another program made."""
    with av.open(p, "w") as c:
        s = c.add_stream(codec, rate=rate)
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt = w, h, pix
        if codec == "libx264":
            cc.options = {"preset": "ultrafast"}
        for k, v in dict(tags).items():
            setattr(cc, k, v)
        a = c.add_stream("pcm_s16le", rate=sound, layout="stereo") \
            if sound else None
        for i in range(count):
            f = av.VideoFrame.from_ndarray(np.full(
                (h, w, 3), shade or i % 250, np.uint8), format="rgb24")
            f = f.reformat(format=pix, dst_colorspace=dict(tags).get(
                "colorspace"))
            c.mux(s.encode(f))
        c.mux(s.encode(None))
        if a:
            f = av.AudioFrame.from_ndarray(
                np.zeros((1, sound), np.int16), format="s16", layout="stereo")
            f.sample_rate = sound
            c.mux(a.encode(f))
            c.mux(a.encode(None))


def previews(d):
    src, dst = os.path.join(d, "pv.mp4"), os.path.join(d, "pv_out.mp4")
    for rate in (Fraction(24000, 1001), Fraction(30000, 1001)):
        foreign(src, 560, rate)
        vo._reencode(src, dst, None)
        with av.open(dst) as c:
            v = c.streams.video[0]
            times = [float(f.pts * f.time_base) for f in c.decode(v)]
        assert len(times) == 560 and abs(
            times[-1] - times[0] - 559 / rate) < 1e-3, (rate, len(times))
    print("preview copy: 560 frames at 23.976 and 29.97 fps, at their own "
          "rate")

    src = os.path.join(d, "pv.mkv")
    foreign(src, 5, 24, 65, 49, "ffv1", 192000)
    assert vo._reencode(src, dst, None) == 5
    p = probe(dst)
    assert p["size"] == (66, 50) and p["audio"] == "aac", p
    print("preview copy: an odd size and 192 kHz sound work")

    red, src = (200, 40, 30), os.path.join(d, "pv_red.mp4")

    def colors(p):
        """A file's color label, and the YUV values of its frames."""
        with av.open(p) as c:
            cc = c.streams.video[0].codec_context
            yuv = next(c.decode(video=0)).to_ndarray()
            return ((cc.colorspace, cc.color_primaries, cc.color_trc,
                     cc.color_range), yuv.astype(int))
    for name, tag in (("BT.709", 1), ("BT.601", 6)):
        foreign(src, 3, 24, tags={"colorspace": tag, "color_primaries": tag,
                                  "color_trc": tag, "color_range": 1},
                shade=red)
        vo._reencode(src, dst, None)
        was, got = colors(src), colors(dst)
        assert got[0] == was[0] == (tag, tag, tag, 1), (name, got[0])
        assert abs(got[1] - was[1]).max() <= 3, name
    print("preview copy: keeps the source's color label, so the colors stay")
    # RGB video is turned into YUV, which its own label doesn't fit
    src = os.path.join(d, "pv_rgb.mkv")
    foreign(src, 3, 24, codec="ffv1", pix="bgr0", tags={"colorspace": 0},
            shade=red)
    vo._reencode(src, dst, None)
    with av.open(dst) as c:
        assert c.streams.video[0].codec_context.colorspace == 2
    print("preview copy: RGB video is not labelled as RGB once it is YUV")


def main():
    wave = (np.sin(np.arange(int(N / 24.0 * RATE)) / 20.0)[None]
            .repeat(2, 0) * 0.3).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        paths = frames(d)

        out = os.path.join(d, "a.mp4")
        assert vo.write_video(paths, wave, RATE, out, "libx264", 18,
                              "veryfast") == N
        p = probe(out)
        assert p == {"codec": "h264", "frames": N, "size": (W, H),
                     "audio": "aac", "tag": "avc1"}, p
        print("H.264: %d frames with AAC sound" % N)

        out = os.path.join(d, "b.mp4")
        vo.write_video(paths, None, 0, out, "libx265", 20, "ultrafast")
        p = probe(out)
        assert p["codec"] == "hevc" and p["tag"] == "hvc1" and \
            p["audio"] is None and p["frames"] == N, p
        print("H.265: tagged hvc1, silent when there is no sound")

        out = os.path.join(d, "c.mov")
        vo.write_video(paths, wave, RATE, out, vo.PRORES, 18, "medium")
        p = probe(out)
        assert p["codec"] == "prores" and p["audio"] == "pcm_s16le" and \
            p["frames"] == N, p
        print("ProRes 422 HQ: a .mov with PCM sound")

        # These frames are 64x48. NVENC's own probe is 256 and can succeed
        # on a card that still refuses this size, so the small-file cases
        # stay on the CPU path.
        saved_gpu = dict(vo._GPU_CHECKED)
        vo._GPU_CHECKED["h264_nvenc"] = False
        vo._GPU_CHECKED["hevc_nvenc"] = False
        try:
            info = {}
            out = os.path.join(d, "d.mp4")
            vo.write_video(lambda: iter(paths), wave, RATE, out, "libx264",
                           18, "veryfast", gpu=True, info=info)
            assert info == {"encoder": "libx264"}, info
            assert probe(out)["frames"] == N
            print("GPU on but unavailable: made on the CPU")

            # GPU that fails partway: made again from a fresh frame source
            vo._GPU_CHECKED["h264_nvenc"] = True
            real_write = vo._write

            def fail_gpu(*args, **kwargs):
                gpu_name = args[9] if len(args) > 9 else kwargs.get("gpu_name")
                if gpu_name:
                    raise RuntimeError("forced gpu failure")
                return real_write(*args, **kwargs)

            vo._write = fail_gpu
            try:
                info = {}
                out = os.path.join(d, "e.mp4")
                vo.write_video(lambda: iter(paths), None, 0, out, "libx264",
                               18, "veryfast", gpu=True, info=info)
                assert info == {"encoder": "libx264"} and \
                    probe(out)["frames"] == N
                assert not os.path.exists(out + ".partial")
            finally:
                vo._write = real_write
        finally:
            vo._GPU_CHECKED.clear()
            vo._GPU_CHECKED.update(saved_gpu)
        print("GPU failing partway: made again on the CPU, nothing left "
              "behind")

        # a frame of the wrong size is refused, not retried
        bad = list(paths)
        Image.fromarray(np.zeros((H, W + 2, 3), np.uint8)).save(bad[5])
        try:
            vo.write_video(bad, None, 0, os.path.join(d, "f.mp4"))
        except ValueError as e:
            assert "the first frame is" in str(e)
        else:
            raise AssertionError("a wrong-size frame was accepted")
        assert not os.path.exists(os.path.join(d, "f.mp4.partial"))
        Image.fromarray(np.full((H, W, 3), 40, np.uint8)).save(bad[5])

        # the browser preview copy of a ProRes file
        src = os.path.join(d, "c.mov")
        name = vo.preview_name(src)
        assert name == vo.preview_name(src) and name.endswith(".mp4")
        dst = os.path.join(d, name)
        vo.make_preview(src, dst)
        p = probe(dst)
        assert p["codec"] == "h264" and p["frames"] == N and \
            p["size"] == (W, H) and p["audio"] == "aac", p
        mtime = os.stat(dst).st_mtime_ns
        vo.make_preview(src, dst)
        assert os.stat(dst).st_mtime_ns == mtime, "made once"
        print("preview copy: H.264 + AAC, same size and frame count, made "
              "once")

        # one frame as a PNG, the right one
        png = vo.grab_frame(os.path.join(d, "a.mp4"), 20)
        with Image.open(io.BytesIO(png)) as im:
            assert im.size == (W, H)
            shade = int(np.asarray(im.convert("L")).mean())
        assert abs(shade - 160) <= 6, shade
        with Image.open(io.BytesIO(vo.grab_frame(
                os.path.join(d, "a.mp4"), 999))) as im:
            assert abs(int(np.asarray(im.convert("L")).mean()) - 232) <= 6
        print("frame grab: frame 20 is frame 20; past the end is the last")

        full_disk(d, paths, wave)
        previews(d)
        copy_join(d, wave)
        bframe_join(d)
        rate_48(d, np.concatenate([wave] * 3, axis=1)[
            :, :int(62 / 24.0 * RATE)])

    print("video out test passed")


if __name__ == "__main__":
    main()
