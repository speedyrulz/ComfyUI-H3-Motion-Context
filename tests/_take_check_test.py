"""The check-takes skill's script (take_check.py): real little videos in a
made-up ComfyUI folder. Needs numpy, PyAV and Pillow. No torch, no ComfyUI.

    python tests/_take_check_test.py
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(HERE, ".claude", "skills", "check-takes", "take_check.py")
if not os.path.isfile(SCRIPT):
    print("SKIP: no .claude folder in this copy")
    sys.exit(0)
import av                       # noqa: E402
import numpy as np              # noqa: E402
from PIL import Image           # noqa: E402

FAILS = []
PID = "test_song-abc123"


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else " %s" % detail))
    if not ok:
        FAILS.append(name)


def video(path, light):
    with av.open(path, "w") as box:
        stream = box.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        for v in light:
            picture = np.full((96, 160, 3), int(v), np.uint8)
            box.mux(stream.encode(av.VideoFrame.from_ndarray(picture)))
        box.mux(stream.encode())


def takes(root, run, clip, shot, head, lights, picked):
    folder = os.path.join(root, "output", "Nexus", "MusicVideo", PID, run,
                          "video", "takes", "clip_%05d" % clip)
    os.makedirs(folder)
    rows = []
    for n, light in enumerate(lights, 1):
        video(os.path.join(folder, "take_%03d.mp4" % n), light)
        rows.append({"take": n, "made": float(n), "music_video": json.dumps(
            {"shot": shot, "made": {"clip": clip, "head": head}})})
    with open(os.path.join(folder, "takes.json"), "w") as f:
        json.dump({"picked": picked, "takes": rows}, f)


def run(root, *args):
    done = subprocess.run([sys.executable, SCRIPT, root, *args],
                          capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


def row(text, take):
    """The columns of one take: bright, start, end, dark %, flashes, jump."""
    for line in text.splitlines():
        part = line.split()
        if part and part[0].rstrip("*") == str(take) and len(part) > 6:
            return [float(p.rstrip("%")) for p in part[1:7]], line
    return [0] * 6, "no take %d in: %s" % (take, text)


def main():
    with tempfile.TemporaryDirectory() as root:
        user = os.path.join(root, "user", "h3_motion_context", "music_video", PID)
        os.makedirs(user)
        os.makedirs(os.path.join(root, "input", "sub"))
        shots = [
            {"id": "a", "start": 48, "end": 120, "join": "cut", "sings": True},
            {"id": "b", "start": 120, "end": 192, "join": "continue"}]
        with open(os.path.join(user, "project.json"), "w") as f:
            json.dump({"id": PID, "name": "Test", "shots": shots,
                       "stem": {"name": "sub/voice.wav"},
                       "cast": [{"role": "performer", "name": "her.png"}]}, f)
        Image.new("RGB", (50, 80), "red").save(
            os.path.join(root, "input", "her.png"))
        # silent, then a tone from song second 3: a second into shot 1
        rate = 8000
        t = np.arange(8 * rate) / rate
        tone = (np.sin(2 * np.pi * 220 * t) * (t >= 3) * 12000).astype(np.int16)
        with av.open(os.path.join(root, "input", "sub", "voice.wav"), "w") as box:
            stream = box.add_stream("pcm_s16le", rate=rate, layout="mono")
            frame = av.AudioFrame.from_ndarray(tone[None], "s16", "mono")
            frame.rate = rate
            box.mux(stream.encode(frame))
            box.mux(stream.encode())
        lead = [250] * 12       # never in the movie
        steady = [80] * 72
        flash = [80 if i // 4 % 2 else 20 for i in range(72)]     # 3 a second
        fade = list(np.linspace(100, 20, 72))
        takes(root, "r_a", 1, "a", 12,
              [lead + steady, lead + flash, lead + [6] * 72, lead + fade], 1)
        takes(root, "r_a", 2, "b", 22, [[80] * 72], 1)

        code, text = run(root, "TEST_song", "1", "--sheets", os.path.join(root, "s"))
        check("runs", code == 0, text)
        got, line = row(text, 1)
        check("steady: the lead-in is left out", abs(got[0] - 80) < 3, line)
        check("steady: no flashes, no remark", got[4] == 0 and line.split()[-1]
              .replace(".", "").isdigit(), line)
        check("the take in use is marked", "1*" in line, line)
        got, line = row(text, 2)
        check("flashing: counted", 2.3 <= got[4] <= 3.1 and "FLICKERS" in line, line)
        got, line = row(text, 3)
        check("dark: said, against the shot next to it",
              "very dark" in line and "darker than the shots" in line
              and got[3] == 100, line)
        got, line = row(text, 4)
        check("a fade is not a flash", got[4] == 0 and "fades out" in line, line)
        check("the shot next to it is measured", "shot 2 next to it: bright" in text, text)
        sheets = sorted(os.listdir(os.path.join(root, "s")))
        check("a sheet per take", len(sheets) == 4, sheets)

        code, text = run(root, "test_song", "1", "--takes", "1", "--sheets",
                         os.path.join(root, "z"), "--zoom", "0.75-1.25",
                         "--crop", "0.25,0,0.5,1")
        check("zoom runs", code == 0, text)
        page = np.asarray(Image.open(os.path.join(
            root, "z", "shot001_take001_zoom.jpg")).convert("RGB")).astype(int)
        # cells: the reference, then frames 18 to 30; the voice starts at 24
        h = page.shape[0] // 4
        bars = [page[(i // 4) * h + h - 11, i % 4 * 400 + 180, 1] > 150
                for i in range(1, 14)]
        check("the voice bar starts with the voice",
              bars[:5] == [False] * 5 and all(bars[7:]), bars)

        code, text = run(root, "test_song", "2")
        check("a shot that carries on has no lead-in in its video",
              code == 0 and abs(row(text, 1)[0][0] - 80) < 3, text)
        for name, args in (("shot", ("test_song", "9")),
                           ("project", ("other", "1")),
                           ("take", ("test_song", "1", "--takes", "9")),
                           ("crop", ("test_song", "1", "--crop", "0.5,0,0.9,1"))):
            code, text = run(root, *args)
            check("a wrong %s is explained" % name,
                  code == 1 and text.startswith("take_check: "), text)
    print("%d failed" % len(FAILS) if FAILS else "All take check checks pass.")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
