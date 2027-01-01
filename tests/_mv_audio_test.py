"""H3 Music Video's sound: beats, downbeats, sections and singing
(mv_audio.py), the model files (mv_models.py) and the vocal separator
(mv_vocals.py). Needs numpy and scipy. The separator's own checks also need
torch, and the last ones the installed model and Windows' speech voice; what
is missing is skipped. Runs on the CPU, about a minute with the model.

    python tests/_mv_audio_test.py
    set MV_MODELS=C:/path/to/ComfyUI/models     (default C:/ai/ComfyUI/models)
"""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import wave

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
for _name in ("torchaudio", "librosa", "soundfile", "rotary_embedding_torch",
              "beartype"):
    sys.modules[_name] = None           # an import of these fails the test

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_pkg = types.ModuleType("mvaudio_pkg")
_pkg.__path__ = [_PKG_DIR]
sys.modules["mvaudio_pkg"] = _pkg
_fp = types.ModuleType("folder_paths")
_fp.models_dir = os.environ.get("MV_MODELS", "C:/ai/ComfyUI/models")
sys.modules["folder_paths"] = _fp

from mvaudio_pkg import mv_audio, mv_models, mv_vocals  # noqa: E402

FAILS = []
RATE = 44100


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" else ""))
    if not ok:
        FAILS.append(name)


def raises(kind, fn, *a, **k):
    try:
        fn(*a, **k)
    except kind as e:
        return str(e) or kind.__name__
    return ""


# ----------------------------------------------------------- synthetic songs

def hit(out, at, kind, level=1.0, rng=np.random.default_rng(3)):
    i = int(round(at * RATE))
    n = min(int(0.12 * RATE), len(out) - i)
    if n <= 0:
        return
    t = np.arange(n) / float(RATE)
    if kind == "click":
        v = rng.standard_normal(n) * np.exp(-t / 0.008)
    elif kind == "kick":
        v = np.sin(2 * np.pi * 65 * t) * np.exp(-t / 0.05) * 1.5
    elif kind == "snare":
        v = rng.standard_normal(n) * np.exp(-t / 0.03) * 0.6
    else:                               # hat
        v = np.diff(rng.standard_normal(n + 1)) * np.exp(-t / 0.01) * 0.15
    out[i:i + n] += (v * level * 0.5).astype(np.float32)


def clicks(times, duration):
    out = np.zeros(int(duration * RATE), np.float32)
    for t in times:
        hit(out, t, "click")
    return out


def band(bpm, bars, offset, shift=0):
    """Drums and one chord a bar; bar lines start `shift` beats in. Returns
    (signal, beat times, downbeat times)."""
    step = 60.0 / bpm
    count = bars * 4
    beats = [offset + step * i for i in range(count)]
    out = np.zeros(int((beats[-1] + step) * RATE), np.float32)
    chords = ((220, 277.2, 329.6), (174.6, 220, 261.6), (196, 246.9, 293.7),
              (146.8, 185, 220))
    for i, at in enumerate(beats):
        in_bar = (i - shift) % 4
        hit(out, at, "kick" if in_bar in (0, 2) else "snare",
            1.3 if in_bar == 0 else 1.0)
        hit(out, at + step / 2, "hat")
        chord = chords[((i - shift) // 4) % 4]
        a, b = int(at * RATE), min(len(out), int((at + step) * RATE))
        t = np.arange(a, b) / float(RATE)
        for f in chord:
            out[a:b] += (0.04 * np.sin(2 * np.pi * f * t)).astype(np.float32)
    downs = [t for i, t in enumerate(beats) if (i - shift) % 4 == 0]
    return out, beats, downs


def errors(true, found):
    found = np.array(found)
    return np.array([np.min(np.abs(found - t)) for t in true])


def stereo(x):
    return np.stack([x, x])


def beat_checks(name, signal, true):
    out = mv_audio.analyse(stereo(signal), RATE)
    found = out["beats"]
    err = errors(true, found) if found else np.array([9.0])
    count = len(found) / float(len(true))
    check("beats %s: median %.1f ms, 90%% %.1f ms, %d of %d"
          % (name, np.median(err) * 1000, np.percentile(err, 90) * 1000,
             len(found), len(true)),
          np.median(err) < 0.030 and 0.92 <= count <= 1.08)
    return out


def test_beats():
    for bpm, offset in ((72, 0.37), (96, 0.05), (120, 0.0), (128, 1.234),
                        (150, 0.61), (174, 0.2)):
        true = [offset + i * 60.0 / bpm for i in range(int(bpm * 30 / 60))]
        out = beat_checks("clicks %d bpm from %.2f s" % (bpm, offset),
                          clicks(true, true[-1] + 1.0), true)
        check("tempo %d" % bpm, abs(out["tempo"] - bpm) < bpm * 0.02,
              out["tempo"])
    # 100 bpm, then 132
    true = [0.3 + i * 0.6 for i in range(36)]
    true += [true[-1] + (i + 1) * 60.0 / 132 for i in range(48)]
    out = beat_checks("tempo change 100 to 132",
                      clicks(true, true[-1] + 1.0), true)
    gaps = np.diff(out["beats"])
    check("both tempos followed",
          abs(np.median(gaps[:30]) - 0.6) < 0.015
          and abs(np.median(gaps[-35:]) - 60.0 / 132) < 0.015,
          (np.median(gaps[:30]), np.median(gaps[-35:])))


def test_downbeats_and_sections():
    for bpm in (68, 84, 100, 140):      # hats and backbeat: no double or half
        signal, true, _ = band(bpm, 10, 0.4)
        beat_checks("band at %d bpm" % bpm, signal, true)
    for shift in (0, 1, 3):
        signal, true, downs = band(112, 16, 0.25, shift)
        out = beat_checks("band, bar line %d beats in" % shift, signal, true)
        err = errors(out["downbeats"], downs)
        check("downbeats at shift %d" % shift,
              len(out["downbeats"]) >= 14 and np.median(err) < 0.05,
              np.median(err))
    moved = mv_audio.shift_downbeat(out, 1)
    check("shift_downbeat moves the bar lines one beat",
          moved["downbeats"][0] == out["beats"][
              (out["beats"].index(out["downbeats"][0]) + 1) % 4]
          and out["downbeats"] != moved["downbeats"])
    check("shift_downbeat four beats is no change",
          mv_audio.shift_downbeat(out, 4)["downbeats"] == out["downbeats"])

    quiet, _, _ = band(120, 8, 0.0)
    loud, _, _ = band(120, 16, 0.0)
    rng = np.random.default_rng(5)
    for f in (880.0, 1318.5):
        t = np.arange(len(loud)) / float(RATE)
        loud = loud + (0.12 * np.sin(2 * np.pi * f * t)).astype(np.float32)
    loud = loud + 0.02 * rng.standard_normal(len(loud)).astype(np.float32)
    song = np.concatenate([quiet, loud, quiet])
    voice = np.zeros_like(song)
    a, b = len(quiet), len(quiet) + len(loud)
    t = np.arange(b - a) / float(RATE)
    voice[a:b] = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = mv_audio.analyse(stereo(song + voice), RATE, stereo(voice))
    secs = out["sections"]
    cover = (secs[0]["start"] == 0.0
             and abs(secs[-1]["end"] - len(song) / RATE) < 0.01
             and all(x["end"] == y["start"] for x, y in zip(secs, secs[1:])))
    check("sections cover the song without gaps", cover, secs)
    edges = [s["start"] for s in secs[1:]]
    check("the two changes are found",
          all(min(abs(e - want) for e in edges) < 1.1 for want in (16.0, 48.0)),
          edges)
    check("intro and outro without a voice",
          secs[0]["label"] == "intro" and secs[-1]["label"] == "outro",
          [s["label"] for s in secs])
    check("vocal spans follow the voice",
          len(out["vocal"]) == 1 and abs(out["vocal"][0][0] - 16.0) < 0.15
          and abs(out["vocal"][0][1] - 48.0) < 0.15, out["vocal"])
    check("analysis goes into JSON", bool(json.dumps(out)))


def test_vocals_and_edges():
    x = np.zeros(RATE * 6, np.float32)
    t = np.arange(RATE) / float(RATE)
    x[RATE:2 * RATE] = 0.3 * np.sin(2 * np.pi * 300 * t)
    x[4 * RATE:5 * RATE] = 0.2 * np.sin(2 * np.pi * 300 * t)
    x += 0.0005 * np.random.default_rng(1).standard_normal(len(x)).astype(
        np.float32)
    spans = mv_audio.vocal_activity(stereo(x), RATE)
    check("vocal activity: two stretches",
          len(spans) == 2 and abs(spans[0][0] - 1) < 0.1
          and abs(spans[1][1] - 5) < 0.15, spans)
    check("vocal activity: silence", mv_audio.vocal_activity(
        np.zeros((2, RATE)), RATE) == [])
    check("vocal activity: separator bleed is not singing",
          mv_audio.vocal_activity(stereo(x * 0.005), RATE, stereo(x)) == [])
    words = [{"w": "a", "start": 1.0, "end": 1.4},
             {"w": "b", "start": 1.5, "end": 2.0}]
    out = mv_audio.analyse(stereo(x), RATE, None, words)
    check("no stem: the word times say where the voice is",
          out["vocal"] == [[1.0, 2.0]], out["vocal"])
    for stem, told in ((stereo(x), []), (stereo(x), words), (None, [])):
        got = mv_audio.vocal_spans(stereo(x), RATE, stem, told)
        want = mv_audio.analyse(stereo(x), RATE, stem, told)["vocal"]
        check("the singing alone is what the whole analysis says (stem: %s, "
              "%d words)" % (stem is not None, len(told)),
              got == want and len(got) == (0 if stem is None else 2), got)
    out = mv_audio.analyse(np.zeros((2, RATE * 3), np.float32), RATE)
    check("silence analyses to nothing", out["beats"] == [] and
          out["tempo"] == 0.0 and len(out["sections"]) == 1 and
          bool(json.dumps(out)), out)
    out = mv_audio.analyse(np.zeros((2, 100), np.float32), RATE)
    check("a tiny file does not fail", out["beats"] == [])
    y = mv_audio.resample(stereo(x), 44100, 48000)
    check("resample length", y.shape == (2, 48000 * 6) and y.dtype ==
          np.float32, y.shape)
    check("resample to a given length",
          mv_audio.resample(y, 48000, 44100, len(x)).shape == (2, len(x)))


# ------------------------------------------------------------------- models

class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_models():
    real_dir, root = _fp.models_dir, tempfile.mkdtemp()
    real_open, spec = mv_models._open, dict(mv_models.MODELS["vocals"])
    data = {"config.yaml": b"abc" * 10, "model.safetensors": b"x" * 3000}
    try:
        _fp.models_dir = root
        mv_models.MODELS["vocals"]["files"] = [
            {"name": n, "url": "https://huggingface.co/r/resolve/v/" + n,
             "size": len(d), "sha256": hashlib.sha256(d).hexdigest()}
            for n, d in data.items()]
        msg = raises(FileNotFoundError, mv_models.path, "vocals")
        check("missing model names the button", "Download" in msg, msg)
        check("unknown id refused",
              raises(ValueError, mv_models.download, "../x") != "")
        for bad in ("http://huggingface.co/a", "https://example.com/a",
                    "https://huggingface.co.evil.com/a"):
            check("address refused: " + bad,
                  raises(ValueError, real_open, bad) != "")
        check("the file hosts are accepted", mv_models._trusted(
            "https://cas-bridge.xethub.hf.co/x?sig=1"))

        mv_models._open = lambda url: _Answer(b"y" * len(
            data[url.rsplit("/", 1)[1]]))
        msg = raises(ValueError, mv_models.download, "vocals")
        folder = mv_models.folder("vocals")
        check("a wrong checksum leaves nothing behind",
              "intact" in msg and os.listdir(folder) == [], msg)

        mv_models._open = lambda url: _Answer(data[url.rsplit("/", 1)[1]])
        seen = []
        mv_models.download("vocals", lambda f, n: seen.append(f))
        check("download", mv_models.path("vocals") == folder
              and sorted(os.listdir(folder)) == sorted(data)
              and seen[-1] == 1.0, seen[-3:])
        state = mv_models.status()["vocals"]
        check("status", state["installed"] and not state["missing"]
              and state["done"] == state["size"] == 3030
              and bool(json.dumps(mv_models.status())), state)

        os.remove(os.path.join(folder, "model.safetensors"))
        real_chunk, mv_models.CHUNK = mv_models.CHUNK, 1000
        msg = raises(mv_models.Cancelled, mv_models.download, "vocals",
                     lambda f, n: mv_models.cancel())
        mv_models.CHUNK = real_chunk
        check("cancel stops and cleans up", "cancel" in msg.lower()
              and os.listdir(folder) == ["config.yaml"], msg)
        mv_models.download("vocals")
        check("the next download works after a cancel",
              mv_models.status()["vocals"]["installed"])
    finally:
        mv_models._open = real_open
        mv_models.MODELS["vocals"].update(spec)
        _fp.models_dir = real_dir
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- separator

def test_separator_pieces():
    sizes = [2 * 2 * len(b) for b in mv_vocals.bands()]
    check("60 mel bands of the checkpoint's widths",
          len(sizes) == 60 and sum(sizes) == 7916 and sizes[:2] == [28, 24]
          and sizes[-1] == 520, (len(sizes), sum(sizes), sizes[:3]))
    rng = np.random.default_rng(2)
    for n in (1, 500, mv_vocals.STEP, mv_vocals.CHUNK,
              mv_vocals.CHUNK * 2 + 12345):
        x = rng.standard_normal((2, n)).astype(np.float32)
        y = mv_vocals.overlap_add(x, lambda part: part)
        check("overlap-add returns %d samples unchanged" % n,
              y.shape == x.shape and float(np.abs(y - x).max()) < 1e-5)

    def stop():
        raise KeyboardInterrupt
    check("check() stops the separation", raises(
        KeyboardInterrupt, mv_vocals.overlap_add,
        np.zeros((2, 10), np.float32), lambda p: p, check=stop) != "")

    try:
        import torch
    except ImportError:
        print("SKIP the network checks: no torch")
        return
    model = mv_vocals._network()
    x = torch.from_numpy(rng.standard_normal((2, 44100)).astype(np.float32))
    y = model.audio(model.spectrum(x), x.shape[-1])
    check("STFT and back", float((y - x).abs().max()) < 1e-4)
    spec = model.spectrum(x)
    check("bin order is frequency first, then channel", bool(torch.equal(
        spec[3], torch.stft(x, 2048, 441, 2048, torch.hann_window(2048),
                            return_complex=True)[1, 1])))


def speech(folder, text):
    """Windows' speech voice as (mono float32, rate), or None."""
    if sys.platform != "win32":
        return None
    path = os.path.join(folder, "say.wav")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, 16, 1); $s.SetOutputToWaveFile('%s', $f); "
        "$s.Speak('%s'); $s.Dispose()" % (path.replace("'", "''"), text))
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", script],
                       check=True, capture_output=True, timeout=60)
        with wave.open(path) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            return x.astype(np.float32) / 32768.0, w.getframerate()
    except (OSError, subprocess.SubprocessError, wave.Error):
        return None


def test_separator_real():
    try:
        import torch  # noqa: F401
        mv_models.path("vocals")
    except (ImportError, FileNotFoundError):
        print("SKIP the real separation: no torch or no model")
        return
    folder = tempfile.mkdtemp()
    try:
        said = speech(folder, "The morning light is falling on the river")
        if said is None:
            print("SKIP the real separation: no speech voice on this system")
            return
        voice = mv_audio.resample(said[0], said[1], 48000)
        n = len(voice)
        t = np.arange(n) / 48000.0
        rng = np.random.default_rng(1)
        back = sum(0.06 * np.sin(2 * np.pi * f * t + i)
                   + 0.03 * np.sin(4 * np.pi * f * t)
                   for i, f in enumerate((110, 220, 277.18, 329.63)))
        for at in range(0, n, 24000):
            m = min(n - at, 4000)
            back[at:at + m] += (0.4 * rng.standard_normal(m)
                                * np.exp(-np.arange(m) / 600.0))
        back = back.astype(np.float32)
        back *= np.sqrt(np.mean(voice ** 2) / np.mean(back ** 2))
        mix, clean = stereo(voice + back), stereo(voice)
        notes = []
        out = mv_vocals.separate(mix, 48000, "cpu",
                                 report=lambda f, note: notes.append(f))

        def sdr(est):
            return 10 * np.log10(np.sum(clean ** 2)
                                 / np.sum((clean - est) ** 2))
        check("strict load and separation: same shape, finite",
              out.shape == mix.shape and out.dtype == np.float32
              and bool(np.isfinite(out).all()), out.shape)
        check("the voice comes out of the mix: SDR %.1f dB, mix %.1f dB"
              % (sdr(out), sdr(mix)), sdr(out) > sdr(mix) + 8.0)
        check("progress reported to the end", notes[-1] == 1.0, notes)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    test_beats()
    test_downbeats_and_sections()
    test_vocals_and_edges()
    test_models()
    test_separator_pieces()
    test_separator_real()
    print("\n%d failed" % len(FAILS) if FAILS else "\nall passed")
    sys.exit(1 if FAILS else 0)
