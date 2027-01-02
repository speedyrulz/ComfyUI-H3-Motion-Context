"""The joins of a whole chain scored in one table: Nexus's Check joins, the
H3 Chain Seam Probe node, and the old Seam Probe's text, which must not
change. Real sound in real little files; no model, no graphics card. Needs
numpy, torch, safetensors and PyAV.

    python tests/_seam_chain_test.py
"""

import json
import os
import sys
import tempfile
import threading
import types
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_DIR = os.path.dirname(_TESTS_DIR)
sys.path.insert(0, _TESTS_DIR)
from _mock_harness import make_mm  # noqa: E402

FAILS = []
SR = 32000
FPS = 24
FRAMES = 73         # 22 latent steps, 122 of sound


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def sound(seed, seconds=20):
    """Steady noise with no beat, quiet enough that AAC keeps its shape."""
    noise = np.random.default_rng(seed).standard_normal(SR * seconds)
    return 0.2 * np.convolve(noise, np.ones(8) / 8, "same")


def rumble(seed):
    """Low sound like an engine or wind, where any 20 ms looks like most."""
    wave = np.cumsum(np.random.default_rng(seed).standard_normal(SR * 20))
    wave -= np.convolve(wave, np.ones(1600) / 1600, "same")
    return 0.2 * wave / wave.std()


SONG, OTHER = sound(0), sound(1)
SOUNDS = [SONG, OTHER]      # what a clip's latent can stand for


def install(out, temp):
    fp = types.ModuleType("folder_paths")
    fp.get_output_directory = lambda: out
    fp.get_temp_directory = lambda: temp
    fp.get_input_directory = lambda: temp
    sys.modules["folder_paths"] = fp
    sys.modules["nodes"] = types.ModuleType("nodes")
    sys.modules["nodes"].NODE_CLASS_MAPPINGS = {"VAEDecodeAudio": Decode}
    for name in ("comfy", "comfy.utils", "comfy.ldm", "comfy.ldm.minimax",
                 "node_helpers"):
        sys.modules[name] = types.ModuleType(name)
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], leaf, sys.modules[name])
    sys.modules["comfy.ldm.minimax"].model = make_mm()
    sys.modules["comfy.ldm.minimax.model"] = sys.modules[
        "comfy.ldm.minimax"].model
    pkg = types.ModuleType("seam_pkg")
    pkg.__path__ = [_PKG_DIR]
    sys.modules["seam_pkg"] = pkg
    import seam_pkg.probe_node as probe
    return probe


class Decode:
    """ComfyUI's VAEDecodeAudio, on a latent whose first value says which
    piece of sound it stands for."""
    FUNCTION = "decode"
    seen = []

    def decode(self, samples, vae):
        import torch
        audio = samples["samples"]
        Decode.seen.append(tuple(audio.shape))
        seed, start = int(audio[0, 0, 0, 0]), int(audio[0, 1, 0, 0])
        n = audio.shape[-1] * SR // 40
        wave = (np.zeros(n) if seed < 0
                else SOUNDS[seed][start:start + n])
        return ({"waveform": torch.from_numpy(wave.copy())[None, None],
                 "sample_rate": SR},)


# ---------------------------------------------------------------------------
# the old node's text
# ---------------------------------------------------------------------------

def probe_texts(P):
    """{case: report} of the one-join node, over every branch of its text."""
    import torch
    node = P.MiniMaxH3MotionContextSeamProbe()

    def clip_a(steps):
        return {"samples": [torch.zeros(1, 24, 37, 2, 2),
                            torch.zeros(1, 32, 2, steps)]}

    class VAE:
        audio_sample_rate = SR

        def decode(self, audio):
            return torch.from_numpy(
                SONG[None, None, :audio.shape[-1] * SR // 40].copy())

    def run(wave, steps=207, trim=22, **kw):
        b = {"waveform": wave[None, None], "sample_rate": SR}
        return node.probe(b, trim, clip_a_latent=clip_a(steps),
                          audio_vae=VAE(), **kw)["result"][1]
    at = round((124 - 22) / 24 * SR)
    dropped = round((107 - 22) / 24 * SR)
    whole = SONG[at:at + 4 * SR]
    cut = round(22 / 24 * SR)
    louder = whole * np.where(np.arange(len(whole)) < cut, 1, 4)
    beat = np.where(np.arange(SR) // (SR // 20) % 2 == 0, 1.0, 0.0)
    return {
        "clean": run(whole),
        "drop": run(SONG[dropped:dropped + 4 * SR], geiru_drop=17),
        "unrelated": run(OTHER[:4 * SR]),
        "weak": run(0.5 * whole + OTHER[:4 * SR]),
        "late, and louder": run(
            np.concatenate([louder[:480] * 0, louder])),
        "past the search": run(
            np.concatenate([whole[:160] * 0, whole]), search_ms=5.0),
        "a padded end": run(whole, steps=205),
        "nothing after the cut": run(whole[:cut + 100]),
        "window over the span": run(whole, window_ms=500.0, trim=5),
        "the bed restarts": "\n".join(node._level(
            beat + 0.3 * (beat == 0), beat, SR, 0)),
    }


# what version 1.12.0 said, word for word
PROBE_TEXT = {
    "clean": """\
H3 seam probe
clip B (untrimmed): 4.0000s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  mean corr   0.998   (35/35 windows above 0.6)
  lag         +0.00 ms mean, +0.00 to +0.00 (credible windows only)
  reading: clean continuation.

level step across the delivered cut
  broadband   0.014  (0.3 dB)   ok
  floor       0.015  (0.3 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "drop": """\
H3 seam probe
clip B (untrimmed): 4.0000s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 107 frames without the 17 of Geiru drop, decoded 5.1750s, tail-matched to 4.4583s (trimmed 22933 samples)

continuation over the pinned span
  mean corr   0.999   (35/35 windows above 0.6)
  lag         +0.03 ms mean, +0.03 to +0.03 (credible windows only)
  reading: clean continuation.

level step across the delivered cut
  broadband   0.028  (0.5 dB)   ok
  floor       0.031  (0.5 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "unrelated": """\
H3 seam probe
clip B (untrimmed): 4.0000s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  mean corr   0.180   (0/35 windows above 0.6)
  lag         not reported: no window correlated well enough to trust an alignment
  reading: the pinned audio is not being continued at all. Check that context_latent is wired on Motion Context, and its latent output into the sampler.

level step across the delivered cut
  broadband   0.013  (0.2 dB)   ok
  floor       0.004  (0.1 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "weak": """\
H3 seam probe
clip B (untrimmed): 4.0000s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  mean corr   0.468   (0/35 windows above 0.6)
  lag         not reported: no window correlated well enough to trust an alignment
  reading: weak. The model is imitating the tail rather than continuing it.

level step across the delivered cut
  broadband   0.040  (0.7 dB)   ok
  floor       0.048  (0.8 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "late, and louder": """\
H3 seam probe
clip B (untrimmed): 4.0150s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  mean corr   0.993   (35/35 windows above 0.6)
  lag         +15.00 ms mean, +15.00 to +15.00 (credible windows only)
  reading: locked but offset by more than half an audio step. Placement, not continuation.

level step across the delivered cut
  broadband   0.587  (11.7 dB)   high
  floor       0.593  (11.9 dB)   audible step
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "past the search": """\
H3 seam probe
clip B (untrimmed): 4.0050s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  mean corr   0.997   (35/35 windows above 0.6)
  lag         +5.00 ms mean, +5.00 to +5.00 (credible windows only)
  35 window(s) pegged at the search limit; the real lag is outside it. Raise search_ms.
  reading: clean continuation.

level step across the delivered cut
  broadband   0.014  (0.2 dB)   ok
  floor       0.012  (0.2 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "a padded end": """\
H3 seam probe
clip B (untrimmed): 4.0000s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1250s, tail-matched to 5.1667s (padded 1333 samples)

continuation over the pinned span
  mean corr   0.990   (35/35 windows above 0.6)
  lag         +0.00 ms mean, +0.00 to +0.00 (credible windows only)
  reading: clean continuation.

cross-check: same audio anchored on the raw decode instead of the padded end
    mean corr   0.177   (0/35 windows above 0.6)
    lag         not reported: no window correlated well enough to trust an alignment
    reading: the pinned audio is not being continued at all. Check that context_latent is wired on Motion Context, and its latent output into the sampler.
  the padding is 41.66 ms, so these two should differ by that much. Whichever reads near zero is the true alignment.

level step across the delivered cut
  broadband   0.009  (0.2 dB)   ok
  floor       0.014  (0.2 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "nothing after the cut": """\
H3 seam probe
clip B (untrimmed): 0.9198s at 32000 Hz
pinned span: 22 frames = 0.9167s = 29333 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  mean corr   0.998   (35/35 windows above 0.6)
  lag         +0.00 ms mean, +0.00 to +0.00 (credible windows only)
  reading: clean continuation.

level step across the delivered cut
  too little audio either side of the cut to measure""",
    "window over the span": """\
H3 seam probe
clip B (untrimmed): 4.0000s at 32000 Hz
pinned span: 5 frames = 0.2083s = 6667 samples
clip A: 124 frames, decoded 5.1750s, tail-matched to 5.1667s (trimmed 267 samples)

continuation over the pinned span
  window longer than the span; nothing analysed

level step across the delivered cut
  broadband   0.001  (0.0 dB)   ok
  floor       0.008  (0.1 dB)   clean
  measured over 500 ms either side
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
    "the bed restarts": """\
level step across the delivered cut
  broadband   0.022  (0.4 dB)   ok
  floor       1.000  (inf dB)   audible step
  measured over 500 ms either side
  reading: the music matches but the bed underneath restarts at the cut. Check that clip A is the clip this one was continued from.
  note: the floor figure reads the quiet moments between content, so wall to wall music with no rests gives it nothing to measure and it collapses onto the broadband number.""",
}


def old_text_checks(P):
    for name, said in probe_texts(P).items():
        check("the Seam Probe's text is unchanged: " + name,
              said == PROBE_TEXT[name], "\n" + said)


# ---------------------------------------------------------------------------
# chains on disk, as Nexus and Save Latent leave them
# ---------------------------------------------------------------------------

def save_latent(path, which, start, held, drop):
    import torch
    from safetensors.torch import save_file
    audio = torch.zeros(1, 32, 2, 122)
    audio[0, 0], audio[0, 1] = which, start
    labels = {k: str(v) for k, v in (("pin_frames", held),
                                     ("geiru_drop", drop)) if v is not None}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({"video": torch.zeros(1, 24, 22, 2, 2), "audio": audio}, path,
              labels)


def save_video(V, video, which, start, held, drop, gain=1.0):
    """A clip's own video and join sound, cut the way Nexus cuts them."""
    import seam_pkg.video_out as vo
    vo._interrupt_check = lambda: lambda: None
    wave = np.zeros(FRAMES * SR // FPS) if which < 0 else SOUNDS[which][
        start:start + FRAMES * SR // FPS]
    wave = np.stack([wave, wave]).astype(np.float32)
    first, last = (int(round(f / FPS * SR)) for f in (held, FRAMES - drop))
    os.makedirs(os.path.dirname(video), exist_ok=True)
    vo.write_video([np.zeros((64, 96, 3), np.uint8)]
                   * (FRAMES - held - drop), gain * wave[:, first:last], SR,
                   video, gpu=False)
    join = V.join_sound(wave, SR, held, FPS)
    if join is not None:
        V.save_join(V.join_path(video), join)


def film(V, chain, n=4, fps=FPS, **clips):
    """n clips that carry on from each other. c3={...} changes clip 3: which
    sound it is, what it holds and drops, what its file records of that."""
    start = 0
    for k in range(1, n + 1):
        how = dict({"which": 0, "held": 22 if k > 1 else 0, "drop": 17,
                    "gain": 1.0, "labels": True, "video": True},
                   **clips.get("c%d" % k, {}))
        if k > 1:
            start += int(round((FRAMES - how["drop"] - how["held"])
                               / fps * SR))
        known = how["labels"]
        save_latent(os.path.join(V.output_dir(), "Nexus", chain,
                                 "clip_%05d.safetensors" % k),
                    how["which"], start, how["held"] if known else None,
                    how["drop"] if known else None)
        if how["video"]:
            save_video(V, V.clip_video(chain, k), how["which"], start,
                       how["held"], how["drop"], how["gain"])


def verdicts(got):
    return [r["verdict"] for r in got["rows"]]


def older_take(got):
    """20 ms of noise can match another by chance past the limit of Bad."""
    first, second, third = verdicts(got)
    return (first, third) == ("Good", "Good") and second in ("Bad", "Check")


def limit_checks(P):
    for args, want in (
            ((.6, 12.0, .40, .24), "Good"), ((.3, None, 0, 0), "Check"),
            ((.59, None, 0, 0), "Check"), ((1, 12.1, 0, 0), "Check"),
            ((1, -12.1, 0, 0), "Check"), ((1, None, 0, .25), "Check"),
            ((1, None, .41, 0), "Check"), ((.29, None, 0, 0), "Bad"),
            ((1, None, 0, .5), "Bad"), ((.5, 20.0, .9, .5), "Bad")):
        got = P.verdict(*args)
        check("verdict of %s is %s" % (args, want),
              got[0] == want and got[1].endswith("."), got)
    check("a caller can ask for a closer match",
          P.verdict(.84, None, 0, 0, same=P.END_SAME)[0] == "Check"
          and P.verdict(.85, None, 0, 0, same=P.END_SAME)[0] == "Good")
    check("the worst reason comes first",
          P.verdict(.5, None, .9, .5)[1].startswith("The background"))


def nexus_checks(P, V, temp):
    import seam_pkg.nexus_song as tracks
    film(V, "good")
    kinds, real = [], tracks.decode_frames

    def watch(container, stream):
        kinds.append(stream.type)
        return real(container, stream)
    with patch.object(tracks, "decode_frames", watch):
        got = V.check_joins("good")
    check("Nexus: a chain that carries on is Good at every join",
          verdicts(got) == ["Good"] * 3 and not got["warnings"]
          and not got["notes"] and got["clips"] == 4, got)
    check("with its numbers and what it was made with", all(
        r["match"] > .9 and r["volume"] < .1 and r["background"] < .1
        and (r["held"], r["drop"]) == (22, 17) and r["lag"] is None
        for r in got["rows"]), got["rows"])
    check("each clip's sound is decoded once, and no picture",
          kinds == ["audio"] * 4, kinds)
    check("no model is loaded", not any(
        m.endswith(("nexus_models", "nexus_pipeline")) and hasattr(
            sys.modules[m], "CACHE") and sys.modules[m].CACHE.status().get(
                "loaded") for m in list(sys.modules)))
    check("the working folder is gone", not os.listdir(temp),
          os.listdir(temp))
    json.dumps(got, allow_nan=False)

    # clip 2 made again: it still carries on from clip 1, clip 3 doesn't
    cut = int(round((FRAMES - 17) / FPS * SR))
    SOUNDS.append(np.concatenate([SONG[:cut], OTHER[cut:]]))
    film(V, "rerolled", c2={"which": 2})
    got = V.check_joins("rerolled")
    check("Nexus: clip 3 of an older take of clip 2 is not Good, only it",
          older_take(got)
          and got["rows"][1]["why"] == "Clip 3 was probably made from a "
          "different take of clip 2. Make clip 3 again.", got["rows"])
    low = rumble(0)
    SOUNDS.extend([low, np.concatenate([low[:cut], rumble(1)[cut:]])])
    film(V, "rumble", 4, c1={"which": 3}, c2={"which": 4}, c3={"which": 3},
         c4={"which": 3})
    got = V.check_joins("rumble")
    rows = got["rows"]
    check("Nexus: low sound that carries on matches all the way",
          [verdicts(got)[i] for i in (0, 2)] == ["Good"] * 2
          and min(rows[0]["match"], rows[2]["match"]) > .98, rows)
    check("Nexus: low sound of another take is not Good though it is alike",
          .6 < rows[1]["match"] < .85 and verdicts(got)[1] == "Check"
          and "may have been made from a different take of clip 2"
          in rows[1]["why"], rows[1])
    film(V, "apart", 2, c2={"which": 1})
    got = V.check_joins("apart")
    check("Nexus: a clip of another sound is Bad",
          verdicts(got) == ["Bad"] and got["rows"][0]["match"] < .3, got)
    film(V, "loud", 3, c3={"gain": 4.0})
    got = V.check_joins("loud")
    check("Nexus: a jump at the cut is Bad though the sound carries on",
          verdicts(got) == ["Good", "Bad"] and got["rows"][1]["match"] > .9
          and "background sound jumps" in got["rows"][1]["why"], got["rows"])

    film(V, "mixed", 4, c3={"drop": 0}, c4={"held": 39})
    got = V.check_joins("mixed")
    check("Nexus: mixed held lengths and mixed Geiru drop are named",
          len(got["warnings"]) == 2 and "(22, 39)" in got["warnings"][0]
          and "off for clip 3" in got["warnings"][1], got["warnings"])
    why = got["rows"][1]["why"]
    check("and a join that misses because of it says so", "Good" not in
          verdicts(got)[1] and "so they don't meet" in why
          and "different take" not in why, got["rows"])

    film(V, "old", 4, c3={"labels": False})
    got = V.check_joins("old")
    check("Nexus: a clip with no labels takes the chain's held length",
          verdicts(got) == ["Good"] * 3 and got["rows"][1]["held"] == 22
          and got["rows"][1]["drop"] is None, got["rows"])

    film(V, "song", 3)
    for k in (1, 2, 3):
        folder = V.takes_dir("song", k)
        os.makedirs(folder)
        V._write_json(os.path.join(folder, V.INDEX), {"picked": 1, "takes": [
            dict({"take": 1}, **({"song": "a.mp3", "song_at": 0.0}
                                 if k < 3 else {}))]})
    got = V.check_joins("song")
    check("Nexus: a join on the audio track has no sound join",
          verdicts(got) == ["Audio track", "Good"]
          and got["rows"][0]["why"] == "audio track, no sound join"
          and got["rows"][0]["match"] is None, got["rows"])

    film(V, "holes", 6, c2={"video": False}, c5={"held": 0})
    os.remove(V.join_path(V.clip_video("holes", 4)))
    with open(V.clip_video("holes", 6), "wb") as f:
        f.write(b"not a video")
    got = V.check_joins("holes")
    check("Nexus: what can't be measured says why, the rest goes on",
          verdicts(got) == ["Not measured"] * 3 + ["Separate",
                                                   "Not measured"]
          and [r["why"] for r in got["rows"]] == [
              "Clip 2 has no video.", "Clip 2 has no video.",
              "Clip 4 has no saved join sound, so how it carries on can't "
              "be checked.", "not a continued join",
              "Clip 6 could not be read."]
          and got["rows"][2]["volume"] is not None, got["rows"])
    # clip 3 carries on through what it holds, then goes dead
    after = int(round(2 * (FRAMES - 39) / FPS * SR)) + int(22 / FPS * SR)
    SOUNDS.append(np.concatenate([SONG[:after], 0 * SONG[after:]]))
    film(V, "drop_out", 3, c3={"which": 5})
    got = V.check_joins("drop_out")
    check("Nexus: sound that drops out at the cut is Bad and named",
          verdicts(got) == ["Good", "Bad"] and got["rows"][1]["match"] > .9
          and got["rows"][1]["background"] > .9 and got["rows"][1]["why"]
          .startswith("Clip 3 goes silent at the cut."), got["rows"])
    film(V, "dead", 5, c3={"which": -1}, c4={"which": -1})
    os.remove(V.join_path(V.clip_video("dead", 5)))
    got = V.check_joins("dead")
    check("Nexus: silence on both sides is not measured, on one it is",
          verdicts(got) == ["Good", "Bad", "Not measured", "Bad"]
          and got["rows"][2]["why"]
          == "It is silent on both sides of the cut."
          and got["rows"][3]["match"] is None and got["rows"][3]["why"]
          .startswith("Clip 4 is silent just before the cut."), got["rows"])
    film(V, "first", 3, c1={"drop": 0})
    got = V.check_joins("first")
    check("Nexus: clip 1's Geiru drop counts",
          verdicts(got) == ["Bad", "Good"]
          and "off for clip 1" in got["warnings"][0], got)
    with patch.object(P, "end_match", lambda *args: 1.0):
        got = V.check_joins("first")
    check("Nexus: nor is it Good when the short match is, by chance",
          verdicts(got) == ["Check", "Good"] and "so they don't meet"
          in got["rows"][0]["why"], got["rows"])
    film(V, "gap", 5)
    os.remove(os.path.join(V.output_dir(), "Nexus", "gap",
                           "clip_00003.safetensors"))
    got = V.check_joins("gap")
    check("Nexus: the joins before a gap are scored, and the gap is named",
          verdicts(got) == ["Good"] and got["notes"] == [
              "Clip 3 is missing, so the joins after clip 2 are not "
              "checked."], got)
    film(V, "one", 1)
    got = V.check_joins("one"), V.check_joins("nothing_here")
    check("Nexus: one clip or none has no joins",
          [g["rows"] for g in got] == [[], []]
          and "only clip 1" in got[0]["notes"][0]
          and "no clips" in got[1]["notes"][0], got)


def busy_checks(V):
    """A render finishes while the joins are being checked."""
    film(V, "live", 3)
    staged = os.path.join(V.output_dir(), "staged")
    save_latent(os.path.join(staged, "clip_00002.safetensors"), 1, 0, 22, 17)
    video = os.path.join(staged, "clip_00002.mp4")
    save_video(V, video, 1, 0, 22, 17)
    reading, go_on, got = threading.Event(), threading.Event(), []
    real = V._decode_audio

    def slow(*args):
        reading.set()
        go_on.wait(20)
        return real(*args)

    def publish():
        V.publish_take("live", 2, os.path.join(
            staged, "clip_00002.safetensors"), video)
        done.set()
    done = threading.Event()
    with patch.object(V, "_decode_audio", slow):
        check_it = threading.Thread(
            target=lambda: got.append(V.check_joins("live")))
        check_it.start()
        reading.wait(20)
        render = threading.Thread(target=publish)
        render.start()
        check("a render can publish a take while the joins are read",
              done.wait(10))
        go_on.set()
        render.join()
        check_it.join()
    check("and the check still reads the clips it began with",
          verdicts(got[0]) == ["Good", "Good"], got)
    check("the next check sees the new take",
          "Good" not in verdicts(V.check_joins("live")))


def node_checks(P, V):
    import safetensors
    node = P.NODE_CLASS_MAPPINGS["MiniMaxH3ChainSeamProbe"]()
    vae = object()

    def rows(chain, **kw):
        text = node.check(vae, chain, **kw)["result"][0]
        return text, [line for line in text.split("\n")
                      if line[:1].isdigit() and " to " in line[:8]]
    read, real = [], safetensors.safe_open

    class Watch:
        def __init__(self, *args):
            self.file = real(*args)

        def __enter__(self):
            self.inside = self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def get_slice(self, name):
            return self.inside.get_slice(name)

        def get_tensor(self, name):
            read.append(name)
            return self.inside.get_tensor(name)
    Decode.seen.clear()
    with patch.object(safetensors, "safe_open", Watch):
        text, got = rows("Nexus/good")
    check("the node: a chain that carries on is Good at every join",
          len(got) == 3 and all("  Good  " in r and "+0.0 ms" in r
                                for r in got), text)
    check("it loads and decodes each clip's sound once, never its picture",
          read == ["audio"] * 4 and Decode.seen == [(1, 32, 2, 122)] * 4,
          (read, Decode.seen))
    check("its heading says it checks the sound only",
          "sound only" in text and "Nexus/good, 4 clips" in text, text)
    check("the beat warning is there once", text.count(P.BEAT_NOTE) == 1)
    text, got = rows("Nexus/rerolled")
    check("the node: an older take of clip 2 is Bad, only there",
          ["Bad" in r for r in got] == [False, True, False]
          and "different take of clip 2. Make clip 3 again." in got[1], text)
    text, got = rows("Nexus/apart")
    check("the node: a clip of another sound is Bad",
          len(got) == 1 and "  Bad  " in got[0], text)
    text, got = rows("Nexus/mixed")
    check("the node: mixed clips are warned about above the table",
          text.index("(22, 39)") < text.index("verdict")
          and "off for clip 3" in text
          and ["  Check  " in r and "they don't meet" in r for r in got]
          == [False, True, True], text)
    text, got = rows("Nexus/first")
    check("the node: clip 1's Geiru drop counts",
          "off for clip 1" in text and "  Check  " in got[0]
          and "Clip 2 was made with Geiru drop on and clip 1 with it off"
          in got[0] and "  Good  " in got[1], text)
    film(V, "stale", 4, c3={"labels": False}, c4={"held": 39})
    text, got = rows("Nexus/stale")
    check("the node: a clip that doesn't say what it holds costs its own "
          "join only", "Not measured" in got[1] and "Clip 3 does not record"
          in got[1] and "  Good  " in got[0] and "  Good  " in got[2], text)
    with open(os.path.join(V.output_dir(), "Nexus", "stale",
                           "clip_00003.safetensors"), "wb") as f:
        f.write(b"damaged")
    text, got = rows("Nexus/stale")
    check("the node: nor is the next clip blamed for a damaged one",
          all("Not measured" in r and "Clip 3 could not be read." in r
              for r in got[1:]), text)
    text, got = rows("Nexus/old")
    check("the node: no labels, so the chain's held length and no drop",
          "  22  " in got[1] and "not recorded" in got[1], text)
    text, got = rows("Nexus/drop_out")
    check("the node: sound that drops out at the cut is Bad and named",
          "  Good  " in got[0] and "  Bad  " in got[1]
          and "Clip 3 goes silent at the cut." in got[1], text)
    text, got = rows("Nexus/dead")
    check("the node: silence on both sides is not measured, on one it is",
          ["  Bad  " in r for r in got] == [False, True, False, True]
          and "Not measured" in got[2] and "both sides" in got[2], text)
    text, got = rows("Nexus/gap")
    check("the node: a gap is named",
          len(got) == 1 and "Clip 3 is missing" in text, text)
    text, got = rows("Nexus/one")
    check("the node: one clip has no joins",
          not got and "no joins yet" in text, text)

    film(V, "holes30", 3, fps=30, c2={"video": False},
         c1={"video": False}, c3={"video": False})
    check("the node: fps moves the cut",
          all("  Good  " in r for r in rows("Nexus/holes30", fps=30.0)[1])
          and not any("  Good  " in r for r in rows("Nexus/holes30")[1]))
    with open(os.path.join(V.output_dir(), "Nexus", "holes30",
                           "clip_00003.safetensors"), "r+b") as f:
        f.truncate(4000)
    text, got = rows("Nexus/holes30", fps=30.0)
    check("the node: a damaged file costs its own join only",
          "  Good  " in got[0] and "Clip 3 could not be read." in got[1],
          text)
    film(V, "bare", 2, c1={"labels": False, "video": False},
         c2={"labels": False, "video": False})
    text, got = rows("Nexus/bare")
    check("the node: no held length anywhere is not measured",
          "Not measured" in got[0] and "pin_frames" in got[0], text)
    film(V, "cuts", 2, c2={"held": 0, "video": False},
         c1={"video": False})
    check("the node: a clip made on its own is not Bad",
          "not a continued join" in rows("Nexus/cuts")[1][0])

    up = os.path.join(V.output_dir(), "up", "clip_00001")
    save_latent(os.path.join(up, "latent.safetensors"), 0, 0, 0, 0)
    with open(os.path.join(up, "manifest.json"), "w") as f:
        json.dump({"latent_done": True}, f)
    for folder, want in (("up", "low-res chain"), ("nope", "no saved clips"),
                         ("../elsewhere", "no saved clips")):
        try:
            said = str(node.check(vae, folder))
        except (ValueError, FileNotFoundError) as e:
            said = "refused: " + str(e)
        check("the node refuses %s" % folder,
              said.startswith("refused") and want in said, said)
    now = node.IS_CHANGED(audio_vae=vae, chain_folder="x")
    spec = node.INPUT_TYPES()
    check("the node always runs again, and its wire is only a wire",
          now != now and spec["optional"]["latent_path"][1]["forceInput"]
          and spec["required"]["chain_folder"][1]["default"] == "h3_context")


def route_checks(V):
    import asyncio
    try:
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
    except ImportError:
        print("SKIP the route: aiohttp missing")
        return
    sys.modules["server"] = types.ModuleType("server")
    sys.modules["server"].PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=web.RouteTableDef()))

    async def run():
        import seam_pkg.routes_nexus as rn
        rn.register_nexus_routes()
        app = web.Application()
        app.add_routes(sys.modules["server"].PromptServer.instance.routes)
        async with TestClient(TestServer(app)) as c:
            url = rn.PREFIX + "/joins"
            r = await c.get(url, params={"chain": "rerolled"})
            d = await r.json()
            check("the route answers with the table", r.status == 200
                  and older_take(d), d)

            def broken(chain):
                raise OSError("disk gone")
            with patch.object(V, "check_joins", broken):
                r = await c.get(url, params={"chain": "good"})
            check("and with the reason when it can't",
                  r.status == 400 and (await r.json())["error"]
                  == "disk gone")
    asyncio.run(run())


def main():
    with tempfile.TemporaryDirectory() as root:
        out, temp = os.path.join(root, "out"), os.path.join(root, "temp")
        os.makedirs(out)
        os.makedirs(temp)
        P = install(out, temp)
        import seam_pkg.nexus_view as V
        old_text_checks(P)
        limit_checks(P)
        nexus_checks(P, V, temp)
        busy_checks(V)
        node_checks(P, V)
        route_checks(V)
    if FAILS:
        print("\n%d FAILED: %s" % (len(FAILS), ", ".join(FAILS)))
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
