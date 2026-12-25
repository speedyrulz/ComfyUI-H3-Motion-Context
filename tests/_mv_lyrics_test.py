"""H3 Music Video's lyrics (mv_lyrics.py): windows, words, lines and the
user's corrections. Needs numpy and scipy. The last check also needs torch,
transformers, the installed model and Windows' speech voice, and is skipped
without them. Runs on the CPU, about a minute with the model.

    python tests/_mv_lyrics_test.py
    set MV_MODELS=C:/path/to/ComfyUI/models     (default C:/ai/ComfyUI/models)
"""

import difflib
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
_pkg = types.ModuleType("mvlyr_pkg")
_pkg.__path__ = [_PKG_DIR]
sys.modules["mvlyr_pkg"] = _pkg
_fp = types.ModuleType("folder_paths")
_fp.models_dir = os.environ.get("MV_MODELS", "C:/ai/ComfyUI/models")
sys.modules["folder_paths"] = _fp

from mvlyr_pkg import mv_lyrics, mv_models  # noqa: E402

FAILS = []
RATE = 16000


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" and not ok else ""))
    if not ok:
        FAILS.append(name)


def W(w, start, end, score=0.9):
    return {"w": w, "start": start, "end": end, "score": score}


def texts(words):
    return [w["w"] for w in words]


def ordered(words, duration=1e9):
    last = 0.0
    for w in words:
        if not (last <= w["start"] <= w["end"] <= duration + 1e-6):
            return False
        last = w["start"]
    return True


def test_windows():
    mono = 0.3 * np.ones(RATE * 100, np.float32)
    spans = [[1.0, 5.0], [8.0, 20.0], [25.0, 40.0], [90.0, 95.0]]
    out = mv_lyrics.windows(spans, mono, RATE)
    check("windows stay under 30 s", all(e - s <= 30.0 for s, e in out), out)
    check("windows hold all the singing", all(
        any(s <= a and e >= b for s, e in out) for a, b in spans), out)
    check("windows do not overlap",
          all(x[1] <= y[0] + 1e-9 for x, y in zip(out, out[1:])), out)
    mono[int(22.0 * RATE):int(22.2 * RATE)] = 0.0
    out = mv_lyrics.windows([[0.0, 70.0]], mono, RATE)
    check("a long stretch is cut at its quietest moment",
          abs(out[0][1] - 22.1) < 0.2 and out[-1][1] >= 70.0
          and all(e - s <= 30.0 for s, e in out), out)


class Tok:
    """Token id -> text; 99 is the end of text."""
    pieces = {1: " Hel", 2: "lo", 3: ",", 4: " a", 5: " world", 99: "<eot>"}

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def convert_tokens_to_ids(self, name):
        return 99


def test_words():
    out = mv_lyrics._window_words(
        Tok(), [1, 2, 3, 5, 99], [0.0, 1.0, 1.1, 2.0, 2.5],
        [0.25, 1.0, None, 0.5, None], 10.0, 20.0, False, 10.3)
    check("tokens make words", texts(out) == ["Hello,", "world"], out)
    check("word times: end of the token before to its own end",
          out[1]["start"] == 11.1 and out[1]["end"] == 12.0
          and out[0]["start"] == 10.3, out)
    check("score is the tokens' geometric mean",
          abs(out[0]["score"] - 0.5) < 1e-6, out)
    out = mv_lyrics._window_words(
        Tok(), [4, 5], [0.0, 1.0], [1.0, 1.0], 10.0, 20.0, False, 10.3)
    check("a one-token first word gets a share of the second's time",
          out[0]["start"] == 10.3 and 10.4 < out[0]["end"] <= 10.5
          and out[1]["start"] == out[0]["end"] and out[1]["end"] == 11.0, out)
    out = mv_lyrics._tidy(
        [W("late", 3.0, 6.0), W("ghost", 20.0, 21.0), W("b", 5.0, 5.2)],
        [(5.0, 8.0)])
    check("a word starts where the singing does; none in silence",
          texts(out) == ["late", "b"] and out[0]["start"] == 5.0
          and ordered(out), out)


def test_lines():
    words = [W("I", 1.0, 1.2), W("go.", 1.2, 1.6), W("You", 1.7, 1.9),
             W("stay", 1.9, 2.4), W("now", 4.0, 4.4)]
    lines = mv_lyrics.lines_from_words(words)
    check("lines break at sentence ends and pauses",
          [x["text"] for x in lines] == ["I go.", "You stay", "now"], lines)
    check("line shape", lines[0] == {"text": "I go.", "start": 1.0,
                                     "end": 1.6, "singer": ""}, lines[0])
    long = [W("w%d" % i, i * 0.4, i * 0.4 + 0.35) for i in range(40)]
    lines = mv_lyrics.lines_from_words(long)
    check("long runs are halved", all(
        len(x["text"].split()) <= mv_lyrics.LINE_WORDS
        and x["end"] - x["start"] <= mv_lyrics.LINE_SECONDS for x in lines)
        and " ".join(x["text"] for x in lines) == " ".join(texts(long)), lines)
    check("no words, no lines", mv_lyrics.lines_from_words([]) == [])
    out = mv_lyrics.to_text([{"text": "hi there", "start": 75.5, "end": 76,
                              "singer": "Anna"},
                             {"text": "bye", "start": 59.999, "end": 61,
                              "singer": ""}])
    check("to_text", out == "[01:15.50] Anna: hi there\n[01:00.00] bye", out)


def test_apply():
    words = [W("the", 10.0, 10.2), W("mourning", 10.2, 10.8),
             W("light", 10.8, 11.2), W("is", 11.2, 11.4),
             W("falling", 11.4, 12.2), W("I", 20.0, 20.2),
             W("will", 20.2, 20.5), W("go", 20.5, 21.0)]
    spans = [[9.9, 12.3], [19.9, 21.1], [30.0, 40.0]]

    lines = mv_lyrics.lines_from_words(words)
    got, out = mv_lyrics.apply_text(mv_lyrics.to_text(lines), words, spans, 60)
    check("unchanged text changes nothing", got == words and out == lines,
          (got, out))

    got, out = mv_lyrics.apply_text(
        "[Verse 1]\nAnna: The morning light is falling\n\nI will go", words,
        spans, 60)
    check("a corrected word keeps its time", got[1]["w"] == "morning"
          and got[1]["start"] == 10.2 and got[1]["end"] == 10.8
          and got[1]["score"] == 1.0, got[1])
    check("a change of capitals keeps the old score",
          got[0]["w"] == "The" and got[0]["score"] == 0.9, got[0])
    check("singers and headings", len(out) == 2 and out[0]["singer"] == "Anna"
          and out[1]["singer"] == "" and out[0]["text"].startswith("The morn"),
          out)
    check("line times are the words'", out[0]["start"] == 10.0
          and out[1]["end"] == 21.0, out)

    got, _ = mv_lyrics.apply_text(
        "the mourning light is softly falling\nI will go", words, spans, 60)
    k = texts(got).index("softly")
    check("an added word goes between its neighbours",
          11.4 <= got[k]["start"] <= got[k + 1]["start"] and ordered(got, 60)
          and got[k]["score"] == 0.0 and got[k]["end"] > got[k]["start"], got)

    got, out = mv_lyrics.apply_text(
        mv_lyrics.to_text(lines) + "\nla la la", words, spans, 60)
    tail = got[-3:]
    check("lines added at the end land in the singing after",
          all(30.0 <= w["start"] and w["end"] <= 40.0 for w in tail)
          and ordered(got, 60) and len(out) == len(lines) + 1, tail)

    got, out = mv_lyrics.apply_text("completely other words here\nI will go",
                                    words, spans, 60)
    check("rewritten words stay where the old ones were",
          all(10.0 <= w["start"] and w["end"] <= 12.2 for w in got[:4])
          and got[4]["start"] == 20.0, got)

    got, out = mv_lyrics.apply_text(
        "[00:10.00] the mourning light is falling\n[00:31.00] I will go",
        words, spans, 60)
    check("a moved time moves its line", out[1]["start"] == 31.0
          and got[-1]["start"] >= 31.0 and ordered(got, 60)
          and got[0]["start"] == 10.0, got)
    got, out = mv_lyrics.apply_text(
        "[00:10.00] the mourning light is falling\n[00:20.50] I will go",
        words, spans, 60)
    check("a nudged time shifts the whole line", [w["start"] for w in got[-3:]]
          == [20.5, 20.7, 21.0], got[-3:])
    was = "[00:10.00] the mourning light is falling\n[00:20.00] I will go"
    got, _ = mv_lyrics.apply_text(
        "[00:10.00] mourning light is falling\n[00:20.00] so I will go",
        words, spans, 60, was)
    check("a word taken out or put in first leaves the others at their times",
          [w["start"] for w in got[:4]] == [10.2, 10.8, 11.2, 11.4]
          and [w["start"] for w in got[-3:]] == [20.0, 20.2, 20.5]
          and ordered(got, 60), got)
    got, _ = mv_lyrics.apply_text(
        "[00:10.00] the mourning light is falling\n[00:20.50] I will go",
        words, spans, 60, was)
    check("and a time that was changed still moves its line",
          [w["start"] for w in got[-3:]] == [20.5, 20.7, 21.0], got[-3:])
    got, out = mv_lyrics.apply_text("[00:15.00] go", words, spans, 60)
    check("an earlier time wins over the heard one", got[0]["start"] == 15.0
          and got[0]["end"] > 15.0, got)

    pasted = "We are the night\nWe are the fire\nBurning"
    got, out = mv_lyrics.apply_text(pasted, [], [[5.0, 9.0], [15.0, 19.0]], 30)
    check("pasted lyrics spread over the singing",
          got[0]["start"] == 5.0 and abs(got[-1]["end"] - 19.0) < 0.01
          and ordered(got, 30)
          and not any(9.0 < w["start"] < 15.0 for w in got)
          and len(out) == 3, got)
    got, out = mv_lyrics.apply_text(pasted, [], [], 30)
    check("pasted lyrics with no singing found use the whole song",
          got[0]["start"] == 0.0 and abs(got[-1]["end"] - 30.0) < 0.01
          and ordered(got, 30), got)
    got, out = mv_lyrics.apply_text(
        "[00:06.00] We are\n[00:16.00] the night", [], [], 30)
    check("pasted LRC lines start at their times",
          out[0]["start"] == 6.0 and out[1]["start"] == 16.0
          and ordered(got, 30), out)
    check("empty text", mv_lyrics.apply_text("", words, spans, 60) == ([], []))
    check("results go into JSON", bool(json.dumps([got, out])))

    rng = np.random.default_rng(4)
    vocabulary = ["a", "love", "you", "night", "go", "la", "-", "heart,"]
    bad = None
    for trial in range(300):
        text = "\n".join(
            ("[00:%05.2f] " % rng.uniform(0, 59) if rng.random() < 0.3 else "")
            + " ".join(rng.choice(vocabulary, rng.integers(1, 7)))
            for _ in range(rng.integers(1, 6)))
        old = words if trial % 3 else []
        got, out = mv_lyrics.apply_text(text, old, spans if trial % 2 else [],
                                        60)
        if not ordered(got, 60) or any(o["end"] < o["start"] for o in out):
            bad = (text, got)
            break
    check("random edits keep every word in order and inside the song",
          bad is None, bad)


def lyric_song(rng, wrong, tag="w"):
    """A song with a chorus sung four times: its lines as [(word, start)], and
    the words as heard, a share of them wrong or missed."""
    def line():
        return ["%s%d" % (tag, int(k)) for k in
                np.minimum(rng.zipf(1.3, rng.integers(4, 10)), 600)]

    chorus = [line() for _ in range(3)]
    chorus.insert(1, ["la"] * 4)
    chorus.insert(1, ["la"] * 4)
    lines, heard, spans, t = [], [], [], 12.0
    for part in range(8):
        for sung in chorus if part % 2 else [line() for _ in range(7)]:
            lines.append([])
            for w in sung:
                d, luck = rng.uniform(0.2, 0.6), rng.random()
                lines[-1].append((w, round(t, 3)))
                if luck >= wrong * 0.3:
                    heard.append(W("x%d" % rng.integers(600) if luck < wrong
                                   else w, round(t, 3), round(t + d, 3)))
                t += d
            spans.append([lines[-1][0][1], t])
            t += rng.uniform(0.3, 1.2)
        t += 6.0
    return lines, heard, spans, t


def test_chorus():
    """Repeated choruses, where a line fits in more than one place."""
    rng = np.random.default_rng(11)
    bad, far = [], []
    for trial in range(40):
        lines, heard, spans, t = lyric_song(rng, 0.2)
        if trial % 2:           # the chorus not written out every time
            at = 12 * int(rng.integers(0, 4)) + 7
            del lines[at:at + 5]
        text = "\n".join(" ".join(w for w, _ in x) for x in lines)
        got, out = mv_lyrics.apply_text(text, heard, spans, t)
        off = [abs(w["start"] - s)
               for w, (_, s) in zip(got, (p for x in lines for p in x))]
        if len(got) != sum(len(x) for x in lines) or len(out) != len(lines) \
                or not ordered(got, t):
            bad.append(trial)
        far.append(np.mean(np.array(off) > 1.0))
    check("pasted lyrics with repeated choruses: every word, in order",
          not bad, bad)
    check("and each chorus at its own time", max(far) < 0.1
          and np.mean(far) < 0.02, (max(far), np.mean(far)))

    lost, total, bad = 0, 0, []
    for trial in range(60):
        lines, heard, spans, t = lyric_song(rng, 0.0)
        def text(rows):
            return mv_lyrics.to_text(
                [{"text": " ".join(w for w, _ in x), "start": x[0][1],
                  "singer": ""} for x in rows])
        was = text(lines)
        kept = [x for x in lines if rng.random() > 0.15]
        for k, x in enumerate(kept):        # a corrected word
            if rng.random() < 0.2:
                i = int(rng.integers(len(x)))
                kept[k] = x[:i] + [("new", x[i][1])] + x[i + 1:]
        got, out = mv_lyrics.apply_text(text(kept), heard, spans, t, was)
        want = [s for x in kept for _, s in x]
        if len(got) != len(want) or not ordered(got, t):
            bad.append(trial)
        lost += sum(abs(w["start"] - s) > 0.05 for w, s in zip(got, want))
        total += len(want)
    check("lines taken out and words corrected: every word, in order",
          not bad, bad)
    check("and the lines that are left stay at their times",
          lost <= total * 0.002, "%d of %d" % (lost, total))

    words = [W("la", 10.0 + k, 10.4 + k) for k in range(3)] \
        + [W("la", 14.0 + k, 14.4 + k) for k in range(3)]
    was = "[00:10.00] la la la\n[00:14.00] la la la"
    for gone, at in ((0, 14.0), (1, 10.0)):
        got, _ = mv_lyrics.apply_text(was.split("\n")[1 - gone], words, [],
                                      30, was)
        check("of two equal lines, the one left keeps its time (%d)" % gone,
              [w["start"] for w in got] == [at, at + 1, at + 2], got)
    got, _ = mv_lyrics.apply_text("[00:14.00] oh la la", words, [], 30, was)
    check("also when its first word changed", got[0]["start"] >= 14.0
          and [w["start"] for w in got[1:]] == [15.0, 16.0], got)
    got, _ = mv_lyrics.apply_text(
        "hold me now", [W("hold", 1.0, 1.3), W("me", 1.3, 1.6),
                        W("now", 1.6, 2.0), W("and", 9.0, 9.3),
                        W("now", 9.3, 9.6)], [], 20)
    check("a line is not torn apart by a word sung again later",
          [w["start"] for w in got] == [1.0, 1.3, 1.6], got)

    heard = [W(w, k * 0.5, k * 0.5 + 0.4) for k, w in enumerate("abcdef")]
    cells = getattr(mv_lyrics, "ALIGN_CELLS", None)
    mv_lyrics.ALIGN_CELLS = 10
    try:
        got, _ = mv_lyrics.apply_text("a b x d e f", heard, [], 10)
    finally:
        mv_lyrics.ALIGN_CELLS = cells
    check("a text too long to align in full still gets its times",
          cells and [w["start"] for w in got] == [k * 0.5 for k in range(6)],
          (cells, got))


def test_unspaced():
    """Scripts without spaces: words of one character."""
    rng = np.random.default_rng(5)
    letters = [chr(0x3042 + k) for k in range(60)] \
        + [chr(0x4E00 + 7 * k) for k in range(300)]
    far, scores, bad = [], [], []
    for trial in range(10):
        lines, heard, spans, t = [], [], [], 10.0
        chorus = ["".join(rng.choice(letters, 9)) for _ in range(4)]
        for part in range(6):
            for line in chorus if part % 2 else [
                    "".join(rng.choice(letters, rng.integers(6, 17)))
                    for _ in range(5)]:
                at, step = t, rng.uniform(0.2, 0.6)
                for k in range(0, len(line), 2):
                    wrong = rng.random() < 0.1
                    heard.append(W(str(rng.choice(letters)) if wrong
                                   else line[k:k + 2], t, t + step))
                    t += step
                spans.append([at, t])
                lines.append((line, at))
                t += rng.uniform(0.5, 2.0)
        got, out = mv_lyrics.apply_text("\n".join(x for x, _ in lines), heard,
                                        spans, t)
        if texts(got) != list("".join(x for x, _ in lines)) or \
                [x["text"] for x in out] != [x for x, _ in lines] or \
                not ordered(got, t):
            bad.append(trial)
        far += [abs(x["start"] - at) for x, (_, at) in zip(out, lines)]
        scores += [w["score"] for w in got]
    check("Japanese and Chinese lines become characters, all kept", not bad,
          bad)
    check("and start where they are sung", np.mean(np.array(far) > 1.0) < 0.02
          and np.mean(far) < 0.1, (np.mean(far), max(far)))
    check("and count as heard", np.median(scores) == 0.9, np.median(scores))

    join = getattr(mv_lyrics, "join_words", " ".join)
    # with vowel and tone marks, which are no letters of their own
    thai = "\u0e19\u0e49\u0e33\u0e15\u0e32\u0e17\u0e35\u0e48\u0e23\u0e31\u0e01"
    khmer = "\u1781\u17d2\u1789\u17bb\u17c6\u179f\u17d2\u179a"
    lao = "\u0e82\u0ec9\u0ead\u0e8d\u0eae\u0eb1\u0e81"
    burma = "\u1001\u103b\u1005\u103a\u101e\u1030"
    japan = "\u300c\u541b\u304c\u3001\u597d\u304d!\u300d\u30e9\u30fc"
    for name, line in (("Thai", thai), ("Khmer", khmer), ("Lao", lao),
                       ("Burmese", burma), ("Japanese", japan)):
        got, out = mv_lyrics.apply_text(line, [W(line[:4], 1.0, 2.0),
                                               W(line[4:], 2.0, 4.0)], [], 9)
        check("%s keeps its marks" % name, len(got) > 2
              and join(texts(got)) == line and out[0]["text"] == line
              and all(w["score"] == 0.9 for w in got)
              and got[0]["start"] == 1.0 and got[-1]["end"] == 4.0, got)
    tok = Tok()
    tok.pieces = {1: "\u0e19", 2: "\u0e49", 3: "\u0e33", 4: "\u3002"}
    out = mv_lyrics._window_words(tok, [1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0],
                                  [1.0] * 4, 0.0, 9.0, True, 0.0)
    check("a heard mark stays with its word", texts(out)
          == ["\u0e19\u0e49", "\u0e33\u3002"] and out[1]["start"] == 2.0, out)
    check("words are joined as their script is written",
          join(["\u541b\u304c", "\u597d\u304d", "my", "love", "\u611b"])
          == "\u541b\u304c\u597d\u304d my love \u611b"
          and join(["Hey,", "you"]) == "Hey, you" and join([]) == ""
          and join(["\uc0ac\ub791", "\ud574"]) == "\uc0ac\ub791 \ud574"
          and join(["a", "", "b"]).split() == ["a", "b"])
    lines = mv_lyrics.lines_from_words([W("\u541b\u304c", 1.0, 1.4),
                                        W("\u597d\u304d", 1.4, 2.0)])
    check("a heard line has no spaces either",
          lines[0]["text"] == "\u541b\u304c\u597d\u304d", lines)
    got, _ = mv_lyrics.apply_text("Baby\u541b\u304c \u2026 love", [], [], 9)
    check("mixed lines", texts(got) == ["Baby", "\u541b", "\u304c", "love"],
          got)


def test_pasted():
    """LRC with several times, and headings in the ways people write them."""
    def rows(text):
        _, out = mv_lyrics.apply_text(text, [], [], 90)
        return [(x["start"], x["text"]) for x in out]

    got = rows("[ar:Someone]\n[00:10.00][00:50.00]We are the chorus\n"
               "[00:20.00]And this is the verse\n[00:30.00]")
    check("a line with two times is sung twice, in song order", got == [
        (10.0, "We are the chorus"), (20.0, "And this is the verse"),
        (50.0, "We are the chorus")], got)
    got = rows("[00:10.00][00:50.00]We are\nno time here\n[00:20.00]the end")
    check("without a time on every line, only its first counts",
          [x[1] for x in got] == ["We are", "no time here", "the end"]
          and got[0][0] == 10.0 and got[2][0] == 20.0, got)
    got = rows("[00:20.00]later\n[00:10.00]sooner")
    check("other lines keep their order", [x[1] for x in got]
          == ["later", "sooner"], got)
    got = rows("[00:10.00]<00:10.00> Hello <00:10.50> world <00:11.00>")
    check("times inside a line are not words", got == [(10.0, "Hello world")],
          got)

    for heading in ("Chorus", "(Chorus)", "Verse 2", "[Chorus] x2", "chorus:",
                    "PRE-CHORUS", "Post Chorus", "[Verse 1] (x2)", "(Intro)",
                    "(Hook)", "Hook 2", "[Solo] x2", "Outro", "(Bridge) "):
        got = rows(heading + "\nHello world")
        check("a heading is not sung: %s" % heading,
              [x[1] for x in got] == ["Hello world"], got)
    for line in ("Solo", "Hook", "Chorus of angels", "Verse by verse",
                 "Bridge over water", "[00:10.00] Chorus", "Anna: Chorus"):
        check("but this is: %s" % line, len(rows(line)) == 1, rows(line))


def test_nobody_sings():
    """No singing at all is an answer; not knowing is not."""
    from mvlyr_pkg import mv_audio
    asked, real = [], mv_audio.vocal_activity
    path = mv_models.path

    def activity(mono, rate, *more, **named):
        asked.append(len(mono))
        return []

    def no_model(name):
        raise AssertionError("listened to a song nobody sings in")

    mv_audio.vocal_activity, mv_models.path = activity, no_model
    noise = 0.01 * np.ones((2, RATE), np.float32)
    try:
        got = mv_lyrics.transcribe(noise, RATE, "en", [])
        check("nobody sings: no words, and no second search",
              got == [] and asked == [], (got, asked))
        asked.clear()
        got = mv_lyrics.transcribe(noise, RATE, "en", None)
        check("not known who sings: the singing is looked for",
              got == [] and asked == [RATE], (got, asked))
    finally:
        mv_audio.vocal_activity, mv_models.path = real, path


def speech(folder, text):
    """Windows' speech voice as (float32 at 16 kHz, word starts), or None."""
    if sys.platform != "win32":
        return None
    path = os.path.join(folder, "say.wav")
    script = os.path.join(folder, "say.ps1")
    with open(script, "w", encoding="ascii") as f:
        f.write(
            "Add-Type -AssemblyName System.Speech\n"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "$f = New-Object System.Speech.AudioFormat."
            "SpeechAudioFormatInfo(16000, 16, 1)\n"
            "$s.SetOutputToWaveFile('%s', $f)\n"
            "Register-ObjectEvent -InputObject $s -EventName SpeakProgress "
            "-SourceIdentifier w\n"
            "$s.Speak('%s')\n$s.Dispose()\nStart-Sleep -Milliseconds 1000\n"
            "Get-Event -SourceIdentifier w | ForEach-Object { "
            "[Console]::WriteLine(('{0} {1}' -f [int]$_.SourceEventArgs."
            "AudioPosition.TotalMilliseconds, $_.SourceEventArgs.Text)) }\n"
            % (path.replace("'", "''"), text))
    try:
        got = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", script], capture_output=True, text=True, timeout=60)
        # (the exit code is not 0 with the event subscription still open)
        with wave.open(path) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        marks = [(int(a) / 1000.0, b) for a, b in
                 (line.split(None, 1) for line in got.stdout.splitlines()
                  if line[:1].isdigit())]
        return x.astype(np.float32) / 32768.0, marks
    except (OSError, subprocess.SubprocessError, wave.Error, ValueError):
        return None


def test_real():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        mv_models.path("lyrics")
    except (ImportError, FileNotFoundError):
        print("SKIP the real transcription: no torch, transformers or model")
        return
    folder = tempfile.mkdtemp()
    norm = mv_lyrics._norm
    try:
        x = np.zeros(RATE * 42, np.float32)         # two windows
        expected, marks = [], []
        for sentence, at in (("The morning light is falling on the river", 2),
                             ("Dancing in the summer rain tonight", 36)):
            said = speech(folder, sentence)
            if not said:
                print("SKIP the real transcription: no speech voice here")
                return
            x[at * RATE:at * RATE + len(said[0])] += said[0]
            expected += [norm(w) for w in sentence.split()]
            marks += [(at + t, norm(w)) for t, w in said[1]]
        words = mv_lyrics.transcribe(np.stack([x, x]), RATE, "en", None,
                                     "cpu")
        heard = [norm(w["w"]) for w in words]
        check("every word heard, in both windows", heard == expected, heard)
        # the voice's own word marks (it can miss one on a busy machine)
        match = difflib.SequenceMatcher(None, [w for _, w in marks], heard,
                                        autojunk=False)
        off = [abs(words[j + k]["start"] - marks[i + k][0])
               for i, j, size in match.get_matching_blocks()
               for k in range(size)]
        if off:
            print("     %d word starts: median %.0f ms, worst %.0f ms off"
                  % (len(off), np.median(off) * 1000, max(off) * 1000))
        check("word starts are where they were spoken", len(off) >= 8
              and np.median(off) < 0.1 and max(off) < 0.4, off)
        check("words in order, with scores", ordered(words, 42) and all(
            0.0 <= w["score"] <= 1.0 and w["end"] > w["start"]
            for w in words) and bool(json.dumps(words)), words)
        check("most words are sure", np.median(
            [w["score"] for w in words] or [0]) > 0.7, words)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    test_windows()
    test_words()
    test_lines()
    test_apply()
    test_chorus()
    test_unspaced()
    test_pasted()
    test_nobody_sings()
    test_real()
    print("\n%d failed" % len(FAILS) if FAILS else "\nall passed")
    sys.exit(1 if FAILS else 0)
