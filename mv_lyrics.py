"""Lyrics with a time for every word, for H3 Music Video.

transcribe() reads the vocal stem with HeartTranscriptor (a Whisper
fine-tune), in windows of under 30 s cut where nobody sings. The user then
corrects the text, and apply_text() puts the corrected words back on the
times: words that did not change keep theirs, new ones are fitted into the
singing between their neighbours.

A word is {"w", "start", "end", "score"}: seconds from the start of the song,
and how sure the model was (0 to 1). After an edit, 1.0 is a corrected word
on a heard time and 0.0 a time that had to be worked out. A line is
{"text", "start", "end", "singer"}.

The text the user edits is one line per sung line, "[mm:ss.xx] Name: words",
both the time and the name optional.
"""

import bisect
import difflib
import re

import numpy as np

WHISPER_RATE = 16000
WINDOW = 29.0           # seconds; Whisper hears 30 at a time
PAD = 0.4               # of quiet kept around a window's singing
LINE_GAP = 0.6          # a pause this long starts a new line
LINE_WORDS = 12
LINE_SECONDS = 7.0
ALIGN_CELLS = 25000000  # old words times new ones; more takes difflib

_STAMP = re.compile(r"^\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]\s*")
_NAME = re.compile(r"^([A-Z][^\s:\[\]]{0,20}(?: [A-Z0-9&][^\s:\[\]]{0,20}){0,2})"
                   r":(?:\s+|$)")
_WORD_STAMP = re.compile(r"<\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?>")
# a heading without square brackets, or with more than them. "Hook" and "Solo"
# can be sung, so on their own they need the brackets or a number.
_HEADING = re.compile(
    r"^(?:[\[(]?\s*(?:verse|(?:pre|post)?[- ]?chorus|bridge|intro|outro"
    r"|refrain|instrumental|interlude)(?:\s*\d+)?\s*[\])]?"
    r"|[\[(]\s*(?:hook|solo)(?:\s*\d+)?\s*[\])]|(?:hook|solo)\s*\d+)"
    r"\s*:?\s*(?:\(?x\s*\d+\)?)?$", re.IGNORECASE)

# scripts written without spaces between the words
_UNSPACED = ((0x0E00, 0x0EFF),              # Thai, Lao
             (0x1000, 0x109F),              # Myanmar
             (0x1780, 0x17FF),              # Khmer
             (0x3005, 0x3007), (0x3040, 0x30FF), (0xFF66, 0xFF9D),    # kana
             (0x3400, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))  # CJK
_UNSPACED_CHAR = re.compile("([%s])" % "".join(
    "%s-%s" % (chr(a), chr(b)) for a, b in _UNSPACED))


# ----------------------------------------------------------- transcription

def windows(spans, mono, rate, limit=WINDOW):
    """[(start, end)] seconds to read, each at most `limit` long, together
    holding all the singing. Cuts fall in pauses; a longer unbroken stretch is
    cut at its quietest moment."""
    duration = len(mono) / float(rate)
    pieces = []
    for s, e in sorted((float(s), float(e)) for s, e in spans):
        s, e = max(0.0, s), min(duration, e)
        while e - s > limit - 2 * PAD:
            a = int((s + (limit - 2 * PAD) * 0.6) * rate)
            b = int((s + limit - 2 * PAD) * rate)
            hop = max(1, rate // 20)
            levels = [float(np.mean(np.square(mono[i:i + hop])))
                      for i in range(a, b - hop, hop)]
            cut = (a + int(np.argmin(levels)) * hop + hop // 2) / float(rate)
            pieces.append((s, cut))
            s = cut
        if e - s > 0.05:
            pieces.append((s, e))
    groups = []
    for s, e in pieces:
        if groups and e - groups[-1][0] <= limit - 2 * PAD:
            groups[-1][1] = max(groups[-1][1], e)
        else:
            groups.append([s, e])
    out = []
    for i, (s, e) in enumerate(groups):
        # the quiet around it, but never past halfway to the next window
        low = 0.0 if i == 0 else (groups[i - 1][1] + s) / 2.0
        high = duration if i == len(groups) - 1 else (e + groups[i + 1][0]) / 2.0
        out.append((max(low, s - PAD), min(high, e + PAD)))
    return out


def _group(tokenizer, tokens, unspaced):
    """[[token positions]] per word, from [(position, id)] text tokens."""
    words, pending = [], []
    for pos, token in tokens:
        pending.append((pos, token))
        piece = tokenizer.decode([t for _, t in pending])
        if "\ufffd" in piece:           # half of a multi-byte character
            continue
        # (a Thai tone mark or a full stop goes with the word before it)
        if not words or piece[:1].isspace() or (
                unspaced and any(c.isalnum() for c in piece)):
            words.append([])
        words[-1] += pending
        pending = []
    if pending:
        words.append(pending)
    return words


def _window_words(tokenizer, ids, times, probs, start, end, unspaced,
                  onset):
    """The words of one window. ids and times are the model's whole output;
    probs[i] belongs to ids[i] (None where there is none); onset is where the
    singing starts in the window."""
    eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    text = [(i, t) for i, t in enumerate(ids) if t < eot]
    out = []
    for group in _group(tokenizer, text, unspaced):
        word = tokenizer.decode([t for _, t in group]).strip()
        if not any(c.isalnum() for c in word):
            continue
        first, last = group[0][0], group[-1][0]
        a = start + (times[first - 1] if first else 0.0)
        b = start + times[last]
        sure = [probs[i] for i, _ in group if probs[i] is not None]
        score = float(np.exp(np.mean(np.log(np.maximum(sure, 1e-6))))
                      ) if sure else 0.0
        a = min(max(start, a) if out else max(onset, a), end)
        out.append({"w": word, "start": a, "end": min(max(a, b), end),
                    "score": score})
    # the alignment starts at time 0, so it cannot say when the very first
    # token ends: a one-token first word shares the second word's time
    if len(out) > 1 and out[0]["end"] - out[0]["start"] < 0.02:
        first, second = out[0], out[1]
        n1, n2 = len(_norm(first["w"])), len(_norm(second["w"]))
        share = (second["end"] - first["start"]) * n1 / float(n1 + n2)
        first["end"] = first["start"] + max(0.0, min(share, 0.12 + 0.07 * n1))
        second["start"] = first["end"]
    return out


def _tidy(words, spans):
    """Words in order, none before the one before it, none sung in a pause,
    none where nobody sings at all."""
    out, last = [], 0.0
    for w in words:
        a, b = max(w["start"], last), max(w["end"], last)
        near = [(s, e) for s, e in spans if e > a - 0.5 and s < b + 0.5]
        if not near:
            continue            # the model heard something in the silence
        # the time before a word runs back over a pause: start it where the
        # singing does
        inside = [(s, e) for s, e in near if s < b and e > a]
        if inside and a < inside[0][0] - 0.05:
            a = inside[0][0]
        if len(inside) > 1 and b - a > 1.0 and b - inside[-1][0] >= 0.1:
            a = max(a, inside[-1][0])
        b = max(b, a + 0.04)
        out.append({"w": w["w"], "start": round(float(a), 3),
                    "end": round(float(b), 3),
                    "score": round(float(w["score"]), 3)})
        last = out[-1]["end"]
    return out


def _probabilities(torch, model, features, prompt, ids, eot):
    """How likely the model finds each token of its own answer, read again in
    one pass."""
    out = [None] * len(ids)
    used = [i for i, t in enumerate(ids) if t != eot]
    used = used[:model.config.max_target_positions - len(prompt)]
    if not used:
        return out
    seq = prompt + [ids[i] for i in used]
    device = features.device
    logits = model(input_features=features,
                   decoder_input_ids=torch.tensor([seq[:-1]], device=device),
                   use_cache=False).logits[0].float()
    chances = torch.softmax(logits[len(prompt) - 1:], dim=-1)
    want = torch.tensor(seq[len(prompt):], device=chances.device)
    got = chances.gather(1, want[:, None])[:, 0].cpu().tolist()
    for i, p in zip(used, got):
        out[i] = p
    return out


def transcribe(stem, rate, language="en", vocal_spans=None, device="cpu",
               report=None, check=None):
    """Words of the vocal stem ((2, samples) or mono) with their times.
    vocal_spans ([[start, end]]) says where to listen: None finds it from the
    stem, and an empty list means that nobody sings."""
    from . import mv_audio, mv_models
    mono = np.asarray(stem, np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=0)
    mono = np.nan_to_num(mono)
    if vocal_spans is None:
        vocal_spans = mv_audio.vocal_activity(mono, rate)
    spans = [(float(s), float(e)) for s, e in vocal_spans]
    if not spans:
        return []
    directory = mv_models.path("lyrics")
    x = mv_audio.resample(mono, rate, WHISPER_RATE)
    parts = windows(spans, x, WHISPER_RATE)

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    device = torch.device(device)
    if check:
        check()
    if report:
        report(0.0, "Loading the lyrics transcriber")
    words, model = [], None
    try:
        mv_models.make_room(5 * 1024 ** 3, device)
        processor = WhisperProcessor.from_pretrained(directory,
                                                     local_files_only=True)
        tokenizer = processor.tokenizer
        # eager attention: the word times come from its cross-attention
        model = WhisperForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, attn_implementation="eager")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = model.eval().to(device, dtype)
        settings = model.generation_config
        language = str(language or "en").lower()
        if "<|%s|>" % language not in (getattr(settings, "lang_to_id", None)
                                       or {}):
            language = "en"
        unspaced = language in ("zh", "ja", "th", "lo", "my", "yue")
        eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        prompt = [settings.decoder_start_token_id,
                  settings.lang_to_id["<|%s|>" % language],
                  settings.task_to_id["transcribe"],
                  tokenizer.convert_tokens_to_ids("<|notimestamps|>")]
        for n, (start, end) in enumerate(parts):
            if check:
                check()
            if report:
                report(n / float(len(parts)),
                       "Reading the lyrics: part %d of %d" % (n + 1, len(parts)))
            piece = x[int(start * WHISPER_RATE):int(end * WHISPER_RATE)]
            if len(piece) < WHISPER_RATE // 5:
                continue
            fed = processor.feature_extractor(
                piece, sampling_rate=WHISPER_RATE, return_tensors="pt",
                return_attention_mask=True)
            features = fed["input_features"].to(device, dtype)
            with torch.inference_mode():
                out = model.generate(
                    input_features=features,
                    attention_mask=fed["attention_mask"].to(device),
                    language=language, task="transcribe",
                    # no timestamp tokens: asked for them, this model can
                    # skip the first line it hears
                    return_timestamps=False, return_token_timestamps=True)
                ids = out["sequences"][0].tolist()
                times = out["token_timestamps"][0].tolist()
                if len(times) < len(ids):
                    raise RuntimeError("[Music Video] This transformers version"
                                       " gave no time for some words.")
                # an answer that still has its prompt on the front
                skip = len(prompt) if ids[:1] == prompt[:1] else 0
                probs = [None] * skip + _probabilities(
                    torch, model, features, prompt, ids[skip:], eot)
            onset = min([s for s, e in spans if e > start and s < end]
                        + [end])
            words += _window_words(tokenizer, ids, times, probs, start, end,
                                   unspaced, max(start, onset))
    finally:
        del model
        mv_models.release()
    if report:
        report(1.0, "Lyrics read")
    return _tidy(words, spans)


# ------------------------------------------------------------------- lines

def join_words(words):
    """The words (strings) as one text, without spaces between those of a
    script that has none."""
    text, last = "", ""
    for word in words:
        letters = [c for c in word if c.isalnum()] or [" "]
        if text and not (_UNSPACED_CHAR.match(last)
                         and _UNSPACED_CHAR.match(letters[0])):
            text += " "
        text += word
        last = letters[-1]
    return text


def _split(text):
    """The words of a text that hold a letter or digit. A script without
    spaces gives one word per character, with the marks that belong to it."""
    out = []
    for word in text.split():
        if not _norm(word):
            continue
        parts = []
        for part in _UNSPACED_CHAR.split(word):
            if parts and not (_norm(part) and _norm(parts[-1])):
                parts[-1] += part
            else:
                parts.append(part)
        out += parts
    return out


def _split_heard(words):
    """Heard words cut the same way, each sharing its time evenly."""
    out = []
    for w in words or []:
        parts = _split(str(w["w"]))
        if len(parts) == 1:
            out.append(w)
            continue
        start, end = float(w["start"]), float(w["end"])
        step = (end - start) / max(1, len(parts))
        out += [dict(w, w=part, start=start + step * k,
                     end=start + step * (k + 1))
                for k, part in enumerate(parts)]
    return out


def _line(words, singer=""):
    return {"text": join_words([w["w"] for w in words]),
            "start": words[0]["start"], "end": words[-1]["end"],
            "singer": singer}


def _split_long(words):
    if len(words) < 4 or (len(words) <= LINE_WORDS
                          and words[-1]["end"] - words[0]["start"]
                          <= LINE_SECONDS):
        return [words]

    def worth(i):           # of starting a new line at word i
        gap = words[i]["start"] - words[i - 1]["end"]
        comma = words[i - 1]["w"].endswith((",", ";", ":"))
        middle = 1.0 - abs(i - len(words) / 2.0) / (len(words) / 2.0)
        return gap * 3.0 + (1.0 if comma else 0.0) + middle

    at = max(range(2, len(words) - 1), key=worth)
    return _split_long(words[:at]) + _split_long(words[at:])


def lines_from_words(words):
    """Sung lines: broken at pauses and sentence ends, long ones halved."""
    runs = []
    for w in words or []:
        if (runs and w["start"] - runs[-1][-1]["end"] < LINE_GAP
                and not runs[-1][-1]["w"].rstrip("\"')").endswith(
                    (".", "!", "?", "\u3002", "\uff01", "\uff1f"))):
            runs[-1].append(w)
        else:
            runs.append([w])
    return [_line(part) for run in runs for part in _split_long(run)]


def to_text(lines):
    """The lines as the text the user edits."""
    out = []
    for line in lines or []:
        hundredths = int(round(max(0.0, float(line.get("start") or 0)) * 100))
        singer = str(line.get("singer") or "").strip()
        out.append("[%02d:%05.2f] %s%s" % (
            hundredths // 6000, (hundredths % 6000) / 100.0,
            singer + ": " if singer else "", str(line.get("text") or "")))
    return "\n".join(out)


def _parse(text):
    """[(time or None, singer, line text)] of the user's text. Section
    headings like [Chorus] are left out. An LRC line with several times is
    sung at each of them."""
    out = []
    for raw in str(text or "").splitlines():
        s = _WORD_STAMP.sub("", raw.strip().lstrip("\ufeff")).strip()
        stamps = []
        m = _STAMP.match(s)
        while m:
            stamp = int(m.group(1)) * 60 + float(m.group(2).replace(":", "."))
            if stamp not in stamps:
                stamps.append(stamp)
            s = s[m.end():]
            m = _STAMP.match(s)
        if re.match(r"^\[[^\]]*\]$", s):
            continue
        singer = ""
        m = _NAME.match(s)
        if m:
            singer, s = m.group(1), s[m.end():]
        s = " ".join(s.split())
        if s and (stamps or singer or not _HEADING.match(s)):
            out.append((stamps or [None], singer, s))
    # Only with a time on every line is it known where the repeats go.
    if all(stamps[0] is not None for stamps, _, _ in out) and any(
            len(stamps) > 1 for stamps, _, _ in out):
        return sorted(((stamp, singer, s) for stamps, singer, s in out
                       for stamp in stamps), key=lambda row: row[0])
    return [(stamps[0], singer, s) for stamps, singer, s in out]


def _norm(word):
    return "".join(c for c in str(word).lower() if c.isalnum())


def _align(old, new, near):
    """[(i, j)]: the words old[i] == new[j] of the best alignment of the two
    whole lists. A repeated chorus fits in many places, so it is the song
    around it that has to decide. near(i) marks the new words whose line has
    the time of old word i: they win where all else is equal."""
    match, other, gap, start = 20, -10, -12, -2
    ids = {}
    a = [ids.setdefault(w, len(ids)) for w in old]
    b = np.array([ids.setdefault(w, len(ids)) for w in new], np.int64)
    n, m = len(a), len(b)
    never = -10 ** 12
    steps = gap * np.arange(m + 1)
    # a run of words left out costs a little more to start, so that a line
    # stays in one piece, but not at either end of the song
    begin = np.full(m + 1, start)
    begin[[0, m]] = 0
    # best score with i old and j new words used; skip: ending on an old word
    # left out. back: 0 a pair, 1 an old word left out, 2 a new one, and with
    # 4 and 8 the word before it was left out too.
    best, skip = steps, np.full(m + 1, never)
    back = np.zeros((n + 1, m + 1), np.uint8)
    back[0] = 2 + 8
    back[0, :2] = 2
    for i in range(1, n + 1):
        longer = skip >= best + begin
        skip = np.maximum(skip, best + begin) + gap
        pair, add = np.full(m + 1, never), np.full(m + 1, never)
        pair[1:] = best[:-1] + np.where(b == a[i - 1], match + near(i - 1),
                                        other)
        here = np.maximum(pair, skip)
        opened = here + (start if i < n else 0) - steps
        run = np.maximum.accumulate(opened)
        add[1:] = run[:-1] + steps[1:]
        best = np.maximum(here, add)
        back[i] = np.where(pair == best, 0, np.where(skip == best, 1, 2))
        back[i] += (4 * longer).astype(np.uint8)
        back[i, 1:] += (8 * (run > opened)[:-1]).astype(np.uint8)
    pairs, i, j, way = [], n, m, None
    while i or j:
        cell = int(back[i, j])
        way = cell & 3 if way is None else way
        if way == 0:
            i, j, way = i - 1, j - 1, None
            if a[i] == b[j]:
                pairs.append((i, j))
        elif way == 1:
            i, way = i - 1, 1 if cell & 4 else None
        else:
            j, way = j - 1, 2 if cell & 8 else None
    return pairs[::-1]


def _changes(old, new, near):
    """What became of the old words, as difflib's opcodes."""
    if len(old) * len(new) > ALIGN_CELLS:
        return difflib.SequenceMatcher(None, old, new,
                                       autojunk=False).get_opcodes()
    out, i, j = [], 0, 0
    for x, y in _align(old, new, near) + [(len(old), len(new))]:
        if x > i or y > j:
            out.append(("replace" if x > i and y > j else
                        "delete" if x > i else "insert", i, x, j, y))
        if x < len(old):
            out.append(("equal", x, x + 1, y, y + 1))
        i, j = x + 1, y + 1
    return out


def _place(lengths, t0, t1, spans, fill, from_right):
    """(start, end) for words of these letter counts, in the singing between
    t0 and t1. fill: spread over all of it; otherwise at most 2.5 times a
    spoken pace, against the right-hand neighbour when from_right."""
    want = [0.12 + 0.07 * n for n in lengths]
    total = sum(want)
    if t1 - t0 < 0.02 * len(want):          # no room between the neighbours
        t1 = t0 + 0.05 * len(want)
    room = [(max(s, t0), min(e, t1)) for s, e in spans
            if min(e, t1) - max(s, t0) > 0.05]
    if sum(e - s for s, e in room) < 0.05 * len(want):
        room = [(t0, t1)]                   # nobody seems to sing there
    have = sum(e - s for s, e in room)
    scale = have / total if fill else min(have / total, 2.5)
    at = have - total * scale if from_right else 0.0

    def real(p, later):
        """A place on the sung time line as song time. At a join between two
        stretches, `later` picks the second."""
        for i, (s, e) in enumerate(room):
            size = e - s
            if p < size - 1e-9 or (not later and p <= size + 1e-9) \
                    or i == len(room) - 1:
                return i, min(e, s + max(0.0, p))
            p -= size

    out = []
    for d in want:
        d *= scale
        i, a = real(at, True)
        j, b = real(at + d, False)
        if i != j:              # a word is not held across a pause
            if room[i][1] - a >= b - room[j][0]:
                b = room[i][1]
            else:
                a = room[j][0]
        out.append((a, max(a, b)))
        at += d
    return out


def apply_text(text, words, vocal_spans, duration, before=""):
    """(words, lines) for the user's text, timed from the old words: unchanged
    words keep their time, the rest are fitted into the singing around them. A
    changed [mm:ss.xx] moves its line; before is the text as it was, so a time
    that already stood there is not taken for a change."""
    rows = _parse(text)
    stood = {round(r[0], 2) for r in _parse(before) if r[0] is not None}
    spans = [(float(s), float(e)) for s, e in (vocal_spans or [])]
    old = _split_heard(words)
    duration = float(duration or 0) or max(
        [e for _, e in spans] + [float(w["end"]) for w in old] + [1.0])
    new, heads = [], []             # words, and each row's (first, after_last)
    for _, _, line in rows:
        first = len(new)
        new += _split(line)
        heads.append((first, len(new)))
    n = len(new)
    start, end, score = [None] * n, [None] * n, [0.0] * n

    lengths = [len(_norm(w)) for w in new]
    # the times each line has: from its own to the next, also of a line that
    # has since been taken out
    since, until = np.full(n, np.inf), np.full(n, np.inf)
    stamps = sorted(stood | {r[0] for r in rows if r[0] is not None})
    stamps.append(np.inf)
    for (stamp, _, _), (a, b) in zip(rows, heads):
        if stamp is not None:
            since[a:b] = stamp - 0.15
            until[a:b] = stamps[bisect.bisect(stamps, stamp + 0.15)] - 0.15

    def near(i):
        t = float(old[i]["start"])
        return (since <= t) & (t < until)

    changes = _changes([_norm(w["w"]) for w in old], [_norm(w) for w in new],
                       near)
    for tag, i1, i2, j1, j2 in changes:
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                start[j], end[j] = float(old[i]["start"]), float(old[i]["end"])
                score[j] = (float(old[i].get("score", 1.0))
                            if tag == "equal" else 1.0)
        elif tag == "replace":
            t0, t1 = float(old[i1]["start"]), float(old[i2 - 1]["end"])
            if t0 < since[j1] < t1 - 0.3:   # what was sung before its line
                t0 = since[j1] + 0.15       # is not its time
            times = _place(lengths[j1:j2], t0, t1, spans, True, False)
            for j, (a, b) in zip(range(j1, j2), times):
                start[j], end[j] = a, b

    # a time the user changed wins over the one heard
    pinned = set()
    for (stamp, _, _), (a, b) in zip(rows, heads):
        if stamp is None or a == b:
            continue
        if round(stamp, 2) in stood and any(
                start[j] is not None for j in range(a, b)):
            continue
        stamp = min(max(0.0, stamp), duration)
        if start[a] is not None and abs(start[a] - stamp) <= 0.15:
            continue
        move = None if start[a] is None else stamp - start[a]
        for j in range(a, b):
            if move is not None and abs(move) <= 2.0 and start[j] is not None:
                start[j] = max(0.0, start[j] + move)
                end[j] = max(start[j], end[j] + move)
            else:
                start[j] = end[j] = None
        if start[a] is None:
            start[a] = stamp
        pinned.add(a)
    # nothing before a pinned word may be later than it, nothing after earlier
    for p in sorted(pinned):
        for j in range(n):
            if start[j] is None or j == p:
                continue
            if j < p and start[j] >= start[p] and j not in pinned:
                start[j] = end[j] = None
            elif j < p and end[j] is not None:
                end[j] = min(end[j], max(start[j], start[p]))
            elif j > p and start[j] < start[p] and j not in pinned:
                start[j] = end[j] = None

    # the words still without a time, run by run
    j = 0
    while j < n:
        if end[j] is not None:
            j += 1
            continue
        k = j + 1
        while k < n and end[k] is None and start[k] is None:
            k += 1
        before = start[j] if start[j] is not None else (
            end[j - 1] if j else None)
        after = start[k] if k < n else None
        t0 = before if before is not None else (
            spans[0][0] if spans else 0.0)
        t1 = after if after is not None else (
            spans[-1][1] if spans else duration)
        if before is None and after is not None and after <= t0:
            t0 = max(0.0, after - sum(0.12 + 0.07 * c for c in lengths[j:k]))
        if after is None and t1 <= t0:
            t1 = max(duration, t0)
        times = _place(lengths[j:k], t0, max(t0, t1), spans,
                       before is None and after is None,
                       before is None and after is not None)
        if start[j] is not None:            # a pinned first word stays put
            times[0] = (start[j], max(start[j], times[0][1]))
        for m, (a, b) in zip(range(j, k), times):
            start[m], end[m] = a, b
        j = k

    out, last = [], 0.0
    for w, a, b, s in zip(new, start, end, score):
        a = min(max(a, last), duration)
        b = min(max(b, a + 0.04), max(duration, a))
        last = a
        out.append({"w": w, "start": round(float(a), 3),
                    "end": round(float(b), 3), "score": round(float(s), 3)})
    lines = []
    for (stamp, singer, line), (a, b) in zip(rows, heads):
        if a == b:
            continue
        lines.append({"text": line, "start": out[a]["start"],
                      "end": out[b - 1]["end"], "singer": singer})
    return out, lines
