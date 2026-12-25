"""The music video's shot list and its timing (mv_shots.py).

This is the only place timing is worked out. Everything else asks layout().

Movie frames are ints at 24 fps, frame 0 is the song's time 0. A shot covers
start to end of the movie. A "run" is one cut shot and the continuations
after it: one Nexus chain folder, clips 1..n.

WHAT A CLIP SAMPLES

H3 makes clips of 17k+5 frames. A clip's sampled frames are

    head + kept + what is thrown away at its end

head is up to 12 frames of lead for a run's first clip, and the held frames
(H) for a continuation. kept is end - start. A clip that a continuation
follows has nothing to spare: sampled = head + kept + G, G the Geiru drop.
So the next clip starts, on the song, at

    at + sampled - H - G

which is nexus_song.offset's rule. Any other clip is sampled as long as it
needs to be, and its ending is trimmed when the movie is put together.

WHAT IS PUT BACK

A finished clip belongs to a shot's id at its place in the list, so a change
that is taken back has to give the very same list again. plan["undo"] keeps
what that needs. A list is kept as rows, [id, start, end, join]:

    time    [[rows before, rows after]]: each stretch of the list that the
            song's Start and End and the render lengths changed
    late    such stretches from before that were edited since: they fit again
            when that edit is taken back
    edits   the same for each edit, with which edit it was
    shots   {id: shot}: shots that are in no list at the moment

A stretch is put back only while the list still has its rows after.

No torch, no ComfyUI.
"""

import bisect
import copy
import hashlib
import math
import re
import uuid

from . import nexus_registry as reg

FPS = 24
LEAD = 12               # frames sampled ahead of a run's first kept frame
SHORT = 24              # a shot under this is merged into a neighbour
MIN_FRAMES = 124        # settings.min_frames when unset
MAX_FRAMES = 192        # settings.max_frames when unset
PACE_SECONDS = {"slow": 8, "medium": 5, "fast": 3}
JOINS = ("cut", "continue")
SOUNDS = ("auto", "vocals", "mix", "silence", "free")
CUTAWAY_GAP = 3         # singing shots between two cutaways
RUN_MAX = 3             # shots build() puts in one run for a phrase
BREATH = 0.6            # seconds: a shorter pause does not end a phrase
CHAIN_ROOT = "MusicVideo"
UNDO_MAX = 40           # edits that can be taken back
AWAY_MAX = 300          # shots kept that no list and no note uses


def _int(value, default=0):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return int(round(v)) if math.isfinite(v) else default


def _num(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return v if math.isfinite(v) else default


def new_id():
    return "s" + uuid.uuid4().hex[:8]


# ---------------------------------------------------------------------------
# the grid
# ---------------------------------------------------------------------------

def _down(frames):
    """The largest clip length at or below `frames`."""
    n = max(int(frames), reg.FRAME_OFFSET)
    return min(n - (n - reg.FRAME_OFFSET) % reg.FRAME_STEP, reg.FRAME_MAX)


def limits(settings):
    """{"H", "G", "min_len", "lo", "max_len"} for these settings. min_len is
    the shortest clip made, lo the shortest one a continuation may follow,
    max_len the longest. min_len is over 2 * (H + G): Motion Context holds
    the previous clip's sound to its real end, H + G frames, and refuses a
    clip whose own sound is not more than twice that. max_len is at least two grid steps above lo, so that
    any run of 24 frames or more can be covered."""
    s = settings if isinstance(settings, dict) else {}
    h = reg.snap_hold(_int(s.get("context_length"), reg.HOLD_DEFAULT))
    g = reg.GEIRU_FRAMES if s.get("geiru_drop") else 0
    top = reg.FRAME_MAX - 2 * reg.FRAME_STEP
    want = _int(s.get("min_frames"), MIN_FRAMES) or MIN_FRAMES
    min_len = min(reg.snap_frames(max(want, 2 * (h + g) + 1)), top)
    lo = min(reg.snap_frames(max(min_len, max(LEAD, h) + g + SHORT)), top)
    max_len = max(_down(_int(s.get("max_frames"), MAX_FRAMES) or MAX_FRAMES),
                  lo + 2 * reg.FRAME_STEP)
    return {"H": h, "G": g, "min_len": min_len, "lo": lo, "max_len": max_len}


def _follow_kept(head, lim):
    """The kept lengths a shot may have when a continuation follows it."""
    return [n - head - lim["G"]
            for n in range(lim["lo"], lim["max_len"] + 1, reg.FRAME_STEP)]


def _sole_kept(head, lim):
    """The most a shot with no continuation after it may keep."""
    return lim["max_len"] - head - lim["G"]


def markers(plan):
    """(start, end) of the movie on the song, in frames. The end never goes
    past the file."""
    song = plan.get("song") or {}
    samples, rate = _int(song.get("samples")), _int(song.get("rate"))
    total = None
    if samples > 0 and rate > 0:
        total = samples * FPS // rate
    elif _num(song.get("duration")) > 0:
        total = int(_num(song.get("duration")) * FPS + 1e-6)
    end = _int(song.get("end"))
    if total is not None:
        end = min(end, total) if end > 0 else total
    end = max(1, end)
    start = min(max(0, _int(song.get("start"))), end - 1)
    return start, end


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------

def singers(text):
    """The names in "Ann & Ben", or in "Ann, the lead singer"."""
    return [n.strip().casefold() for n in re.split(r"[,&/+]", str(text or ""))
            if n.strip()]


def _runs(shots):
    """The shots as runs: a cut, then the continuations after it."""
    runs = []
    for i, shot in enumerate(shots):
        if i == 0 or shot.get("join") != "continue":
            runs.append([])
        runs[-1].append(shot)
    return runs


def layout(plan):
    """Where every shot is sampled: [{id, chain, clip, first, last_in_run,
    at, head, kept, sampled, start, end}]. at is the song frame of the first
    sampled frame. The plan is read as it is; normalize() makes it legal, and
    must be run again after the song markers or context_length, geiru_drop,
    min_frames or max_frames change."""
    lim = limits(plan.get("settings"))
    rows = []
    for run in _runs(plan.get("shots") or []):
        chain = "%s/%s/r_%s" % (CHAIN_ROOT, plan.get("id") or "", run[0]["id"])
        for i, shot in enumerate(run):
            start, end = int(shot["start"]), int(shot["end"])
            head = lim["H"] if i else min(LEAD, max(0, start))
            kept = end - start
            tail = lim["G"]
            sampled = reg.snap_frames(max(lim["min_len"], head + kept + tail))
            rows.append({"id": shot["id"], "chain": chain, "clip": i + 1,
                         "first": i == 0, "last_in_run": i == len(run) - 1,
                         "at": start - head, "head": head, "kept": kept,
                         "sampled": sampled, "start": start, "end": end})
    return rows


def cost(plan):
    rows = layout(plan)
    return {"shots": len(rows),
            "kept_frames": sum(r["kept"] for r in rows),
            "sampled_frames": sum(r["sampled"] for r in rows)}


# ---------------------------------------------------------------------------
# normalize
# ---------------------------------------------------------------------------

def _shot(raw, at, used):
    """A shot with every field, of the right kind."""
    raw = raw if isinstance(raw, dict) else {}
    out = dict(raw)
    sid = str(raw.get("id") or "")
    while not sid or sid in used or not all(
            c.isascii() and (c.isalnum() or c == "_") for c in sid):
        sid = new_id()
    used.add(sid)
    out["id"] = sid
    out["start"] = _int(raw.get("start"), at)
    out["end"] = _int(raw.get("end"), out["start"])
    out["join"] = "continue" if raw.get("join") == "continue" else "cut"
    out["sings"] = bool(raw.get("sings"))
    out["show_singer"] = bool(raw.get("show_singer"))
    out["sound"] = raw.get("sound") if raw.get("sound") in SOUNDS else "auto"
    for key in ("singer", "section", "setting", "action", "camera", "prompt"):
        out[key] = str(raw.get(key) or "")
    out["prompt_edited"] = bool(raw.get("prompt_edited"))
    out["seed"] = min(max(0, _int(raw.get("seed"))), reg.SEED_MAX)
    return out


def _clone(shot):
    """A new continuation that carries on a shot too long to make as one."""
    new = dict(shot, id=new_id(), join="continue", prompt="",
               prompt_edited=False)
    for key in _IDEAS:          # what the user did not type is made up again
        if key not in (shot.get("hand") or []):
            new[key] = ""
    new["seed"] = (_int(shot.get("seed")) + 1) % (reg.SEED_MAX + 1)
    return new


def _nearest(values, want):
    return min(values, key=lambda v: (abs(v - want), v))


def _fit_run(segs, rs, re_, lim):
    """One run made legal. segs: [[shot, wanted end]], the last one ending at
    re_. Boundaries go to the nearest legal length that still leaves the rest
    of the run coverable. -> [(shot, start, end)]"""
    i = 0
    while i < len(segs) and len(segs) > 1:
        start = segs[i - 1][1] if i else rs
        if segs[i][1] - start >= SHORT:
            i += 1
        elif i == 0:                     # the run's first shot takes the next
            segs[0][1] = segs[1][1]
            del segs[1]
        else:
            segs[i - 1][1] = segs[i][1]
            del segs[i]
    out, pos = [], rs
    while True:
        head = lim["H"] if out else min(LEAD, rs)
        shot, end = segs[0]
        if len(segs) > 1 and end - pos < SHORT:  # snapping swallowed it
            if out:
                del segs[0]
            else:
                segs[0][1] = segs[1][1]
                del segs[1]
            continue
        rem, most = re_ - pos, _sole_kept(head, lim)
        allowed = [k for k in _follow_kept(head, lim) if rem - k >= SHORT]
        if (len(segs) == 1 and rem <= most) or not allowed:
            # not allowed: too little left for two shots, so it fits one
            out.append((shot, pos, re_))
            return out
        want = rem if len(segs) == 1 else end - pos
        if want > most + (0 if len(segs) == 1 else reg.FRAME_STEP // 2):
            k = _nearest(allowed, min(most, want // 2))   # too long: split
            segs[0] = [_clone(shot), end]
        else:
            k = _nearest(allowed, want)
            del segs[0]
        out.append((shot, pos, pos + k))
        pos += k


def normalize(plan):
    """A copy of the plan whose shot list is legal: gapless from the song's
    start marker to its end marker, the first shot a cut, every clip a length
    H3 makes. Cuts stay where they are unless a run is under 24 frames. A
    legal plan comes back unchanged."""
    p = copy.deepcopy(plan)
    lim = limits(p.get("settings"))
    s0, s1 = markers(p)
    if isinstance(p.get("song"), dict):
        p["song"]["start"], p["song"]["end"] = s0, s1
    used, shots, at = set(), [], s0
    for raw in p.get("shots") or []:
        shot = _shot(raw, at, used)
        at = shot["end"]
        shots.append(shot)
    if not shots:
        p["shots"] = []
        return p
    shots.sort(key=lambda s: s["start"])
    for shot in shots:
        shot["start"] = min(max(shot["start"], s0), s1)
    shots[0]["start"], shots[0]["join"] = s0, "cut"

    runs = _runs(shots)
    i = 0
    while len(runs) > 1 and i < len(runs):
        end = runs[i + 1][0]["start"] if i + 1 < len(runs) else s1
        if end - runs[i][0]["start"] >= SHORT:
            i += 1
            continue
        del runs[i]
        if i == 0:
            runs[0][0]["start"] = s0
        else:
            i -= 1              # the run before is longer now

    done = []
    for n, run in enumerate(runs):
        rs = run[0]["start"]
        re_ = runs[n + 1][0]["start"] if n + 1 < len(runs) else s1
        segs, low = [], rs
        for j, shot in enumerate(run):
            end = run[j + 1]["start"] if j + 1 < len(run) else re_
            low = min(max(end, low), re_)
            segs.append([shot, low])
        for j, (shot, start, end) in enumerate(_fit_run(segs, rs, re_, lim)):
            shot.update(start=start, end=end, join="continue" if j else "cut")
            done.append(shot)
    p["shots"] = done
    return p


# ---------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------

def _lines(lyrics):
    out = []
    for line in lyrics.get("lines") or []:
        a, b = _num(line.get("start")), _num(line.get("end"))
        out.append({"text": str(line.get("text") or ""), "start": a,
                    "end": max(a, b), "singer": str(line.get("singer") or "")})
    return out


def all_words(plan):
    """[(start, end, text, line index or None, singer)] in song order. Without
    word times, a line's words are spread evenly over the line."""
    lyrics = plan.get("lyrics") or {}
    lines = _lines(lyrics)
    order = sorted(range(len(lines)), key=lambda k: lines[k]["start"])
    starts = [lines[k]["start"] for k in order]
    out = []
    for word in lyrics.get("words") or []:
        text = str(word.get("w") or "").strip()
        if not text:
            continue
        a = _num(word.get("start"))
        b = max(a, _num(word.get("end"), a))
        mid = (a + b) / 2.0
        near = None
        if lines:           # its line is among the last few begun by now
            i = bisect.bisect_right(starts, mid)
            near = min(order[max(0, i - 3):i + 1], key=lambda k: max(
                lines[k]["start"] - mid, mid - lines[k]["end"], 0.0))
        out.append((a, b, text, near, lines[near]["singer"] if lines else ""))
    if not out:
        for k, line in enumerate(lines):
            parts = line["text"].split()
            step = (line["end"] - line["start"]) / max(1, len(parts))
            for i, text in enumerate(parts):
                out.append((line["start"] + step * i,
                            line["start"] + step * (i + 1), text, k,
                            line["singer"]))
    out.sort(key=lambda w: (w[0], w[1]))
    return out


# scripts written without spaces between the words (as in mv_lyrics)
_UNSPACED = ((0x0E00, 0x0EFF),              # Thai, Lao
             (0x1000, 0x109F),              # Myanmar
             (0x1780, 0x17FF),              # Khmer
             (0x3005, 0x3007), (0x3040, 0x30FF), (0xFF66, 0xFF9D),    # kana
             (0x3400, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))  # CJK


def _unspaced(ch):
    return any(a <= ord(ch) <= b for a, b in _UNSPACED)


def _join_words(words):
    text, last = "", " "
    for w in words:
        # a comma or a tone mark belongs to the letter beside it
        letters = [c for c in w if c.isalnum()] or [" "]
        if text and not (_unspaced(last) and _unspaced(letters[0])):
            text += " "
        text += w
        last = letters[-1]
    return text


def _pieces(words, start, end, at):
    """The line pieces of the words whose midpoint is in [start, end)."""
    a, b = start / float(FPS), end / float(FPS)
    pieces, last = [], None
    for ws, we, text, line, singer in words:
        if not a <= (ws + we) / 2.0 < b:
            continue
        if pieces and line == last:
            pieces[-1]["words"].append(text)
            pieces[-1]["end"] = max(pieces[-1]["end"], we)
        else:
            pieces.append({"words": [text], "start": ws, "end": we,
                           "singer": singer})
            last = line
    return [{"text": _join_words(p["words"]), "start": p["start"],
             "end": p["end"], "singer": p["singer"],
             "at": round(max(0.0, p["start"] - at / float(FPS)), 3)}
            for p in pieces]


def shot_words(plan, shot):
    """The line pieces sung inside the shot: [{text, start, end, singer,
    at}]. A word belongs to the shot holding its midpoint. start and end are
    song seconds, at is seconds into the sampled clip."""
    row = next((r for r in layout(plan) if r["id"] == shot.get("id")), None)
    if row is None:
        row = {"start": int(shot["start"]), "end": int(shot["end"]),
               "at": int(shot["start"])}
    return _pieces(all_words(plan), row["start"], row["end"], row["at"])


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def _spans(plan, words):
    """Where a phrase is being sung, in frames: the lyric lines, else the
    analysis' vocal activity. Singing that runs on with hardly a breath is
    one phrase."""
    spans = [(l["start"], l["end"])
             for l in _lines(plan.get("lyrics") or {}) if l["end"] > l["start"]]
    if not spans:
        for pair in (plan.get("analysis") or {}).get("vocal") or []:
            spans.append((_num(pair[0]), _num(pair[1])))
    if not spans:
        spans = [(w[0], w[1]) for w in words]
    out = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] < BREATH:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a * FPS, b * FPS) for a, b in out]


def _candidates(plan, words, spans, s0, s1):
    """({frame: cost of cutting there}, section start frames)."""
    analysis = plan.get("analysis") or {}
    base = {}

    def add(frame, value):
        if s0 < frame < s1:
            base[frame] = min(value, base.get(frame, value))

    for f in range(s0 + 12, s1, 12):
        add(f, 0.9)
    for first, second in zip(words, words[1:]):
        if second[0] - first[1] >= 0.2:
            add(int(round((first[1] + second[0]) / 2.0 * FPS)), 0.5)
    for t in analysis.get("beats") or []:
        add(int(round(_num(t) * FPS)), 0.35)
    for t in analysis.get("downbeats") or []:
        add(int(round(_num(t) * FPS)), 0.15)
    sections = []
    for sec in analysis.get("sections") or []:
        f = int(round(_num(sec.get("start")) * FPS))
        add(f, 0.0)
        if s0 < f < s1:
            sections.append(f)

    inside_word, inside_span = set(), set()
    for w in words:
        inside_word.update(range(int(math.floor(w[0] * FPS + 1)) + 1,
                                 int(math.ceil(w[1] * FPS - 1))))
    for a, b in spans:
        inside_span.update(range(int(math.floor(a)) + 1, int(math.ceil(b))))
    for f in base:
        if f in inside_word:
            base[f] += 4.0
        elif f in inside_span:
            base[f] += 0.5
    return base, sorted(sections)


def _cut_points(plan, words, spans, s0, s1, lim):
    """The frames build() puts a boundary at, s0 and s1 included."""
    pace = (plan.get("settings") or {}).get("pace")
    target = PACE_SECONDS.get(pace, PACE_SECONDS["medium"]) * FPS
    cmax = _sole_kept(LEAD, lim)
    cmin = max(SHORT, min(target // 2, cmax // 2))
    costs, sections = _candidates(plan, words, spans, s0, s1)
    points = [s0] + sorted(costs) + [s1]
    costs[s1] = 0.0
    best, back, low = [math.inf] * len(points), [0] * len(points), 0
    best[0] = 0.0
    for j in range(1, len(points)):
        f = points[j]
        while f - points[low] > 2 * cmax:
            low += 1
        for i in range(low, j):
            length = f - points[i]
            if best[i] == math.inf or length < (SHORT if f == s1 else cmin):
                continue
            value = best[i] + costs[f] + 2.0 * ((length - target) /
                                               float(target)) ** 2
            if length > cmax:
                value += 1.0
            value += 1.5 * sum(1 for s in sections
                               if points[i] + 12 < s < f - 12)
            if value < best[j]:
                best[j], back[j] = value, i
    if best[-1] == math.inf:
        return [s0, s1], costs
    out, j = [s1], len(points) - 1
    while j:
        j = back[j]
        out.append(points[j])
    return out[::-1], costs


def _joins(points, costs, spans, lim):
    """[(start, join)]: a boundary inside a phrase continues instead of
    cutting, and a shot too long to be one gets its continuations where the
    words allow."""
    out, pos, run = [(points[0], "cut")], points[0], 1
    for i in range(1, len(points)):
        end = points[i]
        head = lim["H"] if run > 1 else min(LEAD, out[-1][0])
        while end - pos > _sole_kept(head, lim):
            allowed = [k for k in _follow_kept(head, lim)
                       if end - pos - k >= SHORT]
            half = min(_sole_kept(head, lim), (end - pos) // 2)
            k = min(allowed, key=lambda k: (
                costs.get(pos + k, 0.9) + abs(k - half) / 96.0, k))
            pos, run, head = pos + k, run + 1, lim["H"]
            out.append((pos, "continue"))
        if i == len(points) - 1:
            break
        keep = end - pos
        legal = _nearest(_follow_kept(head, lim), keep)
        sung = any(a + 6 < end < b - 6 for a, b in spans)
        if sung and run < RUN_MAX and abs(legal - keep) <= reg.FRAME_STEP // 2 \
                and points[i + 1] - (pos + legal) >= SHORT:
            pos, run = pos + legal, run + 1
            out.append((pos, "continue"))
        else:
            pos, run = end, 1
            out.append((pos, "cut"))
    return out


def _section_at(plan, frame):
    t = frame / float(FPS)
    label = ""
    for sec in (plan.get("analysis") or {}).get("sections") or []:
        if _num(sec.get("start")) <= t:
            label = str(sec.get("label") or "")
    return label


def _basis(pieces, cutaways):
    """What a shot's part is decided from, as a short key."""
    text = repr((cutaways, [(p["singer"], p["text"]) for p in pieces]))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _cast_roles(plan, words):
    """Sets sings, show_singer and singer on the built shots. What was
    decided is kept in the shot's "heard", and a run is not decided anew
    while its words are the same: a finished clip has its lips in it."""
    rows = {r["id"]: r for r in layout(plan)}
    cutaways = bool((plan.get("settings") or {}).get("cutaways", True))
    since, show_next, keys = 0, True, {}
    for run in _runs(plan["shots"]):
        heard = [_pieces(words, s["start"], s["end"], rows[s["id"]]["at"])
                 for s in run]
        for shot, pieces in zip(run, heard):
            keys[shot["id"]] = _basis(
                pieces, any(heard) and cutaways and len(run) == 1)
        kept = [(s.get("heard") or {}).get(keys[s["id"]]) for s in run]
        if all(kept):
            for shot, role in zip(run, kept):
                shot.update(zip(_ROLE, role))
            if not any(heard):
                show_next = not run[0]["show_singer"]
            elif run[0]["show_singer"]:
                since += sum(s["sings"] for s in run)
            else:
                since = 0
            continue
        if not any(heard):
            for shot in run:
                shot.update(sings=False, show_singer=show_next, singer="")
            show_next = not show_next
            continue
        if cutaways and len(run) == 1 and since >= CUTAWAY_GAP:
            run[0].update(sings=False, show_singer=False, singer="")
            since = 0
            continue
        for shot, pieces in zip(run, heard):
            count = {}
            for p in pieces:
                if p["singer"]:
                    count[p["singer"]] = count.get(p["singer"], 0) + \
                        len(p["text"])
            shot.update(sings=bool(pieces), show_singer=True,
                        singer=max(count, key=count.get) if count else "")
            since += bool(pieces)
    for shot in plan["shots"]:
        key = keys[shot["id"]]
        old = [k for k in (shot.get("heard") or {}).items() if k[0] != key]
        shot["heard"] = dict(old[-3:] + [(key, [shot[k] for k in _ROLE])])


def build(plan):
    """A copy of the plan with a new shot list made from the analysis, the
    lyrics and the pace. A shot with the same start, end and join as an old
    one keeps that one's id (and so its progress), seed, sound, ideas and
    prompt, what the user set by hand, and who sings while its words are the
    same. Old ones are looked for in the list and in what left it before."""
    p = copy.deepcopy(plan)
    lim = limits(p.get("settings"))
    s0, s1 = markers(p)
    words = all_words(p)
    spans = _spans(p, words)
    points, costs = _cut_points(p, words, spans, s0, s1, lim)
    p["shots"] = [{"start": start, "join": join}
                  for start, join in _joins(points, costs, spans, lim)]
    p["shots"][-1]["end"] = s1
    for shot, after in zip(p["shots"], p["shots"][1:]):
        shot["end"] = after["start"]
    p = normalize(p)
    seed = _int((p.get("settings") or {}).get("seed"))
    for i, shot in enumerate(p["shots"]):
        shot["seed"] = (max(0, seed) + i) % (reg.SEED_MAX + 1)
    old = _same_places(p, plan)
    _cast_roles(p, words)
    for shot in p["shots"]:
        shot["section"] = _section_at(p, (shot["start"] + shot["end"]) // 2)
        was = old.get(shot["id"])
        if was:
            # who sings here, where the user said so themselves
            for key in _ROLE:
                if key in (was.get("hand") or []):
                    shot[key] = was.get(key, shot[key])
    _recast(p, plan)
    _set_aside(p, plan)
    if _rows(retime(p)["shots"]) != _rows(p["shots"]):
        # notes from the list before would cut this one again later
        p["undo"].update(time=[], late=[])
    return p


# ---------------------------------------------------------------------------
# putting things back
# ---------------------------------------------------------------------------

def _rows(shots):
    return [[s["id"], s["start"], s["end"], s["join"]] for s in shots]


def _stretches(was, now):
    """[[rows of was, rows of now]]: every stretch where they differ."""
    out, i, j = [], 0, 0
    for row in [r for r in was if r in now] + [None]:
        a = was.index(row, i) if row else len(was)
        b = now.index(row, j) if row else len(now)
        if a > i or b > j:
            out.append([was[i:a], now[j:b]])
        i, j = a + 1, b + 1
    return out


def _put_back(rows, stretches):
    """(rows with each stretch as it was, the stretches that do not fit)"""
    rows, left = list(rows), []
    for was, now in stretches:
        if now:
            at = next((k for k in range(len(rows))
                       if rows[k:k + len(now)] == now), None)
        elif was[-1][2] == rows[0][1]:
            at = 0
        else:
            at = len(rows) if was[0][1] == rows[-1][2] else None
        if at is None:
            left.append([was, now])
        else:
            rows[at:at + len(now)] = was
    return rows, left


def _whole(rows, undo):
    """(the list as the user left it, without what the song's Start and End
    and the render lengths did to it; the stretches that do not fit because
    they were edited since)"""
    s0, s1, time = rows[0][1], rows[-1][2], undo["time"]
    # a late one is from before the others, so it holds more of the list
    rows, left = _put_back(rows, undo["late"] + time)
    have, hidden = {r[0] for r in rows}, []
    for row in (r for was, _ in time for r in was):
        if row[0] not in have:
            hidden.append(row)
        elif row[0] == rows[0][0] and row[1] < s0 == rows[0][1]:
            rows[0] = [row[0], row[1], rows[0][2], row[3]]
        elif row[0] == rows[-1][0] and row[2] > s1 == rows[-1][2]:
            rows[-1] = rows[-1][:2] + [row[2], rows[-1][3]]
    # shots outside Start and End cannot have been edited
    rows = [r for r in hidden if r[2] <= s0] + rows + [
        r for r in hidden if r[1] >= s1]
    whole = []
    for row in rows:                    # gapless, whatever was edited
        if not whole or row[1] > whole[-1][1]:
            if whole and whole[-1][2] != row[1]:
                whole[-1] = whole[-1][:2] + [row[1], whole[-1][3]]
            whole.append(row)
    return whole, left


def _undo(plan):
    """The plan's notes, with every part there."""
    kept = plan.get("undo") if isinstance(plan.get("undo"), dict) else {}
    plan["undo"] = {"time": kept.get("time") or [],
                    "late": kept.get("late") or [],
                    "edits": kept.get("edits") or [],
                    "shots": kept.get("shots") or {}}
    return plan["undo"]


def _same_places(p, plan):
    """Shots of p that are new, at a place where plan has or had a shot, are
    that shot again, so its clip fits again. -> {id: that shot}"""
    away = _undo(p)["shots"]
    mine = [s for s in plan.get("shots") or [] if s.get("id")]
    known = {s["id"] for s in mine} | set(away)
    places = {(s.get("start"), s.get("end"), s.get("join")): s
              for s in list(away.values()) + mine}
    used, old = {s["id"] for s in p["shots"]}, {}
    for shot in p["shots"]:
        was = places.get((shot["start"], shot["end"], shot["join"]))
        if was and shot["id"] not in known and was["id"] not in used:
            used.add(was["id"])
            shot.clear()                # nothing of the shot it came from
            shot.update(copy.deepcopy(was))
            old[was["id"]] = was
    return old


def _set_aside(p, plan):
    """Keeps the shots that plan has and p has not."""
    undo = _undo(p)
    away, now = undo["shots"], {s["id"] for s in p["shots"]}
    for shot in [s for s in plan.get("shots") or [] if s.get("id")]:
        away.pop(shot["id"], None)
        away[shot["id"]] = dict(shot) if shot.get("prompt_edited") \
            else dict(shot, prompt="")          # it is written again
    needed = {row[0] for note in [undo["time"], undo["late"]] + [
        e["changes"] for e in undo["edits"]] for was, _ in note for row in was}
    spare = [i for i in away if i not in now and i not in needed]
    for i in now.union(spare[:-AWAY_MAX]):
        away.pop(i, None)


def _settle(plan, rows, late):
    """A copy of the plan with the shots in rows, normalized, and a note of
    what that changed. late: the stretches to keep for later."""
    p = copy.deepcopy(plan)
    shots = dict(_undo(p)["shots"], **{s["id"]: s for s in p["shots"]})
    s0, s1 = markers(p)
    seen = [r for r in rows if r[2] > s0 and r[1] < s1] or rows
    p["shots"] = [dict(shots[i], start=start, end=end, join=join)
                  for i, start, end, join in seen if i in shots]
    p = normalize(p)
    _same_places(p, plan)
    p["undo"].update(time=_stretches(rows, _rows(p["shots"])),
                     late=late[:UNDO_MAX])
    _set_aside(p, plan)
    return p


def retime(plan):
    """A copy of the plan whose shot list follows its song's Start and End
    and its render lengths. It is always worked out from the list as the user
    left it, so putting them back gives the same shots again."""
    if not plan.get("shots"):
        return normalize(plan)
    p = _settle(plan, *_whole(_rows(plan["shots"]), _undo(dict(plan))))
    return _recast(p, plan)


def _taken_back(plan, op):
    """(the edit that op takes back, the list's rows without it, the stretches
    to keep for later), or None."""
    undo = _undo(dict(plan))
    shown = _rows(plan["shots"])
    for note in reversed(undo["edits"]):
        if not _undoes(note, op, {r[0]: r[1] for r in shown}):
            continue
        rows, left = _put_back(shown, note["changes"])
        rows, late = _whole(rows, undo)
        if left:            # it was made before Start, End or a length moved
            rows, left = _put_back(rows, note["changes"])
        if not left:
            return note, rows, late
    return None


def _undoes(note, op, starts):
    """Whether op takes the edit in note back. starts: {id: start} of the
    list."""
    kind, same = op.get("op"), op.get("id") == note["id"]
    if note["op"] == "split":
        return kind == "merge" and same
    was = next((r for rows, _ in note["changes"] for r in rows
                if r[0] == note["id"]), None)
    if was is None:
        return False
    if note["id"] not in starts:    # merged, or grown together by the edit
        if kind == "set":           # too long for one shot: a continued one
            return op["fields"] == {"join": was[3]} \
                and starts.get(op.get("id")) == was[1]
        return kind == "split" and _int(op.get("frame"), -1) == was[1]
    if note["op"] == "move":
        return kind == "move" and same and _int(op.get("start"), -1) == was[1]
    return note["op"] == "join" and kind == "set" and same and \
        op["fields"].get("join") == was[3]


# ---------------------------------------------------------------------------
# problems
# ---------------------------------------------------------------------------

def problems(plan):
    """[{"shot": id or None, "text"}]: what is wrong or worth a look."""
    out = []

    def add(shot, text):
        out.append({"shot": shot, "text": text})

    shots = plan.get("shots") or []
    if not shots:
        add(None, "There is no shot list yet.")
        return out
    lim = limits(plan.get("settings"))
    s0, s1 = markers(plan)
    rows = layout(plan)
    if rows[0]["start"] != s0 or rows[-1]["end"] != s1:
        add(None, "The shot list does not cover the song from its Start to "
                  "its End.")
    cast = [c for c in plan.get("cast") or [] if c.get("role") == "performer"]
    if not cast and any(s.get("show_singer") for s in shots):
        add(None, "There is no performer picture, so H3 makes up a singer, "
                  "who may look different from shot to shot.")
    names = {n for c in cast for n in singers(c.get("who"))}
    words = all_words(plan)
    stem = (plan.get("stem") or {}).get("source") or "none"
    for i, (shot, row) in enumerate(zip(shots, rows)):
        sid = shot["id"]
        if i and row["start"] != rows[i - 1]["end"]:
            add(sid, "There is a gap or an overlap before this shot.")
        if len(shots) > 1 and row["kept"] < SHORT:
            add(sid, "This shot is shorter than one second.")
        if not row["last_in_run"]:
            if row["head"] + row["kept"] + lim["G"] != row["sampled"] or \
                    not lim["lo"] <= row["sampled"] <= lim["max_len"]:
                add(sid, "This shot's length does not fit the continuation "
                         "after it.")
        elif row["sampled"] > lim["max_len"]:
            add(sid, "This shot is longer than the longest clip.")
        pieces = _pieces(words, row["start"], row["end"], row["at"])
        if shot.get("sings") and not pieces:
            add(sid, "No words fall in this shot, so there is nothing to lip "
                     "sync.")
        if shot.get("sings") and not shot.get("show_singer"):
            add(sid, "This shot sings but does not show the singer.")
        gone = [who.strip() for who in re.split(r"[&/+]", str(
            shot.get("singer") or "")) if who.strip()
            and not names.intersection(singers(who))]
        if shot.get("show_singer") and len(cast) > 1 and gone:
            add(sid, "No performer in the cast is called %s."
                % " or ".join(gone))
        if shot.get("sound") == "vocals" and stem == "none":
            add(sid, "There is no vocal stem, so H3 hears the full mix.")
        if row["first"] and i:
            t = row["start"] / float(FPS)
            if any(w[0] + 0.05 < t < w[1] - 0.05 for w in words):
                add(sid, "The cut before this shot falls inside a word.")
        if row["clip"] == 5:
            add(sid, "This is a long run of continued shots; the picture may "
                     "drift.")
    return out


# ---------------------------------------------------------------------------
# edit
# ---------------------------------------------------------------------------

_SET = ("join", "sings", "show_singer", "singer", "sound", "section",
        "setting", "action", "camera", "prompt", "prompt_edited", "seed")
_ROLE = ("sings", "show_singer", "singer")
_IDEAS = ("action", "camera")
# what is kept as the user's own; build() and fill_ideas() work these out
_HAND = _ROLE + ("setting",) + _IDEAS
NOTES = ("hand", "heard", "ideas")      # kept in a shot, in no clip


def _part(shot):
    """The sort of shot, as far as its action and camera go."""
    part = "away" if not shot.get("show_singer") else \
        "sings" if shot.get("sings") else "quiet"
    return part + (" on" if shot.get("join") == "continue" else "")


def _recast(p, plan):
    """p, made from plan: a shot that is of another sort now needs another
    action and camera, so they are emptied. The ones it had are kept for when
    it changes back. What the user typed stays."""
    old = {s["id"]: s for s in list(_undo(dict(plan))["shots"].values())
           + [s for s in plan.get("shots") or [] if s.get("id")]}
    for shot in p["shots"]:
        was = old.get(shot["id"], shot)
        before, now = _part(was), _part(shot)
        if before == now:
            continue
        free = [k for k in _IDEAS if k not in (shot.get("hand") or [])]
        ideas = dict(shot.get("ideas") or {})
        ideas[before] = {k: was.get(k) or "" for k in free}
        shot["ideas"] = ideas
        shot.update({k: ideas.get(now, {}).get(k) or "" for k in free})
    return p


def _joined(before, shot):
    """Who is seen and heard in a shot that another is merged into."""
    return [bool(before.get("sings") or shot.get("sings")),
            bool(before.get("show_singer") or shot.get("show_singer")),
            before.get("singer") or shot.get("singer") or ""]


def _move(shots, i, frame, s1):
    """Moves the boundary before shot i, keeping both sides 24 frames."""
    if i == 0:
        raise ValueError("The first shot starts at the song's Start.")
    end = shots[i + 1]["start"] if i + 1 < len(shots) else s1
    low, high = shots[i - 1]["start"] + SHORT, end - SHORT
    if low > high:
        raise ValueError("These shots are too short to move the boundary.")
    frame = min(max(frame, low), high)
    shots[i - 1]["end"] = shots[i]["start"] = frame


def edit(plan, op):
    """A copy of the plan with one change to its shot list, normalized.
    op: {"op": "set", id, fields} | {"op": "split", id, frame} |
    {"op": "merge", id} | {"op": "move", id, start}. A split makes a cut. An
    edit that takes an earlier one back gives the shots of before it, as long
    as that part of the list was not changed since."""
    p = copy.deepcopy(plan)
    op = op if isinstance(op, dict) else {}
    shots = p.get("shots") or []
    i = next((k for k, s in enumerate(shots) if s["id"] == op.get("id")), None)
    if i is None:
        raise ValueError("That shot is not in the list any more.")
    shot, s1 = shots[i], markers(p)[1]
    kind = op.get("op")
    if kind == "set" and not isinstance(op.get("fields"), dict):
        raise ValueError("Nothing to set.")
    back, note = _taken_back(p, op), None
    if kind == "set":
        fields = op["fields"]
        for key in _SET:
            if key in fields:
                shot[key] = fields[key]
        hand = set(shot.get("hand") or []) | set(fields)
        # not the user's own any more: an emptied field, and who sings when
        # it is what build() decided
        auto = dict(zip(_ROLE, (list((shot.get("heard") or {}).values())
                                or [[]])[-1]))
        shot["hand"] = [k for k in _HAND if k in hand and (
            not (k in fields and k in auto and shot[k] == auto[k])
            if k in _ROLE else str(shot.get(k) or "").strip())]
        if "join" in fields and fields["join"] not in JOINS:
            raise ValueError("A shot joins with cut or continue.")
        if "sound" in fields and fields["sound"] not in SOUNDS:
            raise ValueError("Unknown sound choice.")
        if "prompt" in fields and "prompt_edited" not in fields:
            shot["prompt_edited"] = bool(str(fields["prompt"] or "").strip())
        if "start" in fields:
            _move(shots, i, _int(fields["start"], shot["start"]), s1)
        if "end" in fields and i + 1 < len(shots):
            _move(shots, i + 1, _int(fields["end"], shot["end"]), s1)
        if "join" in fields and not {"start", "end"} & set(fields):
            note = {"op": "join", "id": shot["id"]}
    elif back:
        pass
    elif kind == "split":
        frame = _int(op.get("frame"), -1)
        if not shot["start"] + SHORT <= frame <= shot["end"] - SHORT:
            raise ValueError("Split at least one second from either end of "
                             "the shot.")
        new = dict(shot, id=new_id(), start=frame, join="cut", prompt="",
                   prompt_edited=False)
        if shot["join"] == "continue":
            new.update({k: "" for k in _IDEAS
                        if k not in (shot.get("hand") or [])})
        shot["end"] = frame
        shots.insert(i + 1, new)
        note = {"op": "split", "id": new["id"]}
    elif kind == "merge":
        if i == 0:
            raise ValueError("The first shot has nothing before it.")
        before = shots[i - 1]
        before["end"] = shot["end"]
        note = {"op": "merge", "id": shot["id"], "into": before["id"],
                "role": [before.get(k) for k in _ROLE]}
        before.update(zip(_ROLE, _joined(before, shot)))
        del shots[i]
    elif kind == "move":
        _move(shots, i, _int(op.get("start"), shot["start"]), s1)
        note = {"op": "move", "id": shot["id"]}
    else:
        raise ValueError("Unknown edit: %s" % kind)
    if back:
        return _recast(_take_back(p, *back), plan)
    p = normalize(p)
    split = next((s for s in p["shots"] if note and note["op"] == "split"
                  and s["id"] == note["id"]), None)
    _same_places(p, plan)
    if split:                   # it may be a shot of before, made again
        note["id"] = split["id"]
    changes = _stretches(_rows(plan["shots"]), _rows(p["shots"]))
    undo = _undo(p)
    if note and changes:
        undo["edits"] = undo["edits"][1 - UNDO_MAX:] + [
            dict(note, changes=changes)]
    _recast(p, plan)
    _set_aside(p, plan)
    return p


def _take_back(plan, note, rows, late):
    """The plan with the list in rows: how it was before the edit in note."""
    p = _settle(plan, rows, late)
    p["undo"]["edits"].remove(note)
    _set_aside(p, plan)
    shots = dict(p["undo"]["shots"], **{s["id"]: s for s in p["shots"]})
    other = shots.get(note["id"]) or {}
    if note["op"] == "merge":           # who sings, if nobody changed it since
        shot = shots.get(note["into"]) or {}
        role = dict(zip(_ROLE, note["role"]))
        if [shot.get(k) for k in _ROLE] == _joined(role, other):
            shot.update(role)
    elif note["op"] == "split":         # merged: both parts' singing is in it
        k = next((k for k, r in enumerate(note["changes"][0][1])
                  if r[0] == note["id"]), 0)
        into = shots.get(note["changes"][0][1][k - 1][0]) if k else None
        if into:
            into.update(zip(_ROLE, _joined(into, other)))
    return p
