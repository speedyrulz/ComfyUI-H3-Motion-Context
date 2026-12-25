"""The music video's shot list and timing (mv_shots.py): the layout rules, a
randomised run over many plans checked against nexus_song's and
upscale_plan's own arithmetic, build and edit. Needs numpy. No torch, no
ComfyUI.

    python tests/_mv_shots_test.py
"""

import copy
import json
import os
import random
import sys
import types

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []

pkg = types.ModuleType("mvshots_pkg")
pkg.__path__ = [_PKG_DIR]
sys.modules["mvshots_pkg"] = pkg

from mvshots_pkg import frame_grid, nexus_song, upscale_plan   # noqa: E402
from mvshots_pkg import mv_shots as M                          # noqa: E402
from mvshots_pkg import nexus_registry as reg                  # noqa: E402

SEED = int(os.environ.get("MV_SEED", "20261225"))
ROUNDS = int(os.environ.get("MV_ROUNDS", "1200"))


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(kind, fn, *a, **k):
    try:
        fn(*a, **k)
    except kind as e:
        return str(e) or "raised"
    return ""


def settings(**kw):
    return dict({"context_length": 22, "geiru_drop": False, "min_frames": 124,
                 "max_frames": 192, "pace": "medium", "cutaways": True}, **kw)


def plan(seconds=60.0, start=0, end=None, shots=(), **kw):
    samples = int(round(seconds * 44100))
    total = samples * 24 // 44100
    return {"version": 1, "id": "song-abc123",
            "song": {"name": "a.wav", "rate": 44100, "samples": samples,
                     "duration": samples / 44100.0, "start": start,
                     "end": total if end is None else end},
            "stem": {"name": "", "source": "none"}, "analysis": None,
            "lyrics": {"language": "en", "words": [], "lines": []},
            "cast": [], "style": "", "settings": settings(**kw),
            "shots": [dict(s) for s in shots]}


def S(start, join="cut", sid=None, **kw):
    out = dict({"start": start, "join": join}, **kw)
    if sid:
        out["id"] = sid
    return out


def spans(p):
    return [(s["start"], s["end"], s["join"]) for s in p["shots"]]


# ---------------------------------------------------------------------------
# every rule a normalized plan keeps
# ---------------------------------------------------------------------------

def broken(p):
    """What a normalized plan gets wrong: [] when nothing."""
    out = []
    lim = M.limits(p["settings"])
    h, g = lim["H"], lim["G"]
    s0, s1 = M.markers(p)
    shots = p["shots"]
    rows = M.layout(p)
    if not shots:
        return ["no shots"]
    if shots[0]["start"] != s0 or shots[-1]["end"] != s1:
        out.append("markers %s..%s" % (shots[0]["start"], shots[-1]["end"]))
    if shots[0]["join"] != "cut":
        out.append("first is not a cut")
    if any(a["end"] != b["start"] for a, b in zip(shots, shots[1:])):
        out.append("gap or overlap")
    if len({s["id"] for s in shots}) != len(shots):
        out.append("repeated id")
    if sum(r["kept"] for r in rows) != s1 - s0:
        out.append("frames lost or repeated")
    for r in rows:
        where = "shot at %d: " % r["start"]
        if r["kept"] != r["end"] - r["start"]:
            out.append(where + "kept")
        if len(rows) > 1 and r["kept"] < M.SHORT:
            out.append(where + "short %d" % r["kept"])
        if r["sampled"] % 17 != 5 or r["sampled"] < lim["min_len"] \
                or r["sampled"] > lim["max_len"]:
            out.append(where + "sampled %d" % r["sampled"])
        if r["sampled"] <= 2 * (h + g):
            out.append(where + "too short for the joins")
        want = h if r["clip"] > 1 else min(12, r["start"])
        if r["head"] != want or r["at"] != r["start"] - r["head"] \
                or r["at"] < 0:
            out.append(where + "head %d" % r["head"])
        if r["last_in_run"]:
            if r["sampled"] != reg.snap_frames(max(
                    lim["min_len"], r["head"] + r["kept"] + g)):
                out.append(where + "last length")
        elif r["sampled"] != r["head"] + r["kept"] + g:
            out.append(where + "followed length %d" % r["sampled"])

    runs = []
    for r in rows:
        if r["first"]:
            runs.append([])
        runs[-1].append(r)
    for run in runs:
        if len({r["chain"] for r in run}) != 1 or \
                run[0]["chain"] != "MusicVideo/song-abc123/r_" + run[0]["id"] \
                or [r["clip"] for r in run] != list(range(1, len(run) + 1)):
            out.append("chain names")
        track = [{"clip": r["clip"], "frames": r["sampled"],
                  "hold": h if r["clip"] > 1 else 0,
                  "drop": g if r["clip"] > 1 else 0} for r in run]
        steps = [frame_grid.steps_for_frames(r["sampled"]) for r in run]
        for i, r in enumerate(run):
            off = nexus_song.offset(track, r["clip"], h if i else 0,
                                    g if i else 0)
            if off != r["at"] - run[0]["at"] or off % 17:
                out.append("offset of clip %d" % r["clip"])
            if not i:
                continue
            prev = run[i - 1]
            if r["at"] != prev["at"] + prev["sampled"] - h - g:
                out.append("at of clip %d" % r["clip"])
            # nexus_song.place refuses a clip after one that reached the end
            if prev["at"] + prev["sampled"] >= p["song"]["duration"] * 24:
                out.append("clip %d follows the end of the song" % r["clip"])
            start = upscale_plan.timeline_start(
                steps[:i], frame_grid.steps_for_frames(h), g // 17 * 5)
            if frame_grid.pixel_frames(start) != off:
                out.append("timeline_start of clip %d" % r["clip"])
        cut = upscale_plan.picture_spans([r["sampled"] for r in run], h, g)
        have = sum(e - s for s, e in cut) - run[0]["head"]
        if have < sum(r["kept"] for r in run):
            out.append("the joined run is too short")
    return out


def rand_settings(rng):
    return settings(
        context_length=rng.choice([5, 22, 39, 56]),
        geiru_drop=rng.random() < 0.5,
        min_frames=rng.choice([124, 124, 124, 22, 90, 141, 200]),
        max_frames=rng.choice([192, 192, 192, 124, 158, 362]),
        pace=rng.choice(["slow", "medium", "fast"]),
        cutaways=rng.random() < 0.7)


def rand_words(rng, seconds):
    words, lines, t = [], [], rng.uniform(0, 6)
    while t < seconds - 2:
        first = len(words)
        for _ in range(rng.randint(1, 30)):
            d = rng.uniform(0.15, 0.7)
            words.append({"w": rng.choice(["la", "love", "night", "go"]),
                          "start": t, "end": t + d})
            t += d + rng.choice([0.0, 0.05, 0.3])
        lines.append({"text": " ".join(w["w"] for w in words[first:]),
                      "start": words[first]["start"], "end": words[-1]["end"],
                      "singer": rng.choice(["", "Ann", "Bo"])})
        t += rng.uniform(0.0, 8.0)
    return words, lines


def rand_plan(rng):
    seconds = rng.choice([rng.uniform(1.0, 20.0), rng.uniform(20.0, 240.0)])
    total = int(seconds * 24)
    start = rng.choice([0, rng.randint(0, 30), rng.randint(0, total // 2)])
    end = rng.choice([None, total - rng.randint(0, 40)])
    p = plan(seconds, start=max(0, start), end=end)
    p["settings"] = rand_settings(rng)
    if rng.random() < 0.8:
        words, lines = rand_words(rng, seconds)
        p["lyrics"] = {"language": "en", "words": words, "lines": lines}
    if rng.random() < 0.8:
        beat = 60.0 / rng.uniform(60, 180)
        beats = [i * beat + 0.1 for i in range(int(seconds / beat))]
        marks = [0.0]
        while marks[-1] < seconds:
            marks.append(marks[-1] + rng.uniform(5, 40))
        p["analysis"] = {
            "beats": beats, "downbeats": beats[::4],
            "sections": [{"start": a, "end": b, "label": rng.choice(
                ["intro", "verse", "chorus", "A"])}
                for a, b in zip(marks, marks[1:])], "vocal": []}
    count = rng.choice([0, 1, 3, 10, 30, 60])
    p["shots"] = [S(rng.randint(-50, total + 50),
                    rng.choice(["cut", "continue", "continue"]))
                  for _ in range(count)]
    if not p["shots"]:
        p["shots"] = [S(0)]
    if rng.random() < 0.5:
        p["shots"].sort(key=lambda s: s["start"])
    return p


def rand_op(rng, p):
    shot = rng.choice(p["shots"])
    kind = rng.choice(["set", "set", "split", "merge", "move", "move"])
    op = {"op": kind, "id": shot["id"]}
    if kind == "set":
        op["fields"] = {"join": rng.choice(["cut", "continue"])} \
            if rng.random() < 0.7 else \
            {rng.choice(["start", "end"]): rng.randint(0, 6000)}
    elif kind == "split":
        op["frame"] = rng.randint(shot["start"], shot["end"])
    elif kind == "move":
        op["start"] = shot["start"] + rng.randint(-200, 200)
    return op


def cuts_moved(raw, p):
    """Cuts that were a second or more apart and did not stay."""
    s0, s1 = M.markers(raw)
    order = sorted(raw["shots"], key=lambda x: x["start"])
    cuts = [min(max(x["start"], s0), s1) for x in order[1:]
            if x["join"] == "cut"]
    marks = [s0] + cuts + [s1]
    if any(b - a < M.SHORT for a, b in zip(marks, marks[1:])):
        return []
    have = {x["start"] for x in p["shots"] if x["join"] == "cut"}
    return ["cut at %d moved" % c for c in cuts if c not in have]


def property_checks():
    rng = random.Random(SEED)
    bad, edits, refused, shots, joins = None, 0, 0, 0, 0
    for n in range(ROUNDS):
        raw = rand_plan(rng)
        before = copy.deepcopy(raw)
        p = M.normalize(raw)
        trace = ["normalize"]
        fault = broken(p) + cuts_moved(raw, p)
        if raw != before:
            fault.append("normalize changed its argument")
        if not fault and M.normalize(p) != p:
            fault.append("normalize is not idempotent")
        if not fault and n % 3 == 0:
            p = M.build(raw)
            trace = ["build"]
            fault = broken(p)
            if not fault and M.normalize(p) != p:
                fault.append("build's list is not normalized")
        for _ in range(8):
            if fault:
                break
            roll = rng.random()
            if roll < 0.1:          # the markers or the settings move
                q = copy.deepcopy(p)
                q["settings"] = rand_settings(rng)
                total = q["song"]["samples"] * 24 // 44100
                q["song"]["start"] = rng.randint(0, total // 3)
                q["song"]["end"] = total - rng.randint(0, total // 3)
                p = M.normalize(q)
                trace.append(("settings", q["settings"]))
            else:
                op = rand_op(rng, p)
                try:
                    p = M.edit(p, op)
                except ValueError:
                    refused += 1
                    continue
                trace.append(op)
            edits += 1
            fault = broken(p)
            if not fault and M.normalize(p) != p:
                fault.append("not idempotent after an edit")
        if fault:
            bad = (n, fault[:5], trace[-3:], json.dumps(raw)[:1500])
            break
        shots += len(p["shots"])
        joins += sum(s["join"] == "continue" for s in p["shots"])
    check("random plans keep every timing rule (seed %d)" % SEED, bad is None,
          bad)
    check("the random run covered edits, continuations and many shots",
          bad is not None or (edits > ROUNDS * 3 and joins > ROUNDS
                              and shots > ROUNDS * 5), (edits, joins, shots))


# ---------------------------------------------------------------------------
# chosen cases
# ---------------------------------------------------------------------------

def layout_checks():
    lim = M.limits(settings())
    check("default limits", lim == {"H": 22, "G": 0, "min_len": 124,
                                     "lo": 124, "max_len": 192}, lim)
    lim = M.limits(settings(context_length=56, geiru_drop=True,
                            min_frames=22, max_frames=22))
    check("tight limits still leave three lengths",
          lim["min_len"] == 158 and lim["max_len"] == lim["lo"] + 34
          and lim["lo"] >= 158, lim)
    got = [M.limits(settings(context_length=h, geiru_drop=True,
                             min_frames=5))["min_len"] for h in (5, 22, 39, 56)]
    check("the shortest clip holds twice the held sound, Geiru drop on",
          got == [56, 90, 124, 158], got)

    p = M.normalize(plan(60, shots=[S(0, sid="a"), S(100, sid="b"),
                                    S(240, "continue", "c"),
                                    S(360, sid="d")],
                         end=500, geiru_drop=True))
    rows = M.layout(p)
    a, b, c, d = rows
    check("a lone shot keeps end - start and samples a legal length",
          (a["at"], a["head"], a["kept"], a["sampled"]) == (0, 0, 100, 124), a)
    check("a shot followed by a continuation is exact",
          b["head"] == 12 and b["sampled"] == b["head"] + b["kept"] + 17
          and b["end"] != 240 and abs(b["end"] - 240) <= 8, b)
    check("the continuation starts where H3 will place it",
          c["at"] == b["at"] + b["sampled"] - 22 - 17
          and c["at"] == c["start"] - 22 and c["clip"] == 2
          and c["chain"] == b["chain"] == "MusicVideo/song-abc123/r_b", c)
    check("cuts stay where they are",
          (b["start"], d["start"]) == (100, 360), spans(p))
    check("cost adds up", M.cost(p) == {
        "shots": 4, "kept_frames": 500,
        "sampled_frames": sum(r["sampled"] for r in rows)}, M.cost(p))
    check("a legal plan has no timing problems",
          not [x for x in M.problems(p) if x["shot"]], M.problems(p))
    q = copy.deepcopy(p)
    q["shots"][1]["end"] += 1
    check("an illegal plan is reported, and layout leaves it alone",
          any("gap" in x["text"] or "fit" in x["text"]
              for x in M.problems(q)) and q["shots"][1]["end"] == p[
                  "shots"][1]["end"] + 1, M.problems(q))


def normalize_checks():
    p = M.normalize(plan(60, end=720, shots=[S(0, sid="a"), S(100), S(250),
                                             S(400), S(550)]))
    check("cuts with legal lengths are not moved",
          [s["start"] for s in p["shots"]] == [0, 100, 250, 400, 550], spans(p))
    p = M.normalize(plan(60, shots=[S(0, sid="a")], end=1000))
    lim = M.limits(p["settings"])
    check("a shot too long is split into continuations",
          len(p["shots"]) > 4 and p["shots"][0]["id"] == "a"
          and all(s["join"] == "continue" for s in p["shots"][1:])
          and not broken(p), spans(p))
    p = M.normalize(plan(60, end=600, shots=[
        S(0, sid="a"), S(150, sid="b"), S(160, sid="c"), S(400, sid="d")]))
    check("a shot under a second is merged into a neighbour",
          [s["id"] for s in p["shots"]][:2] == ["a", "c"]
          or len(p["shots"]) == 3, spans(p))
    p = M.normalize(plan(60, end=600, shots=[S(0, sid="a"), S(10, sid="b"),
                                             S(400, sid="c")]))
    check("a short first shot gives its time to the next",
          p["shots"][0]["id"] == "b" and p["shots"][0]["start"] == 0, spans(p))
    p = M.normalize(plan(60, end=140, shots=[S(0, sid="a"),
                                             S(100, "continue", "b")]))
    check("a continuation with no room left is merged away",
          spans(p) == [(0, 140, "cut")] and p["shots"][0]["id"] == "a",
          spans(p))
    p = M.normalize(plan(0.5, shots=[S(0), S(5)]))
    check("a song under a second is one shot",
          spans(p) == [(0, 12, "cut")], spans(p))
    p = M.normalize(plan(10, end=100000, start=-5, shots=[S(50)]))
    check("the markers are kept inside the file",
          (p["song"]["start"], p["song"]["end"]) == (0, 240)
          and spans(p)[0][0] == 0 and spans(p)[-1][1] == 240, p["song"])
    p = M.normalize(plan(10, shots=[S(0, sid="../x"), S(100, sid="../x"),
                                    S(150, sid="a-b")]))
    check("unsafe or repeated ids are replaced",
          len({s["id"] for s in p["shots"]}) == 3
          and all(s["id"].isalnum() for s in p["shots"]), p["shots"])
    check("an empty list stays empty",
          M.normalize(plan(10))["shots"] == []
          and M.problems(plan(10))[0]["shot"] is None)


def edit_checks():
    p = M.normalize(plan(60, end=600, shots=[
        S(0, sid="a"), S(150, sid="b"), S(300, sid="c"), S(450, sid="d")]))
    q = M.edit(p, {"op": "split", "id": "b", "frame": 220})
    check("split makes a cut at the frame",
          [s["start"] for s in q["shots"]] == [0, 150, 220, 300, 450]
          and q["shots"][2]["join"] == "cut", spans(q))
    check("split too near an end is refused",
          raises(ValueError, M.edit, p, {"op": "split", "id": "b",
                                         "frame": 155}) != "")
    q = M.edit(p, {"op": "merge", "id": "c"})
    check("merge gives the time to the shot before, continued when too long",
          q["shots"][1]["id"] == "b" and q["shots"][2]["join"] == "continue"
          and q["shots"][3]["id"] == "d" and q["shots"][3]["start"] == 450
          and "c" not in [s["id"] for s in q["shots"]] and not broken(q),
          spans(q))
    check("the first shot cannot be merged or moved",
          raises(ValueError, M.edit, p, {"op": "merge", "id": "a"})
          and raises(ValueError, M.edit, p, {"op": "move", "id": "a",
                                             "start": 50}))
    q = M.edit(p, {"op": "move", "id": "c", "start": 320})
    check("move shifts one boundary",
          [s["start"] for s in q["shots"]][:4] == [0, 150, 320, 450], spans(q))
    q = M.edit(p, {"op": "move", "id": "c", "start": 100000})
    check("a move stops a second short of the next boundary",
          next(x for x in q["shots"] if x["id"] == "c")["start"] == 450 - 24,
          spans(q))
    q = M.edit(p, {"op": "set", "id": "c", "fields": {"join": "continue"}})
    b, c = q["shots"][1], q["shots"][2]
    row = M.layout(q)[1]
    check("joining a shot moves the end before it onto the grid",
          c["join"] == "continue" and row["sampled"] ==
          row["head"] + row["kept"] + 0 and b["end"] == c["start"]
          and not broken(q), spans(q))
    q = M.edit(p, {"op": "set", "id": "b", "fields": {
        "prompt": "mine", "seed": 7, "sound": "mix"}})
    check("set writes the fields and marks an edited prompt",
          q["shots"][1]["prompt"] == "mine" and q["shots"][1]["prompt_edited"]
          and q["shots"][1]["seed"] == 7 and q["shots"][1]["sound"] == "mix"
          and p["shots"][1]["prompt"] == "")
    check("bad values and unknown ids are refused",
          raises(ValueError, M.edit, p, {"op": "set", "id": "b",
                                         "fields": {"join": "fade"}})
          and raises(ValueError, M.edit, p, {"op": "set", "id": "zz",
                                             "fields": {}})
          and raises(ValueError, M.edit, p, {"op": "explode", "id": "b"}))


def words_checks():
    p = plan(30, end=480, shots=[S(0, sid="a"), S(96, sid="b"),
                                 S(240, sid="c")])
    p["lyrics"]["words"] = [
        {"w": "one", "start": 1.0, "end": 1.4},
        {"w": "two", "start": 3.8, "end": 4.3},       # midpoint 4.05: shot b
        {"w": "three", "start": 4.5, "end": 5.0},
        {"w": "four", "start": 6.0, "end": 6.4},
        {"w": "far", "start": 25.0, "end": 25.5}]
    p["lyrics"]["lines"] = [
        {"text": "one two three", "start": 1.0, "end": 5.0, "singer": "Ann"},
        {"text": "four", "start": 6.0, "end": 6.4, "singer": "Bo"},
        {"text": "far", "start": 25.0, "end": 25.5, "singer": ""}]
    p = M.normalize(p)
    a, b = (M.shot_words(p, s) for s in p["shots"][:2])
    check("a word goes to the shot holding its midpoint",
          [x["text"] for x in a] == ["one"]
          and [x["text"] for x in b] == ["two three", "four"], (a, b))
    check("at is measured from the first sampled frame",
          abs(b[0]["at"] - (3.8 - (96 - 12) / 24.0)) < 0.002
          and abs(a[0]["at"] - 1.0) < 0.002 and b[1]["singer"] == "Bo", b)
    p["lyrics"]["words"] = []
    check("lines without word times are spread over the line",
          [x["text"] for x in M.shot_words(p, p["shots"][0])] != []
          and "four" in " ".join(x["text"] for x in M.shot_words(
              p, p["shots"][1])))


def build_checks():
    p = plan(90)
    words, lines, t = [], [], 8.0
    for _ in range(20):
        first = len(words)
        for i in range(6):
            words.append({"w": "la", "start": t, "end": t + 0.3})
            t += 0.4
        lines.append({"text": "la " * 6, "start": words[first]["start"],
                      "end": words[-1]["end"], "singer": ""})
        t += 1.2
    p["lyrics"] = {"language": "en", "words": words, "lines": lines}
    p["analysis"] = {"beats": [i * 0.5 for i in range(180)],
                     "downbeats": [i * 2.0 for i in range(45)],
                     "sections": [{"start": 0, "end": 8, "label": "intro"},
                                  {"start": 8, "end": 40, "label": "verse"},
                                  {"start": 40, "end": 90, "label": "chorus"}],
                     "vocal": []}
    b = M.build(p)
    shots = b["shots"]
    check("build makes a legal list", not broken(b), broken(b))
    # a note from the list before, which would cut one of these shots
    old = copy.deepcopy(p)
    old["settings"].update(min_frames=39, pace="slow")
    old = M.build(old)
    left = max(old["shots"], key=lambda s: s["end"] - s["start"])
    row = [left["id"], left["start"], left["end"], left["join"]]
    half = (row[1] + row[2]) // 2
    old["undo"] = {"late": [], "edits": [], "shots": {
        "y": dict(left, id="y", start=half, join="cut")},
        "time": [[[[row[0], row[1], half, row[3]],
                   ["y", half, row[2], "cut"]], [row]]]}
    cut = len(M.retime(old)["shots"]) > len(old["shots"])
    q = M.build(old)
    check("the same start and end after a build change nothing",
          cut and rows(q) == rows(old) == rows(M.retime(q)), (cut, rows(q)))
    lengths = [(s["end"] - s["start"]) / 24.0 for s in shots]
    check("medium pace averages about five seconds",
          3.5 < sum(lengths) / len(lengths) < 6.5, lengths)
    check("a section start gets a cut",
          {192, 960} <= {s["start"] for s in shots if s["join"] == "cut"},
          spans(b))
    check("shots carry their section and a seed",
          shots[0]["section"] == "intro" and shots[-1]["section"] == "chorus"
          and len({s["seed"] for s in shots}) == len(shots))
    inside = [s["start"] / 24.0 for s in shots
              if s["join"] == "cut" and any(
                  w["start"] + 0.05 < s["start"] / 24.0 < w["end"] - 0.05
                  for w in words)]
    check("no cut falls inside a word", not inside, inside)
    have = [bool(M.shot_words(b, s)) for s in shots]
    away = [i for i, s in enumerate(shots) if have[i] and not s["show_singer"]]
    check("some sung shots are cutaways, never two in a row",
          away and all(j - i > 1 for i, j in zip(away, away[1:]))
          and all(not shots[i]["sings"] and shots[i]["join"] == "cut"
                  for i in away), away)
    check("other sung shots sing on screen",
          all(s["sings"] and s["show_singer"] for i, s in enumerate(shots)
              if have[i] and i not in away))
    off = M.build(dict(p, settings=settings(cutaways=False)))
    check("without cutaways every sung shot shows the singer",
          all(s["sings"] for s in off["shots"] if M.shot_words(off, s)))
    quiet = M.build(dict(p, lyrics={"words": [], "lines": []}))
    heads = [s["show_singer"] for s in quiet["shots"] if s["join"] == "cut"]
    check("instrumental shots alternate the singer",
          heads[:4] == [True, False, True, False]
          and not any(s["sings"] for s in quiet["shots"]), heads)
    pace = {k: len(M.build(dict(p, settings=settings(pace=k)))["shots"])
            for k in ("slow", "medium", "fast")}
    check("pace changes the number of shots",
          pace["slow"] < pace["medium"] < pace["fast"], pace)

    # a phrase longer than any clip
    long = plan(30, end=480)
    long["lyrics"]["words"] = [{"w": "oh", "start": i * 0.5,
                                "end": i * 0.5 + 0.4} for i in range(2, 36)]
    long["lyrics"]["lines"] = [{"text": "oh " * 34, "start": 1.0,
                                "end": 17.9, "singer": ""}]
    got = M.build(long)
    check("a long phrase continues instead of cutting",
          any(s["join"] == "continue" for s in got["shots"])
          and not broken(got), spans(got))

    b["shots"][2].update(setting="mine", prompt="kept", prompt_edited=True,
                         sound="mix")
    again = M.build(b)
    check("a rebuild keeps the ids and the user's text of unchanged shots",
          [s["id"] for s in again["shots"]] == [s["id"] for s in b["shots"]]
          and again["shots"][2]["prompt"] == "kept"
          and again["shots"][2]["sound"] == "mix")
    own = b["shots"][0]
    turned = M.edit(b, {"op": "set", "id": own["id"], "fields": {
        "sings": not own["sings"], "singer": "Ann"}})
    kept = M.build(turned)["shots"][0]
    check("a rebuild keeps who sings where the user set it",
          kept["id"] == own["id"] and kept["sings"] is (not own["sings"])
          and kept["singer"] == "Ann"
          and kept["show_singer"] == own["show_singer"], kept)
    fast = M.build(dict(b, settings=settings(pace="fast")))
    old = {s["id"]: (s["start"], s["end"], s["join"]) for s in b["shots"]}
    check("an id is only kept with the same start, end and join",
          all(old[s["id"]] == (s["start"], s["end"], s["join"])
              for s in fast["shots"] if s["id"] in old))


def rows(p):
    return [(s["id"], s["start"], s["end"], s["join"]) for s in p["shots"]]


def undo_checks():
    """What is put back gives the same shots, with their ids."""
    first = M.normalize(plan(60, min_frames=39, max_frames=158, shots=[
        S(0, sid="a"), S(141, "continue", sid="b"), S(300, sid="c"),
        S(420, sid="d"), S(560, "continue", sid="e"), S(700, sid="f"),
        S(1000, sid="g"), S(1300, sid="h")]))

    def there_and_back(where, key, value):
        p = copy.deepcopy(first)
        old, p[where][key] = p[where][key], value
        p = M.retime(p)
        mid = rows(p)
        p[where][key] = old
        return mid != rows(first) and rows(M.retime(p)) == rows(first)
    for where, key, value in (("song", "end", 288), ("song", "start", 240),
                              ("settings", "max_frames", 56),
                              ("settings", "min_frames", 124)):
        check("%s to %d and back gives the same shots" % (key, value),
              there_and_back(where, key, value))
    p = copy.deepcopy(first)
    for end in (1200, 900, 300, 1440):
        p["song"]["end"] = end
        p = M.retime(p)
    check("so does going there in steps", rows(p) == rows(first), rows(p))
    p["song"]["end"] = 900
    p = M.edit(M.retime(p), {"op": "move", "id": "c", "start": 320})
    p["song"]["end"] = 1440
    p = M.retime(p)
    check("an edit made in between stays, the rest comes back",
          rows(p) == rows(M.edit(first, {"op": "move", "id": "c",
                                         "start": 320})), rows(p))

    def edits(*ops):
        p = first
        for op in ops:
            p = M.edit(p, op)
        return p
    for sid in ("c", "d", "f"):
        fields = [{"op": "set", "id": sid, "fields": {"join": j}}
                  for j in ("continue", "cut")]
        check("continue and back to cut puts the cut back: %s" % sid,
              rows(edits(fields[0])) != rows(first)
              and rows(edits(*fields)) == rows(first), rows(edits(*fields)))
    at = {r[0]: r[1] for r in rows(first)}
    check("moving a continued run's cut there and back",
          rows(edits({"op": "move", "id": "d", "start": 400},
                     {"op": "move", "id": "d", "start": at["d"]}))
          == rows(first))
    check("merge, then split at the same frame",
          rows(edits({"op": "merge", "id": "c"},
                     {"op": "split", "id": "b", "frame": 300}))
          == rows(first))
    p = M.edit(first, {"op": "split", "id": "f", "frame": 800})
    p = M.edit(p, {"op": "merge", "id": next(
        s["id"] for s in p["shots"] if s["start"] == 800)})
    check("split, then merge", rows(p) == rows(first)
          and not p["undo"]["edits"], rows(p))
    for n in range(60):
        p = M.edit(p, {"op": "move", "id": "g", "start": 1001 + n})
    check("only the last edits are remembered",
          len(p["undo"]["edits"]) == M.UNDO_MAX, len(p["undo"]["edits"]))
    json.dumps(p, allow_nan=False)
    p = M.normalize(plan(60, min_frames=39, max_frames=320, shots=[
        S(0, sid="a"), S(300, sid="b")]))
    p["settings"]["max_frames"] = 192
    p = M.retime(p)
    part = p["shots"][1]["id"]
    p = M.edit(p, {"op": "set", "id": "a", "fields": {
        "show_singer": False, "action": "rain on glass"}})
    p["song"]["end"] = 1416
    p = M.retime(p)
    got = next(s for s in p["shots"] if s["id"] == part)
    check("a continued shot does not take what was typed on its first shot",
          p["shots"][0].get("hand") and not got.get("hand"), got)


def random_undo():
    """Random changes, taken back in turn, give the first list again."""
    bad, done, count = [], 0, max(200, ROUNDS // 3)
    for n in range(count):
        rng = random.Random("%d undo %d" % (SEED, n))
        p = M.normalize(rand_plan(rng))
        p["settings"].update(min_frames=39, max_frames=rng.choice([158, 192]))
        p = M.normalize(p)
        first, back = rows(p), []
        for _ in range(rng.randint(1, 3)):
            shot = rng.choice(p["shots"])
            kind = rng.choice(["time", "length", "join", "move"])
            if kind == "time":
                old = {k: p["song"][k] for k in ("start", "end")}
                p["song"]["end"] = max(old["start"] + 48, rng.randint(
                    old["start"], old["end"]))
                back.append((kind, old))
                p = M.retime(p)
            elif kind == "length":
                back.append((kind, dict(p["settings"])))
                p["settings"]["max_frames"] = rng.choice([90, 124, 260])
                p = M.retime(p)
            elif shot["id"] != p["shots"][0]["id"]:
                sid = shot["id"]
                if kind == "join":
                    ops = [{"op": "set", "id": sid, "fields": {"join": j}}
                           for j in ("cut" if shot["join"] == "continue"
                                     else "continue", shot["join"])]
                else:
                    ops = [{"op": "move", "id": sid, "start": at} for at in (
                        shot["start"] + rng.randint(-40, 40), shot["start"])]
                try:
                    new = M.edit(p, ops[0])
                except ValueError:      # no room to move
                    continue
                if any(s["id"] == sid for s in new["shots"]):
                    p = new
                    back.append(("edit", ops[1]))
            if broken(p):
                bad.append((n, broken(p)[:3]))
        done += rows(p) != first
        for kind, old in reversed(back):
            if kind == "edit":
                p = M.edit(p, old)
            else:
                p["song" if kind == "time" else "settings"].update(old)
                p = M.retime(p)
        if rows(p) != first:
            bad.append((n, [b[0] for b in back]))
    check("random changes that are taken back give the same shots "
          "(%d of %d changed the list)" % (done, count),
          not bad and done > count // 2, (len(bad), bad[:5]))


def role_checks():
    """Who sings in a finished shot changes only with its own words."""
    p = plan(90)
    lines = [(8.0 + 4 * i, 11.0 + 4 * i) for i in range(18)]
    p["lyrics"]["words"] = [
        {"w": "la%d" % i, "start": a + k * 0.6, "end": a + k * 0.6 + 0.5}
        for i, (a, b) in enumerate(lines) for k in range(5)]
    p["lyrics"]["lines"] = [
        {"text": " ".join("la%d" % i for _ in range(5)), "start": a, "end": b,
         "singer": "Ann"} for i, (a, b) in enumerate(lines)]
    p["analysis"] = {"beats": [i * 0.5 for i in range(180)],
                     "downbeats": [i * 2.0 for i in range(45)],
                     "sections": [], "vocal": []}
    b = M.build(p)

    def roles(q):
        return {s["id"]: (s["sings"], s["show_singer"], s["singer"])
                for s in q["shots"]}
    less = copy.deepcopy(b)             # the first two lines are not sung
    less["lyrics"]["words"] = less["lyrics"]["words"][10:]
    less["lyrics"]["lines"] = less["lyrics"]["lines"][2:]
    same = {s["id"] for s in b["shots"] if s["start"] >= 16 * 24}
    old, new = roles(b), roles(M.build(less))
    check("words changed elsewhere leave a shot's singing alone",
          len(same & set(new)) > 8 and any(not old[i][1] for i in same)
          and all(new[i] == old[i] for i in same if i in new),
          [(i, old[i], new[i]) for i in same if i in new
           and new[i] != old[i]])
    off = M.build(dict(b, settings=settings(cutaways=False)))
    check("turning cutaways off still takes effect",
          all(s["show_singer"] for s in off["shots"]
              if M.shot_words(off, s)))
    on = M.build(dict(off, settings=settings()))
    check("and on again gives the same cutaways", roles(on) == old)
    bare = copy.deepcopy(b)
    for s in bare["shots"]:
        del s["heard"]
    check("a list from before this gets the same roles",
          roles(M.build(bare)) == old)

    fast = copy.deepcopy(b)
    fast["settings"]["pace"] = "fast"
    fast = M.build(fast)
    gone = set(old) - {s["id"] for s in fast["shots"]}
    fast["settings"]["pace"] = "medium"
    back = M.build(fast)
    check("another pace and back finds the shots that had left the list",
          gone and rows(back) == rows(b) and roles(back) == old,
          (len(gone), rows(back)))

    shot = next(s for s in b["shots"] if s["sings"])
    put = {"action": "The singer sings.", "camera": "Static."}
    shot.update(put)

    def with_(q, **fields):
        return M.edit(q, {"op": "set", "id": shot["id"], "fields": fields})

    def of(q):
        return next(s for s in q["shots"] if s["id"] == shot["id"])
    away = with_(b, show_singer=False)
    check("a shot that loses its singer loses their action and camera",
          (of(away)["action"], of(away)["camera"]) == ("", ""), of(away))
    check("and gets them back with the singer",
          {k: of(with_(away, show_singer=True))[k] for k in put} == put)
    typed = with_(b, action="She waves.")
    got = of(with_(typed, show_singer=False))
    check("what the user typed stays",
          (got["action"], got["camera"]) == ("She waves.", "")
          and got["hand"] == ["show_singer", "action"], got)
    kept = of(M.build(typed))
    check("also when the list is made again",
          kept["action"] == "She waves." and kept["hand"] == ["action"], kept)
    check("an emptied field is not the user's any more",
          of(with_(typed, action=""))["hand"] == [])
    less["settings"]["cutaways"] = False
    less["shots"] = [dict(s, action="old", camera="old")
                     for s in less["shots"]]
    now = M.build(less)
    turned = [s for s in now["shots"] if s["id"] in old
              and old[s["id"]][:2] != (s["sings"], s["show_singer"])]
    check("a rebuild that changes who is seen empties action and camera too",
          turned and all(not s["action"] and not s["camera"]
                         for s in turned)
          and any(s["action"] == "old" for s in now["shots"]), turned)


def script_checks():
    """Scripts without spaces between the words stay without them."""
    for name, two in (("Thai", "\u0e09\u0e31\u0e19 \u0e23\u0e31\u0e01"),
                      ("Lao", "\u0e82\u0ec9\u0ead\u0e8d \u0eae\u0eb1\u0e81"),
                      ("Khmer", "\u1781\u17d2\u1789\u17bb\u17c6 "
                                "\u179f\u17d2\u179a"),
                      ("Myanmar", "\u1004\u102b \u1001\u103b\u1005\u103a"),
                      ("Japanese", "\u541b \u306e")):
        check("%s words are joined without a space" % name,
              M._join_words(two.split()) == two.replace(" ", ""))
    check("other words keep it, also beside those",
          M._join_words(["let", "it", "\u0e09\u0e31\u0e19"])
          == "let it \u0e09\u0e31\u0e19")


def name_checks():
    p = M.normalize(plan(10, shots=[S(0, sid="a", show_singer=True)]))
    p["cast"] = [{"role": "performer", "who": w} for w in ("Ann", "Bo")]

    def said(singer):
        p["shots"][0]["singer"] = singer
        return [x["text"] for x in M.problems(p) if "called" in x["text"]]
    check("a duet of known singers is no problem", not said("Ann & Bo"))
    check("only the unknown one is named", said("Ann & Cy")
          == ["No performer in the cast is called Cy."], said("Ann & Cy"))


def main():
    layout_checks()
    normalize_checks()
    edit_checks()
    words_checks()
    build_checks()
    undo_checks()
    role_checks()
    script_checks()
    name_checks()
    property_checks()
    random_undo()
    print("\n%s" % ("ALL PASSED" if not FAILS else "FAILED: %d" % len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
