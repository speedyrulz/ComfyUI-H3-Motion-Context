"""Music video projects on disk (mv_project.py): ids and paths, create, save
with revisions and approval, progress, listing and delete. Needs numpy and
PyAV. No torch, no ComfyUI.

    python tests/_mv_project_test.py
"""

import copy
import hashlib
import json
import os
import sys
import tempfile
import threading
import types
import wave

import numpy as np

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []
RATE = 44100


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


ROOT = tempfile.mkdtemp(prefix="mvproj_")
INPUT = os.path.join(ROOT, "input")
os.makedirs(INPUT)

pkg = types.ModuleType("mvproj_pkg")
pkg.__path__ = [_PKG_DIR]
sys.modules["mvproj_pkg"] = pkg
fp = types.ModuleType("folder_paths")
fp.get_input_directory = lambda: INPUT
fp.get_user_directory = lambda: os.path.join(ROOT, "user")
sys.modules["folder_paths"] = fp

from mvproj_pkg import mv_project as P      # noqa: E402
from mvproj_pkg import mv_shots as M        # noqa: E402


def write_song(name, seconds):
    n = int(seconds * RATE)
    tone = (np.sin(np.arange(n) * 0.05) * 8000).astype("<i2")
    with wave.open(os.path.join(INPUT, name), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(np.repeat(tone, 2).tobytes())


def main():
    write_song("My Song \u00e9!.wav", 10.02)
    with open(os.path.join(ROOT, "secret.wav"), "wb") as f:
        f.write(b"x")

    check("the folder is beside Nexus's",
          P.user_dir() == os.path.join(ROOT, "user", "h3_motion_context",
                                       "nexus")
          and P.root() == os.path.join(ROOT, "user", "h3_motion_context",
                                       "music_video"), P.root())
    check("an empty listing before the first project", P.listing() == [])
    check("a song outside the input folder is refused",
          raises(ValueError, P.create, "../secret.wav")
          and raises(ValueError, P.create, "nope.wav"))

    plan = P.create("My Song \u00e9!.wav")
    pid = plan["id"]
    check("the id is a slug and six hex digits",
          P.ID_RE.fullmatch(pid) and pid.startswith("my_song_e-"), pid)
    song = plan["song"]
    with open(os.path.join(INPUT, song["name"]), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    check("the song is measured",
          song["rate"] == RATE and song["samples"] == int(10.02 * RATE)
          and (song["start"], song["end"]) == (0, 240)
          and song["hash"] == sha, song)
    check("a new plan", plan["revision"] == 1 and plan["approved"] is None
          and plan["shots"] == [] and plan["stem"]["source"] == "none"
          and plan["settings"]["pace"] == "medium"
          and plan["settings"]["lr_refine"] is True
          and plan["settings"]["gpu_models"] == {}
          and M.markers(plan) == (0, 240))
    check("load returns it", P.load(pid) == plan)
    long = P.create("My Song \u00e9!.wav", "\u6b4c " * 80)
    check("a name with no ascii still gives an id",
          P.ID_RE.fullmatch(long["id"]) and long["id"].startswith("song-")
          and len(long["name"]) <= 120, long["id"])

    bad = ["..", "../x-abcdef", "x-abcdef/..", "X-abcdef", "x-abcde",
           "x-abcdef\n", "", None, 5, "a" * 40 + "-abcdef",
           "x\\y-abcdef"]
    check("bad ids are refused everywhere",
          all(raises(ValueError, f, i) for i in bad for f in
              (P.load, P.load_progress, P.delete, P.project_dir)))
    check("bad shot ids are refused",
          raises(ValueError, P.save_made, pid, "../x", {})
          and raises(ValueError, P.save_made, pid, "", {}))
    check("a project that is gone says so",
          raises(FileNotFoundError, P.load, "nothing-000000")
          and raises(FileNotFoundError, P.save_made, "nothing-000000", "s1",
                     {}))

    # revisions and approval
    edited = copy.deepcopy(plan)
    edited["shots"] = M.normalize(dict(plan, shots=[
        {"id": "a", "start": 0}, {"id": "b", "start": 100}]))["shots"]
    edited["approved"] = 99
    saved = P.save(edited, 1)
    check("a save bumps the revision and ignores the caller's approval",
          saved["revision"] == 2 and saved["approved"] is None
          and P.load(pid) == saved, saved["revision"])
    check("a save from an old revision is refused",
          raises(P.Conflict, P.save, edited, 1)
          and issubclass(P.Conflict, ValueError)
          and P.load(pid)["revision"] == 2)
    check("approving an old revision is refused",
          raises(P.Conflict, P.set_approved, pid, 1))
    ok = P.set_approved(pid, 2)
    check("approval marks the revision without bumping it",
          ok["approved"] == 2 and ok["revision"] == 2
          and P.load(pid)["approved"] == 2)

    q = P.load(pid)
    q["settings"]["steps"] = 30
    q["settings"]["seed"] = 5
    q["settings"]["gpu_models"] = {"0": {"model_file": "q4.safetensors"}}
    q["name"] = "Other"
    s = P.save(q, 2)
    check("a save that changes nothing rendered carries the approval over",
          s["revision"] == 3 and s["approved"] == 3, s["approved"])

    changes = [("shots", lambda p: p["shots"][0].update(prompt="x")),
               ("lyrics", lambda p: p["lyrics"].update(text="la")),
               ("cast", lambda p: p["cast"].append(
                   {"name": "a.png", "role": "performer"})),
               ("style", lambda p: p.update(style="noir")),
               ("pace", lambda p: p["settings"].update(pace="fast")),
               ("song end", lambda p: p["song"].update(end=200)),
               ("min frames", lambda p: p["settings"].update(min_frames=141)),
               ("how the voice is found",
                lambda p: p["stem"].update(source="separated")),
               ("the vocals file", lambda p: p["stem"].update(name="v.wav"))]
    for name, change in changes:
        q = P.load(pid)
        q = P.set_approved(pid, q["revision"])
        change(q)
        s = P.save(q, q["revision"])
        check("changing %s clears the approval" % name,
              s["approved"] is None, s["approved"])
    q = P.load(pid)
    s = P.save(q, q["revision"])
    check("an unapproved plan stays unapproved", s["approved"] is None)
    q = P.set_approved(pid, s["revision"])
    q["stem"].update(chosen=True, samples=5, rate=6, was={"name": "x"})
    q["shots"][0].update(heard={"k": [1]}, hand=["sings"], ideas={})
    q["undo"] = {"edits": []}
    s = P.save(q, q["revision"])
    check("notes that are in no clip leave the approval",
          s["approved"] == s["revision"], s["approved"])

    # progress
    check("no progress yet", P.load_progress(pid) == {
        "shots": {}, "failed": {}, "away": {}, "last_error": None,
        "running": None})
    q = P.load(pid)
    q["settings"]["width"] = 640
    s = P.save(q, q["revision"])
    check("settings are free before a shot is made",
          s["settings"]["width"] == 640)
    P.save_made(pid, "a", {"clip": 1, "take": 2})
    P.set_running(pid, {"prompt_id": "p", "shot": "a", "n": 1, "of": 2})
    P.set_error(pid, {"shot": "b", "text": "out of memory"})
    got = P.load_progress(pid)
    check("progress keeps the made clip, the run and the error",
          got["shots"]["a"]["take"] == 2 and got["running"]["n"] == 1
          and got["last_error"]["shot"] == "b", got)
    P.set_running(pid)
    P.set_error(pid)
    got = P.load_progress(pid)
    check("they can be cleared", got["running"] is None
          and got["last_error"] is None and "a" in got["shots"])

    # the shots that failed
    def failed():
        return {k: v["kind"] for k, v in P.load_progress(pid)[
            "failed"].items()}
    a, b = [x["id"] for x in P.load(pid)["shots"]][:2]
    P.set_failed(pid, a, "render", "no memory left")
    P.set_failed(pid, b, "upscale", "x")
    P.set_running(pid)
    check("a failed shot is kept with its reason", P.load_progress(pid)[
        "failed"] == {a: {"kind": "render", "text": "no memory left"},
                      b: {"kind": "upscale", "text": "x"}}, failed())
    P.set_failed(pid, a, "upscale", "y")
    check("a failed upscale does not hide that the render failed",
          failed() == {a: "render", b: "upscale"}, failed())
    P.clear_failed(pid, "upscale", [a, b])
    check("a job forgets only what its own kind left", failed()
          == {a: "render"}, failed())
    P.set_failed(pid, b, "render", "x"), P.set_failed(pid, "gone", "render",
                                                      "x")
    P.clear_failed(pid, "render", [b])
    check("only of its own shots, and of shots that are not in the list",
          failed() == {a: "render"}, failed())
    P.save_made(pid, a, {"clip": 1, "take": 3})
    check("a shot that is made has not failed any more", failed() == {},
          failed())
    # the shots the workers have
    for worker, jid in (("0", "j1"), ("1", "j2")):
        P.set_away(pid, worker, {"shot": a, "job": jid})
    P.set_running(pid)
    P.set_away(pid, "0", None, "j0")
    check("a worker's shot is noted until that very job is over",
          P.load_progress(pid)["away"] == {"0": {"shot": a, "job": "j1"},
                                           "1": {"shot": a, "job": "j2"}})
    P.set_away(pid, "0", None, "j1")
    P.set_away(pid, "2", None, "j1")
    check("then it is gone", list(P.load_progress(pid)["away"]) == ["1"])
    same = {"shot": b, "kind": "render", "key": "k"}
    P.set_away(pid, "2", dict(same, job="j3"))
    P.set_away(pid, "3", dict(same, job="j4", kind="upscale"))
    P.set_away(pid, "4", dict(same, job="j5", key=None))
    before = {k: n.get("key") for k, n in P.load_progress(pid)[
        "away"].items()}
    P.set_away(pid, "0", dict(same, job="j6"))
    now = {k: n.get("key") for k, n in P.load_progress(pid)["away"].items()}
    check("the worker that was given a shot last is the one that has it",
          before == {"1": None, "2": "k", "3": "k", "4": None}
          and now == dict(before, **{"2": None, "0": "k"}), (before, now))
    path = os.path.join(P.project_dir(pid), P.PROGRESS_FILE)
    with open(path) as f:
        raw = json.load(f)
    old = {k: v for k, v in raw.items() if k != "away"}
    for text, data in (("no such notes", old),
                       ("notes that cannot be read", dict(raw, away=[1]))):
        with open(path, "w") as f:
            json.dump(data, f)
        check("a project with %s opens" % text,
              P.load_progress(pid) == dict(raw, away={}))
    with open(path, "w") as f:
        json.dump(dict(raw, failed=["a"]), f)
    check("a list of failures that cannot be read is none",
          failed() == {} and "a" in P.load_progress(pid)["shots"])
    for key, value in (("width", 864), ("height", 640), ("context_length", 39),
                       ("geiru_drop", True)):
        q = P.load(pid)
        q["settings"][key] = value
        said = raises(ValueError, P.save, q, q["revision"])
        check("%s is locked once a shot is made" % key,
              "new project copy" in said, said)
    q = P.load(pid)
    q["settings"].update(width="640", height=480, context_length=23,
                         geiru_drop=0, steps=8)
    check("the same values written another way are not a change",
          raises(ValueError, P.save, q, q["revision"]) == "")

    out = os.path.join(ROOT, "output")
    folder = os.path.join(out, "Nexus", "MusicVideo", pid, "r_a")
    os.makedirs(folder)
    fp.get_output_directory = lambda: out
    from mvproj_pkg import nexus_view as view
    note = {"chain": "MusicVideo/%s/r_a" % pid, "clip": 1, "take": 1}
    P.save_made(pid, "a", note)
    files = [os.path.join(folder, "clip_00001.safetensors"),
             view.clip_video(note["chain"], 1)]
    for path in files:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").close()

    def resize(width):
        q = P.load(pid)
        q["settings"]["width"] = width
        return raises(ValueError, P.save, q, q["revision"])
    check("a clip on disk locks the size", "cannot change" in resize(864))
    fp.get_output_directory = lambda: os.path.join(ROOT, "unplugged")
    check("so does one on a drive that is not there",
          "cannot change" in resize(864))
    fp.get_output_directory = lambda: out
    os.remove(files[1])
    check("the size is free again once the video is deleted",
          resize(864) == "" and P.load(pid)["settings"]["width"] == 864)
    P.save_made(pid, "b", {"clip": 1})
    check("a note without a place still locks it",
          "cannot change" in resize(640))
    P.save_made(pid, "b", None)
    check("and the size can be put back", resize(640) == "")

    threads = [threading.Thread(target=P.save_made,
                                args=(pid, "s%d" % i, {"take": i}))
               for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("jobs writing at once lose nothing",
          len(P.load_progress(pid)["shots"]) == 17)
    P.save_made(pid, "a", None)
    check("None forgets a made clip",
          "a" not in P.load_progress(pid)["shots"])

    base = P.load(pid)
    results = []

    def one(i):
        p = copy.deepcopy(base)
        p["style"] = "s%d" % i
        try:
            P.save(p, base["revision"])
            results.append(True)
        except P.Conflict:
            results.append(False)
    threads = [threading.Thread(target=one, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("only one of many saves from one revision wins",
          sorted(results) == [False] * 7 + [True], results)
    check("no temp files are left",
          sorted(os.listdir(P.project_dir(pid))) ==
          ["progress.json", "project.json"],
          os.listdir(P.project_dir(pid)))

    with open(os.path.join(P.project_dir(long["id"]), "progress.json"),
              "w") as f:
        f.write("{broken")
    check("damaged progress reads as none",
          P.load_progress(long["id"])["shots"] == {})
    os.makedirs(os.path.join(P.root(), "junk"))
    os.makedirs(os.path.join(P.root(), "half-abcdef"))
    rows = P.listing()
    check("the listing skips what is not a project",
          sorted(r["id"] for r in rows) == sorted([pid, long["id"]])
          and next(r for r in rows if r["id"] == pid)["made"] == 16, rows)

    a = P.file_hash(os.path.join(ROOT, "secret.wav"))
    with open(os.path.join(ROOT, "secret.wav"), "wb") as f:
        f.write(b"yy")
    check("a changed file is hashed again",
          a != P.file_hash(os.path.join(ROOT, "secret.wav")))

    P.delete(pid)
    check("delete removes the project and nothing else",
          not os.path.exists(P.project_dir(pid))
          and os.path.isdir(P.project_dir(long["id"]))
          and os.path.isfile(os.path.join(INPUT, song["name"])))
    check("deleting twice says it is gone",
          raises(FileNotFoundError, P.delete, pid))

    print("\n%s" % ("ALL PASSED" if not FAILS else "FAILED: %d" % len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
