"""The H3 Music Video node and its routes (mv_node.py, routes_mv.py).

python tests/_mv_node_test.py

The other Music Video modules (project, shots, prompts, audio, vocals,
lyrics, models, render, movie), ComfyUI and the LLM are stubbed, so this
checks only what the node and the routes themselves do: which job calls
what, the vocals file, events, errors, Stop, and the HTTP answers. The song
is a real WAV read with the pack's own decoder; the routes run on a real
aiohttp server on this PC only. No GPU, no model files.
"""

import asyncio
import copy
import json
import os
import shutil
import sys
import tempfile
import types
import wave as wavfile

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = tempfile.mkdtemp(prefix="mv_node_test_")
INPUT = os.path.join(WORK, "input")
OUTPUT = os.path.join(WORK, "output")
os.makedirs(INPUT)
os.makedirs(OUTPUT)

FAILED = []
CALLS = []
EVENTS = []


def check(name, ok, detail=""):
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name,
                        "" if ok else "  [%s]" % detail))
    if not ok:
        FAILED.append(name)


def of(kind):
    return [c for c in CALLS if c[0] == kind]


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class Interrupt(BaseException):
    pass


STOP = {"now": False}


def _throw():
    if STOP["now"]:
        raise Interrupt()


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    if "." in name:
        parent, leaf = name.rsplit(".", 1)
        setattr(sys.modules[parent], leaf, m)
    return m


module("folder_paths", get_input_directory=lambda: INPUT,
       get_output_directory=lambda: OUTPUT,
       get_temp_directory=lambda: os.path.join(WORK, "temp"), base_path=WORK)
module("comfy")
module("comfy.model_management", InterruptProcessingException=Interrupt,
       throw_exception_if_processing_interrupted=_throw,
       get_torch_device=lambda: "cpu",
       unload_all_models=lambda: CALLS.append(("unload",)),
       soft_empty_cache=lambda: None)

pkg = module("mvnode_pkg")
pkg.__path__ = [_PKG_DIR]

module("mvnode_pkg.story_node",
       let_writing_finish=lambda: CALLS.append(("let_writing_finish",)))
module("mvnode_pkg.nexus_llm", stop=lambda: CALLS.append(("llm_stop",)))


class Conflict(ValueError):
    pass


class Project:
    """mv_project as the spec describes it, in memory."""

    def __init__(self):
        self.plans, self.progress = {}, {}

    def add(self, pid, **kw):
        plan = {"version": 1, "id": pid, "name": "Test", "revision": 1,
                "approved": None, "song": {}, "stem": {}, "analysis": None,
                "lyrics": {"language": "en", "text": "", "words": [],
                           "lines": []},
                "cast": [], "style": "", "settings": {}, "shots": []}
        plan.update(kw)
        self.plans[pid] = plan
        self.progress[pid] = {"shots": {}, "last_error": None,
                              "running": None}
        return plan

    def load(self, pid):
        if pid not in self.plans:
            raise FileNotFoundError("No such project: %s" % pid)
        return copy.deepcopy(self.plans[pid])

    def load_progress(self, pid):
        return copy.deepcopy(self.progress[pid])

    def save(self, plan, based_on):
        if self.plans[plan["id"]]["revision"] != based_on:
            raise Conflict("changed elsewhere")
        old = self.plans[plan["id"]]
        if self.progress[plan["id"]]["shots"] and \
                plan["settings"].get("width") != old["settings"].get("width"):
            raise ValueError("Width cannot change once a shot is made.")
        plan = copy.deepcopy(plan)
        plan["revision"] = based_on + 1
        self.plans[plan["id"]] = plan
        CALLS.append(("save", plan["id"], based_on))

    def set_error(self, pid, value):
        self.progress[pid]["last_error"] = value

    def set_running(self, pid, value):
        self.progress[pid]["running"] = value
        CALLS.append(("set_running", value))

    def set_approved(self, pid, revision):
        self.plans[pid]["approved"] = revision

    def create(self, song, name=""):
        self.add("new-abc123", name=name, song={"name": song, "duration": 4.0})
        return self.load("new-abc123")

    def listing(self):
        return [{"id": k, "name": v["name"]} for k, v in self.plans.items()]

    def delete(self, pid):
        del self.plans[pid]

    def file_hash(self, path):
        import hashlib
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()


def _setting(settings, key):
    value = (settings or {}).get(key)
    return int(value) if key in ("width", "height") and value else value


P = Project()
module("mvnode_pkg.mv_project", Conflict=Conflict, LOCKED=(
    "width", "height", "context_length", "geiru_drop"), _setting=_setting,
    fixed=lambda progress: bool(progress.get("shots")), **{
    n: getattr(P, n) for n in (
        "load", "load_progress", "save", "set_error", "set_running",
        "set_approved", "create", "listing", "delete", "file_hash")})


def _separate(wave, rate, device, report, check):
    CALLS.append(("separate", wave.shape[1], rate, device))
    report(0.5, "half way")
    check()
    return wave[:, :-7] * 0.5          # short on purpose: the node pads it


VOCAL = [[0.2, 1.0]]


def _analyse(mix, rate, stem, words):
    CALLS.append(("analyse", stem is not None, len(words)))
    return {"tempo": 120.0, "beats": [0.5], "downbeats": [0.5],
            "sections": [], "vocal": list(VOCAL)}


def _vocal_spans(mix, rate, stem=None, words=None):
    CALLS.append(("vocal_spans", stem is not None))
    return list(VOCAL)


def _words(text):
    return [{"w": w, "start": i * 0.5, "end": i * 0.5 + 0.4, "score": 1.0}
            for i, w in enumerate(text.split())]


def _transcribe(stem, rate, language, spans, device, report, check):
    CALLS.append(("transcribe", language, spans))
    return _words("la di da")


def _apply_text(text, words, spans, duration, before=""):
    CALLS.append(("apply_text", text, len(words), duration))
    return _words(text), [{"text": text, "start": 0, "end": 1, "singer": ""}]


def _build(plan):
    CALLS.append(("build",))
    plan = copy.deepcopy(plan)
    plan["shots"] = [{"id": "s1", "setting": "", "action": "", "camera": ""},
                     {"id": "s2", "setting": "kept", "action": "",
                      "camera": ""}]
    return plan


def _edit(plan, op):
    CALLS.append(("edit", op))
    return copy.deepcopy(plan)


def _retime(plan):
    CALLS.append(("retime",))
    return plan


def _fill(plan, llm=None, seed=1, only=None, report=None, check=None):
    CALLS.append(("fill_ideas", llm, only))
    return plan


def _write_all(plan, only=None):
    CALLS.append(("write_all", only))
    return plan


module("mvnode_pkg.mv_audio", analyse=_analyse, vocal_spans=_vocal_spans,
       shift_downbeat=lambda a, by: dict(a, shifted=by))
module("mvnode_pkg.mv_vocals", separate=_separate)
module("mvnode_pkg.mv_lyrics", transcribe=_transcribe, apply_text=_apply_text,
       lines_from_words=lambda w: [{"text": " ".join(x["w"] for x in w)}],
       to_text=lambda lines: "\n".join(l["text"] for l in lines))
module("mvnode_pkg.mv_shots", build=_build, edit=_edit, retime=_retime,
       layout=lambda p: [{"id": "s1"}], problems=lambda p: [],
       cost=lambda p: {"shots": 2, "kept_frames": 96, "sampled_frames": 248})
module("mvnode_pkg.mv_prompts", fill_ideas=_fill, write_all=_write_all,
       check=lambda plan, shot: ["Sung words missing from the prompt."])

HAVE = {"vocals": True, "lyrics": True}


def _path(key):
    if not HAVE[key]:
        raise FileNotFoundError("Press Download")
    return WORK


MODELS = {k: {"label": k.title(), "licence": "MIT",
              "files": [{"size": 10}, {"size": 32}]} for k in HAVE}


def _download(key, report):
    CALLS.append(("download", key))
    report(0.25, "a quarter")


module("mvnode_pkg.mv_models", MODELS=MODELS, path=_path,
       status=lambda: {k: {"ready": v} for k, v in HAVE.items()},
       download=_download, cancel=lambda: CALLS.append(("cancel",)))

RENDER = {"raise": None, "result": {"rendered": 2}}


def _render(pid, shots, revision, graph, send, ctx):
    CALLS.append(("render", pid, shots, revision, graph, ctx))
    send(stage="sample", state="done", shot="s1", n=1, of=2)
    if RENDER["raise"]:
        raise RENDER["raise"]
    return RENDER["result"]


COST = {"shots": 0}
module("mvnode_pkg.mv_render", render=_render,
       recut=lambda old, new, progress: COST["shots"],
       upscale=lambda pid, graph, uid, send, ctx=None, shots=None,
       revision=None: CALLS.append(("upscale", pid, uid, ctx["request_id"],
                                    shots, revision)) or {"clips": 2},
       status=lambda plan, progress: {"s1": "done", "s2": "missing"})
module("mvnode_pkg.mv_movie", build=lambda pid, up, send: CALLS.append(
    ("movie", pid, up)) or {"path": "C:/secret/x.mp4", "filename": "x.mp4"},
       upscales=lambda plan, progress: {"s1": "mark"})

import mvnode_pkg.mv_node as N               # noqa: E402

N.send = lambda io_id, payload: EVENTS.append(dict(payload, io_id=io_id))


def make_wav(name, seconds, rate=44100, channels=2):
    import numpy as np
    t = np.arange(int(seconds * rate)) / rate
    pcm = (np.sin(2 * np.pi * 220 * t) * 12000).astype("<i2")
    with wavfile.open(os.path.join(INPUT, name), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(np.repeat(pcm, channels).tobytes())
    return int(seconds * rate)


def ui(job, project="p-000001", io_id="io1"):
    return json.dumps({"version": 1, "io_id": io_id, "project": project,
                       "job": job})


def run(kind, project="p-000001", **job):
    CALLS.clear()
    EVENTS.clear()
    job = dict(job, kind=kind, project=project, request_id="r1")
    N.MiniMaxH3MusicVideo().run(ui(job, project), prompt={"9": {}},
                                unique_id="9")


def final():
    got = [e for e in EVENTS if e.get("final")]
    return got[-1] if got else {}


def raises(work, kind=Exception):
    try:
        work()
    except kind as e:
        return e
    return None


# ---------------------------------------------------------------------------
# the node
# ---------------------------------------------------------------------------

def node_checks():
    node = N.MiniMaxH3MusicVideo
    kinds = node.INPUT_TYPES()
    check("one optional text input named music_video_ui",
          list(kinds["optional"]) == ["music_video_ui"] and not kinds["required"])
    check("an output node with no outputs",
          node.OUTPUT_NODE and node.RETURN_TYPES == ())
    check("bad panel JSON is a clear error",
          "could not be read" in str(raises(lambda: N.parse_ui("{"), ValueError)))

    CALLS.clear()
    EVENTS.clear()
    node().run(ui(None))
    node().run("{}")
    check("a run without a job does nothing, the LLM included",
          not CALLS and EVENTS[0]["stage"] == "idle"
          and not any(e.get("final") for e in EVENTS), (CALLS, EVENTS))
    check("an unknown job is refused",
          raises(lambda: run("format_disk"), ValueError) is not None)

    samples = make_wav("song.wav", 4.0)
    digest = "ab" * 32
    P.add("p-000001", song={"name": "song.wav", "hash": digest,
                            "duration": 4.0},
          stem={"name": "", "source": "none", "samples": 0, "rate": 0})
    stem_path = os.path.join(INPUT, "h3_music_video", digest[:16] + "_vocals.wav")

    run("analyse")
    check("a heavy job waits for a story and stops the LLM first",
          CALLS[:2] == [("let_writing_finish",), ("llm_stop",)], CALLS[:3])
    check("a new project separates the vocals on the CPU given",
          of("separate") == [("separate", samples, 44100, "cpu")], of("separate"))
    with wavfile.open(stem_path, "rb") as f:
        frames, rate = f.getnframes(), f.getframerate()
    check("the stem WAV has exactly the song's sample count",
          frames == samples and rate == 44100, (frames, samples))
    plan = P.plans["p-000001"]
    check("the stem is recorded in the plan",
          plan["stem"] == {"name": "h3_music_video/%s_vocals.wav" % digest[:16],
                           "source": "separated", "samples": samples,
                           "rate": 44100}, plan["stem"])
    check("lyrics are written down with the singing found first",
          of("transcribe") == [("transcribe", "en", [[0.2, 1.0]])]
          and len(of("vocal_spans")) == 1
          and plan["lyrics"]["text"] == "la di da",
          [of("transcribe"), plan["lyrics"]])
    check("the beats and sections are looked for once, with the words",
          [c[2] for c in of("analyse")] == [3], of("analyse"))
    check("then shots, ideas and prompts, saved from the revision it loaded",
          [c[0] for c in CALLS if c[0] in ("build", "fill_ideas", "write_all",
                                           "save")]
          == ["build", "fill_ideas", "write_all", "save"]
          and of("save")[0][2] == 1, CALLS)
    check("events carry project, request and kind; the last one is final",
          all(e["io_id"] == "io1" and e["project"] == "p-000001"
              and e["request_id"] == "r1" and e["kind"] == "analyse"
              for e in EVENTS) and final()["state"] == "done"
          and final()["result"]["shots"] == 2
          and [round(e["fraction"], 3) for e in EVENTS
               if e.get("note") == "half way"] == [0.2], EVENTS)

    with open(stem_path, "rb") as f:
        before = f.read()
    run("analyse")
    with open(stem_path, "rb") as f:
        same = f.read() == before
    check("a second analyse reuses the stem and the lyrics",
          not of("separate") and not of("transcribe") and same)

    P.plans["p-000001"]["lyrics"] = {"language": "en", "text": "my own words",
                                     "words": [], "lines": []}
    run("analyse")
    check("typed lyrics get the times of the words that were heard",
          len(of("transcribe")) == 1
          and of("apply_text")[0][1] == "my own words"
          and of("apply_text")[0][2] > 0,
          (of("transcribe"), of("apply_text")))

    # a project somebody else made: the song's hash is part of a file name
    real = P.file_hash(os.path.join(INPUT, "song.wav"))
    for k, bad in enumerate(("../../custom/x", "..\\..\\x", "AB" * 32, 7)):
        P.add("p-00002%d" % k, song={"name": "song.wav", "hash": bad,
                                     "duration": 4.0},
              stem={"name": "", "source": "none"})
        run("analyse", project="p-00002%d" % k)
        check("a hash that is none names no file (%r)" % (bad,),
              P.plans["p-00002%d" % k]["stem"]["name"]
              == "h3_music_video/%s_vocals.wav" % real[:16]
              and not os.path.exists(os.path.join(
                  os.path.dirname(INPUT), "custom")),
              P.plans["p-00002%d" % k]["stem"])

    HAVE["lyrics"] = False
    P.plans["p-000001"]["lyrics"] = {"language": "en", "text": "my own words",
                                     "words": [], "lines": []}
    run("analyse")
    check("without the lyrics model typed lyrics are placed, and it says so",
          not of("transcribe")
          and of("apply_text")[0][1:] == ("my own words", 0, 4.0)
          and "estimated" in final()["result"]["notes"][0], final())
    P.plans["p-000001"]["lyrics"] = {"language": "en", "text": "", "words": [],
                                     "lines": []}
    run("analyse")
    check("a missing lyrics model is a note, not an error",
          not of("transcribe") and final()["state"] == "done"
          and "not downloaded" in final()["result"]["notes"][0], final())
    HAVE["lyrics"] = True

    P.plans["p-000001"]["stem"] = {"name": "", "source": "none", "chosen": True}
    run("analyse")
    check("'use the full mix' separates nothing",
          not of("separate") and of("analyse")[-1][1] is False
          and P.plans["p-000001"]["stem"]["source"] == "none"
          and P.plans["p-000001"]["stem"]["samples"] == samples)

    lyrics = P.plans["p-000001"]["lyrics"]
    P.plans["p-000001"]["lyrics"] = {"language": "en", "text": "", "words": [],
                                     "lines": []}
    run("analyse")
    check("the full mix does not say where the singing is, so the "
          "transcriber finds it itself",
          of("transcribe") == [("transcribe", "en", None)], of("transcribe"))
    P.plans["p-000001"]["stem"] = {"name": "", "source": "separated"}
    for ready in (True, False):
        P.plans["p-000001"]["lyrics"] = {"language": "en", "text": "",
                                         "words": [], "lines": []}
        HAVE["lyrics"], VOCAL[:] = ready, []
        run("analyse")
        check("a song nobody sings in is not transcribed (model there: %s)"
              % ready, not of("transcribe") and final()["state"] == "done"
              and not final()["result"]["notes"], [CALLS, final()])
    HAVE["lyrics"], VOCAL[:] = True, [[0.2, 1.0]]
    P.plans["p-000001"]["lyrics"] = lyrics

    make_wav("mine.wav", 4.2, rate=48000, channels=1)
    P.plans["p-000001"]["stem"] = {"name": "mine.wav", "source": "file"}
    run("analyse")
    stem = P.plans["p-000001"]["stem"]
    with wavfile.open(os.path.join(INPUT, *stem["name"].split("/")), "rb") as f:
        frames, rate = f.getnframes(), f.getframerate()
    check("your own vocals file is matched to the song sample for sample",
          stem["source"] == "file" and frames == samples and rate == 44100
          and "_file_" in stem["name"], (stem, frames, rate))
    run("analyse")
    check("and that copy is used again", P.plans["p-000001"]["stem"] == stem)

    make_wav("other.wav", 9.0)
    P.plans["p-000001"]["stem"] = {"name": "other.wav", "source": "file"}
    revision = P.plans["p-000001"]["revision"]
    e = raises(lambda: run("analyse"), ValueError)
    check("a vocals file of another length is refused, and saved as the error",
          e is not None and "same recording" in str(e)
          and final()["state"] == "error"
          and "same recording" in P.progress["p-000001"]["last_error"]["text"]
          and P.plans["p-000001"]["revision"] == revision
          and P.progress["p-000001"]["running"] is None, (e, final()))

    P.plans["p-000001"]["stem"] = {"name": "", "source": "none", "chosen": True}
    run("plan")
    check("plan rebuilds the shot list", of("build") and of("save")
          and P.progress["p-000001"]["last_error"] is None)
    run("write", shots=["s2"])
    check("write re-rolls only the shots asked for",
          of("fill_ideas")[0][2] == ["s2"] and of("write_all")[0][1] == ["s2"],
          CALLS)

    run("render", shots=["s1"], revision=7)
    got = of("render")[0]
    check("render passes the shots, revision, graph and panel",
          got[1:5] == ("p-000001", ["s1"], 7, {"9": {}})
          and got[5] == {"io_id": "io1", "unique_id": "9", "prompt_id": None,
                         "request_id": "r1", "gpus": None},
          json.dumps(got[1:], default=str))
    check("a shot's own events pass through, only ours is final",
          any(e.get("shot") == "s1" and not e.get("final") for e in EVENTS)
          and len([e for e in EVENTS if e.get("final")]) == 1
          and final()["result"] == {"rendered": 2})
    run("render", shots=["s1"], revision=7, gpus="this")
    check("and which GPUs to use", of("render")[0][5]["gpus"] == "this")

    import mvnode_pkg.mv_worker as W
    real, W.run = W.run, lambda job, graph, uid: CALLS.append(
        ("worker", job["id"], graph, uid))
    before = json.dumps([P.plans, P.progress], default=str)
    run("worker", project="p-000001", id="j1")
    W.run = real
    check("a shot for another ComfyUI touches no project here, and says "
          "nothing to a panel", of("worker") == [("worker", "j1", {"9": {}},
                                                 "9")]
          and EVENTS == []
          and before == json.dumps([P.plans, P.progress], default=str),
          json.dumps(CALLS, default=str))
    RENDER["result"] = {"error": "Shot 2 failed"}
    run("render", shots="changed", revision=7)
    check("an error the render reports shows as an error",
          final()["state"] == "error" and final()["error"] == "Shot 2 failed")
    RENDER["result"] = {"rendered": 2}
    check("an unknown choice of shots is refused",
          raises(lambda: run("render", shots="some"), ValueError) is not None)

    def fail():
        RENDER["raise"] = RuntimeError("shot 1 broke")
        run("render", revision=1)
    check("a render error is raised, sent and saved",
          raises(fail, RuntimeError) is not None
          and final()["error"] == "shot 1 broke"
          and P.progress["p-000001"]["last_error"]["text"] == "shot 1 broke"
          and P.progress["p-000001"]["running"] is None)
    RENDER["raise"] = MemoryError()
    check("an error without words is sent and saved by its kind",
          raises(lambda: run("render", revision=1), MemoryError) is not None
          and final()["state"] == "error" and final()["error"]
          == P.progress["p-000001"]["last_error"]["text"] == "MemoryError",
          final())
    RENDER["raise"] = Interrupt()
    check("Stop is raised again, and not saved as an error",
          raises(lambda: run("render", revision=1), Interrupt) is not None
          and final()["state"] == "stopped"
          and P.progress["p-000001"]["last_error"] is None, final())
    RENDER["raise"] = None

    run("upscale")
    check("upscale gets the graph node and the panel, and does every shot",
          of("upscale") == [("upscale", "p-000001", "9", "r1", "all", None)],
          of("upscale"))
    run("upscale", shots=["s1"], revision=3)
    check("or the shots it is given",
          of("upscale")[-1][-2:] == (["s1"], 3), of("upscale"))
    run("upscale", shots=[], revision=3)
    check("an empty list is not every shot",
          of("upscale")[-1][-2] == [], of("upscale"))
    run("movie", upscaled=True)
    check("movie: the server's own path is not sent to the browser",
          of("movie") == [("movie", "p-000001", True)]
          and final()["result"] == {"filename": "x.mp4"}
          and not of("llm_stop"), final())
    run("download", project="", model="lyrics")
    check("download needs no project and reports its progress",
          of("download") == [("download", "lyrics")]
          and any(e.get("fraction") == 0.25 for e in EVENTS)
          and not of("llm_stop"))
    check("an unknown model is refused",
          raises(lambda: run("download", model="../x"), ValueError) is not None
          and not of("download"))
    STOP["now"] = True
    check("Stop during a download cancels it",
          raises(lambda: run("download", model="lyrics"), Interrupt) is not None
          and of("cancel"))
    STOP["now"] = False
    check("a deleted project stops the job before the LLM is touched",
          raises(lambda: run("render", project="gone-000000"),
                 FileNotFoundError) is not None and not of("llm_stop"))


# ---------------------------------------------------------------------------
# the routes
# ---------------------------------------------------------------------------

class Queue:
    def __init__(self):
        self.running, self.pending = [], []

    def get_current_queue(self):
        return self.running, self.pending


def item(pid, kind, prompt_id="q1"):
    return (0, prompt_id, {"4": {
        "class_type": "MiniMaxH3MusicVideo",
        "inputs": {"music_video_ui": ui({"kind": kind, "project": pid,
                                         "request_id": "r9"}, pid)}}}, {}, [])


def lock_checks():
    """Size and overlap are fixed from the first shot on, also while that
    shot is still being made."""
    import mvnode_pkg.routes_mv as R
    fits = {"id": "p-000001", "patch": {"settings": {"steps": 7}}}
    size = {"id": "p-000001", "patch": {"settings": {"width": 1280}}}
    P.plans["p-000001"].setdefault("settings", {})["width"] = 864
    R._still_fits("save", fits)
    R._still_fits("save", {"id": "p-000001", "patch": {
        "settings": {"width": 864}}})
    check("the same size written another way is no change",
          raises(lambda: R._still_fits("save", {"id": "p-000001", "patch": {
              "settings": {"width": "864"}}})) is None)
    check("the size cannot change while the first shot is rendered",
          isinstance(raises(lambda: R._still_fits("save", size), R.Busy),
                     R.Busy))


def stem_checks():
    """Another choice of voice and back: the vocals that were ready before
    are used again."""
    import mvnode_pkg.routes_mv as R
    ready = {"name": "song.wav", "source": "separated", "samples": 9,
             "rate": 5}
    away = R._stem({"stem": ready}, {"source": "none"})
    back = R._stem({"stem": away}, {"source": "separated"})
    check("the voice chosen before comes back as it was",
          away["samples"] == 0 and away["was"] == ready
          and back == dict(ready, chosen=True), [away, back])
    own = R._stem({"stem": away}, {"source": "file", "name": "mine.wav"})
    back = R._stem({"stem": own}, {"source": "separated"})
    check("also over another choice in between",
          own["samples"] == 0 and back == dict(ready, chosen=True),
          [own, back])
    gone = R._stem({"stem": dict(away, was=dict(ready, name="gone.wav"))},
                   {"source": "separated"})
    check("a file that is gone has to be made again", gone["samples"] == 0
          and gone["name"] == "", gone)


def gpu_model_checks():
    """What a worker uses instead of the project's models."""
    import mvnode_pkg.routes_mv as R

    def put(value, **old):
        return R.apply_patch({"settings": old}, {"settings": {
            "gpu_models": value}})["settings"]
    fine = {"w-1": {"model_file": "sub/q4.gguf", "clip_file": "te.gguf"},
            "0": {"clip_file": "te.gguf"}}
    check("the models of single workers are kept as they are",
          put(fine) == {"gpu_models": fine}, put(fine))
    got = put({"a": {"model_file": " q4.gguf ", "vae_file": "v", "x": 1},
               "b": {"model_file": "", "clip_file": None}, "c": {}}, steps=8)
    check("what is not known or empty is dropped",
          got == {"gpu_models": {"a": {"model_file": "q4.gguf"}},
                  "steps": 8}, got)
    check("they can all be taken back", put({}, gpu_models=fine)
          == {"gpu_models": {}})
    check("another setting leaves them alone", R.apply_patch(
        {"settings": {"gpu_models": fine}}, {"settings": {"steps": 9}})[
            "settings"] == {"gpu_models": fine, "steps": 9})
    for bad in ([], "x", None, {"a": "q4.gguf"}, {"a": ["q4.gguf"]},
                {"a": {"model_file": 5}}, {"a": {"model_file": ["x"]}},
                {"a": {"model_file": "x" * 401}}, {"a": {"clip_file": "x\n"}},
                {"": {}}, {" ": {}}, {"x" * 201: {}}, {"a\x00": {}},
                {str(k): {"clip_file": "x"} for k in range(65)}):
        check("refused: %s" % repr(bad)[:50], "wrong shape" in str(
            raises(lambda: put(bad), ValueError)))


async def route_checks():
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import mvnode_pkg.routes_mv as R

    routes = web.RouteTableDef()
    queue = Queue()
    server = types.SimpleNamespace(routes=routes, prompt_queue=queue)
    module("server", PromptServer=types.SimpleNamespace(instance=server))
    R.register_mv_routes()
    R.register_mv_routes()
    paths = sorted("%s %s" % (r.method, r.path.rsplit("/", 1)[1]) for r in routes)
    check("routes registered once", paths == sorted([
        "GET projects", "GET project", "GET models", "POST create",
        "POST delete", "POST drop", "POST save", "POST edit", "POST rebuild",
        "POST downbeat", "POST approve", "GET gpus",
        # for the Music Video of another ComfyUI
        "GET hello", "GET models", "POST check", "POST have", "POST blob",
        "GET job",
        "GET file", "POST drop", "POST forget"]), paths)

    app = web.Application()
    app.add_routes(routes)
    client = TestClient(TestServer(app))
    await client.start_server()
    base = R.PREFIX
    same = {"Sec-Fetch-Site": "same-origin"}

    async def post(path, data, headers=same):
        r = await client.post(base + "/" + path, json=data, headers=headers)
        return r.status, await r.json()

    async def get(path):
        r = await client.get(base + "/" + path)
        return r.status, await r.json()

    try:
        P.add("v-111111", song={"name": "song.wav", "duration": 4.0, "start": 0,
                                "end": 96},
              settings={"width": 864, "steps": 20})
        status, got = await post("save", {"id": "v-111111", "revision": 1,
                                          "patch": {"style": "neon"}},
                                 {"Sec-Fetch-Site": "cross-site"})
        import mvnode_pkg.mv_preview as V
        V.begin("v-111111", "s1", 4)
        ask = {"id": "v-111111", "shot": "s1", "attempt": 4, "how": "skip"}
        far, _ = await post("drop", ask, {"Sec-Fetch-Site": "cross-site"})
        late, said = await post("drop", dict(ask, attempt=3))
        free = V.asked("v-111111", "s1")
        good, _ = await post("drop", ask)
        check("a shot is given up by its own number only",
              (far, late, free, good, V.asked("v-111111", "s1"))
              == (403, 400, None, 200, "skip")
              and "not being rendered" in said["error"],
              (far, late, free, good, said))
        V.end("v-111111", "s1")
        check("a change from another site is refused",
              status == 403 and P.plans["v-111111"]["style"] == "")

        status, got = await get("project?id=v-111111")
        check("the project view has plan, models and no active job",
              status == 200 and got["plan"]["revision"] == 1
              and got["active"] is None and got["status"] == {}
              and got["models"][0] == {"id": "vocals", "label": "Vocals",
                                       "licence": "MIT", "size": 42,
                                       "ready": True}, got)
        status, got = await get("project?id=../../etc")
        check("an id with a path in it is refused", status == 400, got)
        status, got = await get("project?id=nope-000000")
        check("a missing project is 404", status == 404, got)

        status, got = await post("save", {"id": "v-111111", "revision": 1,
                                          "patch": {"style": "neon"}})
        check("save returns the new project view",
              status == 200 and got["plan"]["style"] == "neon"
              and got["plan"]["revision"] == 2, got)
        status, got = await post("save", {"id": "v-111111", "revision": 1,
                                          "patch": {"style": "old"}})
        check("a change from an old revision is 409, nothing overwritten",
              status == 409 and got.get("conflict")
              and P.plans["v-111111"]["style"] == "neon", (status, got))

        for patch, why in (
                ({"evil": 1}, "an unknown part"),
                ({"settings": {"exe": "x"}}, "an unknown setting"),
                ({"cast": [{"name": "../secret.png"}]},
                 "a cast picture outside the input folder"),
                ({"stem": {"source": "file", "name": "../../x.wav"}},
                 "a vocals file outside the input folder"),
                ({"lyrics": {"text": "a", "language": "english"}},
                 "a language that is not a code"),
                ({"song": {"start": 50, "end": 55}}, "a song under a second")):
            status, got = await post("save", {"id": "v-111111", "revision": 2,
                                              "patch": patch})
            check("save refuses %s" % why, status == 400 and got.get("error")
                  and P.plans["v-111111"]["revision"] == 2, (status, got))

        status, got = await post("save", {
            "id": "v-111111", "revision": 2,
            "patch": {"settings": {"steps": 8}, "lyrics": {"text": "hi there"},
                      "cast": [{"name": "song.wav", "role": "boss",
                                "who": "Ann"}],
                      "stem": {"source": "none"}}})
        plan = P.plans["v-111111"]
        check("settings merge, lyrics are placed, cast and stem cleaned",
              status == 200 and plan["settings"] == {"width": 864, "steps": 8}
              and [w["w"] for w in plan["lyrics"]["words"]] == ["hi", "there"]
              and plan["cast"][0]["role"] == "performer"
              and plan["stem"] == {"name": "", "source": "none", "chosen": True,
                                   "samples": 0, "rate": 0}, (got, plan))

        P.plans["v-111111"].update(shots=[{"id": "s1"}],
                                   analysis={"vocal": []})
        P.progress["v-111111"]["shots"] = {"s1": {}}
        status, got = await post("save", {
            "id": "v-111111", "revision": 3,
            "patch": {"settings": {"width": 1280}}})
        check("a setting the project refuses comes back as the message",
              status == 400 and "cannot change" in got["error"], got)
        CALLS.clear()
        status, got = await post("save", {
            "id": "v-111111", "revision": 3,
            "patch": {"song": {"start": 24, "end": 9999},
                      "settings": {"width": 864}}})
        check("new song markers are clamped and the shots follow them",
              status == 200 and P.plans["v-111111"]["song"]["end"] == 96
              and of("retime") and of("fill_ideas") and of("write_all"),
              [got, CALLS])

        status, got = await post("edit", {
            "id": "v-111111", "revision": 4,
            "op": {"op": "set", "id": "s1", "fields": {"prompt": "x",
                                                       "prompt_edited": True}}})
        check("edit changes a shot and rewrites prompts",
              status == 200 and got["plan"]["revision"] == 5
              and got["status"] == {"s1": "done", "s2": "missing"}
              and got["cost"]["sampled_frames"] == 248, got)
        check("an edit fills the ideas it emptied, without the LLM",
              of("fill_ideas")[-1][1:] == (None, None)
              and [c[0] for c in CALLS].index("edit")
              < len(CALLS) - 1 - [c[0] for c in CALLS][::-1].index(
                  "fill_ideas"), CALLS)
        COST["shots"] = 3
        for path, more in (("save", {"patch": {"song": {"start": 0}}}),
                           ("edit", {"op": {"op": "merge", "id": "s1"}})):
            body = dict(more, id="v-111111", revision=5)
            status, got = await post(path, body)
            check("%s that costs finished shots asks first" % path,
                  status == 409 and got.get("needs_confirm") is True
                  and got["count"] == 3 and "conflict" not in got
                  and "3 finished shots" in got["error"]
                  and P.plans["v-111111"]["revision"] == 5, [status, got])
            before = copy.deepcopy(P.plans["v-111111"])
            status, got = await post(path, dict(body, confirm=True))
            check("and is made once the user said yes: %s" % path,
                  status == 200 and got["plan"]["revision"] == 6, got)
            P.plans["v-111111"] = before
        status, got = await post("save", {
            "id": "v-111111", "revision": 5,
            "patch": {"settings": {"width": 1280}}})
        check("a fixed setting is refused, not asked about", status == 400
              and "cannot change" in got["error"], got)
        COST["shots"] = 0
        P.plans["v-111111"]["undo"] = {"shots": {}}
        status, got = await get("project?id=v-111111")
        check("the notes for putting edits back stay on the server",
              "undo" not in got["plan"] and "undo" in P.plans["v-111111"])
        for op in ({"op": "format", "id": "s1"}, {"op": "set", "id": "s1",
                   "fields": {"at": 1}}, {"op": "merge", "id": "zz"}):
            status, got = await post("edit", {"id": "v-111111", "revision": 5,
                                              "op": op})
            check("edit refuses %s" % json.dumps(op), status == 400, got)

        status, got = await post("approve", {"id": "v-111111", "revision": 4})
        check("approving an old revision is 409",
              status == 409 and P.plans["v-111111"]["approved"] is None, got)
        status, got = await post("approve", {"id": "v-111111", "revision": 5})
        check("approve", status == 200 and got["plan"]["approved"] == 5, got)

        status, got = await get("project?id=v-111111")
        check("the panel is not told about upscales", "upscaled" not in got)
        status, got = await get("project?id=v-111111&upscaled=1")
        check("a program that asks is", got["upscaled"] == {"s1": "mark"}, got)

        CALLS.clear()
        status, got = await post("rebuild", {"id": "v-111111", "revision": 5})
        check("rebuild makes the shots and fills only what is empty",
              status == 200 and of("build")
              and of("fill_ideas")[0][1:] == (None, None), CALLS)
        P.plans["v-111111"]["shots"][0]["prompt_edited"] = True
        status, got = await get("project?id=v-111111")
        check("a prompt you wrote is checked and listed with the problems",
              got["problems"] == [{"shot": "s1", "text":
                                   "Sung words missing from the prompt."}], got)
        status, got = await post("downbeat", {"id": "v-111111", "revision": 6,
                                              "by": -1})
        check("the bar starts move",
              status == 200 and got["plan"]["analysis"]["shifted"] == -1, got)

        queue.pending = [item("v-111111", "analyse")]
        status, got = await get("project?id=v-111111")
        check("a queued job is reported, so a reloaded page finds it",
              got["active"] == {"prompt_id": "q1", "kind": "analyse",
                                "request_id": "r9", "running": False}, got["active"])
        status, got = await post("save", {"id": "v-111111", "revision": 7,
                                          "patch": {"style": "x"}})
        check("no edits while the song is being analysed",
              status == 409 and "Wait" in got["error"], got)
        queue.pending, queue.running = [], [item("v-111111", "render")]
        status, got = await post("save", {"id": "v-111111", "revision": 7,
                                          "patch": {"style": "x"}})
        check("edits are fine during a render (it froze its own copy)",
              status == 200, got)
        status, got = await post("delete", {"id": "v-111111"})
        check("no delete while a job is running",
              status == 409 and "v-111111" in P.plans, got)
        queue.running = []

        movie = os.path.join(OUTPUT, "Nexus", "MusicVideo", "v-111111", "movie")
        os.makedirs(movie)
        # the names mv_movie writes: the id without its six hex digits
        for i, name in enumerate(("v_001.mp4", "v_upscaled_001.mov", "v_002.part")):
            open(os.path.join(movie, name), "wb").close()
            os.utime(os.path.join(movie, name), (1000 + i, 1000 + i))
        status, got = await get("project?id=v-111111")
        check("made movies are listed, ProRes ones too, newest first",
              [(m["filename"], m["upscaled"]) for m in got["movies"]]
              == [("v_upscaled_001.mov", True), ("v_001.mp4", False)],
              got["movies"])

        status, got = await post("create", {"song": "../x.wav"})
        check("create refuses a file outside the input folder", status == 400)
        status, got = await post("create", {"song": "song.wav", "name": "My"})
        check("create makes a project and returns it",
              status == 200 and got["plan"]["id"] == "new-abc123", got)
        status, got = await get("projects")
        check("projects are listed",
              status == 200 and any(p["id"] == "new-abc123"
                                    for p in got["projects"]), got)
        status, got = await post("delete", {"id": "new-abc123"})
        check("delete", status == 200 and "new-abc123" not in P.plans, got)
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        node_checks()
        lock_checks()
        stem_checks()
        gpu_model_checks()
        asyncio.run(route_checks())
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
    print("%d failed" % len(FAILED))
    sys.exit(1 if FAILED else 0)
