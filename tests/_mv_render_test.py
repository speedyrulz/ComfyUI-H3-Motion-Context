"""Rendering a music video's shots (mv_render.py): what each clip is handed,
which shots count as finished, stopping and going on, and what is deleted.
The project, the shot list, the places on the song and the takes are the real
code on real files; only the sampling (make_clip) is a stand-in. Needs numpy
and PyAV. No torch, no ComfyUI, no graphics card.

    python tests/_mv_render_test.py
"""

import json
import os
import struct
import sys
import tempfile
import types

import av
import numpy as np

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []
RATE = 44100
PKG = "mvr_pkg"


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(kind, fn, *a, **k):
    try:
        fn(*a, **k)
    except kind as e:
        return str(e) or kind.__name__
    return ""


class Interrupted(BaseException):
    """ComfyUI's own is a BaseException too."""


STOP = [False]


def install(root):
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [_PKG_DIR]
    sys.modules[PKG] = pkg
    fp = types.ModuleType("folder_paths")
    for kind in ("input", "output", "temp", "user", "models"):
        os.makedirs(os.path.join(root, kind), exist_ok=True)
        setattr(fp, "get_%s_directory" % kind,
                lambda kind=kind: os.path.join(root, kind))
    fp.base_path = root
    fp.models_dir = os.path.join(root, "models")
    fp.get_folder_paths = lambda kind: [fp.models_dir]

    def full(kind, name):
        path = os.path.join(fp.models_dir, name)
        return path if os.path.isfile(path) else None
    fp.get_full_path = full
    sys.modules["folder_paths"] = fp
    nodes = types.ModuleType("nodes")
    nodes.NODE_CLASS_MAPPINGS = {}
    sys.modules["nodes"] = nodes
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.InterruptProcessingException = Interrupted

    def stop():
        if STOP[0]:
            raise Interrupted()
    mm.throw_exception_if_processing_interrupted = stop
    mm.soft_empty_cache = lambda: None
    comfy.model_management = mm
    sys.modules["comfy"], sys.modules["comfy.model_management"] = comfy, mm
    import importlib
    vo = importlib.import_module(PKG + ".video_out")
    vo.gpu_encoders = lambda: []        # never try the graphics card
    return lambda name: importlib.import_module(PKG + "." + name)


def track(seconds, rate=RATE):
    """Two slow sweeps: a piece from the wrong place never matches."""
    x = np.arange(int(seconds * rate)) / float(rate)
    return np.stack([0.5 * np.sin(2 * np.pi * (200 * x + 9 * x * x)),
                     0.5 * np.sin(2 * np.pi * (320 * x + 7 * x * x))]
                    ).astype(np.float32)


def write_wav(path, wave, rate=RATE):
    import wave as wavfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wavfile.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((wave.T * 32767).round().astype("<i2").tobytes())


def latent_file(path, frames, hold, drop):
    """A clip file's header, which is all that is read of it here."""
    steps = (frames - 5) // 17 * 5 + 2
    head = json.dumps({"__metadata__": {"pin_frames": str(hold),
                                        "geiru_drop": str(drop)},
                       "video": {"dtype": "F32", "shape": [1, 24, steps, 4, 6],
                                 "data_offsets": [0, 0]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)


SETTINGS = {
    "source_type": "diffusion", "model_file": "h3.safetensors",
    "clip_file": "qwen.safetensors", "vae_file": "v.safetensors",
    "vae_audio_file": "a.safetensors",
    "loras": [{"name": "turbo.safetensors", "strength_model": 0.8,
               "trigger_words": "turbo style"}],
    "patches": {}, "width": 96, "height": 64, "steps": 8, "seed": 5,
    "context_length": 5, "min_frames": 39, "max_frames": 158,
    "scale": "1x", "crf": 14, "encoder_speed": "veryfast"}


class World:
    """A project with a shot list, and a make_clip that writes real takes at
    the place nexus_song works out from what it is handed."""

    def __init__(self, root, load, seconds=20.0, song="song.wav"):
        self.root = root
        self.R, self.P = load("mv_render"), load("nexus_pipeline")
        self.S, self.view = load("nexus_song"), load("nexus_view")
        self.J, self.shots = load("mv_project"), load("mv_shots")
        self.plan_of, self.vo = load("upscale_plan"), load("video_out")
        self.input = os.path.join(root, "input")
        self.wave = track(seconds)
        write_wav(os.path.join(self.input, song), self.wave)
        write_wav(os.path.join(self.input, "vox.wav"), self.wave * 0.5)
        for name in ("singer.png", "room.png"):
            with open(os.path.join(self.input, name), "wb") as f:
                f.write(name.encode())
        for name in ("h3", "qwen", "v", "a", "turbo"):
            with open(os.path.join(root, "models", name + ".safetensors"),
                      "wb") as f:
                f.write(b"weights")
        self.song = song
        self.calls = []
        self.before = lambda st, s: None    # a test's hook, before the take
        self.after = lambda st, s: None
        self.frames = None                  # writes the clip's video
        self.P.make_clip = self.make_clip
        self.saving = lambda st, s: None

    def project(self, cuts, settings=None, start=0, stem=True, **song):
        """cuts: [(start frame, "cut" | "continue", more fields)]."""
        plan = self.J.create(self.song, "Test song")
        plan["settings"].update(SETTINGS, **(settings or {}))
        plan["song"].update(start=start, **song)
        plan["cast"] = [{"name": "singer.png", "role": "performer",
                         "who": "", "note": ""}]
        if stem:
            plan["stem"] = {"name": "vox.wav", "source": "separated",
                            "samples": plan["song"]["samples"], "rate": RATE}
        plan["shots"] = []
        for k, (at, join, more) in enumerate(cuts, 1):
            plan["shots"].append(dict(
                {"id": "s%d" % k, "start": at, "join": join, "sings": True,
                 "show_singer": True, "singer": "", "sound": "auto",
                 "prompt": "prompt %d" % k, "seed": 100 + k}, **more))
        ends = [s["start"] for s in plan["shots"][1:]] + [plan["song"]["end"]]
        for s, e in zip(plan["shots"], ends):
            s["end"] = e
        plan = self.shots.normalize(plan)
        self.id = plan["id"]
        self.J.save(plan, plan["revision"])
        return self.approve()

    def approve(self):
        plan = self.J.load(self.id)
        return self.J.set_approved(self.id, plan["revision"])

    def change(self, fn):
        plan = self.J.load(self.id)
        plan = fn(plan) or plan
        self.J.save(plan, plan["revision"])
        return self.approve()

    def shot(self, plan, shot_id):
        return next(s for s in plan["shots"] if s["id"] == shot_id)

    def status(self):
        return self.R.status(self.J.load(self.id),
                             self.J.load_progress(self.id))

    def render(self, shots="all", send=None):
        del self.calls[:]
        events = []
        plan = self.J.load(self.id)
        out = self.R.render(self.id, shots, plan["revision"], {"g": 1},
                            send or (lambda **kw: events.append(kw)),
                            {"prompt_id": "p1"})
        self.events = events
        return out

    def make_clip(self, st, graph=None, send=lambda **kw: None, watch=None):
        P, S, view = self.P, self.S, self.view
        s = P.settings(st)
        P.models.check_loras(P.models.adapt(st))
        tr = S.prepare(s)
        self.calls.append(st)
        self.before(st, s)
        clip, hold = s["clip"], s["hold"] if s["clip"] > 1 else 0
        if clip > 1 and not os.path.isfile(
                self.R._slot(s["chain"], clip - 1)):
            raise FileNotFoundError("no clip before")
        drop = 17 if s["geiru"] else 0
        send(stage="sample", state="live", note="1 of 8", total=8)
        send(stage="decode", state="done")
        self.saving(st, s)
        kept = s["frames"] - hold - (0 if tr["last"] else drop)
        with tempfile.TemporaryDirectory(dir=self.root) as work:
            lat = os.path.join(work, "clip_%05d.safetensors" % clip)
            vid = os.path.join(work, "clip_%05d.mp4" % clip)
            latent_file(lat, s["frames"], hold, drop)
            if self.frames:
                self.frames(vid, s, tr, hold, kept)
            else:
                with open(vid, "wb") as f:
                    f.write(b"video")
            take = view.publish_take(
                s["chain"], clip, lat, vid,
                {"seed": s["seed"], "steps": s["steps"], "frames": kept,
                 "width": s["width"], "height": s["height"],
                 "prompt": s["prompt"][:240], **S.record(tr)},
                out=P.upscale_settings(st)["output"])
        self.after(st, s)
        return {"clip": clip, "chain": s["chain"], "take": take,
                "frames": kept, "sampled": s["frames"], "held": hold,
                "geiru_drop": drop, "width": s["width"],
                "height": s["height"]}

    def made(self):
        """The shots the last job sampled."""
        return [st["user_prompt"] for st in self.calls]

    def slot(self, shot_id):
        row = next(r for r in self.shots.layout(self.J.load(self.id))
                   if r["id"] == shot_id)
        return row["chain"], row["clip"]


# a run of three, two single shots, a run of two that ends the song
CUTS = [(0, "cut", {}), (60, "continue", {}), (110, "continue", {}),
        (180, "cut", {"sings": False, "show_singer": False}),
        (240, "cut", {"sound": "mix"}),
        (300, "cut", {"sound": "free"}), (365, "continue", {"sound": "silence"}),
        (420, "cut", {})]


def state_checks(w):
    plan = w.project(CUTS, {"geiru_drop": True, "secret_key": "x",
                            "plugins": {"Tint": {"on": True}}})
    rows = w.shots.layout(plan)
    hold, drop = w.R._holds(plan)
    st = {r["id"]: w.R.state_for(plan, r, w.shot(plan, r["id"]))
          for r in rows}
    r2 = rows[1]
    check("a continuation is given its run's own start; nexus_song adds the "
          "clips before it", st["s2"]["song_start"] == rows[0]["at"] / 24.0
          and st["s7"]["song_start"] == rows[5]["at"] / 24.0
          and rows[5]["at"] == rows[5]["start"] - 12)
    check("the clip's length, folder and number come from the shot list",
          st["s2"]["frames"] == r2["sampled"] and st["s2"]["clip_index"] == 2
          and st["s2"]["chain_folder"] == "MusicVideo/%s/r_s1" % plan["id"])
    check("only listed settings reach make_clip", not (
        {"secret_key", "plugins", "min_frames", "pace"} & set(st["s1"]))
        and st["s1"]["geiru_drop"] is True and st["s1"]["up_output"] == "")
    check("the performer's picture is sent when the singer is shown",
          st["s1"]["mode"] == "ref"
          and st["s1"]["ref_images"] == [{"name": "singer.png"}]
          and st["s4"]["mode"] == "t2v" and st["s4"]["ref_images"] == [])
    check("the song is delivered; H3 hears the vocals, the mix, silence or "
          "nothing", all(v["song"] == "song.wav" and v["song_end"] == 0
                         for v in st.values())
          and [st["s%d" % k]["song_sync"] for k in (1, 4, 5, 6, 7)]
          == ["vox.wav", "silence", "", "free", "silence"],
          [v["song_sync"] for v in st.values()])
    bare = dict(plan, stem={"name": "", "source": "none"})
    check("without a vocals file, vocals means the full mix",
          w.R.state_for(bare, rows[0], w.shot(bare, "s1"))["song_sync"] == "")
    check("each shot keeps its own seed", st["s3"]["seed"] == 103)
    s = w.P.settings(st["s2"])
    check("nexus_pipeline reads the state as meant", s["hold"] == hold == 5
          and s["geiru"] and drop == 17 and s["frames"] == r2["sampled"]
          and s["prompt"] == "turbo style, prompt 2"
          and s["song_sync"] == "vox.wav" and s["sound"] == 0)


def render_checks(w):
    R, J = w.R, w.J
    for geiru in (False, True):
        tag = "Geiru drop %s: " % ("on" if geiru else "off")
        plan = w.project(CUTS, {"geiru_drop": geiru})
        rows = R.rows_of(plan)
        check(tag + "nothing made yet: every shot is missing",
              set(w.status().values()) == {"missing"})
        w.render()
        check(tag + "every shot is made, in order",
              w.made() == ["prompt %d" % k for k in range(1, 9)], w.made())
        check(tag + "and is done", set(w.status().values()) == {"done"},
              w.status())
        got = []
        for r in rows:
            rep = w.S.report(r["chain"])[r["clip"] - 1]
            got.append(rep["frames"] == r["sampled"] and abs(
                rep["at"] - r["at"] / 24.0) < 1e-5)
        check(tag + "each clip sits on the song where the shot list says",
              all(got), got)
        w.render()
        check(tag + "a second press makes nothing", w.calls == []
              and w.events[-1]["state"] == "done")
    p = J.load_progress(w.id)
    check("nothing is left marked as running, no error",
          p["running"] is None and p["last_error"] is None)
    made = p["shots"]["s2"]
    check("the note holds what the spec asks for", {
        "chain", "clip", "take", "take_made", "at", "head", "sampled", "hold",
        "geiru", "hard", "look", "prev", "stem_hash", "frames_size",
        "at_time"} <= set(made) and made["prev"] == R.identity(
            p["shots"]["s1"]) and p["shots"]["s1"]["prev"] is None)


def gate_checks(w):
    R, J = w.R, w.J
    plan = w.project(CUTS)
    rev = plan["revision"]
    check("a changed project is refused", "changed after" in raises(
        ValueError, R.render, w.id, "all", rev - 1))
    check("no revision is refused", "changed after" in raises(
        ValueError, R.render, w.id, "all"))
    p = J.load(w.id)
    p["shots"][0]["prompt"] = "new"
    J.save(p, rev)
    check("an unapproved list is refused for all and changed", all(
        "not approved" in raises(ValueError, R.render, w.id, k, rev + 1)
        for k in ("all", "changed")))
    del w.calls[:]
    R.render(w.id, ["s1"], rev + 1)
    check("picked shots need no approval", w.made() == ["new"])
    err = raises(ValueError, R.render, w.id, ["s3"], rev + 1)
    check("a continuation of a shot that is not made is refused by name",
          "Shot 3 carries on from Shot 2" in err, err)
    del w.calls[:]
    R.render(w.id, ["s3", "s2"], rev + 1)
    check("unless that shot is picked too: then in the right order",
          w.made() == ["prompt 2", "prompt 3"])
    check("a shot that is gone is refused", "not in the list" in raises(
        ValueError, R.render, w.id, ["zz"], rev + 1))
    plan = w.change(lambda p: w.shot(p, "s4").update(prompt=" "))
    err = raises(ValueError, w.render)
    check("an empty prompt is named before anything is made",
          "Shot 4" in err and w.calls == [], err)
    w.change(lambda p: w.shot(p, "s4").update(prompt="ok"))
    os.rename(os.path.join(w.input, "singer.png"),
              os.path.join(w.input, "away.png"))
    err = raises(FileNotFoundError, w.render)
    check("so is a missing picture", "singer.png" in err and w.calls == [], err)
    os.rename(os.path.join(w.input, "away.png"),
              os.path.join(w.input, "singer.png"))
    write_wav(os.path.join(w.input, "vox.wav"), w.wave[:, :-100] * 0.5)
    err = raises(ValueError, w.render)
    check("a vocals file 100 samples short is refused",
          "sample for sample" in err and w.calls == [], err)
    write_wav(os.path.join(w.input, "vox.wav"), w.wave * 0.5)
    write_wav(os.path.join(w.input, "song.wav"), w.wave * 0.9)
    err = raises(ValueError, w.render)
    check("another song under the same name is refused",
          "not the file" in err and w.calls == [], err)
    write_wav(os.path.join(w.input, "song.wav"), w.wave)
    model = os.path.join(w.root, "models", "v.safetensors")
    os.rename(model, model + "x")
    err = raises(FileNotFoundError, w.render)
    check("a missing model is named before anything is made",
          "v.safetensors" in err and w.calls == [], err)
    os.rename(model + "x", model)


def stale_checks(w):
    plan = w.project(CUTS, {"geiru_drop": True})
    w.render()
    w.change(lambda p: w.shot(p, "s2").update(prompt="other"))
    st = w.status()
    check("a new prompt only changes how a shot looks",
          st["s2"] == "look" and sorted(st.values()).count("done") == 7, st)
    w.render()
    check("which all leaves alone", w.calls == [])
    w.render("changed")
    check("changed makes it again, and the shot that carries on from it",
          w.made() == ["other", "prompt 3"], w.made())
    check("then all is done", set(w.status().values()) == {"done"})
    write_wav(os.path.join(w.input, "vox.wav"), w.wave * 0.4)
    st = w.status()
    check("new vocals: only the shots that hear them have to be made again",
          [k for k, v in st.items() if v == "hard"] == ["s1", "s2", "s3", "s8"],
          st)
    write_wav(os.path.join(w.input, "vox.wav"), w.wave * 0.5)
    check("the old vocals back: nothing to do",
          set(w.status().values()) == {"done"})
    os.rename(os.path.join(w.input, "vox.wav"), os.path.join(w.input, "v2.wav"))
    check("a vocals file that is gone does not undo finished clips",
          set(w.status().values()) == {"done"})
    os.rename(os.path.join(w.input, "v2.wav"), os.path.join(w.input, "vox.wav"))
    w.change(lambda p: w.shot(p, "s5").update(sound="vocals"))
    check("another sound choice is a new clip", w.status()["s5"] == "hard")
    w.change(lambda p: w.shot(p, "s5").update(sound="mix"))
    with open(os.path.join(w.input, "singer.png"), "wb") as f:
        f.write(b"another face")
    st = w.status()
    check("a new picture under the same name changes the look of the shots "
          "that show it", st["s1"] == "look" and st["s4"] == "done", st)
    with open(os.path.join(w.input, "singer.png"), "wb") as f:
        f.write(b"singer.png")
    # a cut moves: the shot it ends, and the run it starts
    before = {r["id"]: r for r in w.shots.layout(w.J.load(w.id))}
    w.change(lambda p: w.shots.edit(p, {"op": "move", "id": "s5",
                                        "start": 235}))
    after = {r["id"]: r for r in w.shots.layout(w.J.load(w.id))}
    st = w.status()
    check("a cut moved earlier: the shot before still has its frames, the "
          "shot after starts elsewhere",
          after["s4"]["kept"] < before["s4"]["kept"]
          and st["s4"] == "done" and st["s5"] == "hard", st)
    n = w.J.load_progress(w.id)["shots"]["s4"]["frames"] - 12
    top = after["s4"]["start"] + n
    w.change(lambda p: w.shots.edit(p, {"op": "move", "id": "s5",
                                        "start": top}))
    ok = w.status()["s4"]
    w.change(lambda p: w.shots.edit(p, {"op": "move", "id": "s5",
                                        "start": top + 1}))
    check("moved later: fine up to the last frame its video has, hard one "
          "frame on", ok == "done" and w.status()["s4"] == "hard",
          (ok, w.status()["s4"]))


def take_checks(w):
    R, J, view = w.R, w.J, w.view
    w.project(CUTS, {"geiru_drop": True})
    w.render()
    chain, clip = w.slot("s2")
    later = R._slot(*w.slot("s3"))
    w.render(["s2"])
    st = w.status()
    check("a shot made again: the one that carried on from the old take is "
          "hard, the rest is not", st["s2"] == "done" and st["s3"] == "hard"
          and list(st.values()).count("done") == 7, st)
    check("and is still there", os.path.isfile(later))
    view.pick_take(chain, clip, 1)
    check("the earlier take picked again: everything fits again",
          set(w.status().values()) == {"done"}, w.status())
    w.render()
    check("nothing to make, and the pick is written down", w.calls == []
          and J.load_progress(w.id)["shots"]["s2"]["take"] == 1)
    view.pick_take(chain, clip, 2)
    w.render()
    check("the new take again: only the shot after it is made",
          w.made() == ["prompt 3"], w.made())

    path = os.path.join(J.project_dir(w.id), "progress.json")
    with open(path, "w") as f:
        f.write("{ half a fi")
    check("a lost progress.json costs nothing",
          set(w.status().values()) == {"done"}, w.status())
    w.render()
    check("the next job writes it again", w.calls == []
          and len(J.load_progress(w.id)["shots"]) == 8)
    index = os.path.join(view.takes_dir(chain, clip), "takes.json")
    with open(index, "rb") as f:
        raw = f.read()
    with open(index, "w") as f:
        f.write("[")
    st = w.status()
    check("nor does a takes.json that cannot be read", st["s2"] == "done", st)
    with open(index, "wb") as f:
        f.write(raw)

    # a take from the Nexus panel, without a note
    def panel(frames=None, at=None, song="song.wav"):
        row = next(r for r in w.shots.layout(J.load(w.id)) if r["id"] == "s4")
        made = J.load_progress(w.id)["shots"]["s4"]
        lat, vid = os.path.join(w.root, "x.safetensors"), os.path.join(
            w.root, "x.mp4")
        latent_file(lat, row["sampled"], 0, 17)
        with open(vid, "wb") as f:
            f.write(b"v")
        view.publish_take(row["chain"], 1, lat, vid, {
            "frames": frames or made["frames"], "width": 96, "height": 64,
            "song": song, "song_at": row["at"] / 24.0
            if at is None else at})
        return w.status()["s4"]
    check("another take of the same length, size and place is used",
          panel() == "done")
    w.render()
    check("and written down, not made again", w.calls == []
          and J.load_progress(w.id)["shots"]["s4"]["take"] == 2)
    check("one of another length or place is not", panel(frames=20)
          == "missing" and panel(at=3.0) == "missing")
    check("nor one made for another song", panel(song="other.wav")
          == "missing")

    os.remove(R._slot(*w.slot("s1")))
    st = w.status()
    check("a clip whose file is gone is missing, and what carried on from it "
          "is hard", (st["s1"], st["s2"], st["s3"], st["s5"])
          == ("missing", "hard", "hard", "done"), st)
    w.render()
    check("made again with everything after it in its run", set(
        w.status().values()) == {"done"} and w.made()
        == ["prompt 1", "prompt 2", "prompt 3", "prompt 4"], w.made())


def stop_checks(w):
    R, J = w.R, w.J
    w.project(CUTS, {"geiru_drop": True})

    def bang(st, s):
        if st["user_prompt"] == "prompt 3":
            raise RuntimeError("out of memory")
    w.before = bang
    out = w.render()
    p = J.load_progress(w.id)
    check("a failing shot is named, and the others are made",
          out["failed"] == [{"shot": "s3", "text": "out of memory"}]
          and out["after"] == out["skipped"] == [] and len(out["made"]) == 7
          and out["notes"] == ["Shot 3 failed: out of memory", "Try again "
                               "with the same button, or with the button on "
                               "the shot."]
          and p["failed"] == {"s3": {"kind": "render",
                                     "text": "out of memory"}}
          and p["last_error"] is None and p["running"] is None, (out, p))
    st = w.status()
    check("only that one is missing", [k for k in st if st[k] != "done"]
          == ["s3"] and st["s3"] == "missing", st)
    err = raises(RuntimeError, w.render)
    p = J.load_progress(w.id)
    check("a job in which no shot could be made ends with its error",
          err == "out of memory" and w.made() == ["prompt 3"]
          and p["last_error"] == {"shot": "s3", "text": "out of memory"}
          and list(p["failed"]) == ["s3"] and p["running"] is None, p)
    w.before = lambda st, s: None
    w.project(CUTS, {"geiru_drop": True})
    w.render(["s1", "s2"])
    seen = []

    def stop(st, s):
        seen.append(J.load_progress(w.id)["running"])
        if st["user_prompt"] == "prompt 4":
            STOP[0] = True
    w.before, w.after = (lambda st, s: None), stop
    err = raises(Interrupted, w.render)
    STOP[0] = False
    p = J.load_progress(w.id)
    check("Stop ends the job as a stop, not as an error",
          err and p["last_error"] is None and p["running"] is None)
    check("the clip that was just finished is kept", w.status()["s4"] == "done"
          and w.made() == ["prompt 3", "prompt 4"])
    check("the running mark says which prompt, shot and how many",
          seen[0] == {"prompt_id": "p1", "shot": "s3", "n": 1, "of": 6,
                      "attempt": 1, "preview": False, "done": 0, "gpus": 1,
                      "jobs": [{"shot": "s3", "attempt": 1, "gpu": "This PC",
                                "stage": "render", "note": "Shot 3",
                                "preview": False}]}, seen)
    w.after = lambda st, s: None

    def inside(st, s):
        raise Interrupted()
    w.before = inside
    raises(Interrupted, w.render)
    check("Stop inside a clip is not an error either",
          J.load_progress(w.id)["last_error"] is None)
    w.before = lambda st, s: None
    w.render()
    check("the next press goes on where it was", w.made()
          == ["prompt 5", "prompt 6", "prompt 7", "prompt 8"]
          and set(w.status().values()) == {"done"})
    check("events name the shot and how far the job is",
          any(e.get("stage") == "sample" and e["shot"] == "s6" and e["n"] == 2
              and e["of"] == 4 for e in w.events))

    # a failed or stopped redo deletes nothing
    files = tree(R.project_dir(w.id))

    def first(st, s):
        raise RuntimeError("out of memory")
    w.before = first
    w.change(lambda p: w.shots.edit(p, {"op": "merge", "id": "s2"}))
    check("a merged shot has to be made again", w.status()["s1"] == "hard"
          and raises(RuntimeError, w.render) == "out of memory")
    left = tree(R.project_dir(w.id))
    check("a render that fails deletes nothing", files <= left, files - left)
    w.before = lambda st, s: None

    # another take of the clip before, picked while a clip is being made
    w.project(CUTS)
    w.render(["s1"])
    w.render(["s1"])
    w.after = lambda st, s: w.view.pick_take(*(w.slot("s1") + (1,))) \
        if s["clip"] == 2 else None
    w.render(["s2"])
    w.after = lambda st, s: None
    check("the clip before changed while a clip was made: made again next "
          "time", w.status()["s2"] == "hard")
    # the clip before replaced behind the project's back by another length
    chain, clip = w.slot("s1")
    latent_file(R._slot(chain, clip), 107, 0, 0)
    err = raises(ValueError, w.render, ["s2"])
    check("a clip that would land in the wrong place is refused before it is "
          "sampled", "away from its place" in err and w.calls == [], err)


def drop_checks(w):
    """Giving up the shot being made, from the panel's two buttons."""
    from importlib import import_module
    V, J = import_module(PKG + ".mv_preview"), w.J
    want = {}

    def before(st, s):
        ((pid, shot), live), = V._LIVE.items()
        how = want.pop((shot, live["attempt"]), None)
        if how:
            V.ask(pid, shot, live["attempt"], how)
            V.ask(pid, shot, live["attempt"], "again")      # a 2nd click

    def seeds():
        return {s["id"]: s["seed"] for s in J.load(w.id)["shots"]}
    w.project(CUTS)
    old, rev = seeds(), J.load(w.id)["revision"]
    w.before = before
    want.update({("s1", 1): "again", ("s1", 2): "again"})
    out = w.render()
    new, plan = seeds(), J.load(w.id)
    check("Try a new seed makes the same shot again until it is kept",
          w.made()[:4] == ["prompt 1"] * 3 + ["prompt 2"]
          and len({st["seed"] for st in w.calls[:3]}) == 3
          and out["made"] == ["s%d" % k for k in range(1, 9)]
          and out["skipped"] == [], w.made())
    check("the new seed is saved, the other shots keep theirs and the list "
          "stays approved", new["s1"] == w.calls[2]["seed"] != old["s1"]
          and {k for k in old if old[k] != new[k]} == {"s1"}
          and plan["approved"] == plan["revision"] == rev + 2)
    check("and every shot counts as done",
          set(w.status().values()) == {"done"}, w.status())
    check("each try has its own number", [e["attempt"] for e in w.events
          if e.get("stage") == "render"] == list(range(1, 11)))

    w.project(CUTS)
    old = seeds()
    want[("s2", 2)] = "skip"
    out = w.render()
    st = w.status()
    check("Skip leaves the shot and what carries on from it, and goes on",
          out["skipped"] == ["s2", "s3"] and "prompt 3" not in w.made()
          and (st["s1"], st["s2"], st["s3"], st["s4"], st["s8"])
          == ("done", "missing", "missing", "done", "done"), (out, st))
    check("the note names them", out["notes"][0].startswith(
        "Shots 2 and 3 skipped"), out["notes"])
    p = J.load_progress(w.id)
    check("a skipped shot is not an error", p["last_error"] is None
          and p["running"] is None and seeds()["s2"] != old["s2"])
    w.render()
    check("the next Render makes just those", w.made()
          == ["prompt 2", "prompt 3"] and set(w.status().values()) == {"done"})

    was = J.load_progress(w.id)["shots"]["s4"]["take_made"]
    want[("s4", 1)] = "skip"
    w.render(["s4"])
    check("skipping a new take keeps the old clip", w.status()["s4"] == "look"
          and J.load_progress(w.id)["shots"]["s4"]["take_made"] == was)
    w.before = lambda st, s: None
    late = raises(ValueError, V.ask, w.id, "s4", 1, "skip")
    V.begin(w.id, "s5", 2)
    wrong = raises(ValueError, V.ask, w.id, "s5", 1, "skip")
    other = raises(ValueError, V.ask, w.id, "s5", 2, "stop")
    V.check(w.id, "s5")
    V.end(w.id, "s5")
    check("a late click, or one for another try, drops nothing",
          late and wrong and other)

    # the clip is made and being saved
    w.project(CUTS)
    got = []
    w.saving = lambda st, s: got.append(raises(
        ValueError, V.ask, w.id, "s4", 1, "again"))
    out = w.render(["s4"])
    w.saving = lambda st, s: None
    check("a click while the clip is being saved is told it is too late",
          got and got[0] and out["made"] == ["s4"]
          and w.status()["s4"] == "done", got)

    # a seed of the user's own, saved while the shot is being made
    w.project(CUTS)

    def own(st, s):
        plan = J.load(w.id)
        next(x for x in plan["shots"] if x["id"] == "s4")["seed"] = 777
        J.save(plan, plan["revision"])
        V.ask(w.id, "s4", 1, "skip")
    w.before = own
    w.render(["s4"])
    check("a seed the user set meanwhile stays", seeds()["s4"] == 777)

    # the user changes the project while the shot is being made
    w.project(CUTS)

    def edit(st, s):
        if st["user_prompt"] == "prompt 4":
            plan = J.load(w.id)
            plan["style"] = "changed meanwhile"
            J.save(plan, plan["revision"])
            V.ask(w.id, "s4", 1, "skip")
    w.before = edit
    w.render(["s4"])
    w.before = lambda st, s: None
    check("a change made meanwhile is kept",
          J.load(w.id)["style"] == "changed meanwhile"
          and J.load(w.id)["approved"] is None)


def tree(folder):
    return {os.path.relpath(os.path.join(d, f), folder)
            for d, _, fs in os.walk(folder) for f in fs}


def clean_checks(w):
    R, J, view = w.R, w.J, w.view
    w.project(CUTS)
    other = w.id
    w.render(["s1", "s2"])
    w.project(CUTS, {"geiru_drop": True})
    w.render()
    root = R.project_dir(w.id)
    around = [os.path.join(w.root, "output", "keep.txt"),
              os.path.join(w.root, "output", "Nexus", "h3_context",
                           "clip_00002.safetensors"),
              os.path.join(root, "movie", "clip_00002.mp4")]
    for path in around:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("mine")
    outside = tree(os.path.join(w.root, "output", "Nexus", "MusicVideo", other))
    chain = w.slot("s1")[0]
    up = os.path.join(view.upscale_dir(chain, 3), "frames")
    os.makedirs(up)
    with open(os.path.join(up, "1.png"), "w") as f:
        f.write("x")
    # what Geiru drop cut from the clip, which Nexus keeps beside its video
    with open(view.end_path(view.clip_video(chain, 3)), "w") as f:
        f.write("x")

    # s1 s2 s3 become s1 s3: s3 is clip 2 now, clip 3 belongs to no shot
    w.change(lambda p: w.shots.edit(p, {"op": "merge", "id": "s2"}))
    rows = [r for r in w.shots.layout(J.load(w.id)) if r["chain"] == chain]
    st = w.status()
    check("another shot's clip under this number is not taken for this one's",
          len(rows) == 2 and st[rows[1]["id"]] == "missing", (rows, st))
    w.render()
    files = {f.replace(os.sep, "/") for f in tree(os.path.join(root, "r_s1"))}
    check("clips past the end of the run are gone, with takes and upscale",
          not any("00003" in f for f in files) and set(
              w.status().values()) == {"done"}, sorted(files))
    takes = view.list_takes(chain, 2)["takes"]
    check("so are the other shot's takes at this number", [
        json.loads(t[R.NOTE])["shot"] for t in takes] == [rows[1]["id"]]
        and "video/takes/clip_00002/take_001.mp4" not in files, takes)
    check("nothing outside the run was touched", all(map(os.path.isfile, around))
          and tree(os.path.join(w.root, "output", "Nexus", "MusicVideo",
                                other)) == outside
          and len(w.S.report(w.slot("s6")[0])) == 2)

    row = dict(rows[0])
    for bad in ("h3_context", "MusicVideo/%s/r_s1" % other,
                "MusicVideo/%s/../x" % w.id, "MusicVideo/%s" % w.id):
        check("%s is not cleaned" % bad.replace(w.id, "<id>").replace(
            other, "<other>"), "not one of" in raises(
                ValueError, R.tidy, w.id, dict(row, chain=bad), rows)
              and "not one of" in raises(
                  ValueError, R._remove_number, w.id, bad, 2))
    check("nor is anything under a made-up project id", all(
        raises(ValueError, R.project_dir, bad)
        for bad in ("", "..", "a/b", "a\\b", "C:", None, "h3_context",
                    w.id + "\n", w.id + "/..")))
    link(w, R, root)


def link(w, R, root):
    """A run folder that is really a link to somewhere else."""
    away = os.path.join(w.root, "output", "elsewhere")
    os.makedirs(os.path.join(away, "video", "takes", "clip_00009"))
    for name in ("clip_00009.safetensors", "video/clip_00009.mp4",
                 "video/takes/clip_00009/take_001.mp4"):
        with open(os.path.join(away, name), "w") as f:
            f.write("mine")
    path = os.path.join(root, "r_link")
    try:
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(away, path)
        else:
            os.symlink(away, path)
    except OSError as e:
        print("SKIP a linked run folder: %s" % e)
        return
    before = tree(away)
    R._remove_number(w.id, "MusicVideo/%s/r_link" % w.id, 9)
    check("a run folder that is a link to elsewhere is not cleaned",
          len(before) == 3 and tree(away) == before, tree(away))


def upscale_checks(w):
    w.project(CUTS)
    check("nothing finished: nothing to upscale", "nothing to upscale"
          in raises(ValueError, w.R.upscale, w.id))
    w.render(["s1", "s2", "s4", "s6"])
    w.render(["s1"])                # s2 is hard now
    seen = []
    w.P.run_upscale = lambda st, graph=None, unique_id=None, clip=None, \
        movie=False, send=None: seen.append(
            (st["chain_folder"].split("/")[-1], clip, unique_id, movie)) or {}
    out = w.R.upscale(w.id, {"g": 1}, "7")
    check("finished shots are upscaled, a run stops at its first shot that is "
          "not", seen == [("r_s1", 1, "7", False), ("r_s4", 1, "7", False),
                          ("r_s6", 1, "7", False)]
          and out["skipped"] == ["s2", "s3", "s5", "s7", "s8"]
          and "Shots 2, 3, 5, 7 and 8" in out["notes"][0], (seen, out))
    revision = w.J.load(w.id)["revision"]

    def some(shots, **kw):
        del seen[:]
        return w.R.upscale(w.id, {"g": 1}, "7", shots=shots,
                           **dict({"revision": revision}, **kw))
    out = some(["s6", "s1"])
    check("a list: only those shots, in the list's order, and no word about "
          "the others", [s[0] for s in seen] == ["r_s1", "r_s6"]
          and out["made"] == ["s1", "s6"] and out["of"] == 2
          and out["skipped"] == [] and out["notes"] == [], (seen, out))
    for shots, more, word in ((["s2"], {}, "Shot 2 is not finished"),
                              (["zz"], {}, "not in the list any more"),
                              ([], {}, "No shot was picked"),
                              ("changed", {}, "Unknown choice"),
                              (["s1"], {"revision": revision - 1}, "changed"),
                              (["s1"], {"revision": None}, "changed")):
        said = raises(ValueError, some, shots, **more)
        check("a list is refused before anything runs: %s %s" % (shots, more),
              word in said and not seen, said)


def change_checks(w):
    """What a change of the shot list costs, and a voice found another way."""
    w.project(CUTS)
    w.render()
    old = w.J.load(w.id)

    def cost(new):
        return w.R.recut(old, new, w.J.load_progress(w.id))
    check("a change that moves nothing costs nothing",
          cost(old) == cost(w.shots.edit(old, {
              "op": "set", "id": "s1", "fields": {"sound": "free"}})) == 0)
    end = dict(old, song=dict(old["song"], end=300))
    check("an earlier End costs the shots after it",
          cost(w.shots.retime(end)) == 3, cost(w.shots.retime(end)))
    new = w.shots.edit(old, {"op": "move", "id": "s5", "start": 235})
    check("a cut moved earlier costs only the shot after it", cost(new) == 1,
          cost(new))
    new = w.shots.edit(old, {"op": "merge", "id": "s5"})
    check("a merge costs both shots", cost(new) == 2, cost(new))
    new = w.shots.edit(old, {"op": "move", "id": "s2", "start": 77})
    check("and a shot that carries on is lost with the one before it",
          cost(new) == 3, cost(new))
    w.change(lambda p: w.shot(p, "s1").update(sound="free"))
    old = w.J.load(w.id)
    check("a clip that did not fit any more is not counted",
          cost(w.shots.retime(dict(old, song=dict(old["song"], end=60))))
          == 5, w.status())
    w.change(lambda p: w.shot(p, "s1").update(sound="auto"))

    def stem(**kw):
        w.change(lambda p: p.update(stem=dict(
            {"name": "", "samples": 0, "rate": 0, "chosen": True}, **kw)))
    for source in ("separated", "file"):
        stem(source=source, name="vox.wav" if source == "file" else "")
        said = raises(ValueError, w.render, ["s1"])
        check("a voice that is not found yet stops a render before it "
              "starts: %s" % source, "Press Analyse again" in said
              and not w.calls, said)
    w.change(lambda p: [s.update(sound="mix") for s in p["shots"]] and None)
    check("but not when no shot needs it",
          raises(ValueError, w.R._check_sound, w.J.load(w.id),
                 w.J.load(w.id)["shots"]) == "")
    w.change(lambda p: [s.update(sound="vocals") for s in p["shots"]] and None)
    stem(source="none")
    check("nor with the full mix chosen",
          raises(ValueError, w.R._check_sound, w.J.load(w.id),
                 w.J.load(w.id)["shots"]) == "")


def main(root):
    load = install(root)
    w = World(root, load)
    for part in (state_checks, render_checks, gate_checks, stale_checks,
                 take_checks, stop_checks, drop_checks, clean_checks, upscale_checks,
                 change_checks):
        part(w)
    print()
    print("FAILED: %s" % ", ".join(FAILS) if FAILS
          else "All music video render checks pass.")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        main(folder)
