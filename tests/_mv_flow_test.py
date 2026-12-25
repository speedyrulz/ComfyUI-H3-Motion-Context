"""H3 Music Video from the song to the movie: the node, the routes and every
mv_* module together, on real files. Stand-ins only where a model would run:
make_clip and run_upscale (each writes a real little video and publishes it
the way the pack does), the vocal separator and the lyrics transcriber.

Every picture carries the song frame it shows and which call made it, so the
movie can be read back frame by frame. The voice and the band are different
sounds, so what H3 heard and what the movie plays can be told apart. Needs
numpy, scipy and PyAV. No torch, no ComfyUI, no graphics card.

    python tests/_mv_flow_test.py
"""

import json
import os
import sys
import tempfile
import types

import numpy as np

import _mv_movie_test as movies
from _mv_render_test import FAILS, RATE, check, install, raises, write_wav

SECONDS = 27.0
BPM = 120.0
# the sung phrases, seconds
PHRASES = [(2.0, 5.6, "walk with me down the river tonight"),
           (6.2, 9.8, "hold the lantern high above the water"),
           (12.0, 15.4, "every light is calling out my name"),
           (16.1, 19.7, "we run until the morning finds us"),
           (21.0, 24.5, "walk with me down the river tonight")]
NAME = "my song.wav"
IO = "io-flow"


class Stop(BaseException):
    """ComfyUI's InterruptProcessingException is a BaseException."""


def sounds():
    """(voice, band), each (2, samples)."""
    n = int(SECONDS * RATE)
    t = np.arange(n) / float(RATE)
    voice = np.zeros(n)
    for a, b, _ in PHRASES:
        on = (t >= a) & (t < b)
        voice[on] = 0.35 * np.sin(2 * np.pi * (430 * t[on] + 11 * t[on] ** 2))
    rng = np.random.RandomState(4)
    band = np.zeros(n)
    beat = 60.0 / BPM
    for k in range(int(SECONDS / beat)):
        at, size = int(k * beat * RATE), int(0.09 * RATE)
        size = min(size, n - at)
        x = np.arange(size) / float(RATE)
        band[at:at + size] += 0.4 * np.exp(-x * 55) * rng.randn(size)
        if k % 4 == 0:
            band[at:at + size] += 0.5 * np.exp(-x * 25) * np.sin(
                2 * np.pi * 60 * x)
    for bar in range(int(SECONDS / (4 * beat)) + 1):
        on = (t >= bar * 4 * beat) & (t < (bar + 1) * 4 * beat)
        for f in ((220, 277, 330), (196, 247, 294))[bar % 2]:
            band[on] += 0.05 * np.sin(2 * np.pi * f * t[on])
    return tuple(np.stack([x, x * 0.9]).astype(np.float32)
                 for x in (voice, band))


def sung():
    """The words a transcriber would hear, each with its time."""
    out = []
    for a, b, text in PHRASES:
        words = text.split()
        step = (b - a) / len(words)
        for i, w in enumerate(words):
            out.append({"w": w, "start": round(a + i * step, 3),
                        "end": round(a + (i + 1) * step - 0.03, 3),
                        "score": 0.9})
    return out


class Flow(movies.Movies):
    def __init__(self, root, load):
        movies.Movies.__init__(self, root, load)
        self.voice, band = sounds()
        self.wave = np.clip(self.voice + band, -1, 1)
        write_wav(os.path.join(self.input, NAME), self.wave)
        self.node, self.routes = load("mv_node"), load("routes_mv")
        self.events, self.separated, self.listened = [], 0, 0
        self.count, self.heard, self.by = 0, [], {}
        self.stop_at = self.stop_movie = None
        self.before = self.sampling
        self.stopping = False

        mm = sys.modules["comfy.model_management"]
        mm.InterruptProcessingException = Stop

        def throw():
            if self.stopping:
                self.stopping = False       # as ComfyUI's own does
                raise Stop()
        mm.throw_exception_if_processing_interrupted = throw
        server = types.ModuleType("server")
        server.PromptServer = types.SimpleNamespace(
            instance=types.SimpleNamespace(send_sync=self.sent))
        sys.modules["server"] = server

        models = load("mv_models")
        models.path = lambda model_id: models.folder(model_id)
        load("mv_vocals").separate = self.separate
        load("mv_lyrics").transcribe = self.transcribe

    def sent(self, event, data):
        self.events.append(json.loads(json.dumps(data)))
        if self.stop_movie is not None and data.get("stage") == "movie" \
                and (data.get("fraction") or 0) > self.stop_movie:
            self.stop_movie, self.stopping = None, True

    # ---- the stand-ins ----
    def graph(self, st, graph):
        """What make_clip and run_upscale do with the workflow's graph."""
        assert graph["7"]["class_type"] == "MiniMaxH3MusicVideo", graph
        self.P.no_plugin_node(graph)
        assert "7" in self.P.upscale_graph(st, graph)

    def make_clip(self, st, graph=None, send=lambda **kw: None):
        self.graph(st, graph)
        return movies.Movies.make_clip(self, st, graph, send)

    def separate(self, wave, rate, device, report, check_):
        self.separated += 1
        report(0.5, "separating")
        check_()
        assert wave.shape == self.wave.shape and rate == RATE
        return self.voice.copy()

    def transcribe(self, stem, rate, language, spans, device, report, check_):
        self.listened += 1
        self.spans = spans
        for k in range(3):
            report(k / 2.0, "part %d" % k)
        like = np.corrcoef(stem[0], self.voice[0])[0, 1]
        return sung() if like > 0.99 else []

    def who(self, prompt):
        return self.now

    def sampling(self, st, s):
        """What the clip was given, before its take is written."""
        self.count += 1
        self.now = self.count
        track = self.S.prepare(s)
        self.heard.append((st, s, track, self.S.heard(track)))
        self.by[s["chain"], s["clip"]] = self.count
        if self.count == self.stop_at:
            raise Stop()                    # Stop, in the middle of sampling

    def up(self, st, graph=None, unique_id=None, clip=None, movie=False,
           send=None):
        self.graph(st, graph)
        self.now = self.by[st["chain_folder"], clip]
        send(stage="upscale", state="live", note="tile 1")
        return movies.Movies.up(self, st, graph, unique_id, clip, movie, send)

    # ---- the panel ----
    def plan(self):
        return self.J.load(self.id)

    def look(self):
        return self.routes.project_view(self.id)

    def ask(self, name, **body):
        """A POST of the panel: its body through JSON, the answer too."""
        data = json.loads(json.dumps(dict(
            body, id=self.id, revision=self.plan()["revision"])))
        return json.loads(json.dumps(self.routes.change(name, data)))

    def start(self, name, **patch):
        view = self.routes.create({"song": NAME, "name": name})
        self.id = view["plan"]["id"]
        self.ask("save", patch=patch)

    def run(self, kind, **job):
        """The panel's button: the node's own run with the job in it."""
        del self.events[:]
        self.calls, self.heard = [], []
        job = dict(job, kind=kind, project=self.id, request_id="r1",
                   revision=self.plan()["revision"])
        ui = json.dumps({"version": 1, "io_id": IO, "project": self.id,
                         "job": job})
        self.node.MiniMaxH3MusicVideo().run(ui, prompt={"7": {
            "class_type": "MiniMaxH3MusicVideo",
            "inputs": {"music_video_ui": ui}}}, unique_id="7")
        return self.events[-1]

    def sampled(self):
        """The ids of the shots the last run sampled, in order."""
        ids = {(r["chain"], r["clip"]): r["id"]
               for r in self.shots.layout(self.plan())}
        return [ids.get((s["chain"], s["clip"])) for _, s, _, _ in self.heard]

    def takes(self):
        return {k: (m["take"], m["take_made"], m["chain"], m["clip"])
                for k, m in self.J.load_progress(self.id)["shots"].items()}


TINY = {"source_type": "diffusion", "model_file": "h3.safetensors",
        "clip_file": "qwen.safetensors", "vae_file": "v.safetensors",
        "vae_audio_file": "a.safetensors", "width": 96, "height": 64,
        "steps": 4, "context_length": 5, "min_frames": 39, "max_frames": 141,
        "pace": "fast", "scale": "1x", "encoder_speed": "veryfast"}


def runs(rows):
    out = []
    for r in rows:
        if r["first"]:
            out.append([])
        out[-1].append(r["id"])
    return out


def analyse_checks(w):
    w.start("My Song!", settings=TINY, style="rainy neon streets",
            cast=[{"name": "singer.png", "role": "performer", "who": "Ann",
                   "note": "red jacket"},
                  {"name": "room.png", "role": "scene", "who": "",
                   "note": "a small club"}],
            song={"start": 30, "end": 630})
    end = w.run("analyse")
    plan = w.plan()
    check("analyse ends with a done event",
          end["final"] and end["state"] == "done" and end["io_id"] == IO
          and end["request_id"] == "r1" and not end["result"]["notes"], end)
    bar = [e["fraction"] for e in w.events if e.get("fraction") is not None]
    check("the progress bar never runs back", bar == sorted(bar)
          and len(bar) > 8 and bar[-1] == 1.0, bar)
    check("the voice was separated once and listened to once",
          (w.separated, w.listened) == (1, 1))
    stem = plan["stem"]
    got, rate = w.S.decode(stem["name"])
    check("the vocals file is in input/h3_music_video, sample for sample",
          stem["source"] == "separated"
          and stem["name"] == "h3_music_video/%s_vocals.wav"
          % plan["song"]["hash"][:16]
          and got.shape == w.wave.shape and rate == RATE
          and np.abs(got - w.voice).max() < 1e-3, stem)
    check("the singing was found for the transcriber", len(w.spans) >= 3
          and abs(w.spans[0][0] - 2.0) < 0.3, w.spans)
    a = plan["analysis"]
    beats = np.array(a["beats"]) * BPM / 60.0
    check("the beats are the song's", abs(a["tempo"] - BPM) < 2
          and np.median(np.abs(beats - np.round(beats))) < 0.05, a["tempo"])
    check("the lyrics became lines and text",
          len(plan["lyrics"]["lines"]) == len(PHRASES)
          and "lantern" in plan["lyrics"]["text"], plan["lyrics"]["text"])
    shots = plan["shots"]
    check("the shots cover the song from Start to End",
          shots[0]["start"] == 30 and shots[-1]["end"] == 630
          and len(shots) > 5, [(s["start"], s["end"]) for s in shots])
    text = " ".join(s["prompt"] for s in shots if s["sings"])
    check("sung words are in the prompts of the singing shots",
          "<d>[en]" in text and "lantern" in text)
    w.run("analyse")
    check("analysing again keeps the vocals, the words and the shots",
          (w.separated, w.listened) == (1, 1)
          and [s["id"] for s in w.plan()["shots"]] == [s["id"] for s in shots])


def edit_checks(w):
    # a run of three that sings, whatever build() made of the song
    for k in range(4):
        w.ask("edit", op={"op": "set", "id": w.plan()["shots"][k]["id"],
                          "fields": {"join": "continue" if k in (2, 3)
                                     else "cut"}})
    ids = [s["id"] for s in w.plan()["shots"]]
    if len(ids) > 4:
        w.ask("edit", op={"op": "set", "id": ids[4],
                          "fields": {"join": "cut"}})
    for i in ids[1:4]:
        w.ask("edit", op={"op": "set", "id": i,
                          "fields": {"sings": True, "show_singer": True}})
    view = w.ask("edit", op={"op": "set", "id": ids[0], "fields": {
        "sings": False, "show_singer": False, "action": "rain on glass"}})
    check("an edit writes its prompt again",
          "Rain on glass" in view["plan"]["shots"][0]["prompt"],
          view["plan"]["shots"][0]["prompt"])
    view = w.ask("edit", op={"op": "set", "id": ids[-1],
                             "fields": {"sound": "mix"}})
    # split and merge back
    s = max(view["plan"]["shots"][4:], key=lambda s: s["end"] - s["start"])
    n = len(view["plan"]["shots"])
    view = w.ask("edit", op={"op": "split", "id": s["id"],
                             "frame": (s["start"] + s["end"]) // 2})
    more = len(view["plan"]["shots"])
    at = [x["id"] for x in view["plan"]["shots"]].index(s["id"])
    view = w.ask("edit", op={"op": "merge",
                             "id": view["plan"]["shots"][at + 1]["id"]})
    check("a split shot can be merged back", more == n + 1
          and len(view["plan"]["shots"]) == n)
    check("there is a run of three", [ids[1:4]] == [
        r for r in runs(view["layout"]) if ids[1] in r], runs(view["layout"]))
    check("what the panel gets adds up", view["trouble"] == []
          and set(view["status"].values()) == {"missing"}
          and view["cost"]["kept_frames"] == 600
          and len(view["layout"]) == n, view["trouble"])
    text = "%s: the river" % view["plan"]["lyrics"]["text"]
    w.ask("save", patch={"lyrics": {"text": text.replace(
        "lantern", "candle"), "language": "en"}})
    plan = w.plan()
    word = next(x for x in plan["lyrics"]["words"] if x["w"] == "candle")
    old = next(x for x in sung() if x["w"] == "lantern")
    check("a corrected word keeps its time and reaches the prompt",
          abs(word["start"] - old["start"]) < 0.05
          and any("candle" in s["prompt"] for s in plan["shots"]), word)
    said = raises(ValueError, w.run, "render", shots="all")
    check("nothing renders before the list is approved",
          "not approved" in said and w.count == 0
          and w.events[-1]["state"] == "error"
          and "not approved" in w.look()["progress"]["last_error"]["text"],
          said)
    view = w.ask("approve")
    check("approving keeps the revision",
          view["plan"]["approved"] == view["plan"]["revision"])


def heard_checks(w, tag, heard):
    """What H3 was given: the vocals, the mix or silence, at the clip's own
    place, with the untouched song as the sound it delivers."""
    plan = w.plan()
    rows = {(r["chain"], r["clip"]): r for r in w.shots.layout(plan)}
    shots = {s["id"]: s for s in plan["shots"]}
    stem = w.S.decode(plan["stem"]["name"])[0]
    song = w.S.decode(NAME)[0]
    kinds, wrong = set(), []
    pictures = {True: ["singer.png", "room.png"], False: ["room.png"]}
    for st, s, track, (wave, rate) in heard:
        r = rows[s["chain"], s["clip"]]
        shot = shots[r["id"]]
        want = "mix" if shot["sound"] == "mix" else "vocals" \
            if shot["sings"] and shot["show_singer"] else "silence"
        kinds.add(want)
        given = w.S.cut(wave, rate, track["at"], s["frames"] / 24.0)
        source = {"mix": song, "vocals": stem,
                  "silence": np.zeros((2, 0), np.float32)}[want]
        ok = (abs(track["at"] - r["at"] / 24.0) < 1e-6
              and s["frames"] == r["sampled"]
              and np.array_equal(given, w.S.cut(source, RATE, r["at"] / 24.0,
                                                r["sampled"] / 24.0))
              and np.array_equal(track["wave"], song)
              # as make_clip reads them, not as they were sent
              and s["mode"] == w.P.reg.MODE_REF
              and [i["name"] for i in s["refs"]["ref_images"]]
              == pictures[bool(shot["show_singer"])])
        if not ok:
            wrong.append((r["id"], want))
    check("%s: each clip hears the right sound at its place" % tag,
          not wrong and heard, wrong)
    return kinds


def movie_checks(w, tag, upscaled=False, start=30, total=600):
    end = w.run("movie", upscaled=upscaled)
    out = end["result"]
    path = os.path.join(w.root, "output", *out["subfolder"].split("/"),
                        out["filename"])
    shows, _, wave, off, fps, even = movies.movie_of(path)
    plan = w.plan()
    rows = w.shots.layout(plan)
    hold = plan["settings"]["context_length"] if upscaled else 0
    want = []
    for k, r in enumerate(rows):
        after = None if r["last_in_run"] else rows[k + 1]
        for f in range(r["start"], r["end"]):
            by = after if after and f >= r["end"] - hold else r
            want.append((2 * f, w.by[by["chain"], by["clip"]]))
    check("%s: %d frames, each from its shot's clip in use, at its place in "
          "the song" % (tag, total),
          shows == want and out["frames"] == total == len(shows) and even
          and fps == 24 and w.view.probe(path)["frames"] == total,
          (len(shows), len(want), [(k, a, b) for k, (a, b) in enumerate(
              zip(shows, want)) if a != b][:4]))
    a = int(round(start / 24.0 * RATE))
    song = w.wave[:, a:a + int(round(total / 24.0 * RATE))]
    voice = w.voice[:, a:a + song.shape[1]]
    late, like = movies.lag(song[0], wave[0])
    _, sang = movies.lag(voice[0], wave[0])
    check("%s: it plays the original mix, in time" % tag,
          abs(late + off * RATE) < 0.025 * RATE and like > 0.98
          and like > sang + 0.05, (late, off, like, sang))
    check("%s: the panel lists it" % tag, w.look()["movies"][0]["filename"]
          == out["filename"] and w.look()["movies"][0]["upscaled"] is upscaled)
    return out


def render_checks(w):
    rows = w.shots.layout(w.plan())
    ids = [r["id"] for r in rows]
    w.stop_at = 3                   # inside the run of three, its clip 2
    try:
        w.run("render", shots="all")
        stopped = False
    except Stop:
        stopped = True
    w.stop_at = None
    first, progress = list(w.heard), w.J.load_progress(w.id)
    check("Stop ends the job as stopped, not as an error",
          stopped and w.events[-1]["state"] == "stopped"
          and w.events[-1]["final"] and progress["last_error"] is None
          and progress["running"] is None, w.events[-1])
    check("the shots finished before it are kept",
          sorted(progress["shots"]) == sorted(ids[:2])
          and w.look()["status"][ids[1]] == "done", progress["shots"].keys())
    said = raises(ValueError, w.run, "movie")
    check("no movie with shots missing, and it names them",
          "not rendered" in said and "3" in said, said)
    kept = w.takes()
    end = w.run("render", shots="all")
    check("the next run makes only the rest, in order",
          w.sampled() == ids[2:] and end["result"]["made"] == ids[2:],
          (w.sampled(), ids))
    now = w.takes()
    check("and leaves the finished ones alone",
          all(now[k] == kept[k] for k in kept))
    check("every shot is done", set(w.look()["status"].values()) == {"done"},
          w.look()["status"])
    kinds = heard_checks(w, "render", first[:2] + w.heard)
    check("vocals, the mix and silence were all used",
          kinds == {"vocals", "mix", "silence"}, kinds)
    told = [e for e in w.events if e.get("stage") == "shot"]
    check("the panel hears about every shot", [e["shot"] for e in told]
          == ids[2:] and told[-1]["n"] == told[-1]["of"] == len(ids) - 2)
    end = w.run("render", shots="all")
    check("rendering again makes nothing", w.heard == []
          and end["result"]["made"] == [])
    movie_checks(w, "movie")
    folder = os.path.join(w.root, "output", "Nexus", "MusicVideo",
                          w.id, "movie")
    had, listed = sorted(os.listdir(folder)), w.look()["movies"]
    w.stop_movie = 0.3
    try:
        w.run("movie")
        stopped = False
    except Stop:
        stopped = True
    w.stop_movie, w.stopping = None, False
    check("Stop ends a movie as stopped", stopped
          and w.events[-1]["state"] == "stopped" and w.events[-1]["final"]
          and w.look()["progress"]["last_error"] is None, w.events[-1])
    check("and leaves nothing behind", sorted(os.listdir(folder)) == had
          and had and w.look()["movies"] == listed,
          (had, sorted(os.listdir(folder))))


def redo_checks(w):
    ids = [r["id"] for r in w.shots.layout(w.plan())]
    kept = w.takes()
    # what Redo does: a new seed, approved again, that shot alone
    w.ask("edit", op={"op": "set", "id": ids[2], "fields": {"seed": 4242}})
    w.ask("approve")
    w.run("render", shots=[ids[2]])
    check("Redo makes that one shot, with its new seed",
          w.sampled() == [ids[2]] and w.heard[0][1]["seed"] == 4242)
    status = w.look()["status"]
    check("only the shot carried on from it is out of date",
          {k for k, v in status.items() if v != "done"} == {ids[3]}, status)
    w.run("render", shots="all")
    now = w.takes()
    check("Render then makes only the later shot of that run",
          w.sampled() == [ids[3]]
          and all(now[k] == kept[k] for k in ids if k not in ids[2:4]))


def move_checks(w):
    plan = w.plan()
    old = {r["id"]: r for r in w.shots.layout(plan)}
    ids = list(old)
    k = next(k for k in range(5, len(ids)) if old[ids[k]]["first"]
             and old[ids[k]]["kept"] > 34 and old[ids[k - 1]]["kept"] > 34)
    at = old[ids[k]]["start"] + 9
    view = w.ask("edit", op={"op": "move", "id": ids[k], "start": at})
    new = {r["id"]: r for r in view["layout"]}
    check("the cut moved", new[ids[k]]["start"] == at
          and view["plan"]["approved"] is None and list(new) == ids)
    want, again = [], False
    for r in new.values():
        o = old[r["id"]]
        have = o["sampled"] - (0 if o["first"] else 5)
        need = r["kept"] + (r["head"] if r["first"] else 0)
        bad = any(o[x] != r[x] for x in ("chain", "clip", "at", "head")) \
            or have < need or (not r["last_in_run"]
                               and o["sampled"] != r["sampled"])
        again = bad or (again and not r["first"])
        if again:
            want.append(r["id"])
    said = raises(ValueError, w.run, "movie")
    names = [str(ids.index(i) + 1) for i in want]
    check("the movie refuses the moved shots by name",
          "changed since rendered" in said and all(n in said for n in names),
          (said, names))
    w.ask("approve")
    kept = w.takes()
    w.run("render", shots="all")
    now = w.takes()
    check("only the shots the cut touches are made again",
          w.sampled() == want and ids[k] in want and len(want) < 4
          and all(now[i] == kept[i] for i in ids if i not in want),
          (w.sampled(), want))
    heard_checks(w, "after the move", w.heard)
    movie_checks(w, "movie after redo and move")
    w.run("upscale")
    check("upscale takes every shot", w.events[-1]["result"]["made"] == ids)
    movie_checks(w, "upscaled movie", upscaled=True)


def geiru_checks(w):
    """The same with Geiru drop on, where a clip loses 17 frames at its end."""
    w.start("geiru", settings=dict(TINY, geiru_drop=True),
            song={"start": 0, "end": 240})
    w.run("analyse")
    check("a second project of the same song uses the same vocals file",
          w.separated == 1)
    ids = [s["id"] for s in w.plan()["shots"]]
    w.ask("edit", op={"op": "set", "id": ids[1],
                      "fields": {"join": "continue"}})
    w.ask("approve")
    w.run("render", shots="all")
    check("Geiru drop: every shot is done, a run of two among them",
          set(w.look()["status"].values()) == {"done"}
          and max(map(len, runs(w.look()["layout"]))) > 1)
    movie_checks(w, "Geiru drop", start=0, total=240)
    w.run("upscale")
    # the held frames and the drop both come from the next clip
    end = w.run("movie", upscaled=True)
    check("Geiru drop: the upscaled movie has every frame",
          end["result"]["frames"] == 240, end)


def typed_checks(w):
    """Lyrics typed before the song was analysed have no times yet."""
    w.start("typed", settings=TINY)
    text = "\n".join(p[2] for p in PHRASES)
    w.ask("save", patch={"lyrics": {"text": text.replace("water", "watr")}})
    w.ask("save", patch={"lyrics": {"text": text}})       # a typo put right
    w.listened = 0
    w.run("analyse")
    ly, vocal = w.plan()["lyrics"], w.plan()["analysis"]["vocal"]
    out = [x for x in ly["words"] if not any(
        a - 0.1 <= x["start"] and x["end"] <= b + 0.1 for a, b in vocal)]
    check("typed lyrics are kept, and the song is listened to for their times",
          ly["text"] == text and w.listened == 1)
    heard = [x for x in ly["words"] if x["score"] > 0]
    check("every typed word gets the time it was heard at",
          len(heard) == len(ly["words"]) == len(text.split()), ly["words"][:4])
    w.run("analyse")
    check("and is not listened to again", w.listened == 1)
    sang = sum(min(b, p[1]) - max(a, p[0]) for a, b in vocal for p in PHRASES
               if min(b, p[1]) > max(a, p[0]))
    check("and are placed where there is singing", not out
          and sum(b - a for a, b in vocal) < sang + 2.5, (out[:4], vocal))


def language_checks(w):
    """Words heard in the wrong language are heard again."""
    w.start("language", settings=TINY)
    w.listened = 0
    w.run("analyse")
    text = w.plan()["lyrics"]["text"]
    w.run("analyse")
    check("a second analyse does not listen again", w.listened == 1)
    w.ask("save", patch={"lyrics": {"text": text, "language": "fr"}})
    w.run("analyse")
    ly = w.plan()["lyrics"]
    check("another language does", w.listened == 2 and ly["heard"] == "fr"
          and ly["text"] == text, ly)
    mine = text.replace(text.split()[1], "Mine", 1)
    w.ask("save", patch={"lyrics": {"text": mine, "language": "en"}})
    w.run("analyse")
    ly = w.plan()["lyrics"]
    check("and keeps what the user corrected", w.listened == 3
          and ly["text"] == mine and ly["heard"] == "en", ly["text"][:80])


def own_checks(w):
    """The user's own vocals file, at another rate and a little shorter."""
    from scipy.signal import resample_poly
    own = resample_poly(w.voice, 160, 147, axis=1)[:, :-12000]    # 48000 Hz
    path = os.path.join(w.input, "my vocals.wav")
    write_wav(path, np.clip(own, -1, 1), 48000)
    with open(path, "rb") as f:
        before = f.read()
    w.separated = 0
    w.start("own", settings=TINY,
            stem={"source": "file", "name": "my vocals.wav"})
    w.run("analyse")
    stem = w.plan()["stem"]
    got, rate = w.S.decode(stem["name"])
    n = got.shape[1] - int(0.3 * RATE)
    check("your own vocals file is used, fitted to the song",
          w.separated == 0 and stem["source"] == "file" and rate == RATE
          and got.shape == w.wave.shape
          and np.abs(got[:, :n] - w.voice[:, :n]).mean() < 5e-3, stem)
    with open(path, "rb") as f:
        check("and is left as it was", f.read() == before)
    w.run("analyse")
    check("analysing again keeps it", w.plan()["stem"] == stem)
    write_wav(path, own[:, :48000 * 9], 48000)
    w.start("short", settings=TINY,
            stem={"source": "file", "name": "my vocals.wav"})
    said = raises(ValueError, w.run, "analyse")
    check("vocals of another recording are refused",
          "vocals of this same recording" in said, said)


def main(root):
    load = install(root)
    w = Flow(root, load)
    for part in (analyse_checks, edit_checks, render_checks, redo_checks,
                 move_checks, geiru_checks, typed_checks, language_checks,
                 own_checks):
        part(w)
    print()
    print("FAILED: %s" % ", ".join(FAILS) if FAILS
          else "All music video flow checks pass.")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        main(folder)
