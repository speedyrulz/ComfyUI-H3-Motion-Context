"""Sharing a job's shots between several GPUs (mv_farm.py and the two jobs in
mv_render.py): who makes what and when, what comes back, and what happens
when a worker fails, is lost, or the user steps in.

The master runs here, the workers are other Pythons with folders of their
own that serve the real routes over HTTP (_mv_worker_test.py). The project,
the takes and the scheduler are the real code; only the sampling and Chain
Upscale's pictures are stand-ins, whose files say what they were made from.
Nothing here depends on how fast a shot is: a worker stands still until it
is told to go on.

    python tests/_mv_farm_test.py
"""

import contextlib
import errno
import faulthandler
import gc
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import types
import uuid
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "h3test_mv_worker_test", os.path.join(HERE, "_mv_worker_test.py"))
wt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = wt
_spec.loader.exec_module(wt)
base, check, raises, sha = wt.base, wt.check, wt.raises, wt.sha

CUT, ON = "cut", "continue"
# a run of three, two single shots, a run of two
CUTS = [(0, CUT, {}), (60, ON, {}), (110, ON, {}),
        (180, CUT, {"sings": False, "show_singer": False}),
        (240, CUT, {"sound": "mix"}), (300, CUT, {}), (365, ON, {})]
TWO = [(0, CUT, {}), (60, CUT, {"sound": "mix"})]
RUNS = {"s1": None, "s2": "s1", "s3": "s2", "s4": None, "s5": None,
        "s6": None, "s7": "s6"}


class Master(wt.Maker):
    """The master, with everything the tests look at."""

    def __init__(self, root, load):
        super().__init__(root, load)
        base.World.__init__(self, root, load)
        wt.Maker.__init__(self, root, load)
        self.calls = []
        self.F, self.M = load("mv_farm"), load("mv_movie")
        self.W = load("mv_worker")
        self.found = None
        self.previews = []
        server = types.SimpleNamespace(
            client_id="tab1", send_sync=lambda event, data, sid=None:
            self.previews.append((event, data, sid)))
        self.server = server
        sys.modules["server"] = types.ModuleType("server")
        sys.modules["server"].PromptServer = types.SimpleNamespace(
            instance=server)
        self.F.POLL = self.F.WAIT = 0.01
        self.F.AGAIN = 0.05
        self.F.LOST_ELSE, self.F.LOST = 1.0, {"cloud": 1.0}
        self.F.JOIN = 10.0
        self.R._clean_up = lambda: None
        self.on = lambda e: None
        self.gate = None

    def use(self, *workers, master=True, problems=(), **urls):
        """Distributed's answer. No workers and master=None: it is not
        installed."""
        if master is None:
            self.server.__dict__.pop("distributed_participants", None)
            return
        listed = [{"id": str(k), "name": "GPU %s" % "AB"[k], "type": "local",
                   "url": w if isinstance(w, str) else w.url}
                  for k, w in enumerate(workers)]
        self.server.distributed_participants = lambda: {
            "api": 1, "master": master, "workers": listed,
            "problems": list(problems)}

    def project(self, cuts, settings=None, **song):
        """The song ends 60 frames after the last cut, so that no shot is
        too long."""
        return super().project(cuts, settings, **dict(
            {"end": cuts[-1][0] + 60 - cuts[0][0]}, **song))

    def job(self, kind="render", shots="all", gpus="all", error=None):
        """One job from the node's side, with every event kept."""
        self.events, plan = [], self.J.load(self.id)
        del self.previews[:], self.log[:], self.calls[:]

        def send(**fields):
            e = json.loads(json.dumps(fields, default=str))
            self.events.append(e)
            self.on(e)
        ctx = {"prompt_id": "p1", "request_id": "r1", "gpus": gpus}
        self.error = None
        try:
            if kind == "render":
                return self.R.render(self.id, shots, plan["revision"],
                                     {"g": {}}, send, ctx)
            return self.R.upscale(self.id, {"g": {}}, "9", send, ctx,
                                  shots, plan["revision"])
        except (Exception, base.Interrupted) as e:
            self.error = e
            if error is None:
                raise
            return None
        finally:
            self.on = lambda e: None

    def spans(self):
        """{shot: (place of its start, place of its end, its GPU)} in the
        order of the events."""
        out = {}
        for k, e in enumerate(self.events):
            if e.get("stage") in ("render", "upscale") and e.get("shot") \
                    and e["state"] == "live" and e["shot"] not in out:
                out[e["shot"]] = [k, None, e["gpu"]]
            if e.get("stage") == "shot" and e["state"] == "done":
                out.setdefault(e["shot"], [k, None, e["gpu"]])[1] = k
                out[e["shot"]][2] = e["gpu"]
        return out

    def row(self, shot):
        return next(r for r in self.R.rows_of(self.J.load(self.id))
                    if r["id"] == shot)

    def files(self, shot):
        """(latent, video, join sound) of the shot's take in use."""
        chain, clip = self.slot(shot)
        entry = self.R._picked(chain, clip)[1]
        video = os.path.join(self.view.takes_dir(chain, clip),
                             "take_%03d.mp4" % entry["take"])
        return self.R._slot(chain, clip), video, self.view.join_path(video)

    def right(self, shot):
        """Whether the clip was made from the master's own files, and lies
        there as its worker made it."""
        plan = self.J.load(self.id)
        row, entry = self.row(shot), None
        latent, video, join = self.files(shot)
        chain, clip = row["chain"], row["clip"]
        entry = self.R._picked(chain, clip)[1]
        with open(video, encoding="utf-8") as f:
            got = json.load(f)
        st = self.R.state_for(plan, row, self.shot(plan, shot),
                              self.R.rows_of(plan))
        want = dict(self.told(st, clip), at=round(row["at"] / 24.0, 6))
        slot = os.path.join(self.view.takes_dir(chain, clip),
                            "take_%03d.safetensors" % entry["take"])
        return got == want and os.path.isfile(join) \
            and entry["song"] == "song.wav" and sha(slot) == sha(latent) \
            and entry["prompt"] == "turbo style, " + st["user_prompt"]

    def temp(self):
        return [n for n in os.listdir(os.path.join(self.root, "output"))
                if n.startswith(".nexus-")]


def in_order(m):
    """No shot started before the one it carries on from was done."""
    s = m.spans()
    return all(s[b][0] > s[a][1] for b, a in RUNS.items()
               if a and b in s and a in s)


def on(m, when, do):
    """Calls do(event) once, at the first event that fits."""
    seen = []

    def look(e):
        if not seen and when(e):
            seen.append(1)
            do(e)
    m.on = look


@contextlib.contextmanager
def this_pc_first(m):
    """The workers answer once this PC has its first shot. Who is first is
    chance: a busy computer can be slower than a worker."""
    greet = m.F.Farm._greet

    def later(farm, gpu):
        with farm.lock:
            while not (farm.attempt or farm.closed):
                farm.lock.wait(0.02)
        return greet(farm, gpu)
    m.F.Farm._greet = later
    try:
        yield
    finally:
        m.F.Farm._greet = greet


def starts(shot, gpu=None):
    return lambda e: e.get("shot") == shot and e.get("stage") == "sample" \
        and (gpu is None or e["gpu"] == gpu)


# ---------------------------------------------------------------------------

def share_checks(m, a, b):
    m.project(CUTS, {"geiru_drop": True})
    m.use(a, b)
    for w in (a, b):
        w.reset()
        w.set(hold=["*"])
    let_go = threading.Event()
    got = {}

    def hook(what, st, send):
        """The master stands still too, until all three are at work."""
        if not let_go.is_set():
            check("the master's own first shot is the start of the longest "
                  "run", st["user_prompt"] == "prompt 1", st["user_prompt"])
            for w in (a, b):
                w.until(lambda s: any(e[0] == "start" for e in s["log"]))
            got["mark"] = m.J.load_progress(m.id)["running"]
            got["running"] = m.events[-1]["running"]
            for w in (a, b):
                w.set(hold=[])
            let_go.set()
    m.hook = hook
    with this_pc_first(m):
        out = m.job()
    m.hook = lambda what, st, send: None
    run, mark = got["running"], got["mark"]
    check("three cuts are made at the same time, the longest runs first",
          {r["shot"] for r in run} == {"s1", "s6", "s5"} or
          {r["shot"] for r in run} == {"s1", "s6", "s4"}, run)
    check("each on its own GPU, with a number of its own",
          {r["gpu"] for r in run} == {"This PC", "GPU A", "GPU B"}
          and len({r["attempt"] for r in run}) == 3, run)
    check("the running mark lists them all for a panel opened now",
          mark["shot"] == "s1" and mark["gpus"] == 3 and mark["done"] == 0
          and [j["shot"] for j in mark["jobs"]] == [r["shot"] for r in run]
          and mark["prompt_id"] == "p1" and mark["of"] == 7, mark)
    spans = m.spans()
    check("no shot starts before the one it carries on from is done",
          in_order(m) and len(spans) == 7, spans)
    check("every shot is done and counts as current",
          set(m.status().values()) == {"done"}, m.status())
    check("every clip is made from the master's own files, on any GPU",
          all(m.right(s) for s in RUNS),
          [s for s in RUNS if not m.right(s)])
    theirs = {e[2] for w in (a, b) for e in w.set()["made"]}
    away = [s for s, v in spans.items() if v[2] != "This PC"]
    check("and is byte for byte what the worker made", away and all(
        sha(m.files(s)[0]) in theirs for s in away), away)
    check("the answer counts the shots of every GPU",
          sum(out["gpus"].values()) == 7 and out["made"] == list(RUNS)
          and out["notes"] == [] and set(out["gpus"]) <= {
              "This PC", "GPU A", "GPU B"} and len(out["gpus"]) == 3, out)
    fields = {"shot", "n", "of", "fraction", "attempt", "preview", "stage",
              "state", "gpu", "running", "done", "gpus", "left_out"}
    about = [e for e in m.events if e.get("shot")]
    check("every event says all that the panel needs",
          all(fields <= set(e) for e in about),
          [fields - set(e) for e in about if not fields <= set(e)][:2])
    ends = [e for e in about if e["stage"] == "shot"]
    check("a finished shot says how long it took, on which GPU",
          all(e["seconds"] >= 0 and e["gpu"] == spans[e["shot"]][2]
              for e in ends) and [e["done"] for e in ends]
          == list(range(1, 8)) and ends[-1]["fraction"] == 1.0
          and ends[-1]["running"] == [], ends[-1])
    tags = {p[1]["node_id"]: p for p in m.previews}
    numbers = {"h3mv-r1-%d" % e["attempt"]: e["shot"] for e in about}
    check("the workers' previews reach the tab that started the job, with "
          "the number of their shot", tags and all(
              p[0] == "kj_preview_override" and p[2] == "tab1"
              and p[1]["image"] == "prompt " + numbers[t][1:]
              for t, p in tags.items()), list(tags))
    p = m.J.load_progress(m.id)
    check("nothing is left running, no file is left over",
          p["running"] is None and p["last_error"] is None
          and m.temp() == [], (p["running"], m.temp()))
    for w in (a, b):
        w.until(lambda s: s["queue"] == [0, 0])
        end = time.monotonic() + 10
        home = os.path.join(w.root, "output", "Nexus", "_worker")
        while os.listdir(home) != ["blobs"] and time.monotonic() < end:
            time.sleep(0.01)
        check("the worker keeps the files it was sent, not the shots",
              os.listdir(home) == ["blobs"], os.listdir(home))
    m.job()
    check("a second press makes nothing", m.events[-1]["of"] == 0)

    # both kinds of note stay: the same shot counts as current without it
    os.remove(os.path.join(m.J.project_dir(m.id), "progress.json"))
    check("the note in the take says so too",
          set(m.status().values()) == {"done"}, m.status())


def follow_checks(m, a, b):
    """One run, whose shots go to whoever is free: here never the same GPU
    twice, because the other one is busy."""
    m.project([(0, CUT, {}), (60, ON, {}), (110, ON, {})])
    m.use(a, b, master=False)
    a.reset(), b.reset()
    b.set(foreign=True)
    b.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
    b.until(lambda s: s["queue"] == [1, 0])

    def turn(e):
        if e["stage"] == "shot" and e["shot"] == "s1":
            # from now on A is busy, and B is free
            a.set(foreign=True)
            a.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
            b.set(foreign=False)
    m.on = turn
    out = m.job()
    a.set(foreign=False)
    spans = m.spans()
    check("a worker with work of its own gets no shot until it is free",
          [spans[s][2] for s in ("s1", "s2")] == ["GPU A", "GPU B"], spans)
    check("a shot that carries on over there gets the clips before it",
          m.right("s2") and m.right("s3") and in_order(m), spans)
    check("a master that does not take part makes no shot",
          m.calls == [] and "This PC" not in out["gpus"], out)
    a.until(lambda s: s["queue"] == [0, 0])


def plain_checks(m, a):
    """Without workers everything is as before."""
    for text, setup, gpus in (
            ("Distributed is not installed", dict(master=None), "all"),
            ("only this PC was asked for", dict(), "this"),
            ("no worker is switched on", dict(master=True), "all")):
        m.project(CUTS)
        a.reset()
        m.use(*([a] if gpus == "this" else []), **setup)
        out = m.job(gpus=gpus)
        check(text + ": this PC makes every shot in the list's order",
              m.made() == ["prompt %d" % k for k in range(1, 8)]
              and out["gpus"] == {"This PC": 7} and out["notes"] == []
              and all(len(e["running"]) <= 1 and e["gpus"] == 1
                      for e in m.events) and a.set()["log"] == [],
              (m.made(), out))
    m.project(TWO)
    m.use(master=False)
    out = m.job()
    check("a master that does not take part works when nobody else is there",
          out["gpus"] == {"This PC": 2}, out)


def out_checks(m, a, b):
    """Workers that cannot be used, and why."""
    cases = [
        ("another version", dict(version="0.9"), dict(version="1.4.0"),
         "version 0.9"),
        ("a missing model", dict(models={"h3.safetensors": None}),
         dict(models={"h3.safetensors": 7}),
         "model h3.safetensors is not there"),
        ("another file with the same name",
         dict(models={"turbo.safetensors": 9}),
         dict(models={"turbo.safetensors": 7}), "is another file there"),
        ("the master itself", dict(instance=m.W.INSTANCE),
         dict(instance=uuid.uuid4().hex), "this PC's own"),
    ]
    now = m.W.VERSION
    # the first answer takes seconds (it loads torch, which a real ComfyUI has
    # done long before), and this PC would have made both shots by then
    a.ask(wt.WORKER + "hello")
    for text, wrong, fine, word in cases:
        if "version" in fine:
            fine["version"] = now
        m.project(TWO)
        a.reset()
        a.set(**wrong)
        m.use(a)
        out = m.job()
        listed = m.F.gpus(m.id)
        a.set(**fine)
        check("%s: left out, with the reason, and this PC makes the shots"
              % text, out["gpus"] == {"This PC": 2} and "GPU A was not used"
              in out["notes"][0] and word in out["notes"][0], out["notes"])
        g = listed["gpus"]
        check("the panel's list says the same", g[0]["state"] == "ready"
              and g[1]["state"] == "out" and word in g[1]["why"], g)
    m.project(TWO, {"patches": {"sparse": {"enabled": True}}})
    a.set(nodes=["BlockSparseAttention"])
    kept = set(wt.NODES)
    m.use(a, master=False)
    out = m.job()
    wt.NODES.clear()
    wt.NODES.update(kept)
    check("a speed patch that only runs there leaves a worker out",
          "sparse runs only there" in out["notes"][0], out["notes"])
    m.use(b, b)
    out = m.job(shots=["s1"])
    check("the same ComfyUI listed twice is used once", any(
        "same ComfyUI" in n for n in out["notes"]) or out["gpus"]
        == {"This PC": 1}, out)
    m.use(b, problems=[{"name": "Old one", "text": "it has no address"}])
    out = m.job(shots=["s1"])
    check("what Distributed itself says about a worker is passed on",
          any("Old one was not used: it has no address" in n
              for n in out["notes"]), out["notes"])
    got = m.F.gpus(m.id)
    check("also in the panel's list", got["installed"] and got["master"]
          and [(g["name"], g["type"], g["state"]) for g in got["gpus"]]
          == [("This PC", "master", "ready"), ("GPU A", "local", "ready"),
              ("Old one", "remote", "out")], got)
    b.set(foreign=True)
    b.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
    b.until(lambda s: s["queue"] == [1, 0])
    # somebody takes the call and hangs up at once
    import socketserver
    mute = socketserver.TCPServer(("127.0.0.1", 0),
                                  socketserver.BaseRequestHandler)
    threading.Thread(target=mute.serve_forever, daemon=True).start()
    m.use(b, "http://127.0.0.1:%d" % mute.server_address[1], master=False)
    got = m.F.gpus(m.id)
    mute.shutdown()
    b.set(foreign=False)
    check("busy, offline, and a master that is switched off",
          [g["state"] for g in got["gpus"]] == ["out", "busy", "offline"]
          and all(g["why"] for g in got["gpus"][::2]), got)
    m.use(master=None)
    check("without Distributed only this PC is listed", m.F.gpus(m.id)
          == {"installed": False, "master": True, "gpus": [
              {"id": "master", "name": "This PC", "type": "master",
               "state": "ready", "why": ""}]})
    b.until(lambda s: s["queue"] == [0, 0])


def login_checks(m, a):
    """An address with a login in it: used, never shown."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    heads = []

    class Door(BaseHTTPRequestHandler):
        def do_GET(self):
            heads.append(self.headers.get("Authorization"))
            self.send_response(302 if len(heads) > 1 else 401)
            self.send_header("Location", a.url + "/queue")
            self.end_headers()

        def log_message(self, *args):
            pass
    door = HTTPServer(("127.0.0.1", 0), Door)
    threading.Thread(target=door.serve_forever, daemon=True).start()
    url = "http://me:p%%40ss@127.0.0.1:%d" % door.server_port
    logged = []

    class Keep(base.sys.modules["logging"].Handler):
        def emit(self, record):
            logged.append(record.getMessage())
    keep = Keep()
    m.F.log.addHandler(keep)
    m.project(TWO)
    m.use(url, "http://me:p%40ss@bad host:x")
    out = m.job()
    said = json.dumps([out, m.events, m.F.gpus(m.id), logged])
    m.F.log.removeHandler(keep)
    door.shutdown()
    check("the login is sent as a header", heads[0] == "Basic bWU6cEBzcw==",
          heads)
    check("and is in no event, note, list or log line", "wants a login"
          in said and "p%40ss" not in said and "p@ss" not in said
          and "me:" not in said and "127.0.0.1" not in said, said[-600:])
    check("another address the worker names is not followed",
          len(heads) == 2 and a.set()["log"] is not None, heads)


def fail_checks(m, a, b):
    m.project(TWO)
    a.reset(), b.reset()
    a.set(fail={"prompt 1": 1, "prompt 2": 1})
    m.use(a, master=False)
    out = m.job()
    p = m.J.load_progress(m.id)
    check("a shot that fails with nobody else to try it is left out, with "
          "its reason, the shot and the GPU",
          out["failed"] == [{"shot": "s1", "text": p["failed"]["s1"]["text"]}]
          and out["notes"][0] == "Shot 1 failed on GPU A: the graphics card "
          "has no memory left" and list(p["failed"]) == ["s1"]
          and p["last_error"] is None and p["running"] is None, (out, p))
    check("the second failure puts the worker out, and this PC makes that "
          "shot", out["gpus"] == {"This PC": 1} and m.right("s2")
          and "in a row" in out["notes"][-1], out)

    m.project([(0, CUT, {})])
    a.reset()
    a.set(fail={"prompt 1": 1})
    b.set(foreign=True)     # so that A is asked first
    b.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
    b.until(lambda s: s["queue"] == [1, 0])
    on(m, lambda e: e.get("gpu") == "GPU A",
       lambda e: b.set(foreign=False))
    m.use(a, b, master=False)
    out = m.job()
    check("a shot that fails on one worker is made on another", out["gpus"]
          == {"GPU B": 1} and m.right("s1")
          and m.J.load_progress(m.id)["last_error"] is None, out)

    # twice: on both workers
    m.project([(0, CUT, {})])
    a.reset(), b.reset()
    a.set(fail={"prompt 1": 5}), b.set(fail={"prompt 1": 5})
    m.job(error=True)
    tried = [w.set()["log"] for w in (a, b)]
    check("two failures end the job; no third try", "no memory left"
          in str(m.error) and sum(e[0] == "start" for log in tried
                                  for e in log) == 2, (m.error, tried))

    # the master fails, a worker makes it; a shot being made is finished
    m.project(CUTS[:2])
    a.reset(), b.reset()
    count = []

    def bad(what, st, send):
        count.append(st["user_prompt"])
        raise RuntimeError("out of memory here")
    m.hook = bad
    m.use(a)
    b.reset()
    out = m.job()
    check("a shot that fails on this PC is made by a worker",
          out["gpus"].get("GPU A") == 2 and "prompt 1" in count
          and m.right("s1") and m.right("s2") or out["gpus"]
          == {"GPU A": 2}, (out, count))
    m.hook = lambda what, st, send: None

    # the last try is this PC's own
    m.project([(0, CUT, {}), (60, CUT, {})])
    a.reset(), b.reset()
    a.set(fail={"prompt 1": 5, "prompt 2": 5})
    b.set(fail={"prompt 1": 5, "prompt 2": 5})
    m.use(a, b)
    out = m.job()
    check("when workers fail, this PC makes the last try",
          out["gpus"] == {"This PC": 2} and all(m.right(s) for s in (
              "s1", "s2")), out)


def memory_checks(m, a):
    """What a shot held that failed here is free for the next ones."""
    class Tensor:
        pass
    m.project([(0, CUT, {})])
    a.reset()
    a.set(foreign=True)     # so that this PC is the first to try
    a.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
    a.until(lambda s: s["queue"] == [1, 0])
    held, alive = [], []

    def deeper():
        latent = Tensor()
        held.append(weakref.ref(latent))
        raise MemoryError("out of memory here")

    def bad(what, st, send):
        pictures = Tensor()
        held.append(weakref.ref(pictures))
        a.set(foreign=False)
        try:
            deeper()
        except MemoryError as e:
            raise RuntimeError("no room") from e

    def look(e):
        if e.get("gpu") == "GPU A" and not alive:
            gc.collect()
            alive.append([r() is not None for r in held])
    m.hook, m.on = bad, look
    m.use(a)
    out = m.job()
    m.hook = lambda what, st, send: None
    check("a shot that failed on this PC lets go of its tensors while "
          "another GPU makes it", out["gpus"] == {"GPU A": 1}
          and alive == [[False, False]], (out, alive))

    f = m.F.Farm(types.SimpleNamespace(todo=[], kind="upscale",
                                       label=str), {}, None)
    f._end = f._fail = lambda *a: None
    try:
        bad(None, None, None)
    except RuntimeError as e:
        e.__cause__.__cause__ = e           # round and round
        f._strike(m.F._Try(m.F._Shot("s"), f.master, 1, ""), e, "x")
        said = "".join(traceback.format_tb(e.__traceback__)
                       + traceback.format_tb(e.__cause__.__traceback__))
        e.__cause__.__cause__ = None
        check("the error still says where it happened", "in bad" in said
              and "in deeper" in said and not [r for r in held if r()], said)
    a.reset()


def disk_checks(m, a, b):
    """A file that cannot be written here is no worker's fault."""
    cuts = [(0, CUT, {}), (60, CUT, {}), (120, CUT, {})]
    real = m.F.Client.fetch

    def made():
        return sum(e[0] == "start" for w in (a, b) for e in w.set()["log"])
    for code in (errno.ENOSPC, errno.EROFS):
        m.project(cuts)
        a.reset(), b.reset()
        m.use(a, b, master=False)

        def full(self, jid, item, path, code=code):
            raise OSError(code, "the disk says no", path)
        m.F.Client.fetch = full
        m.job(error=True)
        check("a full disk here ends the job: no finished shot is made "
              "again, and no worker is left out (%s)"
              % errno.errorcode[code], made() <= 2
              and "this PC could not" in str(m.error)
              and "the disk says no" in str(m.error)
              and "failed on" not in str(m.error)
              and m.events[-1]["left_out"] == [] and m.temp() == [],
              (made(), m.error, m.events[-1]["left_out"]))

    # a file another program holds for a moment
    m.project(cuts)
    a.reset(), b.reset()
    shots = []

    def torn(self, jid, item, path):
        if not shots:
            shots.append(jid)
            raise PermissionError(errno.EACCES, "somebody reads it", path)
        real(self, jid, item, path)
    m.F.Client.fetch = torn
    out = m.job()
    m.F.Client.fetch = real
    check("a file held for a moment: the shot is tried once more",
          len(out["made"]) == 3 and out["notes"] == [] and made() == 4
          and m.temp() == [], (out, made(), shots))

    f = m.F.Farm(types.SimpleNamespace(
        todo=[], kind="upscale", label=str), {}, None)
    f._end = f._fail = lambda *a: None
    gpu = m.F._Gpu("A", "local")
    f.workers = [gpu]
    for _ in range(5):
        f._strike(m.F._Try(m.F._Shot("s"), gpu, 1, ""), OSError(), "x",
                  ours=True)
    check("and however often, the worker stays in", not gpu.out, gpu.out)
    a.reset(), b.reset()


def patience_checks(m):
    """One answer that is lost takes longer than a worker has to answer."""
    def client(answers):
        c, tries = m.F.Client({"url": "http://127.0.0.1:1"}), []
        c.patience = 0.1

        def once(path, data=None, timeout=None, **query):
            tries.append(path)
            if len(tries) in answers:
                return {"size": 5}
            time.sleep(0.15)        # its timeout
            raise m.F.NoAnswer()
        c.once = once
        return c, tries
    c, tries = client((2,))
    try:
        got = c.call("blob", b"12345", timeout=120.0)
    except m.F.Lost as e:
        got = e
    check("one lost upload is sent again", got == {"size": 5}
          and len(tries) == 2, (got, tries))
    c, tries = client(())
    check("a worker that never answers is lost", "does not answer" in str(
        raises(m.F.Lost, c.call, "blob", b"12345")) and len(tries) == 2,
        tries)


def left_checks(m, a):
    """Working folders of a run that was cut off."""
    def put(name, days):
        path = os.path.join(m.root, "output", name)
        os.makedirs(path)
        with open(os.path.join(path, "video.mp4"), "w") as f:
            f.write("x")
        os.utime(path, (time.time() - days * 86400.0,) * 2)
    put(".nexus-0123abcd", 8), put(".nexus-00000001", 1)
    m.project([(0, CUT, {})])
    a.reset()
    m.use(a)
    out = m.job()
    check("a job clears away what a crash left long ago, and nothing "
          "another ComfyUI may be working in", m.temp()
          == [".nexus-00000001"] and len(out["made"]) == 1, m.temp())
    for name in m.temp():
        shutil.rmtree(os.path.join(m.root, "output", name))


def error_waits_checks(m, a, b):
    """A shot that failed everywhere: the others are made all the same."""
    m.project(CUTS)
    a.reset(), b.reset()
    a.set(fail={"*": 0}, hold=["*"])
    b.set(hold=["*"])
    m.use(a, b, master=False)

    def go(e):
        # both stand still: one fails twice over, the other is let go last
        log = a.until(lambda s: any(x[0] == "start" for x in s["log"]))["log"]
        name = next(x[2] for x in log if x[0] == "start")
        fail = {"prompt %d" % k: 9 for k in range(1, 8)}
        b.set(fail={name: 9})
        a.set(fail=fail, hold=[])
        threading.Thread(target=lambda: (
            a.until(lambda s: any(x[0] == "raised" for x in s["log"])),
            b.set(hold=[])), daemon=True).start()
    seen = set()

    def both(e):
        if e.get("stage") == "sample":
            seen.add(e["gpu"])
            if len(seen) == 2:
                m.on = lambda e: None
                go(e)
    m.on = both
    out = m.job()
    st = m.status()
    bad = [f["shot"] for f in out["failed"]]
    check("a shot that failed on two GPUs is left out, and every other run "
          "is finished", len(bad) == 1 and all(
              (st[s] == "done") == (s not in bad + out["after"])
              for s in RUNS) and out["after"] == {
                  "s1": ["s2", "s3"], "s6": ["s7"]}.get(bad[0], [])
          and m.J.load_progress(m.id)["running"] is None, (out, st))
    check("a worker where two shots in a row failed gets no more", any(
        "in a row" in x["why"] for x in m.events[-1]["left_out"])
        or sum(e[0] == "start" for e in a.set()["log"]) == 1,
        m.events[-1]["left_out"])


def carry_on_checks(m, a, b):
    """One bad shot does not end the night."""
    bad = {}

    def hook(what, st, send):
        k = (what, st["user_prompt"])
        if bad.get(k):
            bad[k] -= 1
            raise RuntimeError("out of memory here")
    m.hook = hook

    def failing(what, *shots, times=99):
        bad.clear()
        bad.update({(what, "prompt " + s[1:]): times for s in shots})

    def listed():
        return {k: v["kind"] for k, v in m.J.load_progress(m.id)[
            "failed"].items()}
    cleaned = []
    m.R._clean_up = lambda: cleaned.append(1)

    # one GPU, and a run that fails in its middle
    m.project(CUTS)
    m.use(master=None)
    failing("render", "s2")
    out = m.job()
    check("one GPU: a bad shot and what carries on from it are left out, the "
          "rest is made", out["made"] == ["s1", "s4", "s5", "s6", "s7"]
          and out["failed"] == [{"shot": "s2", "text": "out of memory here"}]
          and out["after"] == ["s3"] and out["skipped"] == [], out)
    check("the notes say so", out["notes"] == [
        "Shot 2 failed: out of memory here",
        "Shot 3 carries on from a failed shot and waits.",
        "Try again with the same button, or with the button on the shot."],
        out["notes"])
    said = [e for e in m.events if e["state"] == "failed"]
    check("the panel hears of it at once", len(said) == 1
          and (said[0]["stage"], said[0]["shot"], said[0]["error"])
          == ("shot", "s2", "out of memory here"), said)
    check("the memory is cleared after a failed shot too", len(cleaned) == 6,
          cleaned)
    said = raises(ValueError, m.M.build, m.id)
    check("the movie is not made with a gap, and names it",
          "Shots 2 and 3 not rendered" in said, said)
    bad.clear()
    m.J.set_failed(m.id, "gone", "render", "x")     # deleted in the list
    out = m.job()
    check("the next Render makes exactly the rest", out["made"]
          == ["s2", "s3"] and listed() == {}
          and set(m.status().values()) == {"done"}, out)

    # two GPUs, two runs
    m.project(CUTS)
    a.reset()
    a.set(fail={"prompt 1": 9, "prompt 6": 9})
    failing("render", "s1", "s6")
    m.use(a)
    out = m.job()
    check("two GPUs, two runs: each bad shot holds up its own run only",
          out["made"] == ["s4", "s5"]
          and [f["shot"] for f in out["failed"]] == ["s1", "s6"]
          and out["after"] == ["s2", "s3", "s7"], out)
    check("and no GPU is blamed for them", m.events[-1]["left_out"] == [],
          m.events[-1]["left_out"])
    a.reset()

    # all of them were finished, and only look different now
    m.project(CUTS)
    m.use(master=None)
    bad.clear()
    m.job()
    m.change(lambda p: [s.update(prompt=s["prompt"] + " again",
                                 prompt_edited=True)
                        for s in p["shots"] if s["id"] in ("s1", "s2", "s4")]
             and None)
    bad[("render", "prompt 1 again")] = 1
    out = m.job(shots="changed")
    check("a shot made again fails: what carries on from its old clip is not "
          "made twice", out["made"] == ["s4"] and out["after"]
          == ["s2", "s3"] and m.status()["s1"] == "look"
          and m.status()["s3"] == "done" and listed() == {"s1": "render"},
          (out, m.status()))
    out = m.job("upscale")
    check("an upscale of its old clip does not hide that", len(out["made"])
          == 7 and listed() == {"s1": "render"}, listed())
    m.job(shots="changed")
    check("until it is rendered", listed() == {}
          and set(m.status().values()) == {"done"}, listed())

    # upscales
    m.change(lambda p: p["settings"].update(upscale_steps=5))
    failing("upscale", "s2", times=1)
    bad[("upscale", "prompt 2 again")] = 1
    out = m.job("upscale")
    check("an upscale that fails: the same", out["made"]
          == ["s1", "s4", "s5", "s6", "s7"] and out["after"] == ["s3"]
          and out["skipped"] == [] and out["notes"] == [
              "Shot 2 failed: out of memory here",
              "Shot 3 carries on from a failed shot and waits.",
              "Try again with the same button."]
          and listed() == {"s2": "upscale"}, (out, listed()))
    said = raises(ValueError, m.M.build, m.id, True)
    check("the upscaled movie names them too", "Shots 2 and 3 not upscaled"
          in said, said)
    out = m.job("upscale")
    check("the next one finishes them", len(out["made"]) == 7
          and sum(e[3] == "latent" for e in m.log) == 2
          and listed() == {}, (out, m.log))

    # five in a row
    single = [(60 * k, CUT, {}) for k in range(7)]
    every = ["s%d" % k for k in range(1, 8)]
    m.project(single)
    failing("render", *every)
    m.job(error=True)
    p = m.J.load_progress(m.id)
    check("five failures in a row stop the job", str(m.error)
          == "[Music Video] 5 shots in a row failed, so the job stopped. The "
          "last one: Shot 5 failed: out of memory here"
          and len(p["failed"]) == 5 and p["last_error"]["shot"] == "s5"
          and p["last_error"]["text"] == str(m.error), (m.error, p))
    failing("render", *[s for s in every if s != "s4"])
    out = m.job()
    check("a finished shot in between starts the count again",
          out["made"] == ["s4"] and len(out["failed"]) == 6, out)
    failing("render", "s1", "s2")
    m.job(shots=["s1", "s2"], error=True)
    p = m.J.load_progress(m.id)
    check("when not one shot is made the job ends with the first error",
          str(m.error) == "out of memory here"
          and p["last_error"]["shot"] == "s1" and len(p["failed"]) == 6,
          (m.error, p))

    def silent(what, st, send):
        raise MemoryError()
    m.hook = silent
    m.job(shots=["s1"], error=True)
    m.hook = hook
    p = m.J.load_progress(m.id)
    check("an error without words is named by its kind", p["failed"]["s1"][
        "text"] == p["last_error"]["text"] == "MemoryError", p["failed"])

    # what was changed for a failed try is put back
    m.project(CUTS[:2])
    bad.clear()
    m.job()

    def words(text):
        m.change(lambda p: p["shots"][1].update(prompt=text,
                                                prompt_edited=True))
    kept = m.J.load(m.id)["shots"][1]["prompt"]
    for again in (lambda: m.job(shots="changed"),
                  lambda: m.job(kind="upscale")):
        words("another prompt")
        bad[("render", "another prompt")] = 1
        m.job(shots="changed", error=True)
        failed = listed()
        words(kept)
        again()
        check("a finished shot is not listed as failed any more",
              failed == {"s2": "render"} and listed() == {}
              and m.status()["s2"] == "done", (failed, listed(), m.status()))

    # Stop keeps what is written down
    m.project(single)
    failing("render", "s1")
    on(m, lambda e: e["stage"] == "shot" and e["shot"] == "s2",
       lambda e: base.STOP.__setitem__(0, True))
    m.job(error=True)
    base.STOP[0] = False
    check("Stop after a failure is a stop, and the failure stays listed",
          type(m.error) is base.Interrupted and listed() == {"s1": "render"}
          and m.J.load_progress(m.id)["last_error"] is None, m.error)

    # a full disk, as what is behind another error
    def full(what, st, send):
        try:
            raise OSError(errno.ENOSPC, "No space left")
        except OSError as e:
            raise RuntimeError("could not save") from e
    m.project(single)
    m.hook = full
    m.job(error=True)
    check("a full disk ends the job at once, also as a cause", str(m.error)
          == "could not save" and list(listed()) == ["s1"], (m.error,
                                                             listed()))
    a.reset()
    a.set(hold=["*"])
    m.use(a)

    def later(what, st, send):
        a.until(lambda s: any(e[0] == "start" for e in s["log"]))
        threading.Timer(0.2, a.set, kwargs={"hold": []}).start()
        full(what, st, send)
    m.hook = later
    m.job(error=True)
    st = m.status()
    check("what is being made then is finished and stored, and no other "
          "started", str(m.error) == "could not save"
          and sorted(st.values()) == ["done"] + ["missing"] * 6, st)
    m.hook = lambda what, st, send: None
    m.R._clean_up = lambda: None
    a.reset()

    # the files of one shot cannot be gathered
    m.project(single[:3])
    m.use(a, master=False)
    pack, held = m.R._Render.pack, []

    class Tensor:
        pass

    def deeper():
        latent = Tensor()
        held.append(weakref.ref(latent))
        raise ValueError("no such picture")

    def torn(self, row, *args):
        if row["id"] == "s2":
            deeper()
        return pack(self, row, *args)
    alive = []

    def look(e):
        if e["shot"] == "s3" and not alive:
            gc.collect()
            alive.append([r() is not None for r in held])
    m.R._Render.pack, m.on = torn, look
    out = m.job()
    m.R._Render.pack = pack
    check("a shot that cannot be sent is left out alone, and lets go of its "
          "memory", out["made"] == ["s1", "s3"] and alive == [[False]]
          and out["notes"][0] == "Shot 2 failed: no such picture",
          (out, alive))
    a.reset()


def lost_checks(m, a, folder):
    m.project([(0, CUT, {}), (60, ON, {})])
    a.reset()
    c = wt.Worker(os.path.join(folder, "dying"))
    c.set(hold=["*"])
    m.use(c, a, master=False)
    a.set(foreign=True)
    a.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
    a.until(lambda s: s["queue"] == [1, 0])

    def die(e):
        c.close()
        a.set(foreign=False)
    on(m, starts("s1", "GPU A"), die)
    out = m.job()
    check("a worker that dies in the middle of a shot is left out, and the "
          "shot is made elsewhere", out["gpus"] == {"GPU B": 2}
          and "GPU A was not used: it does not answer any more"
          in out["notes"][0] and m.right("s1") and m.right("s2"), out)

    # the only one, with a master that does not take part
    m.project([(0, CUT, {})])
    a.reset()
    a.set(hold=["*"])
    m.use(a, master=False)
    once, dead = m.F.Client.once, []

    def silent(self, *args, **more):
        if dead:
            raise m.F.NoAnswer()
        return once(self, *args, **more)
    m.F.Client.once = silent
    on(m, starts("s1"), dead.append)
    out = m.job()
    m.F.Client.once = once
    a.set(hold=[])
    a.until(lambda s: s["queue"] == [0, 0])
    check("when every worker is lost this PC does the work",
          out["gpus"] == {"This PC": 1}, out)

    # started again: it answers, but knows nothing of the shot
    m.project([(0, CUT, {})])
    a.reset()
    a.set(hold=["*"])
    m.use(a, master=False)
    jobs = []
    real = m.F.Client.submit

    def submit(self, jid, job):
        jobs.append(jid)
        return real(self, jid, job)
    m.F.Client.submit = submit
    asked = m.F.Client.ours

    def ours(self, path, data=None, **query):
        got = asked(self, path, data, **query)
        return {"state": "gone"} if path == "job" else got
    m.F.Client.ours = ours
    out = m.job()
    m.F.Client.submit, m.F.Client.ours = real, asked
    now = a.until(lambda s: s["queue"] == [0, 0])
    check("a worker that does not know its shot any more is out, and the "
          "shot is taken back from it", out["gpus"] == {"This PC": 1}
          and "lost the shot" in out["notes"][0]
          and jobs[0] in now["interrupts"], (out, now["interrupts"]))

    # stands still
    still, m.F.STILL = m.F.STILL, 0.3
    a.reset()
    a.set(hold=["*"])
    m.project([(0, CUT, {})])
    out = m.job()
    m.F.STILL = still
    check("a shot without any progress for too long is taken back",
          out["gpus"] == {"This PC": 1} and "stood still" in out["notes"][0],
          out)
    a.reset()
    a.until(lambda s: s["queue"] == [0, 0])


def back_checks(m, a, b):
    """Workers that were out and come back."""
    F = m.F
    keep = F.BACK, F.COOL, F.Client.once, F.greet, F.JOIN
    F.BACK = F.COOL = 0.1
    deaf, slow, greeted, hears = set(), [0.0], [], [0]

    def once(self, *args, **more):
        for w in deaf:
            if self.base.startswith(w.url + "/"):
                time.sleep(slow[0])
                raise F.NoAnswer()
        return keep[2](self, *args, **more)

    def greet(client, seen, name):
        got = keep[3](client, seen, name)
        greeted.append(name)
        if len(greeted) == hears[0]:
            deaf.clear()
        return got
    F.Client.once, F.greet = once, greet

    def wait(what, seconds=20):
        end = time.monotonic() + seconds
        while not what() and time.monotonic() < end:
            time.sleep(0.01)
        return what()

    def is_out(e, word=""):
        return any(word in x["why"] for x in e.get("left_out") or ())

    def made_by_a():
        return sum(e.get("stage") == "shot" and e["state"] == "done"
                   and e["gpu"] == "GPU A" for e in m.events)

    def until(what):
        """This PC stands still in its first shot until then."""
        got = []

        def hook(kind, st, send):
            if not got:
                got.append(wait(what))
        m.hook = hook
        return got

    def none_left():
        return not [t for t in threading.enumerate()
                    if t.name.startswith("music video")]

    def cuts(n):
        m.project([(60 * k, CUT, {}) for k in range(n)])
        for w in (a, b):
            w.reset()
        del greeted[:]
    try:
        # silent for a while, in the middle of a shot it goes on with
        cuts(3)
        a.set(hold=["*"])
        m.use(a)
        heard = []
        hears[0] = 2

        def look(e):
            if starts("s2", "GPU A")(e):
                heard.append(1)
                if len(heard) == 1:
                    deaf.add(a)
                else:
                    a.set(hold=[])
        m.on = look
        held = until(lambda: made_by_a() == 2)
        with this_pc_first(m):
            out = m.job()
        hears[0], now = 0, a.set()
        check("a worker that is silent for a while gets shots again",
              held == [True] and out["gpus"] == {"This PC": 1, "GPU A": 2},
              (held, out))
        check("and goes on with the shot it is still making, when that is "
              "free", m.spans()["s2"][2] == "GPU A" and m.right("s2")
              and now["interrupts"] == [] and sum(
                  e[0] == "start" for e in now["log"]) == 2, now["log"])
        lines = [e["left_out"] for e in m.events if "left_out" in e]
        check("the panel's line says why, and goes away",
              any(x and "does not answer" in x[0]["why"] for x in lines)
              and lines[-1] == [] and out["notes"] == [], lines)

        # the same, and another GPU makes its shot meanwhile
        cuts(3)
        a.set(hold=["prompt 2"])
        m.use(a)
        jobs, real = [], F.Client.submit

        def submit(self, jid, job):
            jobs.append(jid)
            return real(self, jid, job)
        F.Client.submit = submit

        def look(e):
            if starts("s2", "GPU A")(e):
                deaf.add(a)
            elif e.get("shot") == "s2" and e["gpu"] == "This PC":
                deaf.clear()
        m.on = look
        held = []

        def hook(kind, st, send):
            held.append(wait(made_by_a if held else lambda: any(
                is_out(e) for e in m.events)))
        m.hook = hook
        with this_pc_first(m):
            out = m.job()
        F.Client.submit = real
        spans = m.spans()
        check("a shot another GPU began meanwhile stays there",
              held == [True, 1] and out["gpus"] == {"This PC": 2, "GPU A": 1}
              and m.right("s2"), (held, out, spans))
        check("and the worker, which still makes it for nobody, stops it",
              a.set()["interrupts"] == jobs[:1]
              and m.J.load_progress(m.id)["away"] == {},
              (a.set()["interrupts"], jobs))

        # a new instance id
        cuts(3)
        m.use(a)
        on(m, lambda e: made_by_a() == 1, lambda e: a.set(
            instance=uuid.uuid4().hex))
        held = until(lambda: made_by_a() == 2)
        with this_pc_first(m):
            out = m.job()
        check("a worker that was started again is used again", held == [True]
              and out["gpus"] == {"This PC": 1, "GPU A": 2}
              and out["notes"] == [] and any(
                  is_out(e, "started again") for e in m.events), out)

        # switched on after Render was pressed
        cuts(2)
        deaf.add(a)
        on(m, is_out, lambda e: deaf.clear())
        held = until(made_by_a)
        with this_pc_first(m):
            out = m.job()
        check("a worker that is switched on later joins the job",
              held == [1] and out["gpus"] == {"This PC": 1, "GPU A": 1}
              and out["notes"] == [], (held, out))

        # the only one, with a master that is switched off
        cuts(3)
        a.set(hold=["*"])
        m.use(a, master=False)

        def look(e):
            if starts("s1", "GPU A")(e):
                deaf.add(a)
            elif e.get("gpu") == "This PC":
                deaf.clear()
                a.set(hold=[])
        m.on = look
        held = until(made_by_a)
        out = m.job()
        check("a master that is switched off helps out only until its worker "
              "is back", held[0] and out["gpus"] == {
                  "This PC": 1, "GPU A": 2} and m.spans()["s1"][2]
              == "This PC", (held, out))

        # it answers again, but the shot that stood still hangs there for good
        still, F.STILL = F.STILL, 0.3
        calm = F.Client.once

        def numb(self, path, *args, **more):
            """ComfyUI takes the interrupt, and the shot never looks."""
            return {} if path == "/interrupt" else calm(
                self, path, *args, **more)
        F.Client.once = numb
        for text, master in (("a master that is switched off", False),
                             ("a shot that failed on this PC", True)):
            cuts(4)
            a.set(hold=["*"])
            m.use(a, master=master)
            tried = []

            def hook(kind, st, send):
                tried.append(1)
                if len(tried) == 1:
                    wait(lambda: any(is_out(e) for e in m.events))
                # by then it was asked again and answered
                at = len(greeted)
                wait(lambda: len(greeted) > at + 1)
                if master and len(tried) == 2:
                    raise RuntimeError("bad shot")
            m.hook, m.on = hook, lambda e: None
            # a job that hangs is ended, so that the check fails
            late = []
            guard = threading.Timer(30, lambda: (late.append(1),
                                                 a.set(hold=[])))
            guard.start()
            out = m.job()
            guard.cancel()
            check("%s does not wait for a worker that still hangs" % text,
                  not late and out["gpus"] == {"This PC": 4 - master}
                  and len(out["failed"]) == int(master)
                  and any(is_out(e, "still busy") for e in m.events),
                  (late, out, m.events[-1]))
            a.reset()
            a.until(lambda s: s["queue"] == [0, 0])
        F.STILL, F.Client.once = still, calm

        # the same, and then it is free again
        cuts(3)
        busy(a)
        deaf.add(a)
        m.use(a)
        on(m, is_out, lambda e: deaf.clear())
        seen = []

        def hook(kind, st, send):
            if not seen:
                seen.append(wait(lambda: any(
                    is_out(e, "still busy") for e in m.events)))
                free(a)
                seen.append(wait(made_by_a))
        m.hook = hook
        with this_pc_first(m):
            out = m.job()
        check("one that is busy when it answers again joins once it is free",
              seen[0] and seen[1] and out["gpus"].get("GPU A")
              and out["notes"] == [], (seen, out))

        # it drops out of every shot
        cuts(5)
        a.set(hold=["*"])
        m.use(a)

        def look(e):
            if starts(e.get("shot"), "GPU A")(e) and not is_out(e):
                deaf.add(a)
            elif is_out(e):
                deaf.clear()
        m.on = look
        gone = "it dropped out 3 times"
        held = until(lambda: any(is_out(e, gone) for e in m.events))
        with this_pc_first(m):
            out = m.job()
        check("a worker that drops out of three shots in a row stays out",
              held == [True] and out["gpus"] == {"This PC": 5}
              and gone in out["notes"][0] and "does not answer any more"
              in out["notes"][0] and sum(e[0] == "start" for e in a.set()[
                  "log"]) == 3 and len(greeted) == 3, (held, out, greeted))
        a.reset()

        # another version of this pack: asked again, said once
        cuts(2)
        logged = []

        class Keep(base.sys.modules["logging"].Handler):
            def emit(self, record):
                logged.append(record.getMessage())
        handler = Keep()
        F.log.addHandler(handler)
        a.set(version="0.9")
        m.use(a)
        held = until(lambda: len(greeted) > 3)
        with this_pc_first(m):
            out = m.job()
        F.log.removeHandler(handler)
        a.set(version=m.W.VERSION)
        check("a worker with another version stays out with its reason, "
              "which is logged once", held == [True] and out["gpus"]
              == {"This PC": 2} and len(out["notes"]) == 1
              and "version 0.9" in out["notes"][0] and sum(
                  "is not used" in x for x in logged) == 1, (out, logged))

        # it reads the song at another length
        cuts(2)
        ours = F.Client.ours

        def other(self, path, data=None, **query):
            got = ours(self, path, data, **query)
            if path == "check" and "song" in got:
                got["song"][0] -= 1105
            return got
        F.Client.ours = other
        m.use(a, master=False)
        until(lambda: not time.sleep(0.6))     # six times a rest
        out = m.job()
        F.Client.ours = ours
        check("one that reads the song differently is never asked again",
              greeted == ["GPU A"] and out["gpus"] == {"This PC": 2}
              and "reads the song differently" in out["notes"][0],
              (greeted, out))

        # Stop while a worker rests
        F.BACK = 600.0
        cuts(1)
        ends = []
        deaf.add(a)
        m.use(a)

        def halt(kind, st, send):
            wait(lambda: any(is_out(e) for e in m.events))
            ends.append(time.monotonic())
            raise base.Interrupted()
        m.hook = halt
        with this_pc_first(m):
            m.job(error=True)
        took = time.monotonic() - ends[-1]
        check("Stop does not wait for a worker that rests", type(m.error)
              is base.Interrupted and took < 3, (m.error, took))
        check("and its thread ends", wait(none_left, 3),
              threading.enumerate())
        F.BACK = 0.1

        # a PC that is switched off takes seconds to ask
        cuts(1)
        m.use(a)
        slow[0] = 0.2

        def asked():
            if not greeted:
                return False
            slow[0] = 6.0           # the next greeting hangs
            return wait(lambda: any(is_out(e) for e in m.events)) \
                and not time.sleep(0.5)
        held = until(asked)
        ends = []
        on(m, lambda e: e.get("stage") == "shot",
           lambda e: ends.append(time.monotonic()))
        with this_pc_first(m):
            out = m.job()
        took = time.monotonic() - ends[0]
        check("a job does not wait for a worker that is missing at its end",
              held == [True] and took < 3 and out["gpus"]
              == {"This PC": 1}, (held, took, out))
        wait(none_left)             # the next checks count threads
    finally:
        m.hook, m.on = lambda what, st, send: None, lambda e: None
        F.BACK, F.COOL, F.Client.once, F.greet, F.JOIN = keep
        a.reset(), b.reset()
        a.until(lambda s: s["queue"] == [0, 0])

    # whether a shot was really taken back
    c = F.Client({"url": "http://127.0.0.1:1"})
    bad = []

    def answer(path, data=None, timeout=None, **query):
        asked.append(path.split("/")[-1])
        for end, error in bad:
            if path.endswith(end):
                raise error
        return {"queue_running": [[1, "p"]]}
    c.once, got, asked = answer, [], []
    for bad[:] in ([], [("/interrupt", F.NoAnswer())],
                   [("/interrupt", F.Refused("no"))],
                   [("forget", F.Refused("no"))], [("", F.NoAnswer())]):
        got.append(c.cancel("j", "p"))
    check("a shot counts as taken back only when the worker heard all of it",
          got == [True] + [False] * 4, got)
    bad[:], asked[:] = [("/interrupt", F.Refused("no"))], []
    c.cancel("j", "p")
    check("one it does not stop is not thrown away there", asked
          == ["queue", "queue", "interrupt"], asked)


def crash(m, when, kind="render", **more):
    """A job whose ComfyUI dies at the first event that fits: nobody tells
    the workers, and nothing is cleared up."""
    F = m.F
    keep = F.Farm._close, F.Farm._recall

    def die(self):
        with self.lock:
            self.closed = True
            self.stop.set()
            self.lock.notify_all()
        for _, t in self.threads:
            t.join(10)
    F.Farm._close, F.Farm._recall = die, lambda *a: None
    on(m, when, lambda e: base.STOP.__setitem__(0, True))
    try:
        m.job(kind, error=True, **more)
    finally:
        F.Farm._close, F.Farm._recall = keep
        base.STOP[0] = False
    assert type(m.error) is base.Interrupted, m.error
    return m.J.load_progress(m.id)["away"]


def crash_checks(m, a, b):
    """ComfyUI on this PC ends, the worker goes on."""
    F = m.F
    keep = F.Client.once, F.BACK, F.QUEUED, F.STILL
    deaf, numb = [], []

    def once(self, path, *args, **more):
        if deaf:
            raise F.NoAnswer()
        if numb and path == "/interrupt":
            if numb[0]:
                return {}           # taken, but the shot never looks
            raise F.Refused("no")
        return keep[0](self, path, *args, **more)
    F.Client.once = once

    def away():
        return m.J.load_progress(m.id)["away"]

    def begun(name, *workers):
        return sum(e[0] == "start" and e[2] == name
                   for w in workers or (a,) for e in w.set()["log"])

    def begin(cuts, *hold, master=False):
        a.reset(), b.reset()
        a.set(hold=list(hold))
        m.project(cuts)
        m.use(a, master=master)
    three = [(60 * k, CUT, {}) for k in range(3)]
    run = [(0, CUT, {}), (60, ON, {})]
    try:
        begin(three, "*")
        sent, real = [], F.Client.submit

        def submit(self, jid, job):
            sent.append(away().get("0", {}).get("job") == jid)
            return real(self, jid, job)
        F.Client.submit = submit
        got = crash(m, starts("s1"))
        F.Client.submit = real
        note = got.get("0") or {}
        text = json.dumps(got)
        check("the project notes which worker has which shot, before it is "
              "sent",
              sent == [True] and list(got) == ["0"]
              and set(note) == set(F.NOTE)
              and (note["shot"], note["kind"]) == ("s1", "render")
              and note["job"] == note["prompt"], got)
        check("but not where the worker is", "http" not in text
              and "127.0.0.1" not in text and str(a.port) not in text, text)
        m.use(a)
        on(m, starts("s1", "GPU A"), lambda e: a.set(hold=[]))
        with this_pc_first(m):
            out = m.job()
        check("after a crash the shot a worker is still making is waited "
              "for, and this PC begins another", begun("prompt 1") == 1
              and m.made()[0] == "prompt 2" and m.right("s1")
              and m.spans()["s1"][2] == "GPU A" and a.set()["interrupts"]
              == [] and set(m.status().values()) == {"done"}, (out, m.made()))
        check("and the note is gone", away() == {}, away())

        begin(three, "*")
        crash(m, starts("s1"))
        a.set(hold=[])
        a.until(lambda s: s["queue"] == [0, 0])
        out = m.job()
        check("a shot the worker finished meanwhile is only fetched",
              begun("prompt 1") == 1 and m.right("s1")
              and out["gpus"] == {"GPU A": 3} and away() == {}, out)

        # the worker is off
        begin(three[:2], "*")
        crash(m, starts("s1"))
        deaf.append(1)
        m.use(a)
        out = m.job()
        del deaf[:]
        check("nothing waits for a worker that is off", out["gpus"]
              == {"This PC": 2} and list(away()) == ["0"], (out, away()))
        m.change(lambda p: p["shots"][1].update(prompt="x"))
        a.set(hold=[])
        a.until(lambda s: s["queue"] == [0, 0])
        m.use(a, master=False)
        out = m.job(shots="changed")
        check("a note about a shot that is finished does no harm",
              out["gpus"] == {"GPU A": 1} and away() == {}, (out, away()))

        # A takes back what B was given meanwhile, and had to leave
        begin(three[:1], "*")
        note = crash(m, starts("s1"))["0"]
        real, seen = F.Farm._old_state, []

        def state(gpu, job):
            m.J.set_away(m.id, "1", dict(note, job="b"))
            return real(gpu, job)
        F.Farm._old_state = staticmethod(state)
        on(m, starts("s1"), lambda e: (seen.append(away()),
                                       a.set(hold=[])))
        try:
            m.job()
        finally:
            F.Farm._old_state = staticmethod(real)
        check("a worker that takes its shot over is the last one again",
              seen and seen[0]["0"] == note and seen[0]["1"]["key"] is None
              and begun("prompt 1") == 1, seen)

        # something changed after the crash
        for text, change, cuts, shot in (
                ("another prompt", lambda p: p["shots"][0].update(
                    prompt="new words"), run, "s1"),
                ("another seed", lambda p: p["shots"][0].update(
                    seed=9), run, "s1"),
                ("another clip before it", None, run, "s2")):
            begin(cuts, "prompt " + shot[1])
            a.set(own_ids=shot == "s1")
            old = crash(m, starts(shot))["0"]
            if change:
                m.change(change)
            else:
                # made again here; that job leaves the worker alone
                m.change(lambda p: p["shots"][0].update(prompt="x"))
                m.job(shots=["s1"], gpus="this")
            kept = away() == {"0": old} and not a.set()["interrupts"]
            a.set(hold=["prompt " + shot[1]])
            on(m, starts(shot, "GPU A"), lambda e: a.set(hold=[]))
            out = m.job()
            now = a.until(lambda s: s["queue"] == [0, 0])
            check("%s: the old result is not used, and the shot is made "
                  "again" % text, kept and m.right(shot) and sum(
                      e[0] == "start" and e[2] in ("prompt " + shot[1],
                                                   "new words")
                      for e in now["log"]) == 2 and m.right("s2")
                  and set(m.status().values()) == {"done"}
                  and away() == {}, (kept, out, now["log"]))
            if change:
                check("%s: the note has an older ComfyUI's own prompt id"
                      % text, old["job"] != old["prompt"] and old["prompt"]
                      in now["interrupts"], (old, now["interrupts"]))

        # the shot before the one the worker has is to be made again
        begin(run, "prompt 2")
        old = crash(m, starts("s2"))["0"]
        m.change(lambda p: p["shots"][0].update(prompt="x"))
        seen = []

        def look(e):
            if e.get("shot") == "s1" and not seen:
                seen.append(list(a.set()["interrupts"]))
            if starts("s2")(e):
                a.set(hold=[])
        m.on = look
        out = m.job(shots="changed")
        check("a shot whose place in the run has not come is stopped as soon "
              "as the worker answers", seen == [[old["prompt"]]]
              and m.right("s2"), (seen, out))

        # Stop, heard and not heard
        begin(three[:1], "*")
        on(m, starts("s1"), lambda e: base.STOP.__setitem__(0, True))
        m.job(error=True)
        base.STOP[0] = False
        check("Stop clears the note when the worker heard it", away() == {}
              and a.until(lambda s: s["queue"] == [0, 0])["interrupts"],
              away())
        begin(three[:1], "*")
        on(m, starts("s1"), lambda e: (deaf.append(1),
                                       base.STOP.__setitem__(0, True)))
        m.job(error=True)
        base.STOP[0] = False
        kept = list(away())
        del deaf[:]
        a.set(hold=[])
        m.job()
        check("and keeps it when it did not: the next job uses the result",
              kept == ["0"] and begun("prompt 1") == 1 and m.right("s1")
              and away() == {}, (kept, away()))
        begin(three[:1], "*")
        numb.append(False)
        on(m, starts("s1"), lambda e: base.STOP.__setitem__(0, True))
        m.job(error=True)
        base.STOP[0] = False
        del numb[:]
        on(m, starts("s1"), lambda e: a.set(hold=[]))
        out = m.job()
        check("so it does when the worker refused to stop",
              begun("prompt 1") == 1 and out["gpus"] == {"GPU A": 1}
              and m.right("s1") and away() == {}, (out, away()))

        # A fell silent in the shot, and B has it when this PC crashes
        begin(three[:2], "*")
        b.set(hold=["*"])
        crash(m, starts("s1"))
        off, real = "http://127.0.0.1:9", F.greet
        m.use(off, b, master=False)
        got = crash(m, starts("s1", "GPU B"))
        check("only the worker that was given a shot last can have it kept",
              [got[k].get("key") is None for k in "01"] == [True, False],
              got)
        m.use(off, b)

        def slow(client, seen, name):
            # a PC that is off takes long to be found out
            if name == "GPU A":
                time.sleep(1.5)
            return real(client, seen, name)
        F.greet = slow
        on(m, starts("s1", "GPU B"), lambda e: b.set(hold=[]))
        try:
            out = m.job()
        finally:
            F.greet = real
        check("a worker that is off does not cost another one its shot",
              begun("prompt 1", b) == 1 and b.set()["interrupts"] == []
              and m.spans()["s1"][2] == "GPU B" and m.right("s1"),
              (out, b.set()["log"]))

        # what the worker has hangs there, and it never lets go
        F.BACK, F.QUEUED, F.STILL = 0.1, 0.2, 0.5
        for text, change in (
                ("the shot kept for it", lambda p: None),
                ("an old shot that is not wanted", lambda p:
                 p["shots"][0].update(prompt="new words"))):
            for heard in (True, False):
                begin(three, "*")
                crash(m, starts("s1"))
                m.change(change)
                numb[:] = [heard]
                late = []
                guard = threading.Timer(30, lambda: (late.append(1),
                                                     a.set(hold=[])))
                guard.start()
                out = m.job()
                guard.cancel()
                check("no job waits for a worker that hangs in %s (Stop %s)"
                      % (text, "heard" if heard else "refused"),
                      not late and out["gpus"] == {"This PC": 3}
                      and begun("prompt 1") == 1, (late, out))
                check("and it is never taken over after that", [
                    n.get("key") for n in away().values()]
                    == [None] * (not heard), away())
                del numb[:]
                a.set(hold=[])
                a.until(lambda s: s["queue"] == [0, 0])
        # found useless before the worker is given anything
        for heard in (True, False):
            begin(run, "prompt 2")
            crash(m, starts("s2"))
            m.change(lambda p: p["shots"][0].update(prompt="x"))
            numb[:], late = [heard], []
            guard = threading.Timer(15, lambda: (late.append(1),
                                                 a.set(hold=[])))
            guard.start()
            out = m.job(shots="changed")
            guard.cancel()
            check("this PC makes the shots when the only worker hangs in an "
                  "old one (Stop %s)" % ("heard" if heard else "refused"),
                  not late and out["gpus"] == {"This PC": 2}
                  and F.BUSY in out["notes"][0], (late, out))
            del numb[:]
            a.set(hold=[])
            a.until(lambda s: s["queue"] == [0, 0])
        F.BACK, F.QUEUED, F.STILL = keep[1:]

        # a file somebody wrote in
        begin(three[:1])
        for bad in (5, {}, {"shot": "s1", "kind": "render", "job": 5,
                            "prompt": "x", "key": "x"},
                    dict.fromkeys(F.NOTE, "x"),
                    dict.fromkeys(F.NOTE, "x") | {"shot": "s1",
                                                 "kind": "render"}):
            m.J.set_away(m.id, "0", bad)
            m.change(lambda p: p["shots"][0].update(
                prompt=p["shots"][0]["prompt"] + "x"))
            out = m.job(shots="changed")
            check("a note that cannot be read is none: %r" % (bad,),
                  out["gpus"] == {"GPU A": 1} and out["notes"] == []
                  and away() == {}, (out, away()))

        # upscales
        begin(three[:2])
        m.job()
        m.job("upscale")
        m.change(lambda p: p["settings"].update(upscale_steps=7))
        a.reset()
        a.set(hold=["*"])
        got = crash(m, starts("s1"), "upscale")
        a.set(hold=[])
        a.until(lambda s: s["queue"] == [0, 0])
        m.job("upscale")
        root, clip, x = manifest(m, "s1")
        check("an upscale is taken over too", got["0"]["kind"] == "upscale"
              and sum(e[0] == "start" for e in a.set()["log"]) == 2
              and x["settings"]["sigmas"] == 7 and x["mv_gpu"] == "GPU A"
              and away() == {}, (got, a.set()["log"]))
        # afterwards only this PC may make it: its latent still fits
        m.change(lambda p: p["settings"].update(upscale_steps=6))
        a.reset()
        a.set(hold=["*"])
        got = crash(m, starts("s1"), "upscale")
        m.change(lambda p: p["settings"].update(upscale_steps=7, crf=20))
        out = m.job("upscale")
        now = a.until(lambda s: s["queue"] == [0, 0])
        check("one that only this PC may make now does not wait for the "
              "worker, which is stopped", out["gpus"] == {"This PC": 2}
              and now["interrupts"] == [got["0"]["prompt"]]
              and away() == {}, (out, now["interrupts"]))

        # one that carries on from an upscale that is current
        begin(run)
        m.job()
        m.job("upscale", shots=["s1"])
        a.reset()
        a.set(hold=["*"])
        crash(m, starts("s2"), "upscale")
        m.use(a)
        on(m, starts("s2"), lambda e: a.set(hold=[]))
        out = m.job("upscale")
        now = a.until(lambda s: s["queue"] == [0, 0])
        check("so is one that is not the first of its run, also when this PC "
              "takes part", out["gpus"] == {"GPU A": 1}
              and now["interrupts"] == [] and away() == {} and sum(
                  e[0] == "start" for e in now["log"]) == 1,
              (out, now["log"]))

        # a job of the other kind leaves the note alone
        begin(three[:2])
        m.change(lambda p: p["settings"].update(crf=20))
        m.job()
        m.job("upscale")
        m.change(lambda p: p["shots"][0].update(prompt="words"))
        a.reset()
        a.set(hold=["*"])
        got = crash(m, starts("s1"), shots="changed")
        m.change(lambda p: p["settings"].update(crf=21))
        out = m.job("upscale")
        check("a job of the other kind leaves the shot alone",
              out["gpus"] == {"This PC": 2} and away() == got
              and a.set()["interrupts"] == [], (out, away()))
        m.change(lambda p: p["settings"].update(crf=20))
        a.set(hold=[])
        m.job(shots="changed")
        check("and the next Render has it", begun("words") == 1
              and m.right("s1") and away() == {}, a.set()["log"])
    finally:
        F.Client.once, F.BACK, F.QUEUED, F.STILL = keep
        base.STOP[0] = False
        m.on = lambda e: None
        a.reset(), b.reset()
        a.until(lambda s: s["queue"] == [0, 0])


def queue_checks(m, a):
    """Somebody else's prompt slips in ahead of the shot."""
    m.project([(0, CUT, {})])
    a.reset()
    m.use(a, master=False)
    limit, m.F.QUEUED = m.F.QUEUED, 0.2
    real, ids = m.F.Client.submit, []

    def submit(self, jid, job):
        if not ids:
            a.set(foreign=True)
            a.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
            a.until(lambda s: s["queue"] == [1, 0])
        else:
            m.F.QUEUED = limit
        ids.append(jid)
        return real(self, jid, job)
    m.F.Client.submit = submit
    m.on = lambda e: a.set(foreign=False) if "is busy" in (
        e.get("note") or "") else None
    out = m.job()
    m.F.Client.submit, m.F.QUEUED = real, limit
    now = a.set()
    check("a shot that waits too long behind other work is taken out of the "
          "queue, and handed out again later without counting as a failure",
          out["gpus"] == {"GPU A": 1} and len(ids) == 2
          and sum(e[0] == "start" for e in now["log"]) == 1
          and now["interrupts"] == [] and out["notes"] == [], (out, now))

    # an answer to /prompt gets lost; and an older ComfyUI's own ids
    for text, more in (("the answer to the queueing got lost", {"lose": 1}),
                       ("a worker picks its own prompt id",
                        {"own_ids": True})):
        m.project([(0, CUT, {})])
        a.reset()
        a.set(**more)
        out = m.job()
        now = a.set()
        check("%s: the shot is made once" % text, out["gpus"]
              == {"GPU A": 1} and sum(e[0] == "start" for e in now["log"])
              == 1 and m.right("s1"), (out, now["log"]))
    a.reset()


def stop_checks(m, a, b):
    m.project(CUTS)
    a.reset(), b.reset()
    a.set(hold=["*"])
    b.set(hold=["*"])
    m.use(a, b, master=False)
    seen = set()

    def both(e):
        if e.get("stage") == "sample":
            seen.add(e["gpu"])
            if len(seen) == 2:
                base.STOP[0] = True
    m.on = both
    t = time.monotonic()
    m.job(error=True)
    took = time.monotonic() - t
    base.STOP[0] = False
    count = len(m.events)
    states = [w.until(lambda s: s["queue"] == [0, 0]) for w in (a, b)]
    p = m.J.load_progress(m.id)
    check("Stop leaves the job as ComfyUI's own interrupt, soon",
          type(m.error) is base.Interrupted and took < 15
          and p["last_error"] is None and p["running"] is None,
          (m.error, took))
    check("and stops exactly the two shots on the workers", all(
        len(s["interrupts"]) == 1 and s["log"][-1][0] == "interrupted"
        and s["log"][-1][1] == s["interrupts"][0] for s in states),
        [s["log"] for s in states])
    check("nothing is stored or said afterwards", set(m.status().values())
          == {"missing"} and len(m.events) == count and m.temp() == [],
          (m.status(), m.temp()))
    check("nothing can be given up any more", "not being rendered" in raises(
        ValueError, m.V.ask, m.id, *(next((e["shot"], e["attempt"])
                                          for e in m.events
                                          if e.get("attempt"))), "skip")
        and m.V._LIVE == {}, m.V._LIVE)
    check("no thread is left", not [t for t in threading.enumerate()
                                    if t.name.startswith("music video")],
          threading.enumerate())
    a.reset(), b.reset()

    # Stop while a result is on its way: made there, not stored here
    m.project([(0, CUT, {}), (60, CUT, {})])
    real = m.F.Client.fetch

    def fetch(self, jid, item, path):
        real(self, jid, item, path)
        base.STOP[0] = True
        self.stop.wait(20)          # the job is closed by now
    m.F.Client.fetch = fetch
    m.job(error=True)
    m.F.Client.fetch = real
    base.STOP[0] = False
    check("a result that comes back after Stop is thrown away",
          type(m.error) is base.Interrupted
          and set(m.status().values()) == {"missing"} and m.temp() == [],
          m.status())

    # Stop while a result is being stored: the job waits for it
    m.project([(0, CUT, {})])
    keep, order = m.R.view.publish_take, []

    def publish(*args):
        base.STOP[0] = True
        time.sleep(0.1)             # room for a job that would not wait
        order.append("stored")
        return keep(*args)
    m.R.view.publish_take = publish
    m.use(a, master=False)
    m.job(error=True)
    order.append("over")
    m.R.view.publish_take = keep
    base.STOP[0] = False
    check("a result that was being stored when Stop came is stored whole, "
          "before the job is over", order == ["stored", "over"]
          and m.status() == {"s1": "done"} and m.right("s1"),
          (order, m.status()))
    for w in (a, b):
        w.reset()
        w.until(lambda s: s["queue"] == [0, 0])

    # Stop inside the master's own shot
    m.project([(0, CUT, {}), (60, CUT, {})])
    a.set(hold=["*"])
    m.use(a)

    def inside(what, st, send):
        a.until(lambda s: any(e[0] == "start" for e in s["log"]))
        raise base.Interrupted()
    m.hook = inside
    m.job(error=True)
    m.hook = lambda what, st, send: None
    now = a.until(lambda s: s["queue"] == [0, 0])
    check("Stop during this PC's own shot also stops the worker",
          type(m.error) is base.Interrupted and len(now["interrupts"]) == 1,
          now["interrupts"])
    a.reset()


def drop_checks(m, a):
    V = m.V

    def give_up(how):
        def do(e):
            V.ask(m.id, e["shot"], e["attempt"], how)
        return do
    m.project([(0, CUT, {}), (60, ON, {}), (110, CUT, {})])
    m.use(a, master=False)
    a.reset()
    a.set(hold=["prompt 1"])
    seeds = {s["id"]: s["seed"] for s in m.J.load(m.id)["shots"]}

    def again(e):
        V.ask(m.id, e["shot"], e["attempt"], "again")
        threading.Thread(target=lambda: (a.until(lambda s: ["ended"]
                                                 in s["log"]),
                                         a.set(hold=[])),
                         daemon=True).start()
    on(m, starts("s1"), again)
    out = m.job()
    log = [e for e in a.set()["log"] if e[0] == "start"]
    new = {s["id"]: s["seed"] for s in m.J.load(m.id)["shots"]}
    check("Try a new seed: the same shot at once on a worker, with another "
          "seed", [e[2] for e in log[:2]] == ["prompt 1"] * 2
          and log[0][3] == seeds["s1"] and log[1][3] == new["s1"]
          != seeds["s1"] and out["made"] == ["s1", "s2", "s3"]
          and set(m.status().values()) == {"done"}, (log, out))
    check("a shot given up is no failure, and the worker was not stopped",
          out["notes"] == [] and a.set()["interrupts"] == [], out)

    m.project([(0, CUT, {}), (60, ON, {}), (110, CUT, {})])
    a.reset()
    a.set(hold=["prompt 1"])
    on(m, starts("s1"), give_up("skip"))
    out = m.job()
    check("Skip leaves it and what carries on from it, and goes on",
          out["made"] == ["s3"] and out["skipped"] == ["s1", "s2"]
          and "Shots 1 and 2 skipped" in out["notes"][0]
          and m.status() == {"s1": "missing", "s2": "missing",
                             "s3": "done"}, out)

    # the click comes when the worker is done, before it is stored
    m.project([(0, CUT, {})])
    a.reset()
    real = m.F.Client.fetch

    def fetch(self, jid, item, path):
        real(self, jid, item, path)
        try:
            V.ask(m.id, "s1", 1, "skip")
        except ValueError:
            pass
    m.F.Client.fetch = fetch
    out = m.job()
    m.F.Client.fetch = real
    check("a shot given up while its files come back is not stored",
          out["made"] == [] and out["skipped"] == ["s1"]
          and m.status() == {"s1": "missing"}, out)

    # too late
    keep, said = m.R.view.publish_take, []

    def publish(*args):
        said.append(raises(ValueError, V.ask, m.id, "s1", 1, "again"))
        return keep(*args)
    m.R.view.publish_take = publish
    out = m.job()
    m.R.view.publish_take = keep
    check("a click while it is being stored is told it came too late",
          said and "not being rendered" in said[0] and out["made"] == ["s1"],
          said)


def take_checks(m, a):
    """The user picks another take of the clip before while the shot that
    carries on from it is made elsewhere."""
    m.project([(0, CUT, {}), (60, ON, {})])
    m.use(master=None)
    m.job(shots=["s1"])
    m.job(shots=["s1"])
    m.use(a, master=False)
    a.reset()
    a.set(hold=["*"])

    def pick(e):
        m.view.pick_take(*(m.slot("s1") + (1,)))
        a.set(hold=[])
    on(m, starts("s2"), pick)
    m.job(shots=["s2"])
    check("another take picked meanwhile: the clip is kept, but has to be "
          "made again", m.status()["s2"] == "hard"
          and os.path.isfile(m.files("s2")[0]), m.status())
    m.job()
    check("and the next Render does", m.status()["s2"] == "done"
          and m.right("s2"), m.status())

    # a result that does not fit is not stored
    m.project([(0, CUT, {})])
    a.reset()
    keep = m.F.Client.fetch

    def wrong(self, jid, item, path):
        keep(self, jid, item, path)
        if item["name"] == "latent.safetensors":
            wt.REAL_LATENT(path, 107, 0, 0)
    m.F.Client.fetch = wrong
    m.job(error=True)
    m.F.Client.fetch = keep
    check("a clip of another length than asked for is refused",
          "wrong place" in str(m.error) and "Shot 1" in str(m.error)
          and m.status() == {"s1": "missing"}
          and not os.path.exists(m.R._slot(*m.slot("s1"))), m.error)

    def torn(self, jid, item, path):
        keep(self, jid, dict(item, sha256="0" * 64), path)
    m.F.Client.fetch = torn
    m.job(error=True)
    m.F.Client.fetch = keep
    check("and so is a file that comes back damaged",
          "damaged" in str(m.error) and m.status() == {"s1": "missing"},
          m.error)


# ---------------------------------------------------------------------------

def manifest(m, shot):
    chain, clip = m.slot(shot)
    root = os.path.join(os.path.dirname(m.R._slot(chain, 1)), "upscale")
    folder = m.plan_of.clip_dir(root, clip)
    return root, clip, m.plan_of.read_json(
        os.path.join(folder, "manifest.json"))


def did(m, *workers):
    """What Chain Upscale did: {(run, clip) or clip on a worker: what}."""
    here = {(e[1], e[2]): e[3] for e in m.log if e[0] == "upscale"}
    there = [e for w in workers for e in w.set()["made"]
             if e[0] == "upscale"]
    return here, there


def upscale_checks(m, a, b):
    m.project(CUTS)
    m.use(master=None)
    m.job()
    a.reset(), b.reset()
    m.use(a, b)
    out = m.job("upscale")
    check("every shot is upscaled, each after the one it carries on from",
          out["made"] == list(RUNS) and in_order(m)
          and sum(out["gpus"].values()) == 7, (out, m.spans()))
    run = [r for e in m.events for r in e["running"]]
    check("an upscale has no number and no preview", run and all(
        r["attempt"] is None and r["preview"] is False for r in run)
        and not any("attempt" in e for e in m.events))
    marks = m.M.upscales(m.J.load(m.id), m.J.load_progress(m.id))
    check("the movie finds every one of them current", all(marks.values()),
          marks)
    seeds, right = {}, []
    for s in RUNS:
        root, clip, x = manifest(m, s)
        chain = m.plan_of.read_json(os.path.join(root, "chain.json"))
        latent = m.plan_of.clip_latent(root, clip)
        with open(latent, encoding="utf-8") as f:
            made = json.load(f)
        before = sha(m.plan_of.clip_latent(root, clip - 1)) if clip > 1 \
            else None
        with open(m.plan_of.clip_video(root, clip), encoding="utf-8") as f:
            video = json.load(f)
        right.append(made[:3] == [sha(m.R._slot(m.slot(s)[0], clip)),
                                  before, chain["seed"]]
                     and video[0] == sha(latent)
                     and video[2] == m.file("song.wav")
                     and x["settings"]["seed"] == chain["seed"])
        seeds.setdefault(root, chain["seed"])
    check("from the master's clips, the upscale before and the chain's one "
          "seed", all(right), right)
    root, clip, x = manifest(m, "s2")
    label = m.S.sound_label(m.S.report(m.slot("s2")[0])[1])
    check("the record has this PC's own stamps and song",
          x["source"] == m.plan_of.stamp(m.R._slot(m.slot("s2")[0], 2))
          and x["previous"] == m.plan_of.stamp(m.plan_of.clip_latent(root, 1))
          and x["mp4_key"]["song"] == label
          and "song.wav" in label, x)

    # again: nothing
    a.reset(), b.reset()
    out = m.job("upscale")
    here, _ = did(m)
    logs = a.set()["log"] + b.set()["log"]
    check("a second press starts nothing anywhere", here == {}
          and logs == [] and out["made"] == list(RUNS)
          and out["gpus"] == {}, (here, logs, out))
    check("and leaves the marks as they were", marks == m.M.upscales(
        m.J.load(m.id), m.J.load_progress(m.id)))

    # only this PC now: Chain Upscale would take another PC's for its own
    m.use(master=None)
    out = m.job("upscale")
    here, _ = did(m)
    check("without the workers their upscales are kept too",
          len(here) == 7 and set(here.values()) == {"nothing"}, here)

    # only the video's settings
    m.use(a, b, master=False)
    m.change(lambda p: p["settings"].update(crf=20))
    a.reset(), b.reset()
    out = m.job("upscale")
    here, _ = did(m)
    logs = a.set()["log"] + b.set()["log"]
    check("another quality only makes the videos again, on this PC, also "
          "when it does not take part", len(here) == 7
          and set(here.values()) == {"video"} and logs == []
          and out["gpus"] == {"This PC": 7}, (here, logs))
    # the refine's settings
    m.change(lambda p: p["settings"].update(upscale_steps=7))
    a.reset(), b.reset()
    out = m.job("upscale")
    check("other steps make them all again, on the workers",
          "This PC" not in out["gpus"] and sum(out["gpus"].values()) == 7
          and did(m)[0] == {}, out)

    # one chain's noise seed is another: its upscales do not count
    root, _, x = manifest(m, "s4")
    path = os.path.join(root, "chain.json")
    m.plan_of.write_json(path, dict(m.plan_of.read_json(path), seed=5))
    out = m.job("upscale")
    check("an upscale with another seed than its chain's is made again",
          sum(out["gpus"].values()) == 1
          and manifest(m, "s4")[2]["settings"]["seed"] == 5, out)
    # and one that was decoded by older code
    root, clip, x = manifest(m, "s2")
    m.plan_of.write_json(os.path.join(m.plan_of.clip_dir(root, clip),
                                      "manifest.json"), dict(x, decode="old"))
    out = m.job("upscale")
    check("one with an old record is not skipped, but left to Chain Upscale "
          "here", out["gpus"] == {"This PC": 1}, out)
    m.plan_of.write_json(os.path.join(m.plan_of.clip_dir(root, clip),
                                      "manifest.json"), x)

    # from before the notes
    root, clip, x = manifest(m, "s5")
    path = os.path.join(m.plan_of.clip_dir(root, clip), "manifest.json")
    m.plan_of.write_json(path, {k: v for k, v in x.items()
                                if not k.startswith("mv_")})
    out = m.job("upscale")
    check("one without our notes stays here, and gets them",
          out["gpus"] == {"This PC": 1}
          and "mv_key" in manifest(m, "s5")[2]
          and "mv_latent_key" in manifest(m, "s5")[2], out)

    # the clip is rendered again while its upscale is away
    m.change(lambda p: p["settings"].update(upscale_steps=5))
    a.reset(), b.reset()
    a.set(hold=["prompt 4"])
    m.use(a, master=False)
    chain, clip = m.slot("s4")
    old = manifest(m, "s4")[2]

    def redo(e):
        with open(m.R._slot(chain, clip), "rb") as f:
            data = f.read()
        tmp = m.R._slot(chain, clip) + ".new"
        with open(tmp, "wb") as f:
            f.write(data + b" ")
        os.replace(tmp, m.R._slot(chain, clip))
        check("the old upscale is there until the new one is stored",
              manifest(m, "s4")[2] == old)
        a.set(hold=[])
    on(m, starts("s4"), redo)
    out = m.job("upscale", shots=["s4"])
    root, _, x = manifest(m, "s4")
    log = [e for e in a.set()["log"] if e[0] == "start"]
    check("an upscale of a clip that was changed meanwhile is thrown away "
          "and made again from the new one", len(log) == 2
          and out["gpus"] == {"GPU A": 1}
          and x["source"] == m.plan_of.stamp(m.R._slot(chain, clip)),
          (log, out))

    # somebody else upscales the same clip meanwhile, on a server that
    # shares the folders
    m.change(lambda p: p["settings"].update(upscale_steps=4))
    a.reset()
    a.set(hold=["prompt 4"])

    def other(e):
        m.plan_of.write_json(os.path.join(
            m.plan_of.clip_dir(root, clip), "manifest.json"),
            dict(manifest(m, "s4")[2], elsewhere=True))
        a.set(hold=[])
    on(m, starts("s4"), other)
    m.job("upscale", shots=["s4"])
    log = [e for e in a.set()["log"] if e[0] == "start"]
    check("an upscale finished elsewhere meanwhile is not replaced by the "
          "late one", len(log) == 2, log)

    # a result that is not what was asked for
    m.change(lambda p: p["settings"].update(upscale_steps=6))
    a.reset()
    keep = m.F.Client.fetch
    before = {k: (sha(k)) for k in all_files(root)}
    for text, change in (
            ("without the song", lambda x: x["mp4_key"].pop("song")),
            ("with another seed", lambda x: x["settings"].update(seed=1)),
            ("with another quality", lambda x: x["mp4_key"].update(
                encode="CRF 1, slow, 320k, CPU")),
            ("half finished", lambda x: x.update(mp4_done=False)),
            ("not decoded today's way", lambda x: x.update(decode="cold"))):
        def fetch(self, jid, item, path):
            keep(self, jid, item, path)
            if item["name"] == "manifest.json":
                x = m.plan_of.read_json(path)
                change(x)
                m.plan_of.write_json(path, x)
        m.F.Client.fetch = fetch
        m.job("upscale", shots=["s4"], error=True)
        check("an upscale that comes back %s is refused, and nothing of the "
              "old one is lost" % text, "other settings" in str(m.error)
              and before == {k: sha(k) for k in all_files(root)}, m.error)
    m.F.Client.fetch = keep

    # storing it fails halfway
    real = m.view._TakeChange.install
    count = []

    def install(self, src, dst):
        count.append(dst)
        if len(count) == 2:
            raise OSError("the disk is full")
        return real(self, src, dst)
    m.view._TakeChange.install = install
    m.job("upscale", shots=["s4"], error=True)
    m.view._TakeChange.install = real
    check("when it cannot be stored whole, the old one is put back",
          "disk is full" in str(m.error)
          and before == {k: sha(k) for k in all_files(root)},
          (m.error, set(all_files(root)) ^ set(before)))

    # another container
    a.reset()
    m.job("upscale", shots=["s4"])
    check("and the next try is stored", manifest(m, "s4")[2]["settings"][
        "sigmas"] == 6 and manifest(m, "s4")[2]["mv_gpu"] == "GPU A")
    guard_checks(m, a)


def guard_checks(m, a):
    """Another pack's node that guards the upscale is in the workflow."""
    up = m.up
    real = up._guard_class
    up._guard_class = lambda name: object if name == "Guard" else None
    m.change(lambda p: p["settings"].update(upscale_steps=8))
    a.reset()
    m.use(a, master=False)
    render = m.R.upscale
    m.R.upscale = lambda pid, graph, *rest: render(
        pid, {"5": {"class_type": "Guard", "inputs": {}}}, *rest)
    out = m.job("upscale", shots=["s4"])
    m.R.upscale, up._guard_class = render, real
    check("a node that guards the upscale keeps the job on this PC, and the "
          "answer says so", out["gpus"] == {"This PC": 1}
          and "Guard" in out["notes"][0] and a.set()["log"] == [], out)


def all_files(root):
    return [os.path.join(d, f) for d, _, names in os.walk(root)
            for f in names]


def song_checks(m, a):
    """The same file, but another decoder over there."""
    m.project([(0, CUT, {})])
    m.use(a, master=False)
    a.reset()
    real = m.F.Client.ours

    def ours(self, path, data=None, **query):
        got = real(self, path, data, **query)
        if path == "check" and "song" in got:
            got["song"][0] -= 1105
        return got
    m.F.Client.ours = ours
    out = m.job()
    m.F.Client.ours = real
    check("a worker that reads the song at another length gets no shot",
          out["gpus"] == {"This PC": 1} and "reads the song differently"
          in out["notes"][0] and not any(
              e[0] == "start" for e in a.set()["log"]), out)


def card_checks(m, a, b):
    """The text encoder and VAEs on this PC's second card: a worker that
    renders on that card is left out, others are not."""
    vram = m.F.mv_worker.vram
    vram._CARDS[0] = [
        {"id": "uuid-m", "name": "RTX 5060 Ti", "gb": 16.0, "main": True,
         "index": 0},
        {"id": "uuid-b", "name": "RTX 4060 Ti", "gb": 16.0, "main": False,
         "index": 1}]
    a.reset(), b.reset()
    a.set(card="uuid-b"), b.set(card="uuid-c")
    try:
        both = {"text_encoder_gpu": "uuid-b", "vae_gpu": "uuid-b"}
        why = "its graphics card (RTX 4060 Ti) holds this project's "
        for settings, held in (
                (both, "text encoder and VAEs"),
                ({"text_encoder_gpu": "uuid-b"}, "text encoder"),
                ({"vae_gpu": "uuid-b"}, "VAEs")):
            m.project(TWO, settings)
            a.reset(), b.reset()
            m.use(a, b, master=False)
            out = m.job()
            listed = m.F.gpus(m.id)["gpus"]
            check("%s on the second card: its worker is left out, with the "
                  "reason, and another is used" % held,
                  out["notes"] == ["GPU A was not used: %s%s." % (why, held)]
                  and out["gpus"] == {"GPU B": 2} and a.set()["log"] == [],
                  out)
            check("%s: the panel's list says the same" % held,
                  [(g["state"], g["why"]) for g in listed[1:]]
                  == [("out", why + held), ("ready", "")], listed)
            sent = [e for e in b.set()["log"] if e[0] == "start"]
            check("%s: the other worker made them" % held, len(sent) == 2, sent)
        for settings, text in (
                ({}, "no card chosen"),
                ({"text_encoder_gpu": "uuid-m", "vae_gpu": "uuid-m"},
                 "the main card chosen"),
                ({"text_encoder_gpu": "uuid-gone"}, "a card that is gone"),
                ({"text_encoder_gpu": "uuid-b", "clip_file": "qwen.gguf"},
                 "a GGUF encoder, which stays on the main card")):
            m.project(TWO, {k: v for k, v in settings.items()
                            if k != "clip_file"})
            st = dict(m.J.load(m.id)["settings"], **settings)
            check("%s holds no worker's card" % text,
                  m.F.held(st, "render") == {}, m.F.held(st, "render"))

        # an upscale encodes no prompt, and a card changes nothing made
        m.project(TWO)
        a.reset(), b.reset()
        m.use(master=None)
        m.job()
        st = m.J.load(m.id)["settings"]
        check("the clean-up between steps is on unless switched off",
              st["clear_card"] is True, st)
        m.change(lambda p: p["settings"].update(text_encoder_gpu="uuid-b",
                                                clear_card=False))
        render = sys.modules[m.M.__package__ + ".mv_render"]
        rows = render.rows_of(m.J.load(m.id))
        plan = m.J.load(m.id)
        check("switching it off reaches the render",
              render.state_for(plan, rows[0], plan["shots"][0])["clear_card"]
              is False)
        check("choosing a card leaves finished shots current",
              set(m.status().values()) == {"done"}, m.status())
        m.use(a, master=False)
        out = m.job("upscale")
        check("an upscale with only the encoder there keeps the worker",
              out["notes"] == [] and out["gpus"] == {"GPU A": 2}, out)
        m.change(lambda p: p["settings"].update(vae_gpu="uuid-b"))
        m.job("upscale")
        here, _ = did(m)
        check("and finished upscales are not made again",
              set(here.values()) <= {"nothing"}
              and all(m.M.upscales(m.J.load(m.id),
                                   m.J.load_progress(m.id)).values()), here)

        def spectrum(on):
            m.change(lambda p: p["settings"].update(
                patches={"spectrum": {"enabled": on}}))
            return set(m.status().values()), all(m.M.upscales(
                m.J.load(m.id), m.J.load_progress(m.id)).values())
        check("Spectrum on: shots are kept as an older look, upscales stay",
              spectrum(True) == ({"look"}, True), spectrum(True))
        check("and off again: as if it was never on",
              spectrum(False) == ({"done"}, True), spectrum(False))
        m.change(lambda p: p["settings"].update(upscale_steps=7))
        a.reset()
        out = m.job("upscale")
        check("an upscale with the VAEs there leaves that worker out",
              out["gpus"] == {"This PC": 2} and "holds this project's VAEs"
              in out["notes"][0] and a.set()["log"] == [], out)
    finally:
        vram._CARDS[0] = None
        a.set(card=""), b.set(card="")


# a model and an encoder that only worker A has, under the id use() gives it
Q4 = {"0": {"model_file": "q4.safetensors", "clip_file": "te.safetensors"}}
MINE = ["q4.safetensors", 5]
# two runs, the first with the most frames
RUN2 = [(0, CUT, {}), (80, ON, {}), (150, CUT, {}), (200, ON, {})]


def record(m, shot):
    """The model written down with a render: the same in both places."""
    entry = m.R._picked(*m.slot(shot))[1]
    both = [m.R._note(entry)[1].get("model"),
            m.J.load_progress(m.id)["shots"][shot].get("model")]
    return both[0] if both[0] == both[1] else both


def busy(w):
    w.set(foreign=True)
    w.ask("/prompt", {"prompt": {"1": {"class_type": "foreign"}}})
    w.until(lambda s: s["queue"] == [1, 0])


def free(w):
    w.set(foreign=False)
    w.until(lambda s: s["queue"] == [0, 0])


def quant_checks(m, a, b):
    """A worker with a video model and a text encoder of its own."""
    F = m.F
    try:
        a.reset(), b.reset()
        a.set(models={"q4.safetensors": 5, "te.safetensors": 6})
        plan = m.project(TWO, {"gpu_models": Q4})
        m.use(a, b, master=False)
        for w in (a, b):
            w.set(hold=["*"])
        seen = set()

        def both(e):
            if e.get("stage") == "sample":
                seen.add(e["gpu"])
                if len(seen) == 2:
                    a.set(hold=[]), b.set(hold=[])
        m.on = both
        out = m.job()
        used = [w.set()["used"] for w in (a, b)]
        check("a worker is told to use its own files, another one the "
              "project's", out["gpus"] == {"GPU A": 1, "GPU B": 1}
              and [u[0][1:] for u in used] == [
                  ["q4.safetensors", "te.safetensors", "diffusion"],
                  ["h3.safetensors", "qwen.safetensors", "diffusion"]],
              (out, used))
        spans = m.spans()
        theirs = next(s for s in spans if spans[s][2] == "GPU A")
        other = next(s for s in spans if s != theirs)
        check("the note says which model made it when it was the worker's own",
              record(m, theirs) == MINE and record(m, other) is None,
              (record(m, theirs), record(m, other)))
        check("such a shot is as finished as any other",
              set(m.status().values()) == {"done"}, m.status())
        a.reset(), b.reset()
        m.use(a, b)
        out = m.job()
        changed = m.job(shots="changed")
        check("a second Render makes nothing", out["of"] == changed["of"] == 0
              and a.set()["log"] == b.set()["log"] == [], out)
        for now in ({}, {"0": {"model_file": "x"}},
                    dict(Q4, **{"1": {"model_file": "y"}})):
            old = m.J.load(m.id)
            m.J.save(dict(old, settings=dict(old["settings"], gpu_models=now)),
                     old["revision"])
            new = m.J.load(m.id)
            check("other files for the workers change no shot, nor the "
                  "approval: %s" % list(now), set(m.status().values())
                  == {"done"} and new["approved"] == new["revision"],
                  m.status())

        # upscaled with it
        m.change(lambda p: p["settings"].update(gpu_models=Q4))
        a.reset(), b.reset()
        m.use(a, master=False)
        out = m.job("upscale")
        marks = m.M.upscales(m.J.load(m.id), m.J.load_progress(m.id))
        check("an upscale is refined with the worker's own model, and says "
              "so", out["gpus"] == {"GPU A": 2} and all(
                  u[1] == "q4.safetensors" for u in a.set()["used"])
              and all(manifest(m, s)[2]["mv_model"] == MINE
                      for s in ("s1", "s2")) and all(marks.values()), out)
        for text, now in (("a second Upscale", Q4), ("without its own files",
                                                     {})):
            m.change(lambda p: p["settings"].update(gpu_models=now))
            a.reset()
            out = m.job("upscale")
            check("%s makes nothing" % text, out["gpus"] == {}
                  and did(m)[0] == {} and a.set()["log"] == [], out)
        m.use(master=None)
        m.job("upscale")
        check("nor does Chain Upscale here",
              set(did(m)[0].values()) == {"nothing"}, did(m)[0])
        m.change(lambda p: p["settings"].update(crf=20))
        m.job("upscale")
        check("another quality only makes the videos again, and the record "
              "keeps the model", set(did(m)[0].values()) == {"video"}
              and manifest(m, "s1")[2]["mv_model"] == MINE, did(m)[0])
        m.change(lambda p: p["settings"].update(upscale_steps=7))
        m.job("upscale")
        check("an upscale made again here has no such record",
              set(did(m)[0].values()) == {"latent"}
              and "mv_model" not in manifest(m, "s1")[2], did(m)[0])

        # only the encoder
        m.project(TWO, {"gpu_models": {"0": {"clip_file": "te.safetensors"}}})
        a.reset()
        m.use(a, master=False)
        out = m.job()
        check("only a text encoder of its own: the video model is the "
              "project's", [u[1:3] for u in a.set()["used"]]
              == [["h3.safetensors", "te.safetensors"]] * 2
              and record(m, "s1") is None, a.set()["used"])

        # what is there, and what is not
        for own, word in (
                ({"model_file": "gone.gguf"}, "model gone.gguf is not there"),
                ({"clip_file": "sub\\te9.safetensors"},
                 "text encoder sub/te9.safetensors is not there")):
            m.project(TWO, {"gpu_models": {"0": own}})
            a.reset()
            m.use(a)
            out = m.job()
            check("a file of its own that is missing leaves it out, by name: "
                  "%s" % word, out["gpus"] == {"This PC": 2} and word
                  in out["notes"][0] and a.set()["log"] == [], out)
            row = m.F.gpus(m.id)["gpus"][1]
            check("the panel's list says the same, and what it has instead",
                  row["state"] == "out" and word in row["why"]
                  and "q4.safetensors" in row["models"]
                  and "te.safetensors" in row["clips"], row)
        # a slow worker: the lists are asked for beside the checks
        m.project(TWO)
        once, ask = m.F.Client.once, m.F.ASK

        def slow(self, path, *args, **kw):
            if path.endswith(("/check", "/models")):
                time.sleep(1.2)
            return once(self, path, *args, **kw)
        m.F.Client.once, m.F.ASK = slow, 3.4
        try:
            row = m.F.gpus(m.id)["gpus"][1]
        finally:
            m.F.Client.once, m.F.ASK = once, ask
        check("a slow worker that is ready also says which models it has",
              row["state"] == "ready" and row["models"] and row["clips"], row)
        # the master has other files of these names
        for n in ("q4", "te"):
            with open(os.path.join(m.root, "models", n + ".safetensors"),
                      "wb") as f:
                f.write(b"another size")
        m.project([(0, CUT, {})], {"gpu_models": Q4})
        a.reset()
        m.use(a, master=False)
        listed = m.F.gpus(m.id)["gpus"][1]
        out = m.job()
        check("its size is not compared with a file of that name here",
              listed["state"] == "ready" and out["gpus"] == {"GPU A": 1}
              and record(m, "s1") == MINE, (listed, out))
        a.set(models={"turbo.safetensors": 9})
        m.project([(0, CUT, {})], {"gpu_models": Q4})
        out = m.job()
        a.set(models={"turbo.safetensors": 7})
        check("a LoRA still has to be the same", "LoRA turbo.safetensors is "
              "another file there" in out["notes"][0], out)

        # GGUF goes by the file's ending
        a.set(models={"q4.gguf": 4})
        own = {"0": {"model_file": "q4.gguf"}}
        m.project([(0, CUT, {})], {"gpu_models": own})
        out = m.job()
        check("a GGUF model on a worker without its loader: left out, with "
              "the reason", "GGUF model needs ComfyUI-GGUF"
              in out["notes"][0], out)
        a.set(nodes=["UnetLoaderGGUF"])
        a.reset()
        m.project([(0, CUT, {})], {"gpu_models": own})
        out = m.job()
        check("with it, a GGUF model next to the project's safetensors",
              a.set()["used"] == [["prompt 1", "q4.gguf", "qwen.safetensors",
                                   "gguf"]], (out, a.set()["used"]))
        project = {"source_type": "gguf", "model_file": "h3.gguf",
                   "clip_file": "c.gguf"}
        check("and the other way round; without a model of its own the kind "
              "stays the project's",
              F.with_own(project, {"model_file": "Q8.safetensors"})
              == {"source_type": "diffusion", "model_file": "Q8.safetensors",
                  "clip_file": "c.gguf"} and F.with_own(project, {
                      "clip_file": "t.safetensors"})["source_type"] == "gguf"
              and F.with_own({"model_file": "a.sft"}, {"model_file": "B.GGUF"})
              ["source_type"] == "gguf")
        check("a setting that is damaged is no file", [F.own_files(
            {"gpu_models": g}, "0") for g in (
                None, [], {"0": 5}, {"0": {"model_file": 5}},
                {"0": {"model_file": " ", "vae_file": "v"}},
                {"1": {"model_file": "x"}})] == [{}] * 6)

        # an upscale without refine uses no video model at all
        m.project(RUN2, {"gpu_models": {"0": {"model_file": "gone"}},
                         "refine": False})
        m.use(master=None)
        m.job()
        a.reset()
        m.use(a, master=False)
        out = m.job("upscale")
        check("without refine a missing model of its own does not matter, "
              "and none is written down", out["gpus"] == {"GPU A": 4}
              and "mv_model" not in manifest(m, "s1")[2], out)

        # Stop, a new seed and a failure are as ever
        m.project([(0, CUT, {}), (60, ON, {})], {"gpu_models": Q4})
        a.reset()
        a.set(hold=["prompt 1"])

        def again(e):
            m.V.ask(m.id, e["shot"], e["attempt"], "again")
            threading.Thread(target=lambda: (a.until(
                lambda s: ["ended"] in s["log"]), a.set(hold=[])),
                daemon=True).start()
        on(m, starts("s1"), again)
        out = m.job()
        log = [e for e in a.set()["log"] if e[0] == "start"]
        check("Try a new seed makes the shot again with another seed",
              out["made"] == ["s1", "s2"] and len(log) == 3
              and log[0][3] != log[1][3] and record(m, "s1") == MINE
              and set(m.status().values()) == {"done"}, (out, log))
        m.project([(0, CUT, {}), (60, ON, {})], {"gpu_models": Q4})
        a.reset()
        a.set(hold=["*"])

        def halt(e):
            base.STOP[0] = True
        on(m, starts("s1"), halt)
        m.job(error=True)
        base.STOP[0] = False
        now = a.until(lambda s: s["queue"] == [0, 0])
        check("Stop ends the job, and stops that shot",
              type(m.error) is base.Interrupted and len(now["interrupts"])
              == 1 and set(m.status().values()) == {"missing"}
              and m.temp() == [], m.error)
    finally:
        a.reset(), b.reset()
        a.set(models={"q4.safetensors": None, "te.safetensors": None,
                      "q4.gguf": None})
        for n in ("q4", "te"):
            path = os.path.join(m.root, "models", n + ".safetensors")
            if os.path.exists(path):
                os.remove(path)


def stay_checks(m, a, b):
    """A shot that carries on stays on the model of the one before it."""
    def two_runs(**settings):
        """Run one was made here, run two on A with its own model: only
        their first shots so far."""
        m.project(RUN2, dict({"gpu_models": Q4}, **settings))
        a.reset(), b.reset()
        m.use(master=None)
        m.job(shots=["s1"])
        m.use(a, master=False)
        m.job(shots=["s3"])
        a.reset()

    def gpu_of(shot):
        return m.spans()[shot][2]
    a.reset(), b.reset()
    a.set(models={"q4.safetensors": 5, "te.safetensors": 6})
    try:
        # one job: this PC has nothing else to do and still waits for A
        m.project(RUN2, {"gpu_models": Q4})
        m.use(a)
        a.set(hold=["*"])

        def hook(what, st, send):
            if st["user_prompt"] == "prompt 1":
                a.until(lambda s: any(e[0] == "start" for e in s["log"]))
            if st["user_prompt"] == "prompt 2":
                # this PC is free while A still makes the third one
                threading.Timer(0.5, lambda: a.set(hold=[])).start()
        m.hook = hook
        with this_pc_first(m):
            out = m.job()
        m.hook = lambda what, st, send: None
        check("in one job each run stays where it was started",
              [gpu_of(s) for s in ("s1", "s2", "s3", "s4")]
              == ["This PC"] * 2 + ["GPU A"] * 2, m.spans())
        check("and every shot is finished", set(m.status().values())
              == {"done"} and [record(m, s) for s in ("s1", "s2", "s3", "s4")]
              == [None, None, MINE, MINE] and m.right("s4"), out)

        # across two jobs
        two_runs()
        m.use(a)
        out = m.job()
        check("also in a later job, though this PC is free before A has "
              "even answered", (gpu_of("s2"), gpu_of("s4"))
              == ("This PC", "GPU A") and set(m.status().values())
              == {"done"}, m.spans())
        two_runs()
        m.use(a, b, master=False)
        out = m.job()
        check("a worker with the project's files counts as this PC does",
              (gpu_of("s2"), gpu_of("s4")) == ("GPU B", "GPU A"), m.spans())

        # busy with a shot of this job: waited for
        m.project(RUN2, {"gpu_models": Q4})
        a.reset()
        m.use(a, master=False)
        m.job(shots=["s1", "s3"])
        m.use(a, b)
        a.reset()
        a.set(hold=["*"])
        on(m, starts("s2"), lambda e: threading.Timer(
            0.5, lambda: a.set(hold=[])).start())
        on_first = m.on
        m.on = lambda e: (on_first(e), on_first(dict(e, shot="s2"))
                          if e.get("shot") == "s4" else None)
        out = m.job()
        check("a GPU that makes another shot of this job is waited for, with "
              "two others free", out["gpus"] == {"GPU A": 2}, m.spans())

        # nobody has it any more
        for text, setup in (
                ("its own file is gone", lambda: a.set(
                    models={"q4.safetensors": None})),
                ("it has another own model now", lambda: (
                    a.set(models={"q5.safetensors": 5}),
                    m.change(lambda p: p["settings"].update(gpu_models={
                        "0": {"model_file": "q5.safetensors"}})), busy(a))),
                ("another file has that name now", lambda: (
                    a.set(models={"q4.safetensors": 8}), busy(a))),
                ("it is busy with work of its own", lambda: busy(a)),
                ("it fails there", lambda: a.set(fail={"prompt 4": 1}))):
            two_runs()
            setup()
            m.use(a)
            out = m.job(shots=["s4"])
            free(a)
            a.set(models={"q4.safetensors": 5, "q5.safetensors": None}
                  if "another own" in text else {"q4.safetensors": 5})
            check("%s: this PC makes the shot" % text,
                  out["gpus"] == {"This PC": 1} and m.status()["s4"] == "done"
                  and record(m, "s4") is None, (out, m.error))
        # it goes away while the shot waits for it
        two_runs()
        m.use(a)
        once, dead = m.F.Client.once, []

        def silent(self, path, *args, **more):
            if dead or path.endswith("/check"):
                dead.append(path)       # greeted, and never heard again
                raise m.F.NoAnswer()
            return once(self, path, *args, **more)
        m.F.Client.once = silent
        out = m.job(shots=["s4"])
        m.F.Client.once = once
        check("a worker that is lost before it is ready is not waited for "
              "any longer", dead and out["gpus"] == {"This PC": 1}
              and "does not answer" in out["notes"][0], out)

        # a take from somewhere else says nothing about its model
        two_runs()
        chain, clip = m.slot("s3")
        latent, video, join = m.files("s3")
        entry = m.R._picked(chain, clip)[1]
        folder = os.path.join(m.root, "taken")
        os.makedirs(folder, exist_ok=True)
        new = []
        for path, name in ((latent, "x.safetensors"), (video, "x.mp4")):
            new.append(os.path.join(folder, name))
            with open(path, "rb") as f, open(new[-1], "wb") as g:
                g.write(f.read())
        m.view.publish_take(chain, clip, *new, {
            k: v for k, v in entry.items()
            if k not in ("take", "made", m.R.NOTE)})
        m.use(a)
        before = m.R.in_use(m.row("s3"), m.J.load_progress(m.id)["shots"][
            "s3"], m.J.load(m.id)["song"]["name"])
        out = m.job(shots=["s4"])
        check("after a take of the Nexus panel was picked, the shot goes to "
              "the project's model", before and "model" not in before
              and out["gpus"] == {"This PC": 1}, (before, out))

        # upscales
        m.project(RUN2, {"gpu_models": Q4})
        m.use(master=None)
        m.job()
        m.job("upscale", shots=["s1"])
        m.use(a, master=False)
        a.reset()
        m.job("upscale", shots=["s3"])
        m.use(a)
        out = m.job("upscale", shots=["s2", "s4"])
        check("an upscale is refined with the model of the one before it",
              (gpu_of("s2"), gpu_of("s4")) == ("This PC", "GPU A"),
              (out, m.spans()))
        m.change(lambda p: p["settings"].update(refine=False))
        m.use(a, master=False)
        m.job("upscale", shots=["s1", "s3"])
        busy(a)
        m.use(a)
        out = m.job("upscale", shots=["s2", "s4"])
        free(a)
        check("without refine the model does not matter",
              out["gpus"] == {"This PC": 2}, out)
    finally:
        a.reset(), b.reset()
        a.set(models={"q4.safetensors": None, "te.safetensors": None})


def rule_checks(m):
    """Every state the GPUs can be in, without any thread: whoever is asked,
    there is always one that will come for a shot that waits."""
    import itertools
    F = m.F
    own, theirs = ("q4", 5), ("h3", 7)

    class Job:
        kind, plan_id, before = "render", "p", None
        todo = [{"id": "s2", "chain": "r", "clip": 2, "first": False,
                 "sampled": 56}]

        def where(self, row):
            return self.at

        def label(self, row):
            return row["id"]

        def model_before(self, row):
            return self.before

    def farm(states, takes_part=True, before=None, where=F.ANY, failed=(),
             first=False, quants=True, lost=(), held=None):
        """states: one for each worker, the first of which has its own."""
        job = Job()
        job.before, job.at = before and list(before), where
        f = F.Farm(job, {}, lambda **k: None)
        f._project = lambda: types.SimpleNamespace(
            set_failed=lambda *a: None, set_running=lambda *a: None)
        f.quants, f.takes_part, f.master.model = quants, takes_part, theirs
        for k, state in enumerate(states):
            g = F._Gpu("AB"[k], "local")
            g.model = theirs if k else own if state != "new" else ("q4", None)
            if state != "new":      # as it is made, it has not said a word
                g.ready = True
            g.busy, g.out = state == "busy", "gone" if state == "out" else ""
            f.workers.append(g)
        every = [f.master] + f.workers
        f.shots[0].failed = [every[k] for k in failed]
        f.shots[0].lost = [every[k] for k in lost]
        f.shots[0].first = first
        # out of use ends it, as _leave_out does
        if held and not every[held].out:
            every[held].held = f.shots[0]
        return f, every

    def takers(f, every):
        """Who would get the shot if asked now: this PC, A, B."""
        return [int(f._next(g) is not None) for g in every if not g.out
                or g is f.master]
    check("a worker is not ready before it has said so",
          F._Gpu("This PC").ready and not F._Gpu("A", "local").ready
          and not F._Gpu("A", None).ready)
    stuck, risked, count = [], [], 0
    F.log.disabled = True       # a traceback for each shot that is given up
    for states in itertools.product(("new", "idle", "busy", "out"), repeat=2):
        for (part, before, where, failed, first, lost,
             held) in itertools.product(
                (True, False), (None, own, theirs, ("other", 1)),
                (F.ANY, F.HERE), ((), (0,), (1,), (2,), (1, 2)),
                (False, True), ((), (1,), (2,), (1, 2)), (None, 1, 2)):
            state = (states, part, before, where, failed, first, lost, held)
            f, every = farm(states, part, before, where, failed, first,
                            lost=lost, held=held)
            shot = f.shots[0]
            shot.where = where
            if failed and not f._others(shot):
                if not f._over() or shot.state != "failed":
                    stuck.append((states, part, "never given up"))
                continue
            count += 1
            # a GPU that is not ready says so soon, or is out; one that is
            # busy is asked again. Everybody else takes the shot when asked.
            come = [g for g in f._others(shot) if f._next(g) is shot]
            # The one it is kept for is not asked whether it is free.
            idle = [g for g in come if g.ready
                    and (not g.busy or g.held is shot)]
            soon = [g for g in f._others(shot) if not g.ready]
            there = [g for g in f._others(shot) if g.ready and not g.busy]
            if not (idle or soon or come and not there):
                stuck.append(state)
            if any(g in shot.lost for g in come) and any(
                    g not in shot.lost for g in idle):
                risked.append(state)
    F.log.disabled = False
    check("in none of %d states a shot waits for nobody" % count,
          count > 6000 and not stuck, stuck[:3])
    check("and a GPU that dropped out of a shot gets it only when no other "
          "will come for it", not risked, risked[:3])
    for text, more, want in (
            ("A made the one before: A", dict(before=own), [0, 1, 0]),
            ("this PC did: this PC and B", {}, [1, 0, 1]),
            ("a model nobody has: anyone", dict(before=("x", 1)), [1, 1, 1]),
            ("another file of that name: anyone", dict(before=("q4", 9)),
             [1, 1, 1]),
            ("it failed on A: this PC has the last try", dict(
                before=own, failed=(1,)), [1, 0, 0]),
            ("the user wants it again: anyone", dict(before=own, first=True),
             [1, 1, 1]),
            ("an upscale that only this PC can do", dict(
                before=own, where=F.HERE), [1, 0, 0]),
            ("A dropped out of it, which made the one before: this PC and B",
             dict(before=own, lost=(1,)), [1, 0, 1]),
            ("both dropped out of it: this PC", dict(before=own, lost=(1, 2)),
             [1, 0, 0]),
            ("both did, and this PC is switched off: anyone", dict(
                takes_part=False, lost=(1, 2)), [0, 1, 1]),
            ("A did, and it failed on this PC: B", dict(
                before=own, lost=(1,), failed=(0,)), [0, 0, 1]),
            ("it is kept for B, whatever model it wants", dict(
                before=own, held=2), [0, 0, 1]),
            ("kept for A, which dropped out of it: A", dict(
                lost=(1,), held=1), [0, 1, 0]),
            ("kept for B, where it may not be made: this PC", dict(
                where=F.HERE, held=2), [1, 0, 0]),
            ("kept for B, where it failed: this PC has the last try", dict(
                quants=False, failed=(2,), held=2), [1, 0, 0]),
            ("no model of its own in use: as before", dict(
                before=own, quants=False), [1, 1, 1])):
        f, every = farm(("idle", "idle"), **more)
        got = takers(f, every)
        check("who may make it: " + text, got == want, got)
    for text, states, want in (
            ("A is not ready yet: it is waited for", ("new", "idle"),
             [0, 1, 0]),
            ("A has other work: anyone", ("busy", "idle"), [1, 1, 1]),
            ("A is out: this PC and B", ("out", "idle"), [1, 1]),
            ("everybody is out: this PC", ("out", "out"), [1])):
        got = takers(*farm(states, before=own))
        check("who may make it: " + text, got == want, got)
    # what has to be the same for a shot to be taken over
    parcel = F.Parcel("render", {"clip": 1, "sampled": 50}, "")
    parcel.job.update(state={"seed": 1}, files=[{"role": "ref", "n": None,
                                                 "ext": "png", "hash": "a"}])
    gpu = types.SimpleNamespace(want={"weights": [["model", "m", 1]],
                                      "patches": []}, record=None)
    keys, version = [parcel.key(gpu)], m.W.VERSION
    same = parcel.key(gpu) == keys[0]
    for change in (lambda: parcel.job["state"].update(seed=2),
                   lambda: parcel.job["files"][0].update(hash="b"),
                   lambda: parcel.job["files"][0].update(role="slot"),
                   lambda: gpu.want["weights"][0].__setitem__(2, 2),
                   lambda: gpu.want["patches"].append("sparse"),
                   lambda: setattr(gpu, "record", ["m", 3]),
                   lambda: setattr(parcel, "length", [1, 2]),
                   lambda: setattr(m.W, "VERSION", "0")):
        change()
        keys.append(parcel.key(gpu))
    m.W.VERSION = version
    check("another setting, file, model, patch, song length or version of "
          "this pack is another shot", same and len(set(keys)) == 9, keys)
    # two workers have the same shot: it is kept for one of them
    f, every = farm(("new", "new"), quants=False)
    f.job.rows = f.job.todo
    for g in every[1:]:
        g.note = {"shot": "s2", "kind": "render", "job": "j", "prompt": "p",
                  "key": "k"}
    got = [f._claim(g) for g in every[1:]]
    check("a shot two workers have is kept for one", got == [True, False]
          and takers(f, every) == [0, 1, 0], got)
    f._leave_out(every[1], "x", 1.0)
    check("and for nobody once that one is out", takers(f, every) == [1, 1],
          takers(f, every))
    check("so the other one can have it", f._claim(every[2]) is True
          and takers(f, every) == [0, 1], takers(f, every))
    # one that was out and answers, with something in its queue
    for text, queue, state, taken, want in (
            ("only the shot kept for it", 1, "running", False, ""),
            ("other work too", 2, "running", False, F.BUSY),
            ("that shot, which another GPU takes meanwhile", 1, "running",
             True, F.BUSY),
            ("other work, and the shot is made", 1, "done", False, F.BUSY),
            ("a shot it does not know", 1, "gone", False, F.BUSY)):
        f, every = farm(("out",), quants=False)
        gpu, shot, f.job.rows = every[1], f.shots[0], f.job.todo
        gpu.entry, gpu.want = {"name": "A"}, {"state": {}, "kind": "render",
                                   "weights": [], "patches": []}
        gpu.note = {"shot": "s2", "kind": "render", "job": "j",
                    "prompt": "p", "key": "k"}
        old = gpu.note
        f._note = lambda g, note, job=None: setattr(g, "note", note)

        def ours(path, data=None, **query):
            if path == "check" and taken:
                shot.state = "running"
            return {"job": {"state": state}, "hello": {"queue": queue},
                    "check": {}}[path]
        gpu.client = types.SimpleNamespace(ours=ours, cancel=lambda *a: True)
        greet, F.greet = F.greet, lambda *a: ("", {"instance": "x"})
        got = f._greet(gpu)[0]
        F.greet = greet
        check("a worker comes back with %s: %s" % (
            text, "it stays out" if want else "it is used"), got == want
            and (f._next(gpu) is shot) == (not want), (got, gpu.out))
    # told in vain to stop a shot that was given up: told again
    f, every = farm(("idle",), quants=False)
    gpu, f.job.rows, told = every[1], f.job.todo, []
    gpu.note = dict(old, key=None)
    f._note = lambda g, note, job=None: setattr(g, "note", note)
    gpu.client = types.SimpleNamespace(
        ours=lambda *a: {"queue": 1},
        cancel=lambda *a: bool(told.append(a) or len(told) > 1))
    got = [f._free(gpu) for _ in range(3)]
    check("a worker is told to stop a shot until it has heard it",
          got == [False] * 3 and told == [("j", "p")] * 2
          and gpu.note is None, (got, told))
    # still busy long after that: with the old shot, or with its own work
    for state, want in (("running", F.BUSY), ("gone", False)):
        f, every = farm(("idle",), quants=False)
        gpu, f.job.rows = every[1], f.job.todo
        gpu.told = "j", time.monotonic() - F.QUEUED - 1
        gpu.client = types.SimpleNamespace(ours=lambda path, **query: {
            "hello": {"queue": 1}, "job": {"state": state}}[path])
        try:
            got = f._free(gpu)
        except F.Lost as e:
            got = str(e)
        check("a worker that was told to stop has %s: %s" % (
            ("the old shot still", "it is put out") if want else
            ("its own work", "it is waited for")), got == want, got)
    f, every = farm(("idle", "idle"), quants=False)
    every[2].note = old
    f.job.rows = []
    check("one that is not in the project any more is stopped",
          f._claim(every[2]) is False)
    f, every = farm(("idle", "idle"), before=own)
    f.shots[0].row = dict(f.shots[0].row, first=True)
    check("who may make it: a shot that cuts, anyone",
          takers(f, every) == [1, 1, 1])
    f, every = farm(("idle", "idle"), before=("sub\\q4", 5))
    every[1].model = ("sub/q4", 5)
    check("who may make it: a folder is written with either slash",
          takers(f, every) == [0, 1, 0])
    # the last GPU for a shot that failed here is away for a moment only
    f, every = farm(("out",), failed=(0,))
    f.shots[0].why = RuntimeError("x")
    check("a shot that failed is given up when the only other GPU is out: "
          "the job never waits for it", f._over() and f.error is None
          and f.shots[0].state == "failed" and f.bad == 1)
    # out and back, and where a shot can be made is asked only then
    f, every = farm(("out", "out"), quants=False)
    got = f._next(f.master), f.shots[0].where
    every[1].out, every[1].ready = "", True
    check("a worker that is back gets a shot this PC could have made "
          "meanwhile", got == (f.shots[0], None)
          and f._next(every[1]) is f.shots[0]
          and f.shots[0].where == F.ANY, (got, f.shots[0].where))
    f, every = farm(("idle", "idle"))
    gpu, sent = every[1], f.left_out
    gpu.strikes.add(f.shots[0])
    f._leave_out(gpu, "x", 5.0)
    first = f.left_out
    f._leave_out(gpu, "x", 6.0), f._leave_out(every[2], "z", None)
    f._leave_out(gpu, "y", 7.0)
    check("a worker has one line, and a list that was sent stays as it was",
          f.left_out == [{"name": "B", "why": "z"}, {"name": "A", "why": "y"}]
          and first == [{"name": "A", "why": "x"}] and sent == []
          and gpu.rest == 7.0 and not gpu.strikes and not gpu.fell,
          (f.left_out, first))
    f, every = farm(("idle",))
    gpu, rests = every[1], []
    for end in (0, 0, 1, 0, 0, 0):
        if end:
            this = F._Try(f.shots[0], gpu, 1, "")
            f.running = [this]
            f._end = lambda *a: None
            f._finish(this, None)
        else:
            gpu.out = ""
            f._leave_out(gpu, "x", 5.0, had_shot=True)
            rests.append(gpu.rest)
    check("a finished shot starts the count of drop-outs again",
          rests == [5.0] * 4 + [None], rests)
    f, every = farm(("idle", "idle"))
    before = F._Shot({"id": "s1"})
    every[1].strikes.add(before)
    for g in every[1:]:
        this = F._Try(f.shots[0], g, 1, "")
        f.running = [this]
        with f.lock:
            f._strike(this, RuntimeError("x"), "x")
        if g is every[1]:
            check("two failures in a row still put a worker out", g.out)
    f.shots[0].failed = [every[1]]
    every[1].strikes.clear()    # it made another
    with f.lock:
        f.running = [this]
        f._strike(this, RuntimeError("x"), "x")
    check("a shot that fails on a second GPU is no strike for either",
          [g.strikes for g in every] == [set()] * 3
          and not every[2].out, [g.strikes for g in every])
    for ours in (True, False):
        # A failed the shot before this one; B failed this one first
        f, every = farm(("idle", "idle"), failed=(2,))
        every[1].strikes.add(before)
        this = F._Try(f.shots[0], every[1], 1, "")
        f.running = [this]
        with f.lock:
            f._strike(this, RuntimeError("x"), "x", ours=ours)
        check("its strike for another shot stays (%s)" % (
            "this PC's own trouble" if ours else "its own"),
            every[1].strikes == {before} and not every[1].out,
            every[1].strikes)
    # A failed this one, made another, and failed a third
    f, every = farm(("idle", "idle"), failed=(1,))
    every[1].strikes.add(before)
    this = F._Try(f.shots[0], every[2], 1, "")
    f.running = [this]
    with f.lock:
        f._strike(this, RuntimeError("x"), "x")
    check("a strike that is gone already is not taken back from another shot",
          every[1].strikes == {before}, every[1].strikes)
    Job.model_before = lambda self, row: 1 / 0
    check("a record that cannot be read counts as the project's model",
          takers(*farm(("idle", "idle"), before=own)) == [1, 0, 1])


def wait_checks(m):
    """A failed shot and its run, in every state of the shots before."""
    import itertools
    F = m.F

    class Job:
        kind, plan_id = "render", "p"
        todo = [{"id": "%s%d" % (c, k), "chain": c, "clip": k,
                 "first": k == 1, "sampled": 50}
                for c in "xy" for k in (1, 2, 3)]

        def where(self, row):
            return F.ANY

        def blocked(self, row):
            return False            # an older clip is there to go on from
    wrong = []
    for x1, x2 in itertools.product(("done", "failed", "skipped"), repeat=2):
        f = F.Farm(Job(), {}, lambda **k: None)
        s = {x.row["id"]: x for x in f.shots}
        s["x1"].state = x1
        if x1 == "failed":
            f._next(f.master)
            fine = s["x2"].state == "skipped" and s["x2"].after
        else:
            s["x2"].state = x2
            f._next(f.master)
            fine = True
        gone = "failed" in (x1, x2)
        fine = fine and (s["x3"].state == "skipped") == s["x3"].after == gone
        fine = fine and f._next(f.master) is s["y1" if gone else "x3"]
        for k in ("y1", "y2", "y3") if gone else ():
            s[k].state = "done"
        if not fine or f._over() != gone:
            wrong.append((x1, x2, {k: (v.state, v.after)
                                   for k, v in s.items()}))
    check("after a failed shot its run waits, other runs do not, and the job "
          "ends", not wrong, wrong)


def skip_checks(m):
    """Whether a shot can go on after a skip is asked once: it reads the
    whole project, and every GPU asks for work again and again."""
    F, asked, bad = m.F, [], set()
    rows = [{"id": "%s%d" % (c, k), "chain": c, "clip": k, "first": k == 1,
             "sampled": 50} for c in "xyz" for k in (1, 2, 3)]

    class Job:
        kind, plan_id, todo = "render", "p", rows

        def where(self, row):
            return F.ANY

        def blocked(self, row):
            asked.append(row["id"])
            return row["id"] in bad
    f = F.Farm(Job(), {}, lambda **k: None)
    f.takes_part = False
    gpu = F._Gpu("A", "local")
    f.workers = [gpu]
    shots = {s.row["id"]: s for s in f.shots}
    for name, state in (("x1", "skipped"), ("y1", "done"), ("z1", "running")):
        shots[name].state = state
    got = [(f._next(f.master), f._next(gpu).row["id"]) for _ in range(5)]
    check("after a skip only its own run is looked at, and once",
          asked == ["x2"] and got == [(None, "x2")] * 5, (asked, got))
    shots["x2"].state, _ = "skipped", bad.add("x3")
    got = [f._next(gpu).row["id"] for _ in range(3)]
    check("a shot with nothing to go on from is skipped as well",
          asked == ["x2", "x3"] and got == ["y2"] * 3
          and shots["x3"].state == "skipped", (asked, got))
    # handed back: a lot may have changed since
    shots["z1"].state, shots["z2"].state = "skipped", "running"
    this = F._Try(shots["z2"], gpu, 1, "")
    f.running, f._end = [this], lambda t, state: setattr(
        t.shot, "state", state)
    f._next(gpu)
    shots["z2"].goes_on = True
    bad.add("z2")
    f._back(this)
    f._next(gpu)
    check("a shot that comes back is asked about again",
          asked == ["x2", "x3", "z2", "z3"]
          and shots["z2"].state == "skipped", asked)


def main():
    only = sys.argv[1:]
    # a job that never ends says where it hangs
    faulthandler.dump_traceback_later(240, exit=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        a = wt.Worker(os.path.join(folder, "a"))
        b = wt.Worker(os.path.join(folder, "b"))
        root = os.path.join(folder, "master")
        os.makedirs(root)
        m = Master(root, wt.install(root))
        try:
            for part, args in (
                    (share_checks, (a, b)), (follow_checks, (a, b)),
                    (plain_checks, (a,)), (out_checks, (a, b)),
                    (login_checks, (a,)), (fail_checks, (a, b)),
                    (error_waits_checks, (a, b)),
                    (carry_on_checks, (a, b)),
                    (memory_checks, (a,)), (disk_checks, (a, b)),
                    (patience_checks, ()), (left_checks, (a,)),
                    (lost_checks, (a, folder)), (back_checks, (a, b)),
                    (crash_checks, (a, b)),
                    (queue_checks, (a,)),
                    (stop_checks, (a, b)), (drop_checks, (a,)),
                    (take_checks, (a,)), (song_checks, (a,)),
                    (upscale_checks, (a, b)), (card_checks, (a, b)),
                    (rule_checks, ()), (wait_checks, ()),
                    (skip_checks, ()), (quant_checks, (a, b)),
                    (stay_checks, (a, b))):
                if not only or part.__name__.split("_")[0] in only:
                    t = time.monotonic()
                    part(m, *args)
                    print("---- %s %.1fs" % (part.__name__,
                                             time.monotonic() - t))
        finally:
            a.close()
            b.close()
    print()
    print("FAILED: %s" % ", ".join(base.FAILS) if base.FAILS
          else "All music video GPU sharing checks pass.")
    sys.stdout.flush()
    os._exit(1 if base.FAILS else 0)


if __name__ == "__main__":
    main()
