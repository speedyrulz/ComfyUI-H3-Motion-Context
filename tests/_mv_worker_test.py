"""The worker's side of sharing shots between GPUs (mv_worker.py): its
routes, what it writes and deletes, and a shot from start to end.

The routes, the node and the job are the real code, served by a second Python
over HTTP on this PC, with folders of its own. ComfyUI's queue around them
and the sampling are stand-ins. _mv_farm_test.py starts the same worker.
Needs numpy, PyAV and aiohttp. No torch, no ComfyUI, no graphics card.

    python tests/_mv_worker_test.py
"""

import asyncio
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
import uuid

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_test(file):
    name = "h3test" + file[:-3]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(HERE, file))
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


base = load_test("_mv_render_test.py")
check, raises, PKG = base.check, base.raises, base.PKG
WORKER = "/h3_motion_context/music_video/worker/"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------------------
# stand-ins, the same on the master and on a worker
# ---------------------------------------------------------------------------

def install(root):
    """The render test's stand-ins, and what upscale_pass imports of torch."""
    load = base.install(root)
    pkg = sys.modules[PKG]

    def stub(name, **attrs):
        m = types.ModuleType(PKG + "." + name)
        m.__dict__.update(attrs)
        sys.modules[m.__name__] = m
        setattr(pkg, name, m)

    def under(name):
        return os.path.join(root, "output", *str(name).split("/"))
    none = dict.fromkeys(("_decode_audio", "_decode_video_to_disk",
                          "_frame_path", "_saved_frames", "upscale_list",
                          "upscale_video", "write_mp4"))
    stub("chain_upscale", TOKEN_CEILING=0, refine_tiled=None)
    stub("disk_upscale", **none)
    stub("nodes", _st_load=None, _under_output=under,
         _under_root=lambda out, name: under(name), _write_safetensors=None)
    stub("upscale_join_blend", blend_head=None)
    models = os.path.join(root, "models")

    def listed(kind):
        """ComfyUI's own lists: every folder is one here."""
        if kind not in ("unet", "text_encoders"):
            raise KeyError(kind)
        return [os.path.relpath(os.path.join(d, f), models)
                for d, _, names in os.walk(models) for f in names]
    sys.modules["folder_paths"].get_filename_list = listed
    # not every PC has the same: "sparse" is a pack's own node
    load("nexus_models").has_node = lambda name: name in NODES
    return load


NODES = {"MiniMaxH3SigmaShift"}


class Maker(base.World):
    """The render test's stand-in for sampling, on any PC. What it writes
    says what it was handed, so a clip made from the wrong file shows."""

    def __init__(self, root, load):
        self.root = root
        self.R, self.P = load("mv_render"), load("nexus_pipeline")
        self.S, self.view = load("nexus_song"), load("nexus_view")
        self.plan_of, self.up = load("upscale_plan"), load("upscale_pass")
        self.V = load("mv_preview")
        self.calls, self.log = [], []
        self.before = self.after = self.saving = lambda st, s: None
        self.frames = self.write
        self.P.make_clip = self.make_clip
        self.P.run_upscale = self.run_upscale
        self.hook = lambda what, st, send: None
        self.kept = {}
        base.latent_file = self.latent

    def file(self, name):
        from_input = os.path.join(self.root, "input", *name.split("/"))
        return sha(from_input) if os.path.isfile(from_input) else name

    def told(self, st, clip):
        """Everything the clip depends on, by content."""
        return {"prompt": st["user_prompt"], "seed": st["seed"],
                "song": self.file(st["song"]),
                "sync": self.file(st["song_sync"]),
                "refs": [self.file(r["name"]) for r in st["ref_images"]],
                "before": [sha(self.R._slot(st["chain_folder"], k))
                           for k in range(1, clip)]}

    def make_clip(self, st, graph=None, send=lambda **kw: None, watch=None):
        self.now = self.told(st, st["clip_index"])
        self.hook("render", st, send)
        self.now = self.told(st, st["clip_index"])
        out = super().make_clip(st, graph, send, watch)
        self.log.append(["render", st["user_prompt"],
                         sha(self.R._slot(out["chain"], out["clip"]))])
        return out

    def latent(self, path, frames, hold, drop):
        REAL_LATENT(path, frames, hold, drop)
        with open(path, "ab") as f:
            f.write(json.dumps(self.now, sort_keys=True).encode())

    def write(self, path, s, tr, hold, kept):
        with open(path, "wb") as f:
            f.write(json.dumps(dict(self.now, at=round(tr["at"], 6)),
                               sort_keys=True).encode())
        np.save(self.view.join_path(path)[:-4], np.arange(kept))

    def run_upscale(self, st, graph=None, unique_id=None, clip=None,
                    movie=False, send=lambda **kw: None, reuse_latent=False):
        """Chain Upscale's own bookkeeping around bytes that say what they
        were made of. Its fingerprint of the model is another on every PC."""
        up, plan, s = self.up, self.plan_of, self.P.settings(st)
        u = self.P.upscale_settings(st)
        prompt = self.S.report(s["chain"])[clip - 1]
        self.hook("upscale", st, send)
        low = os.path.dirname(self.R._slot(s["chain"], 1))
        root = os.path.join(low, "upscale")
        seed = up._chain_record(root, low)[1]["seed"]
        slot, joined = self.R._slot(s["chain"], clip), clip > 1
        settings = {"upscale_model": None, "scale": "1x", "seed": seed,
                    "refine": u["refine"], "model": self.root}
        if u["refine"]:
            settings["sigmas"] = u["upscale_steps"]
            if joined:
                settings["head"] = up.HEAD_METHOD
        key = {"codec": u["codec"], "encode": up.encode_label(
            u["codec"], u["crf"], u["encoder_speed"], "320", False),
            "sound": "chain audio"}
        if s["geiru"]:
            key["geiru_drop_last"] = 17
        sound = self.S.sound_label(prompt)
        if sound:
            key["song"] = sound
        folder = plan.clip_dir(root, clip)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "manifest.json")
        latent, video = plan.clip_latent(root, clip), plan.clip_video(
            root, clip, "mp4")
        prev = plan.clip_latent(root, clip - 1) if joined else None
        source, previous = plan.stamp(slot), plan.stamp(prev) if prev else None
        m, did = plan.read_json(path), "nothing"
        if not (plan.latent_valid(m, m.get("settings") if reuse_latent
                                  else settings, source, previous)
                and os.path.isfile(latent)):
            did = "latent"
            with open(latent, "wb") as f:
                f.write(json.dumps([sha(slot), sha(prev) if prev else None,
                                    seed, u["upscale_steps"]]).encode())
            m = {"latent_done": True, "settings": settings, "source": source,
                 "previous": previous, "blended": joined}
        if not plan.mp4_valid(m, key, video):
            did = "video" if did == "nothing" else did
            with open(video, "wb") as f:
                f.write(json.dumps([sha(latent), key["encode"], self.file(
                    prompt["song"] or "")]).encode())
            m.update(mp4_done=True, mp4_key=key, frames=prompt["frames"],
                     file=os.path.basename(video), encoder="libx264",
                     cut_at=None, keyframes=[], fps=24,
                     decode=up.DECODE_METHOD)
            plan.write_json(path, m)
        self.log.append(["upscale", st["chain_folder"].split("/")[-1], clip,
                         did, sha(latent)])
        return {"kind": "upscale", "clip": clip, "chain": s["chain"],
                "path": os.path.basename(video), "total": 1.0}


REAL_LATENT = base.latent_file


# ---------------------------------------------------------------------------
# the worker's process
# ---------------------------------------------------------------------------

class Queue:
    """ComfyUI's prompt queue, and the thread that works on it."""

    def __init__(self):
        self.cond = threading.Condition()
        self.running, self.pending, self.number = [], [], 0

    def get_current_queue(self):
        with self.cond:
            return list(self.running), list(self.pending)

    def put(self, pid, graph):
        with self.cond:
            self.number += 1
            self.pending.append((self.number, pid, graph, {}, []))
            self.cond.notify_all()

    def work(self, run):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.pending
                                   and not self.running)
                item = self.pending.pop(0)
                self.running.append(item)
            try:
                run(item)
            finally:
                with self.cond:
                    self.running.remove(item)
                    self.cond.notify_all()


def serve(root):
    from aiohttp import web
    load = install(root)
    for name in ("h3", "qwen", "v", "a", "turbo"):
        with open(os.path.join(root, "models", name + ".safetensors"),
                  "wb") as f:
            f.write(b"weights")
    queue, routes = Queue(), web.RouteTableDef()
    state = {"hold": [], "fail": {}, "log": [], "interrupts": [], "sent": [],
             "used": []}
    cond = threading.Condition()
    server = types.SimpleNamespace(
        routes=routes, prompt_queue=queue, client_id=None,
        send_sync=lambda event, data, sid=None: state["sent"].append(event))
    sys.modules["server"] = types.ModuleType("server")
    sys.modules["server"].PromptServer = types.SimpleNamespace(
        instance=server)
    maker = Maker(root, load)
    N, W, V = load("mv_node"), load("mv_worker"), load("mv_preview")
    N._free_llm = lambda: state["log"].append(["llm gave its memory back"])
    load("routes_mv").register_mv_routes()

    def hook(what, st, send):
        """Stands still where sampling would, as long as the test says, and
        looks for Stop and for a drop as sampling does."""
        jid = st["chain_folder"].split("/")[-1]
        name = st["user_prompt"]
        state["log"].append(["start", what, name, st["seed"]])
        state["used"].append([name, st["model_file"], st["clip_file"],
                              st["source_type"]])
        send(stage="sample", state="live", note="step 1 of 8")
        with W._LOCK:
            tag = W._JOBS[jid]["tag"]
        server.send_sync(W.PREVIEW_EVENT, {"node_id": tag, "image": name})
        with cond:
            while name in state["hold"] or "*" in state["hold"]:
                V.check(W.PROJECT, jid)
                sys.modules["comfy.model_management"] \
                    .throw_exception_if_processing_interrupted()
                cond.wait(0.01)
        if state["fail"].get(name):
            state["fail"][name] -= 1
            raise RuntimeError("the graphics card has no memory left")
    maker.hook = hook

    def run(item):
        _, pid, graph, _, _ = item
        base.STOP[0] = False
        node = graph["1"]
        try:
            if node["class_type"] == "foreign":
                with cond:
                    cond.wait_for(lambda: not state.get("foreign"))
                return
            N.MiniMaxH3MusicVideo().run(
                node["inputs"]["music_video_ui"], prompt=graph, unique_id="1")
            state["log"].append(["ended"])
        except base.Interrupted:
            state["log"].append(["interrupted", pid])
        except Exception as e:
            state["log"].append(["raised", str(e)])

    @routes.post("/prompt")
    async def _prompt(request):
        data = await request.json()
        pid = data.get("prompt_id") or str(uuid.uuid4())
        if state.get("own_ids"):            # an older ComfyUI
            pid = str(uuid.uuid4())
        queue.put(pid, data["prompt"])
        if state.get("lose"):               # the answer never arrives
            state["lose"] -= 1
            request.transport.abort()
        return web.json_response({"prompt_id": pid, "number": 1,
                                  "node_errors": {}})

    @routes.get("/queue")
    async def _queue(request):
        running, pending = queue.get_current_queue()
        return web.json_response({"queue_running": running,
                                  "queue_pending": pending})

    @routes.post("/queue")
    async def _delete(request):
        gone = (await request.json()).get("delete") or []
        with queue.cond:
            queue.pending[:] = [i for i in queue.pending if i[1] not in gone]
        return web.Response()

    @routes.post("/interrupt")
    async def _interrupt(request):
        pid = (await request.json()).get("prompt_id")
        state["interrupts"].append(pid)
        if any(i[1] == pid for i in queue.get_current_queue()[0]):
            base.STOP[0] = True
        return web.Response()

    @routes.post("/test")
    async def _test(request):
        """The test's own handle: sets what is in the body, and answers with
        how things are."""
        data = await request.json()
        with cond:
            card = data.pop("card", None)
            if card is not None:        # the card this worker renders on
                W.vram._CARDS[0] = [{"id": card, "name": "card", "gb": 16.0,
                                     "main": True, "index": 0}] if card \
                    else None
            W.VERSION = data.pop("version", W.VERSION)
            W.INSTANCE = data.pop("instance", W.INSTANCE)
            NODES.update(data.pop("nodes", ()))
            for name, size in (data.pop("models", None) or {}).items():
                path = os.path.join(root, "models", name)
                if size is None:
                    os.remove(path)
                else:
                    with open(path, "wb") as f:
                        f.write(b"w" * size)
            state.update(data)
            cond.notify_all()
        now = dict(state, made=maker.log, instance_now=W.INSTANCE,
                   queue=[len(q) for q in queue.get_current_queue()])
        state["log"] = state["log"] if not data.get("clear") else []
        return web.json_response(now)

    async def main():
        app = web.Application(client_max_size=100 << 20)
        # as ComfyUI does; the old addresses are for the test itself
        app.add_routes(routes)
        app.add_routes([web.route(r.method, "/api" + r.path, r.handler)
                        for r in routes])
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        print("PORT %d" % site._server.sockets[0].getsockname()[1],
              flush=True)
        # the test holds the other end: it is gone when the test is
        await asyncio.get_running_loop().run_in_executor(
            None, sys.stdin.read)
        os._exit(0)
    threading.Thread(target=queue.work, args=(run,), daemon=True).start()
    asyncio.run(main())


class Worker:
    """A worker's process, from the test's side."""

    def __init__(self, folder):
        self.root = folder
        os.makedirs(folder, exist_ok=True)
        self.process = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--serve", folder],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env=dict(os.environ, PYTHONUTF8="1"))
        line = ""
        while not line.startswith("PORT"):
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("the worker did not start")
        self.port = int(line.split()[1])
        self.url = "http://127.0.0.1:%d" % self.port
        # its output is not needed, but must not fill the pipe
        threading.Thread(target=self.process.stdout.read,
                         daemon=True).start()

    def ask(self, path, data=None, raw=False, **headers):
        """(status, answer)."""
        body = data if isinstance(data, bytes) or data is None \
            else json.dumps(data).encode()
        head = {k.replace("_", "-"): v for k, v in headers.items()}
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    self.url + path, data=body, headers=head),
                    timeout=20) as r:
                got = r.read()
                return r.status, got if raw else json.loads(got or b"{}")
        except urllib.error.HTTPError as e:
            with e:
                got = e.read()
            try:
                return e.code, json.loads(got or b"{}")
            except ValueError:
                return e.code, got

    def set(self, **data):
        return self.ask("/test", data)[1]

    def reset(self):
        return self.set(hold=[], fail={}, foreign=False, lose=0,
                        own_ids=False, interrupts=[], clear=True, log=[],
                        used=[])

    def until(self, what, seconds=20.0):
        """Waits until what(state) is true. -> the state."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            now = self.set()
            if what(now):
                return now
            time.sleep(0.01)
        raise AssertionError("the worker never got there: %s" % now)

    def put(self, data):
        name = hashlib.sha256(data).hexdigest()
        return name, self.ask(WORKER + "blob?hash=%s&at=0&size=%d" % (
            name, len(data)), data)

    def job(self, jid, seen=0):
        return self.ask(WORKER + "job?id=%s&seen=%d" % (jid, seen))[1]

    def queue_job(self, job):
        return self.ask("/prompt", {"prompt_id": job["id"], "prompt": {"1": {
            "class_type": "MiniMaxH3MusicVideo", "inputs": {
                "music_video_ui": json.dumps({"job": job})}}}})

    def close(self):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()


# ---------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------

def files_in(folder):
    return sorted(os.path.relpath(os.path.join(d, f), folder).replace(
        os.sep, "/") for d, _, names in os.walk(folder) for f in names)


def route_checks(w):
    status, got = w.ask(WORKER + "hello")
    w.set(card="uuid-w")
    check("hello says which card this ComfyUI renders on",
          w.ask(WORKER + "hello")[1]["card"] == "uuid-w")
    w.set(card="")
    check("and nothing where there is no card to name",
          w.ask(WORKER + "hello")[1]["card"] == "")
    check("hello says who this is", status == 200 and got["protocol"] == 1
          and len(got["instance"]) == 32 and got["queue"] == 0
          and got["preview"] is False, got)
    for head, want in (({}, 200), ({"Sec_Fetch_Site": "same-origin"}, 200),
                       ({"Sec_Fetch_Site": "cross-site"}, 403),
                       ({"Sec_Fetch_Site": "same-site"}, 403),
                       ({"Origin": "null"}, 403),
                       ({"Origin": "http://evil.example"}, 403),
                       ({"Origin": w.url}, 200)):
        got = [w.ask(WORKER + "hello", **head)[0],
               w.ask(WORKER + "models", **head)[0],
               w.ask(WORKER + "blobs/have", {"hashes": []}, **head)[0],
               w.ask(WORKER + "forget", {"id": str(uuid.uuid4())},
                     **head)[0]]
        check("another website is refused, a master is not: %s" % head,
              got == [want] * 4, got)
    w.set(models={"small.gguf": 3})
    status, got = w.ask(WORKER + "models")
    w.set(models={"small.gguf": None})
    here = sorted(f + ".safetensors" for f in ("a", "h3", "qwen", "turbo",
                                               "v"))
    check("models lists what this PC's own panel offers, GGUF files too",
          status == 200 and got == {
              "models": here + ["small.gguf"],
              "clips": sorted(here + ["small.gguf"])}, got)

    before = files_in(w.root)
    jid, name = str(uuid.uuid4()), "a" * 64
    for path, data in (
            ("blob?hash=../../evil&at=0&size=1", b"x"),
            ("blob?hash=%s&at=0&size=1" % ("A" * 64), b"x"),
            ("blob?hash=%s/..&at=0&size=1" % name, b"x"),
            ("blob?hash=%s&at=0&size=%d" % (name, (8 << 30) + 1), b"x"),
            ("blob?hash=%s&at=-1&size=5" % name, b"x"),
            ("blob?hash=%s&at=0&size=1" % name, b"xyz"),
            ("blob?hash=%s&at=0&size=5" % name, b""),
            ("blob?at=0&size=1", b"x"),
            ("blobs/have", {"hashes": ["../x"]}),
            ("blobs/have", {"hashes": "x"}),
            ("forget", {"id": "../../.."}), ("forget", {"id": "blobs"}),
            ("forget", {}), ("drop", {"id": ["x"]}), ("drop", [1]),
            ("job?id=..", None), ("job?id=%s" % jid.upper(), None),
            ("file?id=%s&name=manifest.json" % jid, None),
            ("file?id=..&name=x", None), ("check", {"kind": "evil"}),
            ("check", {"kind": "render", "state": "x"})):
        status, got = w.ask(WORKER + path, data)
        check("refused: %s %s" % (path[:60], str(data)[:40]),
              status in (400, 404), (status, got))
    check("and nothing was written", files_in(w.root) == before,
          files_in(w.root))

    data = os.urandom(5000)
    name, want = hashlib.sha256(data).hexdigest(), "blobs/"
    url = WORKER + "blob?hash=%s&size=5000&at=" % name
    got = [w.ask(url + "0", data[:2000]), w.ask(url + "0", data[:2000]),
           w.ask(url + "3000", data[3000:]), w.ask(url + "2000", data[2000:]),
           w.ask(url + "0", data[:10])]
    check("a file arrives in pieces; a piece that is sent twice, or too "
          "early, is told where the file ends", [
              (s, g.get("size")) for s, g in got] == [
                  (200, 2000), (409, 2000), (409, 2000), (200, 5000),
                  (200, 5000)], got)
    path = os.path.join(w.root, "output", "Nexus", "_worker", "blobs", name)
    check("and is there whole", sha(path) == name and w.ask(
        WORKER + "blobs/have", {"hashes": [name, "b" * 64]})[1]
        == {"missing": ["b" * 64]})
    status, got = w.ask(WORKER + "blob?hash=%s&at=0&size=4" % ("c" * 64),
                        b"liar")
    check("a file that is not what its name says is thrown away",
          status == 400 and "damaged" in got["error"]
          and not [f for f in files_in(w.root) if "c" * 64 in f], got)


def job_of(w, jid, files, what="render", clip=1, **more):
    return dict({"kind": "worker", "id": jid, "what": what, "clip": clip,
                 "frames": 56, "tag": "h3mv-r-1", "files": files, "state": dict(
                     {k: v for k, v in base.SETTINGS.items()},
                     mode="ref", user_prompt="p", seed=3, frames=56,
                     clip_index=clip, song_start=1.0, song_end=0,
                     song_sync="x/../../evil.wav",
                     chain_folder="MusicVideo/theirs", memory="32",
                     song="../../secret.wav")}, **more)


def shot_checks(w, folder):
    wav = os.path.join(folder, "s.wav")
    base.write_wav(wav, base.track(12))
    with open(wav, "rb") as f:
        song = w.put(f.read())[0]
    face = w.put(b"picture")[0]
    files = [{"role": "song", "hash": song, "ext": "wav"},
             {"role": "ref", "hash": face, "ext": "png"}]
    state = job_of(w, "", [])["state"]
    got = w.ask(WORKER + "check", {"state": state, "kind": "render",
                                   "song": files[0]})[1]
    check("check: the models with their sizes, no problem, and the song's "
          "length", got["problems"] == [] and got["song"] == [12 * 44100,
                                                              44100]
          and ["model", "h3.safetensors", 7] in got["weights"]
          and ["LoRA", "turbo.safetensors", 7] in got["weights"]
          and got["patches"] == ["sigma_shift"], got)
    got = w.ask(WORKER + "check", {"kind": "render", "state": dict(
        state, model_file="gone.safetensors")})[1]
    check("a missing model has no size", ["model", "gone.safetensors", None]
          in got["weights"], got)

    jid = str(uuid.uuid4())
    w.set(hold=["p"])
    status, _ = w.queue_job(job_of(w, jid, files))
    now = w.until(lambda s: ["start", "render", "p", 3] in s["log"])
    check("the LLM gives its memory back before the shot starts",
          now["log"][0] == ["llm gave its memory back"], now["log"])
    got = w.job(jid)
    check("while it runs: the stage, the note and the preview with the "
          "master's own tag", (got["state"], got["stage"], got["note"])
          == ("running", "sample", "step 1 of 8")
          and got["preview"] == {"node_id": "h3mv-r-1", "image": "p"}
          and got["seen"] == 1, got)
    check("a preview is handed out once", w.job(jid, 1)["preview"] is None)
    check("the preview went to nobody else", "kj_preview_override"
          not in now["sent"], now["sent"])
    check("the worker counts as busy", w.ask(WORKER + "hello")[1]["queue"]
          == 1)
    home = os.path.join(w.root, "output", "Nexus", "_worker", jid)
    w.set(hold=[])
    w.until(lambda s: s["queue"] == [0, 0])
    got = w.job(jid)
    names = [f["name"] for f in got["files"]]
    check("done: the clip's files with size and hash, and its take",
          got["state"] == "done" and names == [
              "latent.safetensors", "video.mp4", "join.npy"]
          and got["result"]["clip"]["frames"] == 56
          and abs(got["result"]["entry"]["song_at"] - 1.0) < 1e-6, got)
    data = b""
    size = got["files"][1]["size"]
    while len(data) < size:
        data += w.ask(WORKER + "file?id=%s&name=video.mp4&at=%d" % (
            jid, len(data)), raw=True)[1]
    video = json.loads(data)
    check("the file comes as it was made", hashlib.sha256(data).hexdigest()
          == got["files"][1]["sha256"])
    check("the shot had the files that were sent, under names chosen here",
          video["song"] == song and video["refs"] == [face]
          and video["sync"] == "", video)
    status, _ = w.ask(WORKER + "file?id=%s&name=../takes.json" % jid)
    check("no other file is handed out", status == 404)
    check("nothing was written outside the worker's own folders", all(
        f.startswith(("output/Nexus/_worker/", "input/h3_music_video/worker/",
                      "models/")) for f in files_in(w.root)),
        files_in(w.root))
    w.queue_job(job_of(w, jid, files))
    now = w.until(lambda s: s["queue"] == [0, 0]
                  and any(e[0] == "raised" for e in s["log"]))
    check("an id is used once", "already made" in now["log"][-1][1]
          and w.job(jid)["state"] == "done", now["log"])
    there = os.path.isdir(home)
    w.ask(WORKER + "forget", {"id": jid})
    check("forget deletes the shot, and keeps the files it was made from",
          there and not os.path.exists(home) and w.job(jid)["state"] == "gone"
          and w.ask(WORKER + "blobs/have", {"hashes": [song, face]})[1]
          == {"missing": []})

    for bad, word in (
            ({"files": files + [{"role": "../x", "hash": song}]}, "Bad file"),
            ({"files": [{"role": "song", "hash": song, "ext": "exe"}]},
             "Bad kind"),
            ({"files": [{"role": "ref", "hash": song, "ext": "../png"}]},
             "Bad kind"),
            ({"files": [{"role": "song", "hash": "../x", "ext": "wav"}]},
             "Bad file hash"),
            ({"files": [{"role": "slot", "hash": song, "n": 5}]},
             "Bad clip number"),
            ({"files": [{"role": "slot", "hash": song, "n": "../1"}]},
             "Bad number"),
            ({"files": [{"role": "slot", "hash": "d" * 64, "n": 1}]},
             "is gone"),
            ({"clip": "../1"}, "Bad number"), ({"clip": 0}, "Bad clip"),
            ({"what": "evil"}, "Unknown job"), ({"id": "../../x"}, "Bad job")):
        w.reset()
        have = {f for f in files_in(w.root)}
        jid = str(uuid.uuid4())
        w.queue_job(dict(job_of(w, jid, files), **bad))
        now = w.until(lambda s: s["queue"] == [0, 0]
                      and any(e[0] == "raised" for e in s["log"]))
        w.ask(WORKER + "forget", {"id": jid})
        check("a job that names something else is refused: %s" % bad,
              word in now["log"][-1][1] and {f for f in files_in(w.root)}
              == have, now["log"])

    # given up, by the master and by the one who sits there
    for how in ("drop", "forget", "interrupt"):
        w.reset()
        w.set(hold=["p"])
        jid = str(uuid.uuid4())
        w.queue_job(job_of(w, jid, files))
        w.until(lambda s: any(e[0] == "start" for e in s["log"]))
        if how == "interrupt":
            w.ask("/interrupt", {"prompt_id": jid})
        else:
            w.ask(WORKER + "drop", {"id": jid})
        if how == "forget":
            w.ask(WORKER + "forget", {"id": jid})
        now = w.until(lambda s: s["queue"] == [0, 0])
        got = w.job(jid)
        if how == "drop":
            check("a shot the master drops ends quietly: the prompt is "
                  "neither stopped nor failed", got["state"] == "dropped"
                  and now["log"][-1] == ["ended"], (got, now["log"]))
        elif how == "forget":
            check("one that is forgotten while it runs clears up when it "
                  "ends", got["state"] == "gone" and not os.path.exists(
                      os.path.join(os.path.dirname(home), jid)), got)
        else:
            check("Stop on that PC stays ComfyUI's own interrupt", now["log"][
                -1] == ["interrupted", jid] and got["state"] == "error"
                and "stopped" in got["error"], (got, now["log"]))
    w.reset()


def upscale_checks(w, folder):
    wav = os.path.join(folder, "s.wav")
    with open(wav, "rb") as f:
        song = w.put(f.read())[0]
    slots, prev = [], w.put(b"the upscale before")[0]
    for n in (1, 2):
        path = os.path.join(folder, "slot%d" % n)
        REAL_LATENT(path, 56, 5 if n == 2 else 0, 0)
        with open(path, "ab") as f:
            f.write(b"clip %d" % n)
        with open(path, "rb") as f:
            slots.append(w.put(f.read())[0])
    jid = str(uuid.uuid4())
    w.set(hold=["p"])
    w.queue_job(job_of(w, jid, [
        {"role": "slot", "hash": slots[0], "n": 1},
        {"role": "slot", "hash": slots[1], "n": 2},
        {"role": "prev_latent", "hash": prev},
        {"role": "song", "hash": song, "ext": "wav"}], "upscale", 2,
        seed=4242, take={"song_at": 3.125, "song_end": 0.0,
                         "song_last": False}))
    w.until(lambda s: any(e[0] == "start" for e in s["log"]))
    home = os.path.join(w.root, "output", "Nexus", "_worker", jid)
    with open(os.path.join(home, "video", "takes", "clip_00002",
                           "takes.json"), encoding="utf-8") as f:
        takes = json.load(f)
    check("the upscale's folder says which song the clip is on, and where",
          takes["takes"][0]["song_at"] == 3.125 and song
          in takes["takes"][0]["song"], takes)
    w.set(hold=[])
    w.until(lambda s: s["queue"] == [0, 0])
    got = w.job(jid)
    name = "manifest.json"
    m = w.ask(WORKER + "file?id=%s&name=%s" % (jid, name))[1]
    check("it is refined with the master's seed onto the clip before",
          got["state"] == "done" and sorted(f["name"] for f in got["files"])
          == ["latent.safetensors", "manifest.json", "video.mp4"]
          and m["settings"]["seed"] == 4242 and m["blended"]
          and "at 3.1250" in m["mp4_key"]["song"], (got, m))
    latent = w.ask(WORKER + "file?id=%s&name=latent.safetensors" % jid)[1]
    check("the right clip and the right upscale before it",
          latent[:3] == [slots[1], prev, 4242], latent)
    w.ask(WORKER + "forget", {"id": jid})


def sweep_checks(folder):
    """In this process, with files that look old."""
    root = os.path.join(folder, "sweep")
    load = install(root)
    W, view, plan_of = load("mv_worker"), load("nexus_view"), \
        load("upscale_plan")
    blobs, inputs = W._blobs(), W._inputs()
    home = W._home()
    user = os.path.dirname(inputs)
    day, name = 86400.0, "%064x"
    old, new = str(uuid.uuid4()), str(uuid.uuid4())
    running = str(uuid.uuid4())
    want = {}

    def put(path, days, stays):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x")
        os.utime(path, (time.time() - days * day,) * 2)
        want[path] = stays
    put(os.path.join(blobs, name % 1), 8, False)
    put(os.path.join(blobs, name % 2), 6, True)
    put(os.path.join(blobs, name % 3), 8, True)         # a job uses it
    put(os.path.join(blobs, name % 4 + "." + "e" * 32 + ".part"), .1, False)
    put(os.path.join(blobs, name % 5 + "." + "e" * 32 + ".part"), .01, True)
    put(os.path.join(blobs, "notes.txt"), 99, True)
    put(os.path.join(inputs, name % 1 + ".wav"), 8, False)
    put(os.path.join(inputs, name % 2 + ".png"), 6, True)
    put(os.path.join(inputs, name % 3 + ".wav"), 8, True)
    put(os.path.join(inputs, name % 6 + ".exe"), 99, True)
    put(os.path.join(inputs, "my song.wav"), 99, True)
    put(os.path.join(user, name % 7 + ".wav"), 99, True)    # the user's own
    put(os.path.join(user, "vocals.wav"), 99, True)
    for jid, days in ((old, 2), (new, .5), (running, 2), ("mine", 99)):
        put(os.path.join(home, jid, "clip_00001.safetensors"), days,
            jid != old)
        os.utime(os.path.join(home, jid), (time.time() - days * day,) * 2)
    W._JOBS[running] = {"state": "running", "hashes": [name % 3]}
    W.sweep()
    got = {p: os.path.exists(p) for p in want}
    check("old files of ours go; newer ones, those in use and everybody "
          "else's stay", got == want,
          [p for p in want if got[p] != want[p]])
    W._JOBS.clear()
    st = os.stat(os.path.join(blobs, name % 2))
    W.missing([name % 2])
    now = os.stat(os.path.join(blobs, name % 2))
    check("using a file does not change the time it was changed",
          now.st_mtime_ns == st.st_mtime_ns and now.st_atime
          > st.st_atime + 5 * day)
    check("two workers on one PC can put the same file in its place", [
        W._place(os.path.join(blobs, name % 2), os.path.join(
            inputs, name % 9 + ".wav")) for _ in range(2)] == [None, None]
        and not [f for f in os.listdir(inputs) if f.endswith(".tmp")])

    # not in the lists of chains
    chain = os.path.join(root, "output", "Nexus", "_worker", new)
    base.latent_file(os.path.join(chain, "clip_00001.safetensors"), 56, 0, 0)
    os.makedirs(os.path.join(root, "output", "Nexus", "mine"))
    base.latent_file(os.path.join(root, "output", "Nexus", "mine",
                                  "clip_00001.safetensors"), 56, 0, 0)
    got = plan_of.list_chains(os.path.join(root, "output"))
    listed = json.dumps([got, view.list_output_videos()])
    check("a worker's folders are in no list of chains or videos",
          "mine" in listed and "_worker" not in listed, listed)


def piece_checks(folder):
    """A big piece comes in as many small ones. Joining them anew each time
    would hold up the worker's own page."""
    import asyncio
    W, todo, got = install(os.path.join(folder, "pieces"))("mv_worker"), {}, []
    from aiohttp import web
    routes = types.SimpleNamespace(
        get=lambda path: lambda f: f,
        post=lambda path: lambda f: todo.update({path: f}))

    async def off(work, *args):
        got.append(args)
        return len(args[3])
    W.register(routes, "", off)
    data = os.urandom(W.CHUNK // 64) * 64
    left = [data[k:k + 2048] for k in range(0, len(data), 2048)][::-1]

    async def read(n):
        return left.pop() if left else b""
    request = types.SimpleNamespace(
        headers={}, content_length=len(data),
        content=types.SimpleNamespace(read=read),
        query={"hash": "a" * 64, "at": "0", "size": str(len(data))})
    t = time.process_time()
    out = asyncio.run(todo["/worker/blob"](request))
    t = time.process_time() - t
    check("the pieces of a file are put together, without copying all of it "
          "for each", isinstance(out, web.Response) and out.status == 200
          and got[0][:3] == ("a" * 64, 0, len(data)) and got[0][3] == data
          and t < 0.5, "%.2f s" % t)


def name_checks(folder):
    root = os.path.join(folder, "names")
    load = install(root)
    C, W = load("clip_record"), load("mv_worker")
    os.makedirs(os.path.join(root, "models", "sub"))
    path = os.path.join(root, "models", "sub", "x.safetensors")
    with open(path, "wb") as f:
        f.write(b"x")

    def only(sep):
        """A PC that knows its files by one kind of slash only."""
        return lambda n: path if n == "sub%sx.safetensors" % sep else None
    check("a LoRA is found by the name another system wrote", all(
        C.either_name("sub%sx.safetensors" % a, only(b))
        == ("sub%sx.safetensors" % b, path) for a in "/\\" for b in "/\\"))
    check("one that is not there is not found",
          C.either_name("gone", only("/")) == ("gone", None))
    check("two stacks are the same whichever slash was written",
          C.same_names([("a/b", 1.0)], [("a\\b", 1.0)])
          and not C.same_names([("a/b", 1.0)], [("a/b", 0.5)]))
    got = W.clean_state({"model_file": "a/b", "loras": [{"name": "a\\b"}],
                         "memory": "32", "clear_card": False, "chain_folder": "x", "exe": 1,
                         "text_encoder_gpu": "uuid-b", "vae_gpu": "uuid-b"})
    check("only known settings are read, with this PC's own slash",
          got == {"model_file": W.own_name("a\\b"),
                  "loras": [{"name": W.own_name("a/b")}]}
          and W.own_name("a/b") == W.own_name("a\\b")
          == os.path.join("a", "b"), got)


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        name_checks(folder)
        sweep_checks(folder)
        piece_checks(folder)
        w = Worker(os.path.join(folder, "worker"))
        try:
            route_checks(w)
            shot_checks(w, folder)
            upscale_checks(w, folder)
        finally:
            w.close()
    print()
    print("FAILED: %s" % ", ".join(base.FAILS) if base.FAILS
          else "All music video worker checks pass.")
    sys.exit(1 if base.FAILS else 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(sys.argv[2])
    else:
        main()
