"""Sharing the shots of a Render or Upscale job between several GPUs.

The ComfyUI that runs the job is the master. The others are the workers
switched on in ComfyUI-Distributed's panel, on this PC or elsewhere; that
pack only tells which there are (server.distributed_participants), and is
never imported. Without it, or without a worker that can be used, the master
makes every shot, one after the other.

WHO MAKES WHAT

Shots that carry on from each other are made in order, each only after the
one before it is finished and recorded. Runs do not wait for each other. A
free GPU gets the next shot of the run with the most frames left, so that no
long run is left over at the end.

A worker can have a video model and a text encoder of its own (the project's
gpu_models): another quant of the same model, for a smaller card. Only what
is sent to that worker, and what it is checked for, has these names in it.
What counts as finished is about the project's settings alone, so such a shot
is as current as any other. A shot that carries on from another stays on the
model that one was made with; see Farm._fits for when it does not.

The master makes its shots in the prompt's own thread with the same code as
ever. Each worker has a thread here that sends a shot's files, queues it,
asks how it is doing, and fetches the result (mv_worker.py is the other end).
Only this side writes to the project.

ONE LOCK

Farm.lock guards the farm, the plan and the progress. A result is put in its
place while holding it, and only when the job is not over (closed). So Stop
waits for a result that is being stored, for nothing else, and nothing is
stored afterwards. Uploads, downloads and hashing are done without it. Who
needs more than one lock takes them in this order:

    Farm.lock, mv_project.LOCK, upscale_pass._SOURCE_LOCK, nexus_view._LOCK

Only the prompt's thread asks ComfyUI whether Stop was pressed, because
asking takes the answer away. It tells the others with the event `stop`.

WHAT GOES WRONG

A shot that fails is tried once more, on another GPU. If it fails there too,
or nobody else is left right now, it is written down as failed and the job
goes on without it: an absent worker is never waited for. What comes after it
in its run waits for a later job, also when an older clip of it could be
carried on from, since the next good take would make all of that old again.

The job ends with an error, once the shots being made are finished, when the
disk of this PC is full, which no other GPU would help, and when IN_A_ROW
shots failed with none finished in between: then it is not the shots. (A
library can report a full disk in words of its own; that ends the same way.)
So it does when not one shot could be made.

A worker that does not answer, was started again, fails two shots in a row or
whose shot stands still is left out, and its shot goes back. Nothing waits for
it. Its thread greets it again after BACK or COOL seconds. Once it is free it
is checked like at the start and gets shots again, so a worker that is switched
on late joins too. One that is still busy, maybe for good with the shot that
hung, stays out. The shot it had is left to another GPU when one will come for
it: that shot may be what stopped it. After RETURNS such ends without a
finished shot in between it is not asked any more. Nothing here starts a
worker.

A worker goes on when this PC crashes, or only the network does. Which shot
each has is therefore noted in the project's progress.json. The next job, or
this one when the worker is back, keeps that shot for it (gpu.held), and takes
over what is made there when it would be made the same way now (Parcel.key).
Else the old one is stopped. A shot is kept only for a worker that is in use,
and one taken over is watched like any other, so nothing waits for it for ever.
A shot that stood still is never taken over.
"""

import base64
import errno
import hashlib
import http.client
import json
import logging
import os
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from . import mv_preview
from . import mv_worker
from . import nexus_view as view
from . import vram
from . import work_dirs

log = logging.getLogger("h3_motion_context")

STAGING = ".nexus-"         # working folders in output/, nexus_pipeline's too
ANY, HERE, DONE = "any", "here", "done"     # where a shot can be made
MASTER = "This PC"

LOST = {"cloud": 120.0}     # seconds without an answer before a worker is out
LOST_ELSE = 60.0
QUEUED = 60.0               # seconds a shot waits behind a worker's own work
STILL = 1800.0              # seconds a shot may show no progress
AGAIN = 10.0                # seconds before a busy worker is asked again
# seconds before a worker that is out is asked again
BACK = 30.0                 # it did not answer, or was started again
COOL = 300.0                # anything else
RETURNS = 3                 # times it may drop out of a shot, none finished
POLL = 1.0
WAIT = 0.25                 # how often the prompt's thread looks for Stop
JOIN = 5.0                  # seconds Stop waits for the workers' threads
TIMEOUT = 20.0              # seconds one request may take
ASK = 9.0                   # seconds the panel's list of GPUs may take
TRIES = 3                   # times a shot may come back because of a change
IN_A_ROW = 5                # failed shots before the job stops
ANSWER_MAX = 64 << 20       # bytes of an answer that is not a file
# a disk of this PC that takes nothing more, whoever makes the shot
FULL = (errno.ENOSPC, errno.EDQUOT, errno.EROFS)

# what is taken over from a worker's answer, and as what
TAKE = {"seed": int, "steps": int, "sampler": str, "frames": int,
        "width": int, "height": int, "seconds": float, "prompt": str,
        "song_at": float, "song_end": float, "song_last": bool}
CLIP = {"frames": int, "seconds": float, "sampled": int, "held": int,
        "geiru_drop": int, "width": int, "height": int, "has_audio": bool,
        "seed": int, "protected": bool, "fps": int, "codec": str,
        "format": str, "encoder": str, "total": float}
FILES = ("latent.safetensors", "video.mp4", "video.mov", "join.npy",
         "manifest.json")
NEEDS = {"render": ("latent.safetensors", "video.mp4"),
         "upscale": ("latent.safetensors", "manifest.json")}
# which shot a worker has, in progress.json. No address, no login.
NOTE = dict.fromkeys(("shot", "kind", "job", "prompt", "key"), str)
BUSY = "it answers, but is still busy"
SELF = "it is this PC's own ComfyUI"


class NoAnswer(Exception):
    """One request got no answer."""


class Lost(Exception):
    """The worker is gone, or its shot is. Says why, and in how many seconds
    the worker is asked again (None: never)."""

    def __init__(self, text, rest):
        super().__init__(text)
        self.rest = rest


class Refused(Exception):
    """The worker answered with an error. Says which."""

    def __init__(self, text, code=0, data=None):
        super().__init__(text)
        self.code, self.data = code, data or {}


class Busy(Exception):
    """The worker has work of its own."""


class Changed(Exception):
    """The clip was changed on the master while it was away."""


class Stopped(Exception):
    """The job is over."""


def _full(error):
    """Whether a disk of this PC that takes nothing more is behind it."""
    left, seen = [error], set()
    while left:
        e = left.pop()
        if e is not None and id(e) not in seen:
            if isinstance(e, OSError) and e.errno in FULL:
                return True
            seen.add(id(e))
            left += [e.__cause__, e.__context__]
    return False


def _text(error):
    """What an error says; some say nothing but their kind."""
    return (str(error) or type(error).__name__)[:2000]


def plain(data, keys):
    """The known values of an answer, each only when it is of its kind."""
    out = {}
    if isinstance(data, dict):
        for k, kind in (keys.items() if isinstance(keys, dict)
                        else ((k, float) for k in keys)):
            v = data.get(k)
            if kind is float and type(v) is int:
                v = float(v)
            if type(v) is kind:
                out[k] = v[:400] if kind is str else v
    return out


# ---------------------------------------------------------------------------
# talking to a worker
# ---------------------------------------------------------------------------

class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None         # the files go to the address the user gave only


class Client:
    """One worker over HTTP. Its address may hold a login, so neither the
    address nor an error that could quote it ever leaves this class."""

    def __init__(self, worker, stop=None):
        try:
            parts = urllib.parse.urlsplit(worker["url"])
            host, port = parts.hostname, parts.port
        except (KeyError, ValueError, AttributeError):
            host = None
        if not host or parts.scheme not in ("http", "https"):
            raise Refused("its address cannot be used")
        host = "[%s]" % host if ":" in host else host
        if port:
            host += ":%d" % port
        self.base = urllib.parse.urlunsplit(
            (parts.scheme, host, parts.path.rstrip("/") + "/api", "", ""))
        self.head = {"User-Agent": "h3-music-video"}
        if parts.username is not None or parts.password is not None:
            login = "%s:%s" % (urllib.parse.unquote(parts.username or ""),
                               urllib.parse.unquote(parts.password or ""))
            self.head["Authorization"] = "Basic " + base64.b64encode(
                login.encode("utf-8")).decode("ascii")
        self.patience = LOST.get(worker.get("type"), LOST_ELSE)
        self.stop = stop or threading.Event()
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _Stay())

    def once(self, path, data=None, timeout=None, **query):
        """One request: a POST when there is data. -> the answer, as JSON or
        as the bytes of a file."""
        url = self.base + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        head = dict(self.head)
        if data is not None and not isinstance(data, bytes):
            data = json.dumps(data).encode("utf-8")
            head["Content-Type"] = "application/json"
        elif data is not None:
            head["Content-Type"] = "application/octet-stream"
        try:
            with self.opener.open(urllib.request.Request(
                    url, data=data, headers=head),
                    timeout=timeout or TIMEOUT) as r:
                body = r.read(ANSWER_MAX + 1)
                kind = r.headers.get_content_type()
        except urllib.error.HTTPError as e:
            with e:
                try:
                    body = json.loads(e.read(1 << 20))
                except (OSError, ValueError, http.client.HTTPException):
                    body = {}
            # a proxy that does not reach the worker
            if e.code in (502, 503, 504) or 520 <= e.code <= 530:
                raise NoAnswer() from None
            raise Refused(self._why(e.code, body), e.code,
                          body if isinstance(body, dict) else {}) from None
        except (OSError, http.client.HTTPException, ValueError):
            raise NoAnswer() from None
        if len(body) > ANSWER_MAX:
            raise Refused("its answer is too long")
        if kind == "application/octet-stream":
            return body
        try:
            return json.loads(body) if body.strip() else {}
        except ValueError:
            raise Refused("its answer could not be read") from None

    @staticmethod
    def _why(code, body):
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):         # ComfyUI's own answer
            error = " ".join(str(error.get(k) or "")
                             for k in ("message", "details"))
        if error:
            return str(error).strip()[:1000]
        return {401: "it wants a login", 403: "it refused the request",
                404: "this pack is not there"}.get(
                    code, "it answered with error %d" % code)

    def call(self, path, data=None, timeout=None, **query):
        """once(), tried again until the worker counts as lost. The time
        counts from the first failure: one lost upload alone can take longer
        than that."""
        since = None
        while True:
            if self.stop.is_set():
                raise Stopped()
            try:
                return self.once(path, data, timeout, **query)
            except NoAnswer:
                now = time.monotonic()
                since = now if since is None else since
                if now - since >= self.patience:
                    raise Lost("it does not answer any more", BACK) from None
            self.stop.wait(POLL)

    def ours(self, path, data=None, **query):
        return self.call(ROUTE + path, data, **query)

    # ---- files ----
    def send_files(self, paths):
        """paths: {sha256: file}."""
        names = list(paths)
        for name in self.ours("blobs/have", {"hashes": names})["missing"]:
            size, at = os.path.getsize(paths[name]), 0
            with open(paths[name], "rb") as f:
                while True:
                    f.seek(at)
                    data = f.read(mv_worker.CHUNK)
                    try:
                        at = self.ours("blob", data, timeout=120.0, hash=name,
                                       at=at, size=size)["size"]
                    except Refused as e:
                        # an answer got lost, or somebody else sends it too
                        now = e.data.get("size")
                        if e.code != 409 or type(now) is not int \
                                or not 0 <= now < size or now == at:
                            raise
                        at = now
                    if at >= size:
                        break

    def fetch(self, jid, item, path):
        """One file of the finished job, checked."""
        sha, at = hashlib.sha256(), 0
        with open(path, "wb") as f:
            while at < item["size"]:
                data = self.ours("file", id=jid, name=item["name"], at=at)
                if not isinstance(data, bytes) or not data:
                    raise Refused("a file came back too short")
                at += len(data)
                sha.update(data)
                f.write(data)
        if at != item["size"] or sha.hexdigest() != item["sha256"]:
            raise Refused("a file came back damaged")

    # ---- a job ----
    def submit(self, jid, job):
        """Queues the job. -> its prompt id. The job is only sent again when
        the worker does not know it, so a lost answer does not make the shot
        twice."""
        from .mv_node import NODE_ID, UI_WIDGET
        data = {"prompt": {"1": {"class_type": NODE_ID, "inputs": {
            UI_WIDGET: json.dumps({"job": job})}}}, "prompt_id": jid,
            "client_id": "h3mv-" + jid}
        since = time.monotonic()
        while True:
            if self.stop.is_set():
                raise Stopped()
            try:
                got = self.once("/prompt", data)
                return str(got.get("prompt_id") or jid)
            except NoAnswer:
                if time.monotonic() - since >= self.patience:
                    raise Lost("it does not answer any more", BACK) from None
            self.stop.wait(POLL)
            if self.ours("job", id=jid)["state"] != "gone":
                return jid

    def cancel(self, jid, prompt_id, tries=2):
        """Takes the job back, waiting or running. Never touches another
        prompt. The worker clears up by itself, but not when it refused: then
        it goes on, and a later job can use what it makes. -> whether it took
        all of it in; else the shot may still be made there."""
        refused = []

        def ask(path, data=None):
            for k in range(tries):
                try:
                    return self.once(path, data, timeout=JOIN)
                except Refused:
                    refused.append(path)
                    return {}
                except NoAnswer:
                    if k == tries - 1:
                        raise
        try:
            ask("/queue", {"delete": [prompt_id]})
            running = ask("/queue").get("queue_running") or []
            if any(isinstance(i, list) and prompt_id in i[1:2]
                   for i in running):
                ask("/interrupt", {"prompt_id": prompt_id})
            if not refused:
                ask(ROUTE + "forget", {"id": jid})
        except (NoAnswer, AttributeError):
            return False
        return not refused


ROUTE = "/h3_motion_context/music_video/worker/"


# ---------------------------------------------------------------------------
# a worker's own video model and text encoder
# ---------------------------------------------------------------------------

# the settings a worker can have a value of its own for -> what
# mv_worker.weights calls the file
OWN = {"model_file": "model", "clip_file": "text encoder"}


def own_files(settings, worker):
    """{setting: file} of what the project sets for this worker alone."""
    every = (settings or {}).get("gpu_models")
    entry = every.get(str(worker)) if isinstance(every, dict) else None
    entry = entry if isinstance(entry, dict) else {}
    return {k: entry[k].strip() for k in OWN
            if isinstance(entry.get(k), str) and entry[k].strip()}


def with_own(st, own):
    """The state with a worker's own files in it. How its model is loaded
    goes by that file's ending, not by the kind of the project's."""
    from . import nexus_registry as reg
    st = dict(st, **own)
    if "model_file" in own:
        st["source_type"] = reg.SOURCE_GGUF if own["model_file"].lower() \
            .endswith(".gguf") else reg.SOURCE_DIFFUSION
    return st


def video_model(weights):
    """(name, size) of the video model in an answer of mv_worker.weights, or
    None: an upscale without refine uses none."""
    return next(((w[1], w[2]) for w in weights or [] if w[0] == "model"),
                None)


# ---------------------------------------------------------------------------
# which GPUs there are, and whether they can be used
# ---------------------------------------------------------------------------

def participants():
    """Distributed's answer: {"master", "workers", "problems"}, or None when
    it is not installed."""
    try:
        from server import PromptServer
        ask = PromptServer.instance.distributed_participants
    except (ImportError, AttributeError):
        return None
    try:
        found = ask()
        if found.get("api") != 1:
            raise ValueError("another version")
        return {"master": bool(found["master"]),
                "workers": [dict(w) for w in found["workers"]],
                "problems": [dict(p) for p in found.get("problems") or []]}
    except Exception as e:
        # its text could quote an address
        log.warning("[Music Video] Distributed's list of workers could not "
                    "be read (%s).", type(e).__name__)
        return {"master": True, "workers": [], "problems": [{
            "name": "ComfyUI-Distributed", "text": "its list of workers could "
            "not be read. Update both packs"}]}


def _names(workers):
    """Every name once: the panel tells GPUs apart by it."""
    used, out = {MASTER}, []
    for w in workers:
        name = base = str(w.get("name") or w.get("id") or "Worker")[:80]
        k = 2
        while name in used:
            name, k = "%s (%d)" % (base, k), k + 1
        used.add(name)
        out.append(name)
    return out


def needs(st, kind, own=None):
    """What a job wants of every GPU, as this PC has it. own: a worker's own
    files (own_files). Whether one of those is the right one cannot be seen
    from here, also when this PC has a file of that name: only that it is
    there."""
    st = with_own(mv_worker.known(st), own or {})
    mine = mv_worker.clean_state(st)
    free = {OWN[k] for k in own or ()}
    return {"state": st, "kind": kind,
            "weights": [[what, name, None if what in free else size]
                        for what, name, size in mv_worker.weights(mine, kind)],
            "patches": mv_worker.patches(mine, kind)}


def held(st, kind):
    """{card: why a worker that renders on it is left out}: the cards this
    ComfyUI puts the text encoder or the VAEs on for these settings. An
    upscale encodes no prompt."""
    from . import nexus_models as models
    cfg = models.adapt(st)
    use = {}
    for part, card in (("text encoder", models.clip_card(cfg)
                        if kind == "render" else None),
                       ("VAEs", models.vae_card(cfg))):
        if card:
            use.setdefault(card["id"], (card["name"], []))[1].append(part)
    return {k: "its graphics card (%s) holds this project's %s"
            % (name, " and ".join(parts))
            for k, (name, parts) in use.items()}


def taken(hello, cards):
    """held()'s reason for this worker's card, or ""."""
    card = hello.get("card")
    return cards.get(card, "") if isinstance(card, str) else ""


def differences(want, got):
    """Why a worker's shots would not be the same, in words; "" when they
    would."""
    theirs = {(w[0], w[1]): w[2] for w in got.get("weights") or []}
    out = []
    for what, name, size in want["weights"]:
        have = theirs.get((what, name))
        if have is None:
            out.append("the %s %s is not there" % (what, name))
        elif size is not None and have != size:
            out.append("the %s %s is another file there" % (what, name))
    a, b = set(want["patches"]), set(got.get("patches") or ())
    out += ["the speed patch %s runs only %s" % (
        p, "on this PC" if p in a else "there") for p in sorted(a ^ b)]
    return "; ".join(out + [str(p) for p in got.get("problems") or []])[:600]


def greet(client, seen, name):
    """(why this worker cannot be used, or "", its hello)."""
    try:
        got = client.once(ROUTE + "hello", timeout=ASK)
    except NoAnswer:
        try:
            got = client.once(ROUTE + "hello", timeout=ASK)
        except NoAnswer:
            return "it does not answer", None
    except Refused as e:
        return ("H3 Motion Context is not there, or is too old"
                if e.code == 404 else str(e)), {}
    if not isinstance(got, dict):
        return "its answer could not be read", {}
    if got.get("instance") == mv_worker.INSTANCE:
        return SELF, {}
    if got.get("protocol") != mv_worker.PROTOCOL \
            or got.get("version") != mv_worker.VERSION:
        return "it has version %s of H3 Motion Context, this PC has %s" % (
            str(got.get("version"))[:20], mv_worker.VERSION), {}
    first = seen.setdefault(got.get("instance"), name)
    if first != name:
        return "it is the same ComfyUI as %s" % first, {}
    return "", got


def _lists(client):
    """The video models and text encoders a worker has, for the panel."""
    try:
        got = client.once(ROUTE + "models", timeout=ASK)
    except (NoAnswer, Refused):
        got = None
    got = got if isinstance(got, dict) else {}
    return {k: [n for n in got[k][:5000] if isinstance(n, str)
                and 0 < len(n) <= 400] if isinstance(got.get(k), list)
            else [] for k in ("models", "clips")}


def gpus(pid=None):
    """For the panel: every GPU, and whether a job could use it now. A worker
    is judged with its own files, and also says which it has."""
    found = participants()
    here = found is None or found["master"]
    out = [{"id": "master", "name": MASTER, "type": "master",
            "state": "ready" if here else "out", "why": "" if here else
            "Switched off in the Distributed panel."}]
    if found is None:
        return {"installed": False, "master": True, "gpus": out}
    states, cards, settings = [], {}, {}
    if pid:
        from . import mv_project
        from . import mv_render
        settings = mv_project.load(pid).get("settings") or {}
        cards = held(settings, "render")
        for kind in mv_worker.KINDS:
            st = {k: settings[k] for k in mv_render.CLIP_KEYS
                  + mv_render.UPSCALE_KEYS if k in settings}
            states.append((_smooth(st), kind))
    rows, seen, threads = [], {}, []

    def ask(worker, row, want):
        try:
            client = Client(worker)
            why, hello = greet(client, seen, row["name"])
            if hello is None:
                return
            if not why:     # beside the checks, which can take a while
                threads.append(threading.Thread(
                    target=lambda: row.update(_lists(client)), daemon=True))
                threads[-1].start()
            why = why or taken(hello, cards)
            state = "out" if why else \
                "busy" if hello.get("queue") else "ready"
            for w in want if not why else ():
                bad = differences(w, client.once(ROUTE + "check", {
                    "state": w["state"], "kind": w["kind"]}, timeout=ASK))
                if bad and w["kind"] == "render":
                    state, why = "out", bad
                    break
                if bad:
                    why = "It cannot upscale: " + bad
            row.update(state=state, why=why)
        except NoAnswer:
            pass
        except Exception as e:
            row.update(state="out", why=str(e) if isinstance(e, Refused)
                       else "it could not be asked")
    for worker, name in zip(found["workers"], _names(found["workers"])):
        row = {"id": str(worker["id"]), "name": name,
               "type": worker.get("type"), "state": "offline",
               "why": "it does not answer", "models": [], "clips": []}
        rows.append(row)
        own = own_files(settings, row["id"])
        threads.append(threading.Thread(
            target=ask, args=(worker, row, [needs(st, kind, own)
                                            for st, kind in states]),
            daemon=True))
        threads[-1].start()
    end = time.monotonic() + ASK
    for t in threads:       # grows while it is gone through
        t.join(max(0.0, end - time.monotonic()))
    # copies: a thread that is late may still write in its row
    out += [dict(r) for r in rows]
    out += [{"id": "problem-%d" % k, "name": str(p.get("name")),
             "type": "remote", "state": "out", "why": str(p.get("text"))}
            for k, p in enumerate(found["problems"], 1)]
    return {"installed": True, "master": here, "gpus": out}


def _smooth(st):
    """The 48 fps model by its name: "" means the first one, which can be
    another one on another PC."""
    from . import frame_smooth
    if st.get("frame_rate") == "48" and not st.get("smooth_model"):
        return dict(st, smooth_model=frame_smooth.model_list()[0])
    return st


# ---------------------------------------------------------------------------
# what is sent for one shot
# ---------------------------------------------------------------------------

_SHA = {}       # (disk, file, size, time) -> sha256: a link is the same file


def _sha(path):
    st = os.stat(path)
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if not st.st_ino or key not in _SHA:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if len(_SHA) > 5000:
            _SHA.clear()
        _SHA[key] = h.hexdigest()
    return _SHA[key]


class Parcel:
    """A shot's settings and files, as they are now."""

    def __init__(self, what, row, folder):
        self.folder, self.items = folder, []
        self.song = self.length = None
        self.model = None       # [name, size] of a worker's own video model
        self.job = {"kind": "worker", "what": what, "clip": row["clip"],
                    "frames": row["sampled"]}

    def set_state(self, st):
        from . import nexus_song as tracks
        self.job["state"] = st = mv_worker.known(_smooth(st))
        if st.get("song_sync") not in ("", tracks.SILENCE, tracks.FREE):
            st["song_sync"] = ""        # a file, which is sent

    def use(self, gpu):
        """For this worker: with its own files, when it has any."""
        self.job["state"] = with_own(self.job["state"], gpu.own)
        self.model = gpu.record

    def keep(self, role, path, n=None):
        """A clip, as it is at this moment: it may be replaced meanwhile."""
        dst = os.path.join(self.folder, "send_%d" % len(self.items))
        view._link_or_copy(path, dst)
        self.items.append(({"role": role, "n": n, "ext": ""}, dst))

    def add(self, role, name):
        """A file from the input folder."""
        from .nexus_refs import input_path
        path = input_path(name)
        if not path:
            raise FileNotFoundError("[Music Video] %s is not in the input "
                                    "folder any more." % name)
        item = {"role": role, "n": None,
                "ext": os.path.splitext(path)[1][1:].lower()}
        self.items.append((item, path))
        return item

    def add_song(self, name, song):
        """song: the project's record of its song, with the length it was
        decoded to here."""
        self.song = self.add("song", name)
        self.length = [song.get("samples"), song.get("rate")] \
            if name == song.get("name") else None

    def seal(self):
        """-> {sha256: path} of everything there is to send."""
        for item, path in self.items:
            item["hash"] = _sha(path)
        self.job["files"] = [item for item, _ in self.items]
        return {item["hash"]: path for item, path in self.items}

    def key(self, gpu):
        """The same for the same shot, made from the same files with the same
        models and the same code. Once it is sealed, before it has an id."""
        from .mv_render import _hash
        return _hash("away", self.job, gpu.want["weights"],
                     gpu.want["patches"], gpu.record, self.length,
                     mv_worker.VERSION)


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------

class _Gpu:
    def __init__(self, name, kind="master", client=None):
        self.name, self.kind, self.client = name, kind, client
        self.out = ""           # why it is not used right now
        self.rest = None        # seconds until it is asked again; None: never
        self.entry = None       # its line in left_out
        self.fell = 0           # times it dropped out of a shot in a row
        self.id = None          # Distributed's, for a worker
        self.note = None        # NOTE: the shot of ours it may still have
        self.held = None        # the _Shot kept for it, as it has that one
        self.told = None        # (job, when) it was told to stop that one
        self.ready = kind == "master"   # a worker says so itself first
        self.busy = False
        self.ask_at = 0.0       # not before this time
        self.strikes = set()    # the shots that failed here in a row
        self.made = 0
        self.preview = False
        self.length = None      # the song's, once it was found the same there
        self.instance = None
        self.own = {}           # own_files()
        self.want = None        # needs(), with those in it
        # (name, size) of the video model it makes the job's shots with. The
        # size of a worker's own one is known when it is ready.
        self.model = None
        self.record = None      # the same as [name, size], only of an own one


class _Shot:
    def __init__(self, row):
        # then running, and done, skipped or failed
        self.row, self.state = row, "waiting"
        self.where = None
        self.goes_on = False    # the shot before it is there to go on from
        self.failed = []        # the GPUs it failed on, and
        self.why = None         # the last error
        self.lost = []          # the GPUs that dropped out while making it
        self.after = False      # skipped, because one before it failed
        self.first = False      # the user wants it again now
        self.back = 0


class _Try:
    """A shot being made."""

    def __init__(self, shot, gpu, attempt, tag):
        self.shot, self.gpu, self.attempt, self.tag = shot, gpu, attempt, tag
        self.stage, self.note = "", ""
        self.since = time.monotonic()
        self.job = None         # its id on a worker, from when it is sent
        self.prompt = None      # the prompt's, once the worker has it
        self.recalled = self.stored = False
        self.instead = False    # the worker had to stop an old shot for it


class Farm:
    def __init__(self, job, ctx, send):
        self.job, self.ctx, self.send = job, ctx or {}, send
        self.lock = threading.Condition(threading.RLock())
        self.stop = threading.Event()
        self.closed = False
        self.shots = [_Shot(r) for r in job.todo]
        self.running = []
        self.attempt = 0
        self.error = None       # (shot, exception) that ends the job
        self.bad = 0            # failed shots in a row
        self.left_out = []
        self.notes = []
        self.master = _Gpu(MASTER)
        self.workers, self.threads = [], []     # threads: (gpu, thread)
        self.takes_part = True
        self.seen = {}
        self.held = {}          # held(): cards a worker may not render on
        self.quants = False     # some worker has a video model of its own
        self.waiting = None
        self.client_id = None

    # ---- starting and ending ----
    def run(self):
        from . import mv_render as R
        R._stop_check()
        R._aside("clear out old working folders", lambda: work_dirs.sweep(
            view.output_dir(), STAGING))
        R._aside("forget the last failures", self._project().clear_failed,
                 self.job.plan_id, self.job.kind,
                 [s.row["id"] for s in self.shots])
        self._gather()
        try:
            while True:
                R._stop_check()
                with self.lock:
                    if self._over():
                        break
                    this = self._take(self.master)
                    if this is None:
                        self._say_waiting()
                        self.lock.wait(WAIT)
                        continue
                self._here(this)
        finally:
            self._close()
        failed = [s for s in self.shots if s.state == "failed"]
        if self.error is None and failed and not self._done():
            self.error = (failed[0], failed[0].why)
        if self.error is not None:
            shot, error = self.error
            R._aside("save the error", self._project().set_error,
                     self.job.plan_id, {"shot": shot.row["id"],
                                        "text": _text(error)})
            raise error
        every = [self.master] + self.workers
        return {"made": [s.row["id"] for s in self.shots
                         if s.state == "done"],
                "skipped": [s.row["id"] for s in self.shots
                            if s.state == "skipped" and not s.after],
                "failed": [{"shot": s.row["id"], "text": _text(s.why)}
                           for s in failed],
                "after": [s.row["id"] for s in self.shots if s.after],
                "gpus": {g.name: g.made for g in every if g.made},
                "notes": self.notes + ["%s was not used: %s." % (
                    x["name"], x["why"].rstrip(".")) for x in self.left_out]}

    @staticmethod
    def _project():
        from . import mv_project
        return mv_project

    def _gather(self):
        """The workers there are. Each is asked in its own thread, so the
        master starts at once."""
        found = participants() if self.ctx.get("gpus") != "this" else None
        if found is None or not (found["workers"] or found["problems"]
                                 or not found["master"]):
            return
        alone = self.job.alone()
        if alone:
            self.notes.append(alone)
            return
        self.takes_part = found["master"]
        self.left_out = [{"name": str(p.get("name")),
                          "why": str(p.get("text"))}
                         for p in found["problems"]]
        if not found["workers"]:
            return
        try:
            from server import PromptServer
            self.client_id = PromptServer.instance.client_id
        except (ImportError, AttributeError):
            pass
        st = self.job.needs()
        # read before needs(), which drops the two card settings
        self.held = held(st, self.job.kind)
        want = needs(st, self.job.kind)
        self.master.model = video_model(want["weights"])
        from . import mv_render as R
        away = (R._aside("read which shots the workers have",
                         self._project().load_progress, self.job.plan_id)
                or {}).get("away") or {}
        for w, name in zip(found["workers"], _names(found["workers"])):
            gpu = _Gpu(name, w.get("type"))
            self.workers.append(gpu)
            gpu.id = str(w.get("id"))
            note = plain(away.get(gpu.id), NOTE)
            # one without a key is only to be stopped
            gpu.note = note if set(NOTE) - set(note) <= {"key"} else None
            gpu.own = own_files(self.job.plan.get("settings"), w.get("id"))
            gpu.want = needs(st, self.job.kind, gpu.own) if gpu.own else want
            gpu.model = video_model(gpu.want["weights"])
            self.quants = self.quants or (
                "model_file" in gpu.own and gpu.model is not None
                and self.master.model is not None)
            try:
                gpu.client = Client(w, self.stop)
            except Refused as e:
                self._leave_out(gpu, str(e), None)
                continue
            with self.lock:     # before this PC takes its first shot
                self._claim(gpu)
            self.threads.append((gpu, threading.Thread(
                target=self._serve, args=(gpu,), daemon=True,
                name="music video: " + name)))
        for _, t in self.threads:
            t.start()

    def _close(self):
        """From here on nothing is stored. Waits for a result that is being
        stored, since that holds the lock, and a moment for the rest."""
        with self.lock:
            self.closed = True
            self.stop.set()
            # one that is being sent right now is recalled by its own thread
            away = [t for t in self.running if t.prompt]
            used = [t for g, t in self.threads if not g.out]
            out = [t for g, t in self.threads if g.out]
            for t in self.running:      # too late to give one up
                mv_preview.end(self.job.plan_id, t.shot.row["id"])
            self.lock.notify_all()
        from . import mv_render as R
        helpers = [threading.Thread(target=self._recall, args=(t,),
                                    daemon=True) for t in away]
        for t in helpers:
            t.start()
        end = time.monotonic() + JOIN
        for t in helpers + used:
            t.join(max(0.0, end - time.monotonic()))
        # one may be asking a PC that is switched off, which takes long
        end = time.monotonic() + 0.2
        for t in out:
            t.join(max(0.0, end - time.monotonic()))
        R._aside("clear the running mark", self._project().set_running,
                 self.job.plan_id, None)

    # ---- what the panel sees; all of it with the lock held ----
    def _done(self):
        return sum(s.state == "done" for s in self.shots)

    def _count(self):
        """GPUs working in this job."""
        return max(1, int(self._master_may()) + sum(
            g.ready and not g.out for g in self.workers))

    def _list(self):
        return [{"shot": t.shot.row["id"], "attempt": t.attempt
                 if self.job.kind == "render" else None, "gpu": t.gpu.name,
                 "stage": t.stage, "note": t.note, "preview": t.gpu.preview
                 if self.job.kind == "render" else False}
                for t in self.running]

    def _about(self, this):
        """The fields that say how the job is doing, about one try."""
        n = sum(s.state != "waiting" for s in self.shots)
        out = {"shot": this.shot.row["id"], "n": n, "of": len(self.shots)}
        if self.job.kind == "render":
            out.update(attempt=this.attempt, preview=this.gpu.preview)
        return out

    def _tell(self, this, **fields):
        with self.lock:
            if self.closed:
                return
            if fields.get("stage") != "shot":
                this.stage = str(fields.get("stage", this.stage) or "")
                this.note = str(fields.get("note", this.note) or "")
            of = len(self.shots)
            self.send(**dict(
                self._about(this), **dict(
                    fields, fraction=self._done() / float(of),
                    gpu=this.gpu.name, running=self._list(),
                    done=self._done(), gpus=self._count(),
                    left_out=list(self.left_out))))

    def _mark(self):
        """The running mark in progress.json, for a panel that is opened
        while the job runs."""
        from . import mv_render as R
        if self.closed:
            return
        mark = None
        if self.running:
            mark = dict({"prompt_id": self.ctx.get("prompt_id")},
                        **self._about(self.running[0]), jobs=self._list(),
                        done=self._done(), gpus=self._count())
        R._aside("mark the shot as running", self._project().set_running,
                 self.job.plan_id, mark)

    def _say_waiting(self):
        """Nothing is being made: say on whom the job waits."""
        text = None
        if not self.running:
            text = ", ".join(g.name for g in self.workers
                             if g.busy and not g.out)
            text = "Waiting: %s is busy with other work." % text if text \
                else "Asking the other GPUs."
        if text and text != self.waiting:
            self.send(stage=self.job.kind, state="live", note=text,
                      shot=None, of=len(self.shots), gpu=None, running=[],
                      n=sum(s.state != "waiting" for s in self.shots),
                      done=self._done(), gpus=self._count(),
                      fraction=self._done() / float(len(self.shots)),
                      left_out=list(self.left_out))
        self.waiting = text

    # ---- handing out; with the lock held ----
    def _shared(self):
        return any(not g.out for g in self.workers)

    def _master_may(self):
        """The master makes shots, or has to: nobody else is left."""
        return self.takes_part or not self._shared()

    def _others(self, shot):
        """Who can still try a shot that failed."""
        left = [] if shot.where == HERE else [
            g for g in self.workers if not g.out]
        if self._master_may() or shot.where == HERE:
            left.append(self.master)
        left = [g for g in left if g not in shot.failed]
        # the last try is for the PC the project was made on
        return [self.master] if shot.failed and self.master in left else left

    def _over(self):
        if self.running:
            return False
        if self.error is not None:
            return True
        for s in self.shots:
            if s.state == "waiting" and s.failed and not self._others(s):
                self._gave_up(s, s.why)     # the other GPU is gone by now
        return self.error is not None or all(
            s.state in ("done", "skipped", "failed") for s in self.shots)

    def _next(self, gpu):
        """The shot this GPU should make now, or None."""
        chains, ready = {}, []
        for s in self.shots:
            left = chains.setdefault(s.row["chain"], [])
            if s.state in ("done", "skipped", "failed"):
                continue
            left.append(s)
            if len(left) > 1 or s.state != "waiting":
                continue
            # Only what was left out in its own run can stop it. Asked once:
            # blocked() reads the whole project, and the shots before this
            # one are settled.
            if not s.goes_on:
                if any(o.state == "failed" and o.row["chain"]
                       == s.row["chain"] for o in self.shots):
                    s.state, s.after = "skipped", True
                    left.pop()
                    continue
                if any(o.state == "skipped" and o.row["chain"]
                       == s.row["chain"] for o in self.shots) \
                        and self.job.blocked(s.row):
                    s.state = "skipped"
                    left.pop()
                    continue
                s.goes_on = True
            # with no worker in use it stays open, as one may come back
            if s.where is None and self._shared():
                s.where = self._where(s)
                if s.where == DONE:
                    self._leave_as_it_is(s)
                    left.pop()
                    continue
            ready.append(s)
        if self.error is not None or self.closed:
            return None
        ready = [s for s in ready if gpu in self._others(s)
                 and not self._kept(gpu, s)
                 and (s is gpu.held or not self._risky(gpu, s))]
        if gpu.held in ready:   # it is at work on that one already
            return gpu.held
        if any(s.first for s in ready):
            return next(s for s in ready if s.first)
        if self._shared():
            # equals stay in the list's order
            ready.sort(key=lambda s: -sum(
                o.row["sampled"] for o in chains[s.row["chain"]]))
        return next((s for s in ready if self._fits(gpu, s)), None)

    def _risky(self, gpu, shot):
        """Whether the shot is left to another GPU, since this one dropped
        out while making it. Only when another will come for it, which is
        also why such a shot passes _fits everywhere."""
        return gpu in shot.lost and any(
            g not in shot.lost and not g.busy for g in self._others(shot))

    def _kept(self, gpu, shot):
        """Whether the shot is kept for another GPU, which has it already.
        Not for one that is out or may not make it."""
        return any(g.held is shot and g is not gpu
                   and g in self._others(shot) for g in self.workers)

    def _claim(self, gpu):
        """Keeps the shot this worker has a note for, when this job can still
        use it. -> True, or False when the worker is to stop it, or None: no
        note, or it is for another job."""
        note, gpu.held = gpu.note, None
        if not note:
            return None
        if all(r["id"] != note["shot"] for r in self.job.rows):
            return False
        shot = next((s for s in self.shots
                     if s.row["id"] == note["shot"]), None)
        if shot is None or note["kind"] != self.job.kind:
            return None
        run = [s for s in self.shots if s.row["chain"] == shot.row["chain"]]
        # upscales that are current still wait when a job begins, see _next
        if not note.get("key") or shot.state != "waiting" or shot.failed \
                or any(s.state != "done" and (
                    s.state != "waiting" or self._where(s) != DONE)
                       for s in run[:run.index(shot)]) \
                or any(g.held is shot for g in self.workers) \
                or (shot.where or self._where(shot)) != ANY:
            return False
        gpu.held = shot
        return True

    def _fits(self, gpu, shot):
        """Whether this GPU may make the shot, as far as its video model
        goes: a shot that carries on is made with the model of the one before
        it, or the join shows. It is left to a GPU with that model as long as
        one will come for it: one that can still get this shot, and is not at
        work for somebody else. One that makes another shot of this job is
        waited for, and so is one that has not said yet whether it is ready;
        both end, or put it out. With no such GPU anyone may, and so may
        anyone when the shot failed or its GPU dropped out. (A shot the user
        gave up is handed out before this is asked.)"""
        if not self.quants or shot.failed or shot.lost or shot.row["first"]:
            return True
        want = self._model_before(shot)
        return self._has(gpu, want) or not any(
            self._has(g, want) and not g.busy for g in self._others(shot))

    @staticmethod
    def _has(gpu, model):
        """Before a worker is ready only the name of its own file is known."""
        return gpu.model == model or (
            not gpu.ready and gpu.model[0] == model[0])

    def _model_before(self, shot):
        """(name, size) of the video model that made the clip this one
        carries on from: a worker's own one when that was written down, else
        the project's."""
        try:
            name, size = self.job.model_before(shot.row)
            return str(name).replace("\\", "/"), size
        except Exception:       # nothing written down, or not readable now
            return self.master.model

    def _where(self, shot):
        try:
            return self.job.where(shot.row)
        except Exception:
            log.warning("[Music Video] could not see whether the upscale "
                        "still fits", exc_info=True)
            return HERE         # Chain Upscale knows

    def _take(self, gpu):
        shot = self._next(gpu)
        if shot is None:
            return None
        self.attempt += 1       # over the whole job: no two tries share one
        this = _Try(shot, gpu, self.attempt, "h3mv-%s-%d" % (
            self.ctx.get("request_id") or self.job.plan_id, self.attempt))
        shot.state, shot.first = "running", False
        gpu.held = None
        self.running.append(this)
        if gpu is self.master:
            gpu.preview = mv_preview.available()
        this.stage, this.note = self.job.kind, self.job.label(shot.row)
        if self.job.kind == "render":
            mv_preview.begin(self.job.plan_id, shot.row["id"], this.attempt)
        self._mark()
        self._tell(this, stage=this.stage, state="live", note=this.note)
        return this

    def _leave_as_it_is(self, shot):
        """An upscale that is current: nobody has to make it."""
        shot.state = "done"
        this = _Try(shot, self.master, None, "")
        self._tell(this, stage="shot", state="done", seconds=0.0,
                   note=self.job.label(shot.row))

    # ---- how a try ended; with the lock held ----
    def _end(self, this, state):
        if self.job.kind == "render":
            mv_preview.end(self.job.plan_id, this.shot.row["id"])
        this.shot.state = state
        self.running.remove(this)
        self._mark()
        self.lock.notify_all()

    def _finish(self, this, result):
        this.gpu.made += 1
        this.gpu.strikes.clear()
        this.gpu.fell = 0
        self.bad = 0
        self._end(this, "done")
        if self.job.kind == "upscale":      # a render's is gone with save_made
            from . import mv_render as R
            R._aside("forget that the shot failed",
                     self._project().clear_failed, self.job.plan_id,
                     self.job.kind, [this.shot.row["id"]])
        self._tell(this, stage="shot", state="done", result=result,
                   note=self.job.label(this.shot.row),
                   seconds=round(time.monotonic() - this.since, 1))

    def _dropped(self, this):
        """The user gave the shot up: once more with another seed, or
        not in this job."""
        row = this.shot.row
        again = mv_preview.asked(self.job.plan_id, row["id"]) \
            == mv_preview.AGAIN
        try:
            self.job.again(row)
        finally:
            this.shot.first = again
            self._end(this, "waiting" if again else "skipped")
        self._tell(this, stage="shot", state="dropped",
                   note=self.job.label(row))

    def _back(self, this):
        """Nobody's fault: the shot is handed out again."""
        this.shot.where, this.shot.goes_on = None, False
        self._end(this, "waiting")

    def _gave_up(self, shot, error):
        """The shot is not made in this job. The others go on, unless too
        many failed."""
        from . import mv_render as R
        vram.forget_frames(error)   # it is kept until the job is over
        name, text = self.job.label(shot.row), _text(error)
        log.warning("[Music Video] %s failed and is left out of this job.",
                    name, exc_info=error)
        shot.state, shot.why = "failed", error
        self.bad += 1
        if not self.closed:
            R._aside("note the failed shot", self._project().set_failed,
                     self.job.plan_id, shot.row["id"], self.job.kind, text)
        if self.bad >= IN_A_ROW and self.error is None:
            self.error = (shot, RuntimeError(
                "[Music Video] %d shots in a row failed, so the job stopped. "
                "The last one: %s" % (self.bad, R.failure(name, text))))

    def _fail(self, this, error, whole=False):
        """whole: no other shot could be made either."""
        self._end(this, "failed")
        if whole and self.error is None:
            self.error = (this.shot, error)
        self._gave_up(this.shot, error)
        self._tell(this, stage="shot", state="failed", error=_text(error),
                   note=self.job.label(this.shot.row))

    def _strike(self, this, error, text, ours=False):
        """ours: it was this PC's own trouble, which says nothing about the
        GPU."""
        shot, gpu = this.shot, this.gpu
        vram.forget_frames(error)   # it is kept until the job is over
        log.warning("[Music Video] %s failed on %s: %s",
                    self.job.label(shot.row), gpu.name, text)
        shot.failed.append(gpu)
        shot.why = error
        if not ours:
            gpu.strikes.add(shot)
        if len(shot.failed) > 1:    # then it is the shot, not the GPUs
            for g in shot.failed:
                g.strikes.discard(shot)
        if len(gpu.strikes) >= 2 and gpu is not self.master:
            self._leave_out(gpu, "two shots in a row failed there: %s"
                            % text[:300], COOL, had_shot=True)
        if len(shot.failed) > 1 or not self._others(shot):
            self._fail(this, error)
        else:
            self._end(this, "waiting")

    def _leave_out(self, gpu, why, rest, had_shot=False):
        """rest: seconds until it is asked again, None for never."""
        with self.lock:
            if self.closed:
                return
            if had_shot:
                gpu.fell += 1
                if gpu.fell >= RETURNS:
                    why, rest = "it dropped out %d times. The last time: %s" \
                        % (gpu.fell, why), None
            new, gpu.out, gpu.rest = gpu.out != why, why, rest
            gpu.ready = gpu.busy = False
            gpu.held = None
            gpu.strikes.clear()
            if not new:
                return          # asked again, and nothing changed
            # a new entry each time: the old one may be on its way to a panel
            self._list_out(gpu, {"name": gpu.name, "why": why})
            log.warning("[Music Video] %s is not used: %s", gpu.name, why)

    def _list_out(self, gpu, entry):
        """This worker's line in left_out, or None, told to everybody."""
        self.left_out = [x for x in self.left_out if x is not gpu.entry]
        if entry:
            self.left_out.append(entry)
        gpu.entry = entry
        self.lock.notify_all()
        if self.running:
            first = self.running[0]
            self._tell(first, stage=first.stage, state="live",
                       note=first.note)

    # ---- on this PC, in the prompt's own thread ----
    def _here(self, this):
        from . import mv_render as R
        row = this.shot.row

        def tell(**fields):
            self._tell(this, **fields)
        try:
            result = self.job.here(row, tell, self.lock, this.tag)
        except mv_preview.Dropped:
            with self.lock:
                self._dropped(this)
        except R._interrupted():
            raise                   # Stop; _close does the rest
        except Exception as e:
            with self.lock:
                if _full(e):
                    self._fail(this, e, whole=True)
                else:
                    self._strike(this, e, str(e))
        else:
            with self.lock:
                self._finish(this, result)
        R._clean_up()

    # ---- on a worker, in that worker's thread ----
    def _serve(self, gpu):
        """Greets the worker and gives it shots until it is out, and again
        after a rest, as long as it may come back."""
        while True:
            try:
                why, rest = self._greet(gpu)
                if why:
                    self._leave_out(gpu, why, rest)
                else:
                    self._work(gpu)
            except Stopped:
                return
            except Lost as e:
                self._leave_out(gpu, str(e), e.rest)
            except NoAnswer:
                self._leave_out(gpu, "it does not answer", BACK)
            except Refused as e:
                self._leave_out(gpu, str(e), COOL)
            except Exception as e:
                why = "it could not be used (%s)" % type(e).__name__
                if why != gpu.out:
                    log.exception("[Music Video] trouble with %s", gpu.name)
                self._leave_out(gpu, why, COOL)
            with self.lock:
                if self.closed or gpu.rest is None:
                    return
            if self.stop.wait(gpu.rest):
                return

    def _work(self, gpu):
        while True:
            this = None
            with self.lock:
                if self.closed or gpu.out:
                    return
                left = gpu.ask_at - time.monotonic()
                shot = self._next(gpu) if left <= 0 else None
                # a busy one is asked again also without a shot for it:
                # _fits has to know when it is free
                if left > 0 or shot is None \
                        and not (self.quants and gpu.busy):
                    self.lock.wait(left if left > 0 else AGAIN)
                    continue
                if shot is not None and shot is gpu.held:
                    # not asked whether it is free: it is busy with this one
                    this = self._take(gpu)
            if this is None and self._free(gpu):
                with self.lock:
                    this = None if self.closed else self._take(gpu)
            if this is not None:
                self._there(this)

    def _greet(self, gpu):
        """Asks whether the worker can be used, and if so it is from now on.
        -> (why not, or "", seconds until it is asked again)."""
        gpu.length = None       # it may read the song another way by now
        why, hello = greet(gpu.client, self.seen, gpu.name)
        if hello is None:
            return why, BACK
        why = why or taken(hello, self.held)
        if not why:
            with self.lock:
                had = self._claim(gpu)
            state = self._old_state(gpu, gpu.note["job"]) if had else None
            if had is False or had and not state:
                self._stop_old(gpu)
            # One that was out comes back only when it is free, or at work on
            # nothing but the shot kept for it, which _watch gives up when it
            # hangs. Once it is in use the others wait for it, and another
            # shot that hangs there may never end.
            queue = gpu.client.ours("hello").get("queue") if gpu.entry else 0
            if queue and not (queue == 1 and state in ("queued", "running")):
                return BUSY, BACK
            got = gpu.client.ours("check", {
                "state": gpu.want["state"], "kind": gpu.want["kind"]})
            why = differences(gpu.want, got)
        if why:
            return why, None if why == SELF else COOL
        with self.lock:
            if self.closed:
                return "", None
            if state and not self._claim(gpu) and queue:
                return BUSY, BACK       # another GPU took it meanwhile
            gpu.out, gpu.ready = "", True
            gpu.preview = bool(hello.get("preview"))
            gpu.instance = hello["instance"]
            if gpu.model is not None and "model_file" in gpu.own:
                size = video_model(got["weights"])[1]
                gpu.model = (gpu.model[0], size if type(size) is int else None)
                gpu.record = list(gpu.model)
            if gpu.entry:
                log.info("[Music Video] %s is used again.", gpu.name)
                self._list_out(gpu, None)
            self.lock.notify_all()      # who waited for its model, see _fits
        return "", None

    # ---- the shot a worker has, also after a crash ----
    def _note(self, gpu, note, job=None):
        """Writes down which shot the worker has; None: that job is over."""
        from . import mv_render as R
        with self.lock:
            if note or gpu.note and gpu.note["job"] == job:
                gpu.note = note
        R._aside("note which shot a worker has", self._project().set_away,
                 self.job.plan_id, gpu.id, note, job)

    @staticmethod
    def _old_state(gpu, job):
        """How the worker is doing with the shot in its note, or "" when
        nothing can come of it."""
        try:
            state = gpu.client.ours("job", id=job).get("state")
        except Refused:
            return ""
        return state if state in ("queued", "running", "done") else ""

    def _stop_old(self, gpu):
        """Nobody wants the shot in the worker's note any more. -> whether it
        was told so. Else it is told again later."""
        old, gpu.held = gpu.note, None
        if not gpu.told or gpu.told[0] != old["job"]:
            gpu.told = old["job"], time.monotonic()
        heard = gpu.client.cancel(old["job"], old["prompt"])
        if heard:
            self._note(gpu, None, old["job"])
        elif old.get("key"):
            self._note(gpu, dict(old, key=None))
        return heard

    def _free(self, gpu):
        """Whether the worker has nothing of its own to do."""
        with self.lock:
            had = self._claim(gpu)
        if had is False:
            self._stop_old(gpu)
        hello = gpu.client.ours("hello")
        if hello.get("instance") != gpu.instance:
            raise Lost("it was started again", BACK)
        with self.lock:
            gpu.busy = bool(hello.get("queue"))
            if gpu.busy:
                gpu.ask_at = time.monotonic() + AGAIN
                self.lock.notify_all()  # nobody waits for its model now
        # The old shot hangs there. Its own work would be waited for.
        if gpu.busy and gpu.told and time.monotonic() - gpu.told[1] \
                > QUEUED and self._old_state(gpu, gpu.told[0]):
            raise Lost(BUSY, BACK)
        return not gpu.busy

    def _recall(self, this, tries=2):
        """Takes a shot back from its worker, once."""
        with self.lock:
            if this.recalled or this.job is None:
                return
            this.recalled = True
        gpu = this.gpu
        if gpu.client.cancel(this.job, this.prompt or this.job, tries):
            self._note(gpu, None, this.job)
            return
        with self.lock:
            # after Stop, or when it fell silent, what it makes is of use
            if not self.closed and not gpu.out and gpu.note:
                self._note(gpu, dict(gpu.note, key=None))

    def _there(self, this):
        gpu, client = this.gpu, this.gpu.client
        staging, tries = None, 2
        try:
            try:
                root = view.output_dir()
                os.makedirs(root, exist_ok=True)
                # outside Nexus/, where no chain can see it
                staging = work_dirs.make(root, STAGING)
                parcel = self.job.pack(this.shot.row, self.lock, staging)
                parcel.use(gpu)
                files, key = parcel.seal(), parcel.key(gpu)
            except Exception as e:
                # this PC's own trouble: another GPU would not help
                with self.lock:
                    self._fail(this, e, whole=_full(e))
                return
            old, row = gpu.note, this.shot.row
            if old and old["shot"] == row["id"] and old.get("key") == key \
                    and self._old_state(gpu, old["job"]):
                log.info("[Music Video] %s: %s has it already.",
                         self.job.label(row), gpu.name)
                with self.lock:
                    if self.closed:
                        raise Stopped()
                    # again, so that no other worker's note is the newest
                    self._note(gpu, old)
                this.prompt, this.job = old["prompt"], old["job"]
            else:
                if old:
                    this.instead = True
                    if not self._stop_old(gpu) \
                            and self._old_state(gpu, old["job"]):
                        raise Busy()
                client.send_files(files)
                self._same_song(gpu, parcel)
                mv_preview.check(self.job.plan_id, row["id"])
                self._submit(this, parcel, key)
            got = self._watch(this, client)
            back = self._fetch(client, this.job, got, staging)
            with self.lock:
                if self.closed:
                    raise Stopped()
                result = self.job.store(this.shot.row, parcel, back,
                                        got.get("result"), gpu.name)
                this.stored = True
                self._finish(this, result)
        except mv_preview.Dropped:
            self._recall(this)      # it may still wait there
            with self.lock:
                if self.closed:
                    raise Stopped() from None
                self._dropped(this)
        except Stopped:
            raise
        except Busy:
            self._recall(this)      # before anyone else gets it
            with self.lock:
                if this.instead:        # the old shot may hang there
                    self._leave_out(gpu, BUSY, BACK)
                else:
                    gpu.busy = True
                    gpu.ask_at = time.monotonic() + AGAIN
                self._back(this)
        except Changed:
            with self.lock:
                this.shot.back += 1
                if this.shot.back < TRIES:
                    self._back(this)
                else:
                    self._fail(this, RuntimeError(
                        "[Music Video] %s was changed again and again while "
                        "it was being upscaled. Try again when nothing else "
                        "works on this project."
                        % self.job.label(this.shot.row)))
        except Lost as e:
            tries = 1
            with self.lock:
                self._leave_out(gpu, str(e), e.rest, had_shot=True)
                this.shot.lost.append(gpu)
                self._back(this)
        except OSError as e:
            # Client turns the network's errors into its own, so this is a
            # file here. Another program may hold it for a moment, but a full
            # disk is as full for the next GPU.
            error = RuntimeError(
                "[Music Video] %s was sent to %s, but this PC could not read "
                "or save its files: %s" % (self.job.label(this.shot.row),
                                           gpu.name, e))
            with self.lock:
                if _full(e):
                    self._fail(this, error, whole=True)
                else:
                    self._strike(this, error, str(error), ours=True)
        except Exception as e:
            text = str(e) or type(e).__name__
            with self.lock:
                self._strike(this, RuntimeError(
                    "[Music Video] %s failed on %s: %s" % (
                        self.job.label(this.shot.row), gpu.name, text)),
                    text)
        finally:
            if staging:
                shutil.rmtree(staging, ignore_errors=True)
            if this.stored:
                self._note(gpu, None, this.job)
                try:
                    client.once(ROUTE + "forget", {"id": this.job})
                except (NoAnswer, Refused):
                    pass                # it goes by itself after a day
            else:
                self._recall(this, tries)

    def _submit(self, this, parcel, key):
        """Queues the shot. It is noted first, as this PC may crash any
        time."""
        gpu, jid = this.gpu, str(uuid.uuid4())
        parcel.job.update(id=jid, tag=this.tag)
        note = {"shot": this.shot.row["id"], "kind": self.job.kind,
                "job": jid, "prompt": jid, "key": key}
        with self.lock:
            if self.closed:
                raise Stopped()
            self._note(gpu, note)
        this.job = jid
        this.prompt = gpu.client.submit(jid, parcel.job)
        if this.prompt != jid:          # an older ComfyUI
            with self.lock:
                # after Stop the next job may have a note of its own
                if not self.closed:
                    self._note(gpu, dict(note, prompt=this.prompt))

    def _same_song(self, gpu, parcel):
        """The song has to be as long there as it is here, sample for
        sample, or the lips are off. Asked with the first shot."""
        want = parcel.length
        if want is None or gpu.length == want:
            return
        got = gpu.client.ours("check", dict(
            state=gpu.want["state"], kind=gpu.want["kind"],
            song=parcel.song), timeout=120.0).get("song")
        if got != want:
            raise Lost("it reads the song differently (%s samples at %s Hz, "
                       "here %s at %s)" % (tuple(got or (0, 0))[:2]
                                           + tuple(want)), None)
        gpu.length = want

    def _watch(self, this, client):
        """Follows the shot until it is made. -> the worker's last word."""
        pid, shot = self.job.plan_id, this.shot.row["id"]
        jid, seen, gone, sign = this.job, 0, 0, None
        since = queued = time.monotonic()
        while True:
            how = mv_preview.asked(pid, shot)
            got = client.ours("job", id=jid, seen=seen)
            state, now = got.get("state"), time.monotonic()
            gone = gone + 1 if state == "gone" else 0
            if gone > 1:
                raise Lost("it lost the shot. Was it started again?", BACK)
            if state == "queued":
                if how:
                    raise mv_preview.Dropped()
                if now - queued > QUEUED:
                    raise Busy()
            elif state == "running":
                if how:
                    client.ours("drop", {"id": jid})
                mark = (got.get("stage"), got.get("note"), got.get("ticks"))
                if mark[:2] != (sign or (None, None))[:2] and mark[0]:
                    self._tell(this, stage=str(mark[0]), state="live",
                               note=str(mark[1] or "")[:400])
                if mark != sign:
                    sign, since = mark, now
                elif now - since > STILL:
                    # not to be taken over, by the next job either
                    self._note(this.gpu, dict(this.gpu.note, key=None))
                    raise Lost("its shot stood still for %d minutes"
                               % (STILL // 60), COOL)
                if got.get("preview"):
                    self._show(this, got["preview"])
                seen = got.get("seen") or 0
            elif state == "done":
                return got
            elif state == "dropped" and how:
                raise mv_preview.Dropped()
            elif state in ("error", "dropped"):
                raise Refused(str(got.get("error")
                                  or "it was given up there")[:2000])
            self.stop.wait(POLL)
            if self.stop.is_set():
                raise Stopped()

    def _show(self, this, picture):
        """The worker's preview, for the browser tab that started the job."""
        if not isinstance(picture, dict):
            return
        try:
            from server import PromptServer
            with self.lock:
                if not self.closed:
                    PromptServer.instance.send_sync(
                        mv_worker.PREVIEW_EVENT,
                        dict(picture, node_id=this.tag), self.client_id)
        except (ImportError, AttributeError):
            pass

    def _fetch(self, client, jid, got, staging):
        """{name: path} of the shot's files."""
        out = {}
        for item in got.get("files") or []:
            name, size = item.get("name"), item.get("size")
            if name not in FILES or name in out or type(size) is not int \
                    or not 0 < size <= mv_worker.BLOB_MAX:
                raise Refused("it sent a file nobody asked for")
            out[name] = os.path.join(staging, name)
            client.fetch(jid, item, out[name])
        if any(n not in out for n in NEEDS[self.job.kind]) \
                or not any(n.startswith("video.") for n in out):
            raise Refused("a file of the shot is missing")
        return out


def run(job, ctx, send):
    """Makes the shots of a job (mv_render._Render or _Upscale) on every GPU
    that can be used. -> {"made", "skipped": those the user gave up, "failed":
    [{"shot", "text"}], "after": those that carry on from a failed one,
    "gpus", "notes"}."""
    return Farm(job, ctx, send).run()
