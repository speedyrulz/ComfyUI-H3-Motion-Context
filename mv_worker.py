"""Making one shot for the H3 Music Video of another ComfyUI (mv_farm.py).

That ComfyUI, the master, keeps the project. This side is handed what one
shot needs, makes it with the same make_clip or run_upscale, and hands the
files back. It never sees a project and never changes one, also when both
ComfyUIs run on one PC and share their folders.

WHAT IS WRITTEN HERE, AND NOWHERE ELSE

    output/Nexus/_worker/blobs/<sha256>        files the master sent
    output/Nexus/_worker/<job id>/             a chain with only this shot
    input/h3_music_video/worker/<sha256>.<ext> the song, vocals, pictures

A request never names a path. Files are named by their sha256, jobs by a
UUID, and what a file is for by one of ROLES; all of them are checked. Only
files and folders with such a name are ever deleted: a job's folder when the
master has its files, or after a day; the rest when it has not been used for
7 days. The time a file was last used is kept in its access time, because
the time it was changed is part of the pack's own cache keys.

A job runs as an ordinary prompt with one H3 Music Video node, so it waits
its turn in the queue and Stop works as always. torch and comfy are only
imported inside functions.
"""

import copy
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid

from . import mv_preview
from . import nexus_registry as reg
from . import nexus_song as tracks
from . import nexus_view as view
from . import upscale_plan as plan_of
from . import vram

log = logging.getLogger("h3_motion_context")

PROTOCOL = 1                # goes up when the two sides stop understanding
INSTANCE = uuid.uuid4().hex     # tells this very process from every other
PROJECT = "_worker"         # stands for the project in mv_preview
CHUNK = 8 << 20             # bytes of a file in one request
BLOB_MAX = 8 << 30          # bytes of one file
PART_AGE = 3600.0           # seconds an unfinished upload is kept
JOB_AGE = 86400.0           # seconds a job's folder is kept
FILE_AGE = 7 * 86400.0      # seconds a file nobody uses is kept
PREVIEW_EVENT = "kj_preview_override"
TICKS = ("progress", "progress_state", "h3mc.upscale")

SOUNDS = ("wav", "mp3", "flac", "ogg", "opus", "m4a", "aac", "mp4", "mkv",
          "webm", "mov")
PICTURES = ("png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff", "avif")
# what a file can be for -> the endings its name may have
ROLES = {"song": SOUNDS, "vocals": SOUNDS, "ref": PICTURES, "slot": (),
         "prev_latent": ()}
KINDS = ("render", "upscale")

_HASH = re.compile(r"[0-9a-f]{64}")
_PART = re.compile(r"[0-9a-f]{64}\.[0-9a-f]{32}\.part")
_INPUT = re.compile(r"[0-9a-f]{64}\.(%s)" % "|".join(SOUNDS + PICTURES))
_INPUT_PART = re.compile(r"[0-9a-f]{64}\.[0-9a-f]{32}\.tmp")

_LOCK = threading.RLock()       # guards _JOBS and what is in it
_JOBS = {}                      # job id -> what job() answers, and more
_FILES = threading.Lock()       # guards the folder of blobs and _PARTS
_PARTS = {}                     # sha256 -> [bytes so far, running hash]


def version():
    """This pack's version, as it is on disk."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "pyproject.toml"), encoding="utf-8") as f:
            return re.search(r'(?m)^version\s*=\s*"([^"]+)"',
                             f.read()).group(1)
    except (OSError, AttributeError):
        return "unknown"


VERSION = version()     # read at the start: that is the code which runs


def check_id(jid):
    """A job id, only when it is a UUID as this pack writes them."""
    try:
        if isinstance(jid, str) and str(uuid.UUID(jid)) == jid:
            return jid
    except ValueError:
        pass
    raise ValueError("Bad job id.")


def check_hash(name):
    if isinstance(name, str) and _HASH.fullmatch(name):
        return name
    raise ValueError("Bad file hash.")


def _int(v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("Bad number.")
    return v


# ---------------------------------------------------------------------------
# the two folders
# ---------------------------------------------------------------------------

def _home():
    return os.path.join(view.output_dir(), reg.ROOT, view.WORKER_SUB)


def _blobs():
    return os.path.join(_home(), "blobs")


def _blob(name):
    return os.path.join(_blobs(), check_hash(name))


def _input_rel(name, ext):
    from .mv_node import STEM_SUB
    return "%s/worker/%s.%s" % (STEM_SUB, check_hash(name), ext)


def _inputs():
    import folder_paths
    from .mv_node import STEM_SUB
    return os.path.join(folder_paths.get_input_directory(), STEM_SUB,
                        "worker")


def _chain(jid):
    return "%s/%s" % (view.WORKER_SUB, check_id(jid))


def _used(path):
    """Notes that a file is needed now. False when it is not there."""
    try:
        os.utime(path, ns=(time.time_ns(), os.stat(path).st_mtime_ns))
        return True
    except OSError:
        return False


def _old(folder, match, age, used=(), last="st_atime"):
    """The folder's own entries with a name of ours that nobody used for
    this long. A folder that is a link is somebody else's."""
    if os.path.islink(folder):
        return
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for e in entries:
        try:
            if match(e.name) and e.name.split(".")[0] not in used \
                    and not e.is_symlink() and time.time() - getattr(
                        e.stat(follow_symlinks=False), last) > age:
                yield e
        except OSError:
            continue


def _is_job(name):
    try:
        return bool(check_id(name))
    except ValueError:
        return False


def sweep():
    """Clears away what no job needs any more."""
    with _LOCK:
        live = {k: j for k, j in _JOBS.items() if j["state"] == "running"}
        used = {h for j in live.values() for h in j["hashes"]}
        for k in [k for k, j in _JOBS.items() if k not in live
                  and time.time() - j["ended"] > JOB_AGE]:
            _JOBS.pop(k)
    for e in _old(_home(), _is_job, JOB_AGE, live, "st_mtime"):
        shutil.rmtree(e.path, ignore_errors=True)
    with _FILES:
        gone = [e for f, m, age, last in (
            (_blobs(), _HASH.fullmatch, FILE_AGE, "st_atime"),
            (_blobs(), _PART.fullmatch, PART_AGE, "st_mtime"),
            (_inputs(), _INPUT.fullmatch, FILE_AGE, "st_atime"),
            (_inputs(), _INPUT_PART.fullmatch, PART_AGE, "st_mtime"))
            for e in _old(f, m, age, used, last)]
        for e in gone:
            try:
                os.remove(e.path)
            except OSError:
                continue
            if e.name.endswith(INSTANCE + ".part"):
                _PARTS.pop(e.name.split(".")[0], None)


# ---------------------------------------------------------------------------
# files from the master
# ---------------------------------------------------------------------------

def missing(hashes):
    """Which of these files are not here yet."""
    from .mv_render import _aside
    if not isinstance(hashes, list) or len(hashes) > 10000:
        raise ValueError("Bad list of files.")
    _aside("clear out old worker files", sweep)     # before every shot
    return [h for h in hashes if not _used(_blob(h))]


class Elsewhere(Exception):
    """A piece of a file that does not go on where the file ends now."""

    def __init__(self, size):
        super().__init__("The file is %d bytes long now." % size)
        self.size = size


def add(name, at, size, data):
    """The next piece of a file. The last one is checked and puts the file
    in its place. -> the file's length so far."""
    path = _blob(name)
    if not 0 <= at <= size or not 0 <= size <= BLOB_MAX \
            or at + len(data) > size or (size and not data):
        raise ValueError("Bad size of a file.")
    part = "%s.%s.part" % (path, INSTANCE)
    with _FILES:
        if os.path.isfile(path):
            return size
        have = _PARTS.setdefault(name, [0, hashlib.sha256()])
        if have[0] != at:
            raise Elsewhere(have[0])
        os.makedirs(_blobs(), exist_ok=True)
        try:
            with open(part, "ab" if at else "wb") as f:
                f.write(data)
            have[0] += len(data)
            have[1].update(data)
            if have[0] < size:
                return have[0]
            if have[1].hexdigest() != name:
                raise ValueError("A file arrived damaged.")
            os.replace(part, path)
        except BaseException:
            # start again from nothing; a full disk ends here too
            _PARTS.pop(name, None)
            try:
                os.remove(part)
            except OSError:
                pass
            raise
        _PARTS.pop(name, None)
        return size


def _place(src, dst):
    """dst is src's copy. Another ComfyUI on this PC may do the same now."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if _used(dst):
        return
    tmp = os.path.join(os.path.dirname(dst), "%s.%s.tmp" % (
        os.path.basename(src), uuid.uuid4().hex))
    try:
        view._link_or_copy(src, tmp)
        view._replace(tmp, dst)
    finally:
        view._remove(tmp)
    _used(dst)


def _file(item, kind_of=ROLES):
    """(role, sha256, ending, number) of one file of a job, checked."""
    if not isinstance(item, dict) or item.get("role") not in kind_of:
        raise ValueError("Bad file in the job.")
    role = item["role"]
    ext = str(item.get("ext") or "").lower()
    if (ext not in ROLES[role]) if ROLES[role] else ext:
        raise ValueError("Bad kind of file: %s" % ext[:20])
    return role, check_hash(item.get("hash")), ext, item.get("n")


# ---------------------------------------------------------------------------
# what the two sides have to agree on. The master runs these too.
# ---------------------------------------------------------------------------

def own_name(name):
    """A model's name as this PC writes it: the master may be a Linux one
    and this Windows, or the other way round."""
    name = str(name or "")
    return name.replace("\\", "/") if os.sep == "/" \
        else name.replace("/", os.sep)


def known(st):
    """The part of a state that goes to a worker. Not the memory setting,
    since every PC reads its own card, nor which card holds the encoder and
    VAEs or whether the main card is cleared between steps, since a worker
    has everything on its one card, and no names of files or folders:
    those are chosen on the worker."""
    from . import mv_render
    keys = set(mv_render.CLIP_KEYS + mv_render.UPSCALE_KEYS) \
        - {"memory", "clear_card", *vram.GPU_KEYS} | {
        "mode", "user_prompt", "seed", "frames", "clip_index", "song_start",
        "song_end", "song_sync"}
    return {k: copy.deepcopy(v) for k, v in st.items() if k in keys}


def clean_state(st):
    """The state from the master with only known settings in it, and with
    this PC's own names for the models."""
    if not isinstance(st, dict):
        raise ValueError("Bad settings.")
    st = known(st)
    for key in ("model_file", "clip_file", "vae_file", "vae_audio_file",
                "upscale_model", "smooth_model"):
        if st.get(key):
            st[key] = own_name(st[key])
    loras = st.get("loras")
    st["loras"] = [dict(l, name=own_name(l.get("name")))
                   for l in (loras if isinstance(loras, list) else [])
                   if isinstance(l, dict)]
    return st


def weights(st, kind):
    """[[what, name, size or None]] of every model file the job uses."""
    from . import mv_render
    from . import nexus_models as models
    from . import nexus_pipeline as pipe

    def full(folder):
        import folder_paths
        return lambda n: folder_paths.get_full_path(folder, n)
    cfg, up = models.adapt(st), kind == "upscale"
    u = pipe.upscale_settings(st)
    want = [("video VAE", cfg["vae"], models._vae_path),
            ("audio VAE", cfg["audio_vae"], models._vae_path)]
    if not up or u["refine"]:
        want.append(("model", cfg["model"], models._model_path))
        want += [("LoRA", l["name"], models._lora_path)
                 for l in cfg["loras"]]
    if not up:
        want.append(("text encoder", cfg["clip"], models._clip_path))
    if up and u["scale"] != "1x":
        want.append(("upscale model", u["upscale_model"],
                     full("latent_upscale_models")))
    if up and u["frame_rate"] == "48":
        want.append(("smoothing model", u["smooth_model"],
                     full("frame_interpolation")))
    out = []
    for what, name, find in want:
        if name:
            name, size = mv_render._weight(name, find)
            out.append([what, name.replace("\\", "/"), size])
    return out


def patches(st, kind):
    """The speed patches a job would really run with on this PC."""
    from . import nexus_models as models
    from . import nexus_pipeline as pipe
    if kind == "upscale" and not pipe.upscale_settings(st)["refine"]:
        return []
    on = models.adapt(st)["patches"]
    return models.applied(models.every_pass(on) if kind == "upscale" else on)


def check(data):
    """Whether this PC can make shots with these settings: {"problems",
    "weights", "patches"}, and {"song": [samples, rate]} as it is decoded
    here when the master names a song it has sent."""
    from . import nexus_models as models
    if not isinstance(data, dict) or data.get("kind") not in KINDS:
        raise ValueError("Bad check.")
    kind, st = data["kind"], clean_state(data.get("state"))
    out = {"problems": [], "weights": weights(st, kind),
           "patches": patches(st, kind)}
    song = data.get("song")
    if song is not None:
        _, name, ext, _ = _file(song, ("song",))
        with _FILES:
            _place(_blob(name), os.path.join(_inputs(),
                                             "%s.%s" % (name, ext)))
        wave, rate = tracks.decode(_input_rel(name, ext))
        out["song"] = [int(wave.shape[1]), int(rate)]
    if all(w[2] is not None for w in out["weights"]):
        try:
            cfg = models.adapt(st)
            if not any(w[0] == "model" for w in out["weights"]):
                models._check_vaes(cfg, True)
            else:
                models.preflight(cfg, need_audio_vae=True,
                                 need_clip=kind == "render")
        except (ValueError, RuntimeError, OSError) as e:
            out["problems"].append(str(e).replace("[Nexus] ", ""))
    return out


# ---------------------------------------------------------------------------
# one shot
# ---------------------------------------------------------------------------

def _build(jid, job):
    """The job's own chain folder with the clips before it, and the state
    make_clip gets. Every name in it is chosen here."""
    from . import mv_render
    kind = job["what"]
    st = clean_state(job.get("state"))
    clip = _int(job.get("clip"))
    if not 1 <= clip <= 9999:
        raise ValueError("Bad clip number.")
    items = [_file(f) for f in job["files"]]
    chain = _chain(jid)
    low = os.path.dirname(mv_render._slot(chain, 1))
    root = os.path.join(view.output_dir(), *reg.upscale_rel(chain).split("/"))
    os.makedirs(low)            # an id is used once
    st.update(chain_folder=chain, clip_index=clip, up_output="", song="",
              ref_images=[], enhanced="", use_enhanced=False,
              keep_frames=False)
    if st.get("song_sync") not in ("", tracks.SILENCE, tracks.FREE):
        st["song_sync"] = ""
    with _FILES:
        for role, name, ext, n in items:
            src = _blob(name)
            if not _used(src):
                raise FileNotFoundError("A file of this job is gone.")
            if role == "slot":
                if not 1 <= _int(n) <= clip:
                    raise ValueError("Bad clip number.")
                view._link_or_copy(src, mv_render._slot(chain, n))
            elif role == "prev_latent":
                dst = plan_of.clip_latent(root, clip - 1)
                os.makedirs(os.path.dirname(dst))
                view._link_or_copy(src, dst)
            else:
                _place(src, os.path.join(_inputs(), "%s.%s" % (name, ext)))
                rel = _input_rel(name, ext)
                if role == "ref":
                    st["ref_images"].append({"name": rel})
                else:
                    st["song" if role == "song" else "song_sync"] = rel
    if kind == "upscale":
        os.makedirs(root, exist_ok=True)
        # Chain Upscale adds the chain's name itself
        plan_of.write_json(os.path.join(root, "chain.json"),
                           {"seed": _int(job.get("seed"))})
        take = job.get("take")
        if st["song"] and isinstance(take, dict):
            # where the clip is on the song, as its take on the master says
            folder = view.takes_dir(chain, clip)
            os.makedirs(folder)
            view._write_json(os.path.join(folder, view.INDEX), {
                "picked": 1, "slot": "", "takes": [
                    {"take": 1, "song": st["song"],
                     "song_at": float(take.get("song_at") or 0.0),
                     "song_end": float(take.get("song_end") or 0.0),
                     "song_last": bool(take.get("song_last"))}]})
    return st, chain, clip, root


def _made(kind, chain, clip, root, result):
    """({name: path}, what the master is told) of the finished shot."""
    from . import mv_render
    if kind == "render":
        entry = mv_render._picked(chain, clip)[1] or {}
        video = os.path.join(view.takes_dir(chain, clip),
                             "take_%03d.mp4" % result["take"])
        files = {"latent.safetensors": mv_render._slot(chain, clip),
                 "video.mp4": video, "join.npy": view.join_path(video)}
        if not os.path.isfile(files["join.npy"]):
            files.pop("join.npy")
        return files, {"clip": result, "entry": entry}
    folder = plan_of.clip_dir(root, clip)
    video = plan_of.clip_video(root, clip)
    return {"latent.safetensors": plan_of.clip_latent(root, clip),
            "video" + os.path.splitext(video)[1]: video,
            "manifest.json": os.path.join(folder, "manifest.json")}, \
        {"total": (result or {}).get("total")}


def run(job, graph=None, unique_id=None):
    """The job of a kind "worker" node: one shot, in this prompt's thread.
    An error, and ComfyUI's interrupt, also leave it, so that the prompt ends
    as every other. A shot the master gave up ends quietly."""
    from . import nexus_pipeline as pipe
    from .mv_project import file_hash
    jid = check_id(job.get("id"))
    kind = job.get("what")
    if kind not in KINDS or not isinstance(job.get("files"), list):
        raise ValueError("[Music Video] Unknown job from another ComfyUI.")
    now = {"state": "running", "stage": "", "note": "", "fraction": None,
           "error": None, "preview": None, "seen": 0, "ticks": 0,
           "files": {}, "sizes": [], "result": None, "ended": 0.0,
           "tag": "h3mv-" + jid if not isinstance(job.get("tag"), str)
           else job["tag"][:200], "forget": False,
           "hashes": [_file(f)[1] for f in job["files"]]}
    with _LOCK:
        if jid in _JOBS:
            raise ValueError("[Music Video] This job was already made.")
        _JOBS[jid] = now
    mv_preview.begin(PROJECT, jid, 1)

    def tell(**fields):
        mv_preview.check(PROJECT, jid)
        with _LOCK:
            now["ticks"] += 1
            for key in ("stage", "note"):
                if key in fields:
                    now[key] = str(fields[key] or "")[:400]
    state, error = "error", "The shot was stopped on that PC."
    try:
        _listen()
        mv_preview.check(PROJECT, jid)
        st, chain, clip, root = _build(jid, job)
        if kind == "render":
            result = pipe.make_clip(
                st, graph, tell, watch=lambda model: mv_preview.watch(
                    model, PROJECT, jid, now["tag"], st["frames"]))
        else:
            result = pipe.run_upscale(st, graph=graph, unique_id=unique_id,
                                      clip=clip, send=tell)
        files, result = _made(kind, chain, clip, root, result)
        sizes = [{"name": n, "size": os.path.getsize(p),
                  "sha256": file_hash(p)} for n, p in files.items()]
        with _LOCK:
            now.update(files=files, sizes=sizes, result=result)
        state, error = "done", None
    except mv_preview.Dropped:
        state, error = "dropped", None
    except Exception as e:
        error = str(e) or type(e).__name__
        raise
    finally:
        mv_preview.end(PROJECT, jid)
        with _LOCK:
            now.update(state=state, error=error, preview=None,
                       ended=time.time())
        if now["forget"]:
            forget(jid)


def _listen():
    """The previews of the shots made here are kept for their master, who
    asks for them; nobody here would show them. Every sign of progress is
    counted, so the master sees a shot that hangs."""
    from server import PromptServer
    server = PromptServer.instance
    send = server.send_sync
    if getattr(send, "h3mv_worker", False):
        return

    def heard(event, data, sid=None):
        with _LOCK:
            live = [j for j in _JOBS.values() if j["state"] == "running"]
            if live and event == PREVIEW_EVENT and isinstance(data, dict):
                for j in live:
                    if data.get("node_id") == j["tag"]:
                        j["seen"] += 1
                        j["preview"] = data
                        return None
            if event in TICKS:
                for j in live:
                    j["ticks"] += 1
        return send(event, data, sid)
    heard.h3mv_worker = True
    server.send_sync = heard


# ---------------------------------------------------------------------------
# what the master asks
# ---------------------------------------------------------------------------

def _queue():
    from server import PromptServer
    running, waiting = PromptServer.instance.prompt_queue.get_current_queue()
    return list(running), list(waiting)


def hello():
    running, waiting = _queue()
    with _LOCK:
        over = [k for k, j in _JOBS.items() if j["state"] != "running"]
    # a shot that is made stays in the queue for a moment
    busy = [i for i in running + waiting if not any(_holds(i, k)
                                                    for k in over)]
    return {"protocol": PROTOCOL, "version": VERSION, "instance": INSTANCE,
            "preview": mv_preview.available(), "queue": len(busy),
            # the card this ComfyUI renders on, so a master whose encoder or
            # VAEs are on that very card leaves it out
            "card": vram.main_card()}


def models():
    """What this PC's own panel offers as video model and text encoder."""
    from .routes_nexus import model_lists
    got = model_lists()
    return {"models": got["diffusion"] + got["gguf"], "clips": got["clip"]}


def _holds(item, jid):
    """Whether a queued prompt is this job."""
    try:
        return any(jid in json.dumps(node) for node in item[2].values()
                   if node.get("class_type") == "MiniMaxH3MusicVideo")
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def job(jid, seen=0):
    """How a job is doing. "gone": this ComfyUI does not know it."""
    check_id(jid)
    with _LOCK:
        now = _JOBS.get(jid)
        if now is not None:
            out = {k: now[k] for k in ("state", "stage", "note", "fraction",
                                       "error", "seen", "result")}
            out.update(files=now["sizes"], ticks=now["ticks"]
                       + mv_preview.steps(PROJECT, jid), preview=None
                       if now["seen"] <= seen else now["preview"])
            return out
    running, waiting = _queue()
    # one that runs but has not come to its node yet has nothing to tell
    return {"state": "running" if any(_holds(i, jid) for i in running)
            else "queued" if any(_holds(i, jid) for i in waiting)
            else "gone", "ticks": 0}


def drop(jid):
    """The master gave the shot up. It stops after its current step."""
    check_id(jid)
    try:
        mv_preview.ask(PROJECT, jid, 1, mv_preview.SKIP)
    except ValueError:
        pass            # already over: the master sees that in job()
    return {"ok": True}


def forget(jid):
    """The master has the files, or does not want them."""
    check_id(jid)
    with _LOCK:
        now = _JOBS.get(jid)
        if now is not None and now["state"] == "running":
            now["forget"] = True        # run() clears up when it ends
            return {"ok": True}
        _JOBS.pop(jid, None)
    if now is not None:
        shutil.rmtree(os.path.join(_home(), jid), ignore_errors=True)
    return {"ok": True}


def piece(jid, name, at):
    """The next CHUNK of one of a finished job's files."""
    check_id(jid)
    with _LOCK:
        path = ((_JOBS.get(jid) or {}).get("files") or {}).get(name)
    if path is None:
        raise FileNotFoundError("That file is not there.")
    if at < 0:
        raise ValueError("Bad place in a file.")
    with open(path, "rb") as f:
        f.seek(at)
        return f.read(CHUNK)


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

def refused(request):
    """Whether a web page of another site sent this. ComfyUI's own check is
    off with --enable-cors-header, which a worker often has. A master sends
    neither header."""
    from .csrf_guard import _origin_parts, _same
    site = request.headers.get("Sec-Fetch-Site")
    if site is not None:
        return site.strip().lower() not in ("same-origin", "none")
    origin = request.headers.get("Origin")
    if origin is None:
        return False
    return not _same(_origin_parts(origin), request.headers.get("Host"))


def register(routes, prefix, off):
    """off(work, *args): runs work outside the server's own thread."""
    from aiohttp import web

    def route(method, name, work):
        async def handler(request):
            if refused(request):
                return web.json_response(
                    {"error": "Refused a request from another website."},
                    status=403)
            try:
                out = await work(request)
            except Elsewhere as e:
                return web.json_response({"error": str(e), "size": e.size},
                                         status=409)
            except FileNotFoundError as e:
                return web.json_response({"error": str(e)}, status=404)
            except (KeyError, TypeError, ValueError, OSError) as e:
                return web.json_response({"error": str(e)}, status=400)
            except Exception as e:
                log.exception("[Music Video] worker request")
                return web.json_response({"error": str(e)}, status=500)
            if isinstance(out, bytes):
                return web.Response(body=out)
            return web.json_response(out)
        getattr(routes, method)("%s/worker/%s" % (prefix, name))(handler)

    async def body(request):
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Bad request body.")
        return data

    async def _hello(request):
        return await off(hello)

    async def _models(request):
        return await off(models)

    async def _check(request):
        return await off(check, await body(request))

    async def _have(request):
        return {"missing": await off(missing, (await body(request)).get(
            "hashes"))}

    async def _add(request):
        if (request.content_length or 0) > CHUNK:
            raise ValueError("Too much at once.")
        # bytes would be copied whole for every piece that comes in
        data = bytearray(await request.content.read(CHUNK + 1))
        while len(data) <= CHUNK:
            more = await request.content.read(CHUNK + 1 - len(data))
            if not more:
                break
            data += more
        if len(data) > CHUNK:
            raise ValueError("Too much at once.")
        q = request.query
        return {"size": await off(add, q["hash"], int(q["at"]),
                                  int(q["size"]), data)}

    async def _job(request):
        return await off(job, request.query["id"],
                         int(request.query.get("seen") or 0))

    async def _piece(request):
        q = request.query
        return await off(piece, q["id"], q["name"], int(q.get("at") or 0))

    async def _drop(request):
        return await off(drop, (await body(request)).get("id"))

    async def _forget(request):
        return await off(forget, (await body(request)).get("id"))

    for method, name, work in (
            ("get", "hello", _hello), ("get", "models", _models),
            ("post", "check", _check),
            ("post", "blobs/have", _have), ("post", "blob", _add),
            ("get", "job", _job), ("get", "file", _piece),
            ("post", "drop", _drop), ("post", "forget", _forget)):
        route(method, name, work)
