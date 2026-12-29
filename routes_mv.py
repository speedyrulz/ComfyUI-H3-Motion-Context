"""HTTP routes for the H3 Music Video panel.

The project on this PC is the truth; the panel reads it here and asks for
changes here. Every change names the revision it was made from, so a second
tab or a running job is never overwritten (409). Heavy work (analysing,
rendering, downloads) is not done here: the panel queues the node for it.

Every POST is same-origin only (csrf_guard). Ids are checked before use and
no path from a request is joined to a folder without that check.
"""

import asyncio
import json
import logging
import os
import random
import re

from . import mv_node

log = logging.getLogger("h3_motion_context")

PREFIX = "/h3_motion_context/music_video"

_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")
_LANGUAGE = re.compile(r"[a-z]{2,3}")
_AUDIO = re.compile(r"\.(wav|mp3|flac|ogg|opus|m4a|aac|mp4|mkv|webm|mov)$", re.I)

# jobs that write the project: the panel's edits wait for them
WRITERS = ("analyse", "plan", "write")
MAKERS = ("render", "upscale")

SETTINGS = frozenset((
    "source_type", "model_file", "clip_file", "vae_file", "vae_audio_file",
    "loras", "patches", "width", "height", "steps", "sampler_name",
    "scheduler", "seed", "context_length", "geiru_drop", "dense_after",
    "lr_refine", "lr_start_noise", "lr_refine_steps", "memory",
    "text_encoder_gpu", "vae_gpu", "clear_card", "gpu_models",
    # the upscale's
    "upscale_model", "scale", "custom_scale", "frame_rate", "smooth_model",
    "refine", "start_noise", "upscale_steps", "upscale_mode",
    "reference_noise", "reference_steps", "token_budget", "codec", "crf",
    "encoder_speed", "keep_frames", "sharpen", "sharpen_amount",
    # the music video's own
    "min_frames", "max_frames", "pace", "cutaways", "use_llm"))
TIMING = ("min_frames", "max_frames", "context_length", "geiru_drop")
SHOT_FIELDS = frozenset((
    "join", "sings", "show_singer", "singer", "sound", "setting", "action",
    "camera", "prompt", "prompt_edited", "seed"))
OPS = ("set", "split", "merge", "move")
CAST_ROLES = ("performer", "scene")
CAST_MAX = 12
GPUS_MAX = 64
NAME_MAX = 400          # characters of a model's name with its folders
PATCH = ("style", "cast", "settings", "lyrics", "stem", "song")


class Busy(Exception):
    """A job is writing the project, or the request is out of date."""


class Confirm(ValueError):
    """The change costs finished shots; the panel asks and sends it again
    with confirm: true."""

    def __init__(self, count):
        self.count = count
        super().__init__("%d finished shot%s would have to be made again."
                         % (count, "" if count == 1 else "s"))


def project_id(value):
    value = str(value or "")
    if not _ID.fullmatch(value):
        raise ValueError("That is not a project name.")
    return value


def _quiet(*_args, **_kw):
    pass


def queued_job(queue, pid):
    """The job for this project that is running or waiting in ComfyUI's
    queue, or None. queue is (running, pending) queue items."""
    for items, running in zip(queue, (True, False)):
        for item in items or ():
            try:
                prompt_id, graph = item[1], item[2]
                nodes = graph.values()
            except (TypeError, IndexError, KeyError, AttributeError):
                continue
            for node in nodes:
                if not isinstance(node, dict) or \
                        node.get("class_type") != mv_node.NODE_ID:
                    continue
                try:
                    raw = node["inputs"][mv_node.UI_WIDGET]
                    job = json.loads(raw).get("job") or {}
                except (TypeError, ValueError, KeyError, AttributeError):
                    continue
                if job.get("project") == pid and job.get("kind"):
                    return {"prompt_id": prompt_id, "kind": job["kind"],
                            "request_id": job.get("request_id"),
                            "running": running}
    return None


def movies(pid):
    """The movies made for a project, newest first, as /view addresses."""
    try:
        import folder_paths
        root = folder_paths.get_output_directory()
    except (ImportError, AttributeError):
        return []
    sub = "Nexus/MusicVideo/%s/movie" % project_id(pid)
    folder = os.path.join(root, *sub.split("/"))
    # mv_movie names them <slug>[_upscaled]_NNN; ProRes movies are .mov
    upscaled = re.sub(r"-[0-9a-f]{6}$", "", pid) + "_upscaled_"
    out = []
    try:
        for name in os.listdir(folder):
            if not name.lower().endswith((".mp4", ".mov")):
                continue
            made = os.path.getmtime(os.path.join(folder, name))
            out.append({"filename": name, "subfolder": sub, "type": "output",
                        "upscaled": name.startswith(upscaled), "made": made})
    except OSError:
        return []
    return sorted(out, key=lambda m: -m["made"])


def model_cards():
    """The two downloadable models with what the Download button says."""
    from . import mv_models
    try:
        status = mv_models.status() or {}
    except Exception:
        log.warning("[Music Video] model status", exc_info=True)
        status = {}
    out = []
    for key, model in mv_models.MODELS.items():
        got = status.get(key) if isinstance(status, dict) else None
        ready = got if isinstance(got, bool) else None
        if isinstance(got, dict):
            ready = got.get("ready", got.get("installed"))
        if ready is None:
            try:
                mv_models.path(key)
                ready = True
            except Exception:
                ready = False
        files = model.get("files") or []
        out.append({"id": key, "label": model.get("label", key),
                    "licence": model.get("licence", ""),
                    "size": sum(int(f.get("size") or 0) for f in files),
                    "ready": bool(ready)})
    return out


def project_view(pid, active=None, upscaled=False):
    """Everything the panel draws for one project. A part that fails says so
    in "trouble" and the rest still loads. upscaled: also which shots have an
    upscale (mv_movie.upscales), for a program that shares an upscale between
    servers; that it is there says that this version takes a list of shots."""
    from . import mv_project
    plan = mv_project.load(project_id(pid))
    plan.pop("undo", None)      # what edits put back; the panel has no use
    trouble = []

    def part(what, empty, work):
        try:
            return work()
        except Exception as e:
            log.warning("[Music Video] %s", what, exc_info=True)
            trouble.append("%s: %s" % (what, e))
            return empty

    progress = part("Reading the progress", {},
                    lambda: mv_project.load_progress(pid)) or {}
    out = {"plan": plan, "progress": progress, "status": {}, "layout": [],
           "problems": [], "cost": None}
    out["fixed"] = part("Looking for finished shots", True,
                        lambda: mv_project.fixed(progress))
    if plan.get("shots"):
        def status():
            from . import mv_render
            return mv_render.status(plan, progress)

        def shots(name):
            from . import mv_shots
            return getattr(mv_shots, name)(plan)
        out["status"] = part("Checking the rendered shots", {}, status)
        out["layout"] = part("Placing the shots", [],
                             lambda: shots("layout"))
        out["problems"] = part("Checking the shot list", [],
                               lambda: shots("problems"))
        out["cost"] = part("Counting the frames", None, lambda: shots("cost"))

        def own_prompts():
            # a prompt the user wrote is checked against the words and refs
            from . import mv_prompts
            return [{"shot": s.get("id"), "text": text}
                    for s in plan["shots"] if s.get("prompt_edited")
                    for text in mv_prompts.check(plan, s)]
        out["problems"] = list(out["problems"]) + part(
            "Checking your prompts", [], own_prompts)
    if upscaled:
        def upscales():
            from . import mv_movie
            return mv_movie.upscales(plan, progress)
        out["upscaled"] = part("Checking the upscaled shots", {}, upscales)
    out["models"] = part("Looking for the audio models", [], model_cards)
    out["movies"] = movies(pid)
    out["active"] = active
    out["trouble"] = trouble
    return out


def _input(name, what):
    from .nexus_refs import input_path
    name = str(name or "").strip()
    if not name or not input_path(name):
        raise ValueError("%s is not in ComfyUI's input folder: %s"
                         % (what, name[:200] or "(none)"))
    return name


def _cast(value):
    if not isinstance(value, list):
        raise ValueError("The cast has the wrong shape.")
    if len(value) > CAST_MAX:
        raise ValueError("That is more than %d pictures in the cast." % CAST_MAX)
    out = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("The cast has the wrong shape.")
        role = item.get("role")
        out.append({"name": _input(item.get("name"), "A cast picture"),
                    "role": role if role in CAST_ROLES else "performer",
                    "who": str(item.get("who") or "")[:200],
                    "note": str(item.get("note") or "")[:500]})
    return out


def _gpu_models(value):
    """The video model and text encoder of single workers, cleaned up. The
    files are on those PCs, so whether they are there is only seen when the
    workers are asked (mv_farm)."""
    from .mv_farm import OWN

    def text(v, most):
        if not isinstance(v, str) or len(v) > most \
                or any(ord(c) < 32 for c in v):
            raise ValueError("The models of the other GPUs have the wrong "
                             "shape.")
        return v.strip()
    if not isinstance(value, dict) or len(value) > GPUS_MAX:
        raise ValueError("The models of the other GPUs have the wrong shape.")
    out = {}
    for worker, files in value.items():
        if not text(worker, 200) or not isinstance(files, dict):
            raise ValueError("The models of the other GPUs have the wrong "
                             "shape.")
        files = {k: text(files[k], NAME_MAX) for k in OWN
                 if files.get(k) is not None}
        files = {k: v for k, v in files.items() if v}
        if files:
            out[worker] = files
    return out


def _lyrics(plan, value):
    if not isinstance(value, dict):
        raise ValueError("The lyrics have the wrong shape.")
    old = dict(plan.get("lyrics") or {})
    language = str(value.get("language") or old.get("language") or "en")
    language = language.strip().lower()
    if not _LANGUAGE.fullmatch(language):
        raise ValueError("The language is a short code such as en, fr or ja.")
    text = str(value.get("text", old.get("text") or ""))
    if len(text) > 100000:
        raise ValueError("Those lyrics are too long.")
    text = text.replace("\r\n", "\n")
    out = dict(old, language=language, text=text)
    if text != (old.get("text") or ""):
        words, lines = [], []
        if text.strip():
            from . import mv_lyrics
            analysis = plan.get("analysis") or {}
            # a guessed time (score 0) is guessed again, not taken as heard
            heard = [w for w in old.get("words") or []
                     if w.get("score", 1.0)]
            words, lines = mv_lyrics.apply_text(
                text, heard, analysis.get("vocal") or [],
                (plan.get("song") or {}).get("duration") or 0.0,
                old.get("text") or "")
        out.update(words=words, lines=lines)
    return out


def _stem(plan, value):
    if not isinstance(value, dict) or \
            value.get("source") not in ("separated", "file", "none"):
        raise ValueError("Choose how the vocals are found.")
    source = value["source"]
    name = ""
    if source == "file":
        name = _input(value.get("name"), "Your vocals file")
    old = plan.get("stem") or {}

    def same(stem):
        if stem.get("source") != source:
            return False
        if source != "file" or stem.get("name") == name:
            return True
        # Analyse works from its own copy, named after what is in the file
        from . import mv_project
        from .nexus_refs import input_path
        mark = "_file_%s_" % str(mv_project.file_hash(input_path(name)))[:8]
        return mark in str(stem.get("name") or "")
    if same(old):
        return dict(old, chosen=True)
    # the vocals that were ready before, for when the choice is put back
    was = old.get("was") or {}
    if old.get("samples") and old.get("name"):
        was = {k: old[k] for k in ("source", "name", "samples", "rate")
               if k in old}
    if was:
        from .nexus_refs import input_path
        if same(was) and input_path(was["name"]):
            return dict(was, chosen=True)
    out = {"name": name, "source": source, "chosen": True,
           "samples": 0, "rate": 0}
    return dict(out, was=was) if was else out


def _song(plan, value):
    song = dict(plan.get("song") or {})
    if not isinstance(value, dict):
        raise ValueError("The song's Start and End have the wrong shape.")
    total = int(round(float(song.get("duration") or 0) * 24))
    try:
        start = int(value.get("start", song.get("start") or 0))
        end = int(value.get("end", song.get("end") or total))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Start and End are times in the song.")
    start = max(0, start)
    end = min(total, end) if total else end
    if end - start < 24:
        raise ValueError("End has to be at least a second after Start.")
    song.update(start=start, end=end)
    return song


def apply_patch(plan, patch):
    """The plan with the panel's changes. mv_project.save refuses the settings
    that are fixed once a shot is made."""
    if not isinstance(patch, dict) or not patch:
        raise ValueError("Nothing to save.")
    unknown = sorted(set(patch) - set(PATCH))
    if unknown:
        raise ValueError("Cannot change: %s" % ", ".join(unknown)[:200])
    plan = dict(plan)
    timing = False
    if "style" in patch:
        plan["style"] = str(patch["style"] or "")[:4000]
    if "cast" in patch:
        plan["cast"] = _cast(patch["cast"])
    if "settings" in patch:
        new = patch["settings"]
        if not isinstance(new, dict):
            raise ValueError("The settings have the wrong shape.")
        bad = sorted(set(new) - SETTINGS)
        if bad:
            raise ValueError("Unknown setting: %s" % ", ".join(bad)[:200])
        if "gpu_models" in new:
            new = dict(new, gpu_models=_gpu_models(new["gpu_models"]))
        old = dict(plan.get("settings") or {})
        plan["settings"] = dict(old, **new)
        timing = any(k in TIMING and old.get(k) != v for k, v in new.items())
    if "lyrics" in patch:
        plan["lyrics"] = _lyrics(plan, patch["lyrics"])
    if "stem" in patch:
        plan["stem"] = _stem(plan, patch["stem"])
    if "song" in patch:
        plan["song"] = _song(plan, patch["song"])
        timing = True
    if plan.get("shots"):
        if timing:
            from . import mv_shots
            plan = _ideas(mv_shots.retime(plan))
        if timing or set(patch) & {"style", "cast", "lyrics"}:
            from . import mv_prompts
            plan = mv_prompts.write_all(plan)
    return plan


def _ideas(plan):
    """The plan with what is empty in its shots filled from the presets."""
    from . import mv_prompts
    seed = (plan.get("settings") or {}).get("seed")
    return mv_prompts.fill_ideas(
        plan, llm=None, seed=seed if isinstance(seed, int) else 1,
        report=_quiet, check=_quiet)


def _ask_first(plan, new, data):
    """Finished shots took hours, so a change that they do not survive is
    made only when the user said yes to it."""
    from . import mv_project
    from . import mv_render
    if data.get("confirm") is True or any(
            mv_project._setting(plan.get("settings"), key)
            != mv_project._setting(new.get("settings"), key)
            for key in mv_project.LOCKED):      # save refuses these
        return
    count = mv_render.recut(plan, new, mv_project.load_progress(plan["id"]))
    if count:
        raise Confirm(count)


def _at_revision(pid, revision):
    from . import mv_project
    plan = mv_project.load(pid)
    if revision != plan.get("revision"):
        raise mv_project.Conflict("The project changed since you loaded it.")
    return plan


def save(data):
    from . import mv_project
    pid, based_on = data["id"], data.get("revision")
    plan = _at_revision(pid, based_on)
    new = apply_patch(plan, data.get("patch"))
    _ask_first(plan, new, data)
    mv_project.save(new, based_on)


def edit(data):
    from . import mv_project
    from . import mv_prompts
    from . import mv_shots
    pid, based_on = data["id"], data.get("revision")
    op = data.get("op")
    if not isinstance(op, dict) or op.get("op") not in OPS \
            or not isinstance(op.get("id"), str):
        raise ValueError("Unknown change to the shot list.")
    if op["op"] == "set":
        fields = op.get("fields")
        if not isinstance(fields, dict) or set(fields) - SHOT_FIELDS:
            raise ValueError("Unknown change to the shot.")
    plan = _at_revision(pid, based_on)
    if not any(s.get("id") == op["id"] for s in plan.get("shots") or []):
        raise ValueError("That shot is not in the list any more.")
    new = mv_shots.edit(plan, op)
    _ask_first(plan, new, data)
    mv_project.save(mv_prompts.write_all(_ideas(new)), based_on)


def rebuild(data):
    from . import mv_project
    from . import mv_prompts
    from . import mv_shots
    pid, based_on = data["id"], data.get("revision")
    plan = _at_revision(pid, based_on)
    if not plan.get("analysis"):
        raise ValueError("Analyse the song first.")
    plan = mv_shots.build(plan)
    # only what is empty is filled, so kept shots keep their ideas
    plan = mv_prompts.fill_ideas(plan, llm=None,
                                 seed=random.randrange(1, 2 ** 31),
                                 report=_quiet, check=_quiet)
    plan = mv_prompts.write_all(plan)
    mv_project.save(plan, based_on)


def downbeat(data):
    from . import mv_project
    from . import mv_audio
    pid, based_on = data["id"], data.get("revision")
    by = data.get("by")
    if not isinstance(by, int) or not -16 <= by <= 16:
        raise ValueError("Move the bar starts by a few beats.")
    plan = _at_revision(pid, based_on)
    if not plan.get("analysis"):
        raise ValueError("Analyse the song first.")
    plan["analysis"] = mv_audio.shift_downbeat(plan["analysis"], by)
    mv_project.save(plan, based_on)


def approve(data):
    from . import mv_project
    pid, revision = data["id"], data.get("revision")
    plan = _at_revision(pid, revision)
    if not plan.get("shots"):
        raise ValueError("There is no shot list to approve.")
    mv_project.set_approved(pid, revision)


CHANGES = {"save": save, "edit": edit, "rebuild": rebuild,
           "downbeat": downbeat, "approve": approve}


def _still_fits(name, data):
    """mv_project locks these once a shot is made; the first one may be in
    the making."""
    from . import mv_project
    patch = data.get("patch") if name == "save" else None
    new = patch.get("settings") if isinstance(patch, dict) else None
    if not isinstance(new, dict):
        return
    old = mv_project.load(data["id"]).get("settings") or {}
    if any(k in new and mv_project._setting(new, k)
           != mv_project._setting(old, k) for k in mv_project.LOCKED):
        raise Busy("The size, the overlap and Geiru drop cannot change while "
                   "shots are being rendered. Press Stop first.")


def change(name, data, active=None):
    """One of the CHANGES, then the project as it is now. Refused while a job
    that writes the project is queued or running."""
    data = dict(data, id=project_id(data.get("id")))
    if active and active.get("kind") in WRITERS:
        raise Busy("The song is being worked on. Wait for it to finish, or "
                   "press Stop.")
    if active and active.get("kind") in MAKERS:
        _still_fits(name, data)
    CHANGES[name](data)
    return project_view(data["id"], active)


def create(data):
    from . import mv_project
    song = _input(data.get("song"), "The song")
    if not _AUDIO.search(song):
        raise ValueError("Choose a sound file (WAV, MP3, FLAC, M4A or OGG).")
    plan = mv_project.create(song, str(data.get("name") or "")[:80])
    return project_view(plan["id"])


def delete(data, active=None):
    from . import mv_project
    pid = project_id(data.get("id"))
    if active:
        raise Busy("A job for this project is queued or running. Press Stop "
                   "first.")
    mv_project.delete(pid)
    return {"deleted": pid}


def drop(data):
    """Gives up the shot being rendered: "again" makes it once more with a new
    seed, "skip" goes on with the next. Stop is ComfyUI's own interrupt."""
    from . import mv_preview
    pid = project_id(data.get("id"))
    mv_preview.ask(pid, data.get("shot"), data.get("attempt"),
                   data.get("how"))
    return {"asked": data["how"]}


def register_mv_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return
    server = getattr(PromptServer, "instance", None)
    if server is None or getattr(register_mv_routes, "_done", False):
        return

    from .csrf_guard import require_same_origin

    routes = server.routes

    def bad(msg, status=400, **more):
        return web.json_response(dict(more, error=str(msg)), status=status)

    def queue():
        try:
            return server.prompt_queue.get_current_queue()
        except Exception:
            return ((), ())

    async def off(work, *args):
        return await asyncio.get_running_loop().run_in_executor(
            None, work, *args)

    async def answer(work, *args, pid=None):
        try:
            return web.json_response(await off(work, *args))
        except Busy as e:
            return bad(e, 409)
        except Confirm as e:
            return bad(e, 409, needs_confirm=True, count=e.count)
        except FileNotFoundError as e:
            return bad(e, 404)
        except ImportError as e:
            return bad("A part of Music Video is missing: %s" % e, 500)
        except (KeyError, TypeError) as e:
            log.exception("[Music Video] request")
            return bad("Could not do that: %r" % e, 500)
        except (OSError, ValueError) as e:
            # mv_project.Conflict is a ValueError; told apart by name so a
            # missing module cannot turn every error into an import error
            if type(e).__name__ == "Conflict":
                return bad(e, 409, conflict=True)
            return bad(e)
        except Exception as e:
            log.exception("[Music Video] request")
            return bad("Could not do that: %s" % e, 500)

    async def body(request):
        try:
            data = await request.json()
        except Exception:
            data = None
        return data if isinstance(data, dict) else None

    @routes.get(PREFIX + "/projects")
    async def _projects(request):
        def work():
            from . import mv_project
            return {"projects": mv_project.listing()}
        return await answer(work)

    @routes.get(PREFIX + "/project")
    async def _project(request):
        try:
            pid = project_id(request.rel_url.query.get("id"))
        except ValueError as e:
            return bad(e)
        return await answer(project_view, pid, queued_job(queue(), pid),
                            request.rel_url.query.get("upscaled") == "1")

    @routes.get(PREFIX + "/models")
    async def _models(request):
        return await answer(lambda: {"models": model_cards()})

    @routes.post(PREFIX + "/create")
    @require_same_origin
    async def _create(request):
        data = await body(request)
        if data is None:
            return bad("Bad request body.")
        return await answer(create, data)

    @routes.post(PREFIX + "/delete")
    @require_same_origin
    async def _delete(request):
        data = await body(request)
        if data is None:
            return bad("Bad request body.")
        return await answer(delete, data,
                            queued_job(queue(), str(data.get("id"))))

    @routes.post(PREFIX + "/drop")
    @require_same_origin
    async def _drop(request):
        data = await body(request)
        if data is None:
            return bad("Bad request body.")
        return await answer(drop, data)

    @routes.get(PREFIX + "/gpus")
    async def _gpus(request):
        from . import mv_farm
        return await answer(mv_farm.gpus, request.query.get("id"))

    # for the Music Video of another ComfyUI
    from . import mv_worker
    mv_worker.register(routes, PREFIX, off)

    def changer(name):
        @require_same_origin
        async def handler(request):
            data = await body(request)
            if data is None:
                return bad("Bad request body.")
            return await answer(change, name, data,
                                queued_job(queue(), str(data.get("id"))))
        return handler

    for name in CHANGES:
        routes.post(PREFIX + "/" + name)(changer(name))

    register_mv_routes._done = True
