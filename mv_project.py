"""Music video projects on disk (mv_project.py).

    <user>/h3_motion_context/music_video/<id>/project.json    the plan
    <user>/h3_motion_context/music_video/<id>/progress.json   what is made

project.json is written by the routes and by the analyse, plan and write
jobs, and every save of it bumps "revision": a save says which revision it
was made from, and is refused (Conflict) when the file has moved on.
progress.json is written only by jobs.

"approved" is the revision the user approved for rendering. A save that
changes what gets rendered clears it. Any other save carries a current
approval over to the new revision.

Routes and jobs run on different threads, so every read-then-write holds one
lock. No torch, no ComfyUI at import time.
"""

import copy
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import threading
import unicodedata

from . import nexus_registry as reg
from . import mv_shots

log = logging.getLogger("h3_motion_context")

VERSION = 1
PLAN_FILE = "project.json"
PROGRESS_FILE = "progress.json"
ID_RE = re.compile(r"[a-z0-9_]{1,32}-[0-9a-f]{6}")
SHOT_RE = re.compile(r"[A-Za-z0-9_]{1,32}")
# settings that change where the cuts fall
TIMING = ("context_length", "geiru_drop", "min_frames", "max_frames", "pace")
# settings a made clip is stuck with
LOCKED = ("width", "height", "context_length", "geiru_drop")

DEFAULT_SETTINGS = {
    # Nexus's own execState keys
    "source_type": reg.SOURCE_DIFFUSION, "model_file": "", "clip_file": "",
    "vae_file": "", "vae_audio_file": "", "loras": [], "patches": {},
    # "" is the main card, otherwise a second card's UUID
    "text_encoder_gpu": "", "vae_gpu": "",
    # off: the video model stays on the main card between steps
    "clear_card": True,
    # {worker id: {"model_file", "clip_file"}}: what a worker uses instead
    "gpu_models": {},
    "width": reg.DEFAULTS["width"], "height": reg.DEFAULTS["height"],
    "steps": reg.SAMPLING["steps"], "sampler_name": reg.SAMPLING["sampler"],
    "scheduler": reg.SAMPLING["scheduler"], "seed": 0,
    "context_length": reg.HOLD_DEFAULT, "geiru_drop": False,
    "dense_after": reg.DENSE_AFTER_DEFAULT,
    # the music video's own
    "min_frames": mv_shots.MIN_FRAMES, "max_frames": mv_shots.MAX_FRAMES,
    "pace": "medium", "cutaways": True, "use_llm": False,
}
DEFAULT_SETTINGS.update(reg.LR_DEFAULTS)

LOCK = threading.RLock()
_HASHES = {}


class Conflict(ValueError):
    """The project changed since this save was made."""


# ---------------------------------------------------------------------------
# where things are
# ---------------------------------------------------------------------------

def user_dir():
    """The same folder routes_nexus.user_dir() answers (not imported from
    there, which would pull in the server)."""
    import folder_paths
    base = getattr(folder_paths, "get_user_directory", None)
    root_ = base() if callable(base) else os.path.join(
        folder_paths.base_path, "user")
    return os.path.join(root_, "h3_motion_context", "nexus")


def root():
    return os.path.join(os.path.dirname(user_dir()), "music_video")


def check_id(pid):
    if not isinstance(pid, str) or not ID_RE.fullmatch(pid):
        raise ValueError("Not a music video project id.")
    return pid


def check_shot_id(sid):
    if not isinstance(sid, str) or not SHOT_RE.fullmatch(sid):
        raise ValueError("Not a shot id.")
    return sid


def project_dir(pid):
    base = os.path.realpath(root())
    path = os.path.realpath(os.path.join(base, check_id(pid)))
    if os.path.dirname(path) != base:
        raise ValueError("Not a music video project id.")
    return path


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def _write(path, data):
    from .nexus_view import _replace
    tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, allow_nan=False)
    _replace(tmp, path)


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("%s is damaged." % os.path.basename(path))
    return data


def file_hash(path):
    """sha256 of a file, remembered until its size or time changes."""
    path = os.path.realpath(path)
    st = os.stat(path)
    key = (st.st_size, st.st_mtime_ns)
    kept = _HASHES.get(path)
    if kept and kept[0] == key:
        return kept[1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    _HASHES[path] = (key, h.hexdigest())
    return _HASHES[path][1]


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------

def _slug(name):
    text = unicodedata.normalize("NFKD", str(name)).encode(
        "ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:32].strip("_") or "song"


def create(song_name, name=""):
    """A new project for a song in the input folder. -> the plan."""
    from . import nexus_song
    from .nexus_refs import input_path
    song_name = str(song_name or "").strip()
    path = input_path(song_name)
    if not path:
        raise ValueError("That song is not in the input folder.")
    wave, rate = nexus_song.decode(song_name)
    samples = int(wave.shape[1])
    end = samples * mv_shots.FPS // rate
    if end < 1:
        raise ValueError("That song is empty.")
    name = str(name or "").strip()[:120] or \
        os.path.splitext(os.path.basename(song_name))[0][:120]
    with LOCK:
        os.makedirs(root(), exist_ok=True)
        while True:
            pid = "%s-%s" % (_slug(name), secrets.token_hex(3))
            try:
                os.mkdir(project_dir(pid))
                break
            except FileExistsError:
                continue
        plan = {
            "version": VERSION, "id": pid, "name": name, "revision": 1,
            "approved": None,
            "song": {"name": song_name, "hash": file_hash(path),
                     "duration": samples / float(rate), "rate": int(rate),
                     "samples": samples, "start": 0, "end": end},
            "stem": {"name": "", "source": "none", "samples": 0, "rate": 0},
            "analysis": None,
            "lyrics": {"language": "en", "text": "", "words": [], "lines": []},
            "cast": [], "style": "",
            "settings": copy.deepcopy(DEFAULT_SETTINGS), "shots": [],
        }
        _write(os.path.join(project_dir(pid), PLAN_FILE), plan)
    return plan


def load(pid):
    path = os.path.join(project_dir(pid), PLAN_FILE)
    with LOCK:
        if not os.path.isfile(path):
            raise FileNotFoundError("That music video project is gone.")
        return _read(path)


def _setting(settings, key):
    """A setting as it takes effect, so "864" and 864 are one value."""
    value = (settings or {}).get(key, DEFAULT_SETTINGS.get(key))
    try:
        if key in ("width", "height"):
            return reg.snap_dimension(value)
        if key == "context_length":
            return reg.snap_hold(value)
        if key in ("min_frames", "max_frames"):
            return int(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_SETTINGS.get(key)
    return bool(value) if key == "geiru_drop" else value


def _renders(plan):
    """What a save must not change if an approval is to stand."""
    out = {key: plan.get(key) for key in ("lyrics", "cast", "style", "song")}
    out["shots"] = [{k: v for k, v in shot.items()
                     if k not in mv_shots.NOTES}
                    for shot in plan.get("shots") or []]
    # which vocals the lips are made to
    stem = plan.get("stem") or {}
    out["stem"] = [stem.get("source") or "none", stem.get("name") or ""]
    out["timing"] = [_setting(plan.get("settings"), key) for key in TIMING]
    return out


def fixed(progress):
    """Whether a finished clip still holds the project to its LOCKED settings.
    Clips the user deleted do not. A note whose files cannot be looked for
    counts as a clip."""
    from . import nexus_view as view
    for made in (progress.get("shots") or {}).values():
        try:
            chain, clip = made["chain"], int(made["clip"])
            if not os.path.isdir(view.output_dir()):
                return True
            slot = os.path.join(view.output_dir(),
                                *reg.chain_rel(chain).split("/"),
                                "clip_%05d.safetensors" % clip)
            if os.path.isfile(slot) and os.path.isfile(
                    view.clip_video(chain, clip)):
                return True
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            return True
    return False


def save(plan, based_on):
    """Writes a plan made from revision `based_on`. -> the plan as saved,
    with its new revision. The plan's own "revision" and "approved" are not
    taken from the caller."""
    pid = check_id((plan or {}).get("id"))
    with LOCK:
        old = load(pid)
        if old.get("revision") != based_on:
            raise Conflict("The project changed in the meantime. Reload it "
                           "and make the change again.")
        new = copy.deepcopy(plan)
        for shot in new.get("shots") or []:
            check_shot_id(shot.get("id"))
        if fixed(load_progress(pid)):
            for key in LOCKED:
                if _setting(new.get("settings"), key) != \
                        _setting(old.get("settings"), key):
                    raise ValueError(
                        "%s cannot change once a shot is made. Start a new "
                        "project copy for other settings, or delete this "
                        "project's videos."
                        % key.replace("_", " ").capitalize())
        current = old.get("approved") == old["revision"]
        new.update(version=VERSION, id=pid, revision=old["revision"] + 1)
        new["approved"] = new["revision"] \
            if current and _renders(new) == _renders(old) else None
        _write(os.path.join(project_dir(pid), PLAN_FILE), new)
    return new


def reseed(pid, shot_id, was, seed):
    """Gives a shot another seed, so it does not come out the same again. An
    approved list stays approved. -> the plan as saved, or None when the shot
    is gone or the user gave it another seed than `was` already."""
    with LOCK:
        plan = load(pid)
        shot = next((s for s in plan.get("shots") or []
                     if s.get("id") == shot_id), None)
        if shot is None or shot.get("seed") != was:
            return None
        shot["seed"] = seed
        current = plan.get("approved") == plan["revision"]
        plan["revision"] += 1
        plan["approved"] = plan["revision"] if current else None
        _write(os.path.join(project_dir(pid), PLAN_FILE), plan)
    return plan


def set_approved(pid, revision):
    """Marks this revision approved. Not a save: the revision stays."""
    with LOCK:
        plan = load(pid)
        if plan.get("revision") != revision:
            raise Conflict("The project changed in the meantime. Reload it "
                           "and approve again.")
        plan["approved"] = revision
        _write(os.path.join(project_dir(pid), PLAN_FILE), plan)
    return plan


# ---------------------------------------------------------------------------
# progress
# ---------------------------------------------------------------------------

def load_progress(pid):
    """{"shots": the clip made for each, "failed": {shot id: {"kind": "render"
    or "upscale", "text"}}, "away": {worker id: {"shot", "kind", "job",
    "prompt", "key"}}, the shot each worker has, "last_error", "running"}."""
    out = {"shots": {}, "failed": {}, "away": {}, "last_error": None,
           "running": None}
    path = os.path.join(project_dir(pid), PROGRESS_FILE)
    with LOCK:
        try:
            data = _read(path)
        except FileNotFoundError:
            return out
        except (OSError, ValueError) as e:
            # the clips are still on disk; the next render records them again
            log.warning("[MusicVideo] %s: %s", path, e)
            return out
    out.update({k: data[k] for k in out if k in data})
    for k in ("shots", "failed", "away"):
        if not isinstance(out[k], dict):
            out[k] = {}
    return out


def _progress(pid, change):
    with LOCK:
        if not os.path.isfile(os.path.join(project_dir(pid), PLAN_FILE)):
            raise FileNotFoundError("That music video project is gone.")
        progress = load_progress(pid)
        change(progress)
        _write(os.path.join(project_dir(pid), PROGRESS_FILE), progress)
    return progress


def save_made(pid, shot_id, made):
    """Records the clip made for a shot; None forgets it."""
    check_shot_id(shot_id)

    def change(progress):
        if made is None:
            progress["shots"].pop(shot_id, None)
        else:
            progress["shots"][shot_id] = made
        progress["failed"].pop(shot_id, None)
    return _progress(pid, change)


def set_failed(pid, shot_id, kind, text):
    """Notes that a shot could not be made. A failed render stays listed when
    the upscale of the clip from before fails too: it has to be made first."""
    check_shot_id(shot_id)

    def change(progress):
        was = progress["failed"].get(shot_id)
        if kind == "render" or not was or was.get("kind") != "render":
            progress["failed"][shot_id] = {"kind": kind, "text": text}
    return _progress(pid, change)


def clear_failed(pid, kind, shot_ids):
    """Forgets what failed in a job of this kind for these shots, and every
    shot that is not in the list any more."""
    with LOCK:
        known = {s.get("id") for s in load(pid).get("shots") or []}

        def change(progress):
            progress["failed"] = {
                k: v for k, v in progress["failed"].items()
                if k in known and isinstance(v, dict)
                and not (k in shot_ids and v.get("kind") == kind)}
        return _progress(pid, change)


def set_away(pid, worker, note, job=None):
    """Notes which shot a worker has (mv_farm.NOTE). None: it has done with
    that job. A later note stays. Only the worker that was given a shot last
    keeps a key for it: one that is off must not stand in its way."""
    def change(progress):
        if note is not None:
            for other in progress["away"].values():
                if note.get("key") and isinstance(other, dict) and all(
                        other.get(k) == note[k] for k in ("shot", "kind")):
                    other["key"] = None
            progress["away"][worker] = note
        elif (progress["away"].get(worker) or {}).get("job") == job:
            progress["away"].pop(worker, None)
    return _progress(pid, change)


def set_running(pid, running=None):
    """running: {prompt_id, shot, n, of, attempt, preview, jobs, done, gpus},
    or None when nothing is being made. jobs has every shot being made now,
    each {shot, attempt, gpu, stage, note, preview}; the other fields are
    about the oldest."""
    return _progress(pid, lambda p: p.update(running=running))


def set_error(pid, error=None):
    """error: {shot, text}, or None to clear it."""
    return _progress(pid, lambda p: p.update(last_error=error))


# ---------------------------------------------------------------------------
# all of them
# ---------------------------------------------------------------------------

def listing():
    """The projects, newest change first."""
    out = []
    try:
        names = os.listdir(root())
    except OSError:
        return out
    for pid in names:
        if not ID_RE.fullmatch(pid):
            continue
        try:
            plan = load(pid)
            out.append({
                "id": pid, "name": plan.get("name") or pid,
                "song": (plan.get("song") or {}).get("name") or "",
                "revision": plan.get("revision"),
                "approved": plan.get("approved"),
                "shots": len(plan.get("shots") or []),
                "made": len(load_progress(pid)["shots"]),
                "modified": os.path.getmtime(
                    os.path.join(project_dir(pid), PLAN_FILE))})
        except (OSError, ValueError, AttributeError) as e:
            log.warning("[MusicVideo] Skipping project %s: %s", pid, e)
    out.sort(key=lambda p: (-p["modified"], p["id"]))
    return out


def delete(pid):
    """Removes the project's own data. The clips and movies in the output
    folder stay."""
    with LOCK:
        path = project_dir(pid)
        if not os.path.isfile(os.path.join(path, PLAN_FILE)):
            raise FileNotFoundError("That music video project is gone.")
        shutil.rmtree(path)
