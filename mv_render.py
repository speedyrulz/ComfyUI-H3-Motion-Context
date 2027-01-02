"""Rendering a music video's shots, and knowing which are finished.

A run (a cut shot and the continuations after it) is an ordinary Nexus chain
folder, so every shot is made by nexus_pipeline.make_clip and upscaled by
nexus_pipeline.run_upscale exactly as they are. This module works out what
each clip is handed, which shots still have to be made, and keeps the record.

WHAT COUNTS AS FINISHED

Each finished clip has a note ("made"): its place on the song, its length,
and two fingerprints.

    hard   what the movie cannot do without: the clip's place and length, its
           size, the sound H3 heard, the song, and the take it carried on
           from. A shot that differs has to be made again.
    look   prompt, seed, steps, LoRAs, models, pictures. A shot that differs
           still fits the movie; it only looks like the old settings.

Both are about the project's own settings. A clip that another GPU made with
a video model of its own (the project's gpu_models) counts as current too:
its note only says so ("model": [name, size]), for the shot that carries on
from it (mv_farm).

The note is kept twice: in the project's progress.json, and inside the
clip's own takes.json entry. So the take in use always says what it is, also
after another take is picked in the viewer, and a lost progress.json never
costs a finished clip.

WHAT IS DELETED, AND WHEN

Only after a new clip is finished and recorded, never before: takes at its
number that belong to another shot, and clips past the end of the run, which
no shot in the list uses any more. A render that fails or is stopped deletes
nothing. A clip that carried on from the replaced one stays, marked hard: it
fits again if the earlier take is picked again, and is replaced when it is
rendered. Every path that is deleted is built here from the checked project
id, the layout's chain and a clip number, and has to lie inside
output/Nexus/MusicVideo/<project id>/.

torch and comfy are only imported inside functions.
"""

import copy
import gc
import hashlib
import json
import logging
import os
import random
import re
import shutil

from . import nexus_registry as reg
from . import nexus_song as tracks
from . import nexus_view as view
from . import upscale_plan as plan_of

log = logging.getLogger("h3_motion_context")

ROOT = "MusicVideo"         # under output/Nexus
NOTE = "music_video"        # the note's name in a takes.json entry
MISSING, HARD, LOOK, DONE = "missing", "hard", "look", "done"
USABLE = (LOOK, DONE)       # good enough to carry on from and to show
_PART = re.compile(
    r"^.*_(\d{5})(?:\.safetensors|\.mp4|\.join\.npy|\.ending)?$")

# The project's settings a clip or an upscale is made with. Nothing else in
# the project reaches make_clip.
CLIP_KEYS = ("source_type", "model_file", "clip_file", "vae_file",
             "vae_audio_file", "loras", "patches", "width", "height", "steps",
             "sampler_name", "scheduler", "context_length", "geiru_drop",
             "dense_after", "lr_refine", "lr_start_noise", "lr_refine_steps",
             "memory", "text_encoder_gpu", "vae_gpu", "clear_card")
UPSCALE_KEYS = ("upscale_model", "scale", "custom_scale", "frame_rate",
                "smooth_model", "refine", "start_noise", "upscale_steps",
                "upscale_mode", "reference_noise", "reference_steps",
                "token_budget", "codec", "crf", "encoder_speed",
                "keep_frames", "sharpen", "sharpen_amount")


def _quiet(**fields):
    """send, for callers that do not listen."""


def _hash(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str)
                        .encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# what a clip is handed
# ---------------------------------------------------------------------------

def rows_of(plan):
    """The layout, checked: a wrong place would put every later clip out of
    time, so a list that does not add up is refused before anything runs."""
    from . import mv_shots
    rows = mv_shots.layout(plan)
    if not rows:
        raise ValueError("[Music Video] There is no shot list yet. Analyse "
                         "the song first.")
    hold, drop = _holds(plan)
    for k, r in enumerate(rows):
        need = r["head"] + r["kept"] + drop
        before = rows[k - 1] if k else None
        ok = (r["kept"] == r["end"] - r["start"] > 0
              and r["at"] == r["start"] - r["head"] >= 0
              and reg.snap_frames(r["sampled"]) == r["sampled"] >= need
              and (r["last_in_run"] or r["sampled"] == need)
              and (r["clip"] == 1) == bool(r["first"])
              and (before is None or before["end"] == r["start"]))
        if ok and not r["first"]:
            ok = (before is not None and before["chain"] == r["chain"]
                  and before["clip"] == r["clip"] - 1 and r["head"] == hold
                  and not before["last_in_run"])
        if not ok:
            raise ValueError("[Music Video] %s does not fit the shots around "
                             "it. Make the shot list again."
                             % label(rows, r["id"]))
    return rows


def _holds(plan):
    """(frames a continuation holds, frames its clip before it loses)."""
    s = plan.get("settings") or {}
    hold = reg.snap_hold(_int(s.get("context_length"), reg.HOLD_DEFAULT))
    return hold, reg.GEIRU_FRAMES if s.get("geiru_drop") else 0


def _int(v, default=0):
    try:
        return int(round(float(v)))
    except (TypeError, ValueError, OverflowError):
        return default


def label(rows, shot_id):
    """How a shot is named to the user: its number in the list."""
    n = next((k for k, r in enumerate(rows, 1) if r["id"] == shot_id), None)
    return "Shot %s" % (n if n is not None else shot_id)


def labels(rows, ids):
    """"Shot 3", "Shots 2, 5 and 9"."""
    nums = [label(rows, i)[5:] for i in ids]
    if len(nums) == 1:
        return "Shot " + nums[0]
    return "Shots %s and %s" % (", ".join(nums[:-1]), nums[-1])


def failure(name, text):
    """"Shot 3 failed: why", from an error that may say that itself."""
    text = text.replace("[Music Video] ", "", 1).strip()
    return text if text.startswith(name + " failed") \
        else "%s failed: %s" % (name, text)


def _trouble(rows, out, more=""):
    """What to say about the shots that failed in a job, and those that wait
    for them."""
    notes = [failure(label(rows, f["shot"]), f["text"])
             for f in out["failed"]]
    if out["after"]:
        one = len(out["after"]) == 1
        notes.append("%s %s on from a failed shot and %s." % (
            labels(rows, out["after"]), *(("carries", "waits") if one
                                          else ("carry", "wait"))))
    if notes:
        notes.append("Try again with the same button%s." % more)
    return notes


def hears(plan, shot):
    """What H3 hears under this shot: "vocals", "mix", "silence" or "free".
    auto is the vocals for a shot that shows its singer singing, silence for
    every other. Without a vocals file, vocals means the full mix."""
    want = shot.get("sound") or "auto"
    if want == "auto":
        want = "vocals" if shot.get("sings") and shot.get("show_singer") \
            else "silence"
    if want == "vocals" and not _stem(plan):
        want = "mix"
    if want not in ("vocals", "mix", "silence", "free"):
        raise ValueError("[Music Video] Unknown sound choice: %s" % want)
    return want


def _stem(plan):
    """The vocals file's name in the input folder, "" when there is none."""
    stem = plan.get("stem") or {}
    if (stem.get("source") or "none") == "none":
        return ""
    return str(stem.get("name") or "")


def _refs(plan, shot):
    from . import mv_prompts
    return [str(item.get("name") or "") for item in
            mv_prompts.refs_for(plan, shot) or [] if item.get("name")]


def _seed(plan, shot):
    seed = shot.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, (int, float)) or seed < 0:
        seed = (plan.get("settings") or {}).get("seed")
    return min(max(0, _int(seed)), reg.SEED_MAX)


def _run_start(plan, row, rows=None):
    """The song frame the run's first clip starts at. nexus_song adds the
    clips before this one itself, so every clip of a run is given the run's
    own start, not its own."""
    if row["clip"] == 1:
        return row["at"]
    if rows is None:
        from . import mv_shots
        rows = mv_shots.layout(plan)
    return next(r["at"] for r in rows
                if r["chain"] == row["chain"] and r["clip"] == 1)


def state_for(plan, row, shot, rows=None):
    """The panel state nexus_pipeline makes this shot from. row is the shot's
    row of mv_shots.layout(plan). Only listed settings are passed on."""
    settings = plan.get("settings") or {}
    st = {k: copy.deepcopy(settings[k]) for k in CLIP_KEYS + UPSCALE_KEYS
          if k in settings}
    refs = _refs(plan, shot)
    sound = hears(plan, shot)
    st.update({
        "mode": reg.MODE_REF if refs else reg.MODE_T2V,
        "ref_images": [{"name": n} for n in refs],
        "user_prompt": str(shot.get("prompt") or ""),
        "enhanced": "", "use_enhanced": False,
        "seed": _seed(plan, shot),
        "frames": row["sampled"],
        "chain_folder": row["chain"], "clip_index": row["clip"],
        "up_output": "",
        # the song itself is what the clip delivers and records
        "song": (plan.get("song") or {}).get("name") or "",
        "song_start": _run_start(plan, row, rows) / float(reg.FPS),
        "song_end": 0,
        # the full mix is what H3 hears when nothing is said
        "song_sync": {"vocals": _stem(plan), "mix": ""}.get(sound, sound),
    })
    return st


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------

def _file_hash(name):
    """The content of an input file, or None when it is not there."""
    from . import mv_project
    from .nexus_refs import input_path
    path = input_path(name)
    if not path:
        return None
    try:
        return mv_project.file_hash(path)
    except OSError:
        return None


def _stem_hash(plan, shot):
    """The vocals file's hash when this shot hears it, else ""."""
    return (_file_hash(_stem(plan)) or "") \
        if hears(plan, shot) == "vocals" else ""


def _size_of(plan):
    s = plan.get("settings") or {}
    return [reg.snap_dimension(_int(s.get(k)) or reg.DEFAULTS[k])
            for k in ("width", "height")]


def hard_key(plan, shot):
    """The parts of hard that are not a place or a length: size, which sound
    H3 heard, the song. The vocals file is kept beside it (stem_hash)."""
    return _hash("hard", _size_of(plan), hears(plan, shot),
                 (plan.get("song") or {}).get("hash"))


def _weight(name, resolve):
    """A model file by its name and size, so a copy on another disk is the
    same model."""
    if not name:
        return None
    try:
        path = resolve(name)
        return [name, os.path.getsize(path) if path else None]
    except (ImportError, AttributeError, KeyError, OSError):
        return [name, None]


def _look_base(plan):
    """The part of look that every shot shares: settings and models."""
    from . import nexus_models as models
    from . import nexus_pipeline as pipe
    s = plan.get("settings") or {}
    cfg = models.adapt(s)
    # settings() fills in what is unset and snaps the rest, so a value that
    # was never touched and its default are the same look
    made = pipe.settings({k: s[k] for k in CLIP_KEYS if k in s})
    keys = ("steps", "sampler", "scheduler", "dense_after", "lr_refine",
            "lr_start_noise", "lr_refine_steps")
    return [
        {k: made[k] for k in keys}, cfg["source"], cfg["patches"],
        # the prompt of an empty state is the LoRAs' trigger words
        made["prompt"],
        [[_weight(l["name"], models._lora_path), l["strength_model"],
          l["strength_clip"]] for l in cfg["loras"]],
        [_weight(cfg["model"], models._model_path),
         _weight(cfg["clip"], models._clip_path),
         _weight(cfg["vae"], models._vae_path),
         _weight(cfg["audio_vae"], models._vae_path)]]


def look_key(plan, shot, base=None):
    """Everything that changes the picture without moving it. base is
    _look_base(plan) when the caller has it already."""
    return _hash("look", base or _look_base(plan),
                 str(shot.get("prompt") or "").strip(), _seed(plan, shot),
                 [[n, _file_hash(n)] for n in _refs(plan, shot)])


# ---------------------------------------------------------------------------
# the take in use
# ---------------------------------------------------------------------------

def _slot(chain, clip):
    return os.path.join(view.output_dir(), *reg.chain_rel(chain).split("/"),
                        "clip_%05d.safetensors" % int(clip))


def _picked(chain, clip):
    """(takes.json, its entry for the take in use or None)."""
    idx = view._index(view.takes_dir(chain, clip))
    return idx, next((t for t in idx["takes"] if t["take"] == idx["picked"]),
                     None)


def _note(entry):
    """(shot id, made) from a takes.json entry this module signed, else
    (None, None)."""
    try:
        note = json.loads((entry or {}).get(NOTE) or "")
        made = note["made"]
        if made["take"] == entry["take"] and made["take_made"] == entry["made"]:
            return str(note["shot"]), made
    except (KeyError, TypeError, ValueError):
        pass
    return None, None


def identity(made):
    return {"take": made["take"], "take_made": made["take_made"]}


def in_use(row, saved, song):
    """The note of the clip the shot's own place in its chain holds now, or
    None when there is no usable file there or it is another shot's. saved is
    the shot's entry in progress.json, or None; song is the project's own."""
    chain, clip = row["chain"], row["clip"]
    slot = _slot(chain, clip)
    if not (os.path.isfile(slot)
            and os.path.isfile(view.clip_video(chain, clip))):
        return None
    idx, entry = _picked(chain, clip)
    shot, made = _note(entry)
    if made is not None:
        return made if shot == row["id"] else None
    if not isinstance(saved, dict) or saved.get("chain") != chain \
            or saved.get("clip") != clip:
        return None
    if entry is None:
        # Clear took the takes and left the clip, or takes.json could not be
        # read just now. The clip is still the one that was made if its own
        # file has its length.
        if idx["takes"]:
            return None
        try:
            frames = tracks.frames_of(plan_of.latent_video_steps(slot))
        except (OSError, ValueError):
            return None
        return saved if frames == saved.get("sampled") else None
    if entry["take"] == saved.get("take") \
            and entry.get("made") == saved.get("take_made"):
        return saved
    # a take that was not made here (the Nexus panel): used as it is when it
    # has the same song, place on it, length and size
    try:
        same = (entry["song"] == song
                and entry["frames"] == saved["frames"]
                and [entry["width"], entry["height"]] == saved["frames_size"]
                and abs(entry["song_at"] - row["at"] / reg.FPS)
                <= tracks.SAME_PLACE)
    except (KeyError, TypeError):
        same = False
    if not same:
        return None
    out = dict(saved, take=entry["take"], take_made=entry.get("made"),
               last=bool(entry.get("song_last")))
    out.pop("model", None)      # that was about the take before
    return out


def _covers(row, made, hold, drop):
    """Whether a clip still holds this shot's frames, all of them, in the
    same place. Its video has lost the held frames, and its last `drop` too
    unless it kept its ending."""
    if any(made.get(k) != row[k] for k in ("chain", "clip", "at", "head")):
        return False
    if made.get("hold") != hold or bool(made.get("geiru")) != bool(drop):
        return False
    if not row["last_in_run"]:
        # the next clip carries on from this one's last frames
        return made.get("sampled") == row["sampled"] and not made.get("last")
    lead = row["head"] if row["clip"] == 1 else 0
    return _int(made.get("frames")) >= lead + row["kept"]


def current(plan, progress, rows=None):
    """{shot id: (state, made or None)} in the list's order."""
    if rows is None:
        # not rows_of: the panel shows a list that does not add up too
        from . import mv_shots
        rows = mv_shots.layout(plan)
    base = _look_base(plan)
    shots = {s["id"]: s for s in plan.get("shots") or []}
    saved = (progress or {}).get("shots") or {}
    hold, drop = _holds(plan)
    out, before = {}, None
    for row in rows:
        shot = shots[row["id"]]
        made = in_use(row, saved.get(row["id"]),
                      (plan.get("song") or {}).get("name"))
        if made is None:
            state = MISSING
        else:
            stem = _stem_hash(plan, shot)
            fits = (_covers(row, made, hold, drop)
                    and made.get("hard") == hard_key(plan, shot)
                    # a vocals file that is gone does not undo a clip
                    and (not stem or made.get("stem_hash") == stem))
            if fits and not row["first"]:
                state, prev = out[before]
                fits = state in USABLE and made.get("prev") == identity(prev)
            state = HARD if not fits else (
                DONE if made.get("look") == look_key(plan, shot, base)
                else LOOK)
        out[row["id"]] = (state, made)
        before = row["id"]
    return out


def status(plan, progress):
    """{shot id: "missing" | "hard" | "look" | "done"}."""
    if not plan.get("shots"):
        return {}
    return {k: v[0] for k, v in current(plan, progress).items()}


def recut(old, new, progress):
    """How many shots with a usable clip in the plan `old` have none for their
    place in the plan `new`, because they are gone or were cut elsewhere."""
    from . import mv_shots
    rows = mv_shots.layout(new)
    if rows == mv_shots.layout(old) and _holds(old) == _holds(new):
        return 0
    made = {k: m for k, (state, m) in current(old, progress).items()
            if state in USABLE}
    hold, drop = _holds(new)
    kept, before = set(), None
    for row in rows:
        if row["id"] in made and _covers(row, made[row["id"]], hold, drop) \
                and (row["first"] or before in kept):
            kept.add(row["id"])
        before = row["id"]
    return len(set(made) - kept)


def _record_picks(plan_id, progress, now):
    """Writes down the takes in use that were picked since the last job, and
    forgets a failed render of a shot that is finished all the same, because
    what was changed for it was put back."""
    from . import mv_project
    saved = progress.setdefault("shots", {})
    for shot_id, (_, made) in now.items():
        if made is not None and saved.get(shot_id) != made:
            mv_project.save_made(plan_id, shot_id, made)
            saved[shot_id] = made
    done = [k for k in progress.get("failed") or ()
            if k in now and now[k][0] == DONE]
    if done:
        mv_project.clear_failed(plan_id, "render", done)


# ---------------------------------------------------------------------------
# deleting: only inside the project's own output folder
# ---------------------------------------------------------------------------

def project_dir(plan_id):
    """output/Nexus/MusicVideo/<id>, for a real project id only."""
    from . import mv_project
    return os.path.join(view.output_dir(), reg.ROOT, ROOT,
                        mv_project.check_id(plan_id))


def _inside(path, base):
    """Whether path, with every link followed, lies below base."""
    real = os.path.normcase(os.path.realpath(path))
    root = os.path.normcase(os.path.realpath(base))
    return real.startswith(root + os.sep)


def _own_chain(plan_id, chain):
    """The project's folder, when chain is one of its runs; else an error."""
    if chain != view._clean(chain) \
            or not chain.startswith("%s/%s/" % (ROOT, plan_id)):
        raise ValueError("[Music Video] %s is not one of this project's "
                         "folders." % chain)
    return project_dir(plan_id)


def _numbers(chain):
    """The clip numbers that have any file in a run's folder."""
    folder = os.path.dirname(_slot(chain, 1))
    video = view.chain_video_dir(chain)
    found = set()
    for place in (folder, video, os.path.join(video, view.TAKES_SUB),
                  os.path.join(folder, reg.UPSCALE_SUB)):
        try:
            names = os.listdir(place)
        except OSError:
            continue
        found.update(int(m.group(1)) for m in map(_PART.match, names) if m)
    return found


def _remove_number(plan_id, chain, clip):
    """Takes one clip number out of a run: its slot, video, takes and
    upscale. Called under view._LOCK."""
    base = _own_chain(plan_id, chain)
    clip = int(clip)
    folder, video = os.path.dirname(_slot(chain, clip)), view.clip_video(
        chain, clip)
    try:
        slots = [os.path.join(folder, n) for n in os.listdir(folder)
                 if n.endswith("_%05d.safetensors" % clip)]
    except OSError:
        slots = []
    for path in slots + [video, view.join_path(video), view.end_path(video)]:
        if os.path.isfile(path) and _inside(path, base):
            view._remove(path)
    for path in (view.takes_dir(chain, clip), view.upscale_dir(chain, clip)):
        if os.path.isdir(path) and _inside(path, base):
            shutil.rmtree(path)


def tidy(plan_id, row, rows):
    """After a clip is finished and recorded: takes at its number that are
    another shot's go, and so do the clips past the end of its run. A file
    that is being played stays until the next time."""
    chain, clip = row["chain"], row["clip"]
    base = _own_chain(plan_id, chain)
    length = sum(1 for r in rows if r["chain"] == chain)
    with view._LOCK:
        if _inside(view.takes_dir(chain, clip), base):
            idx, _ = _picked(chain, clip)
            for entry in idx["takes"]:
                owner = _note(entry)[0]
                if owner is None or owner == row["id"] \
                        or entry["take"] == idx["picked"]:
                    continue
                try:
                    view.delete_take(chain, clip, entry["take"])
                except (OSError, ValueError) as e:
                    log.warning("[Music Video] an old take stays for now: %s",
                                e)
        for k in sorted(_numbers(chain), reverse=True):
            if k <= length:
                break
            try:
                _remove_number(plan_id, chain, k)
            except OSError as e:
                log.warning("[Music Video] an old clip stays for now: %s", e)


# ---------------------------------------------------------------------------
# before a job
# ---------------------------------------------------------------------------

def check_song(plan):
    """The song as (sound, rate), after checking that it is the very file the
    shot list was made for."""
    from . import mv_project
    from .nexus_refs import input_path
    song = plan.get("song") or {}
    path = input_path(song.get("name"))
    if not path:
        raise FileNotFoundError("[Music Video] The song is not in the input "
                                "folder any more: %s" % song.get("name"))
    if song.get("hash") and mv_project.file_hash(path) != song["hash"]:
        raise ValueError("[Music Video] %s is not the file this shot list was "
                         "made for any more. Put the old file back, or start "
                         "a new project with this one." % song["name"])
    wave, rate = tracks.decode(song["name"])
    if song.get("samples") and song.get("rate") and (
            wave.shape[1], rate) != (int(song["samples"]), int(song["rate"])):
        raise ValueError("[Music Video] %s reads as %d samples at %d Hz here, "
                         "and as %d at %d Hz when the shot list was made. "
                         "Analyse the song again."
                         % (song["name"], wave.shape[1], rate,
                            song["samples"], song["rate"]))
    return wave, rate


def _check_sound(plan, shots):
    """The song, and the vocals file when a shot hears it: the same number of
    samples, so the lips are made for the place the viewer hears."""
    wave, rate = check_song(plan)
    stem = plan.get("stem") or {}
    if stem.get("source") in ("separated", "file") \
            and not stem.get("samples") and any(
                s.get("sound") == "vocals" or (s.get("sound") or "auto")
                == "auto" and s.get("sings") and s.get("show_singer")
                for s in shots):
        raise ValueError("[Music Video] The way the voice is found was "
                         "changed. Press Analyse again first.")
    if not any(hears(plan, s) == "vocals" for s in shots):
        return
    from .nexus_refs import input_path
    name = _stem(plan)
    if not input_path(name):
        raise FileNotFoundError("[Music Video] The vocals file is not in the "
                                "input folder any more: %s. Analyse the song "
                                "again." % name)
    stem, stem_rate = tracks.decode(name)
    if (stem.shape[1], stem_rate) != (wave.shape[1], rate):
        raise ValueError(
            "[Music Video] The vocals file (%d samples at %d Hz) does not "
            "match the song (%d at %d Hz) sample for sample, so the lips "
            "would be out of time. Analyse the song again."
            % (stem.shape[1], stem_rate, wave.shape[1], rate))


def _check_shots(plan, rows, todo):
    """What each shot needs, checked before anything loads, so a song does
    not stop halfway over a missing picture."""
    from . import nexus_models as models
    from . import nexus_pipeline as pipe
    from .nexus_refs import input_path
    shots = {s["id"]: s for s in plan["shots"]}
    empty = [r["id"] for r in todo
             if not str(shots[r["id"]].get("prompt") or "").strip()]
    if empty:
        raise ValueError("[Music Video] %s: no prompt yet. Write the prompts "
                         "first." % labels(rows, empty))
    for r in todo:
        for name in _refs(plan, shots[r["id"]]):
            if not input_path(name):
                raise FileNotFoundError(
                    "[Music Video] %s needs the picture %s, which is not in "
                    "the input folder any more." % (label(rows, r["id"]), name))
    _check_sound(plan, [shots[r["id"]] for r in todo])
    st = state_for(plan, todo[0], shots[todo[0]["id"]], rows)
    pipe.check_sigmas(pipe.settings(st))
    models.preflight(models.adapt(st), need_audio_vae=True)


def _named(rows, shots):
    """The shot ids in a job's own list, checked against the shot list."""
    if not isinstance(shots, (list, tuple)):
        raise ValueError("[Music Video] Unknown choice of shots.")
    ids = {str(s) for s in shots}
    gone = ids - {r["id"] for r in rows}
    if gone or not ids:
        raise ValueError("[Music Video] That shot is not in the list any "
                         "more. Reload the shot list." if gone else
                         "[Music Video] No shot was picked.")
    return ids


def pick_rows(rows, now, shots):
    """The rows a job makes, in order. A continuation of a shot that is made
    again has to be made again too, for "all" and "changed"."""
    if shots in ("all", "changed"):
        want = (MISSING, HARD, LOOK) if shots == "changed" else (MISSING, HARD)
        todo, again = [], False
        for r in rows:
            again = now[r["id"]][0] in want or (again and not r["first"])
            if again:
                todo.append(r)
        return todo
    ids = _named(rows, shots)
    before = None
    for r in rows:
        if r["id"] in ids and not r["first"] and before not in ids \
                and now[before][0] not in USABLE:
            raise ValueError("[Music Video] %s carries on from %s, which has "
                             "to be made first." % (label(rows, r["id"]),
                                                    label(rows, before)))
        before = r["id"]
    return [r for r in rows if r["id"] in ids]


def _stop_check():
    """Raises when the user pressed Stop."""
    try:
        import comfy.model_management as mm
        stop = mm.throw_exception_if_processing_interrupted
    except (ImportError, AttributeError):
        return
    stop()


def _interrupted():
    try:
        import comfy.model_management as mm
        return mm.InterruptProcessingException
    except (ImportError, AttributeError):
        return ()


def _clean_up():
    """What ComfyUI does between two prompts: a song is one prompt, so
    without it every shot would leave a little behind."""
    from . import vram
    vram.between_steps("the next shot")
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except (ImportError, AttributeError):
        pass


def _aside(what, work, *args):
    """Bookkeeping that must not hide the job's own result or error."""
    try:
        return work(*args)
    except Exception:
        log.warning("[Music Video] could not %s", what, exc_info=True)


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

def _check_place(plan, row, rows):
    """Before sampling: nexus_song will put this clip where the shot list
    says, from the real lengths of the clips before it."""
    hold, drop = _holds(plan)
    if row["first"]:
        return
    at = _run_start(plan, row, rows) + tracks.offset(
        tracks.report(row["chain"]), row["clip"], hold, drop)
    if at != row["at"]:
        raise ValueError(
            "[Music Video] %s would start %d frames away from its place in "
            "the song: the clip before it is not as long as the shot list "
            "says. Render the shot before it again."
            % (label(rows, row["id"]), at - row["at"]))


def _made(plan, row, rows, keys, result, prev):
    """The finished clip's note, after checking the clip on disk against the
    shot list. keys: its fingerprints, taken before it was made."""
    hold, drop = _holds(plan)
    head = 0 if row["first"] else hold
    got = next((r for r in tracks.report(row["chain"])
                if r["clip"] == row["clip"]), None)
    _, entry = _picked(row["chain"], row["clip"])
    if entry is None or entry["take"] != result["take"]:
        # another take was picked in the moment since; this one is still there
        entry = next((t for t in view._index(view.takes_dir(
            row["chain"], row["clip"]))["takes"]
            if t["take"] == result["take"]), None)
    if got is None or entry is None:
        raise RuntimeError("[Music Video] %s was made, but its files cannot "
                           "be read back." % label(rows, row["id"]))
    at = entry.get("song_at")
    if at is None or abs(at - row["at"] / reg.FPS) > tracks.SAME_PLACE \
            or entry.get("song") != plan["song"]["name"] \
            or got["frames"] != row["sampled"] or got["hold"] != head \
            or got["drop"] != drop:
        raise RuntimeError(
            "[Music Video] %s came out in the wrong place: %s frames at "
            "%ss with %d held, wanted %d at %.3fs with %d. It is not used."
            % (label(rows, row["id"]), got["frames"], at, got["hold"],
               row["sampled"], row["at"] / reg.FPS, head))
    return {
        "chain": row["chain"], "clip": row["clip"], "take": result["take"],
        "take_made": entry["made"], "at": row["at"], "head": row["head"],
        "sampled": row["sampled"], "hold": hold, "geiru": bool(drop),
        "prev": prev,
        "frames_size": [int(entry["width"]), int(entry["height"])],
        "frames": int(entry["frames"]), "last": bool(entry.get("song_last")),
        "at_time": entry["made"], **keys}


def _sign(row, made):
    """Puts the note into the take's own entry in takes.json."""
    folder = view.takes_dir(row["chain"], row["clip"])
    with view._LOCK:
        idx = view._index(folder, writing=True)
        for entry in idx["takes"]:
            if entry["take"] == made["take"]:
                entry[NOTE] = json.dumps({"shot": row["id"], "made": made})
        view._write_json(os.path.join(folder, view.INDEX), idx)


def _prev_identity(row):
    """Which take the clip before this one is using, from takes.json; None
    when that cannot be read."""
    _, entry = _picked(row["chain"], row["clip"] - 1)
    return {"take": entry["take"], "take_made": entry.get("made")} \
        if entry else None


def _before(plan_id, plan, progress, rows, row):
    """What has to hold before a shot is made, and what is written down about
    it then: (the take it carries on from or None, that take as takes.json
    has it, its fingerprints)."""
    shot = _shot_of(plan, row)
    _own_chain(plan_id, row["chain"])
    prev = seen = None
    if not row["first"]:
        before = rows[rows.index(row) - 1]["id"]
        state, was = current(plan, progress, rows)[before]
        if state not in USABLE:
            raise ValueError("[Music Video] %s carries on from %s, which is "
                             "not finished any more."
                             % (label(rows, row["id"]), label(rows, before)))
        prev = identity(was)
        seen = _prev_identity(row)
    _check_place(plan, row, rows)
    keys = {"hard": hard_key(plan, shot), "look": look_key(plan, shot),
            "stem_hash": _stem_hash(plan, shot)}
    return prev, seen, keys


def _after(plan_id, plan, progress, rows, row, result, before, model=None):
    """Records the finished clip. before: _before's answer. model: [name,
    size] of the video model when it was a worker's own, not the project's."""
    from . import mv_project
    prev, seen, keys = before
    if prev is not None and _prev_identity(row) != seen:
        # the clip before was changed while this one was made: nobody can
        # say which one it carried on from, so it counts as out of date
        prev = None
    if model:
        keys = dict(keys, model=model)
    made = _made(plan, row, rows, keys, result, prev)
    _aside("note the shot in takes.json", _sign, row, made)
    mv_project.save_made(plan_id, row["id"], made)
    progress.setdefault("shots", {})[row["id"]] = made
    _aside("clear out old clips", _tidy_after, plan_id, plan, row, rows)


def _shot_of(plan, row):
    return next(s for s in plan["shots"] if s["id"] == row["id"])


def _tidy_after(plan_id, plan, row, rows):
    """tidy, unless the shot list was changed while the job ran: then what is
    left over is for the next job to say."""
    from . import mv_project
    # a save waits, so the list cannot change under what is being deleted
    with mv_project.LOCK:
        if mv_project.load(plan_id).get("revision") == plan.get("revision"):
            tidy(plan_id, row, rows)


def _new_seed(plan_id, plan, shot_id):
    """The same seed would give the clip that was just given up."""
    from . import mv_project
    seed = random.randrange(1, 2 ** 31)
    shot = next(s for s in plan["shots"] if s["id"] == shot_id)
    was, shot["seed"] = shot.get("seed"), seed
    saved = mv_project.reseed(plan_id, shot_id, was, seed)
    if saved is not None and saved["revision"] == plan["revision"] + 1:
        plan["revision"] = saved["revision"]    # nobody else changed it


def _blocked(plan, progress, rows, row):
    """Whether the shot this one carries on from has no clip to go on from."""
    if row["first"]:
        return False
    before = rows[rows.index(row) - 1]["id"]
    return current(plan, progress, rows)[before][0] not in USABLE


class _Job:
    """What mv_farm.Farm needs to know about the shots it hands out. here()
    makes a shot on this PC; pack() and store() are the two ends of making it
    on another: what is sent, and putting what came back in its place. lock
    is the farm's: it guards the plan and the progress, which every GPU's
    thread changes."""

    def __init__(self, plan_id, plan, rows, progress, todo, graph,
                 unique_id=None):
        self.plan_id, self.plan, self.rows = plan_id, plan, rows
        self.progress, self.todo = progress, todo
        self.graph, self.unique_id = graph, unique_id

    def label(self, row):
        return label(self.rows, row["id"])

    def state(self, row):
        return state_for(self.plan, row, _shot_of(self.plan, row), self.rows)

    def where(self, row):
        """Where a shot can be made: mv_farm.ANY, HERE (only on this PC), or
        DONE when there is nothing to do."""
        from . import mv_farm
        return mv_farm.ANY

    def blocked(self, row):
        return False

    def alone(self):
        """Why this PC has to make every shot itself, or ""."""
        return ""

    def needs(self):
        """A state with everything a GPU has to have for this job."""
        return self.state(self.todo[0])

    def model_before(self, row):
        """[name, size] of the video model that made what this shot carries
        on from, when it was a worker's own one; else None."""
        raise NotImplementedError

    def _row_before(self, row):
        return self.rows[self.rows.index(row) - 1]


class _Render(_Job):
    kind = "render"

    def alone(self):
        from . import nexus_pipeline as pipe
        pipe.no_plugin_node(self.graph)     # a worker does not see the graph
        return ""

    def blocked(self, row):
        return _blocked(self.plan, self.progress, self.rows, row)

    def model_before(self, row):
        before = self._row_before(row)
        made = in_use(before, self.progress["shots"].get(before["id"]),
                      self.plan["song"]["name"])
        return (made or {}).get("model")

    def again(self, row):
        """The shot was given up: the next try needs another seed."""
        _new_seed(self.plan_id, self.plan, row["id"])

    def here(self, row, tell, lock, tag):
        from . import mv_preview
        from . import nexus_pipeline as pipe
        pid, shot = self.plan_id, row["id"]
        with lock:
            before = _before(pid, self.plan, self.progress, self.rows, row)
            st = self.state(row)

        def told(**fields):
            if fields.get("stage") == "decode" \
                    and fields.get("state") == "done":
                # nothing more is sent before saving
                mv_preview.seal(pid, shot)
            mv_preview.check(pid, shot)
            tell(**fields)
        result = pipe.make_clip(
            st, self.graph, told, watch=lambda model: mv_preview.watch(
                model, pid, shot, tag, row["sampled"]))
        with lock:
            _after(pid, self.plan, self.progress, self.rows, row, result,
                   before)
        return result

    def pack(self, row, lock, folder):
        """The clips before this one are linked aside while nobody can change
        them, together with the note of which take the last one is."""
        from . import mv_farm
        parcel = mv_farm.Parcel("render", row, folder)
        with lock, view._LOCK:
            parcel.before = _before(self.plan_id, self.plan, self.progress,
                                    self.rows, row)
            st = self.state(row)
            for k in range(1, row["clip"]):
                parcel.keep("slot", _slot(row["chain"], k), n=k)
        parcel.set_state(st)
        parcel.add_song(self.plan["song"]["name"], self.plan["song"])
        if st["song_sync"] and st["song_sync"] == _stem(self.plan):
            parcel.add("vocals", st["song_sync"])
        for item in st["ref_images"]:
            parcel.add("ref", item["name"])
        return parcel

    def store(self, row, parcel, files, result, gpu):
        """Called with the farm's lock held. files: the checked files, in the
        parcel's own folder."""
        from . import mv_preview
        from . import mv_farm
        hold, drop = _holds(self.plan)
        latent, video = files["latent.safetensors"], files["video.mp4"]
        got = (tracks.frames_of(plan_of.latent_video_steps(latent)),
               plan_of.latent_pin(latent) or 0,
               plan_of.latent_drop(latent) or 0)
        want = (row["sampled"], 0 if row["first"] else hold,
                # the drop is a join's, so a first clip may say either
                got[2] if row["first"] and got[2] == 0 else drop)
        result = result if isinstance(result, dict) else {}
        meta = mv_farm.plain(result.get("entry"), mv_farm.TAKE)
        if got != want or abs(meta.get("song_at", -1.0)
                              - row["at"] / reg.FPS) > tracks.SAME_PLACE:
            raise RuntimeError(
                "the clip came back for the wrong place: %d frames with %d "
                "held and %d dropped, wanted %d with %d and %d."
                % (got + want))
        # publish_take looks for the join sound beside the video
        if "join.npy" in files:
            os.replace(files["join.npy"], view.join_path(video))
        meta["song"] = self.plan["song"]["name"]
        mv_preview.seal(self.plan_id, row["id"])
        take = view.publish_take(row["chain"], row["clip"], latent, video,
                                 meta)
        path = os.path.join(view.takes_dir(row["chain"], row["clip"]),
                            "take_%03d.mp4" % take)
        sub, name = view.where(path)
        out = dict(mv_farm.plain(result.get("clip"), mv_farm.CLIP),
                   clip=row["clip"], chain=row["chain"], filename=name,
                   subfolder=sub, type="output", take=take,
                   latent=os.path.basename(_slot(row["chain"], row["clip"])),
                   size_bytes=os.path.getsize(path))
        _after(self.plan_id, self.plan, self.progress, self.rows, row, out,
               parcel.before, parcel.model)
        return out


def render(plan_id, shots="all", revision=None, graph=None, send=_quiet,
           ctx=None):
    """Make the shots' low-res clips. shots: "all" (what is missing or no
    longer fits), "changed" (also what only looks different), or a list of
    shot ids. The shot list is read once, at the start, and has to be the one
    the user pressed the button on. Every finished clip is recorded before
    the one that carries on from it starts, so a stopped or failed job goes
    on where it was. A shot that fails is left out, with what carries on from
    it, and named in the answer. The panel can drop a shot being made: it is
    made again with another seed, or left out until the next job. mv_farm
    shares the shots between the GPUs there are."""
    from . import mv_farm
    from . import mv_project
    plan = copy.deepcopy(mv_project.load(plan_id))
    if revision is None or plan.get("revision") != revision:
        raise ValueError("[Music Video] The project was changed after this "
                         "was queued. Check the shot list and press the "
                         "button again.")
    if shots in ("all", "changed") and plan.get("approved") != revision:
        raise ValueError("[Music Video] The shot list is not approved. Look "
                         "it over and approve it first.")
    rows = rows_of(plan)
    progress = mv_project.load_progress(plan_id)
    now = current(plan, progress, rows)
    todo = pick_rows(rows, now, shots)
    _record_picks(plan_id, progress, now)
    mv_project.set_error(plan_id, None)
    if not todo:
        send(stage="render", state="done", note="Every shot is finished.",
             fraction=1.0, n=0, of=0)
        return {"kind": "render", "made": [], "of": 0}
    _check_shots(plan, rows, todo)
    out = mv_farm.run(_Render(plan_id, plan, rows, progress, todo, graph),
                      ctx, send)
    notes = [] if not out["skipped"] else [
        "%s skipped. Press Render to make what is still missing; a shot you "
        "gave up gets a new seed." % labels(rows, out["skipped"])]
    notes += _trouble(rows, out, ", or with the button on the shot")
    return dict(out, kind="render", of=len(todo),
                notes=notes + out["notes"])


# ---------------------------------------------------------------------------
# upscale
# ---------------------------------------------------------------------------

def _pick_upscales(rows, now, shots):
    """The rows an upscale job does, in order: every finished shot, or the
    shots in a list. A shot is refined onto the upscale of the one it carries
    on from, so that one has to be there or in the list too."""
    if shots == "all":
        return [r for r in rows if now[r["id"]][0] in USABLE]
    from . import mv_movie
    ids, before = _named(rows, shots), None
    for r in rows:
        if r["id"] in ids:
            if now[r["id"]][0] not in USABLE:
                raise ValueError("[Music Video] %s is not finished. Render "
                                 "it first." % label(rows, r["id"]))
            if not r["first"] and before["id"] not in ids and \
                    mv_movie.upscaled(before, now[before["id"]][1]) is None:
                raise ValueError(
                    "[Music Video] %s carries on from %s, which has to be "
                    "upscaled first." % (label(rows, r["id"]),
                                         label(rows, before["id"])))
        before = r
    return [r for r in rows if r["id"] in ids]


class _Upscale(_Job):
    """Chain Upscale itself knows best whether a clip is current, but it has
    to load the models to find out. So a clip that was upscaled gets two
    notes of our own in its manifest: mv_key, everything it was made with,
    and mv_latent_key, the same without what only changes the video. mv_gpu
    names the PC when it was another one, and mv_model is the video model it
    was refined with when that was the other PC's own. Neither key knows of
    it: they are about the project's settings."""
    kind = "upscale"

    # ---- what is there ----
    def _paths(self, row):
        root = os.path.join(view.output_dir(),
                            *reg.upscale_rel(row["chain"]).split("/"))
        return root, os.path.join(plan_of.clip_dir(root, row["clip"]),
                                  "manifest.json")

    def _stamps(self, row, root):
        """(the source clip's, the upscale's before it) as Chain Upscale
        records them."""
        return (plan_of.stamp(_slot(row["chain"], row["clip"])),
                None if row["clip"] == 1 else plan_of.stamp(
                    plan_of.clip_latent(root, row["clip"] - 1)))

    def _kept(self, row):
        """The manifest of an upscale that still belongs to the clip, to the
        one before it and to the chain's noise, else None."""
        root, path = self._paths(row)
        m = plan_of.read_json(path)
        seed = plan_of.read_json(os.path.join(root, "chain.json")).get("seed")
        if m.get("latent_done") and os.path.isfile(
                plan_of.clip_latent(root, row["clip"])) \
                and (m.get("source"), m.get("previous")) \
                == self._stamps(row, root) \
                and (m.get("settings") or {}).get("seed") == seed:
            return m
        return None

    def loras(self, row):
        """[(name, strength)] the refine uses: those the clip recorded, else
        the project's."""
        from . import clip_record
        from . import nexus_models as models
        try:
            labels = plan_of.latent_labels(_slot(row["chain"], row["clip"]))
        except (OSError, ValueError):
            labels = {}
        found = clip_record.read_record(labels)[1]
        if found is None:
            found = [{"name": l["name"], "strength": l["strength_model"]}
                     for l in models.adapt(self.plan["settings"])["loras"]]
        return [(l["name"], float(l["strength"])) for l in found]

    def _keys(self, row):
        """(mv_latent_key, mv_key, the mp4_key Chain Upscale would write
        here) with today's settings. Model files count by name and size, so
        they mean the same on every PC."""
        from . import frame_smooth
        from . import nexus_models as models
        from . import nexus_pipeline as pipe
        from . import upscale_pass as up
        st = self.state(row)
        s, u, cfg = pipe.settings(st), pipe.upscale_settings(st), \
            models.adapt(st)
        scale = plan_of.parse_scale(u["scale"], u["custom_scale"])
        hold, drop = _holds(self.plan)
        latent = [up.HEAD_METHOD, plan_of.scale_key(scale), hold, drop]
        if scale != plan_of.SAME_SIZE:
            latent.append(_weight(u["upscale_model"],
                                  lambda n: up.folder_paths.get_full_path(
                                      "latent_upscale_models", n)))
        if u["refine"]:
            latent += [u["start_noise"], u["upscale_steps"],
                       u["token_budget"], cfg["source"],
                       models.every_pass(cfg["patches"]),
                       s["dense_after"],
                       _weight(cfg["model"], models._model_path),
                       [[_weight(n.replace("\\", "/"), models._lora_path), v]
                        for n, v in self.loras(row)]]
        if u["reference"]:
            # only in this mode, so upscales from before the choice stay done
            latent.append("reference")
        latent = _hash("upscale", latent)
        smooth = u["smooth_model"] or frame_smooth.model_list()[0]
        video = {"codec": u["codec"], "encode": up.encode_label(
            u["codec"], u["crf"], u["encoder_speed"], str(tracks.KBPS),
            pipe.gpu_encode(u["codec"])), "sound": "chain audio"}
        if drop:
            video["geiru_drop_last"] = drop
        video.update(up.rate_fields(u["frame_rate"], smooth))
        video.update(up.sharpen_field(u["sharpen"]))
        song = tracks.sound_label(self._report(row))
        if song:
            video["song"] = song
        return latent, _hash("video", latent, video, _weight(
            cfg["vae"], models._vae_path)), video

    def _report(self, row):
        return next((r for r in tracks.report(row["chain"])
                     if r["clip"] == row["clip"]), None)

    # ---- the farm's questions ----
    def model_before(self, row):
        return plan_of.read_json(
            self._paths(self._row_before(row))[1]).get("mv_model")

    def alone(self):
        """Another pack's node that guards the upscale works on this PC's
        own graph."""
        from . import nexus_pipeline as pipe
        from . import upscale_pass as up
        pipe.no_plugin_node(self.graph)
        for _, node in up._guard_nodes(self.graph, self.unique_id):
            if up._guard_class(node.get("class_type")):
                return ("Every shot was upscaled on this PC, because the "
                        "workflow has %s in it."
                        % up._guard_name(node["class_type"]))
        return ""

    def needs(self):
        st = self.state(self.todo[0])
        known = [{"name": n, "strength_model": 1.0}
                 for r in self.todo for n, _ in self.loras(r)]
        st["loras"] = list(st.get("loras") or []) + [
            l for k, l in enumerate(known) if l not in known[:k]]
        return st

    def where(self, row):
        """An upscale that still fits is not sent anywhere: it is left alone
        when nothing changed at all, and otherwise this PC, which can use the
        saved latent again, only makes its video. One from before there were
        notes is for Chain Upscale to judge, here."""
        from . import mv_farm
        from . import mv_movie
        from . import upscale_pass as up
        m = self._kept(row)
        if m is None:
            return mv_farm.ANY
        if "mv_latent_key" not in m:
            return mv_farm.HERE
        latent, key, video = self._keys(row)
        if m["mv_latent_key"] != latent:
            return mv_farm.ANY
        s, joined = m.get("settings") or {}, row["clip"] > 1
        if mv_movie.upscaled(row, self.progress["shots"][row["id"]]) \
                and m.get("mv_key") == key and m.get("mp4_key") == video \
                and (not joined or m.get("decode") in up.DECODE_OK) \
                and (not joined or not s.get("refine")
                     or s.get("head") == up.HEAD_METHOD):
            return mv_farm.DONE
        return mv_farm.HERE

    def _vouch(self, row):
        """Whether the saved latent is one another PC made with today's
        settings: Chain Upscale here cannot tell, since the model's
        fingerprint can differ from PC to PC."""
        m = self._kept(row) or {}
        return bool(m.get("mv_gpu")) \
            and m.get("mv_latent_key") == self._keys(row)[0]

    def _note_keys(self, row):
        path = self._paths(row)[1]
        if "settings" not in plan_of.read_json(path):
            return
        latent, key, _ = self._keys(row)
        from . import upscale_pass as up
        with up._SOURCE_LOCK:
            m = plan_of.read_json(path)
            # only when they differ: the file's time says that the upscale
            # was made again (mv_movie.upscales)
            if m.get("mp4_done") and (m.get("mv_latent_key"),
                                      m.get("mv_key")) != (latent, key):
                plan_of.write_json(path, dict(m, mv_latent_key=latent,
                                              mv_key=key))

    # ---- here ----
    def here(self, row, tell, lock, tag):
        from . import nexus_pipeline as pipe
        _own_chain(self.plan_id, row["chain"])
        more = {"reuse_latent": True} if self._vouch(row) else {}
        result = pipe.run_upscale(
            self.state(row), graph=self.graph, unique_id=self.unique_id,
            clip=row["clip"], send=tell, **more)
        _aside("note the upscale's settings", self._note_keys, row)
        return result

    # ---- on another PC ----
    def pack(self, row, lock, folder):
        from . import mv_farm
        from . import upscale_pass as up
        chain, clip = row["chain"], row["clip"]
        _own_chain(self.plan_id, chain)
        parcel = mv_farm.Parcel("upscale", row, folder)
        # every clip of a chain is refined with noise from one seed
        low, root = up._chain_paths(reg.chain_rel(chain),
                                    reg.upscale_rel(chain))
        seed = int(up._chain_record(root, low)[1]["seed"])
        with lock, up._SOURCE_LOCK, view._LOCK:
            for k in range(1, clip + 1):
                parcel.keep("slot", _slot(chain, k), n=k)
            if clip > 1:
                parcel.keep("prev_latent", plan_of.clip_latent(root, clip - 1))
            parcel.stamps = self._stamps(row, root)
            parcel.there = plan_of.stamp(self._paths(row)[1])
            entry = _picked(chain, clip)[1] or {}
        parcel.set_state(self.state(row))
        parcel.seed = parcel.job["seed"] = seed
        if entry.get("song"):
            parcel.add_song(entry["song"], self.plan["song"])
            parcel.job["take"] = {k: entry.get(k) for k in (
                "song_at", "song_end", "song_last")}
        return parcel

    def store(self, row, parcel, files, result, gpu):
        """Called with the farm's lock held. The stamps of a clip's files
        differ from PC to PC, so the manifest gets the ones of this PC's
        files, but only if those are still the files that were sent, and
        nobody else upscaled the clip meanwhile."""
        from . import mv_farm
        from . import upscale_pass as up
        clip = row["clip"]
        m = plan_of.read_json(files["manifest.json"])
        video = next(v for k, v in files.items() if k.startswith("video."))
        s = m.get("settings") if isinstance(m.get("settings"), dict) else {}
        latent_key, key, want = self._keys(row)

        def plain(made):
            """Without what is named after the PC: which copy of the song it
            was, and whether the graphics card made the video."""
            made = dict(made) if isinstance(made, dict) else {}
            made["song"] = bool(made.get("song"))
            made["encode"] = str(made.get("encode")).rsplit(", ", 1)[0]
            made["smooth_model"] = str(made.get("smooth_model")).replace(
                "\\", "/")
            return made
        joined = clip > 1
        ext = os.path.splitext(video)[1]
        if not (m.get("latent_done") and m.get("mp4_done")
                and s.get("seed") == parcel.seed
                and int(m.get("frames") or 0) == row["sampled"]
                and bool(m.get("blended")) == joined
                and m.get("decode") in up.DECODE_OK
                and plain(m.get("mp4_key")) == plain(want)
                and ext == "." + plan_of.CODECS[want["codec"]][1]):
            raise RuntimeError("the upscale came back with other settings "
                               "than asked for.")
        if s.get("upscale_model") and "upscale_stamp" in s:
            s["upscale_stamp"] = up._weight_stamp(
                "latent_upscale_models", s["upscale_model"])
        if s.get("lora_stamps"):
            s["lora_stamps"] = {n: up._weight_stamp("loras", n)
                                for n in s["lora_stamps"]}
        root, path = self._paths(row)
        folder = os.path.dirname(path)
        target = plan_of.clip_video(root, clip, ext[1:])
        with up._SOURCE_LOCK, view._LOCK:
            if self._stamps(row, root) != parcel.stamps \
                    or plan_of.stamp(path) != parcel.there:
                raise mv_farm.Changed()
            old = plan_of.clip_video(root, clip)
            # puts every file back when one cannot be replaced
            with view._TakeChange(folder) as change:
                change.protect(path)
                plan_of.write_json(path, {})
                change.install(files["latent.safetensors"],
                               plan_of.clip_latent(root, clip))
                change.install(video, target)
                if os.path.normcase(old) != os.path.normcase(target):
                    change.install(None, old)
                plan_of.write_json(path, dict({
                    "latent_done": True, "mp4_done": True, "settings": s,
                    "source": parcel.stamps[0], "previous": parcel.stamps[1],
                    "blended": joined, "mp4_key": want,
                    "frames": int(m["frames"]), "fps": m.get("fps"),
                    "file": os.path.basename(target),
                    "encoder": m.get("encoder"), "cut_at": m.get("cut_at"),
                    "keyframes": m.get("keyframes") or [],
                    "decode": m["decode"], "mv_latent_key": latent_key,
                    "mv_key": key, "mv_gpu": gpu},
                    **{"mv_model": parcel.model} if parcel.model else {}))
            # the pictures of the upscale that was replaced
            shutil.rmtree(os.path.join(folder, "frames"), ignore_errors=True)
        return {"kind": "upscale", "clip": clip, "chain": row["chain"],
                "path": os.path.basename(target),
                "total": mv_farm.plain(result, ("total",)).get("total")}


def upscale(plan_id, graph=None, unique_id=None, send=_quiet, ctx=None,
            shots="all", revision=None):
    """Upscale the finished shots, in order within each run. Chain Upscale
    itself skips what is already current. shots: "all", where shots that are
    not finished, and so the rest of their run, are left out and named in the
    answer; or a list of shot ids, so that two servers with a graphics card
    each can share the work. A list is part of a bigger job, so the project
    has to be the one that job was started with (revision). mv_farm shares
    the shots between the GPUs there are."""
    from . import mv_farm
    from . import mv_project
    plan = copy.deepcopy(mv_project.load(plan_id))
    if shots != "all" and plan.get("revision") != revision:
        raise ValueError("[Music Video] The project was changed after this "
                         "was queued. Start the upscale again.")
    rows = rows_of(plan)
    progress = mv_project.load_progress(plan_id)
    now = current(plan, progress, rows)
    todo = _pick_upscales(rows, now, shots)
    skipped = [r["id"] for r in rows if now[r["id"]][0] not in USABLE] \
        if shots == "all" else []
    if not todo:
        raise ValueError("[Music Video] No shot is finished yet, so there is "
                         "nothing to upscale.")
    _record_picks(plan_id, progress, now)
    mv_project.set_error(plan_id, None)
    out = mv_farm.run(_Upscale(plan_id, plan, rows, progress, todo, graph,
                               unique_id), ctx, send)
    notes = [] if not skipped else [
        "%s not upscaled: render first." % labels(rows, skipped)]
    notes += _trouble(rows, out)
    return dict(out, kind="upscale", of=len(todo), skipped=skipped,
                notes=notes + out["notes"])
