"""The live preview of the shot being rendered, and dropping that shot.

The picture is KJNodes' own Model Preview Override, called on the sampling
model when that pack is installed; its messages carry our tag, so only the
Music Video panel shows them. Without KJNodes a shot renders as before.

A shot is dropped by an exception of our own, raised between two sampling
steps. ComfyUI's interrupt stays what it was: Stop, for the whole job.

torch and comfy are only imported inside functions.
"""

import logging
import threading
import types

from . import nexus_bridge as bridge

log = logging.getLogger("h3_motion_context")

NODE = "ModelPreviewOverrideKJ"
DECODER = "taeh3"           # small H3 decoders in models/vae_approx
SIDE = 640                  # longest side of the preview, in pixels
SKIP, AGAIN = "skip", "again"

_LOCK = threading.Lock()
# (project id, shot id) -> {"attempt", "how", "steps"}. Several GPUs can make
# shots of one project at the same time. On a worker the key is
# (mv_worker.PROJECT, job id).
_LIVE = {}


class Dropped(BaseException):
    """The user gave this shot up. A BaseException, as ComfyUI's own is, so
    nothing on the way out takes it for a failure to recover from."""


# ---------------------------------------------------------------------------
# dropping the shot being made
# ---------------------------------------------------------------------------

def begin(pid, shot, attempt):
    with _LOCK:
        _LIVE[pid, shot] = {"attempt": attempt, "how": None, "steps": 0}


def end(pid, shot):
    with _LOCK:
        _LIVE.pop((pid, shot), None)


def ask(pid, shot, attempt, how):
    """From the panel. It names the very attempt it saw, so a late or double
    click never costs the next one."""
    if how not in (SKIP, AGAIN):
        raise ValueError("Unknown choice for this shot.")
    with _LOCK:
        # the panel's own words come in here, so not every one is a key
        live = _LIVE.get((pid, shot)) if isinstance(shot, str) else None
        if live is None or live["attempt"] is None \
                or live["attempt"] != attempt:
            raise ValueError("That shot is not being rendered any more.")
        live["how"] = live["how"] or how


def asked(pid, shot):
    with _LOCK:
        return (_LIVE.get((pid, shot)) or {}).get("how")


def check(pid, shot):
    if asked(pid, shot):
        raise Dropped()


def steps(pid, shot):
    """Sampling steps done so far: a sign that the shot is moving."""
    with _LOCK:
        return (_LIVE.get((pid, shot)) or {}).get("steps", 0)


def _count(pid, shot):
    with _LOCK:
        if (pid, shot) in _LIVE:
            _LIVE[pid, shot]["steps"] += 1


def seal(pid, shot):
    """The clip is made and is about to be saved: the last look at the
    panel's choice. From here on a click is told it came too late."""
    with _LOCK:
        live = _LIVE.get((pid, shot))
        if live is None:
            return
        if live["how"]:
            raise Dropped()
        live["attempt"] = None


# ---------------------------------------------------------------------------
# the sampling model
# ---------------------------------------------------------------------------

def available():
    return bridge.has_node(NODE)


def _decoder():
    """The small H3 decoder's file name, or "none": then the preview is
    coarse, one dot for every 16 pixels."""
    try:
        import folder_paths
        names = [n for n in folder_paths.get_filename_list("vae_approx")
                 if n.replace("\\", "/").split("/")[-1].startswith(DECODER)]
    except Exception:
        return "none"
    return min(names, key=lambda n: (len(n), n)) if names else "none"


def _override(model, tag, frames):
    # The node reads its id from the class ComfyUI prepares for each run
    node = bridge.node_class(NODE)
    ours = type(node.__name__, (node,), {
        "hidden": types.SimpleNamespace(unique_id=tag, dynprompt=None)})
    # H3 codes 17 frames as 5 steps: at 7 a second they play in real time.
    # One less than all of them, or a video decoder returns every frame.
    steps = max(2, (int(frames) - 5) // 17 * 5 + 2)
    out = ours.execute(
        model=model, max_resolution=SIDE, jpeg_quality=80,
        suppress_default_preview=True, preview_frames=steps - 1,
        preview_fps=7, vae=None, tiny_vae=_decoder(), audio_vae=None)
    return out.args[0]


def watch(model, pid, shot, tag, frames):
    """model with the preview on it, and a look at the panel's choice after
    every step."""
    import comfy.patcher_extension as ext
    if available():
        try:
            model = _override(model, tag, frames)
        except Exception:
            log.warning("[Music Video] no live preview for this shot",
                        exc_info=True)

    def sampling(executor, noise, latent_image, sampler, sigmas, denoise_mask,
                 callback, *rest, **named):
        def step(*args):
            check(pid, shot)
            _count(pid, shot)
            if callback is not None:
                callback(*args)
        check(pid, shot)
        return executor(noise, latent_image, sampler, sigmas, denoise_mask,
                        step, *rest, **named)

    model = model.clone()
    model.add_wrapper_with_key(ext.WrappersMP.OUTER_SAMPLE, "h3_music_video",
                               sampling)
    return model
