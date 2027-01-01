"""H3 Music Video: the all-in-one node.

The panel (web/h3_music_video.js) keeps everything in a project on disk
(mv_project.py). The node's one text input only says which project the
panel is on and, while the panel queues a run, which job to do:

    analyse   vocals, lyrics, beats, then the shot list
    plan      the shot list again from the analysis
    write     new ideas and prompts for shots
    render    the low-res clips
    upscale   the upscaled clips
    movie     the whole song as one video
    download  one of the two audio models

Progress goes back to the panel as "h3mc-mv/status" events. The last event
of a job carries final: true. A run without a job (ComfyUI's own Run
button, or another panel's run) does nothing.

Everything from the other mv_*.py modules, torch and ComfyUI is imported
inside functions, so the node registers on any install.
"""

import json
import logging
import os
import random
import re

log = logging.getLogger("h3_motion_context")

NODE_ID = "MiniMaxH3MusicVideo"
UI_WIDGET = "music_video_ui"
EVENT = "h3mc-mv/status"

KINDS = ("analyse", "plan", "write", "render", "upscale", "movie", "download")
# jobs that need the graphics card to themselves: the LLM gives it back first
HEAVY = ("analyse", "plan", "write", "render", "upscale")
STEM_SUB = "h3_music_video"
# a vocals file this much longer or shorter than the song is the wrong file
STEM_SLACK = 0.5

IDLE_NOTE = ("Music Video does nothing with ComfyUI's Run button. Use the "
             "buttons inside the node.")


def parse_ui(raw):
    """(io_id, project id, job) from the panel's JSON, or a clear error.
    job is {} when this run has nothing to do."""
    try:
        data = json.loads(raw or "{}")
    except (TypeError, ValueError):
        raise ValueError("[Music Video] The panel sent settings that could "
                         "not be read. Re-add the node if this keeps "
                         "happening.")
    if not isinstance(data, dict):
        raise ValueError("[Music Video] The panel sent settings in the wrong "
                         "shape.")
    job = data.get("job") if isinstance(data.get("job"), dict) else {}
    project = str(job.get("project") or data.get("project") or "")
    return str(data.get("io_id") or ""), project, job


def send(io_id, payload):
    """Status to the panel that owns io_id. Silent without a server (tests,
    or ComfyUI run headless)."""
    if not io_id:
        return
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(EVENT, dict(payload, io_id=io_id))
    except Exception:
        pass


def _interrupted():
    """ComfyUI's cancel exception, or nothing to catch outside ComfyUI."""
    try:
        import comfy.model_management as mm
        return mm.InterruptProcessingException
    except (ImportError, AttributeError):
        return ()


def check():
    """Raises when the user pressed Stop."""
    try:
        import comfy.model_management as mm
        stop = mm.throw_exception_if_processing_interrupted
    except (ImportError, AttributeError):
        return
    stop()


def _prompt_id():
    try:
        from comfy_execution.utils import current_prompt_id
        return current_prompt_id.get()
    except (ImportError, LookupError):
        return None


def _device():
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except (ImportError, AttributeError):
        return "cpu"


def _free_models():
    """ComfyUI's models move out of the card's way before the audio models."""
    try:
        import comfy.model_management as mm
        from .vram import unload_main_card
        unload_main_card()      # the audio models use the main card
        mm.soft_empty_cache()
    except Exception:
        pass


def _quietly(what, work, *args):
    """Bookkeeping that must never hide the job's own result or error."""
    try:
        return work(*args)
    except Exception:
        log.warning("[Music Video] could not %s", what, exc_info=True)


def _within(report, low, high):
    """report for one part of a job: its 0 to 1 is low to high of the whole,
    so the bar never runs back."""
    def part(fraction=None, note=""):
        report(None if fraction is None else low + (high - low) * fraction,
               note)
    return part


def _set_error(project, pid, text):
    if text is None:
        value = None
    else:
        value = {"shot": None, "text": text[:2000]}
    _quietly("save the error", project.set_error, pid, value)


def _has_error(project, pid):
    got = _quietly("read the progress", project.load_progress, pid)
    return bool(isinstance(got, dict) and got.get("last_error"))


# ---------------------------------------------------------------------------
# the stem: the vocals on their own, sample for sample as long as the song
# ---------------------------------------------------------------------------

def fit(wave, samples):
    """wave (2, n) cut or padded with silence to exactly `samples`."""
    import numpy as np
    out = np.zeros((2, int(samples)), np.float32)
    n = min(int(samples), wave.shape[1])
    out[:, :n] = wave[:, :n]
    return out


def write_wav(path, wave, rate):
    """16-bit stereo WAV, written beside itself and moved into place."""
    import wave as wavfile
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = "%s.%d.part" % (path, os.getpid())
    pcm = (np.clip(wave.T, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wavfile.open(part, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(int(rate))
        f.writeframes(pcm.tobytes())
    os.replace(part, path)


def _input_file(name):
    import folder_paths
    return os.path.join(folder_paths.get_input_directory(), *name.split("/"))


def make_stem(plan, wave, rate, report):
    """(stem wave or None, the plan's new "stem"). None means the full mix is
    used. A vocals file made for this song before is used again and never
    overwritten."""
    from . import mv_project
    from . import nexus_song
    from .nexus_refs import input_path
    samples = wave.shape[1]
    stem = dict(plan.get("stem") or {})
    source = stem.get("source")
    if source == "none" and stem.get("chosen"):
        return None, {"name": "", "source": "none", "chosen": True,
                      "samples": samples, "rate": rate}
    song = plan["song"]
    digest = str(song.get("hash") or "")
    if not re.fullmatch("[0-9a-f]{64}", digest):
        # a shared project may say anything here, and it becomes a file name
        digest = mv_project.file_hash(input_path(song["name"]))
    digest = digest[:16]

    def made(name, kind):
        got, _ = nexus_song.decode(name)
        return fit(got, samples), {"name": name, "source": kind,
                                   "samples": samples, "rate": rate}

    if source == "file" and stem.get("name"):
        own = stem["name"]
        path = input_path(own)
        if not path:
            raise FileNotFoundError(
                "[Music Video] Your vocals file is not in the input folder "
                "any more: %s. Choose it again on the Song step." % own)
        if own.startswith(STEM_SUB + "/") and "_file_" in own:
            return made(own, "file")            # our own copy from last time
        report(0.1, "Reading your vocals file")
        got, got_rate = nexus_song.decode(own)
        length, want = got.shape[1] / float(got_rate), samples / float(rate)
        if abs(length - want) > STEM_SLACK:
            raise ValueError(
                "[Music Video] Your vocals file is %.1f s long and the song "
                "is %.1f s. It has to be the vocals of this same recording."
                % (length, want))
        name = "%s/%s_file_%s_vocals.wav" % (
            STEM_SUB, digest, str(mv_project.file_hash(path))[:8])
        if not input_path(name):
            if got_rate != rate:
                from scipy.signal import resample_poly
                got = resample_poly(got, rate, got_rate, axis=1)
            write_wav(_input_file(name), fit(got, samples), rate)
        return made(name, "file")

    name = "%s/%s_vocals.wav" % (STEM_SUB, digest)
    if input_path(name):
        return made(name, "separated")
    from . import mv_vocals
    report(0.05, "Separating the vocals from the music")
    _free_models()
    got = mv_vocals.separate(wave, rate, _device(),
                             _within(report, 0.05, 0.35), check)
    write_wav(_input_file(name), fit(got, samples), rate)
    return made(name, "separated")


# ---------------------------------------------------------------------------
# the jobs
# ---------------------------------------------------------------------------

def _transcribe(plan, mix, rate, stem, vocal_spans, report, notes, typed):
    """The sung words with their times, or [] and a note when the lyrics
    model is not there. typed: the user has written the lyrics already, so
    only the times are wanted."""
    if stem is None:
        vocal_spans = None      # not found from the full mix: listen for it
    elif not vocal_spans:
        return []               # nobody sings
    from . import mv_models
    try:
        mv_models.path("lyrics")
    except Exception:
        notes.append("The times of your lyrics are only estimated, because "
                     "the lyrics model is not downloaded. Download it on the "
                     "Song step and press Analyse again, so they are heard "
                     "in the song." if typed else
                     "The words were not written down, because the lyrics "
                     "model is not downloaded. Download it on the Song step "
                     "and press Analyse again, or type them on the Lyrics "
                     "step.")
        return []
    from . import mv_lyrics
    report(0.4, "Writing down the lyrics")
    language = (plan.get("lyrics") or {}).get("language") or "en"
    return mv_lyrics.transcribe(mix if stem is None else stem, rate, language,
                                vocal_spans, _device(),
                                _within(report, 0.4, 0.7), check)


def _ideas(plan, seed, only, report, notes, use_llm):
    """Fill setting, action and camera, with the local LLM when the project
    asks for it and it works, else from the presets."""
    from . import mv_prompts
    llm = None
    if use_llm:
        try:
            from . import story_node
            llm = story_node.StoryLLM(check=check, make_room=True)
        except Exception as e:
            log.warning("[Music Video] no LLM: %s", e)
            notes.append("The LLM could not be started (%s), so the built-in "
                         "ideas were used." % e)
    try:
        if llm is not None:
            try:
                return mv_prompts.fill_ideas(plan, llm=llm, seed=seed,
                                             only=only, report=report,
                                             check=check)
            except _interrupted():
                raise
            except Exception as e:
                log.warning("[Music Video] the LLM failed", exc_info=True)
                notes.append("The LLM failed (%s), so the built-in ideas "
                             "were used." % e)
        return mv_prompts.fill_ideas(plan, llm=None, seed=seed, only=only,
                                     report=report, check=check)
    finally:
        if llm is not None:
            _quietly("stop the LLM", llm.done)


def _seed(job):
    try:
        return int(job["seed"])
    except (KeyError, TypeError, ValueError):
        return random.randrange(1, 2 ** 31)


def _shot_list(plan, job, report, notes):
    """Shots, ideas and prompts for a plan that has its analysis."""
    from . import mv_prompts
    from . import mv_shots
    report(0.8, "Making the shot list")
    plan = mv_shots.build(plan)
    use_llm = bool((plan.get("settings") or {}).get("use_llm"))
    plan = _ideas(plan, _seed(job), None, _within(report, 0.8, 1.0), notes,
                  use_llm)
    return mv_prompts.write_all(plan)


def analyse(pid, job, report):
    from . import mv_audio
    from . import mv_lyrics
    from . import mv_project
    from . import nexus_song
    plan = mv_project.load(pid)
    based_on = plan["revision"]
    notes = []
    report(0.02, "Reading the song")
    mix, rate = nexus_song.decode(plan["song"]["name"])
    stem, stem_info = make_stem(plan, mix, rate, report)
    check()
    lyrics = dict(plan.get("lyrics") or {})
    text = str(lyrics.get("text") or "").strip()
    words = list(lyrics.get("words") or [])
    language = lyrics.setdefault("language", "en")
    # Listened to already, in this language? A time guessed before that says
    # nothing about where the singing is.
    before = lyrics.get("heard")
    heard = before == language and any(w.get("score", 1.0) for w in words)
    # words nobody has touched since they were heard are simply heard again
    typed = bool(text) and not heard and text != lyrics.get("auto")
    if not heard:
        report(0.35, "Finding the singing")
        vocal = mv_audio.vocal_spans(mix, rate, stem)
        check()
        got = _transcribe(plan, mix, rate, stem, vocal, report, notes, typed)
        if got:
            lyrics["heard"] = language
            text = text if typed else ""
        if got or not (text and before):
            words = got
        else:
            typed = False               # nothing better than what was there
    check()
    report(0.7, "Finding beats and song sections")
    if typed:
        # the user's words, at the times they were heard
        duration = plan["song"].get("duration") or mix.shape[1] / float(rate)
        words, lines = mv_lyrics.apply_text(text, words, vocal, duration,
                                            text if before else "")
        lyrics.update(words=words, lines=lines)
    analysis = mv_audio.analyse(mix, rate, stem, words)
    if words and not text:
        lines = mv_lyrics.lines_from_words(words)
        text = mv_lyrics.to_text(lines)
        lyrics.update(words=words, lines=lines, text=text, auto=text.strip())
    plan.update(stem=stem_info, analysis=analysis, lyrics=lyrics)
    plan = _shot_list(plan, job, report, notes)
    check()
    mv_project.save(plan, based_on)
    return {"shots": len(plan.get("shots") or []), "notes": notes}


def make_plan(pid, job, report):
    from . import mv_project
    plan = mv_project.load(pid)
    based_on = plan["revision"]
    if not plan.get("analysis"):
        raise ValueError("[Music Video] Analyse the song first.")
    notes = []
    plan = _shot_list(plan, job, report, notes)
    check()
    mv_project.save(plan, based_on)
    return {"shots": len(plan.get("shots") or []), "notes": notes}


def write(pid, job, report):
    from . import mv_project
    from . import mv_prompts
    plan = mv_project.load(pid)
    based_on = plan["revision"]
    if not plan.get("shots"):
        raise ValueError("[Music Video] There is no shot list yet. Analyse "
                         "the song first.")
    only = job.get("shots")
    only = [str(i) for i in only] if isinstance(only, list) else None
    notes = []
    report(0.1, "Writing new ideas")
    use_llm = bool((plan.get("settings") or {}).get("use_llm"))
    plan = _ideas(plan, _seed(job), only, _within(report, 0.1, 1.0), notes,
                  use_llm)
    plan = mv_prompts.write_all(plan, only=only)
    check()
    mv_project.save(plan, based_on)
    return {"shots": len(only) if only else len(plan["shots"]),
            "notes": notes}


def download(job, report):
    from . import mv_models
    model = str(job.get("model") or "")
    if model not in mv_models.MODELS:
        raise ValueError("[Music Video] Unknown model: %s" % model[:40])

    def progress(fraction=None, note=""):
        try:
            check()
        except BaseException:
            _quietly("cancel the download", mv_models.cancel)
            raise
        report(fraction, note)

    mv_models.download(model, progress)
    return {"model": model}


def _free_llm():
    """One being used by a story written from a panel finishes first; then
    the LLM gives its memory back."""
    from . import nexus_llm, story_node
    story_node.let_writing_finish()
    nexus_llm.stop()


class MiniMaxH3MusicVideo:
    @classmethod
    def INPUT_TYPES(cls):
        # One optional text input, replaced by the panel's DOM widget under
        # the same name (as Nexus does).
        return {
            "required": {},
            "optional": {UI_WIDGET: ("STRING", {"default": "{}"})},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO",
                       "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = ("Makes a music video for a whole song with MiniMax H3: "
                   "lyrics and beats, a shot list you edit and approve, lip "
                   "synced clips and the finished movie, all in one panel.")
    SEARCH_ALIASES = ["music video", "h3 music video", "lip sync", "song",
                      "minimax h3"]

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, music_video_ui="{}", prompt=None, extra_pnginfo=None,
            unique_id=None):
        io_id, pid, job = parse_ui(music_video_ui)
        if not job:
            send(io_id, {"stage": "idle", "state": "done", "project": pid,
                         "note": IDLE_NOTE})
            return {"ui": {}, "result": ()}
        kind = job.get("kind")
        if kind == "worker":
            # a shot for another ComfyUI: no project here is touched, not
            # even when both share this PC's folders
            from . import mv_worker
            _free_llm()
            mv_worker.run(job, prompt, unique_id)
            return {"ui": {}, "result": ()}
        if kind not in KINDS:
            raise ValueError("[Music Video] Unknown job: %s" % str(kind)[:40])
        prompt_id = _prompt_id()
        base = {"project": pid, "request_id": job.get("request_id"),
                "prompt_id": prompt_id, "kind": kind}

        def report(payload=None, **fields):
            data = dict(payload) if isinstance(payload, dict) else {}
            data.update(fields)
            send(io_id, dict(base, **data))

        def progress(fraction=None, note=""):
            report(stage=kind, state="live", fraction=fraction, note=note)

        report(stage="started", state="live")
        project = None
        try:
            if pid and kind != "download":
                from . import mv_project
                mv_project.load(pid)             # a bad or deleted id stops here
                project = mv_project
                _set_error(project, pid, None)
            elif kind != "download":
                raise ValueError("[Music Video] No project. Choose a song on "
                                 "the Song step first.")
            if kind in HEAVY:
                _free_llm()
            result = self._do(kind, pid, job, prompt, unique_id, io_id,
                              prompt_id, report, progress)
        except _interrupted():
            report(stage=kind, state="stopped", final=True, note="Stopped.")
            raise
        except Exception as e:
            text = str(e) or type(e).__name__   # some have no words
            # a render that stopped on a shot has already said which
            if project is not None and not _has_error(project, pid):
                _set_error(project, pid, text)
            report(stage=kind, state="error", final=True, error=text)
            raise
        finally:
            if project is not None:
                _quietly("clear the running mark", project.set_running, pid,
                         None)
        if isinstance(result, dict) and "path" in result:
            result = {k: v for k, v in result.items() if k != "path"}
        failed = result.get("error") if isinstance(result, dict) else None
        report(stage=kind, state="error" if failed else "done", final=True,
               result=result, error=failed, fraction=1.0)
        return {"ui": {}, "result": ()}

    def _do(self, kind, pid, job, prompt, unique_id, io_id, prompt_id,
            report, progress):
        if kind == "analyse":
            return analyse(pid, job, progress)
        if kind == "plan":
            return make_plan(pid, job, progress)
        if kind == "write":
            return write(pid, job, progress)
        if kind == "download":
            return download(job, progress)
        if kind == "movie":
            from . import mv_movie
            return mv_movie.build(pid, bool(job.get("upscaled")), report)
        from . import mv_render
        ctx = {"io_id": io_id, "unique_id": unique_id, "prompt_id": prompt_id,
               "request_id": job.get("request_id"), "gpus": job.get("gpus")}
        if kind == "upscale":
            shots = job.get("shots")
            return mv_render.upscale(pid, prompt, unique_id, report, ctx=ctx,
                                     shots="all" if shots is None else shots,
                                     revision=job.get("revision"))
        shots = job.get("shots") or "all"
        if not isinstance(shots, list) and shots not in ("all", "changed"):
            raise ValueError("[Music Video] Unknown choice of shots.")
        return mv_render.render(pid, shots, job.get("revision"), prompt,
                                report, ctx)


NODE_CLASS_MAPPINGS = {NODE_ID: MiniMaxH3MusicVideo}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "H3 Music Video"}
