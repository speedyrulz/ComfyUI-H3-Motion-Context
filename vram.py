"""Giving the graphics card back between steps, without throwing the model
out of RAM.

Chain Upscale (and Nexus) free the graphics card before the upscaler, after
the refine and before the decode. A full unload also drops the model from
RAM, so the next clip reads it from disk again. That was the right trade
when a model's RAM copy went with it anyway.

ComfyUI's Dynamic VRAM changed that: such a model can give up only its
graphics card memory and keep its RAM copy, so the next load comes from RAM.
These helpers do that for Dynamic VRAM models, and unload every other model
fully, as before.

Every ComfyUI function used here is looked up first, or its absence caught. On a ComfyUI without
them (no Dynamic VRAM) both helpers do exactly what the code did before.
Torch-free.
"""

import contextlib
import logging

_LOG = logging.getLogger("h3_motion_context")

FREE_ALL = 1e30       # more than any model holds: free_memory frees it all
UNLOAD_ALL = 1e32     # the same, for a model's own partially_unload


# ---------------------------------------------------------------------------
# a second graphics card, for the text encoder and the VAEs
# ---------------------------------------------------------------------------

# The panel's two settings. "" is the main card; otherwise the card's UUID as
# text. Never its number: numbers change with ComfyUI's start flags.
GPU_KEYS = ("text_encoder_gpu", "vae_gpu")
MAIN = 0              # ComfyUI's main card is the first one it sees. Not the
                      # current device: that is another one inside on_card
_CARDS = [None]       # read once: the cards do not change while ComfyUI runs
_UNKNOWN = set()      # saved cards that are not there, each said once


def _scan():
    """[{"id", "name", "gb", "main", "index"}] of the cards ComfyUI sees, []
    on the CPU or when they cannot be read."""
    if _CARDS[0] is not None:
        return _CARDS[0]
    try:
        try:
            import comfy.model_management as mm
        except ImportError:
            mm = None
        cpu = getattr(mm, "cpu_mode", None)
        if callable(cpu) and cpu():
            return []
        import torch
        if not torch.cuda.is_available():
            return []
        main = MAIN
        found = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            found.append({"id": str(p.uuid), "name": str(p.name),
                          "gb": round(p.total_memory / GB, 1),
                          "main": i == main, "index": i})
    except Exception:
        return []
    _CARDS[0] = found
    return found


def cards():
    """The cards for the panels: [{"id", "name", "gb", "main"}]."""
    return [{k: c[k] for k in ("id", "name", "gb", "main")} for c in _scan()]


def main_card():
    """The UUID of the main card, or "" when there is none."""
    return next((c["id"] for c in _scan() if c["main"]), "")


def chosen(value):
    """The card a saved setting stands for, or None: the main card. Unset,
    malformed, the main card's own and a card that is not there all mean the
    main card; a card that is not there is logged once."""
    if not isinstance(value, str) or not value:
        return None
    for c in _scan():
        if c["id"] == value:
            return None if c["main"] else c
    if value not in _UNKNOWN:
        _UNKNOWN.add(value)
        _LOG.warning("[H3 MC] The saved graphics card %s is not found; the "
                     "main card is used.", value[:80])
    return None


def card_device(card):
    import torch
    return torch.device("cuda", card["index"])


def elsewhere(device):
    """Whether this device is a graphics card other than the main one."""
    index = getattr(device, "index", None)
    if index is None or getattr(device, "type", None) in ("cpu", "mps"):
        return False
    return index != MAIN


@contextlib.contextmanager
def on_card(mm, device):
    """ComfyUI's cuda_device_context, when this ComfyUI has it."""
    context = getattr(mm, "cuda_device_context", None)
    if not callable(context):
        yield
        return
    with context(device):
        yield


def unload_from(patcher):
    """Unload this model and every copy of it from its own card, when that
    is not the main one. unload_now only reaches the main card. Call it while
    the model is still alive."""
    device = getattr(patcher, "load_device", None)
    if not elsewhere(device):
        return
    try:
        import comfy.model_management as mm
        base = getattr(patcher, "clone_base_uuid", None)

        def same(entry):
            m = getattr(entry, "model", None)
            return m is not None and (m is patcher or (
                base is not None
                and getattr(m, "clone_base_uuid", None) == base))
        loaded = list(getattr(mm, "current_loaded_models", None) or [])
        if not any(same(e) for e in loaded):
            return
        with on_card(mm, device):
            mm.free_memory(FREE_ALL, device,
                           keep_loaded=[e for e in loaded if not same(e)])
            mm.soft_empty_cache()
    except Exception as e:
        _LOG.warning("[H3 MC] Could not unload a model from the second "
                     "graphics card (%s).", e)


def unload_main_card():
    """mm.unload_all_models(), except that models on another card stay
    there: freeing the main card is no reason to drop the text encoder or
    the VAEs that were put on a second one."""
    import comfy.model_management as mm
    loaded = getattr(mm, "current_loaded_models", None) or []
    if any(elsewhere(getattr(e, "device", None)) for e in loaded):
        mm.free_memory(FREE_ALL, mm.get_torch_device())
    else:
        mm.unload_all_models()


def empty_caches():
    """Hand back the cached memory of every card. soft_empty_cache only
    reaches the current one."""
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        return
    for c in _scan():
        if c["main"]:
            continue
        try:
            import torch
            # a card nothing was put on is not woken up for this
            if torch.cuda.memory_reserved(c["index"]):
                with on_card(mm, card_device(c)):
                    mm.soft_empty_cache()
        except Exception:
            pass


def _dynamic(model):
    """Whether this model is a Dynamic VRAM model."""
    is_dynamic = getattr(model, "is_dynamic", None)
    try:
        return callable(is_dynamic) and bool(is_dynamic())
    except Exception:
        return False


def _vram_only(model):
    """Take a Dynamic VRAM model off the graphics card, keeping its RAM
    copy. False when it could not be done (the caller unloads it fully)."""
    try:
        model.partially_unload(model.offload_device, UNLOAD_ALL)
        return True
    except Exception as e:
        _LOG.warning("[H3 MC] Could not free only the graphics card memory "
                     "of a Dynamic VRAM model (%s); unloading it fully.", e)
        return False


def free_vram_keep_ram():
    """Free the graphics card for the upscaler or the VAE. Dynamic VRAM
    models keep their RAM copy; every other model is unloaded fully, as
    unload_all_models() did."""
    import comfy.model_management as mm
    loaded = getattr(mm, "current_loaded_models", None)
    if loaded is None or not callable(getattr(mm, "free_memory", None)) \
            or not callable(getattr(mm, "get_torch_device", None)):
        mm.unload_all_models()
        mm.soft_empty_cache()
        return
    keep = []
    for lm in list(loaded):
        m = getattr(lm, "model", None)
        try:
            dead = bool(lm.is_dead())
        except Exception:
            dead = False
        if m is None or dead or not _dynamic(m) \
                or elsewhere(getattr(lm, "device", None)):
            continue
        if _vram_only(m):
            keep.append(lm)
    mm.free_memory(FREE_ALL, mm.get_torch_device(), keep_loaded=keep)
    mm.soft_empty_cache()


def unload_now(model):
    """Unload this model and every copy of it from the graphics card while
    they are still alive. A copy thrown away while loaded leaves ComfyUI an
    entry it can never unload (the "Potential memory leak" warning): the
    original keeps the weights alive, so they stay on the card for good.
    Quiet when ComfyUI is not there (tests)."""
    if model is None:
        return
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    try:
        mm.unload_model_and_clones(model, unload_additional_models=False)
    except TypeError:
        mm.unload_model_and_clones(model)
    except Exception as e:
        _LOG.warning("[H3 MC] Could not unload a model copy (%s).", e)
        return
    mm.soft_empty_cache()


# ---------------------------------------------------------------------------
# after running out of graphics memory
# ---------------------------------------------------------------------------

def out_of_memory(error):
    """Whether this error says the graphics card ran out of memory. PyTorch
    also reports it as an AcceleratorError; newer ComfyUI knows both."""
    import comfy.model_management as mm
    check = getattr(mm, "is_oom", None)
    return check(error) if callable(check) \
        else isinstance(error, mm.OOM_EXCEPTION)


def forget_frames(error):
    """An error keeps every frame it came through, and those keep their
    tensors: empties them. The error still says where it happened. A frame
    that is still running cannot be emptied."""
    import traceback
    left, seen = [error], set()
    while left:
        e = left.pop()
        if e is not None and id(e) not in seen:
            seen.add(id(e))
            traceback.clear_frames(e.__traceback__)
            left += [e.__cause__, e.__context__]


def after_out_of_memory():
    """Free the main card before a second try with smaller tiles. Also with
    "Clear the main card between steps" switched off, which is about speed:
    after such an error ComfyUI unloads its models too. RAM copies stay,
    because the same model is needed again at once."""
    import gc
    between_steps("a smaller refine tile")
    gc.collect()
    free_vram_keep_ram()


# ---------------------------------------------------------------------------
# "Clear the main card between steps" switched off
# ---------------------------------------------------------------------------

_KEEP = [False]       # set for one run by main_card_kept
_HELD = []            # copies of a model that were left loaded (let_go)


@contextlib.contextmanager
def main_card_kept(on):
    """While this lasts, and on is true, the pack unloads no model from the
    main card between steps. ComfyUI still moves models out of the way by
    itself when one that has to load needs the room."""
    before, _KEEP[0] = _KEEP[0], bool(on)
    try:
        yield
    finally:
        _KEEP[0] = before


def keeping():
    return _KEEP[0]


def _hold(model):
    """With the clean-up switched off: leaves a copy of a model that is about
    to be dropped on the card, and holds on to the loaded copies. ComfyUI
    hands the weights over to the next copy it loads, which it can only do
    while the last one is still alive. Copies that are no longer loaded are
    let go. False when this ComfyUI cannot say what is loaded."""
    try:
        import comfy.model_management as mm
        loaded = getattr(mm, "current_loaded_models", None)
    except ImportError:
        loaded = None
    if loaded is None:
        return False
    base = getattr(model, "clone_base_uuid", None)

    def same(m):
        if m is model or any(m is h for h in _HELD):
            return True
        if base is not None and getattr(m, "clone_base_uuid", None) == base:
            return True
        try:
            return bool(m.is_clone(model))
        except Exception:
            return False
    models = [getattr(e, "model", None) for e in list(loaded)]
    _HELD[:] = [m for m in models if m is not None and same(m)]
    return True


def forget_unloaded():
    """Drop the held copies ComfyUI no longer has loaded."""
    if not _HELD:
        return
    try:
        import comfy.model_management as mm
        loaded = [getattr(e, "model", None) for e in
                  list(getattr(mm, "current_loaded_models", None) or [])]
    except ImportError:
        loaded = []
    _HELD[:] = [h for h in _HELD if any(h is m for m in loaded)]


def make_room(size):
    """Ask ComfyUI for this many free bytes on the main card. It moves out
    only as much as that takes, and nothing when there is room already."""
    import comfy.model_management as mm
    _release_compiler_graph(mm)
    mm.soft_empty_cache()
    mm.free_memory(size, mm.get_torch_device())


# The copy of the diffusion model Nexus keeps between runs (a weak
# reference): what let_go hands a finished copy's RAM to.
_HOME = [None]


def set_home(model):
    import weakref
    try:
        _HOME[0] = weakref.ref(model) if model is not None else None
    except TypeError:
        _HOME[0] = None


def let_go(copy, value=None):
    """A copy of a model has done its work and is about to be thrown away.
    With the clean-up switched off it stays loaded (_hold), otherwise what
    stays depends on the memory class (_hand_over). value: the class picked
    in the panel, or None for the one in use. Whether the model, or its RAM
    copy, was kept."""
    if copy is None:
        return False
    if _KEEP[0] and _hold(copy):
        return True
    kept = _hand_over(copy, value)
    forget_unloaded()
    return kept


def _hand_over(copy, value=None):
    """8 and 16: off the graphics card and out of RAM (unload_now). 24 and 32:
    off the graphics card only, so the next clip starts from RAM. value: the
    memory class picked in the panel, or None for the one in use.

    All copies of a model share one set of weights, but ComfyUI's list of
    loaded models names the copy that ran, and an entry whose copy is gone
    can neither be used again nor pushed out of RAM. So the copy Nexus keeps
    takes its place, through ComfyUI's own loader, which swaps copies
    without giving up the RAM one. Anything unexpected ends in the full
    unload. Whether the RAM copy was kept."""
    home = _HOME[0]() if _HOME[0] is not None else None
    base = getattr(copy, "model", None)
    if home is None or base is None or getattr(home, "model", None) is not base \
            or not _dynamic(home) or not keeps_ram(value):
        unload_now(copy)
        return False
    try:
        import comfy.model_management as mm
        held = [m for m in (getattr(lm, "model", None)
                            for lm in list(mm.current_loaded_models))
                if m is not None and getattr(m, "model", None) is base]
        if not held:
            unload_now(copy)
            return False
        if any(m is not home for m in held):
            for m in held:                  # room first, then the swap
                m.partially_unload(m.offload_device, UNLOAD_ALL)
            mm.load_models_gpu([home])
        home.partially_unload(home.offload_device, UNLOAD_ALL)
        # not in use: ComfyUI may push it out when RAM runs short
        state = getattr(base, "dynamic_pins", {}).get(home.load_device)
        if state is not None:
            state["active"] = False
        mm.soft_empty_cache()
        _LOG.info("[H3 MC] model off the graphics card, RAM copy kept. %s",
                  memory_text())
        return True
    except Exception as e:
        _LOG.warning("[H3 MC] Could not keep the model's RAM copy (%r); "
                     "unloading it fully.", e)
        unload_now(copy)
        unload_now(home)
        return False


def _orphans():
    """Names of loaded-model entries whose model copy is gone while its
    weights are still alive: ComfyUI cannot unload them."""
    import comfy.model_management as mm
    names = []
    for lm in list(getattr(mm, "current_loaded_models", None) or []):
        try:
            if lm.is_dead():
                real = lm.real_model()
                names.append(type(real).__name__ if real is not None else "?")
        except Exception:
            pass
    return names


GB = 1024 ** 3


def _memory():
    """What the graphics card and RAM hold, in GB (None where it cannot be
    read): free and total VRAM, what PyTorch has in use and set aside,
    what other programs hold, and free and total RAM."""
    out = {}
    try:
        import torch
        if torch.cuda.is_available():
            f, t = torch.cuda.mem_get_info()
            out["vfree"], out["vtotal"] = f / GB, t / GB
            out["used"] = torch.cuda.memory_allocated() / GB
            out["reserved"] = torch.cuda.memory_reserved() / GB
            # the rest of the card: Dynamic VRAM's own reserve, the CUDA
            # context, and anything held outside PyTorch in this program
            out["outside"] = max(0.0, (t - f) / GB - out["reserved"])
    except Exception:
        pass
    try:
        out["others"] = _other_programs()
    except Exception:
        pass
    try:
        import psutil
        m = psutil.virtual_memory()
        out["rfree"], out["rtotal"] = m.available / GB, m.total / GB
    except Exception:
        pass
    return out


def _other_programs():
    """VRAM other programs hold, in GB, as the driver reports it, or None.
    Windows often does not say; then this is None too."""
    import os
    try:
        import pynvml
    except ImportError:
        return None
    pynvml.nvmlInit()
    try:
        import torch
        handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        seen, total, known = set(), 0, False
        for get in (pynvml.nvmlDeviceGetComputeRunningProcesses,
                    pynvml.nvmlDeviceGetGraphicsRunningProcesses):
            for proc in get(handle):
                if proc.pid == os.getpid() or proc.pid in seen:
                    continue
                seen.add(proc.pid)
                used = getattr(proc, "usedGpuMemory", None)
                if isinstance(used, int) and used > 0:
                    total += used
                    known = True
        return total / GB if known else None
    finally:
        pynvml.nvmlShutdown()


def memory_text():
    """Memory for the log, for example: "VRAM 0.0 of 8.0 GB free (PyTorch
    in use 0.3, set aside 0.5, outside PyTorch 7.2), RAM 28.5 of 47.8 GB
    free"."""
    m = _memory()
    parts = []
    if "vfree" in m:
        detail = []
        if "used" in m:
            detail.append("PyTorch in use %.1f, set aside %.1f, outside "
                          "PyTorch %.1f" % (m["used"], m["reserved"],
                                            m["outside"]))
        if m.get("others") is not None:
            detail.append("other programs %.1f" % m["others"])
        parts.append("VRAM %.1f of %.1f GB free%s" % (
            m["vfree"], m["vtotal"],
            " (%s)" % ", ".join(detail) if detail else ""))
    if "rfree" in m:
        parts.append("RAM %.1f of %.1f GB free" % (m["rfree"], m["rtotal"]))
    return ", ".join(parts) or "memory unknown"


def _release_compiler_graph(mm):
    """Let go of the "Comfy model compiler" memory graph, as ComfyUI does
    between nodes. The H3 model records one on every forward
    (comfy/ldm/minimax/model.py) and ComfyUI keeps it, with the card memory
    its biggest pass needed, until the node ends (execution.py calls
    model_prefetch.cleanup_prefetch_queues after every node). Chain Upscale
    and Nexus refine, decode and make 48 fps inside one node, so without this
    the refine's graph kept about 4.6 GB of an 8 GB card through the decode
    and the frame model (#18388). Says how much it held, or None when this
    ComfyUI has no compiler or nothing was recorded."""
    try:
        import threading
        import comfy.model_prefetch as mp
    except Exception:
        return None
    clean = getattr(mp, "cleanup_prefetch_queues", None)
    if not callable(clean):
        return None
    held = None
    graph = (getattr(mp, "MALLOC_GRAPHS", None) or {}).get(threading.get_ident())
    if graph is not None:
        try:
            held = int(graph.physical_bytes) / GB
        except Exception:
            held = None
    try:
        sync = getattr(mm, "synchronize", None)
        if callable(sync):
            sync()
        clean()
    except Exception as e:
        return "compiler memory graph not released (%s)" % e
    if graph is None:
        return None
    return "compiler memory graph released%s" % (
        " (%.1f GB)" % held if held is not None else "")


def between_steps(why=""):
    """ComfyUI's own clean-up between two nodes (the end of execute() in its
    execution.py), for steps that run inside one node.

    The separate nodes get it after each one. Nexus encodes the prompt, runs
    the main pass and runs the refine in one node, so without this the step
    before leaves things behind: its transfer buffers and memory graph on
    the graphics card, its limit on how much of a model stays there, and its
    RAM copy marked in use, which ComfyUI then won't push out to make room
    for the next model. No model is unloaded. Does nothing without Dynamic
    VRAM, as in ComfyUI. Whether it ran."""
    try:
        import comfy.memory_management as memory
        import comfy.model_management as mm
    except ImportError:
        return False
    if not getattr(memory, "aimdo_enabled", False):
        return False
    before = memory_text()

    def prefetch():
        import comfy.model_prefetch as mp
        clean = getattr(mp, "cleanup_prefetch_queues", None)
        if callable(clean):
            clean()

    def buffers():
        reset = getattr(mm, "reset_cast_buffers", None)
        if callable(reset):
            reset()

    def pins():
        for model in mm.loaded_models():
            if model is None or not _dynamic(model):
                continue
            state = getattr(model.model, "dynamic_pins", {}).get(model.load_device)
            if state is not None:
                state["active"] = False

    def limits():
        from comfy_aimdo import model_vbar
        reset = getattr(model_vbar, "vbars_reset_watermark_limits", None)
        if callable(reset):
            reset()

    def ephemeral():
        clean = getattr(mm, "cleanup_ephemeral_models", None)
        if callable(clean):
            clean()

    # one that fails is said and passed over: the run is slower, not wrong
    for name, step in (("memory graph", prefetch), ("transfer buffers", buffers),
                       ("RAM copies", pins), ("card limits", limits),
                       ("short-lived models", ephemeral)):
        try:
            step()
        except ImportError:
            continue
        except Exception as e:
            _LOG.warning("[H3 MC] Cleaning up between steps: %s failed (%r).",
                         name, e)
    _LOG.info("[H3 MC] cleaned up%s. Before: %s. After: %s",
              " before " + why if why else "", before, memory_text())
    return True


def aimdo_text():
    """How much Dynamic VRAM (comfy-aimdo) still counts on the graphics
    card, for the clean-up line, or "" when it is not running. Near 0 after
    a clean clear; a few GB means something still holds card memory."""
    try:
        from comfy_aimdo import control
        if getattr(control, "lib", None) is None or not getattr(control, "devctxs", None):
            return ""
        return "Dynamic VRAM still holds %.1f GB" % (
            control.get_total_vram_usage() / GB)
    except Exception:
        return ""


def free_all(why=""):
    """Unload every model, from the graphics card and from RAM (models on a
    second card stay there), before a
    step that needs the whole machine: the decode and 48 fps. Keeping RAM
    copies left too little RAM and VRAM there, and those steps ran many
    times slower; loading the models again for the next clip costs
    seconds. Logs memory before and after, and what each clean-up did.

    Inside one node ComfyUI's model compiler keeps the memory graph of the
    last pass on the card (_release_compiler_graph lets it go), and Dynamic
    VRAM keeps cast buffers on the card and pinned copies in RAM;
    reset_cast_buffers and free_pins give those back. Each ComfyUI function
    is looked up first and skipped when missing."""
    import gc
    import comfy.model_management as mm
    before = memory_text()
    orphans = _orphans()
    unload_main_card()
    did = ["models unloaded"]
    graph = _release_compiler_graph(mm)
    if graph:
        did.append(graph)
    if orphans:
        did.append("%d stuck model entries (%s)" % (len(orphans),
                                                     ", ".join(orphans)))
    reset = getattr(mm, "reset_cast_buffers", None)
    if not callable(reset):
        did.append("no reset_cast_buffers in this ComfyUI")
    else:
        try:
            reset()
            did.append("cast buffers reset")
        except Exception as e:
            did.append("reset_cast_buffers failed (%s)" % e)
    pins = getattr(mm, "free_pins", None)
    if not callable(pins):
        did.append("no free_pins in this ComfyUI")
    else:
        try:
            freed = pins(FREE_ALL, evict_active=True)
            did.append("pinned RAM freed%s" % (
                " (%.1f GB)" % (freed / GB)
                if isinstance(freed, (int, float)) else ""))
        except Exception as e:
            did.append("free_pins failed (%s)" % e)
    gc.collect()
    mm.soft_empty_cache()
    aimdo = aimdo_text()
    if aimdo:
        did.append(aimdo)
    _measure_room()
    _LOG.info("[H3 MC] memory cleared%s: %s. Before: %s. After: %s",
              " for " + why if why else "", ", ".join(did), before,
              memory_text())


# The memory class Nexus plans for (nexus_registry.MEMORY_CLASSES), set by
# Nexus for its own upscale run and back to None after; None reads the card.
CLASSES = ("8", "16", "24", "32")
_CLASS = [None]
# classes that keep model copies in RAM between steps: their cards leave
# the decode and the frame model room without a full clear
KEEP_RAM_CLASSES = ("24", "32")


# The graphics card memory free for the decode and 48 fps on this machine,
# in GB, measured right after the last clean-up. What other programs and
# the screen take differs a lot from machine to machine (a CPU without its
# own graphics puts the desktop on this card), so it is measured, not
# guessed from the card's size.
_ROOM = [None]


def _measure_room():
    """Note the room just after a clean-up: free on the card plus what
    PyTorch has set aside and can hand straight back."""
    try:
        import torch
        if not torch.cuda.is_available():
            return
        free, _ = torch.cuda.mem_get_info()
        _ROOM[0] = (free + torch.cuda.memory_reserved()) / GB
    except Exception:
        pass


def room():
    """{"gb", "measured", "total"} for the panel, or None without CUDA.
    measured: from the last clean-up this session. Before one: an estimate
    from now, counting what ComfyUI itself holds as room (free, PyTorch's
    reserve, and what Dynamic VRAM holds), since the clean-up gives it back
    and leaves everything else (other programs, the desktop) where it is."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
    except Exception:
        return None
    if _ROOM[0] is not None:
        return {"gb": round(_ROOM[0], 2), "measured": True,
                "total": round(total / GB, 2)}
    held = torch.cuda.memory_reserved()
    try:
        from comfy_aimdo import control
        if getattr(control, "lib", None) is not None \
                and getattr(control, "devctxs", None):
            held += int(control.get_total_vram_usage())
    except Exception:
        pass
    return {"gb": round(min(total, free + held) / GB, 2), "measured": False,
            "total": round(total / GB, 2)}


def detected_class():
    """"8", "16", "24" or "32" for this graphics card; "8" without CUDA."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "8"
        total = torch.cuda.get_device_properties(0).total_memory / GB
    except Exception:
        return "8"
    if total <= 10:
        return "8"
    if total <= 18:
        return "16"
    if total <= 26:
        return "24"
    return "32"


def set_memory_class(value):
    """Plan for this class ("auto" or None: read the card)."""
    _CLASS[0] = value if value in CLASSES else None


def memory_class():
    return _CLASS[0] or detected_class()


def keeps_ram(value=None):
    """Whether this memory class (None: the one in use) keeps model copies
    in RAM between steps."""
    if value is None:
        return memory_class() in KEEP_RAM_CLASSES
    return (value if value in CLASSES else detected_class()) in KEEP_RAM_CLASSES


def clear_for(why):
    """Before the decode and 48 fps. 8 and 16: everything out of VRAM and
    RAM (free_all). 24 and 32: the graphics card only, RAM copies kept, so
    the next step loads from RAM. With the clean-up switched off
    (main_card_kept) no model is unloaded: only what is left over from the
    last pass goes."""
    if _KEEP[0]:
        import comfy.model_management as mm
        before = memory_text()
        graph = _release_compiler_graph(mm)
        mm.soft_empty_cache()
        _LOG.info("[H3 MC] models left loaded for %s (clearing the main card "
                  "is switched off)%s. Before: %s. After: %s", why,
                  ": " + graph if graph else "", before, memory_text())
        return
    cls = memory_class()
    if cls not in KEEP_RAM_CLASSES:
        free_all(why)
        return
    import comfy.model_management as mm
    before = memory_text()
    free_vram_keep_ram()
    did = ["graphics card only, RAM copies kept"]
    graph = _release_compiler_graph(mm)
    if graph:
        did.append(graph)
    mm.soft_empty_cache()
    aimdo = aimdo_text()
    if aimdo:
        did.append(aimdo)
    _measure_room()
    _LOG.info("[H3 MC] memory cleared for %s (%s GB class): %s. Before: %s. "
              "After: %s", why, cls, ", ".join(did), before, memory_text())
