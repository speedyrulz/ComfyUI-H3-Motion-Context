"""Export, import and backups of the Nexus setup.

One JSON file holds all of it, for an export and for a backup alike:

  {"kind": "h3-nexus-setup", "format": 1, "pack": "1.9.1", "saved": "...",
   "presets": [...], "prompts": {"t2v": {"My style": "..."}, ...},
   "story_prompts": {"story-plan": "..."}, "settings": {...}}

Later versions have to keep reading format 1. The API keys typed under
Enhancer are never in it: this file doesn't open the one they are in. A key
typed into a plugin's own field is part of a preset: a backup, which stays
on this PC, keeps it, and an exported file goes without (portable).

  backups/day-20270131.json             before the first change that day
  backups/before-20270131-175959.json   before a delete, saving over a preset
                                        or system prompt, an import, a restore

An exported file leaves out what belongs to one PC (portable), and an
uploaded one goes through the same again: it can't choose a program to run or
an address to call. Only a backup picked from this PC's own list brings those
back, and they are checked before use like typed ones (nexus_llm.py).

Torch-free and ComfyUI-free, like nexus_presets.py. The routes call it on the
server's own thread, as they do every save, so no two can mix.
"""

import json
import logging
import math
import os
import re
import time
import uuid
from datetime import datetime

from . import nexus_enhance as enh
from . import nexus_presets as store

log = logging.getLogger("h3_motion_context")

KIND, FORMAT = "h3-nexus-setup", 1
BACKUPS = "backups"
BACKUP = re.compile(r"(?:day-[0-9]{8}|before-[0-9]{8}-[0-9]{6})\.json")
DAYS, BEFORES = 14, 20
STORY = "story"                     # the kind Story's own prompts go under here
# an uploaded file only: this PC's own backup may be larger
FILE_MAX, PRESETS_MAX, PROMPTS_MAX = 10 << 20, 1000, 200
DEEP = 50

# LLM settings that belong to one PC
LOCAL_LLM = {"exe", "url", "service_url", "flags", "gpu_layers", "online",
             "own_server", "service"}
# a folder of this PC, also by a variable such as %USERPROFILE% or $HOME. Not
# %date%/clip, which is a file name to fill in
_PATH = re.compile(
    r"(?:^|[\s\"'=;,(])(?:[a-z]:[\\/]|\\\\|~[\\/]|/(?!\s|$)|file:"
    r"|%[\w()]+%\\|%(?-i:[A-Z][A-Z_]+)%/|\$(?:\w+(?::\w+)?|\{[\w:]+\})[\\/])", re.I)
# an address with a name and password in it: https://me:pass@host
_LOGIN = re.compile(r"://[^/?#\s]*@")
_SECRET = re.compile(
    r"(?:^|[^a-z])(?:keys?|pwd|auth(?:orization)?|bearer)(?![a-z])"
    r"|apikey|token|secret|passw|passphrase|credential")
_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|(?:COM|LPT)[0-9\u00b9\u00b2\u00b3])", re.I)

NOT_ONE = "This is not a Nexus setup file, or it is damaged."


# ---------------------------------------------------------------------------
# What is here now
# ---------------------------------------------------------------------------

def _prompt_dir(folder, kind):
    if kind == STORY:
        return os.path.join(os.path.dirname(folder), "story", "prompts")
    return enh.user_prompt_dir(folder, kind)


def _story_names():
    return {f[:-4] for f in os.listdir(os.path.join(enh.BUILTIN_DIR, "story"))
            if f.endswith(".txt")}


def _name_ok(name):
    """Whether the panel could have saved it, and every system can hold it."""
    try:
        return (enh.clean_name(name) == name
                and not _RESERVED.fullmatch(name.split(".")[0].strip()))
    except ValueError:
        return False


def _prompts(folder, kind):
    """Your own prompts of one kind, {name: text}, and the names of the files
    left out: one that can't be read as a prompt is never touched."""
    d, have, left = _prompt_dir(folder, kind), {}, []
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        name, end = os.path.splitext(f)
        if end.lower() != ".txt" or (kind == STORY and name not in _story_names()):
            continue
        text = enh.prompt_file(os.path.join(d, f))
        if text is None or not _name_ok(name):
            left.append(name)
        else:
            have[name] = text
    return have, left


def _version():
    try:
        with open(os.path.join(enh._PKG, "pyproject.toml"), encoding="utf-8") as f:
            return re.search(r'(?m)^version\s*=\s*"([^"]+)"', f.read()).group(1)
    except (OSError, AttributeError):
        return "unknown"


def gather(folder, read=store._load):
    """The whole setup, and {kind: names left out}. A damaged or busy file
    raises, unless read does something else with it."""
    prompts, left = {}, {}
    for kind in (*enh.KINDS, STORY):
        prompts[kind], left[kind] = _prompts(folder, kind)
    story = prompts.pop(STORY)
    return {"kind": KIND, "format": FORMAT, "pack": _version(),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "presets": store.list_presets(folder, read),
            "prompts": prompts, "story_prompts": story,
            "settings": store.clean_prefs(
                read(os.path.join(folder, store.PREFS_FILE), {}))}, left


def _lenient(path, default):
    """_load to look only: a damaged file counts as empty."""
    try:
        return store._load(path, default)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# What may leave this PC, or come from another one
# ---------------------------------------------------------------------------

def _text_ok(v):
    return not _PATH.search(v) and not _LOGIN.search(v)


def _value_ok(name, v):
    """A plugin's setting that may travel: no folders of this PC, no keys."""
    if isinstance(v, str):
        name = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_",
                      str(name)).lower()
        return _text_ok(v) and not _SECRET.search(name)
    return isinstance(v, (int, float))


def portable_config(config):
    out = store.strip_session(config)
    plugins = out.pop("plugins", None)
    if isinstance(plugins, dict):
        out["plugins"] = {
            node: {"on": p.get("on") is True,
                   "values": {k: v for k, v in (p.get("values") or {}).items()
                              if _value_ok(k, v)}}
            for node, p in plugins.items()
            if isinstance(p, dict) and isinstance(p.get("values") or {}, dict)}
    return out


def portable(setup):
    """A setup without what belongs to one PC."""
    out = dict(setup)
    if out.get("presets"):
        out["presets"] = [dict(p, config=portable_config(p.get("config")))
                          for p in out["presets"]]
    settings = dict(out.get("settings") or {})
    if "llm" in settings:
        settings["llm"] = {
            k: v for k, v in settings["llm"].items() if k not in LOCAL_LLM
            and not (isinstance(v, str) and not _text_ok(v))}
    out["settings"] = settings
    return out


def export(folder):
    """The file to download, and how many prompt files are not in it."""
    try:
        setup, left = gather(folder)
    except ValueError:
        raise ValueError("%s or %s is damaged. Restore a backup first."
                         % (store.PRESETS_FILE, store.PREFS_FILE)) from None
    return json.dumps(portable(setup), indent=2), sum(map(len, left.values()))


# ---------------------------------------------------------------------------
# Reading a file
# ---------------------------------------------------------------------------

def _check(v, deep=0):
    if deep > DEEP:
        raise ValueError("too deep")
    if isinstance(v, (dict, list)):
        for x in v.values() if isinstance(v, dict) else v:
            _check(x, deep + 1)
    elif isinstance(v, (int, float)) and not math.isfinite(v):
        raise ValueError("not a number")


def _part(data, key, kind):
    """One part of the file, None when it has none."""
    v = data.get(key)
    if v is not None and not isinstance(v, kind):
        raise ValueError(NOT_ONE)
    return v


def _read_presets(items):
    out, seen, skipped = [], set(), 0
    for p in items:
        if not isinstance(p, dict) or not p.get("name") or not isinstance(p.get("config"), dict):
            skipped += 1
            continue
        pid = p.get("id")
        if not isinstance(pid, str) or not re.fullmatch(r"[\w-]{1,64}", pid) or pid in seen:
            pid = uuid.uuid4().hex
        seen.add(pid)
        out.append({"id": pid, "name": store.clean_name(p["name"]),
                    "timestamp": str(p.get("timestamp") or datetime.now().isoformat(timespec="seconds"))[:40],
                    "config": store.strip_session(p["config"])})
    return out, skipped


def _read_prompts(items, kind, local):
    """Checked prompts of one kind. Anything wrong refuses the whole file,
    before a first prompt is written."""
    if not isinstance(items, dict):
        raise ValueError(NOT_ONE)
    if not local and len(items) > PROMPTS_MAX:
        raise ValueError("The file has more than %d system prompts of one kind." % PROMPTS_MAX)
    out, skipped = {}, 0
    for name, text in items.items():
        if kind == STORY:
            if name not in _story_names():      # from a newer version
                skipped += 1
                continue
        else:
            try:
                name = enh.clean_name(name)
            except ValueError:
                name = ""
            if not _name_ok(name):
                raise ValueError("The file has a system prompt with a name that can't be used.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("The system prompt %s in the file is empty." % name)
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not local and len(text) > enh.TEXT_MAX:
            raise ValueError("The system prompt %s in the file is too long." % name)
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("The system prompt %s in the file is damaged." % name) from None
        if name in out:
            skipped += 1
        else:
            out[name] = text
    return out, skipped


def _read_settings(raw):
    """Only what the file has: clean_prefs fills in the rest, and saving
    that would reset settings the file knows nothing of."""
    clean = store.clean_prefs(raw)
    out = {k: clean[k] for k in raw if k in clean and k != "llm"}
    if "look" in out and out["look"] != raw["look"]:
        del out["look"]
    if isinstance(raw.get("llm"), dict):
        out["llm"] = {k: clean["llm"][k] for k in raw["llm"] if k in clean["llm"]}
    return out


def read_setup(text, local=False):
    """A setup from a file's text, checked and cleaned, or ValueError. local:
    a backup of this PC. A part the file doesn't have is None."""
    text = str(text or "").lstrip("\ufeff")
    if not local and len(text.encode("utf-8", "surrogatepass")) > FILE_MAX:
        raise ValueError("The file is larger than 10 MB.")
    try:
        data = json.loads(text)
        _check(data)
    except (ValueError, OverflowError, RecursionError):
        raise ValueError(NOT_ONE) from None
    if not isinstance(data, dict) or data.get("kind") != KIND \
            or type(data.get("format")) is not int or data["format"] < 1:
        raise ValueError(NOT_ONE)
    if data["format"] > FORMAT:
        raise ValueError("A newer version of this pack made the file. Update the pack first.")
    presets, skipped = _part(data, "presets", list), 0
    if presets is not None:
        if not local and len(presets) > PRESETS_MAX:
            raise ValueError("The file has more than %d presets." % PRESETS_MAX)
        presets, skipped = _read_presets(presets)
    prompts = {}
    for kind, items in (_part(data, "prompts", dict) or {}).items():
        if kind not in enh.KINDS:               # from a newer version
            skipped += len(items) if isinstance(items, dict) else 1
            continue
        prompts[kind], n = _read_prompts(items, kind, local)
        skipped += n
    story = _part(data, "story_prompts", dict)
    if story is not None:
        story, n = _read_prompts(story, STORY, local)
        skipped += n
    out = {"presets": presets, "prompts": prompts, "story_prompts": story,
           "settings": _read_settings(_part(data, "settings", dict) or {}),
           "skipped": skipped}
    return out if local else portable(out)


# ---------------------------------------------------------------------------
# Backups
# ---------------------------------------------------------------------------

def _backup(folder, before):
    """Writes a backup of what is saved now. Returns its name. One that is
    there already stays: it is older, so it holds more."""
    now = time.strftime("%Y%m%d-%H%M%S")
    name = "before-%s.json" % now if before else "day-%s.json" % now[:8]
    d = os.path.join(folder, BACKUPS)
    if os.path.exists(os.path.join(d, name)):
        return name
    setup, _left = gather(folder)
    saved = [os.path.exists(os.path.join(folder, f))
             for f in (store.PRESETS_FILE, store.PREFS_FILE)]
    if not before and not any((*saved, setup["story_prompts"], *setup["prompts"].values())):
        return ""                               # nothing to keep yet
    store._write(os.path.join(d, name), setup)
    kind = name.split("-")[0]
    old = sorted(f for f in os.listdir(d)
                 if BACKUP.fullmatch(f) and f.startswith(kind) and f != name)
    for f in old[:max(0, len(old) + 1 - (BEFORES if before else DAYS))]:
        try:
            os.remove(os.path.join(d, f))
        except OSError as e:
            log.warning("[Nexus] Could not remove the old backup %s: %s", f, e)
    return name


def keep(folder, before=False):
    """A backup ahead of a save or a delete, which goes on without one."""
    try:
        _backup(folder, before)
    except Exception as e:
        log.warning("[Nexus] No backup of your setup was made: %s", e)


def _when(name):
    """"2027-01-31 17:59:59" or "2027-01-31", from a backup's name."""
    n = re.sub(r"[^0-9]", "", name)
    day = "-".join((n[:4], n[4:6], n[6:8]))
    return day + (" " + ":".join((n[8:10], n[10:12], n[12:14])) if n[8:] else "")


def backups(folder):
    """The backups, newest first."""
    d = os.path.join(folder, BACKUPS)
    names = [f for f in (os.listdir(d) if os.path.isdir(d) else ()) if BACKUP.fullmatch(f)]
    return [{"name": n, "when": _when(n), "day": n.startswith("day")}
            for n in sorted(names, key=_when, reverse=True)]


def read_backup(folder, name):
    if not isinstance(name, str) or not BACKUP.fullmatch(name):
        raise ValueError("No such backup.")
    try:
        with open(os.path.join(folder, BACKUPS, name), encoding="utf-8-sig") as f:
            return read_setup(f.read(), local=True)
    except FileNotFoundError:
        raise ValueError("That backup is not there any more.") from None


# ---------------------------------------------------------------------------
# Bringing one in
# ---------------------------------------------------------------------------

def _spot(name, content, have, key=str, limit=store.NAME_MAX):
    """(name, is it new) for one that comes in beside have, {key(name):
    [(name, content), ...]}. A clash gets a number, and the name is shortened
    for it: cut at the limit it would be the same name again."""
    n, at = 1, name
    while key(at) in have:
        # the very same name first: a disk can hold both Style and style
        for there, what in sorted(have[key(at)], key=lambda h: h[0] != at):
            if what == content:
                return there, False
        n += 1
        tail = " (%d)" % n
        at = name[:limit - len(tail)].rstrip(" .") + tail
    return at, True


def _by_name(pairs, key=str):
    out = {}
    for name, content in pairs:
        out.setdefault(key(name), []).append((name, content))
    return out


def _colors(look):
    return look["bg"], look["panel"], look["accent"]


def _behind(mine, theirs):
    """What only Replace brings, and is not the same here already."""
    have, settings = mine["settings"], theirs["settings"]
    llm = settings.get("llm", {})
    return {
        "story": sum(mine["story_prompts"].get(k) != v
                     for k, v in (theirs["story_prompts"] or {}).items()),
        "settings": any(have.get(k) != v for k, v in settings.items()
                        if k not in ("themes", "llm"))
        or any(have["llm"].get(k) != v for k, v in llm.items())}


def _plan(mine, left, theirs, missing=False, exact=False):
    """What of theirs is new beside mine, and what to say of the rest.
    missing: only names that are not here. exact: theirs is this PC's own, so
    its names only have to stay clear of the files left out."""
    new = {"presets": [], "prompts": {}, "themes": []}
    # full: the looks among the skipped that there is no room for
    said = {"new": 0, "here": 0, "different": [], "skipped": theirs["skipped"],
            "full": 0}
    moved = {}

    def place(name, content, have, key=str, limit=store.NAME_MAX, full=False):
        if missing and key(name) in have:
            there = [n for n, _content in have[key(name)]]
            at, fresh = name if name in there else there[0], False
        else:
            at, fresh = _spot(name, content, have, key, limit)
        if fresh and full:
            said["skipped"] += 1
            said["full"] += 1
            return at, False
        said["new" if fresh else "here"] += 1
        if fresh and at != name:
            said["different"].append(name)
        if fresh and not exact:
            have.setdefault(key(at), []).append((at, content))
        return at, fresh

    for kind, items in theirs["prompts"].items():
        have = _by_name([*mine["prompts"].get(kind, {}).items(),
                         *((n, None) for n in left[kind])], str.lower)
        for name, text in items.items():
            at, fresh = place(name, text, have, str.lower)
            moved[kind, name] = at
            if not exact:       # Windows finds it whatever its case
                moved.setdefault((kind, name.lower()), at)
            if fresh:
                new["prompts"].setdefault(kind, {})[at] = text
    have = _by_name((p["name"], portable_config(p.get("config"))) for p in mine["presets"])
    ids = {p["id"] for p in mine["presets"]}
    for p in theirs["presets"] or []:
        # a preset goes on using its system prompt under the new name
        picks, config = p["config"].get("sys_prompts"), p["config"]
        if isinstance(picks, dict):
            config = dict(config, sys_prompts={
                k: moved.get((k, v), moved.get((k, v.lower()), v))
                if isinstance(v, str) else v
                for k, v in picks.items()})
        at, fresh = place(p["name"], config, have)
        if fresh:
            pid = uuid.uuid4().hex if p["id"] in ids else p["id"]
            new["presets"].append(dict(p, id=pid, name=at, config=config))
    looks = mine["settings"].get("themes", [])
    have = _by_name(((t["name"], _colors(t)) for t in looks), str.lower)
    ids = {t["id"] for t in looks}
    for t in theirs["settings"].get("themes", []):
        at, fresh = place(t["name"], _colors(t), have, str.lower, store.THEME_NAME_MAX,
                          full=len(looks) + len(new["themes"]) >= store.THEMES_MAX)
        if fresh:
            tid = uuid.uuid4().hex if t["id"] in ids else t["id"]
            new["themes"].append(dict(t, id=tid, name=at))
    return new, said


def _write_prompts(folder, kind, texts):
    for name, text in texts.items():
        store._write_text(os.path.join(_prompt_dir(folder, kind), name + ".txt"),
                          text + "\n", "\n")


def _remove_others(folder, kind, kept):
    """Removes the prompts that are not in the file brought in."""
    there, _left = _prompts(folder, kind)
    for name in there:
        # on Windows a new MyStyle is written into the mystyle.txt that was
        # there, which keeps its name: that one is not left over
        if name in kept or any(k.lower() == name.lower() and k not in there for k in kept):
            continue
        try:
            os.remove(os.path.join(_prompt_dir(folder, kind), name + ".txt"))
        except FileNotFoundError:
            pass


def bring_in(folder, theirs, mode, sure=False, local=False):
    """Add a setup to this one ("add", or "missing": only names that are not
    here), or make this one the same ("replace"). Without sure it changes
    nothing and says what it would bring."""
    if sure:
        keep(folder)
    mine, left = gather(folder, store._read_to_save if sure else _lenient)
    replace = mode == "replace"
    new, said = _plan(mine, left, theirs, missing=mode == "missing")
    said["left_out"] = sum(map(len, left.values()))
    said["behind"] = _behind(mine, theirs)
    if not sure:
        settings = theirs["settings"]
        said["inside"] = {
            "presets": len(theirs["presets"] or []),
            "prompts": sum(map(len, theirs["prompts"].values())),
            "story": len(theirs["story_prompts"] or {}),
            "looks": len(settings.get("themes", [])), "settings": bool(settings)}
        return said
    if not replace and not said["new"]:
        return dict(said, backup="", prefs=store.load_prefs(folder))
    try:
        backup = _backup(folder, before=True)
    except (OSError, ValueError) as e:
        raise OSError("Your setup could not be backed up first, so nothing was "
                      "changed: %s" % e) from e
    story = None
    if replace:
        none = {"presets": [], "prompts": {}, "settings": {}}
        new, whole = _plan(none, left, theirs, exact=local)
        # yours make room, so looks that could not be added do arrive
        said.update(skipped=whole["skipped"], full=whole["full"])
        if theirs["story_prompts"] is not None:
            story = {k: v for k, v in theirs["story_prompts"].items() if k not in left[STORY]}
            said["skipped"] += len(theirs["story_prompts"]) - len(story)
    try:
        for kind, texts in new["prompts"].items():
            _write_prompts(folder, kind, texts)
        if story:
            _write_prompts(folder, STORY, story)
        if replace:
            if theirs["presets"] is not None:
                store._save_all(folder, new["presets"])
            if theirs["settings"]:
                store.save_prefs(folder, theirs["settings"], backup=False)
            for kind in theirs["prompts"]:
                _remove_others(folder, kind, new["prompts"].get(kind, {}))
            if story is not None:
                _remove_others(folder, STORY, story)
        else:
            if new["presets"]:
                store._save_all(folder, mine["presets"] + new["presets"])
            if new["themes"]:
                store.save_prefs(folder, {"themes": mine["settings"]["themes"] + new["themes"]},
                                 backup=False)
    except Exception as e:
        log.exception("[Nexus] Bringing in a setup stopped halfway")
        raise OSError("Only part of it was saved: %s. To go back, restore the backup of "
                      "%s." % (e, _when(backup))) from e
    return dict(said, backup=_when(backup), prefs=store.load_prefs(folder))
