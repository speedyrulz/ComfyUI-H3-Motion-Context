"""Clear latents puts a chain's clips away for 7 days, and Restore brings
them back.

Every clear gets a folder of its own, output/.h3-cleared-<8 hex>:
  cleared.json   which chain, when, how many clips, how big
  files/         what was cleared, laid out as in the chain's folder
A newer clear never removes an older one: only 7 days or Delete now do.

Files are renamed or hard linked, never copied. That keeps their dates,
which is how a finished upscale knows its clip, and it is quick enough to do
while ComfyUI's queue is held. Sizes are counted and files deleted
afterwards (settle, empty).

Every step is noted, so an error puts everything back. cleared.json is
written before the first file moves and a file is always in at least one
place, so after a power cut a second Clear or a Restore goes on from there.

No torch.
"""

import contextlib
import errno
import gc
import logging
import os
import re
import threading
import time
import uuid

from . import work_dirs
from .upscale_plan import CLEARED as PREFIX, read_json, stamp, write_json

log = logging.getLogger("h3_motion_context")

TRASH = PREFIX + "deleted-"     # on its way out; no list shows either
INFO = "cleared.json"
FILES = "files"
DAYS = 7
SLOT_FILE = re.compile(
    r"(?:_\d{5}|_\d{5}_|_clip\d{3})\.safetensors(?:\.tmp)?$")
CLIP_VIDEO = re.compile(r"clip_\d{5}\.mp4")
VIDEO = "video"                 # as in nexus_registry.py and nexus_view.py
TAKES = VIDEO + "/takes"
INDEX = "takes.json"
SERVER = uuid.uuid4().hex       # this run of ComfyUI, for Save Latent's count
_ID = re.compile(re.escape(PREFIX) + "([0-9a-f]{8})")
# Held for renames only. Taken last: ComfyUI's queue, then nexus_view._LOCK,
# then this one.
_LOCK = threading.RLock()
_TIDY = threading.Lock()


def _names(folder):
    try:
        return sorted(os.listdir(folder))
    except (FileNotFoundError, NotADirectoryError):
        return []


def slots(folder):
    """The numbered clips in a chain folder, half written ones left out."""
    return [n for n in _names(folder)
            if SLOT_FILE.search(n) and not n.endswith(".tmp")]


def _at(folder, rel):
    return os.path.join(folder, *rel.split("/"))


def _rel(root, folder):
    return os.path.relpath(os.path.realpath(folder),
                           os.path.realpath(root)).replace(os.sep, "/")


def _indexes(folder):
    found = ("%s/%s/%s" % (TAKES, n, INDEX)
             for n in _names(_at(folder, TAKES)))
    return [rel for rel in found if os.path.isfile(_at(folder, rel))]


def _seen(folder):
    """{path in the chain folder: stamp} of what says which clips it has:
    the latents, the clip videos and every clip's list of takes."""
    rels = slots(folder) + _indexes(folder) + [
        "%s/%s" % (VIDEO, n) for n in _names(_at(folder, VIDEO))
        if CLIP_VIDEO.fullmatch(n)]
    return {rel: stamp(_at(folder, rel)) for rel in rels}


def _clash(a, b):
    """Whether a and b have a different file at the same place."""
    if not os.path.lexists(a) or not os.path.lexists(b):
        return False
    if os.path.isdir(a) != os.path.isdir(b):
        return True
    if os.path.isdir(a):
        return any(_clash(os.path.join(a, n), os.path.join(b, n))
                   for n in _names(a))
    return stamp(a) is None or stamp(a) != stamp(b)


# ---------------------------------------------------------------------------
# moving, with a way back
# ---------------------------------------------------------------------------

def _back(src, dst):
    if os.path.lexists(dst):
        raise FileExistsError("%s is there again" % dst)
    os.replace(src, dst)


def _undo(steps):
    """True when everything is back. What can't go back stays where it is,
    with its cleared.json, so nothing is lost."""
    ok = True
    for step in reversed(steps):
        try:
            step()
        except OSError as e:
            ok = False
            log.warning("h3_motion_context: could not undo one step of "
                        "moving cleared clips (%s).", e)
    return ok


def _mkdir(path, steps):
    if os.path.isdir(path):
        return
    _mkdir(os.path.dirname(path), steps)
    os.mkdir(path)
    steps.append(lambda: os.rmdir(path))


def _rmdir(path, steps):
    """Only when nothing is left in it."""
    try:
        os.rmdir(path)
    except OSError:
        return
    steps.append(lambda: os.mkdir(path))


def _move(src, dst, steps, left, *, link=True, must=False):
    """Moves src to dst and never over another file. A folder Windows won't
    rename is moved item by item. A file in use is hard linked across and
    the original stays, listed in left. link: whether that will do. must:
    raise when a file can be neither moved nor linked, instead of leaving
    it."""
    both = os.path.lexists(dst)
    if not both:
        try:
            os.replace(src, dst)
            steps.append(lambda: _back(dst, src))
            return
        except OSError:
            if not os.path.lexists(src):
                raise
    if os.path.isdir(src) and not os.path.islink(src):
        _mkdir(dst, steps)
        for name in _names(src):
            _move(os.path.join(src, name), os.path.join(dst, name), steps,
                  left, link=link, must=must)
        _rmdir(src, steps)
        return
    gc.collect()            # a loader may still have the file mapped
    if both:
        if _clash(src, dst):
            raise FileExistsError("%s is there already."
                                  % os.path.basename(dst))
        try:                # the original of one that was linked
            os.remove(src)
            steps.append(lambda: os.link(dst, src))
        except OSError:
            if not link:
                raise
            left.append(src)
        return
    try:
        os.replace(src, dst)
        steps.append(lambda: _back(dst, src))
        return
    except OSError as e:
        if e.errno == errno.EXDEV:      # a folder mounted inside output
            raise ValueError(
                "This chain's folder is on another drive than the output "
                "folder, so its clips can't be put away or restored. To "
                "clear them, delete the files by hand.") from None
        if not link:
            raise
    try:
        os.link(src, dst)
        steps.append(lambda: os.remove(dst))
    except (OSError, AttributeError):
        if must:
            raise
    left.append(src)


# ---------------------------------------------------------------------------
# the folders of a chain
# ---------------------------------------------------------------------------

def _holds(path):
    return any(names for _, _, names in os.walk(os.path.join(path, FILES)))


def _count(path):
    """Clips in a folder of cleared files. Without latents, its low-res
    videos or its takes say how many."""
    files = os.path.join(path, FILES)
    return (len(slots(files))
            or sum(1 for n in _names(_at(files, VIDEO))
                   if CLIP_VIDEO.fullmatch(n))
            or len(_indexes(files)))


def _all(root):
    for name in _names(root):
        if _ID.fullmatch(name):
            path = os.path.join(root, name)
            info = read_json(os.path.join(path, INFO))
            if isinstance(info, dict) and isinstance(info.get("when"),
                                                     (int, float)):
                yield path, info


def kept(root, folder):
    """The chain's cleared clips, newest first: [(folder, cleared.json)]."""
    want = os.path.normcase(_rel(root, folder))
    found = [(path, info) for path, info in _all(root)
             if os.path.normcase(str(info.get("folder"))) == want
             and _holds(path)]
    return sorted(found, key=lambda x: x[1]["when"], reverse=True)


def newest(root, folder):
    """What Restore would bring back, for the panels, or None. older: the
    clears before it that are kept too."""
    found = kept(root, folder)
    if not found:
        return None
    path, info = found[0]
    sizes = [i.get("bytes") for _, i in found[1:]]
    clips = info.get("clips") if info.get("finished") else None
    return {"id": _ID.fullmatch(os.path.basename(path))[1],
            "clips": _count(path) if clips is None else clips,
            "when": info["when"], "bytes": info.get("bytes"),
            "until": info["when"] + DAYS * 86400.0,
            "older": {"count": len(sizes),
                      "bytes": None if None in sizes else sum(sizes)}}


def _pick(root, folder, which):
    """The newest. which: the one the panel showed, which has to be it."""
    found = kept(root, folder)
    if not found:
        raise ValueError("Nothing was cleared from output/%s in the last %d "
                         "days." % (_rel(root, folder), DAYS))
    path, info = found[0]
    if which is not None and os.path.basename(path) != PREFIX + str(which):
        raise ValueError("The cleared clips of this chain have changed. Look "
                         "again, then click once more.")
    return path, info


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------

class _Bag:
    """One clear. move() makes the folder the first time there is something
    to put in it."""

    def __init__(self, root, folder, more):
        self.root, self.folder = root, os.path.realpath(folder)
        self.slots = slots(self.folder)
        self.seen = _seen(self.folder)
        self.steps, self.left = [], []
        self.path, self.info = None, {}
        # A clear that was cut off is added to, and so is the last one when
        # only what it left behind goes now. Not when the same place has
        # another file by now: that is another clip.
        self.add = next(iter(kept(root, folder)), None)
        if self.add and (
                (self.add[1].get("finished") and self.slots)
                or any(_clash(_at(self.folder, rel),
                              _at(os.path.join(self.add[0], FILES), rel))
                       for rel in [*self.slots, *more])):
            self.add = None

    def _write(self, info):
        write_json(os.path.join(self.path, INFO), info)

    def _open(self):
        if self.add:
            self.path, old = self.add
            self.info = dict(old, seen=dict(old.get("seen") or {},
                                            **self.seen))
            self.steps.append(lambda: self._write(old))
        else:
            self.path = work_dirs.make(self.root, PREFIX)
            self.info = {"version": 1, "folder": _rel(self.root, self.folder),
                         "seen": self.seen}
            files = os.path.join(self.path, FILES)
            self.steps.append(self._unmake)
            os.mkdir(files)
        self.info.update(finished=False, when=time.time(), bytes=None)
        self._write(self.info)

    def _unmake(self):
        if os.path.isdir(os.path.join(self.path, FILES)):
            os.rmdir(os.path.join(self.path, FILES))    # never with files in
        for name in (INFO, INFO + ".tmp"):
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(self.path, name))
        os.rmdir(self.path)

    def move(self, rel, strict=False):
        """Puts rel away. strict: an error when it can't leave the chain.
        How many of its files were in use and stay."""
        src, had = _at(self.folder, rel), len(self.left)
        if not os.path.lexists(src):
            return 0
        if self.path is None:
            self._open()
        dst = _at(os.path.join(self.path, FILES), rel)
        _mkdir(os.path.dirname(dst), self.steps)
        _move(src, dst, self.steps, self.left, link=not strict, must=strict)
        return len(self.left) - had

    def rmdir(self, rel):
        _rmdir(_at(self.folder, rel), self.steps)

    def saved(self, count):
        """Save Latent's count from before this clear (nodes._CLEARED). Of
        two clears in one folder neither count is right for both."""
        old = self.add[1].get("server") if self.add else None
        self.info.update(server=SERVER, count=None if old == SERVER else count)

    def finish(self):
        if self.path is None:
            return
        if not _holds(self.path):       # everything was in use
            self.undo()
            return
        self.info.update(finished=True, clips=_count(self.path))
        self._write(self.info)

    def undo(self):
        _undo(self.steps)
        self.steps = []


@contextlib.contextmanager
def clearing(root, folder, more=()):
    """One clear of a chain folder, all or nothing. more: what goes besides
    the latents, as paths inside the folder."""
    with _LOCK:
        bag = _Bag(root, folder, more)
        try:
            yield bag
            bag.finish()
        except BaseException:
            bag.undo()
            raise


# ---------------------------------------------------------------------------
# restore and delete
# ---------------------------------------------------------------------------

def _news(path, info, folder):
    """Whether the chain folder has clips made since. What was there when
    the clips were cleared, and stayed, is not new."""
    files, had = os.path.join(path, FILES), info.get("seen") or {}
    whole = os.path.isdir(_at(files, VIDEO))
    for rel, now in _seen(folder).items():
        if ("/" not in rel or whole) and now != had.get(rel) \
                and now != stamp(_at(files, rel)):
            return True
    return _clash(files, folder)


def _beside(root, path, info, folder):
    """A free folder next to the chain's. One that a cut off Restore had
    begun is used again."""
    old = info.get("to")
    if isinstance(old, str) and os.path.dirname(old) == os.path.dirname(
            _rel(root, folder)):
        old = _at(os.path.realpath(root), old)
        if not _news(path, info, old):
            return old
    n, new = 2, folder + "_restored"
    while os.path.lexists(new):
        n, new = n + 1, "%s_restored_%d" % (folder, n)
    return new


def _aim(root, path, info, to, steps):
    """Picking a take writes over the clip its list names (nexus_view
    pick_take). In a chain of another name that would be a new clip of the
    old chain, so the lists are changed before anything is moved."""
    here = info["to"] = _rel(root, to)
    for rel in _indexes(os.path.join(path, FILES)):
        index = _at(os.path.join(path, FILES), rel)
        data = read_json(index)
        slot = data.get("slot") if isinstance(data, dict) else None
        if not isinstance(slot, str) or not slot:
            continue
        where, _, name = slot.rpartition("/")
        if where == here or (here == info["folder"] and not where.startswith(
                here + "_restored")):       # from a Restore that was cut off
            continue
        steps.append(_remember(index))
        write_json(index, dict(data, slot="%s/%s" % (here, name)))
        info["seen"] = dict(info.get("seen") or {}, **{rel: stamp(index)})


def _remember(path):
    """An undo step that writes a small file back as it is now."""
    with open(path, "rb") as f:
        data = f.read()
    st = os.stat(path)

    def put_back():
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.utime(path + ".tmp", ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(path + ".tmp", path)
    return put_back


def _claim(path, steps):
    """A new name for the folder while it is restored: a second ComfyUI with
    the same output folder then finds nothing to restore."""
    new = os.path.join(os.path.dirname(path), PREFIX + uuid.uuid4().hex[:8])
    try:
        os.replace(path, new)
    except FileNotFoundError:
        raise ValueError("These clips were just restored or deleted.") \
            from None
    except OSError:
        return path                     # something in it is in use
    steps.append(lambda: _back(new, path))
    return new


def _retire(path):
    """Takes a folder off the list in one step. empty() deletes it."""
    try:
        os.replace(path, os.path.join(os.path.dirname(path),
                                      TRASH + uuid.uuid4().hex[:8]))
    except FileNotFoundError:
        pass                            # another ComfyUI was faster
    except OSError:                     # in use: it goes with its 7 days
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(path, INFO))


def restore(root, folder, which=None):
    """Brings back the chain's last clear, all or nothing. Into its own
    folder, or beside it when new clips were made there. {"folder": where
    they are now, "beside", "clips", "slots": latents, "last": the highest
    clip number, "count": for Save Latent, or None}"""
    with _LOCK:
        folder = os.path.realpath(folder)
        path, info = _pick(root, folder, which)
        first, steps, left = dict(info), [], []
        clips = _count(path)
        try:
            path = _claim(path, steps)
            files = os.path.join(path, FILES)
            beside = _news(path, info, folder)
            to = _beside(root, path, info, folder) if beside else folder
            steps.append(lambda: write_json(os.path.join(path, INFO), first))
            _aim(root, path, info, to, steps)
            # also gives the folder a new date, so no clean-up takes it now
            write_json(os.path.join(path, INFO), info)
            n = len(slots(files))
            _mkdir(to, steps)
            for name in _names(files):
                _move(os.path.join(files, name), os.path.join(to, name),
                      steps, left, must=True)
        except BaseException:
            _undo(steps)
            raise
        try:
            _retire(path)
        except OSError as e:
            log.warning("h3_motion_context: could not remove %s (%s).", path,
                        e)
        log.info("h3_motion_context: restored %d cleared clip(s) to %s",
                 clips, to)
        same = not beside and info.get("server") == SERVER
        numbers = [int(m[1]) for m in map(re.compile(
            r"_(?:clip)?(\d{3,5})\.safetensors$").search, slots(to)) if m]
        return {"folder": _rel(root, to), "beside": beside, "clips": clips,
                "slots": n, "last": max(numbers, default=0),
                "count": info.get("count") if same else None}


def forget(root, folder, which=None):
    """Delete now: the chain's last clear, for good."""
    with _LOCK:
        path, info = _pick(root, folder, which)
        clips = _count(path)
        _retire(path)
    return {"clips": clips, "bytes": info.get("bytes")}


# ---------------------------------------------------------------------------
# afterwards, with no lock of ComfyUI's held
# ---------------------------------------------------------------------------

def _size(folder):
    """Bytes on disk. A take and the chain's own file are often one file
    with two names, which counts once."""
    seen = {}
    for here, _, names in os.walk(folder):
        for name in names:
            try:
                st = os.lstat(os.path.join(here, name))
            except OSError:
                continue
            seen[(st.st_dev, st.st_ino)] = st.st_size
    return sum(seen.values())


def measure(root):
    """Writes the size of every clear that has none yet. Counted once, not
    each time a panel asks: there can be thousands of files."""
    for path, info in list(_all(root)):
        if not info.get("finished") or info.get("bytes") is not None:
            continue
        size = _size(os.path.join(path, FILES))
        try:
            with _LOCK:
                now = read_json(os.path.join(path, INFO))
                if now.get("when") == info["when"] and now.get("finished"):
                    write_json(os.path.join(path, INFO), dict(now, bytes=size))
        except OSError as e:
            log.warning("h3_motion_context: could not note the size of %s "
                        "(%s).", path, e)


def empty(root):
    """Deletes what is older than 7 days, and what was taken off the list.
    An old folder is first renamed under the lock, so a Restore never loses
    the folder it is working on."""
    with _TIDY:
        for name in _names(root):
            path = os.path.join(root, name)
            try:
                if not _ID.fullmatch(name) or os.path.islink(path):
                    continue
                with _LOCK:
                    if time.time() - os.lstat(path).st_mtime \
                            > DAYS * 86400.0:
                        os.replace(path, os.path.join(
                            root, TRASH + uuid.uuid4().hex[:8]))
            except OSError:
                continue
        work_dirs.sweep(root, TRASH, float("-inf"), "with cleared clips")


def tidy(root, count=False):
    """empty(), beside everything else. count: measure() first."""
    def work():
        try:
            if count:
                measure(root)
            empty(root)
        except Exception as e:          # never worth an error of its own
            log.warning("h3_motion_context: could not clean up cleared "
                        "clips (%s).", e)
    threading.Thread(target=work, name="h3-cleared", daemon=True).start()


def settle(root):
    """After a clear: its size now, the old ones in the background."""
    measure(root)
    tidy(root)
