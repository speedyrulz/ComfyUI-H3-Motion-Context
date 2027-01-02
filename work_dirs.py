"""Working folders made with ordinary folder permissions.

Python's own tempfile folders are private to the user running ComfyUI. On
Windows (Python 3.12.4 and newer) that is written into the folder's access
list, everything made inside inherits it, and a finished clip moved or
linked out of the folder keeps it: other users of the computer can't open
the clip. On a network drive the folder can even lock out the program that
made it. A plain os.mkdir takes the permissions of the folder it is in.

Standard library only.
"""

import contextlib
import logging
import os
import re
import shutil
import stat
import time
import uuid

log = logging.getLogger("h3_motion_context")

# Seconds before a folder counts as left behind. Nothing works in one for
# days, also not another ComfyUI with the same output folder.
LEFT = 7 * 86400.0


def make(parent, prefix):
    """A new, empty folder in `parent` with a name nothing else has."""
    for _ in range(100):
        path = os.path.join(parent, prefix + uuid.uuid4().hex[:8])
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            continue
    raise FileExistsError("Could not make a working folder in %s" % parent)


@contextlib.contextmanager
def folder(parent, prefix):
    """make(), removed again afterwards. A folder that can't be removed is
    logged, never raised: by then the work in it is done, or has failed
    with an error of its own worth seeing."""
    path = make(parent, prefix)
    try:
        yield path
    finally:
        try:
            shutil.rmtree(path)
        except OSError as e:
            log.warning("Could not remove the working folder %s (%s). It can "
                        "be deleted by hand.", path, e)


def sweep(parent, prefix, age=LEFT,
          why="left behind by a run that was cut off"):
    """Removes the folders of make() that a crash or a power cut left in
    `parent`: only real folders with exactly such a name, and only when
    nothing was put in them for `age` seconds. Links are not followed.
    why: for the log."""
    ours = re.compile(re.escape(prefix) + "[0-9a-f]{8}")
    try:
        names = [n for n in os.listdir(parent) if ours.fullmatch(n)]
    except OSError:
        return
    for name in names:
        path = os.path.join(parent, name)
        try:
            st = os.lstat(path)
            if not stat.S_ISDIR(st.st_mode) \
                    or time.time() - st.st_mtime <= age:
                continue
            shutil.rmtree(path)     # refuses a Windows junction
        except FileNotFoundError:
            continue                # another ComfyUI was faster
        except OSError as e:
            log.warning("Could not remove the old working folder %s (%s). It "
                        "can be deleted by hand.", path, e)
        else:
            log.info("Removed the working folder %s, %s.", path, why)
