"""Working folders: made with ordinary permissions, removed afterwards, and
nothing in the pack makes a private one again (issues #71 and #73).

Run: python tests/_work_dirs_test.py
"""

import importlib.util
import os
import re
import stat
import subprocess
import sys
import tempfile
import time

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("work_dirs", os.path.join(PKG, "work_dirs.py"))
wd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wd)


def access(path):
    """A folder's permissions as the system tells them, without its name."""
    if os.name == "nt":
        out = subprocess.run(["icacls", path], capture_output=True, text=True).stdout
        # icacls lines its columns up by the length of the name
        return " ".join(out.replace(path, "").split())
    return stat.S_IMODE(os.stat(path).st_mode)


with tempfile.TemporaryDirectory() as base:
    root = os.path.join(base, "output")
    os.mkdir(root)
    plain = os.path.join(root, "plain")
    os.mkdir(plain)
    a, b = wd.make(root, ".x-"), wd.make(root, ".x-")
    assert a != b and os.path.basename(a).startswith(".x-")
    assert access(a) == access(plain), (access(a), access(plain))
    with wd.folder(root, ".nexus-") as work:
        assert access(work) == access(plain)
        open(os.path.join(work, "clip.mp4"), "w").close()
    assert not os.path.exists(work)

    # the run's own error comes through, and the folder still goes
    try:
        with wd.folder(root, ".nexus-") as work:
            raise RuntimeError("mine")
    except RuntimeError as e:
        assert str(e) == "mine"
    assert not os.path.exists(work)

    # a folder that can't be removed never costs a finished clip
    real, wd.shutil.rmtree = wd.shutil.rmtree, lambda p: (_ for _ in ()).throw(OSError(59, "network"))
    try:
        with wd.folder(root, ".nexus-") as work:
            pass
    finally:
        wd.shutil.rmtree = real

# what a crash left behind: only our own folders, only old ones, no links
with tempfile.TemporaryDirectory() as base:
    root, away = os.path.join(base, "output"), os.path.join(base, "away")
    for path in (root, away):
        os.mkdir(path)
    said = []
    wd.log.warning = wd.log.info = lambda text, *a: said.append(text % a)
    kept = os.path.join(away, "clip.mp4")
    open(kept, "w").close()

    def put(name, days, file=False):
        path = os.path.join(root, name)
        if file:
            open(path, "w").close()
        else:
            os.mkdir(path)
            open(os.path.join(path, "latent"), "w").close()
            os.mkdir(os.path.join(path, "sub"))
        os.utime(path, (time.time() - days * 86400,) * 2)
        return path
    old, other = put(".nexus-0123abcd", 8), put(".nexus-89abcdef", 400)
    stay = [put(".nexus-00000001", 0), put(".nexus-00000002", 2),
            put(".nexus-00000003", -30), put(".nexus-00000004", 99, file=True),
            put(".nexus-0123abcde", 99), put(".nexus-0123abc", 99),
            put(".nexus-0123ABCD" if os.name != "nt" else ".nexus-x", 99),
            put(".nexus-mine", 99), put("x.nexus-0123abcd", 99),
            put(".movie_0123abcd", 99)]
    try:
        # a link inside goes, what it points to stays; a link with the name
        # of a working folder is somebody else's
        try:
            os.symlink(away, os.path.join(old, "link"))
        finally:        # a refused link counts as a change on Windows
            os.utime(old, (time.time() - 8 * 86400,) * 2)
        link = os.path.join(root, ".nexus-00000005")
        os.symlink(away, link)
        os.utime(link, (time.time() - 99 * 86400,) * 2,
                 follow_symlinks=False)
        stay.append(link)
    except (OSError, NotImplementedError):
        pass                            # Windows without the right to
    wd.sweep(root, ".nexus-")
    assert not os.path.exists(old) and not os.path.exists(other)
    assert all(os.path.lexists(p) for p in stay), stay
    assert os.path.exists(kept)
    assert len(said) == 2 and any(old in s for s in said), said
    wd.sweep(os.path.join(base, "gone"), ".nexus-")

    # one that can't be removed is said, and the others still go
    old, other = put(".nexus-0123abcd", 8), put(".nexus-89abcdef", 8)
    real, tries = wd.shutil.rmtree, []

    def once(path):
        tries.append(path)
        if len(tries) == 1:
            raise OSError(13, "in use")
        real(path)
    wd.shutil.rmtree = once
    try:
        wd.sweep(root, ".nexus-")
    finally:
        wd.shutil.rmtree = real
    assert [os.path.exists(p) for p in tries] == [True, False]
    assert sum("by hand" in s for s in said) == 1, said

for name in sorted(os.listdir(PKG)):
    if name.endswith(".py"):
        with open(os.path.join(PKG, name), encoding="utf-8") as f:
            assert not re.search(r"\bmkdtemp\(|\bTemporaryDirectory\(", f.read()), name
print("working folders: ordinary permissions, cleaned up, no private ones left")
sys.exit(0)
