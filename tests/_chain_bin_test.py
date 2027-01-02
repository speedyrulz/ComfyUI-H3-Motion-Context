"""Clear latents and Restore (chain_bin.py) on real files: what comes back,
what is never overwritten, and what an error or a power cut halfway leaves.

nodes.py and nexus_view.py are the real ones. No ComfyUI, no torch.

    python tests/_chain_bin_test.py
"""

import asyncio
import errno
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import types
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.realpath(tempfile.mkdtemp(prefix="h3bin_"))
OUT = os.path.join(ROOT, "output")
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" %s" % (detail,) if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def stub(name, **attrs):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__dict__.update(attrs)


def save_path(prefix, root, *size):
    sub, _, name = prefix.replace("\\", "/").rpartition("/")
    return os.path.join(root, *sub.split("/")), name, 1, sub, prefix


stub("folder_paths", get_output_directory=lambda: OUT, get_save_image_path=save_path,
     get_input_directory=lambda: ROOT, get_temp_directory=lambda: ROOT)
stub("torch")
stub("safetensors")
stub("safetensors.torch", load_file=None, save_file=None)
stub("bin_pkg")
sys.modules["bin_pkg"].__path__ = [HERE]
stub("bin_pkg.layout_contract", ensure=None, is_checked=None)
import bin_pkg.chain_bin as B            # noqa: E402
import bin_pkg.nexus_view as V           # noqa: E402
import bin_pkg.nodes as N                # noqa: E402
import bin_pkg.upscale_plan as P         # noqa: E402

CHAIN = "film/scene"
DIR = os.path.join(OUT, "Nexus", "film", "scene")
LATENT = "clip_%05d.safetensors"
B.tidy = lambda root, count=False: B.empty(root)     # not in the background here
ticks = [1_700_000_000_000_000_000]


def put(path, data):
    """A new file, swapped in the way Save Latent does, with its own date."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".w", "wb") as f:
        f.write(data)
    ticks[0] += 1_000_000_007
    os.utime(path + ".w", ns=(ticks[0], ticks[0]))
    os.replace(path + ".w", path)


def tree(folder):
    """{path: (bytes, date)} of every file."""
    got = {}
    for here, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(here, name)
            with open(path, "rb") as f:
                got[os.path.relpath(path, folder).replace(os.sep, "/")] = (
                    f.read(), os.stat(path).st_mtime_ns)
    return got


def put_away(path):
    """A folder of cleared clips; its own record may have a new date."""
    got = tree(path)
    got["cleared.json"] = got["cleared.json"][0]
    return got


def everything(folder):
    return sorted(d for _, d in tree(folder).items())


def clip(k, text, chain=CHAIN):
    """One run of a Nexus clip: its latent, its video and a take of both."""
    folder = os.path.join(OUT, "Nexus", *chain.split("/"))
    slot, video = os.path.join(folder, LATENT % k), V.clip_video(chain, k)
    put(slot, b"latent " + text)
    put(video, b"video " + text)
    put(V.join_path(video), b"join " + text)
    return V.record_take(chain, k, slot, video)


def film():
    """Two clips, the first with a parked upscale of its other take."""
    wipe()
    clip(1, b"one")
    put(os.path.join(V.upscale_dir(CHAIN, 1), "frames", "f_0.png"), b"old frame")
    clip(1, b"one again")
    clip(2, b"two")
    put(os.path.join(V.upscale_dir(CHAIN, 1), "latent.safetensors"), b"big")
    put(os.path.join(DIR, "hero.safetensors"), b"named by hand")
    return tree(DIR)


def wipe():
    for path in os.listdir(OUT):
        shutil.rmtree(os.path.join(OUT, path))


def bags():
    return sorted(n for n in os.listdir(OUT) if B._ID.fullmatch(n))


def restore(chain=CHAIN):
    return V.restore_chain(chain, B.newest(OUT, os.path.join(OUT, "Nexus", *chain.split("/")))["id"])


def saved(folder="Nexus/film/scene"):
    """Save Latent's answer for ComfyUI's cache."""
    return N.MiniMaxH3MotionContextSaveLatent.IS_CHANGED(filename_prefix=folder + "/clip")


def refused(work, error=ValueError):
    try:
        work()
    except error as e:
        return str(e)
    return ""


def round_trip():
    before, count = film(), saved()
    source = P.stamp(os.path.join(DIR, LATENT % 1))
    got = V.clear_chain(CHAIN)
    left = tree(DIR)
    check("Clear takes the latents, takes and videos, and says how many",
          got == {"slots": 2, "removed": 2, "videos": 2, "locked": 0}
          and sorted(left) == ["hero.safetensors", "upscale/clip_00001/latent.safetensors"],
          (got, sorted(left)))
    check("the next run saves its clip", saved() != count)
    last = V.cleared(CHAIN)
    want = sum({d: len(d[0]) for n, d in before.items() if n not in left}.values())
    check("the panel is told the clips, the day and the size, each file once",
          last["clips"] == 2 and last["bytes"] == want
          and last["until"] - last["when"] == 7 * 86400
          and last["older"] == {"count": 0, "bytes": 0}, (last, want))
    check("a put away chain is in no list",
          [c["path"] for c in P.list_chains(OUT)] == [])
    check("nor are its videos", V.list_output_videos() == [])
    got = restore()
    check("Restore brings back every byte and every date",
          tree(DIR) == before and got == {"chain": CHAIN, "beside": False, "clips": 2,
                                          "slots": 2, "last": 2}, got)
    check("a finished upscale is still current", P.stamp(os.path.join(DIR, LATENT % 1)) == source)
    check("and the unchanged clip is not saved again, which would make it old", saved() == count)
    check("nothing is left to restore", V.cleared(CHAIN) is None and bags() == [])
    check("and Restore says so", "Nothing was cleared" in refused(lambda: V.restore_chain(CHAIN)))
    check("another chain has nothing to restore either", V.cleared("other") is None)


def every_clear_is_kept():
    wipe()
    start = saved()
    clip(1, b"good one")
    clip(2, b"good two")
    good = tree(DIR)
    V.clear_chain(CHAIN)
    middle = saved()
    clip(1, b"a test")
    test = tree(DIR)
    V.clear_chain(CHAIN)
    last = V.cleared(CHAIN)
    check("a second clear does not remove the first", len(bags()) == 2
          and last["clips"] == 1 and last["older"]["count"] == 1
          and last["older"]["bytes"] > 0, last)
    after = saved()
    check("each clear gives Save Latent a new number", len({start, middle, after}) == 3)
    check("only the newest can be asked for",
          "have changed" in refused(lambda: V.restore_chain(CHAIN, bags()[0][-8:]
              if bags()[0][-8:] != last["id"] else bags()[1][-8:])))
    restore()
    check("Restore brings back the newest", tree(DIR) == test and saved() == middle, saved())
    V.clear_chain(CHAIN)
    check("cleared once more: a number never used before",
          saved() not in (start, middle, after))
    V.forget_cleared(CHAIN, V.cleared(CHAIN)["id"])
    check("Delete now deletes that one; the one before is offered",
          V.cleared(CHAIN)["clips"] == 2 and len(bags()) == 1)
    restore()
    check("the older clear comes back whole, and its clips count as saved",
          tree(DIR) == good and saved() == start, saved())
    V.clear_chain(CHAIN)
    check("a clear after that: not one of the numbers of the test clip",
          saved() not in (start, middle, after))
    # ComfyUI was started again: what it has cached since is not these clips
    path = os.path.join(OUT, bags()[0], "cleared.json")
    info = P.read_json(path)
    P.write_json(path, dict(info, server="an earlier run"))
    now = saved()
    restore()
    check("after a restart: a number of its own", saved() not in (start, now))


def new_clips():
    film()
    V.clear_chain(CHAIN)
    clip(1, b"new one")
    new, count = tree(DIR), saved()
    got = restore()
    beside = DIR + "_restored"
    check("with new clips the old ones come back beside them",
          got["beside"] and got["chain"] == CHAIN + "_restored" and tree(DIR) == new
          and saved() == count, got)
    there = tree(beside)
    check("all of them, takes and parked upscale too",
          there[LATENT % 1][0] == b"latent one again" and there[LATENT % 2][0] == b"latent two"
          and "video/takes/clip_00001/take_001.upscale/frames/f_0.png" in there, sorted(there))
    V.pick_take(CHAIN + "_restored", 1, 1)
    check("picking a take there leaves the new clip alone", tree(DIR) == new
          and tree(beside)[LATENT % 1][0] == b"latent one")
    V.clear_chain(CHAIN)
    clip(1, b"newer")
    check("the next one gets the next name", restore()["chain"] == CHAIN + "_restored_2")
    film()
    V.clear_chain(CHAIN)
    join = V.join_path(V.clip_video(CHAIN, 2))
    put(join, b"another sound")
    check("any other file in a cleared one's place: beside it too", restore()["beside"]
          and len(tree(os.path.join(DIR, "video"))) == 1)
    # the same clip number, and nothing else
    wipe()
    for k in (1, 2):
        put(os.path.join(OUT, "plain", LATENT % k), b"%d" % k)
    N._clear_clip_slots("plain")
    put(os.path.join(OUT, "plain", LATENT % 1), b"1")
    got = N._restore_clip_slots("plain")
    check("a clip made again counts as new even with the same size",
          got["folder"] == "plain_restored" and sorted(tree(os.path.join(OUT, "plain"))) == [LATENT % 1]
          and len(tree(os.path.join(OUT, "plain_restored"))) == 2, got)


def chain_node():
    before = film()
    check("the Chain node clears the latents of a Nexus chain",
          N._clear_clip_slots("Nexus/film/scene") == 2
          and len(before) - len(tree(DIR)) == 2)
    got = N._restore_clip_slots("Nexus/film/scene")
    check("and restores them in place, takes or not", not got["beside"] and tree(DIR) == before, got)
    N._clear_clip_slots("Nexus/film/scene")
    V.delete_take(CHAIN, 1, 1)
    check("also when a take was deleted since", not N._restore_clip_slots("Nexus/film/scene")["beside"])
    before = film()
    N._clear_clip_slots("Nexus/film/scene")
    V.clear_chain(CHAIN)
    check("Nexus then adds the rest to the same clear", len(bags()) == 1
          and V.cleared(CHAIN)["clips"] == 2 and V.cleared(CHAIN)["bytes"] > 0)
    shutil.rmtree(DIR)          # by hand
    restore()
    del before["hero.safetensors"], before["upscale/clip_00001/latent.safetensors"]
    check("Restore makes the chain's folder again", tree(DIR) == before)
    for path in ("..", "", OUT, "Nexus/film/scene/" + LATENT % 1):
        check("Restore refuses %r" % os.path.basename(path),
              refused(lambda: N._restore_clip_slots(path)))


def in_use(bad):
    """Windows: what is open can't be renamed, and a folder with it neither."""
    def no(real):
        def tried(path, *a, **k):
            if bad(str(path)):
                raise PermissionError("in use")
            return real(path, *a, **k)
        return tried
    return (patch.object(os, "replace", no(os.replace)), patch.object(os, "remove", no(os.remove)))


def locked():
    before = film()
    video = V.clip_video(CHAIN, 2)
    frame = "take_001.upscale%sframes%sf_0.png" % (os.sep, os.sep)

    def bad(path):
        path = os.path.join(path, "")[:-1]
        return path.startswith(DIR) and (
            path == video or path.endswith(frame)
            or any(x.startswith(path + os.sep) for x in (
                video, os.path.join(V.takes_dir(CHAIN, 1), frame))))
    one, two = in_use(bad)
    with one, two:
        got = V.clear_chain(CHAIN)
    left = sorted(tree(DIR))
    check("files in use stay and are counted", got["locked"] == 2 and got["videos"] == 1
          and "video/clip_00002.mp4" in left and len(left) == 4, (got, left))
    got = V.clear_chain(CHAIN)
    check("the next Clear only tidies them up", got["videos"] == 1 and got["locked"] == 0
          and len(bags()) == 1 and len(tree(DIR)) == 2, (got, tree(DIR).keys()))
    restore()
    check("they were put away all the same", tree(DIR) == before)
    with one, two:
        V.clear_chain(CHAIN)
    got = restore()
    check("Restore takes the original of a file in use for what it is",
          not got["beside"] and tree(DIR) == before, got)
    # a disk without hard links
    with one, two, patch.object(os, "link", side_effect=OSError("no links")):
        got = V.clear_chain(CHAIN)
    check("without hard links they stay, as before", got["locked"] == 2)
    got = restore()
    check("and do not count as new clips", not got["beside"] and tree(DIR) == before, got)
    one, two = in_use(lambda path: path.startswith(DIR) and path.endswith(LATENT % 2))
    count = saved()
    with one, two:
        said = refused(lambda: V.clear_chain(CHAIN), PermissionError)
    check("a latent in use: nothing is cleared at all", said and tree(DIR) == before
          and bags() == [] and saved() == count, said)
    # what was cleared is in use when it comes back
    V.clear_chain(CHAIN)
    one, two = in_use(lambda path: B.PREFIX in path and (
        path.endswith(LATENT % 1) or B._ID.fullmatch(os.path.basename(path))))
    with one, two:
        restore()
    check("Restore links what it can't move", tree(DIR) == before and V.cleared(CHAIN) is None)


def other_drive():
    """The chain's folder is a drive mounted inside output."""
    real = os.replace

    def replace(src, dst):
        if str(src).startswith(DIR) != str(dst).startswith(DIR):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(src, dst)
    before = film()
    with patch.object(os, "replace", replace):
        said = refused(lambda: V.clear_chain(CHAIN))
    check("a chain on another drive: said plainly, and nothing is cleared",
          "another drive" in said and tree(DIR) == before and bags() == [], said)
    for k in (1, 2):
        os.remove(os.path.join(DIR, LATENT % k))
    before = tree(DIR)
    with patch.object(os, "replace", replace):
        said = refused(lambda: V.clear_chain(CHAIN))
    check("also without latents, where nothing is in use",
          "another drive" in said and tree(DIR) == before and bags() == [], said)


def half_written():
    wipe()
    put(os.path.join(OUT, "half", LATENT % 1 + ".tmp"), b"half")
    got = N._clear_clip_slots("half")
    check("a half written clip goes, and is no clip Restore could bring back",
          got == 0 and tree(OUT) == {}, (got, tree(OUT)))


class Cut(BaseException):
    """The moment the power goes, or an error nobody expected."""


def cut_at(n):
    """Every call that changes the disk counts; the nth one fails."""
    seen = [0]

    def watch(real):
        def call(*a, **k):
            seen[0] += 1
            if seen[0] == n:
                raise Cut()
            return real(*a, **k)
        return call
    ps = [patch.object(os, name, watch(getattr(os, name)))
          for name in ("replace", "link", "mkdir", "rmdir", "remove", "utime")]

    class All:
        def __enter__(self):
            for p in ps:
                p.__enter__()

        def __exit__(self, *e):
            for p in reversed(ps):
                p.__exit__(*e)
            return False
    return All()


def each_cut(work):
    """Runs work with a cut at its 1st, 2nd... step until it gets through."""
    for n in range(1, 500):
        try:
            with patch.object(B, "settle"), patch.object(B, "tidy"), cut_at(n):
                work()
            return
        except Cut:
            yield n


def halfway():
    """Windows renames nothing whole here, so there are many steps."""
    whole = patch.object(B, "_undo", lambda steps: True)
    takes = os.path.join("video", "takes")
    slow = in_use(lambda path: path.endswith(("video", takes)))[0]

    before, count, n, bad = film(), saved(), 0, []
    with slow:
        for n in each_cut(lambda: V.clear_chain(CHAIN)):
            if tree(DIR) != before or bags() or saved() != count:
                bad.append(n)
    check("an error at any of %d steps of Clear puts everything back" % n, n > 8 and not bad, bad)
    path = os.path.join(OUT, bags()[0])
    away, bad = put_away(path), []
    with slow:
        for n in each_cut(restore):
            if not V.cleared(CHAIN):    # all back; only the empty folder is left
                break
            if put_away(path) != away or len(tree(DIR)) != 2:
                bad.append(n)
    check("and at any of %d steps of Restore" % n, n > 8 and not bad and tree(DIR) == before, bad)
    clear_new = lambda: (film(), V.clear_chain(CHAIN), clip(1, b"new"))  # noqa: E731
    clear_new()
    path, new, bad = os.path.join(OUT, bags()[0]), tree(DIR), []
    away = put_away(path)
    with slow:
        for n in each_cut(restore):
            if not V.cleared(CHAIN):    # all back; only the empty folder is left
                break
            if put_away(path) != away or tree(DIR) != new or os.path.exists(DIR + "_restored"):
                bad.append(n)
    check("and at any of %d steps beside new clips" % n, n > 8 and not bad, bad)

    # the same, but the power is gone: nothing is put back
    def after_cut(name, make, work, mend, good):
        bad, n = [], 1
        while n < 500:
            make()
            try:
                with slow, whole, patch.object(B, "settle"), patch.object(B, "tidy"), cut_at(n):
                    work()
                break
            except Cut:
                pass
            try:
                mend()
                if not good():
                    bad.append(n)
            except Exception as e:
                bad.append((n, repr(e)))
            n += 1
        check("power cut at any of %d steps of %s" % (n - 1, name), n > 9 and not bad, bad)

    want = everything(DIR) if film() else None

    def all_back():
        for _ in range(3):
            if V.cleared(CHAIN):
                restore()

    def again():
        V.clear_chain(CHAIN)
        if V.cleared(CHAIN)["older"]["count"]:
            raise AssertionError("the second half is not with the first")
        all_back()
    whole_again = lambda: tree(DIR) == state[0] and not V.cleared(CHAIN)  # noqa: E731
    state = [None]

    def make():
        state[0] = film()
    after_cut("Clear, then Restore", make, lambda: V.clear_chain(CHAIN), all_back, whole_again)
    after_cut("Clear, then Clear and Restore", make, lambda: V.clear_chain(CHAIN), again, whole_again)

    def made_away():
        make()
        V.clear_chain(CHAIN)
    after_cut("Restore, then Restore", made_away, restore, all_back, whole_again)

    def both():
        old = tree(DIR + "_restored")
        return (tree(DIR) == state[0] and len(old) == len(want) - 2
                and not V.cleared(CHAIN) and not os.path.exists(DIR + "_restored_2")
                and all(json.loads(v[0])["slot"].startswith("Nexus/film/scene_restored/")
                        for k, v in old.items() if k.endswith("takes.json")))

    def made_new():
        clear_new()
        state[0] = tree(DIR)
    after_cut("Restore beside new clips", made_new, restore, all_back, both)


def time_up():
    wipe()
    slot = os.path.join(OUT, "old", LATENT % 1)
    put(slot, b"x")
    N._clear_clip_slots("old")
    B.measure(OUT)
    path = os.path.join(OUT, bags()[0])
    other = os.path.join(OUT, B.PREFIX + "my own")
    os.mkdir(other)
    week = time.time() - 7 * 86400
    os.utime(other, (week - 99, week - 99))
    os.utime(path, (week + 600, week + 600))
    B.empty(OUT)
    check("kept until 7 days are over", os.path.isdir(path))
    os.utime(path, (week - 60, week - 60))
    with patch.object(os, "replace", side_effect=PermissionError), patch.object(
            os, "link", side_effect=PermissionError):
        refused(lambda: N._restore_clip_slots("old"), PermissionError)
    B.empty(OUT)
    check("a Restore that did not work gives it 7 more days", os.path.isdir(path))
    os.utime(path, (week - 60, week - 60))
    with B._LOCK:               # a Restore is at work
        t = threading.Thread(target=B.empty, args=(OUT,))
        t.start()
        t.join(0.3)
        check("a Restore on the last day is not disturbed", os.path.isdir(path) and t.is_alive())
    t.join()
    check("then it is deleted, and nothing with another name",
          sorted(os.listdir(OUT)) == [os.path.basename(other), "old"], os.listdir(OUT))
    os.rmdir(other)
    put(slot, b"y")
    N._clear_clip_slots("old")
    check("no size yet", B.newest(OUT, os.path.dirname(slot))["bytes"] is None)
    B.forget(OUT, os.path.dirname(slot))
    check("Delete now takes it off the list at once", B.newest(OUT, os.path.dirname(slot)) is None)
    B.empty(OUT)
    check("and then off the disk", os.listdir(OUT) == ["old"])


def over_http():
    """Nexus's routes, and the blank story file that goes with a clear."""
    try:
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
    except ImportError:
        print("SKIP the routes: aiohttp missing")
        return
    running = []
    queue = types.SimpleNamespace(get_current_queue=lambda: (running, []))
    stub("server", PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(
        routes=web.RouteTableDef(), prompt_queue=queue)))
    import bin_pkg.nexus_story as story
    import bin_pkg.routes_nexus as rn
    before = film()

    async def run():
        rn.register_nexus_routes()
        app = web.Application()
        app.add_routes(sys.modules["server"].PromptServer.instance.routes)
        async with TestClient(TestServer(app)) as c:
            async def post(path, site="same-origin", **body):
                r = await c.post(rn.PREFIX + path, json=body, headers={"Sec-Fetch-Site": site})
                return r.status, (await r.json())

            async def shown():
                r = await c.get(rn.PREFIX + "/chain", params={"name": CHAIN})
                return (await r.json())["cleared"]
            check("nothing cleared yet", await shown() is None)
            got = await post("/chain/clear", chain=CHAIN)
            last = await shown()
            check("the route clears, and the chain tells what it put away", got[0] == 200
                  and last["clips"] == 2 and last["bytes"] > 0, (got, last))
            away = tree(OUT)
            bad = []
            for path in ("/chain/restore", "/chain/cleared/delete"):
                right = dict(chain=CHAIN, id=last["id"])
                bad += [(path, got) for got in (
                    await post(path, "cross-site", **right), await post(path, chain=CHAIN),
                    await post(path, id=last["id"]), await post(path, chain=CHAIN, id="00000000"),
                    await post(path, chain=CHAIN + "/", id=last["id"]),
                    await post(path, chain="../film/scene", id=last["id"]))
                    if got[0] not in (400, 403)]
                running.append(1)
                bad += [(path, got) for got in [await post(path, **right)] if got[0] != 409]
                running.clear()
                with patch.object(story, "writing", lambda chain: chain == CHAIN):
                    bad += [(path, got) for got in [await post(path, **right)] if got[0] != 409]
            check("refused: another site, the wrong chain or clear, a render, Story", not bad, bad)
            check("and nothing was moved", tree(OUT) == away)
            got = await post("/chain/restore", chain=CHAIN, id=last["id"])
            check("Restore over HTTP", got == (200, {"chain": CHAIN, "beside": False, "clips": 2,
                                                     "slots": 2, "last": 2}) and tree(DIR) == before, got)
            await post("/chain/clear", chain=CHAIN)
            got = await post("/chain/cleared/delete", chain=CHAIN, id=(await shown())["id"])
            check("Delete now over HTTP", got[0] == 200 and got[1]["clips"] == 2
                  and await shown() is None, got)
    asyncio.run(run())


def main():
    os.makedirs(OUT)
    try:
        for work in (round_trip, every_clear_is_kept, new_clips, chain_node, locked, other_drive, half_written, halfway, time_up, over_http):
            wipe()
            work()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
    print("\n%d failed: %s" % (len(FAILS), ", ".join(FAILS)) if FAILS else "\nall passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
