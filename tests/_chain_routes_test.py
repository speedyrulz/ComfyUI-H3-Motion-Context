"""The Chain node's routes (nodes.py): the slot check, Clear latents and
Restore.

The handlers are the real ones behind a real aiohttp server on this PC.
ComfyUI's queue and torch are stand-ins. No ComfyUI, no torch.

    python tests/_chain_routes_test.py
"""

import asyncio
import os
import sys
import tempfile
import threading
import types

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "/h3_motion_context/"
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" %s" % (detail,) if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


class Queue:
    """ComfyUI's PromptQueue, as far as Clear uses it."""

    def __init__(self):
        self.mutex = threading.RLock()
        self.tasks = 0
        self.locked = []

    def get_tasks_remaining(self):
        # held by this thread while asked, so no render can start before
        # the files are gone
        self.locked.append(self.mutex._is_owned())
        return self.tasks


def put(root, name):
    path = os.path.join(root, *name.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x")
    return path


def files(root):
    return sorted(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")
                  for d, _, names in os.walk(root) for f in names)


SLOTS = ["clip_00001.safetensors", "clip_00002.safetensors",
         "clip_00004_.safetensors", "old_clip003.safetensors",
         "clip_00005.safetensors.tmp"]
KEPT = ["hero_take.safetensors", "notes_00001.txt", "clip_00001.mp4",
        "sub/clip_00001.safetensors"]


async def routes(c, out, queue, server, view):
    async def post(route, body, **kw):
        r = await c.post(URL + route, json=body, headers=dict(
            {"Sec-Fetch-Site": "same-origin"}, **kw))
        return r.status, await r.json()

    def ask(path="my film", **kw):
        return dict({"folder": "output", "latent_path": path}, **kw)
    everything = files(os.path.dirname(out))

    # the slot check
    got = [await post("slot_exists", ask(clip_index=k)) for k in (1, 2, 3, 9)]
    check("saved clips are found, a missing one is not",
          got == [(200, {"exists": x}) for x in (True, True, True, False)], got)
    got = await post("slot_exists", ask("not made yet"))
    check("no folder yet means no clip 1 yet", got == (200, {"exists": False}), got)

    # asking what would be cleared
    got = await post("clear_target", ask(os.path.join("my film", "")))
    check("the folder is named for the question", got == (200, {"target": "my film"}), got)
    got = await post("clear_target", ask(os.path.join(out, "my film")))
    check("a full path inside output is the same folder", got == (200, {"target": "my film"}), got)

    # nothing below may delete anything
    for confirm in (None, "", "my", "My film", "my film/", "other", True, ["my film"]):
        got = await post("clear_latents", ask(confirm=confirm))
        check("confirmed as %r: refused" % (confirm,), got[0] == 400 and "Confirm" in got[1]["error"], got)
    got = await post("clear_latents", ask())
    check("not confirmed: refused", got[0] == 400, got)
    outside = os.path.join(os.path.dirname(out), "private")
    for path in ("../private", "..", outside, "my film/../../private", "", ".", out, None, 5, "gone",
                 "my film/clip_00001.safetensors", "my film/hero_take.safetensors"):
        name = os.path.basename(str(path)) or "nothing"
        for confirm in (path, os.path.relpath(outside, out), ".", "private"):
            got = await post("clear_latents", ask(path, confirm=confirm))
            if got[0] != 400:
                break
        check("folder %r: refused" % name, got[0] == 400, got)
        got = await post("clear_target", ask(path))
        check("folder %r: not offered" % name, got[0] == 400, got)
    for folder in ("input", None):
        got = await post("clear_latents", ask(folder=folder, confirm="my film"))
        check("folder setting %r: refused" % (folder,), got[0] == 400, got)
    got = await post("clear_latents", ["my film"])
    check("not a question at all: refused", got[0] == 400, got)
    try:
        os.symlink(outside, os.path.join(out, "way_out"), target_is_directory=True)
        got = [await post("clear_latents", ask("way_out", confirm=x))
               for x in ("way_out", os.path.relpath(outside, out))]
        check("a link out of output: refused", [g[0] for g in got] == [400, 400], got)
    except OSError:
        print("SKIP links: this account may not make them")

    right = ask(confirm="my film")
    for name, headers in (
            ("another site", {"Sec-Fetch-Site": "cross-site"}),
            ("another site, older browser", {"Sec-Fetch-Site": "", "Origin": "https://evil.example"}),
            ("no sender named", {"Sec-Fetch-Site": ""})):
        for route in ("clear_latents", "clear_target", "slot_exists",
                      "restore_latents", "restore_target"):
            got = await post(route, right, **headers)
            check("%s, %s: blocked" % (route, name), got[0] == 403, got)

    queue.tasks = 1
    got = await post("clear_latents", right)
    check("rendering: wait", got[0] == 409 and "idle" in got[1]["error"], got)
    queue.tasks = 0
    server.prompt_queue = None
    got = await post("clear_latents", right)
    check("no queue to ask: refused", got[0] == 503, got)
    server.prompt_queue = queue
    now = [f for f in files(os.path.dirname(out))]
    check("none of these deleted a file", now == everything, set(everything) ^ set(now))

    # the real thing
    queue.locked.clear()
    got = await post("clear_latents", right)
    check("the right name clears the numbered clips, the half written one not counted", got == (200, {"removed": len(SLOTS) - 1}), got)
    check("the queue is held while they go", queue.locked == [True], queue.locked)
    left = set(everything) - set(files(os.path.dirname(out)))
    check("only those, in that folder", left == {"output/my film/" + s for s in SLOTS}, left)
    got = await post("clear_latents", right)
    check("cleared again: nothing left to clear", got == (200, {"removed": 0}), got)
    got = await post("slot_exists", ask())
    check("and clip 1 is to be made again", got == (200, {"exists": False}), got)

    # and back
    got = await post("restore_target", ask("other"))
    check("nothing cleared there: nothing to restore", got == (200, {"target": "other", "last": None}), got)
    got = await post("restore_target", ask())
    last = got[1]["last"]
    check("what would come back", got[0] == 200 and got[1]["target"] == "my film"
          and last["clips"] == len(SLOTS) - 1 and last["bytes"] == len(SLOTS) - 1, got)
    cleared = files(os.path.dirname(out))
    for name, body in (("not confirmed", ask()), ("another folder confirmed", ask(confirm="other")),
                       ("another clear", ask(confirm="my film", id="00000000")),
                       ("outside output", ask("../private", confirm="../private"))):
        got = await post("restore_latents", body)
        check("Restore, %s: refused" % name, got[0] == 400, got)
    right["id"] = last["id"]
    queue.tasks = 1
    got = await post("restore_latents", right)
    check("Restore while rendering: wait", got[0] == 409 and "idle" in got[1]["error"], got)
    queue.tasks = 0
    held, go = threading.Event(), threading.Event()

    def nexus():
        with view._LOCK:
            held.set()
            go.wait(20)
    busy = threading.Thread(target=nexus)
    busy.start()
    held.wait(20)
    got = await post("restore_latents", right)
    go.set()
    busy.join()
    check("Nexus at work on its files: not waited for with the queue held",
          got[0] == 409 and "Nexus" in got[1]["error"], got)
    check("none of these moved a file", files(os.path.dirname(out)) == cleared)
    queue.locked.clear()
    got = await post("restore_latents", right)
    check("Restore brings them back and says the last clip",
          got == (200, {"folder": "my film", "beside": False, "clips": 4, "slots": 4, "last": 3}), got)
    check("with the queue held too", queue.locked == [True], queue.locked)
    for t in threading.enumerate():     # the emptied folder goes in the background
        if t.name == "h3-cleared":
            t.join(20)
    gone = set(everything) ^ set(files(os.path.dirname(out)))
    check("every clip but the half written one is there", gone == {"output/my film/clip_00005.safetensors.tmp"}, gone)


def main(d):
    out = os.path.join(d, "output")
    for name in SLOTS + KEPT:
        put(out, "my film/" + name)
    put(out, "other/clip_00001.safetensors")
    put(out, "clip_00001.safetensors")
    put(d, "private/clip_00001.safetensors")
    put(d, "input/clip_00001.safetensors")
    queue = Queue()
    instance = types.SimpleNamespace(routes=web.RouteTableDef(), prompt_queue=queue)

    def stub(name, **attrs):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__dict__.update(attrs)
    stub("folder_paths", get_output_directory=lambda: out,
         get_input_directory=lambda: os.path.join(d, "input"))
    stub("server", PromptServer=types.SimpleNamespace(instance=instance))
    stub("torch")
    stub("safetensors")
    stub("safetensors.torch", load_file=None, save_file=None)
    stub("routes_pkg")
    sys.modules["routes_pkg"].__path__ = [HERE]
    stub("routes_pkg.layout_contract", ensure=None, is_checked=None)
    import routes_pkg.nexus_view as view
    import routes_pkg.nodes as nodes

    async def run():
        nodes.register_chain_routes()
        app = web.Application()
        app.add_routes(instance.routes)
        async with TestClient(TestServer(app)) as c:
            await routes(c, out, queue, instance, view)
    asyncio.run(run())


with tempfile.TemporaryDirectory() as d:
    main(os.path.realpath(d))
print("\n%d failed: %s" % (len(FAILS), ", ".join(FAILS)) if FAILS else "\nall passed")
sys.exit(bool(FAILS))
