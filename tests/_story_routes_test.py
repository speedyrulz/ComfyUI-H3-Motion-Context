"""Story's server routes (story_node.register_story_routes) on a real aiohttp
app: each one from a Story node's workflow and from Nexus's panel, with a
stand-in LLM. Needs aiohttp and Pillow (ComfyUI's Python has them). No torch.

    python tests/_story_routes_test.py
"""

import asyncio
import json
import os
import sys
import tempfile
import time
import types

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_PKG_DIR, "tests"))
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("  " + str(detail)[:1500] if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError:
    print("SKIP: needs aiohttp")
    sys.exit(0)

ROOT = tempfile.mkdtemp(prefix="story_routes_")
OUT, TMP, INP, USER = (os.path.join(ROOT, d) for d in ("output", "temp", "input", "user"))
for d in (OUT, TMP, INP, USER):
    os.makedirs(d)
fp = types.ModuleType("folder_paths")
fp.base_path, fp.models_dir = ROOT, os.path.join(ROOT, "models")
fp.get_output_directory = lambda: OUT
fp.get_temp_directory = lambda: TMP
fp.get_user_directory = lambda: USER
fp.get_input_directory = lambda: INP
fp.get_annotated_filepath = lambda name: os.path.join(INP, name)
fp.get_filename_list = lambda kind: []
fp.get_full_path = lambda kind, name: None
sys.modules["folder_paths"] = fp

QUEUED, EVENTS, HANDLERS = [0], [], []
inst = types.SimpleNamespace(
    routes=web.RouteTableDef(), add_on_prompt_handler=HANDLERS.append,
    send_sync=lambda event, payload, *a: EVENTS.append(payload),
    prompt_queue=types.SimpleNamespace(get_tasks_remaining=lambda: QUEUED[0],
                                       get_history=lambda max_items=None: {},
                                       get_current_queue=lambda: ([], [])))
server = types.ModuleType("server")
server.PromptServer = types.SimpleNamespace(instance=inst)
sys.modules["server"] = server

pkg = types.ModuleType("strt_pkg")
pkg.__path__ = [_PKG_DIR]
sys.modules["strt_pkg"] = pkg
from strt_pkg import story_node as node  # noqa: E402
from strt_pkg import story_engine as eng  # noqa: E402
from strt_pkg import nexus_llm as llm  # noqa: E402
from _story_engine_test import FakeLLM  # noqa: E402

fake = FakeLLM()


class LLM(FakeLLM):
    identity = "one"

    def __init__(self, **k):
        self.__dict__ = fake.__dict__
        self.captions, self.cfg = node.Captions(), {}
        self.llm = types.SimpleNamespace(who=lambda cfg, pictures: "a stand-in")

    def done(self):
        pass


node.StoryLLM = LLM
node.stop_llm = lambda: None

GRAPH = {"1": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "plain/out"}},
         "2": {"class_type": "MiniMaxH3MotionContextStory", "inputs": {}}}


def story(**more):
    return {"node": "2", "graph": GRAPH, "ui": {"story": dict(
        {"idea": "a walk", "chain": "routes", "mode": "ref", "extra_refs": ["ana.png"]}, **more)}}


def nexus(**more):
    return {"node": "7", "nexus": dict({
        "prompt_mode": "story", "mode": "ref", "chain_folder": "diner", "clip_index": 1, "frames": 124,
        "context_length": 22, "ref_images": [{"name": "ana.png", "note": "a woman in a red coat"}],
        "story": {"idea": "two hunters argue", "clips": 1}}, **more)}


async def routes():
    node.register_story_routes()
    names = sorted(r.path.rsplit("/", 1)[1] for r in inst.routes)
    check("the routes", names == ["cancel", "describe", "edit", "start_over", "state", "write"], names)
    node.register_story_routes()
    check("registered once", len(list(inst.routes)) == 6 and HANDLERS == [node.before_a_run])
    app = web.Application()
    app.add_routes(inst.routes)
    async with TestClient(TestServer(app)) as client:
        home = str(client.make_url("")).rstrip("/")

        async def post(name, body, **headers):
            r = await client.post(node.PREFIX + "/" + name, data=body if isinstance(body, str) else json.dumps(body),
                                  headers=headers or {"Origin": home})
            return r.status, await r.json()

        async def finished():
            for _ in range(200):
                if any(e.get("done") for e in EVENTS) and not node.LOCK.locked():
                    return [e for e in EVENTS if e.get("done")][-1]
                await asyncio.sleep(0.02)
            return {}

        for name in names:
            code, _ = await post(name, story(), Origin="https://evil.example")
            check(name + ": another site is refused", code == 403, code)
            code, out = await post(name, "not json")
            check(name + ": a broken request is said", code == 400 and out["error"] == "Bad request body.", out)
        check("and nothing was written", not os.path.exists(os.path.join(USER, "h3_motion_context", "story", "chains")))

        nexus_file = os.path.join(OUT, "Nexus", "diner", "clip_story.json")
        story_file = os.path.join(USER, "h3_motion_context", "story", "chains", "routes", "story.json")
        for who, body, path in (("Story", story, story_file), ("Nexus", nexus, nexus_file)):
            code, out = await post("state", body())
            check(who + " state: nothing yet", code == 200 and out["clips"] == [] and out["run_clip"] == 1
                  and not out["busy"] and out["refs"][0]["name"] == "ana.png", out)

            # ---- write ----
            EVENTS.clear()
            code, out = await post("write", body())
            check(who + " write answers at once", code == 200 and out["started"] and out["busy"], out)
            done = await finished()
            check(who + " write: the clip reaches the panel", done.get("view") and len(done["view"]["clips"]) == 1
                  and not done["error"] and done["node"] == body()["node"], done)
            check(who + " write: and the disk", len(eng.load(path)["clips"]) == 1)
            EVENTS.clear()
            await post("write", body())
            done = await finished()
            check(who + " write: what went wrong reaches the panel", "clip" in done.get("error", "").lower()
                  and len(eng.load(path)["clips"]) == 1, done)
            code, out = await post("write", dict(body(), clip=-1))
            check(who + " write: no such clip", code == 400 and "no clip -1" in out["error"], out)

            # ---- edit ----
            code, out = await post("edit", dict(body(), clip=1, text=" My own words. "))
            check(who + " edit a prompt", code == 200 and out["clips"][0]["prompt"] == "My own words."
                  and out["clips"][0]["edited"] and out["note"] == "Saved.", out)
            check(who + " edit: kept", eng.load(path)["clips"][0]["prompt"] == "My own words.")
            for wrong, words in ((dict(clip=9, text="x"), "no clip 9"), (dict(clip=1, text=" "), "can't be empty"),
                                 (dict(beat=99, text="x"), "no beat 99")):
                code, out = await post("edit", dict(body(), **wrong))
                check(who + " edit refused: " + words, code == 400 and words in out["error"] and not node.LOCK.locked(), out)
            code, out = await post("edit", dict(body(), beat=1, text="She leaves."))
            check(who + " edit a beat locks it", out["beats"][0] == {"n": 1, "text": "She leaves.", "locked": True}, out)
            code, out = await post("edit", dict(body(), lock_all=False))
            check(who + " unlock all", not any(b["locked"] for b in out["beats"]), out)

            # ---- describe ----
            EVENTS.clear()
            code, out = await post("describe", dict(body(), name="ana.png"))
            check(who + " describe starts", code == 200 and out["about"] == "ana.png", out)
            done = await finished()
            check(who + " describe: the text reaches the panel", done.get("view") and done["view"]["told"]
                  and done["view"]["told"]["key"] == "ana.png" and done["view"]["told"]["text"], done)
            code, out = await post("describe", body())
            check(who + " describe what?", code == 400 and "Which reference" in out["error"], out)
            EVENTS.clear()
            await post("describe", dict(body(), name=os.path.join(ROOT, "private.png")))
            done = await finished()
            check(who + " describe: a picture outside ComfyUI's folders isn't read",
                  "input folder" in done.get("error", ""), done)

            # ---- while something else goes on ----
            QUEUED[0] = 1
            code, out = await post("write", body())
            check(who + " write waits for the render", code == 409 and "render" in out["error"], out)
            QUEUED[0] = 0
            with llm.REQUEST:
                code, out = await post("write", body())
            check(who + " write waits for the enhancer", code == 409 and "enhancer" in out["error"], out)
            node.LOCK.acquire()
            node._new_job(path, 1, "Writing")
            try:
                for name in ("write", "edit", "start_over"):
                    code, out = await post(name, dict(body(), clip=1, text="x"))
                    check("%s %s waits for the write going on" % (who, name), code == 409, out)
                code, out = await post("cancel", body())
                check(who + " cancel reaches it", code == 200 and node.CANCEL.is_set())
                node.CANCEL.clear()
                node._new_job("another story", 1, "Writing")
                await post("cancel", body())
                check(who + " cancel leaves another story alone", not node.CANCEL.is_set())
            finally:
                node._new_job()
                node.LOCK.release()

            # ---- start over ----
            code, out = await post("start_over", body())
            check(who + " start over", code == 200 and out["clips"] == [] and out["note"] == "Started over."
                  and eng.load(path)["clips"] == [] and not node.LOCK.locked(), out)
            await post("cancel", body())
            check(who + " cancel with nothing to stop", not node.CANCEL.is_set())

        # ---- what a shared workflow names ----
        # a description kept makes every state look at the pictures
        caps = node.Captions()
        caps["x:y"] = "a door"
        looked, was = [], os.path.isfile
        os.path.isfile = lambda p: looked.append(str(p)) or was(p)
        try:
            for name in ("//evil.example/share/x.png", "\\\\evil.example\\share\\x.png"):
                code, out = await post("state", story(extra_refs=[name]))
                check("state answers for " + name, code == 200 and out["described"] == {}, out)
        finally:
            os.path.isfile = was
        check("another computer is never looked at", not any("evil" in p for p in looked), looked)


def main():
    from PIL import Image
    Image.new("RGB", (64, 64), "red").save(os.path.join(INP, "ana.png"))
    Image.new("RGB", (64, 64), "blue").save(os.path.join(ROOT, "private.png"))
    began = time.time()
    asyncio.run(routes())
    print("%.1f s" % (time.time() - began))
    print("\n%d failed" % len(FAILS) if FAILS else "\nall passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
