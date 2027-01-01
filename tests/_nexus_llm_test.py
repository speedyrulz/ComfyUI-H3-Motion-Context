"""The Test button of the LLM setup (nexus_enhance.test_llm and its route),
and keeping the API key out of what a service says. Against a stand-in
service and a fake llama-server on this computer. Needs Pillow; no torch.

    python tests/_nexus_llm_test.py
"""

import asyncio
import base64
import io
import json
import logging
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from _nexus_enhance_test import PythonForScript

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = tempfile.mkdtemp(prefix="nx_llm_")
LLM_DIR = os.path.join(ROOT, "models", "LLM")
USER = os.path.join(ROOT, "user", "h3_motion_context", "nexus")
EXE = os.path.join(LLM_DIR, "bin", "llama-server")
FAKE = os.path.join(_PKG_DIR, "tests", "_fake_llama_server.py")

# a folder_paths of its own, so no real API key is ever read
fp = types.ModuleType("folder_paths")
fp.models_dir = os.path.join(ROOT, "models")
fp.base_path = ROOT
fp.get_folder_paths = lambda name: [LLM_DIR] if name == "LLM" else []
for _name in ("input", "output", "temp", "user"):
    setattr(fp, "get_%s_directory" % _name, lambda d=os.path.join(ROOT, _name): d)
sys.modules["folder_paths"] = fp
_pkg = types.ModuleType("nxllm_pkg")
_pkg.__path__ = [_PKG_DIR]
sys.modules["nxllm_pkg"] = _pkg
import nxllm_pkg.nexus_enhance as enh  # noqa: E402
import nxllm_pkg.nexus_llm as llm  # noqa: E402
import nxllm_pkg.nexus_online as online  # noqa: E402
import nxllm_pkg.nexus_presets as store  # noqa: E402

FAILS = []
HEARD = []              # (path, body) of every request
SAY = {}                # "with": body -> (status, answer); "basalt": its /health
KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" " + str(detail) if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(fn, *a, **k):
    try:
        got = fn(*a, **k)
    except Exception as e:
        return "%s: %s" % (e.__class__.__name__, e)
    return "no error: %r" % (got,)


class Service(BaseHTTPRequestHandler):
    def send(self, status, data):
        text = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)

    def do_GET(self):
        HEARD.append((self.path, None))
        if self.path == "/health" and SAY.get("basalt"):
            return self.send(200, SAY["basalt"])
        if self.path.endswith("/models"):
            return self.send(*SAY["with"](None))
        self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        HEARD.append((self.path, body))
        if self.path == "/unload":
            SAY["basalt"]["loaded"] = False
            return self.send(200, {"status": "unloaded"})
        self.send(*SAY["with"](body))

    def log_message(self, *a):
        pass


def said(text="Ready.", finish="stop"):
    return 200, {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


def refuse(message, status=400):
    return status, {"error": {"message": message}}


def pictured(body):
    return isinstance(body["messages"][-1]["content"], list)


def both(text, picture):
    """An answer for the question, and one for the picture."""
    return lambda body: (picture if pictured(body) else text)


def setup(**kw):
    store.save_prefs(USER, {"llm": dict(store.LLM_DEFAULTS, **kw)})


def chatgpt():
    setup(online=True, service="openai", model_openai="gpt-x")
    store.save_prefs(USER, {"llm": {"api_key": KEY}})


def asked():
    return [b for p, b in HEARD if p.endswith("/chat/completions")]


def test(answer=None, watch=None, busy=lambda: False):
    online._LEARNED.clear()
    HEARD.clear()
    if answer is not None:
        SAY["with"] = answer if callable(answer) else lambda body: answer
    return enh.test_llm(USER, watch or llm.Watch("Testing"), busy)


GOOD = both(said(), said("Red."))


def keys(base):
    """What a service said, without the key."""
    short = llm.hide_key("error 1 in x, step 11, v1.5: x-ray, max", "x")
    check("a one-letter key is only hidden where it stands alone",
          short == "error 1 in (your key), step 11, v1.5: x-ray, max", short)
    check("no key, no change", llm.hide_key("a *** b", "") == "a *** b")
    got = llm.hide_key("Incorrect API key provided: sk-pr***************6789. Get one.", KEY)
    check("a key with stars in the middle is hidden too",
          got == "Incorrect API key provided: (your key). Get one.", got)
    began = time.time()
    llm.hide_key("a" * 2_000_000, KEY)
    check("a very long message takes no time", time.time() - began < 2)

    logged = io.StringIO()
    hand = logging.StreamHandler(logged)
    logger = logging.getLogger("h3_motion_context")
    level = logger.level
    logger.addHandler(hand)
    logger.setLevel(logging.INFO)
    try:
        for cut, send in (
                (600, lambda: llm.chat(base + "/v1", "s", "u", model="m", service="openai", api_key=KEY)),
                (600, lambda: online.models("openai", base + "/v1", KEY)),
                (400, lambda: llm.chat(base, "s", "u", service=llm.OWN, api_key=KEY))):
            for status in (400, 503):
                SAY["with"] = lambda body: refuse("z" * (cut - 21) + " " + KEY + " tail", status)
                online._LEARNED.clear()
                got = raises(send)
                check("a key across the %d cut is hidden (error %d)" % (cut, status),
                      "zzz" in got and KEY[:6] not in got and "(your key)" in got, got[-120:])
        # refusals that are acted on are logged, too
        SAY["with"] = lambda body: said() if "reasoning_effort" not in body else refuse("reasoning_effort: no, %s" % KEY)
        llm.chat(base + "/v1", "s", "u", model="m", service="openai", api_key=KEY)
        check("nor in the log", "(your key)" in logged.getvalue() and KEY[:6] not in logged.getvalue(), logged.getvalue())
    finally:
        logger.removeHandler(hand)
        logger.setLevel(level)


def waiting(base):
    """A busy service, asked again or not."""
    SAY["with"] = lambda body: refuse("overloaded", 503)

    def send(**k):
        online._LEARNED.clear()
        HEARD.clear()
        return raises(llm.chat, base + "/v1", "s", "u", model="m", service="openai", api_key=KEY, **k)
    got = send()
    check("Enhance asks a busy one three times", len(HEARD) == 3 and "Nexus asked 3 times" in got, (len(HEARD), got))
    got = send(waits=())
    check("the test asks once", len(HEARD) == 1 and "too busy or slow" in got, (len(HEARD), got))
    SAY["with"] = lambda body: time.sleep(2) or said()
    got = send(waits=(), timeout=1.0)
    check("the real wait is named", "No answer came for 1 seconds" in got and got.startswith("TooSlow"), got)


def services():
    chatgpt()
    got = test(GOOD)
    check("a good service", got["text"].startswith("Works. ChatGPT answered in ") and not got["warning"]
          and got["text"].endswith(" with gpt-x and can see pictures.") and set(got) == {"text", "warning", "seconds"}, got)
    one, two = asked()
    check("two short requests, without thinking", one["max_completion_tokens"] == two["max_completion_tokens"] == 256
          and one["reasoning_effort"] == "none" and not pictured(one) and pictured(two), (one, two))
    from PIL import Image
    url = two["messages"][-1]["content"][-1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
        check("the picture is a plain red one", im.size == (256, 256) and im.convert("RGB").getcolors() == [(65536, (255, 0, 0))])
    check("the model's own words are never shown", "Ready" not in json.dumps(got))

    got = test(both(said("", "length"), said("", "length")))
    check("one that always thinks works", got["text"].startswith("Works.") and not got["warning"]
          and "accepted the picture" in got["text"], got)
    limit = refuse("Could not finish the message because max_tokens or model output limit was reached. "
                   "Please try again with higher max_tokens.")
    got = test(both(limit, limit))
    check("also when it says so with an error", got["text"].startswith("Works.") and not got["warning"], got)
    got = test(both(said(), said("")))
    check("no words about the picture: it was accepted", "accepted the picture" in got["text"] and not got["warning"], got)

    got = test(both(said(), refuse("This model does not support image input")))
    check("one that can't see", got["text"].startswith("Text works. ChatGPT answered") and "see pictures" not in got["text"]
          and "Describe may not work" in got["warning"] and "gpt-x can't see pictures" in got["warning"], got)
    got = test(both(said(), said("I see a colored square, blue.")))
    check("one that ignores the picture", "did not recognise the test picture" in got["warning"]
          and got["text"].startswith("Text works."), got)
    got = raises(test, refuse("no", 401))
    check("a wrong key", "did not accept the API key" in got and len(asked()) == 1, got)
    got = raises(test, refuse("busy", 529))
    check("a busy one is asked once", "too busy or slow" in got and len(asked()) == 1, (got, len(asked())))
    with patch.object(enh, "TEST_SECONDS", 0.3):
        got = raises(test, lambda body: time.sleep(1) or said())
        check("no answer in time isn't a wrong setup", "did not answer in time. It may only be busy" in got, got)
        got = test(lambda body: time.sleep(1 if pictured(body) else 0) or said())
        check("nor for the picture", got["text"].startswith("Text works.") and "may only be busy" in got["warning"], got)
    check("nothing is sent without a model", "Pick a model" in (setup(online=True, service="openai", model_openai="")
          or raises(test, GOOD)) and not asked())
    chatgpt()

    # Stop and a render, while the picture is out
    for what in ("Stopped.", "A render started, so the test was stopped."):
        watch, now = llm.Watch("Testing"), []

        def answer(body):
            if pictured(body):
                watch.gone.set() if what == "Stopped." else now.append(1)
                return refuse("no image input")
            return said()
        got = raises(test, answer, watch, lambda: bool(now))
        check("not a warning: " + what, got == "RuntimeError: " + what, got)


def own_server(base):
    setup(own_server=True, url=base, own_model="qwen")
    SAY.pop("basalt", None)
    got = test(GOOD)
    check("your own server", got["text"].startswith("Works. Your server answered in ") and " with qwen and can see pictures." in got["text"]
          and "leaves the model loaded" in got["text"] and [b["model"] for b in asked()] == ["qwen"] * 2, got)
    check("nothing is unloaded there", not any(p == "/unload" for p, _ in HEARD))
    times = []
    real = llm._open
    with patch.object(llm, "_open", lambda req, t: times.append(t) or real(req, t)):
        test(GOOD)
    check("it gets its usual time, to load", times.count(llm.CHAT_TIMEOUT) == 2, times)

    for loaded, stopped, want in ((False, False, True), (True, False, False), (False, True, False)):
        SAY["basalt"] = {"service": "basalt", "loaded": loaded, "loading": False}
        watch = llm.Watch("Testing")

        def answer(body):
            SAY["basalt"]["loaded"] = True
            if pictured(body) and stopped:
                watch.gone.set()
            return GOOD(body)
        raises(test, answer, watch)
        check("Basalt, loaded before: %s, test stopped: %s" % (loaded, stopped),
              (("/unload", {}) in HEARD) is want, [p for p, _ in HEARD])
    SAY["basalt"] = {"service": "basalt", "loaded": False, "loading": False}
    now = []
    raises(test, lambda body: SAY["basalt"].update(loaded=True) or now.append(1) or said(), None, lambda: bool(now))
    check("nor under a render", ("/unload", {}) not in HEARD)
    SAY.pop("basalt")


def llama_server():
    setup(model="sub/one.gguf")
    watch = llm.Watch("Testing")
    news, hear = [], watch.hear
    watch.hear = lambda text: news.append(text) or hear(text)
    got = test(watch=watch)
    check("without a vision file", got["text"].startswith("Text works. llama-server answered in ")
          and "with one.gguf." in got["text"] and got["warning"] == "No vision file picked, so Describe is off.", got)
    check("it is unloaded after", llm.running() is None)
    check("progress says what is loading", news[0] == "loading one.gguf", news)

    setup(model="sub/one.gguf", mmproj="mmproj.gguf")
    got = test()
    check("with one", got["text"].endswith("with one.gguf and can see pictures.") and not got["warning"] and llm.running() is None, got)
    llm.server_url(enh.llm_config(USER))
    was, pid = llm.running(), llm._RUN.proc.pid
    got = test()
    check("one that was loaded already stays", got["text"].startswith("Works.") and llm.running() == was
          and llm._RUN.proc.pid == pid, llm.running())

    setup(model="sub/one.gguf", mmproj="mmproj.gguf", caption_model="two.gguf")
    watch = llm.Watch("Testing")
    news, hear = [], watch.hear
    watch.hear = lambda text: news.append(text) or hear(text)
    got = test(watch=watch)
    check("two models", got["text"].endswith("with one.gguf, and two.gguf can see pictures.")
          and "loading one.gguf" in news and "loading two.gguf" in news, (got, news))
    check("another one is replaced, and none left behind", llm.running() is None, llm.running())

    setup(model="sub/one.gguf", mmproj="mmproj.gguf", caption_model="crash.gguf")
    got = test()
    check("a picture model that won't load is a warning with the lines it printed",
          "stopped while loading" in got["warning"] and "failed to load" in got["warning"], got)
    setup(model="crash.gguf")
    got = raises(test)
    check("a model that won't load", "stopped while loading" in got and "failed to load model" in got, got)

    # a render, and a Stop, while it loads
    setup(model="slow.gguf")
    now = []
    timer = threading.Timer(1.0, lambda: now.append(1))
    timer.start()
    got = raises(test, None, None, lambda: bool(now))
    check("a render that starts ends the loading", got.endswith("A render started, so the test was stopped.")
          and llm.running() is None, got)
    watch = llm.Watch("Testing")
    threading.Timer(1.0, watch.gone.set).start()
    got = raises(test, None, watch)
    check("so does Stop", got == "RuntimeError: Stopped." and llm.running() is None, got)

    # one that a newer Enhance started isn't this test's to stop
    setup(model="sub/one.gguf")
    real = llm.chat

    def chat(*a, **k):
        llm.start(EXE, llm.resolve("two.gguf"))
        raise RuntimeError("Could not reach the LLM")
    with patch.object(llm, "chat", chat):
        raises(test)
    check("a newer llama-server is left alone", llm.running() and llm.running()["model"].endswith("two.gguf"), llm.running())
    check("and chat is back", llm.chat is real and llm.stop())


def routes():
    """Over HTTP, as the panel calls it."""
    try:
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
    except ImportError:
        print("SKIP the test route: aiohttp missing")
        return
    queue = {"running": []}
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(
        routes=web.RouteTableDef(), prompt_queue=types.SimpleNamespace(
            get_current_queue=lambda: (queue["running"], []), get_tasks_remaining=lambda: 0)))

    async def run():
        import nxllm_pkg.nexus_story as story
        import nxllm_pkg.routes_nexus as rn
        rn.register_nexus_routes()
        app = web.Application()
        app.add_routes(server.PromptServer.instance.routes)
        async with TestClient(TestServer(app)) as c:
            head = {"Origin": "http://%s:%d" % (c.host, c.port)}

            async def post(body=None, headers=head):
                HEARD.clear()
                online._LEARNED.clear()
                r = await c.post(rn.PREFIX + "/llm/test", json=body or {}, headers=headers)
                try:
                    return r.status, await r.json()
                except Exception:
                    return r.status, {}
            chatgpt()
            SAY["with"] = GOOD
            status, _ = await post(headers={"Origin": "http://elsewhere.test"})
            check("another site can't start a test", status == 403 and not HEARD, status)
            status, got = await post({"url": "http://127.0.0.1:1", "llm": {"online": False}, "state": {"model": "x"}})
            check("the request's body is ignored", status == 200 and got["text"].startswith("Works. ChatGPT")
                  and got["running"] is None and "gpt-x" in json.dumps(asked()[0]), got)
            check("no key in it", KEY not in json.dumps(got) and "api_key" not in got)
            queue["running"] = [1]
            status, got = await post()
            check("not during a render", status == 409 and "render" in got["error"] and not HEARD, got)
            queue["running"] = []
            with patch.object(story, "writing", lambda: True):
                status, got = await post()
            check("nor while Story writes", status == 409 and "Story" in got["error"] and not HEARD, got)
            with llm.REQUEST:
                status, got = await post()
            check("nor beside another request", status == 409 and "busy" in got["error"] and not HEARD, got)
            check("and the next one goes", (await post())[0] == 200)
            # llama-server prints whole paths
            setup(model="sub/one.gguf", mmproj="mmproj.gguf", caption_model="crash.gguf")
            status, got = await post()
            check("the warning names no folder", status == 200 and "crash.gguf" in got["warning"]
                  and ROOT not in json.dumps(got), got)
            # Stop while the model loads
            setup(model="slow.gguf")
            going = asyncio.ensure_future(post())
            await asyncio.sleep(1.0)
            now = await (await c.get(rn.PREFIX + "/llm/now")).json()
            await c.post(rn.PREFIX + "/llm/cancel", json={}, headers=head)
            status, got = await going
            check("progress and Stop", now["now"].startswith("loading slow.gguf") and status == 400
                  and got["error"] == "Stopped." and llm.running() is None, (now, status, got))
            going = asyncio.ensure_future(post())
            await asyncio.sleep(1.0)
            queue["running"] = [1]
            status, got = await going
            check("a render that starts meanwhile", status == 400 and "A render started" in got["error"]
                  and llm.running() is None, got)
    with patch.dict(sys.modules, {"server": server}):
        asyncio.run(run())


def main():
    for d in (os.path.join(LLM_DIR, "sub"), os.path.dirname(EXE), USER):
        os.makedirs(d)
    for f in ("sub/one.gguf", "two.gguf", "slow.gguf", "crash.gguf", "mmproj.gguf"):
        open(os.path.join(LLM_DIR, f), "wb").close()
    with open(EXE, "w") as f:
        f.write("#!/bin/sh\nexec %s %s \"$@\"\n" % (sys.executable, FAKE))
    os.chmod(EXE, os.stat(EXE).st_mode | stat.S_IEXEC)
    if os.name == "nt":
        llm.subprocess = PythonForScript(EXE, FAKE)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    srv.handle_error = lambda *a: None      # requests given up on
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % srv.server_address[1]
    llm.free_comfy_memory = lambda: None
    try:
        with patch.object(online, "WAITS", (0.01, 0.01)), \
                patch.dict(online.SERVICES["openai"], url=base + "/v1"):
            keys(base)
            waiting(base)
            services()
            own_server(base)
            llama_server()
            routes()
    finally:
        llm.stop()
        srv.shutdown()
        shutil.rmtree(ROOT, ignore_errors=True)
    print("\n%d failed" % len(FAILS) if FAILS else "\nall passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
