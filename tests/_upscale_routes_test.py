"""Chain Upscale's server routes (upscale_pass.register_upscale_routes),
asked over http the way the panel asks them: each one works on the chain it
names and on nothing else, and a request from another site changes nothing.

Uses the stand-ins of _upscale_node_test.py and a real aiohttp server on this
computer. No ComfyUI or torch.

    python tests/_upscale_routes_test.py
"""

import asyncio
import importlib.util
import os
import sys
import tempfile
import types

try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
except ImportError:
    print("SKIP: needs aiohttp")
    sys.exit(0)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "upscale_node_test", os.path.join(_HERE, "_upscale_node_test.py"))
un = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = un
_spec.loader.exec_module(un)

OURS = {"Sec-Fetch-Site": "same-origin"}
CHAINS = ("one", "two")
POSTS = ("status", "chains", "redo", "delete_movie", "clear_frames",
         "preview", "save_copy")


def snapshot(folder):
    """Every file below folder, with its date."""
    return {os.path.relpath(os.path.join(d, n), folder).replace(os.sep, "/"):
            os.stat(os.path.join(d, n)).st_mtime_ns
            for d, _, names in os.walk(folder) for n in names}


def gone(before, after):
    """What is missing now. Nothing else may have changed."""
    assert {k: v for k, v in before.items() if k in after} == {
        k: v for k, v in after.items() if k in before}, "a file was changed"
    assert set(after) <= set(before), set(after) - set(before)
    return set(before) - set(after)


def make_chains(up, outdir):
    """Two chains of two clips, upscaled, each with its movie."""
    node = up.MiniMaxH3ChainUpscale()
    for name in CHAINS:
        un.make_chain(outdir, 2, name=name)
        for index, movie in ((1, False), (2, False), (1, True)):
            node.run(vae="vae", chain_folder=name, output_folder="",
                     clip_index=index, pin_length="22", upscale_model="u",
                     scale="2x", custom_scale=2.0, refine=True,
                     make_video=True, sound="chain audio", codec="H.264",
                     crf=14, encoder_speed="slow", audio_kbps="320",
                     keep_frames=True, gpu_encode=False, make_movie=movie,
                     run_upscale=True, token_budget=70000, tile_overlap=64,
                     min_tile_size=64, blend_curve="smooth", model="m",
                     conditioning=[["c", {}]], audio_vae="avae",
                     unique_id="7")


async def checks(client, outdir):
    async def post(route, headers=OURS, **data):
        reply = await client.post("/h3_motion_context/upscale_" + route,
                                  json=data, headers=headers)
        return reply.status, await reply.json()

    async def get(route, **query):
        return await client.get("/h3_motion_context/upscale_" + route,
                                params=query)

    # another site's page: refused by every route that takes a POST
    before = snapshot(outdir)
    for route in POSTS:
        for headers in ({"Sec-Fetch-Site": "cross-site"},
                        {"Origin": "https://evil.example"}, {}):
            status, body = await post(route, headers, chain_folder="one",
                                      clip_index=1)
            assert status == 403 and "error" in body, (route, headers, body)
    assert snapshot(outdir) == before, "a refused request changed something"
    print("another site: refused everywhere, nothing changed")

    # a folder outside output, or none at all
    outside = os.path.join(os.path.dirname(outdir), "elsewhere")
    for route in POSTS:
        if route == "chains":
            continue
        for data in ({"chain_folder": "../elsewhere"},
                     {"chain_folder": outside}, {"chain_folder": "nothing"},
                     {"chain_folder": "one", "output_folder": "../elsewhere"},
                     {"chain_folder": "one", "output_folder": "."},
                     # the other chain's upscale
                     {"chain_folder": "one",
                      "output_folder": "h3_chain_upscale/two"}):
            status, body = await post(route, clip_index=1, which="1", **data)
            assert status == 400 and body["error"], (route, data, body)
            assert outdir not in body["error"], body
    for route in ("thumb", "frame"):
        reply = await get(route, chain_folder="../elsewhere", clip=1, which=1)
        assert reply.status == 400, route
    assert snapshot(outdir) == before
    print("folders outside output, or another chain's: refused")

    # reading
    status, body = await post("chains")
    assert status == 200 and {c["path"] for c in body["chains"]} >= set(
        CHAINS), body
    status, body = await post("status", chain_folder="two")
    assert status == 200 and body["done"] == [1, 2] and body["movie"] \
        and body["output"] == "h3_chain_upscale/two", body
    reply = await get("frame", chain_folder="two", which=2, frame=7)
    assert reply.status == 200 and reply.content_type == "image/png" \
        and await reply.read() == b"PNG:clip_00002.mp4:7"
    reply = await get("thumb", chain_folder="two", clip=9)
    assert reply.status == 404
    if un.PIL_IMAGE is not None:
        reply = await get("thumb", chain_folder="two", clip=2)
        assert reply.status == 200 and reply.content_type == "image/jpeg"
        assert (await reply.read())[:2] == b"\xff\xd8"
    assert (await get("thumb", chain_folder="two", clip="x")).status == 400
    status, body = await post("preview", chain_folder="two", which="1")
    assert status == 200 and body["type"] == "temp", body
    print("status, chains, preview, thumb and frame answer for their chain")

    # a copy saved to output: the named video, once
    before = snapshot(outdir)
    status, body = await post("save_copy", chain_folder="two", which="2")
    assert (status, body) == (200, {
        "saved": "video/two_clip02_00001.mp4", "fresh": True}), body
    after = snapshot(outdir)
    assert set(after) - set(before) == {"video/two_clip02_00001.mp4"}
    assert {k for k in before if after[k] != before[k]} == {
        "h3_chain_upscale/two/clip_00002/manifest.json"}, "only its note"
    status, body = await post("save_copy", chain_folder="two", which="2")
    assert status == 200 and not body["fresh"], body
    status, body = await post("save_copy", chain_folder="one")
    assert body["saved"] == "video/one_movie_00001.mp4", body
    print("save_copy: the named clip or movie, into output/video, once")

    # clear_frames: every frame of the one chain
    before = snapshot(outdir)
    status, body = await post("clear_frames", chain_folder="two")
    assert (status, body) == (200, {"removed": 2}), body
    assert gone(before, snapshot(outdir)) == {
        k for k in before if k.startswith("h3_chain_upscale/two/")
        and "/frames/" in k}

    # redo: the one clip's upscale
    before = snapshot(outdir)
    status, body = await post("redo", chain_folder="two", clip_index=2)
    assert (status, body) == (200, {"reset": True}), body
    assert gone(before, snapshot(outdir)) == {
        k for k in before
        if k.startswith("h3_chain_upscale/two/clip_00002/")}
    status, body = await post("redo", chain_folder="two", clip_index=2)
    assert (status, body) == (200, {"reset": False}), body

    # delete_movie: the one movie, and its note in chain.json
    note = "h3_chain_upscale/one/chain.json"
    before = snapshot(outdir)
    status, body = await post("delete_movie", chain_folder="one")
    assert (status, body) == (200, {"deleted": True}), body
    after = snapshot(outdir)
    before.pop(note), after.pop(note)
    assert gone(before, after) == {
        "h3_chain_upscale/one/one_upscaled.mp4"}
    status, body = await post("status", chain_folder="one")
    assert body["done"] == [1, 2] and not body["movie"], body
    status, body = await post("status", chain_folder="two")
    assert body["done"] == [1] and body["movie"], body
    print("clear_frames, redo and delete_movie: only what was named, in the "
          "named chain")


async def serve(up, outdir):
    routes = web.RouteTableDef()
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=routes,
                                       send_sync=lambda *a: None))
    sys.modules["server"] = server
    up.register_upscale_routes()
    assert {r.path.rsplit("upscale_", 1)[1] for r in routes} == {
        *POSTS, "thumb", "frame"}, "a route without a check here"
    app = web.Application()
    app.add_routes(routes)
    async with TestClient(TestServer(app)) as client:
        await checks(client, outdir)


def main():
    outdir = os.path.join(os.path.realpath(tempfile.mkdtemp()), "output")
    os.makedirs(outdir)
    os.makedirs(os.path.join(os.path.dirname(outdir), "elsewhere"))
    up = un.install(outdir)
    make_chains(up, outdir)
    asyncio.run(serve(up, outdir))
    print("upscale routes test passed")


if __name__ == "__main__":
    main()
