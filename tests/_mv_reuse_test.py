"""What Chain Upscale does for the Music Video's shared jobs (upscale_pass.py):
an upscale another PC made is used again when the caller says that it fits
(reuse_latent), and a clip made for another ComfyUI gets no thumbnails.

Uses the stand-ins of _upscale_node_test.py. Numpy only, no ComfyUI or torch.

    python tests/_mv_reuse_test.py
"""

import importlib.util
import inspect
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "upscale_node_test", os.path.join(_HERE, "_upscale_node_test.py"))
un = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = un
_spec.loader.exec_module(un)
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" and not ok else ""))
    if not ok:
        FAILS.append(name)


def main():
    outdir = tempfile.mkdtemp()
    up = un.install(outdir)
    node, plan = up.MiniMaxH3ChainUpscale(), up.plan
    un.make_chain(outdir, 2)
    base = dict(vae="vae", chain_folder="h3_context", output_folder="",
                pin_length="22", upscale_model="u", scale="2x",
                custom_scale=2.0, refine=True, make_video=True,
                sound="chain audio", codec="H.264", crf=14,
                encoder_speed="slow", audio_kbps="320", keep_frames=False,
                gpu_encode=False, make_movie=False, run_upscale=True,
                token_budget=70000, tile_overlap=64, min_tile_size=256,
                blend_curve="smooth", sampler_name="euler", start_noise=63.0,
                upscale_steps=4, model="m", conditioning=[["c", {}]],
                audio_vae="avae", unique_id="7")

    def run(index, **kw):
        """What it made: how many refines and videos."""
        was = len(un.kinds("refine")), len(un.kinds("mp4"))
        node.run(**dict(base, clip_index=index, **kw))
        return (len(un.kinds("refine")) - was[0],
                len(un.kinds("mp4")) - was[1])
    check("both clips are upscaled", [run(1), run(2)] == [(1, 1), (1, 1)])
    root = os.path.join(outdir, "h3_chain_upscale", "h3_context")
    path = os.path.join(root, "clip_00002", "manifest.json")
    mine = plan.read_json(path)

    def theirs(**more):
        """The same upscale, as a PC with another fingerprint of the model
        would have recorded it."""
        m = dict(mine, mv_gpu="GPU A", **more)
        m["settings"] = dict(mine["settings"], model="another PC")
        plan.write_json(path, m)
    theirs()
    check("with the caller's word, another PC's upscale is current",
          run(2, reuse_latent=True) == (0, 0))
    check("another quality only makes the video again",
          run(2, reuse_latent=True, crf=20) == (0, 1))
    m = plan.read_json(path)
    check("and its record keeps the notes of others", m["mv_gpu"] == "GPU A"
          and "CRF 20" in m["mp4_key"]["encode"], m)
    check("without it, it is made again", run(2) == (1, 1))
    for text, more in (("source", {"source": "1:1"}),
                       ("clip before", {"previous": "1:1"}),
                       ("finished latent", {"latent_done": False})):
        theirs(**more)
        check("the word does not cover another %s" % text,
              run(2, reuse_latent=True) == (1, 1))
    theirs()
    os.remove(plan.clip_latent(root, 2))
    check("nor a latent that is gone",
          run(2, reuse_latent=True) == (1, 1))
    names = up.MiniMaxH3ChainUpscale.INPUT_TYPES()
    check("it is no input of the node, and off", not any(
        "reuse_latent" in part for part in names.values())
        and inspect.signature(up.MiniMaxH3ChainUpscale.run).parameters[
            "reuse_latent"].default is False)

    made = []
    up.make_thumbs = lambda *a, **k: made.append(a[1])
    os.makedirs(os.path.join(outdir, "Nexus"), exist_ok=True)
    un.make_chain(outdir, 1, name="Nexus/_worker/job")
    un.make_chain(outdir, 1, name="Nexus/mine")
    run(1, chain_folder="Nexus/_worker/job",
        output_folder="Nexus/_worker/job/upscale")
    check("a clip made for another ComfyUI gets no thumbnails", made == [],
          made)
    run(1, chain_folder="Nexus/mine", output_folder="Nexus/mine/upscale")
    check("every other chain does", len(made) == 1, made)
    print()
    print("FAILED: %s" % ", ".join(FAILS) if FAILS
          else "All reuse checks pass.")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
