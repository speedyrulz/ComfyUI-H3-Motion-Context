"""The live preview on the sampling model (mv_preview.py), against the real
ComfyUI and the real KJNodes, on the CPU. No model files and no server.

    <ComfyUI>/venv/Scripts/python.exe tests/_mv_preview_test.py <ComfyUI>

Skipped when ComfyUI or KJNodes is not there.
"""

import importlib
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("COMFYUI", "")
KJ = os.path.join(ROOT, "custom_nodes", "ComfyUI-KJNodes")
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" and not ok else ""))
    if not ok:
        FAILS.append(name)


def package(name, path):
    pkg = types.ModuleType(name)
    pkg.__path__ = [path]
    sys.modules[name] = pkg


def main():
    sys.argv = ["main.py", "--cpu"]
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import comfy.options
    comfy.options.enable_args_parsing()
    import torch
    import comfy.latent_formats
    import comfy.model_patcher
    import comfy.patcher_extension as ext
    import folder_paths
    import latent_preview

    sent = []
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(
        client_id="me", send_sync=lambda *a: sent.append(a)))
    sys.modules["server"] = server
    nodes = types.ModuleType("nodes")
    nodes.NODE_CLASS_MAPPINGS = {}
    sys.modules["nodes"] = nodes
    package("mvp_pkg", HERE)
    package("kj_pkg", KJ)
    package("kj_pkg.nodes", os.path.join(KJ, "nodes"))
    V = importlib.import_module("mvp_pkg.mv_preview")
    kj = importlib.import_module("kj_pkg.nodes.preview_override_node")

    class Net(torch.nn.Module):
        latent_format = comfy.latent_formats.MiniMaxH3Video()
        model_type = None

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
    patcher = comfy.model_patcher.ModelPatcher(
        Net(), torch.device("cpu"), torch.device("cpu"))

    frames, tokens = 124, 37
    shape = [1, 24, tokens, 44, 80]

    def hooks(model):
        return [w for group in model.wrappers.get(
            ext.WrappersMP.OUTER_SAMPLE, {}).values() for w in group]

    def run(model, steps=3, during=lambda k: None):
        """Samples the way CFGGuider does, with x0 going from noise to a
        picture."""
        seen = []

        def outer(noise, latent, sampler, sigmas, mask, callback, pbar, seed,
                  latent_shapes=None):
            for k in range(steps):
                during(k)
                callback(k, noise * (1 - (k + 1) / steps), noise, steps)
            return "sampled"
        guider = types.SimpleNamespace(model_patcher=model)
        go = ext.WrapperExecutor.new_class_executor(
            outer, guider, hooks(model))
        with torch.inference_mode():
            out = go.execute(
                torch.randn(shape), torch.zeros(shape), None,
                torch.linspace(1, 0, steps + 1), None,
                lambda *a: seen.append(a[0]), True, 5, latent_shapes=[shape])
        return out, seen

    V.begin("p", "s1", 1)
    out, seen = run(V.watch(patcher, "p", "s1", "h3mv-r1", frames))
    check("without KJNodes it samples as before",
          out == "sampled" and seen == [0, 1, 2] and not sent)

    nodes.NODE_CLASS_MAPPINGS[V.NODE] = kj.ModelPreviewOverrideKJ
    model = V.watch(patcher, "p", "s1", "h3mv-r1", frames)
    plain = latent_preview.LatentPreviewer.decode_latent_to_preview_image
    out, seen = run(model)
    steps = [m for m in sent if m[1]["step"] > 0]
    check("KJNodes sends every step under our tag, to the one who asked",
          out == "sampled" and seen == [0, 1, 2]
          and {m[1]["step"] for m in steps} <= {1, 2, 3} and steps
          and all(m[0] == "kj_preview_override" and m[2] == "me"
                  and m[1]["node_id"] == "h3mv-r1" for m in sent), sent[:1])
    last = steps[-1][1]
    check("as a moving picture of the whole shot, in real time",
          last["mime"] in ("video/mp4", "image/webp") and last["image"]
          and last["fps"] == 7 and last["total"] == 3, last["mime"])
    check("KJNodes' own node class is left as it was",
          kj.ModelPreviewOverrideKJ.hidden is None)
    check("ComfyUI's preview is put back afterwards",
          latent_preview.LatentPreviewer.decode_latent_to_preview_image
          is plain)
    check("the model it was given has no preview on it", not hooks(patcher)
          and len(hooks(model)) == 2)

    del sent[:]
    seen = []

    def click(k):
        seen.append(k)
        if k == 1:
            V.ask("p", "s1", 1, V.AGAIN)
    try:
        run(model, 8, click)
        dropped = False
    except V.Dropped:
        dropped = True
    check("a click ends the shot at the step it came in",
          dropped and seen == [0, 1], seen)
    check("and ComfyUI's preview is put back then too",
          latent_preview.LatentPreviewer.decode_latent_to_preview_image
          is plain)
    V.end("p", "s1")

    class Broken(kj.ModelPreviewOverrideKJ):
        @classmethod
        def execute(cls, **kwargs):
            raise RuntimeError("another version")
    nodes.NODE_CLASS_MAPPINGS[V.NODE] = Broken
    out, seen = run(V.watch(patcher, "p", "s1", "h3mv-r1", frames))
    check("a preview that cannot start never stops the shot",
          out == "sampled" and seen == [0, 1, 2])

    names = folder_paths.get_filename_list
    folder_paths.get_filename_list = lambda kind: [
        "taesd_decoder.safetensors", "taeh3_image.safetensors",
        "taeh3.safetensors"]
    got = V._decoder()
    folder_paths.get_filename_list = lambda kind: ["taehv.safetensors"]
    check("the H3 decoder is used when it is there",
          (got, V._decoder()) == ("taeh3.safetensors", "none"), got)
    folder_paths.get_filename_list = names


if not os.path.isdir(KJ):
    print("SKIP: give the path of a ComfyUI that has ComfyUI-KJNodes")
    sys.exit(0)
main()
print("%d failed" % len(FAILS))
sys.exit(1 if FAILS else 0)
