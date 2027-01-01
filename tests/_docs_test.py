"""The README and the example workflows: links, expandable boxes, the list of
files, and the settings saved for this pack's own nodes.

Needs numpy and torch. No ComfyUI.

    python tests/_docs_test.py
"""

import fnmatch
import glob
import importlib.util
import json
import os
import re
import sys
import tempfile
import types
from unittest.mock import MagicMock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []


def check(name, bad):
    """bad lists what is wrong, so a failure says where to look."""
    bad = list(bad)
    print("%s %s" % ("FAIL" if bad else "PASS", name))
    for item in bad:
        print("     ", item)
    if bad:
        FAILS.append(name)


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


README = read("README.md")
LINES = README.split("\n")


# ---------------------------------------------------------------------------
# the README
# ---------------------------------------------------------------------------

def outside_code():
    """(line number, line) of everything that is not in a code block."""
    code = False
    for n, line in enumerate(LINES, 1):
        if line.startswith("```"):
            code = not code
        elif not code:
            yield n, line


TEXT = list(outside_code())


def anchors():
    """Every heading's anchor, made the way GitHub makes it."""
    seen, out = {}, set()
    for _, line in TEXT:
        m = re.match(r"#{1,6} (.+)", line)
        if m:
            title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m[1]).strip()
            slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            out.add("%s-%d" % (slug, n) if n else slug)
    return out


def links():
    prose = "\n".join(line for _, line in TEXT)
    found = [m[1] or m[2] for m in re.finditer(
        r'\]\(([^)\s]+)\)|(?:src|href)="([^"]+)"', prose)]
    return [x for x in found if not re.match(r"[a-z]+:", x)]


def box_faults():
    """A box is <details>, <summary>...</summary>, a blank line, the detail, a
    blank line, </details>. Without the blank lines GitHub shows the detail as
    raw text. A heading in a box can't be linked to: the box stays closed."""
    opened = 0
    for n, line in TEXT:
        where = "line %d: " % n
        if "<details" in line:
            if opened:
                yield where + "a box inside the box of line %d" % opened
            opened = n
            head, k = line, n
            if "<summary" not in line:
                head, k = line + LINES[n], n + 1
            if not re.fullmatch(r"<details><summary>.+</summary>", head):
                yield where + "no summary, or more on its line"
            if LINES[k].strip():
                yield where + "no blank line after the summary"
        if "</details" in line:
            if not opened:
                yield where + "closes a box that isn't open"
            if line != "</details>" or LINES[n - 2].strip():
                yield where + "no blank line before </details>"
            opened = 0
        if opened and re.match(r"#{1,6} ", line):
            yield where + "a heading inside a box"
    if opened:
        yield "line %d: never closed" % opened


def in_view():
    return re.sub(r"<details>.*?</details>", "", README, flags=re.S)


def listed_files():
    """What the Files tables name: files, patterns and folders."""
    rows = [line for line in README[README.index("\n## Files"):].split("\n")
            if line.startswith("| `")]
    return [x for row in rows
            for x in re.findall(r"`([^`]+)`", row.split(" | ")[0])]


def pack_files():
    for pattern in ("*.py", "web/*.js", "tests/*.py", "tests/*.mjs"):
        for path in glob.glob(os.path.join(HERE, *pattern.split("/"))):
            yield os.path.relpath(path, HERE).replace(os.sep, "/")


known = anchors()
check("every link to a heading has that heading",
      [x for x in links() if x.startswith("#") and x[1:] not in known])
check("every link to a file has that file",
      [x for x in links() if not x.startswith("#")
       and not os.path.exists(os.path.join(HERE, x.split("#")[0]))])
check("every box is whole", box_faults())
check("there are boxes, and a table of contents",
      [] if README.count("<details>") > 3 and "## Contents" in README
      else ["missing"])
check("install, warnings and requirements are outside the boxes",
      [x for x in ("git clone https://github.com/speedyrulz/"
                   "ComfyUI-H3-Motion-Context.git",
                   "Requires ComfyUI 0.34.0",
                   "latent_upscale_models",
                   "Only install this once.",
                   "ComfyUI has to see both cards",
                   "Keep it the same for every clip of a chain",
                   "are sent to that service",
                   "So are your song's lyrics",
                   "Use only computers and cloud services you trust",
                   "Keep worker ports off the internet.",
                   "Keep Spectrum off for these",
                   "**License.**")
       if " ".join(x.split()) not in " ".join(in_view().split())])

names = listed_files()
check("every file in the Files tables is there",
      [x for x in names if not glob.glob(os.path.join(HERE, *x.split("/")))])
check("every .py, panel file and test is in the Files tables",
      sorted(p for p in pack_files()
             if not any(fnmatch.fnmatch(p, x) for x in names)))

# Nexus calls its speed patches by node name; one from another pack has to be
# in the table of packs to install
packs = README[README.index("Some options need another pack:"):]
packs = packs[:packs.index("\n\n", packs.index("\n| "))]
registry = read("nexus_registry.py")
check("the packs Nexus asks for are in its table",
      [x for x in sorted(set(re.findall(r'"note": "From (ComfyUI-[\w-]+)',
                                        registry))) if x not in packs])


# ---------------------------------------------------------------------------
# the example workflows
# ---------------------------------------------------------------------------

def load_pack():
    """The pack's own node classes, with stand-ins for ComfyUI."""
    for name in ("comfy comfy.ldm comfy.ldm.minimax comfy.ldm.minimax.model "
                 "comfy.samplers comfy.utils comfy.sample comfy.sd "
                 "comfy.model_management comfy.nested_tensor "
                 "comfy.patcher_extension comfy.model_patcher comfy.lora "
                 "comfy.cli_args comfy.k_diffusion "
                 "comfy.k_diffusion.sampling comfy_execution "
                 "comfy_execution.graph_utils execution server nodes "
                 "latent_preview comfy_extras comfy_api comfy_api.latest "
                 "node_helpers").split():
        sys.modules[name] = MagicMock(name=name)
        sys.modules[name].__path__ = []
        above, _, last = name.rpartition(".")
        if above:
            setattr(sys.modules[above], last, sys.modules[name])
    samplers = sys.modules["comfy.samplers"]
    samplers.KSampler.SAMPLERS = samplers.SAMPLER_NAMES = ["euler"]
    samplers.KSampler.SCHEDULERS = ["simple"]
    folders = types.ModuleType("folder_paths")
    for kind in ("output", "input", "temp", "user"):
        path = os.path.join(TMP.name, kind)
        os.makedirs(path)
        setattr(folders, "get_%s_directory" % kind, lambda path=path: path)
    folders.base_path = TMP.name
    folders.models_dir = os.path.join(TMP.name, "models")
    folders.folder_names_and_paths = {}
    folders.get_filename_list = lambda kind: []
    folders.get_folder_paths = lambda kind: []
    folders.get_full_path = lambda *a: None
    folders.add_model_folder_path = lambda *a, **k: None
    sys.modules["folder_paths"] = folders
    spec = importlib.util.spec_from_file_location(
        "h3docs", os.path.join(HERE, "__init__.py"),
        submodule_search_locations=[HERE])
    pack = importlib.util.module_from_spec(spec)
    sys.modules["h3docs"] = pack
    spec.loader.exec_module(pack)
    return pack.NODE_CLASS_MAPPINGS


WIDGETS = ("INT", "FLOAT", "STRING", "BOOLEAN")


def widgets(cls):
    """(name, type, options) of a node's settings, in the saved order."""
    for group in ("required", "optional"):
        for name, spec in cls.INPUT_TYPES().get(group, {}).items():
            kind, opts = spec[0], spec[1] if len(spec) > 1 else {}
            if (not isinstance(kind, str) or kind in WIDGETS) \
                    and not opts.get("forceInput"):
                yield name, kind, opts


# lists that show this PC's own files
MODEL_FILES = (".safetensors", ".pth", ".pt", ".ckpt")


def wrong(kind, opts, value):
    if not isinstance(kind, str):
        return value not in kind and not str(value).endswith(MODEL_FILES)
    if kind == "BOOLEAN":
        return not isinstance(value, bool)
    if kind == "STRING":
        return not isinstance(value, str)
    if isinstance(value, bool) or not isinstance(
            value, int if kind == "INT" else (int, float)):
        return True
    return not opts.get("min", value) <= value <= opts.get("max", value)


def graphs(workflow):
    return [workflow] + workflow.get("definitions", {}).get("subgraphs", [])


TMP = tempfile.TemporaryDirectory()
NODES = load_pack()
workflows = sorted(glob.glob(os.path.join(HERE, "example_workflows", "*.json")))
check("there are example workflows", [] if workflows else ["none"])
for path in workflows:
    short = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        flow = json.load(f)
    nodes = [n for g in graphs(flow) for n in g["nodes"]]
    check(short + ": in the README", [] if short in in_view() else [short])
    check(short + ": this pack's nodes exist",
          [n["type"] for n in nodes
           if n["type"].startswith(("MiniMaxH3MotionContext", "MiniMaxH3Chain",
                                    "MiniMaxH3Nexus", "MiniMaxH3Music"))
           and n["type"] not in NODES])
    bad = []
    for node in nodes:
        if node["type"] not in NODES:
            continue
        have = node.get("widgets_values") or []
        want = list(widgets(NODES[node["type"]]))
        if len(have) < len(want):
            bad.append("%s: %d settings, needs %d" % (
                node["type"], len(have), len(want)))
        bad += ["%s: %s is %r" % (node["type"], name, value)
                for (name, kind, opts), value in zip(want, have)
                if wrong(kind, opts, value)]
        named = node.get("widgets_values_named")
        if named is not None:
            bad += ["%s: %s is %r by place, %r by name" % (
                node["type"], name, value, named[name])
                for (name, _, _), value in zip(want, have)
                if name in named and named[name] != value]
    check(short + ": saved settings fit the nodes", bad)

    def setting(kind, name):
        return [dict(zip([w[0] for w in widgets(NODES[kind])],
                         n["widgets_values"]))[name]
                for n in nodes if n["type"] == kind]

    saves = [os.path.dirname(x) for x in setting(
        "MiniMaxH3MotionContextSaveLatent", "filename_prefix")]
    # one chain from making it to upscaling it, and not Nexus's own
    check(short + ": Load and the upscale read the chain that Save writes",
          [x for x in setting("MiniMaxH3MotionContextLoadLatent", "latent_path")
           + setting("MiniMaxH3ChainUpscale", "chain_folder")
           if x not in saves])
    # Story has no idea saved, so a first run needs to be told what to do
    notes = "\n".join(str(n["widgets_values"][0]) for n in nodes
                      if n["type"] == "MarkdownNote")
    story = any(n["type"] == "MiniMaxH3MotionContextStory" for n in nodes)
    check(short + ": its note says where the prompt goes",
          ["no note"] if story and "Where the prompt goes" not in notes else [])
TMP.cleanup()

if FAILS:
    print("\n%d failed" % len(FAILS))
    sys.exit(1)
print("\nAll docs checks passed")
