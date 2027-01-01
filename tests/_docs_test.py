"""The README and the example workflows: links, expandable boxes, the list of
files, the wiring, and the settings saved for this pack's own nodes.

Needs numpy and torch. No ComfyUI.

    python tests/_docs_test.py
"""

import copy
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


# a link's fields, in the order the main canvas saves them as a list. A
# subgraph saves them by name.
LINK = ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")


def joins(a, b):
    """Can a link of type a end at type b? "*" takes anything, and a slot can
    name several types."""
    a, b = (set(str(x).upper().split(",")) for x in (a, b))
    return "*" in a | b or bool(a & b)


def link_faults(graph):
    """Each link has two ends that list it and take its type, and no slot
    lists a link that isn't there or goes elsewhere."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    links, seen = [], set()
    # (node, "inputs" or "outputs", slot number) -> the links it lists
    listed = {(n["id"], side, k): (slot.get("links") or []) if side ==
              "outputs" else [x for x in [slot.get("link")] if x is not None]
              for n in graph["nodes"] for side in ("inputs", "outputs")
              for k, slot in enumerate(n.get(side) or [])}
    edges = {}
    # a subgraph's own inputs and outputs are on its edge, under a negative id.
    # Seen from inside, its inputs are where links start.
    for edge, side, own in (("inputNode", "outputs", "inputs"),
                            ("outputNode", "inputs", "outputs")):
        if edge in graph:
            edges[graph[edge]["id"]] = graph[own]
            for k, slot in enumerate(graph[own]):
                listed[graph[edge]["id"], side, k] = slot["linkIds"]
    for link in graph["links"]:
        link = link if isinstance(link, dict) else dict(zip(LINK, link))
        links.append(link)
        if link["id"] in seen:
            yield "link %s is there twice" % link["id"]
        seen.add(link["id"])
        for end, side in (("origin", "outputs"), ("target", "inputs")):
            node, k = link[end + "_id"], link[end + "_slot"]
            where = "link %s, %s %s slot %s: " % (link["id"], end, node, k)
            if (node, side, k) not in listed:
                yield where + "not there"
                continue
            slot = edges[node][k] if node in edges else nodes[node][side][k]
            if link["id"] not in listed[node, side, k]:
                yield where + "doesn't list it"
            if not joins(link["type"], slot["type"]):
                yield where + "%s into %s" % (link["type"], slot["type"])
    ends = {(link[end + "_id"], side, link[end + "_slot"], link["id"])
            for link in links
            for end, side in (("origin", "outputs"), ("target", "inputs"))}
    for (node, side, k), ids in listed.items():
        for x in ids:
            if (node, side, k, x) not in ends:
                yield "node %s, %s %s lists link %s, which isn't there" % (
                    node, side, k, x)


def model_names(flow):
    return {x for g in graphs(flow) for n in g["nodes"]
            for x in n.get("widgets_values") or []
            if str(x).endswith(MODEL_FILES)}


# what makes a clip carry on from the one before, and what the next clip and
# an upscale need saved: (from, output, to, input). Without one of these the
# canvas still runs, with no error.
CARRY = "MiniMaxH3MotionContext"
STARTER_WIRES = (
    (CARRY + "LoadLatent", "LATENT", CARRY, "context_latent"),
    (CARRY, "latent", "SamplerCustomAdvanced", "latent_image"),
    (CARRY, "conditioning", "BasicGuider", "conditioning"),
    (CARRY, "trim_frames", CARRY + "Trim", "trim_frames"),
    (CARRY, "trim_frames", CARRY + "SaveLatent", "pin_frames"),
    (CARRY, "geiru_drop", CARRY + "Trim", "geiru_drop"),
    (CARRY, "geiru_drop", CARRY + "SaveLatent", "geiru_drop"),
    ("SamplerCustomAdvanced", "output", CARRY + "SaveLatent", "latent"),
    ("MiniMaxH3ImageToVideo", "positive", CARRY + "SaveLatent",
     "conditioning"))


def wires(flow):
    """link id -> (from, output, to, input), by name."""
    nodes = {n["id"]: n for n in flow["nodes"]}
    return {x[0]: (nodes[x[1]]["type"], nodes[x[1]]["outputs"][x[2]]["name"],
                   nodes[x[3]]["type"], nodes[x[3]]["inputs"][x[4]]["name"])
            for x in flow["links"] if x[1] in nodes and x[3] in nodes}


def cut(flow, wire):
    """Take a wire out the way ComfyUI does: both ends forget it too."""
    for x in [k for k, w in wires(flow).items() if w == wire]:
        flow["links"] = [k for k in flow["links"] if k[0] != x]
        for n in flow["nodes"]:
            for slot in n["inputs"]:
                if slot["link"] == x:
                    slot["link"] = None
            for slot in n["outputs"]:
                slot["links"] = [k for k in slot["links"] or [] if k != x]


def starter_faults(flow, known_models):
    """What keeps the starter a starter: it opens without another pack, one
    prompt box drives it, and its first run makes clip 1."""
    def of(kind):
        return [n for n in flow["nodes"] if n["type"] == kind]

    def first(kind, name):
        k = [w[0] for w in widgets(NODES[kind])].index(name)
        return [n["widgets_values"][k] for n in of(kind)]

    for n in flow["nodes"]:
        if n["type"] not in NODES and n["type"] != "MarkdownNote" \
                and n["properties"].get("cnr_id") != "comfy-core":
            yield "%s is from another pack" % n["type"]
    if flow.get("definitions", {}).get("subgraphs"):
        yield "has a subgraph"
    if of("MiniMaxH3MotionContextStory"):
        yield "has a Story node, which needs an LLM"
    boxes = of("PrimitiveStringMultiline")
    if len(boxes) != 1:
        yield "%d prompt boxes" % len(boxes)
    for kind in ("MiniMaxH3ImageToVideo", "MiniMaxH3MotionContextSaveLatent"):
        wired = [i["link"] for n in of(kind) for i in n["inputs"]
                 if i["name"] == "prompt"]
        if len(wired) != 1 or wired[0] not in [
                x for n in boxes for x in n["outputs"][0]["links"] or []]:
            yield "the prompt box doesn't reach %s" % kind
    # a fixed seed gives the same clip again on Run/Re-roll
    if [n["widgets_values"][1] for n in of("RandomNoise")] != ["randomize"]:
        yield "the seed isn't on randomize"
    if first("MiniMaxH3MotionContextLoadLatent", "clip_index") != [0]:
        yield "Load isn't at 0"
    if first("MiniMaxH3MotionContextSaveLatent", "clip_index") != [1]:
        yield "Save isn't at 1"
    there = set(wires(flow).values())
    for wire in STARTER_WIRES:
        if wire not in there:
            yield "%s %s doesn't reach %s %s" % wire
    # the files it names are the normal model, not a turbo one
    if [n["widgets_values"][1] for n in of("BasicScheduler")] != [STEPS]:
        yield "the steps aren't Nexus's %d" % STEPS
    names = model_names(flow)
    if len(names) != 4:
        yield "%d models" % len(names)
    # upper and lower case can differ: only the starter has to match the
    # download, and the fl2va file names its author's own copy
    known = {x.lower() for x in known_models}
    for x in sorted(names):
        if x.lower() not in known:
            yield "%s isn't a model of the fl2va file" % x
    # ComfyUI offers a missing model by this list, and then wants the exact
    # name, capitals too
    notes = "".join(str(n["widgets_values"][0]) for n in of("MarkdownNote"))
    for n in flow["nodes"]:
        for x in model_names({"nodes": [n]}):
            if not any(m["name"] == x and m["url"].endswith(
                    "/%s/%s" % (m["directory"], x))
                    for m in n["properties"].get("models", [])):
                yield "%s has no download of that exact name" % x
            if "`%s`" % x not in notes:
                yield "the note doesn't name %s" % x


def broken(faults, flow, breaks):
    """The breaks a check misses: each is done to a copy of a good file."""
    for name, damage in breaks.items():
        bad = copy.deepcopy(flow)
        damage(bad)
        if not list(faults(bad)):
            yield name


TMP = tempfile.TemporaryDirectory()
NODES = load_pack()
STEPS = sys.modules["h3docs.nexus_registry"].SAMPLING["steps"]
workflows = sorted(glob.glob(os.path.join(HERE, "example_workflows", "*.json")))
check("there are example workflows", [] if workflows else ["none"])
for path in workflows:
    short = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        flow = json.load(f)
    nodes = [n for g in graphs(flow) for n in g["nodes"]]
    check(short + ": in the README", [] if short in in_view() else [short])
    check(short + ": every link has both its ends",
          [x for g in graphs(flow) for x in link_faults(g)])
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


def example(name):
    with open(os.path.join(HERE, "example_workflows", name),
              encoding="utf-8") as f:
        return json.load(f)


def node(flow, kind):
    return next(n for n in flow["nodes"] if n["type"] == kind)


def rename_model(flow, name):
    """Another file in every place the starter names it."""
    loader = node(flow, "UNETLoader")
    old = loader["widgets_values"][0]
    loader["widgets_values"][0] = name
    for m in loader["properties"]["models"]:
        m.update(name=name, url=m["url"].replace(old, name))
    note = node(flow, "MarkdownNote")
    note["widgets_values"] = [note["widgets_values"][0].replace(old, name)]


starter = example("H3 Starter v1.0.json")
full = example("H3-Motion-Context v1.0 fl2va.json")
MODELS = model_names(full)


def starter_check(flow):
    return starter_faults(flow, MODELS)


check("the starter needs nothing else and starts at clip 1",
      starter_check(starter))

# the checks themselves: each has to see its own kind of damage
SAVE = "MiniMaxH3MotionContextSaveLatent"
LOAD = "MiniMaxH3MotionContextLoadLatent"
BOX = "PrimitiveStringMultiline"
check("the link check sees a broken canvas", broken(link_faults, starter, {
    "a node is gone": lambda f: f["nodes"].remove(node(f, "VAEDecode")),
    "a slot number is wrong": lambda f: f["links"][0].__setitem__(4, 99),
    "the output doesn't list it": lambda f: node(
        f, BOX)["outputs"][0]["links"].pop(),
    "the input doesn't list it": lambda f: node(
        f, "VAEDecode")["inputs"][0].update(link=None),
    "the types differ": lambda f: f["links"][0].__setitem__(5, "AUDIO"),
    "a link is gone": lambda f: f["links"].pop(),
    "a link is there twice": lambda f: f["links"].append(f["links"][0]),
    "an edge id on the main canvas": lambda f: f["links"][0].__setitem__(
        1, -10)}))
check("the link check sees a broken subgraph", broken(
    link_faults, full["definitions"]["subgraphs"][0], {
        "a slot of the edge is gone": lambda g: g["inputs"].pop(),
        "the edge doesn't list it": lambda g: g["outputs"][0].update(
            linkIds=[]),
        "the edge lists one too many": lambda g: g["inputs"][0][
            "linkIds"].append(9999),
        "the types differ": lambda g: g["links"][0].update(type="AUDIO"),
        "a node is gone": lambda g: g["nodes"].pop()}))
check("the starter check sees a file that isn't a starter", broken(
    starter_check, starter, {
        "another pack's node": lambda f: node(
            f, "VAEDecode")["properties"].update(cnr_id="comfyui-kjnodes"),
        "a node of no known pack": lambda f: node(
            f, "VAEDecode").update(properties={}),
        "two prompt boxes": lambda f: f["nodes"].append(node(f, BOX)),
        "the prompt misses Image to Video": lambda f: next(
            i for i in node(f, "MiniMaxH3ImageToVideo")["inputs"]
            if i["name"] == "prompt").update(link=None),
        "the prompt misses Save Latent": lambda f: next(
            i for i in node(f, SAVE)["inputs"]
            if i["name"] == "prompt").update(link=None),
        "a Story node": lambda f: f["nodes"].append(
            {"id": 99, "type": "MiniMaxH3MotionContextStory",
             "properties": {}}),
        "a subgraph": lambda f: f.update(definitions=full["definitions"]),
        "a fixed seed": lambda f: node(
            f, "RandomNoise").update(widgets_values=[42, "fixed"]),
        "Load at 1": lambda f: node(
            f, LOAD)["widgets_values"].__setitem__(1, 1),
        "Save at 2": lambda f: node(
            f, SAVE)["widgets_values"].__setitem__(1, 2),
        "another model": lambda f: rename_model(f, "mine.safetensors"),
        "a model name in other capitals": lambda f: node(
            f, "UNETLoader")["widgets_values"].__setitem__(
                0, "MiniMax_H3_fl2va_pruned_int8_convrot.safetensors"),
        "a model without a download": lambda f: node(
            f, "CLIPLoader")["properties"].pop("models"),
        "a note with another name": lambda f: node(
            f, "MarkdownNote").update(widgets_values=["nothing"]),
        "a turbo model's steps": lambda f: node(
            f, "BasicScheduler")["widgets_values"].__setitem__(1, 8),
        "a model is missing": lambda f: f["nodes"].remove(
            node(f, "VAELoader"))}))
check("the starter check sees a wire that is gone", broken(
    starter_check, starter, {
        "%s %s to %s %s" % wire: lambda f, wire=wire: cut(f, wire)
        for wire in STARTER_WIRES}))
TMP.cleanup()

if FAILS:
    print("\n%d failed" % len(FAILS))
    sys.exit(1)
print("\nAll docs checks passed")
