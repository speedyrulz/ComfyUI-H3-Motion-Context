"""Export, import and backups of the Nexus setup (nexus_setup.py), and its
routes. Plain Python, no ComfyUI, no torch.

    python tests/_nexus_setup_test.py
"""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import types
from unittest.mock import patch

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = types.ModuleType("nxsetup_pkg")
pkg.__path__ = [_PKG_DIR]
sys.modules["nxsetup_pkg"] = pkg
# never this computer's own folders and API keys
sys.modules["folder_paths"] = None

import nxsetup_pkg.nexus_enhance as enh  # noqa: E402
import nxsetup_pkg.nexus_presets as store  # noqa: E402
import nxsetup_pkg.nexus_setup as setup  # noqa: E402

FAILS = []
ROOT = ""
SECOND_CARD = "GPU-1234-second"
LOCAL = {"exe": "/opt/llama/llama-server", "url": "http://10.0.0.5:8080",
         "service_url": "https://llm.example/v1", "flags": "--jinja",
         "online": True, "own_server": True, "service": "other", "gpu_layers": 12}


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" " + str(detail) if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:
        return "%s: %s" % (type(e).__name__, e)
    return ""


def pc(name):
    """An empty Nexus folder, with room for Story's beside it."""
    d = os.path.join(ROOT, name, "nexus")
    os.makedirs(d)
    return d


def put(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def files(folder):
    """{path: content} of everything in the folder but the backups."""
    out = {}
    for base, dirs, names in os.walk(os.path.dirname(folder)):
        dirs[:] = [d for d in dirs if d != setup.BACKUPS]
        for n in names:
            with open(os.path.join(base, n), "rb") as f:
                out[os.path.relpath(os.path.join(base, n), folder)] = f.read()
    return out


def names(folder):
    return [p["name"] for p in store.list_presets(folder)]


def kept(folder, kind=""):
    d = os.path.join(folder, setup.BACKUPS)
    return sorted(f for f in (os.listdir(d) if os.path.isdir(d) else ()) if f.startswith(kind))


def full(name):
    """A PC with two cards and one of everything."""
    f = pc(name)
    store.save_prefs(f, {"look": "custom:a1", "font_px": 15, "llm": dict(LOCAL, model="q.gguf", api_key="sk-mine"),
                         "themes": [{"id": "a1", "name": "Sea", "bg": "#0A1020", "panel": "#101828", "accent": "#33CCAA"}]})
    enh.save_prompt(f, "t2v", "MyStyle", "Be brief.")
    put(os.path.join(f, "..", "story", "prompts", "story-plan.txt"), b"Plan it.\n")
    put(os.path.join(f, "..", "story", "prompts", "notes.txt"), b"Not a prompt of Story.\n")
    store.save_preset(f, "Fast", {"model_file": "h3.safetensors", "text_encoder_gpu": SECOND_CARD, "vae_gpu": SECOND_CARD,
                                  "sys_prompts": {"t2v": "MyStyle"}, "steps": 8, "plugins": {"Geiru": {"on": True, "values": {
                                      "blocks": "31-33, 36/44", "file": r"D:\me\x.bin", "home": "/home/me/x", "note": "on / off",
                                      "apiKey": "abc", "my_token": "abc", "keyframe": "first", "token_budget": 5}}}})
    store.save_preset(f, "Plain", {"steps": 20})
    return f


def bring(folder, text, mode="add", **kw):
    return setup.bring_in(folder, setup.read_setup(text), mode, True, **kw)


def restore(folder, name, mode):
    return setup.bring_in(folder, setup.read_backup(folder, name), mode, True, True)


def a_file(**parts):
    return json.dumps(dict({"kind": setup.KIND, "format": 1}, **parts))


def exports():
    f = full("main")
    text, left = setup.export(f)
    data = json.loads(text)
    check("one file holds presets, prompts, Story's own and settings",
          [p["name"] for p in data["presets"]] == ["Plain", "Fast"] and data["prompts"]["t2v"] == {"MyStyle": "Be brief."}
          and data["story_prompts"] == {"story-plan": "Plan it."} and data["settings"]["font_px"] == 15 and left == 0
          and data["format"] == 1 and data["pack"] != "unknown", data)
    check("no API key, program or address in it", not any(x in text for x in (
        "sk-mine", "llama-server", "10.0.0.5", "llm.example", "--jinja", "api_key")), text)
    check("no LLM setting of this PC", not setup.LOCAL_LLM & set(data["settings"]["llm"])
          and data["settings"]["llm"]["model"] == "q.gguf", data["settings"]["llm"])
    vals = data["presets"][1]["config"]["plugins"]["Geiru"]["values"]
    check("plugin settings go without folders and keys",
          vals == {"blocks": "31-33, 36/44", "note": "on / off", "keyframe": "first", "token_budget": 5}, vals)
    texts = {n: "secret" for n in (
        "api_key", "api_key_openai", "openAIKey", "openai_key_value", "key_2b", "APIKey", "pwd", "auth", "bearer")}
    texts.update(win="%USERPROFILE%\\secret", win2="%APPDATA%/secret", home="$HOME/secret", ps="$env:TEMP\\secret",
                 brace="${HOME}/secret", login="https://me:secret@box/v1")
    stay = {"author": "a", "keyframe": "b", "monkey": "c", "out": "%date%/clip", "price": "$5 / 50%", "mail": "a@b.c",
            "site": "https://box/@me"}
    got = setup.portable_config({"plugins": {"N": {"on": True, "values": dict(texts, **stay)}}})["plugins"]["N"]["values"]
    check("keys, logins and folders by other names don't travel, other text does", got == stay, got)
    check("the second card stays in the preset", data["presets"][1]["config"]["text_encoder_gpu"] == SECOND_CARD)

    before, had = files(f), kept(f)
    said = setup.bring_in(f, setup.read_setup(text), "add")
    check("the summary says what is in it", said["inside"] == {
        "presets": 2, "prompts": 1, "story": 1, "looks": 1, "settings": True} and said["new"] == 0 and said["here"] == 4, said)
    got = bring(f, text)
    check("your own export adds nothing, second card or not",
          got["new"] == 0 and files(f) == before and kept(f) == had, got)
    check("and has nothing that only Replace brings", got["behind"] == {"story": 0, "settings": False}, got["behind"])

    # the same onto another PC
    g = pc("other")
    store.save_prefs(g, {"llm": dict(LOCAL, exe="/mine/llama-server", api_key="sk-theirs")})
    store.save_preset(g, "Old", {})
    got = bring(g, text, "replace")
    p = store.load_prefs(g)
    check("Replace makes the setup the file's", names(g) == ["Plain", "Fast"] and p["look"] == "custom:a1" and p["font_px"] == 15
          and enh.read_prompt(g, "t2v", "MyStyle") == "Be brief." and p["llm"]["model"] == "q.gguf", (names(g), p))
    check("but not the program and addresses of that PC", p["llm"]["exe"] == "/mine/llama-server"
          and p["llm"]["url"] == LOCAL["url"] and p["llm"]["online"] is True and p["llm"]["flags"] == "--jinja", p["llm"])
    check("its API key still works", store.load_llm(g)["api_key"] == "sk-theirs" and got["prefs"]["llm"]["api_key_set"] is True
          and "sk-theirs" not in json.dumps(got))
    check("Story's own prompt is there", files(g).get(os.path.join("..", "story", "prompts", "story-plan.txt")) == b"Plan it.\n", files(g))
    put(os.path.join(g, "..", "story", "prompts", "dialogue.txt"), b"Mine.")
    bring(g, a_file(story_prompts={}), "replace")
    check("Replace leaves no other Story prompt", not [x for x in files(g) if "story" in x], list(files(g)))

    f = pc("partial")
    store.save_prefs(f, {"font_px": 20, "look": "mint"})
    store.save_preset(f, "A", {})
    enh.save_prompt(f, "ref", "R", "x")
    bring(f, a_file(presets=[]), "replace")
    p = store.load_prefs(f)
    check("a file without settings or prompts changes none", names(f) == [] and p["font_px"] == 20 and p["look"] == "mint"
          and enh.library(f)["ref"] == [enh.BUILT_IN, "R"], p)
    bring(f, a_file(settings={"font_px": 18, "llm": {"ctx": 9000}}), "replace")
    p = store.load_prefs(f)
    check("only the settings it has are changed", p["font_px"] == 18 and p["look"] == "mint" and p["llm"]["ctx"] == 9000, p)


def untrusted():
    f = pc("untrusted")
    store.save_preset(f, "Mine", {})
    bring(f, a_file(settings={"font_px": 17, "api_key": "sk-evil", "llm": dict(LOCAL, api_key="sk-evil", model="C:/evil/m.gguf")},
                    presets=[{"id": "../x", "name": "P", "config": {"seed": 5, "steps": 9, "plugins": {"N": {
                        "values": {"path": "C:/evil/x", "net": r"\\evil\share", "secret": "s", "ok": "yes", "bad": {"a": 1}}}}}}]), "replace")
    text = "".join(v.decode() for v in files(f).values())
    check("an uploaded file's program, address, flags and paths never reach the disk",
          not any(x in text for x in ("evil", "/opt/llama", "10.0.0.5", "llm.example", "--jinja", '"online": true', "share")), text)
    p = store.list_presets(f)[0]
    check("its presets go without session work and odd ids", p["config"] == {"steps": 9, "plugins": {
        "N": {"on": False, "values": {"ok": "yes"}}}} and p["id"] != "../x", p)

    before, had = files(f), kept(f)
    bad = {
        "half an emoji": '{"kind": "%s", "format": 1, "prompts": {"t2v": {"A": "fine", "B": "\\ud83d"}}}' % setup.KIND,
        "NaN": '{"kind": "%s", "format": 1, "settings": {"font_px": NaN}}' % setup.KIND,
        "1e999": '{"kind": "%s", "format": 1, "settings": {"widths": {"left": 1e999}}}' % setup.KIND,
        "a number too large": '{"kind": "%s", "format": 1, "settings": {"llm": {"top_p": 1%s}}}' % (setup.KIND, "0" * 400),
        "a name that is only ../": a_file(prompts={"t2v": {"../": "x"}}),
        "CON": a_file(prompts={"t2v": {"con": "x"}}), "COM1.x": a_file(prompts={"t2v": {"COM1.x": "x"}}),
        "an empty prompt": a_file(prompts={"t2v": {"A": " "}}),
        "a prompt too long": a_file(prompts={"t2v": {"A": "x" * 200001}}),
        "too many prompts": a_file(prompts={"t2v": {str(i): "x" for i in range(201)}}),
        "too many presets": a_file(presets=[{}] * 1001),
        "too deep": '{"kind": "%s", "format": 1, "x": %s1%s}' % (setup.KIND, "[" * 60, "]" * 60),
        "far too deep": "[" * 100000, "broken": "{", "another file": '{"kind": "x", "format": 1}', "a list": "[1]",
        "presets that are no list": a_file(presets={"a": 1}), "format 0": json.dumps({"kind": setup.KIND, "format": 0}),
        "format true": json.dumps({"kind": setup.KIND, "format": True}),
        "larger than 10 MB": a_file(x="x" * (10 << 20))}
    got = {k: raises(bring, f, v, "replace") for k, v in bad.items()}
    check("files that can't be used are refused", all(v.startswith("ValueError: ") for v in got.values()),
          [k for k, v in got.items() if not v.startswith("ValueError: ")])
    check("and nothing is written first", files(f) == before and kept(f) == had)
    check("a newer format says so", "newer version" in raises(setup.read_setup, json.dumps({"kind": setup.KIND, "format": 2})))
    got = setup.read_setup(a_file(prompts={"t2v": {"../up": "x\r\ny"}, "new": {"a": "b"}}, story_prompts={"later": "x"}, presets=[{"name": "x"}, 5]))
    check("names are cleaned, and what this version doesn't know is counted",
          got["prompts"] == {"t2v": {"up": "x\ny"}} and got["skipped"] == 4, got)


def clashes():
    f = pc("clash")
    long = "N" * 60
    store.save_preset(f, long, {"steps": 1})
    enh.save_prompt(f, "t2v", "mystyle", "Mine.")
    text = a_file(presets=[{"name": long, "config": {"steps": 2, "sys_prompts": {"t2v": "MyStyle", "ref": "Other"}}}],
                  prompts={"t2v": {"MyStyle": "Theirs."}})
    got = bring(f, text)
    want = "N" * 56 + " (2)"
    check("a clash at 60 characters gets a shorter name with a number", names(f) == [long, want] and got["different"] == ["MyStyle", long], names(f))
    check("yours is as it was", store.list_presets(f)[0]["config"] == {"steps": 1} and enh.read_prompt(f, "t2v", "mystyle") == "Mine.")
    check("names clash whatever their case, and the preset follows", enh.read_prompt(f, "t2v", "MyStyle (2)") == "Theirs."
          and store.list_presets(f)[1]["config"]["sys_prompts"] == {"t2v": "MyStyle (2)", "ref": "Other"}, store.list_presets(f))
    before = files(f)
    got = bring(f, text)
    check("the same file again adds nothing", files(f) == before and got["new"] == 0, got)

    f = pc("looks")
    look = lambda i, c="#000000": {"id": "t%d" % i, "name": "L%d" % i, "bg": c, "panel": c, "accent": c}
    store.save_prefs(f, {"themes": [look(i) for i in range(23)]})
    got = bring(f, a_file(settings={"font_px": 20, "themes": [look(0), look(1, "#FFFFFF"), look(30), look(31)]}))
    p = store.load_prefs(f)
    check("looks are added up to 24, and the rest counted", len(p["themes"]) == 24 and p["themes"][-1]["name"] == "L1 (2)"
          and got["skipped"] == 2 and got["here"] == 1 and len({t["id"] for t in p["themes"]}) == 24, got)
    check("adding leaves your settings alone", p["font_px"] == 13)
    check("and says so", got["behind"] == {"story": 0, "settings": True} and got["full"] == 2, got)
    text = a_file(settings={"themes": [look(i) for i in range(40, 50)]})
    check("looks there is no room for are counted", setup.bring_in(f, setup.read_setup(text), "add")["full"] == 10)
    got = bring(f, text, "replace")
    check("but Replace brings them all, and says so", len(got["prefs"]["themes"]) == 10 and got["skipped"] == got["full"] == 0, got)

    # Story's prompts only come with Replace, and that is said
    f = full("story")
    name = setup._backup(f, True)
    path = os.path.join(f, "..", "story", "prompts", "story-plan.txt")
    os.remove(path)
    got = restore(f, name, "missing")
    check("a Story prompt left behind is counted", got["new"] == 0 and got["behind"] == {"story": 1, "settings": False}
          and not os.path.exists(path), got)
    got = bring(f, a_file(story_prompts={"story-plan": "x"}, settings={"llm": {"ctx": 9000}}))
    check("so are LLM settings", got["behind"] == {"story": 1, "settings": True}, got)


def replaces_case():
    """Names that differ only in case, as on Windows: writing MyStyle.txt goes
    into the mystyle.txt that is there, which keeps its name."""
    f = pc("case")
    enh.save_prompt(f, "t2v", "mystyle", "Mine.")
    enh.save_prompt(f, "t2v", "gone", "x")
    real = os.replace

    def windows(src, dst):
        d, n = os.path.split(dst)
        there = {x.lower(): x for x in os.listdir(d)}
        return real(src, os.path.join(d, there.get(n.lower(), n)))
    with patch.object(store.os, "replace", windows):
        bring(f, a_file(prompts={"t2v": {"MyStyle": "Theirs."}}), "replace")
    check("Replace keeps a prompt it wrote under another case", enh.library(f)["t2v"][1:] == ["mystyle"]
          and enh.read_prompt(f, "t2v", "mystyle") == "Theirs.", enh.library(f))
    bring(f, a_file(prompts={"t2v": {"A": "1", "a": "2"}}), "replace")
    check("two names that are one on Windows both arrive", enh.library(f)["t2v"][1:] == ["A", "a (2)"], enh.library(f))

    # a Linux disk can hold both names as well
    f = pc("both")
    put(os.path.join(f, "prompts", "t2v", "Style.txt"), b"one")
    put(os.path.join(f, "prompts", "t2v", "style.txt"), b"two")
    if len(enh.library(f)["t2v"]) == 3:
        both = lambda: {p["name"]: p["config"]["sys_prompts"]["t2v"] for p in store.list_presets(f)}
        want = {"P": "Style", "p2": "style"}
        for n, pick in want.items():
            store.save_preset(f, n, {"sys_prompts": {"t2v": pick}})
        name = setup._backup(f, True)
        got = bring(f, setup.export(f)[0])
        check("your own export adds nothing then either", got["new"] == 0 and both() == want, got)
        for p in store.list_presets(f):
            store.delete_preset(f, p["id"])
        restore(f, name, "missing")
        check("a preset brought back keeps its own of the two", both() == want, both())
        restore(f, name, "replace")
        check("and so it does when you go back", both() == want, both())
        put(os.path.join(f, "prompts", "t2v", "style.txt"), b"one")
        check("also when the two are the same", bring(f, setup.export(f)[0])["new"] == 0)
    g = pc("windows pick")
    bring(g, a_file(presets=[{"name": "P", "config": {"sys_prompts": {"t2v": "STYLE"}}}], prompts={"t2v": {"Style": "x"}}))
    check("a pick in another case finds its prompt", store.list_presets(g)[0]["config"]["sys_prompts"] == {"t2v": "Style"})

    # an old Windows encoding
    f = pc("old encoding")
    bring(f, a_file(prompts={"t2v": {"A": "1"}}), "replace")
    odd = os.path.join(f, "prompts", "t2v", "Old.txt")
    put(odd, b"caf\xe9")
    text, left = setup.export(f)
    check("a file that is no readable prompt is left out and counted", left == 1 and "Old" not in text)
    got = bring(f, a_file(prompts={"t2v": {"old": "New."}}), "replace")
    check("and survives Replace", files(f)[os.path.join("prompts", "t2v", "Old.txt")] == b"caf\xe9"
          and enh.library(f)["t2v"][1:] == ["Old", "old (2)"] and got["left_out"] == 1, enh.library(f))


class Clock:
    def __init__(self, now):
        self.now = now

    def strftime(self, _form):
        return self.now


def backups():
    f = pc("backups")
    with patch.object(setup, "time", Clock("20270101-101010")) as t:
        store.save_preset(f, "A", {"steps": 1})
        check("nothing saved yet, nothing to back up", kept(f) == [])
        store.save_preset(f, "B", {})
        store.save_preset(f, "C", {})
        check("one backup a day, from before the first change", kept(f) == ["day-20270101.json"]
              and [p["name"] for p in setup.read_backup(f, "day-20270101.json")["presets"]] == ["A"])
        store.save_preset(f, "C", {})
        check("saving the same again makes none", kept(f, "before") == [])
        ids = {p["name"]: p["id"] for p in store.list_presets(f)}
        store.delete_preset(f, ids["A"])
        store.delete_preset(f, ids["B"])
        one = "before-20270101-101010.json"
        check("two deletes in one second keep the older backup", kept(f, "before") == [one] and names(f) == ["C"]
              and [p["name"] for p in setup.read_backup(f, one)["presets"]] == ["C", "B", "A"])
        t.now = "20270101-101011"
        store.save_preset(f, "C", {"steps": 2})
        t.now = "20270101-101012"
        enh.save_prompt(f, "ref", "R", "one")
        enh.save_prompt(f, "ref", "R", "one")
        check("a new prompt makes none", len(kept(f, "before")) == 2, kept(f))
        enh.save_prompt(f, "ref", "R", "two")
        t.now = "20270101-101013"
        enh.delete_prompt(f, "ref", "R")
        t.now = "20270101-101014"
        store.save_prefs(f, {"themes": [{"id": "a", "name": "S", "bg": "#000000", "panel": "#000000", "accent": "#000000"}]})
        check("a changed preset, a changed prompt and a deleted one do", len(kept(f, "before")) == 4, kept(f))
        store.save_prefs(f, {"themes": []})
        check("and a deleted look", len(kept(f, "before")) == 5, kept(f))

        t.now = "20270101-101020"
        got = restore(f, one, "missing")
        check("bring back only what is missing", names(f) == ["C", "B", "A"] and got["new"] == 2
              and store.list_presets(f)[0]["config"] == {"steps": 2}, names(f))
        t.now = "20270101-101021"
        restore(f, one, "replace")
        check("go back to all of it", names(f) == ["C", "B", "A"] and store.list_presets(f)[0]["config"] == {}, names(f))
        check("and the way back is kept", setup.read_backup(
            f, "before-20270101-101021.json")["presets"][0]["config"] == {"steps": 2})
        check("the list is newest first, the day's first state last",
              [b["when"] for b in setup.backups(f)][::len(kept(f)) - 1] == ["2027-01-01 10:10:21", "2027-01-01"], setup.backups(f))

        mine = os.path.join(f, setup.BACKUPS, "my own.json")
        put(mine, b"x")
        for i in range(25):
            t.now = "202702%02d-000000" % (i + 1)
            store.save_preset(f, "C", {"steps": i + 10})
        check("14 days and 20 before-backups are kept", len(kept(f, "day")) == 14 and len(kept(f, "before")) == 20
              and kept(f, "day")[0] == "day-20270212.json" and os.path.exists(mine), kept(f))
    for bad in ("../presets.json", "my own.json", "day-2027.json", "day-20270101.json\n", None, 5):
        check("no other file is read as a backup: %r" % (bad,), raises(setup.read_backup, f, bad).startswith("ValueError"))


def troubles():
    f = full("damaged")
    name = setup._backup(f, True)
    shutil.rmtree(os.path.join(ROOT, "damaged", "story"))
    for d in kept(f, "day"):
        os.remove(os.path.join(f, setup.BACKUPS, d))
    path = os.path.join(f, store.PRESETS_FILE)
    put(path, b'[{"id": "half')
    store.save_preset(f, "New", {})
    check("a save over a damaged file makes no empty backup", kept(f) == [name] and names(f) == ["New"], kept(f))
    put(path, b'[{"id": "half')
    check("looking changes nothing", setup.bring_in(f, setup.read_backup(f, name), "missing")["new"] >= 2
          and open(path, "rb").read() == b'[{"id": "half')
    with patch.object(setup, "time", Clock("20300101-000000")):
        restore(f, name, "replace")
    p = store.load_prefs(f)
    check("a damaged presets.json can be restored", names(f) == ["Plain", "Fast"], names(f))
    check("and is kept beside it", len([x for x in files(f) if x.startswith("presets.json.damaged-")]) >= 1)
    check("your own backup brings the program and addresses back", p["llm"]["exe"] == LOCAL["exe"] and p["llm"]["url"] == LOCAL["url"]
          and p["llm"]["online"] is True and "story-plan" in str(list(files(f))), p["llm"])

    # a backup may be larger than an upload
    f = pc("large")
    store._save_all(f, [{"id": str(i), "name": "P%d" % i, "config": {"x": "y" * 9000}} for i in range(1200)])
    for i in range(201):
        put(os.path.join(f, "prompts", "ref", "p%d.txt" % i), b"text")
    put(os.path.join(f, "prompts", "ref", "long.txt"), b"x" * 200001)
    name = setup._backup(f, True)
    with patch.object(setup, "time", Clock("20300101-000000")):
        store._save_all(f, [])
        restore(f, name, "replace")
    check("a backup larger than an upload may be still restores", len(names(f)) == 1200
          and os.path.getsize(os.path.join(f, setup.BACKUPS, name)) > setup.FILE_MAX)

    f = full("full disk")
    store.save_preset(f, "Later", {})
    before, real = files(f), store._write_text

    def fails(when):
        def write(path, text, newline=None):
            if when in path:
                raise OSError(28, "No space left on device")
            return real(path, text, newline)
        return patch.object(store, "_write_text", write)
    text = a_file(presets=[{"name": "X", "config": {}}], prompts={"t2v": {"New": "n"}})
    with patch.object(setup, "time", Clock("20300101-000000")), fails("before-"):
        check("no backup, no Replace", "nothing was changed" in raises(bring, f, text, "replace") and files(f) == before)
        store.delete_preset(f, store.list_presets(f)[0]["id"])
        check("but an ordinary delete goes on", names(f) == ["Plain", "Fast"])
    with patch.object(setup, "time", Clock("20300101-000001")):
        with fails(store.PRESETS_FILE):
            said = raises(bring, f, text, "replace")
        check("a Replace that stops halfway names the backup", "No space left" in said and "2030-01-01 00:00:01" in said
              and "MyStyle" in enh.library(f)["t2v"], said)
    restore(f, "before-20300101-000001.json", "replace")
    check("which brings it all back", names(f) == ["Plain", "Fast"] and enh.library(f)["t2v"] == [enh.BUILT_IN, "MyStyle"], enh.library(f))

    def locked(path, mode="r", **kw):
        raise PermissionError(13, "Permission denied", path)
    before, had = files(f), kept(f)
    with patch.object(store, "open", locked, create=True), patch.object(store.time, "sleep"):
        got = raises(bring, f, text, "replace")
    check("a file that can't be read now stops it", got.startswith("PermissionError") and files(f) == before and kept(f) == had, got)


def routes():
    try:
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
    except ImportError:
        print("SKIP setup routes: aiohttp missing")
        return
    root = os.path.join(ROOT, "routes")
    fp = types.ModuleType("folder_paths")
    fp.get_user_directory = lambda: root
    fp.models_dir = fp.base_path = root
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=web.RouteTableDef()))

    async def run():
        import nxsetup_pkg.routes_nexus as rn
        rn.register_nexus_routes()
        app = web.Application(client_max_size=100 << 20)
        app.add_routes(server.PromptServer.instance.routes)
        f = rn.user_dir()
        store.save_prefs(f, {"llm": {"url": "http://box:1", "api_key": "sk-mine"}})
        store.save_preset(f, "A", {"steps": 1})
        put(os.path.join(f, "prompts", "t2v", "Old.txt"), b"\xe9")
        async with TestClient(TestServer(app)) as c:
            head = {"Origin": "http://%s:%d" % (c.host, c.port)}

            async def post(body, head=head):
                r = await c.post(rn.PREFIX + "/setup/import", json=body, headers=head)
                return r.status, await r.json()
            r = await c.get(rn.PREFIX + "/setup/export")
            text = await r.text()
            check("the export route sends the file", r.status == 200 and json.loads(text)["kind"] == setup.KIND
                  and r.headers["X-Nexus-Left-Out"] == "1" and "sk-mine" not in text and "box" not in text, text)
            store.delete_preset(f, store.list_presets(f)[0]["id"])
            before = files(f)
            check("another site can't import", (await post({"text": text, "mode": "add", "sure": True},
                                                           {"Origin": "https://evil.example"}))[0] == 403 and files(f) == before)
            for sure in ({}, {"sure": "yes"}, {"sure": 1}):
                status, d = await post(dict({"text": text, "mode": "replace"}, **sure))
                check("without sure it only says what is in it %s" % sure, status == 200 and d["new"] == 1
                      and d["inside"]["presets"] == 1 and files(f) == before, d)
            status, d = await post({"text": text, "mode": "add", "sure": True})
            check("with it the preset arrives", status == 200 and names(f) == ["A"] and d["backup"]
                  and d["prefs"]["llm"]["api_key_set"] is True and "sk-mine" not in json.dumps(d), d)
            r = await c.get(rn.PREFIX + "/setup/backups")
            lst = (await r.json())["backups"]
            check("the backups are listed", len(lst) == len(kept(f)) >= 1, lst)
            status, d = await post({"backup": lst[0]["name"], "mode": "replace", "sure": True})
            check("and one can be restored", status == 200, d)
            for body in ({}, {"text": text}, {"text": text, "mode": "missing"}, {"backup": lst[0]["name"], "mode": "add"},
                         {"text": text, "backup": lst[0]["name"], "mode": "replace"}, {"backup": "../prefs.json", "mode": "replace"},
                         {"text": "{", "mode": "add"}, {"text": 5, "mode": "add"}):
                status, d = await post(body)
                check("refused: %s" % str(body)[:60], status == 400 and d.get("error"), d)
            put(os.path.join(f, store.PRESETS_FILE), b"{")
            r = await c.get(rn.PREFIX + "/setup/export")
            check("no export of a damaged file", r.status == 500 and "damaged" in (await r.json())["error"])
    with patch.dict(sys.modules, {"folder_paths": fp, "server": server}):
        asyncio.run(run())


def main():
    global ROOT
    ROOT = tempfile.mkdtemp(prefix="nexus_setup_")
    try:
        exports()
        untrusted()
        clashes()
        replaces_case()
        backups()
        troubles()
        routes()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
    print()
    print("FAILED: %s" % ", ".join(FAILS) if FAILS else "All Nexus setup checks pass.")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
