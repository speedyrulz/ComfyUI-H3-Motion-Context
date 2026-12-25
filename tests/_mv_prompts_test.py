"""The music video's shot ideas and prompts (mv_prompts.py): the template
against story_engine's checks, which pictures are sent, the presets and a
stand-in LLM. No torch, no ComfyUI.

    python tests/_mv_prompts_test.py
"""

import copy
import os
import re
import sys
import types

_PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILS = []

pkg = types.ModuleType("mvprompt_pkg")
pkg.__path__ = [_PKG_DIR]
sys.modules["mvprompt_pkg"] = pkg

from mvprompt_pkg import mv_prompts as W        # noqa: E402
from mvprompt_pkg import mv_shots as M          # noqa: E402
from mvprompt_pkg import story_engine as eng    # noqa: E402


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name
          + (" " + str(detail) if detail != "" and not ok else ""))
    if not ok:
        FAILS.append(name)


def raises(kind, fn, *a, **k):
    try:
        fn(*a, **k)
    except kind as e:
        return str(e) or "raised"
    return ""


ANN = {"name": "ann.png", "role": "performer", "who": "Ann",
       "note": "a woman with short red hair and a green jacket"}
BO = {"name": "bo.png", "role": "performer", "who": "Bo",
      "note": "a man with a grey beard"}
ROOF = {"name": "roof.png", "role": "scene", "note": "A rooftop with bulbs"}


def words(text, start, step=0.4):
    return [{"w": w, "start": start + i * step,
             "end": start + i * step + 0.3}
            for i, w in enumerate(text.split())]


def make(cast=(ANN,), language="en"):
    a = "I walk the line tonight"
    b = "and you follow me"
    c = "oh <d>[en]bad</d> news"
    plan = {
        "id": "x-abcdef", "version": 1,
        "song": {"start": 0, "end": 600, "samples": 25 * 44100,
                 "rate": 44100},
        "stem": {"source": "separated"}, "analysis": None,
        "lyrics": {"language": language, "text": a + "\n" + b,
                   "words": words(a, 1.0) + words(b, 6.0) + words(c, 16.0),
                   "lines": [
                       {"text": a, "start": 1.0, "end": 2.9, "singer": "Ann"},
                       {"text": b, "start": 6.0, "end": 7.5, "singer": "Bo"},
                       {"text": c, "start": 16.0, "end": 17.5,
                        "singer": ""}]},
        "cast": [dict(x) for x in cast], "style": "grainy 16mm film",
        "settings": {"context_length": 22},
        "shots": [
            {"id": "a", "start": 0, "join": "cut", "sings": True,
             "show_singer": True, "section": "verse"},
            {"id": "b", "start": 134, "join": "continue", "sings": True,
             "show_singer": True, "section": "verse"},
            {"id": "c", "start": 260, "join": "cut", "sings": False,
             "show_singer": True, "section": "chorus"},
            {"id": "d", "start": 370, "join": "cut", "sings": True,
             "show_singer": True, "section": "chorus"},
            {"id": "e", "start": 480, "join": "cut", "sings": False,
             "show_singer": False, "section": "outro"}]}
    return M.normalize(plan)


def speech(prompt):
    return re.findall(r"<d>(.*?)</d>", prompt)


def layout_of(prompt, fields):
    return (eng.field_names(prompt) == fields
            and not eng.missing_fields(prompt, fields)
            and prompt.startswith(fields[0] + ":\n"))


def read(name):
    with open(os.path.join(_PKG_DIR, "prompts", name), "r",
              encoding="utf-8") as f:
        return f.read()


def template_checks():
    check("the field lists are the prompt files' own",
          eng.field_names(read(os.path.join("story", "first-ref.txt")))
          == W.REF_FIELDS and eng.field_names(read("t2v.txt"))
          == W.T2V_FIELDS,
          eng.field_names(read(os.path.join("story", "first-ref.txt"))))

    for label, cast in (("one performer", (ANN,)),
                        ("two performers and a scene", (ANN, BO, ROOF)),
                        ("no cast", ()), ("a scene only", (ROOF,))):
        p = W.write_all(W.fill_ideas(make(cast)))
        problems = []
        for shot in p["shots"]:
            refs = W.refs_for(p, shot)
            fields = W.REF_FIELDS if refs else W.T2V_FIELDS
            want = W._sung(p, shot)
            prompt = shot["prompt"]
            if not layout_of(prompt, fields):
                problems.append((shot["id"], "layout"))
            if eng.check_speech(prompt, want) != ([], []):
                problems.append((shot["id"], eng.check_speech(prompt, want)))
            if not want and "<d>" in prompt:
                problems.append((shot["id"], "speech in a silent shot"))
            if W.check(p, shot):
                problems.append((shot["id"], W.check(p, shot)))
            if "[Shot 1]" not in prompt or "[Shot 2]" in prompt:
                problems.append((shot["id"], "shots"))
            used = {int(n) for n in re.findall(r"<Subject (\d+)>", prompt)}
            if used != set(range(1, len(refs) + 1)):
                problems.append((shot["id"], "subjects", used, len(refs)))
        check("every prompt passes the checks: %s" % label, not problems,
              problems)

    p = make((ANN, BO, ROOF))
    shot = {s["id"]: s for s in p["shots"]}
    check("the words and their start are what the test plans",
          [s["id"] for s in p["shots"]] == list("abcde")
          and [x["text"] for x in M.shot_words(p, shot["a"])] ==
          ["I walk the line tonight"], [M.shot_words(p, s)
                                        for s in p["shots"]])
    check("only the singer named by the words is sent, then the scene",
          [c["name"] for c in W.refs_for(p, shot["a"])] ==
          ["ann.png", "roof.png"]
          and [c["name"] for c in W.refs_for(p, shot["b"])] ==
          ["bo.png", "roof.png"], W.refs_for(p, shot["a"]))
    check("with no name, every performer is sent",
          [c["name"] for c in W.refs_for(p, shot["c"])] ==
          ["ann.png", "bo.png", "roof.png"])
    check("no singer shown sends the scene alone",
          [c["name"] for c in W.refs_for(p, shot["e"])] == ["roof.png"])
    told = copy.deepcopy(p)
    told["cast"] = [dict(ANN, who="Ann, the lead singer"),
                    dict(BO, who="Bo, the drummer"), ROOF]
    check("a name with a description is still that singer",
          [c["name"] for c in W.refs_for(told, shot["b"])] ==
          ["bo.png", "roof.png"], W.refs_for(told, shot["b"]))
    both = dict(shot["b"], singer="Ann & Bo")
    check("and sings their own line when both are on screen",
          "<Subject 2> (S1) sings: <d>[en]and you follow me</d>."
          in W.template(told, both), W.template(told, both))
    a = W.template(p, shot["a"])
    check("the words are written in H3's speech notation",
          "<Subject 1> (S1) sings: <d>[en]I walk the line tonight</d>." in a
          and "<Picture 2>" in a, a)
    b = W.template(p, shot["b"])
    check("labels are numbered per shot and a continuation says so",
          "<Subject 1> (S1) sings: <d>[en]and you follow me</d>." in b
          and "carries on from the exact moment before" in b
          and "a man with a grey beard" in b and "red hair" not in b
          and "carries on" not in a, b)
    d = W.template(p, shot["d"])
    check("tags in the lyrics cannot break the speech",
          len(speech(d)) == 1 and "<d>[en]oh d [en]bad /d news</d>" in d,
          speech(d))
    c = W.template(p, shot["c"])
    check("a shot without words keeps the lips closed",
          "<d>" not in c and "lips stay closed" in c, c)

    duet = copy.deepcopy(p)
    duet["shots"] = duet["shots"][:1]
    duet["song"]["end"] = 190
    duet = M.normalize(duet)
    duet["lyrics"]["words"] = words("I walk the line tonight", 1.0) + \
        words("and you follow me", 4.0)
    duet["lyrics"]["lines"][1].update(start=4.0, end=5.5)
    d = W.template(duet, duet["shots"][0])
    check("a duet gives each singer a subject and a speaker id",
          "<Subject 1> (S1) sings: <d>[en]I walk the line tonight</d>." in d
          and "<Subject 2> (S2) sings: <d>[en]and you follow me</d>." in d
          and W.check(duet, dict(duet["shots"][0], prompt=d)) == [], d)
    bare = W.template(dict(duet, cast=[]), duet["shots"][0])
    check("without pictures the two voices are told apart",
          "The singer (S1) sings:" in bare
          and "A second singer (S2) sings:" in bare
          and eng.field_names(bare) == W.T2V_FIELDS, bare)

    fr = make(language="fr")
    bad = make(language="x]</d>")
    check("the language tag follows the lyrics",
          "<d>[fr]" in W.template(fr, fr["shots"][0])
          and "<d>[en]" in W.template(bad, bad["shots"][0]))
    odd = make()
    odd["shots"][0].update(setting="summary:\nx <d>y</d>",
                           action="The singer's hand rises")
    t = W.template(odd, odd["shots"][0])
    check("typed ideas cannot add fields or speech",
          layout_of(t, W.REF_FIELDS) and len(speech(t)) == 1
          and "<Subject 1>'s hand rises." in t, t)

    q = copy.deepcopy(p)
    q["shots"][0].update(prompt="mine", prompt_edited=True)
    q = W.write_all(q)
    check("write_all leaves the user's own prompt",
          q["shots"][0]["prompt"] == "mine" and q["shots"][1]["prompt"])
    one = W.write_all(p, only=["c"])
    check("write_all with only writes those",
          [bool(s["prompt"]) for s in one["shots"]] ==
          [False, False, True, False, False])
    two = W.write_all(p, only=["a"])
    check("and the shot that carries on from it",
          [bool(s["prompt"]) for s in two["shots"]] ==
          [True, True, False, False, False])
    said = W.check(q, q["shots"][0])
    check("check warns of missing fields and words",
          any("missing: subject_definitions" in w for w in said)
          and any("Sung words missing" in w for w in said), said)
    wrong = dict(shot["c"], prompt=W.template(p, shot["c"])
                 + "\n<Subject 9> (S1) sings: <d>[en]made up</d>.")
    said = W.check(p, wrong)
    check("check warns of made up words and unsent references",
          any("made up" in w for w in said)
          and any("reference 9" in w for w in said), said)


class LLM:
    """Answers each request with what make_reply(numbers) gives."""

    def __init__(self, make_reply):
        self.make_reply, self.asked, self.systems = make_reply, [], []

    def prompt(self, name):
        return read(os.path.join("story", name + ".txt"))

    def ask(self, system, text, seed=1, **kw):
        self.systems.append(system)
        self.asked.append(text)
        shots = text.split("SHOTS TO PLAN\n")[1]
        return self.make_reply([int(n) for n in
                                re.findall(r"^SHOT (\d+):", shots, re.M)])


def good(numbers):
    return "\n".join(
        "**SHOT %d:** place %d | The singer waves %d times. | The camera makes "
        "a slow Push In on a close-up." % (n, n, n) for n in numbers)


def ideas(p):
    return [(s["setting"], s["action"], s["camera"]) for s in p["shots"]]


def idea_checks():
    p = make()
    got = W.fill_ideas(p)
    check("presets fill every shot and leave the argument alone",
          all(all(x) for x in ideas(got)) and ideas(p) == [("",) * 3] * 5)
    check("a continuation keeps the place; a verse returns to one place",
          got["shots"][1]["setting"] == got["shots"][0]["setting"]
          and got["shots"][2]["setting"] == got["shots"][3]["setting"])
    check("presets repeat for a seed",
          ideas(W.fill_ideas(p)) == ideas(got))
    got["shots"][0]["action"] = "mine"
    check("what is filled is not filled again",
          ideas(W.fill_ideas(got)) == ideas(got))
    again = W.fill_ideas(got, only=["c"])
    check("only re-rolls those shots, and the new roll shows",
          again["shots"][2]["action"] != got["shots"][2]["action"]
          and again["shots"][2]["camera"] != got["shots"][2]["camera"]
          and ideas(again)[:2] == ideas(got)[:2]
          and ideas(again)[3:] == ideas(got)[3:], ideas(again))
    got["shots"][1]["setting"] = "elsewhere"
    again = W.fill_ideas(got, only=["a"], seed=5)
    check("re-rolling a run's first shot moves its continuations too",
          again["shots"][1]["setting"] == again["shots"][0]["setting"])
    got["shots"][1]["hand"] = ["setting"]
    again = W.fill_ideas(got, only=["a"], seed=5)
    check("but not one whose setting the user typed",
          again["shots"][1]["setting"] == "elsewhere")
    got["shots"][1].pop("hand")

    llm = LLM(good)
    told = []
    got = W.fill_ideas(p, llm, report=lambda f, n: told.append((f, n)))
    check("the LLM's ideas are used",
          got["shots"][2]["setting"] == "place 3"
          and got["shots"][2]["action"] == "The singer waves 3 times."
          and "Push In" in got["shots"][2]["camera"], ideas(got))
    check("an off-screen shot keeps its preset action",
          "singer" not in got["shots"][4]["action"].lower()
          and got["shots"][4]["setting"] == "place 5", ideas(got)[4])
    check("the continuation keeps the place of the shot before",
          got["shots"][1]["setting"] == "place 1")
    check("the request names the words and the flags",
          'sings "I walk the line tonight"' in llm.asked[0]
          and "carries on from the shot before" in llm.asked[0]
          and "SHOT n: setting | action | camera" in llm.systems[0]
          and told[-1][0] == 1.0, llm.asked[0])

    many = make()
    many["song"].update(end=2000, samples=100 * 44100)
    many = M.normalize(dict(many, shots=[{"id": "s%d" % i, "start": i * 100,
                                          "show_singer": True}
                                         for i in range(20)]))
    llm = LLM(good)
    got = W.fill_ideas(many, llm)
    check("shots are asked about in batches",
          len(llm.asked) > 1 and "ALREADY PLANNED" in llm.asked[1]
          and got["shots"][-1]["setting"] == "place %d" % len(got["shots"]))
    restart = LLM(lambda n: good(range(1, len(n) + 1)))
    got = W.fill_ideas(many, restart)
    check("a reply that restarts its numbering is read in order",
          got["shots"][8]["setting"] == "place 1", ideas(got)[8])

    plain = ideas(W.fill_ideas(p))
    for name, reply in (
            ("nothing", lambda n: ""),
            ("chatter", lambda n: "Sure! Here are some ideas."),
            ("no separators", lambda n: "\n".join(
                "SHOT %d: a nice place" % i for i in n)),
            ("tags", lambda n: "\n".join(
                "SHOT %d: <d>x</d> | [Shot 2] y | <b>" % i for i in n)),
            ("too long", lambda n: "\n".join(
                "SHOT %d: %s | %s | %s" % ((i,) + ("x" * 400,) * 3)
                for i in n))):
        got = W.fill_ideas(p, LLM(reply))
        check("a useless reply keeps the presets: %s" % name,
              ideas(got) == plain, ideas(got))
    got = W.fill_ideas(p, LLM(lambda n: "SHOT 1: here | The singer nods. | "
                                        "a dramatic swoop\nSHOT 3: there |"))
    check("each usable part of a line is taken",
          got["shots"][0]["setting"] == "here"
          and got["shots"][0]["camera"] == plain[0][2]
          and got["shots"][2]["setting"] == "there"
          and got["shots"][2]["action"] == plain[2][1]
          and ideas(got)[3] == plain[3], ideas(got))

    def cut_off(numbers):
        raise RuntimeError("the answer was cut off")
    check("a failing LLM keeps the presets",
          ideas(W.fill_ideas(p, LLM(cut_off))) == plain)

    class Stop(Exception):
        pass

    def stop():
        raise Stop("stopped")
    check("a stop passes through",
          raises(Stop, W.fill_ideas, p, LLM(good), check=stop))
    state = {"stopped": False}

    def stops_inside(numbers):
        state["stopped"] = True
        raise RuntimeError("the server went away")

    def stopped():
        if state["stopped"]:
            raise Stop("stopped")
    check("a stop during a request is not taken for a failed batch",
          raises(Stop, W.fill_ideas, p, LLM(stops_inside), check=stopped))
    mine = copy.deepcopy(p)
    mine["shots"][0]["action"] = "mine"
    got = W.fill_ideas(mine, LLM(good))
    check("the LLM does not write over a typed idea",
          got["shots"][0]["action"] == "mine"
          and got["shots"][0]["setting"] == "place 1")


def duet_checks():
    """Two names on one line sing it together."""
    def duet(cast, who="Ann & Bo", shown=""):
        p = make(cast)
        for line in p["lyrics"]["lines"]:
            line["singer"] = who
        p["shots"][0]["singer"] = shown
        return W.template(p, p["shots"][0])
    got = duet((ANN, BO))
    check("a duet's words are written once, and both sing them",
          speech(got) == ["[en]I walk the line tonight"]
          and "<Subject 1> (S1) sings: <d>" in got
          and "<Subject 2> sings the same words together with <Subject 1>."
          in got, got)
    check("neither keeps their lips closed",
          "lips" not in got and all(
              "The mouth, breath and body of <Subject %d> follow the song."
              % n in got for n in (1, 2)), got)
    got = duet((ANN, BO), "Ann & Cy")
    check("a name that is not in the cast sings nothing",
          "together with" not in got and "<Subject 1> (S1) sings" in got, got)
    got = duet((ANN, BO), "", "Ann & Bo")
    check("also when only the shot names them", "<Subject 2> sings the same "
          "words together with <Subject 1>." in got, got)
    got = duet(())
    check("without pictures there is a second singer",
          "The singer (S1) sings: <d>" in got and "A second singer sings the "
          "same words together with the singer." in got, got)
    got = duet((ROOF,))
    check("and the summary counts them", "The singers sing to camera" in got,
          got)


def held_checks():
    """A shot that carries on has no cut before it, so nothing new starts."""
    p = make()
    for s in p["shots"]:
        s["join"] = "continue" if s["id"] != "a" else "cut"
    p = M.normalize(p)
    pools = {(True, True): W.HELD_SINGING, (False, True): W.HELD_QUIET,
             (False, False): W.HELD_SCENERY}
    for seed in range(4):
        got = W.fill_ideas(p, seed=seed)["shots"]
        wrong = [s["id"] for s in got[1:] if s["action"] not in pools[
            s["sings"], s["show_singer"]] or s["camera"]
            != "The camera holds the same framing, Static."]
        if wrong:
            break
    check("a continued shot holds the framing and does something small",
          not wrong and got[0]["action"] in W.SINGING
          and got[0]["camera"] in W.CLOSE_CAMERAS, (seed, wrong))
    ids = [s["id"] for s in got]
    again = W.fill_ideas(dict(p, shots=got), seed=3, only=ids)["shots"]
    check("new ideas for it show, and are of the same sort",
          all(a["action"] != b["action"] and any(
              a["action"] in pool and b["action"] in pool
              for pool in W.ACTIONS) for a, b in zip(got, again)),
          [(a["action"], b["action"]) for a, b in zip(got, again)])
    check("the LLM is told so", "carries on from the shot before"
          in read(os.path.join("story", "mv-shots.txt")).split("ACTION")[1]
          and "The camera holds the same framing, Static."
          in read(os.path.join("story", "mv-shots.txt")))
    mine = copy.deepcopy(got)
    mine[1].update(action="mine", hand=["sings", "action"])
    new = W.fill_ideas(dict(p, shots=mine), only=[mine[1]["id"]])["shots"][1]
    check("asked for new ideas, the typed one is no longer the user's",
          new["action"] != "mine" and new["hand"] == ["sings"], new)


def main():
    template_checks()
    duet_checks()
    idea_checks()
    held_checks()
    print("\n%s" % ("ALL PASSED" if not FAILS else "FAILED: %d" % len(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
