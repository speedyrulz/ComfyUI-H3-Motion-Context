"""The music video's shot ideas and H3 prompts (mv_prompts.py).

fill_ideas() gives every shot a setting, an action and a camera move: from
presets, or from the LLM when one is passed. template() turns a shot into an
H3 prompt without any LLM: the six-field reference format (first-ref.txt)
when a picture is sent, the three-field text format (t2v.txt) when none is.
The words a shot sings go in word for word, in H3's speech notation.

No torch, no ComfyUI.
"""

import copy
import hashlib
import logging
import os
import re

from . import mv_shots
from . import story_engine as eng

log = logging.getLogger("h3_motion_context")

REF_FIELDS = ["subject_definitions", "summary", "retention_analysis",
              "detailed_description", "overall_soundscape",
              "non_diegetic_music"]
T2V_FIELDS = ["integrated_multimodal_description", "overall_soundscape",
              "non_diegetic_music"]
PICTURES = 9            # H3's limit on reference pictures
BATCH = 8               # shots asked about in one LLM request
TEXT_CAP = 300          # characters of one LLM idea
LYRICS_CAP = 2000
LLM_PROMPT = "mv-shots"
_PKG = os.path.dirname(os.path.abspath(__file__))

CAMERA_TERMS = (
    "zoom in", "zoom out", "push in", "pull out", "pan left", "pan right",
    "truck left", "truck right", "tilt up", "tilt down", "pedestal up",
    "pedestal down", "arc shot", "tracking shot", "selfie shot", "static",
    "shake slightly", "shake strongly", "pov", "roll clockwise",
    "roll counterclockwise")

SETTINGS = {
    "intro": [
        "an empty city street at dawn with wet asphalt and pale blue light",
        "a quiet room with a tall window and soft morning light",
        "an open field under an overcast sky with tall dry grass"],
    "verse": [
        "a small apartment at night with warm lamps and a rain-streaked window",
        "a narrow brick alley lit by one amber street lamp",
        "a rehearsal room with brick walls, cables and warm practical lamps",
        "a late night diner with red seats and cool fluorescent light"],
    "chorus": [
        "a rooftop at dusk with strings of warm bulbs and an orange sky",
        "a stage with deep blue back light and drifting haze",
        "a neon-lit street at night with pink and cyan signs",
        "a wide hilltop at sunset with a low golden sun"],
    "bridge": [
        "a dark studio with a single hard white light from the side",
        "a long tunnel with evenly spaced yellow lights",
        "a shoreline at blue hour with calm grey water"],
    "outro": [
        "an empty rooftop at night with distant city lights",
        "a country road at dusk with a fading purple sky",
        "a quiet room lit by one lamp"],
    "other": [
        "a loft with large windows and soft daylight",
        "a parking garage with cool overhead tubes and painted concrete",
        "a forest path with sun breaking through the leaves",
        "a warm bar with dim amber light and wooden tables"],
}
# the singer is on screen and singing
SINGING = [
    "The singer faces the camera and moves gently with the song.",
    "The singer walks slowly toward the camera with relaxed shoulders.",
    "The singer stands in place and lifts one hand while performing to the camera.",
    "The singer leans against a wall and then straightens up toward the camera.",
    "The singer sways from side to side and keeps looking into the lens.",
    "The singer sits, leans forward and performs straight to the camera.",
]
# on screen, not singing
QUIET = [
    "The singer stands still and looks off to one side while a breeze moves their hair.",
    "The singer walks slowly through the place and looks around.",
    "The singer closes their eyes, tilts their head back and breathes slowly.",
    "The singer sits and watches the light change.",
    "The singer turns slowly toward the camera and holds its gaze.",
]
# nobody to follow
SCENERY = [
    "Light shifts slowly across the surfaces while small dust specks drift in the air.",
    "A breeze moves loose paper and fabric.",
    "Reflections ripple in a shallow puddle on the ground.",
    "Distant lights flicker and blur in the background.",
    "Long shadows creep slowly across the ground.",
]
CLOSE_CAMERAS = [
    "The camera makes a slow Push In on a medium close-up.",
    "The camera holds a Static medium close-up.",
    "The camera moves in a slow Arc Shot around a medium shot.",
    "The camera follows in a smooth Tracking Shot at medium distance.",
    "The camera makes a slow Pull Out from a close-up to a medium shot.",
    "The camera starts to Truck Right slowly past a medium close-up.",
]
WIDE_CAMERAS = [
    "The camera makes a slow Pan Right across a wide shot.",
    "The camera performs a slow Pedestal Up over a wide shot.",
    "The camera holds a Static wide shot.",
    "The camera starts to Truck Left slowly through the place.",
    "The camera makes a slow Tilt Up from the ground to a wide view.",
]
# a shot that carries on from the one before: small things that can happen in
# the middle of any movement, and the framing it already has
HELD_SINGING = [
    "The singer takes a short breath and keeps performing to the camera.",
    "The singer shifts their weight slightly and keeps facing the camera.",
    "The singer lowers their eyes briefly and looks back into the lens.",
    "The singer lifts their chin a little and performs on.",
]
HELD_QUIET = [
    "The singer takes a slow breath and stays in place.",
    "The singer shifts their weight slightly from one foot to the other.",
    "The singer blinks and lets their eyes drift to one side.",
    "The singer turns their head a little and stays calm.",
]
HELD_SCENERY = [
    "The movement in the scene goes on at the same slow pace.",
    "Fine dust keeps drifting through the light.",
    "The light changes a little while everything stays in place.",
]
HELD_CAMERAS = ["The camera holds the same framing, Static."]
ACTIONS = (SINGING, QUIET, SCENERY, HELD_SINGING, HELD_QUIET, HELD_SCENERY)
CAMERAS = (CLOSE_CAMERAS, WIDE_CAMERAS, HELD_CAMERAS)


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

def _clean(text):
    """Text safe to put in a prompt: one line, no tags."""
    return " ".join(re.sub(r"[<>]", " ", str(text or "")).split())


def _sentence(text):
    text = _clean(text).rstrip(" .;,:")
    if not text:
        return ""
    end = "" if text[-1] in "!?" else "."
    return text[0].upper() + text[1:] + end


def _phrase(text):
    """Text to go on inside a sentence."""
    text = _clean(text).rstrip(" .;,:")
    if text.split(" ")[0] in ("A", "An", "The"):
        text = text[0].lower() + text[1:]
    return text


# ---------------------------------------------------------------------------
# who is sent
# ---------------------------------------------------------------------------

_singers = mv_shots.singers


def refs_for(plan, shot):
    """The cast items whose pictures this shot sends, in H3's order (Picture
    1, 2, ...): the performers when the singer is shown, those who sing here
    when the cast says who is who, then the scene pictures."""
    cast, seen = [], set()
    for item in plan.get("cast") or []:
        name = str(item.get("name") or "").strip()
        if name and name not in seen:
            seen.add(name)
            cast.append(item)
    out = []
    if shot.get("show_singer"):
        out = [c for c in cast if c.get("role") == "performer"]
        wanted = set(_singers(shot.get("singer")))
        for piece in mv_shots.shot_words(plan, shot):
            wanted.update(_singers(piece["singer"]))
        named = [c for c in out if wanted.intersection(_singers(c.get("who")))]
        out = named or out
    out += [c for c in cast if c.get("role") == "scene"]
    return out[:PICTURES]


def _sung(plan, shot):
    """The line pieces the prompt must hold."""
    if not (shot.get("sings") and shot.get("show_singer")):
        return []
    out = []
    for piece in mv_shots.shot_words(plan, shot):
        text = _clean(piece["text"])
        if text:
            out.append(dict(piece, text=text))
    return out


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------

def _kind(label):
    label = str(label or "").lower()
    for kind, names in (("chorus", ("chorus", "hook", "drop", "refrain")),
                        ("verse", ("verse",)), ("intro", ("intro",)),
                        ("outro", ("outro", "ending")),
                        ("bridge", ("bridge", "break", "solo"))):
        if any(n in label for n in names):
            return kind
    return "other"


def _hash(*parts):
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def _preset(shot, i, seed):
    """{"setting", "action", "camera"} for shot i. One section keeps one
    place; action and camera move on from shot to shot."""
    label = shot.get("section") or ""
    places = SETTINGS[_kind(label)]
    held = shot.get("join") == "continue"
    if not shot.get("show_singer"):
        actions, cameras = HELD_SCENERY if held else SCENERY, WIDE_CAMERAS
    else:
        cameras = CLOSE_CAMERAS
        if shot.get("sings"):
            actions = HELD_SINGING if held else SINGING
        else:
            actions = HELD_QUIET if held else QUIET
    if held:
        cameras = HELD_CAMERAS
    return {"setting": places[_hash(seed, label) % len(places)],
            "action": actions[(_hash(seed, "action") + i) % len(actions)],
            "camera": cameras[(_hash(seed, "camera") + i) % len(cameras)]}


def _another(value, choices):
    return choices[(choices.index(value) + 1) % len(choices)] \
        if value in choices else value


# ---------------------------------------------------------------------------
# ideas from the LLM
# ---------------------------------------------------------------------------

_SHOT_LINE = re.compile(r"^[ \t#>*_-]*SHOT[ \t]+(\d+)[ \t*_]*[:\u2013\u2014-]"
                        r"[ \t*_]*(.*)$", re.I | re.M)


def _idea(text):
    """One part of the LLM's line, or "" when it is not usable."""
    text = " ".join(str(text).split()).strip(" *_`\"")
    if len(text) > TEXT_CAP or "<" in text or ">" in text or "[Shot" in text:
        return ""
    return text


def parse_ideas(reply, numbers):
    """{shot number: {"setting", "action", "camera"}} from the reply, holding
    only the parts that can be used. A reply that numbers its lines 1, 2, 3
    for another batch is read in order."""
    found = {}
    for m in _SHOT_LINE.finditer(reply or ""):
        found.setdefault(int(m.group(1)), m.group(2))
    if found and not set(found) & set(numbers) \
            and sorted(found) == list(range(1, len(found) + 1)):
        found = {numbers[n - 1]: v for n, v in found.items()
                 if n <= len(numbers)}
    out = {}
    for n in numbers:
        parts = [_idea(p) for p in found.get(n, "").split("|")]
        if len(parts) < 2:
            continue            # not the asked for layout
        idea = {k: v for k, v in zip(("setting", "action", "camera"), parts)
                if v}
        camera = idea.get("camera", "").lower()
        if camera and not any(re.search(r"\b%s\b" % t, camera)
                              for t in CAMERA_TERMS):
            del idea["camera"]
        if idea:
            out[n] = idea
    return out


def _system(llm):
    if hasattr(llm, "prompt"):
        return llm.prompt(LLM_PROMPT)
    with open(os.path.join(_PKG, "prompts", "story", LLM_PROMPT + ".txt"),
              "r", encoding="utf-8") as f:
        return f.read().strip()


def _about(plan, i, shot):
    """One shot's line in the request."""
    seconds = (shot["end"] - shot["start"]) / float(mv_shots.FPS)
    words = " / ".join(_clean(p["text"])
                       for p in mv_shots.shot_words(plan, shot))
    if not shot.get("show_singer"):
        who = "the singer is not on screen"
    elif shot.get("sings"):
        who = 'the singer is on screen and sings "%s"' % words
    else:
        who = "the singer is on screen and does not sing"
    parts = ["section %s" % (_clean(shot.get("section")) or "unknown"),
             "%.1f s" % seconds, who]
    if shot.get("join") == "continue":
        parts.append("carries on from the shot before")
    return "SHOT %d: %s" % (i + 1, ", ".join(parts))


def _request(plan, batch, done):
    cast = ["- %s%s: %s" % (c.get("role") or "performer",
                            " " + _clean(c.get("who")) if c.get("who") else "",
                            _clean(c.get("note")) or "no description given")
            for c in plan.get("cast") or []]
    lyrics = str((plan.get("lyrics") or {}).get("text") or "").strip()
    parts = ["STYLE\n" + (_clean(plan.get("style")) or "not given"),
             "CAST\n" + ("\n".join(cast) or "not given"),
             "LYRICS OF THE WHOLE SONG\n" + (lyrics[:LYRICS_CAP] or "none")]
    if done:
        parts.append("ALREADY PLANNED\n" + "\n".join(done))
    parts.append("SHOTS TO PLAN\n" + "\n".join(
        _about(plan, i, plan["shots"][i]) for i in batch))
    return "\n\n".join(parts)


def _ask_llm(plan, llm, targets, seed, report, check):
    """Puts the LLM's ideas over the presets of the shots in targets."""
    try:
        system = _system(llm)
    except (RuntimeError, OSError) as e:
        log.warning("[MusicVideo] %s Keeping the presets.", e)
        return
    shots, done = plan["shots"], []
    for start in range(0, len(targets), BATCH):
        check()
        batch = targets[start:start + BATCH]
        report(start / float(len(targets)), "Planning shots %d to %d"
               % (batch[0] + 1, batch[-1] + 1))
        try:
            reply = llm.ask(system, _request(plan, batch, done[-4:]),
                            seed=seed + start)
        except RuntimeError as e:
            check()             # a stop must not pass as a failed batch
            log.warning("[MusicVideo] The LLM failed, keeping the presets "
                        "for shots %d to %d: %s", batch[0] + 1,
                        batch[-1] + 1, e)
            continue
        ideas = parse_ideas(reply, [i + 1 for i in batch])
        if len(ideas) < len(batch):
            log.info("[MusicVideo] The LLM left %d of %d shots to the "
                     "presets.", len(batch) - len(ideas), len(batch))
        for i in batch:
            idea = dict(ideas.get(i + 1, {}))
            if not shots[i].get("show_singer") \
                    and "singer" in idea.get("action", "").lower():
                del idea["action"]
            shots[i].update(idea)
            done.append("SHOT %d: %s | %s | %s" % (
                i + 1, shots[i]["setting"], shots[i]["action"],
                shots[i]["camera"]))


def _carry_settings(shots, targets):
    """A continuation is in the same place as the shot it carries on."""
    changed = set(targets)
    for i in range(1, len(shots)):
        if shots[i].get("join") == "continue" \
                and (i in changed or i - 1 in changed) \
                and "setting" not in (shots[i].get("hand") or []):
            shots[i]["setting"] = shots[i - 1].get("setting") or ""
            changed.add(i)


def fill_ideas(plan, llm=None, seed=1, only=None, report=None, check=None):
    """A copy of the plan with setting, action and camera on every shot.
    Without `only`, only what is empty is filled. With it (a list of shot
    ids) those shots get new ideas. llm: a story_node.StoryLLM, or None for
    the presets; a shot it answers badly keeps its preset. report(fraction,
    note) is told how far it is; check() raises to stop."""
    report = report or (lambda fraction, note: None)
    check = check or (lambda: None)
    p = copy.deepcopy(plan)
    shots = p.get("shots") or []
    keys = ("setting", "action", "camera")
    targets, wanted = [], {}
    for i, shot in enumerate(shots):
        if only is None:
            empty = [k for k in keys if not shot.get(k)]
        else:
            empty = list(keys) if shot.get("id") in only else []
        if empty:
            targets.append(i)
            wanted[i] = empty
    for i in targets:
        preset = _preset(shots[i], i, seed)
        if only is not None:            # a new roll must show
            if shots[i].get("hand"):    # these are not the user's any more
                shots[i]["hand"] = [k for k in shots[i]["hand"]
                                    if k not in keys]
            for key, pool in (("action", ACTIONS), ("camera", CAMERAS)):
                if preset[key] == shots[i].get(key):
                    for choices in pool:
                        preset[key] = _another(preset[key], choices)
        for key in wanted[i]:
            shots[i][key] = preset[key]
    _carry_settings(shots, [i for i in targets if "setting" in wanted[i]])
    if llm is not None and targets:
        kept = [{k: shots[i][k] for k in keys if k not in wanted[i]}
                for i in targets]
        _ask_llm(p, llm, targets, seed, report, check)
        for i, mine in zip(targets, kept):
            shots[i].update(mine)
        _carry_settings(shots, [i for i in targets if "setting" in wanted[i]])
    check()
    report(1.0, "Shot ideas ready")
    return p


# ---------------------------------------------------------------------------
# the prompt
# ---------------------------------------------------------------------------

def _language(plan):
    code = str((plan.get("lyrics") or {}).get("language") or "").strip().lower()
    return code if re.fullmatch(r"[a-z]{2,3}(-[a-z]{2,4})?", code) else "en"


def _style(plan):
    given = _sentence(plan.get("style"))
    if given:
        return given + " Exposure is balanced and fine detail is natural and even."
    return ("Live-action music video footage with cinematic lighting. Contrast "
            "is moderate, exposure balanced and colors slightly rich. Fine "
            "detail is natural and even.")


def _looks(item):
    """What the cast says about a performer, for a shot without a picture."""
    return ", ".join(t for t in (_phrase(item.get("who")),
                                 _phrase(item.get("note"))) if t)


def template(plan, shot):
    """The shot's H3 prompt, written without an LLM."""
    refs = refs_for(plan, shot)
    pieces = _sung(plan, shot)
    shown = bool(shot.get("show_singer"))
    performers = [(n, c) for n, c in enumerate(refs, 1)
                  if c.get("role") == "performer"]
    scenes = [(n, c) for n, c in enumerate(refs, 1)
              if c.get("role") != "performer"]
    labels = ["<Subject %d>" % n for n, _ in performers]
    lead = labels[0] if labels else "the singer"
    names = {name: "<Subject %d>" % n for n, c in reversed(performers)
             for name in _singers(c.get("who"))}
    cont = shot.get("join") == "continue"
    preset = _preset(shot, 0, 1)
    setting = _phrase(shot.get("setting") or preset["setting"])
    action = _sentence(shot.get("action") or preset["action"])
    camera = _sentence(shot.get("camera") or preset["camera"])
    if not any(t in camera.lower() for t in ("camera", "pov")):
        camera = "Camera: " + camera
    if labels:
        action = re.sub(r"\bthe singer\b", lambda m: lead, action,
                        flags=re.I)

    body = []
    if cont:
        body.append("The shot carries on from the exact moment before, with no "
                    "cut: the same place, light, framing and people continue "
                    "their movement.")
    body.append("The scene is %s." % setting)
    body.append(camera)
    if shown and not labels:
        told = [_looks(c) for c in plan.get("cast") or []
                if c.get("role") == "performer" and _looks(c)]
        body.append("The singer on screen is %s." % (
            told[0] if told else "an adult performer in simple dark clothes"))
    body.append(action)

    speakers, singing = [], []
    for piece in pieces:
        own = _singers(piece["singer"]) or _singers(shot.get("singer"))
        if labels:
            marks = [names[k] for k in own if k in names] or [lead]
            voices = marks
        else:
            marks = own or [""]
            first = (speakers or marks)[0]
            voices = ["the singer" if not k or k == first
                      else "a second singer" for k in marks]
        if marks[0] not in speakers:
            speakers.append(marks[0])
        voices = list(dict.fromkeys(voices))
        singing += [who for who in voices if who not in singing]
        who = voices[0]
        body.append("%s%s (S%d) sings: <d>[%s]%s</d>." % (
            who[0].upper(), who[1:], speakers.index(marks[0]) + 1,
            _language(plan), piece["text"]))
        for other in voices[1:]:        # the words are written only once
            body.append("%s%s sings the same words together with %s."
                        % (other[0].upper(), other[1:], who))
    if not shown:
        body.append("No one sings or speaks on screen, and anyone in view "
                    "keeps their mouth closed.")
    elif shot.get("sings"):
        for who in singing or [lead]:
            body.append("The mouth, breath and body of %s follow the song."
                        % who)
        for other in labels:
            if singing and other not in singing:
                body.append("%s does not sing and keeps their lips closed."
                            % other)
    else:
        for who in labels or [lead]:
            body.append("%s%s does not sing, and their lips stay closed."
                        % (who[0].upper(), who[1:]))

    detailed = "%s\n[Shot 1] %s" % (_style(plan), " ".join(body))
    quiet = "overall_soundscape:\nN/A\n\nnon_diegetic_music:\nN/A"
    if not refs:
        return "integrated_multimodal_description:\n%s\n\n%s" % (detailed,
                                                                 quiet)

    defined, kept = [], []
    for n, c in performers:
        about = ", ".join(t for t in (
            _phrase(c.get("who")), _phrase(c.get("note"))) if t)
        defined.append(
            "<Subject %d> is a performer%s, taken from <Picture %d>. The "
            "reference sets identity only; <Subject %d> takes the target "
            "scene's lighting." % (n, ": " + about if about else "", n, n))
        kept.append(
            "<Subject %d> (performer, [Shot 1]): fully_preserved - Face, hair "
            "and build are kept, and <Subject %d> adopts the scene's lighting."
            % (n, n))
    for n, c in scenes:
        about = _phrase(c.get("note")) or _phrase(c.get("who"))
        defined.append(
            "<Subject %d> is the scene%s, taken from <Picture %d>. It sets the "
            "place and takes the target scene's lighting."
            % (n, ": " + about if about else "", n))
        kept.append(
            "<Subject %d> (scene, [Shot 1]): partially_preserved - The layout "
            "and objects are kept while the light follows the shot." % n)
    places = " and ".join("<Subject %d>" % n for n, _ in scenes)
    if not shown:
        summary = "A view of %s without a singer%s." % (
            setting, ", using " + places if places else "")
    else:
        several = len(labels) > 1
        if not shot.get("sings"):
            doing = ("are" if several else "is") + " on camera without singing"
        elif len(singing) > 1:
            doing = "sing to camera"
        else:
            doing = "perform to camera" if several else "sings to camera"
        summary = "%s %s in %s%s." % (
            " and ".join(labels) if labels else "The singers"
            if len(singing) > 1 else "The singer", doing, setting,
            ", using " + places if places else "")
    if cont:
        summary += " The video carries on from the moment before."
    return ("subject_definitions:\n%s\n\nsummary:\n[reference generation] %s"
            "\n\nretention_analysis:\n%s\n\ndetailed_description:\n%s\n\n%s"
            % ("\n".join(defined), summary, "\n".join(kept), detailed, quiet))


def write_all(plan, only=None):
    """A copy of the plan with a fresh prompt on every shot the user has not
    written themselves; `only`: a list of shot ids."""
    p = copy.deepcopy(plan)
    inside = False
    for shot in p.get("shots") or []:
        # what carries on from a shot is in the same place, so it follows
        inside = only is None or shot.get("id") in only or (
            inside and shot.get("join") == "continue")
        if not inside:
            continue
        if not shot.get("prompt_edited"):
            shot["prompt"] = template(p, shot)
    return p


def check(plan, shot):
    """[warnings] about the shot's prompt."""
    prompt = str(shot.get("prompt") or "").strip() or template(plan, shot)
    refs = refs_for(plan, shot)
    out = []
    gone = eng.missing_fields(prompt, REF_FIELDS if refs else T2V_FIELDS)
    if gone:
        out.append("The prompt is missing: %s." % ", ".join(gone))
    missing, extra = eng.check_speech(prompt, _sung(plan, shot))
    if missing:
        out.append("Sung words missing from the prompt: %s."
                   % " / ".join(l["text"] for l in missing))
    if extra:
        out.append("The prompt has words the song does not sing here: %s."
                   % " / ".join(extra))
    high = [int(n) for n in re.findall(r"<(?:Subject|Picture) (\d+)>", prompt)
            if int(n) > len(refs)]
    if high:
        out.append("The prompt names reference %d, but this shot sends %d "
                   "picture%s." % (max(high), len(refs),
                                   "" if len(refs) == 1 else "s"))
    return out
