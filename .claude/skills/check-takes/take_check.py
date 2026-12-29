"""Measure the light in a shot's takes and lay their frames out to look at.

    python take_check.py <ComfyUI> <project> <shot number>
        [--takes 4,5]           only these takes (default: all of them)
        [--sheets FOLDER]       a picture per take: 15 frames over its length,
                                each with its time, brightness and voice level
        [--zoom 1.2-2.0]        with --sheets: every frame of these seconds
        [--crop X,Y,W,H]        with --sheets: only this part, as fractions of
                                the picture (0.3,0.1,0.4,0.5)
        [--output F] [--user F] [--input F]   ComfyUI's folders, when moved

<project> is the project's id or a part of it. Reads only, never the graphics
card, and writes nothing but the sheets. Needs PyAV, numpy and Pillow, so
ComfyUI's own Python will do.

Only the frames that the movie shows are measured, not a take's lead-in.

    bright    mean brightness, 0-255
    start/end the first and the last half second
    dark      how much of the picture is nearly black (under 16)
    flashes   per second: the brightness goes up and back down, or down and
              back up, by more than a fifth of its mean (and at least 4)
    jump      the largest step between two frames next to each other

Lip sync and likeness are not measured. Look at the sheets for those.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

FPS = 24
FLASH_PART, FLASH_LEAST = 0.2, 4.0
FLASHES = 1.0           # a second; above it is flicker
DARK = 12.0             # mean brightness under which a face is hard to see
OFF = 0.6               # this much of the neighbours' brightness is a drop
SILENT = 0.003          # rms of the vocals, full scale is 1


def fail(text):
    sys.exit("take_check: " + text)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        fail("cannot read %s (%s)" % (path, e))


def find_project(user, name):
    root = os.path.join(user, "h3_motion_context", "music_video")
    try:
        ids = [d for d in sorted(os.listdir(root))
               if os.path.isfile(os.path.join(root, d, "project.json"))]
    except OSError:
        fail("no music video projects in %s" % root)
    found = [d for d in ids if d == name] \
        or [d for d in ids if name.lower() in d]
    if len(found) != 1:
        fail("%s project has %r in its id. There are: %s" % (
            "more than one" if found else "no", name, ", ".join(ids)))
    return read_json(os.path.join(root, found[0], "project.json"))


def find_takes(output, pid):
    """{shot id: [(take entry, its video, whether it is in use)]}, from the
    note that the pack signs every take with."""
    root = os.path.join(output, "Nexus", "MusicVideo", pid)
    out = {}
    for folder, _, files in os.walk(root):
        if "takes.json" not in files:
            continue
        index = read_json(os.path.join(folder, "takes.json"))
        for entry in index.get("takes") or []:
            try:
                note = json.loads(entry["music_video"])
                shot, entry["note"] = note["shot"], note["made"]
                video = os.path.join(folder, "take_%03d.mp4" % entry["take"])
            except (KeyError, TypeError, ValueError):
                continue
            if os.path.isfile(video):
                out.setdefault(shot, []).append(
                    (entry, video, entry["take"] == index.get("picked")))
    for rows in out.values():
        rows.sort(key=lambda row: row[0]["made"])
    return out


def shown(entry, shot):
    """(first, count): the frames of the take's video that the movie uses."""
    note = entry["note"]
    first = int(note.get("head") or 0) if note.get("clip") == 1 else 0
    return first, max(1, int(shot["end"]) - int(shot["start"]))


def frames(video, first, count):
    import av
    with av.open(video) as box:
        for i, frame in enumerate(box.decode(video=0)):
            if i >= first + count:
                return
            if i >= first:
                yield frame.to_ndarray(format="rgb24")


def flashes(light):
    """How often the light turns, up or down, by more than the threshold.
    Two turns are one flash."""
    need = max(FLASH_LEAST, FLASH_PART * float(np.mean(light)))
    low = high = light[0]
    way, turns = 0, 0
    for x in light:
        if way >= 0:
            high = max(high, x)
            if high - x > need:
                way, low, turns = -1, x, turns + 1
                continue
        if way <= 0:
            low = min(low, x)
            if x - low > need:
                way, high, turns = 1, x, turns + 1
    return turns // 2


def measure(pictures):
    light, dark = [], []
    for picture in pictures:
        grey = picture[::2, ::2].astype(np.float32) @ np.float32(
            [0.299, 0.587, 0.114])
        light.append(float(grey.mean()))
        dark.append(float((grey < 16).mean()))
    if not light:
        return None
    half = FPS // 2
    return {"light": light, "seconds": len(light) / FPS,
            "bright": float(np.mean(light)), "dark": float(np.mean(dark)),
            "start": float(np.mean(light[:half])),
            "end": float(np.mean(light[-half:])),
            "flashes": flashes(light) * FPS / len(light),
            "jump": float(np.abs(np.diff(light)).max()) if len(light) > 1
            else 0.0}


def voice(path, at, count):
    """The rms of the vocals under each of `count` frames from song frame
    `at`, or None."""
    import av
    if not path or not os.path.isfile(path):
        return None
    rate = 16000
    heard = np.zeros(math.ceil(count * rate / FPS), np.float32)
    begin = at / FPS
    with av.open(path) as box:
        stream = box.streams.audio[0]
        box.seek(max(0, int((begin - 0.5) / stream.time_base)), stream=stream)
        resample = av.AudioResampler("flt", "mono", rate)
        place = None
        for frame in box.decode(stream):
            if place is None:
                place = round((float(frame.pts * stream.time_base) - begin)
                              * rate)
            for part in resample.resample(frame):
                data = part.to_ndarray().reshape(-1)
                a, b = max(0, place), min(len(heard), place + len(data))
                if a < b:
                    heard[a:b] = data[a - place:b - place]
                place += len(data)
            if place >= len(heard):
                break
    return [float(np.sqrt(np.mean(np.square(part)))) if len(part) else 0.0
            for part in np.array_split(heard, count)]


def sheet(path, video, span, light, loud, zoom, crop, reference):
    from PIL import Image, ImageDraw
    first, count = span
    count = min(count, len(light))
    if zoom:
        a, b = (int(round(t * FPS)) for t in zoom)
        want = [i for i in range(a, b + 1) if 0 <= i < count][:48]
    else:
        want = sorted({int(round(i)) for i in np.linspace(0, count - 1, 15)})
    if not want:
        fail("--zoom is outside the shot (0-%.2f)" % (count / FPS))
    wide, top = 400, max(max(loud), SILENT) if loud else 0
    cells = []
    for i, picture in enumerate(frames(video, first, count)):
        if i not in want:
            continue
        image = Image.fromarray(picture)
        if crop:
            w, h = image.size
            x, y, cw, ch = crop
            image = image.crop((int(x * w), int(y * h),
                                int((x + cw) * w), int((y + ch) * h)))
        image = image.resize((wide, max(1, round(
            wide * image.height / image.width))), Image.LANCZOS)
        cell = Image.new("RGB", (wide, image.height + 22), "black")
        cell.paste(image, (0, 0))
        draw = ImageDraw.Draw(cell)
        draw.text((4, image.height + 5), "%.2f s  light %.0f%s" % (
            i / FPS, light[i], "  voice" if loud else ""), fill="white")
        if loud and loud[i] > SILENT:
            draw.rectangle((170, image.height + 6,
                            170 + int(220 * loud[i] / top),
                            image.height + 16), fill=(90, 220, 90))
        cells.append(cell)
    if reference and os.path.isfile(reference):
        cell = Image.new("RGB", cells[0].size, "black")
        with Image.open(reference) as image:
            image = image.convert("RGB")
            image.thumbnail((cell.width, cell.height - 22))
            cell.paste(image, ((cell.width - image.width) // 2, 0))
        ImageDraw.Draw(cell).text((4, cell.height - 17), "REFERENCE",
                                  fill="yellow")
        cells.insert(0, cell)
    across = 4
    w, h = cells[0].size
    page = Image.new("RGB", (w * across, h * math.ceil(len(cells) / across)))
    for i, cell in enumerate(cells):
        page.paste(cell, (i % across * w, i // across * h))
    page.save(path, quality=90)


def notes(m, around):
    out = []
    if m["flashes"] > FLASHES:
        out.append("FLICKERS")
    if m["bright"] < DARK:
        out.append("very dark")
    if around and m["bright"] < OFF * around:
        out.append("darker than the shots around it")
    if around and m["bright"] > around / OFF:
        out.append("brighter than the shots around it")
    if m["end"] < 0.5 * m["start"]:
        out.append("fades out")
    if m["start"] < 0.5 * m["end"]:
        out.append("starts dark")
    return ", ".join(out)


def numbers(text, many, name):
    try:
        out = [float(x) for x in text.replace("-", ",").split(",")]
        if len(out) == many:
            return out
    except ValueError:
        pass
    fail("%s needs %d numbers" % (name, many))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comfyui")
    parser.add_argument("project")
    parser.add_argument("shot", type=int)
    for name in ("takes", "sheets", "zoom", "crop", "output", "user", "input"):
        parser.add_argument("--" + name, default="")
    args = parser.parse_args()
    folder = {k: getattr(args, k) or os.path.join(args.comfyui, k)
              for k in ("output", "user", "input")}
    zoom = numbers(args.zoom, 2, "--zoom") if args.zoom else None
    crop = numbers(args.crop, 4, "--crop") if args.crop else None
    if crop and not (min(crop[:2]) >= 0 and min(crop[2:]) > 0
                     and crop[0] + crop[2] <= 1 and crop[1] + crop[3] <= 1):
        fail("--crop has to lie inside the picture, as fractions of it")

    plan = find_project(folder["user"], args.project)
    shots = plan["shots"]
    if not 1 <= args.shot <= len(shots):
        fail("the project has shots 1 to %d" % len(shots))
    shot = shots[args.shot - 1]
    takes = find_takes(folder["output"], plan["id"])
    rows = takes.get(shot["id"], [])
    if args.takes:
        only = {t.strip() for t in args.takes.split(",")}
        rows = [r for r in rows if str(r[0]["take"]) in only]
    if not rows:
        fail("shot %d has no such take on disk" % args.shot)

    print("%s, shot %d (%s, %.2f s, %s)" % (
        plan["name"], args.shot, shot["join"],
        (shot["end"] - shot["start"]) / FPS,
        "sings" if shot.get("sings") else "does not sing"))
    around = []
    for n in (args.shot - 1, args.shot + 1):
        if 1 <= n <= len(shots):
            for entry, video, used in takes.get(shots[n - 1]["id"], []):
                if used:
                    m = measure(frames(video, *shown(entry, shots[n - 1])))
                    if m:
                        around.append(m["bright"])
                        print("  shot %d next to it: bright %.1f" % (
                            n, m["bright"]))
    near = float(np.mean(around)) if around else None

    stem = (plan.get("stem") or {}).get("name")
    loud = voice(os.path.join(folder["input"], *stem.split("/"))
                 if stem else None, shot["start"], shot["end"] - shot["start"])
    if loud is None:
        print("  no separated vocals found: the sheets show no voice level")
    cast = [c["name"] for c in plan.get("cast") or []
            if c.get("role") == "performer"]
    print("\n take     bright  start    end   dark  flashes/s   jump")
    for entry, video, used in rows:
        span = shown(entry, shot)
        m = measure(frames(video, *span))
        if m is None:
            print("%4d%s   its video holds no frame of this shot" % (
                entry["take"], "*" if used else " "))
            continue
        print("%4d%s    %6.1f %6.1f %6.1f  %4.0f%%     %5.1f  %6.1f  %s" % (
            entry["take"], "*" if used else " ", m["bright"], m["start"],
            m["end"], 100 * m["dark"], m["flashes"], m["jump"],
            notes(m, near)))
        if args.sheets:
            os.makedirs(args.sheets, exist_ok=True)
            path = os.path.join(args.sheets, "shot%03d_take%03d%s.jpg" % (
                args.shot, entry["take"], "_zoom" if zoom or crop else ""))
            sheet(path, video, span, m["light"], loud, zoom, crop,
                  os.path.join(folder["input"], *cast[0].split("/"))
                  if cast else None)
            print("        " + path)
    print("\n* the take in use")


if __name__ == "__main__":
    main()
