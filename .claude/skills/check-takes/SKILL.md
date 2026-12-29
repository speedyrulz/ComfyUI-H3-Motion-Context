---
name: check-takes
description: Compare new takes of H3 Music Video shots with earlier ones and say keep, redo or reword. Use when the user asks to check a take, a shot or finished clips.
argument-hint: "[shot numbers, and the song if it is not clear]"
---

Check these takes: $ARGUMENTS

Only read. Do not render, pick a take, or change the project: the user presses the buttons. Nothing here needs the graphics card. If a render is running, leave it alone.

## 1. Get the files

ComfyUI is in `C:\ai\ComfyUI`. The song's project is `user\h3_motion_context\music_video\<project>\project.json`, and its takes are in `output\Nexus\MusicVideo\<project>\`.

- **On the user's PC:** run the script below with `C:\ai\ComfyUI\venv\Scripts\python.exe`.
- **In the cloud:** copy the files here with the folder tools and keep their folders, so that one folder stands for ComfyUI. Needed: `project.json`; for the shot and the shots right before and after it, `takes.json` and its `take_*.mp4`; the vocals and the singer's picture from `input` (their names are `stem` and `cast` in `project.json`). A run of shots is in `r_<id of its first shot>\video\takes\clip_<place in the run>`. Then use `~/.cache/h3-motion-context-tests/bin/python` (`node .claude/hooks/cloud-setup.mjs` makes it).

## 2. Measure the light

    python .claude/skills/check-takes/take_check.py <ComfyUI> <part of the project's name> <shot number> --sheets <scratch folder>

It prints brightness, fades and flashes for each take, compares them with the shots next to it, and writes a sheet of frames per take. `--help` explains the columns. The numbers mean the same for every song, so compare them with these real takes:

| Take | Bright | Flashes a second | Outcome |
|---|---|---|---|
| Shot 72, take 2 | 30.6 | 3.6 | reworded: a strobe |
| Shot 72, take 3 | 7.4 | 0 | reworded: far too dark |
| Shot 72, take 4 | 18.8 | 0.3 | light fine, new seed for the lip sync |
| Shot 72, take 5 | 22.6 | 0.3 | good |

A scene that is meant to be dark can be right at 12. Judge it against its own text and the shots around it.

## 3. Look at the sheets

- **Lip sync,** when the shot sings: the green bar is the voice. The mouth should open where the bar starts, be widest on loud words and rest where there is none. Then look at every frame around the first word, the loudest word and the last words: `--takes N --zoom 1.2-2.0 --crop 0.3,0.05,0.4,0.6`. Count the frames between voice and mouth; 1 frame is 0.04 s. A scream has to look like one.
- **Likeness:** compare the face shape, eyes, nose, hair and clothes with the picture marked REFERENCE, in several frames. Coloured light and a small face make this less sure, so say so.
- **Framing:** is it what the shot's `camera` text asks for, and how large is the face? For a shot after a cut, compare it with the last frame of the shot before: nearly the same view in the same place is a jump cut, and needs another angle or place. For one that carries on, the join must not jump.
- **The rest:** extra people, a covered mouth, wrong hands, and an action from the text that does not happen.

Do not give lip sync or likeness a score: nothing here measures them. If the user wants numbers, offer the face models and ask before downloading. You cannot hear the clip, so ask the user to play it once with sound.

## 4. Answer

Start with the verdict for each shot, then one table with the new take beside the earlier ones: lip sync, likeness, brightness, flashes, framing. Say what is good and what is wrong in a line each.

- **Keep:** nothing would bother a viewer. Say if an earlier take is better.
- **Redo:** the text is right and this seed was unlucky. The user presses **Redo** on the Render step.
- **Reword:** the text causes it, or two or three seeds fail the same way. Give the exact new words. Ask for bright, steady light in a dark scene; "pulsing" and light going out make flicker.

Before suggesting a render, look up `join` in the shot list. A shot that says `continue` needs the one before it finished first, and redoing a shot means redoing the shots that carry on from it. Name them, in order.
