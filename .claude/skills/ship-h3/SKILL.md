---
name: ship-h3
description: Take a change to this pack from tests to a merged PR and into the installed ComfyUI.
argument-hint: "[what to change, or nothing for the changes already made]"
disable-model-invocation: true
---

Ship this change to `speedyrulz/ComfyUI-H3-Motion-Context`: $ARGUMENTS

With no text above, ship the changes already made on this branch. Running this skill is the user's OK to merge this one PR into `main` and to update the installed copy. It is not an OK to use a GPU or vast.ai, to restart ComfyUI, or to post anything on `NikoDemon80/ComfyUI-H3-Motion-Context`, the original project.

1. **Branch** from the latest `origin/main`. Leave unrelated changes out.
2. **Test.** Add a check for the change to the `tests/_*_test` file that covers it. For a bug, see the check fail without the fix first. Then run everything, on the CPU: `python tests/run_all.py`, in the cloud `python3 tests/run_all.py`. If packages are missing in the cloud, run `node .claude/hooks/cloud-setup.mjs` once. On the user's PC add `--comfyui C:\ai\ComfyUI` and use its `venv\Scripts\python.exe`.
3. **Review.** If the change touches settings, fingerprints, saved projects, workers or upscaling, have the `finished-work-reviewer` agent read the diff. Fix what it finds, or say why it is not a problem.
4. **Version and changelog.** Look at `origin/main` again first, because another branch may have taken the number. Raise `version` in `pyproject.toml`: the middle number for something new, the last one for a fix. Add an entry at the top of `CHANGELOG.md` in the style of the others: the ComfyUI version it needs, whether everything works as before when left alone, and what happens to finished shots and upscales. Update the README where it describes what changed. A change to tests or `.claude` only gets no version.
5. **PR** against `main` of `speedyrulz/ComfyUI-H3-Motion-Context`; name the repository, because `gh` can pick the original project. Say what changes for the user, what was tested, and what was not, such as a real render.
6. **Wait for the checks** on the last commit. "Real ComfyUI master" may fail without blocking: read its log, and go on only if it fails the same way on `main`. Fix any other failure. Never skip or weaken a test.
7. **Merge** with a merge commit.
8. **Update the installed copy,** `C:\ai\ComfyUI\custom_nodes\ComfyUI-H3-Motion-Context`, a git clone on `main`:
   - Look first: `git status` and `git branch --show-current`. If it is not on `main` or has local edits, stop and say so.
   - `git pull --ff-only origin main`, then check that `pyproject.toml` has the new version.
   - Leave ComfyUI's settings, projects, other packs and running jobs alone. If this session cannot reach the folder, give the user the command.
9. **Report,** first what the user has to do:
   - Python files changed: restart ComfyUI, then refresh the page. Only files in `web/` changed: refresh the page. If `http://127.0.0.1:8188/queue` shows a job, say to let it finish first.
   - Every worker needs the same version, or the Render step leaves it out. Remind the user if they use workers.
   - The PR link, what was not tested, and one short shot to try it on.
