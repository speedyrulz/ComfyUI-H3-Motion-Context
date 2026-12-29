"""Run the pack's tests, several at a time, without the graphics card.

    python tests/run_all.py                     every test
    python tests/run_all.py mv_farm nexus       only files with this in the name
    python tests/run_all.py --comfyui C:/ai/ComfyUI
                                                also the two tests that load a
                                                real ComfyUI (with KJNodes)

CUDA is hidden from every test. The panel tests get a browser: --browser, the
CHROME variable, or the first Chrome, Edge or Chromium found. In a Claude Code
cloud session the packages that .claude/hooks/cloud-setup.mjs installed are used.

Ends with 1 when a test failed or did not finish. A test that skips itself is
listed as skipped, never as passed.
"""

import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
CLOUD_PYTHON = os.path.expanduser("~/.cache/h3-motion-context-tests/bin/python")
NEEDS_COMFYUI = ("_disk_torch_test.py", "_mv_preview_test.py")
# started first, so that the last test running is a short one
SLOW = ("_mv_movie_test.py", "_mv_farm_test.py", "_mv_flow_test.py",
        "_mv_shots_test.py")
BROWSERS = (
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
# ComfyUI on the CPU, then the test as if it was started by itself
ON_CPU = ("import runpy, sys; root, test = sys.argv[1:3]; "
          "sys.path.insert(0, root); sys.argv = ['main.py', '--cpu']; "
          "import comfy.options; comfy.options.enable_args_parsing(); "
          "import comfy.cli_args; sys.argv = [test, root]; "
          "runpy.run_path(test, run_name='__main__')")


def find_browser():
    names = ("google-chrome", "chromium", "chromium-browser", "msedge")
    for path in (os.environ.get("CHROME"), *map(shutil.which, names),
                 *BROWSERS):
        if path and os.path.exists(path):
            return path
    return None


def python():
    if os.environ.get("CLAUDE_CODE_REMOTE") == "true" \
            and os.path.exists(CLOUD_PYTHON):
        return CLOUD_PYTHON
    return sys.executable


def stop(process):
    """Ends the test and what it started, such as a browser."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                       capture_output=True)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run(path, args):
    """(result, seconds, output); result is passed, skipped or FAILED."""
    name = os.path.basename(path)
    cwd = PACK
    if name.endswith(".mjs"):
        node = shutil.which("node")
        if not node:
            return "FAILED", 0, "Node.js is not installed."
        command = [node, path] + ([args.browser] if args.browser else [])
    elif name in NEEDS_COMFYUI:
        if not args.comfyui:
            return "skipped", 0, "SKIP: needs --comfyui <folder>"
        cwd = args.comfyui
        command = [args.python, "-c", ON_CPU, args.comfyui, path]
    else:
        command = [args.python, path]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1")
    began = time.monotonic()
    # to a file: a pipe stays open while a left-over browser holds it
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        late = False
        try:
            process.wait(args.timeout)
        except subprocess.TimeoutExpired:
            late = True
            stop(process)
        log.seek(0)
        output = log.read().decode("utf-8", "replace").strip()
    took = time.monotonic() - began
    if late:
        return "FAILED", took, output + "\nStopped after %d seconds." % args.timeout
    if process.returncode:
        return "FAILED", took, output or "exit code %d" % process.returncode
    if output.splitlines()[-1:] and output.splitlines()[-1].startswith("SKIP"):
        return "skipped", took, output
    return "passed", took, output


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--comfyui", default=os.environ.get("COMFYUI", ""))
    parser.add_argument("--browser", default=find_browser())
    parser.add_argument("--python", default=python())
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--timeout", type=int, default=900,
                        help="seconds for one test; loading a real ComfyUI on "
                             "a busy Windows PC can take five minutes")
    parser.add_argument("--no-skips", action="store_true",
                        help="a test file that is skipped counts as failed")
    args = parser.parse_args()
    if args.comfyui:
        args.comfyui = os.path.abspath(args.comfyui)
        if not os.path.isfile(os.path.join(args.comfyui, "comfy", "options.py")):
            parser.error("no ComfyUI in %s" % args.comfyui)

    files = sorted(glob.glob(os.path.join(HERE, "_*_test.py"))
                   + glob.glob(os.path.join(HERE, "_*_test.mjs")))
    if args.names:
        files = [f for f in files
                 if any(n in os.path.basename(f) for n in args.names)]
    if not files:
        parser.error("no test has that in its name")
    files.sort(key=lambda f: os.path.basename(f) not in SLOW)

    results = {"passed": [], "skipped": [], "FAILED": []}
    began = time.monotonic()
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        jobs = [(os.path.basename(f), pool.submit(run, f, args)) for f in files]
        for name, job in jobs:
            result, took, output = job.result()
            results[result].append(name)
            print("%-8s %-34s %5.1f s" % (result, name, took), flush=True)
            if result == "FAILED":
                print("\n".join("    " + line
                                for line in output.splitlines()[-40:]))
            else:
                for line in output.splitlines():
                    if line.lstrip().startswith("SKIP"):
                        print("    " + line.strip())
    print("\n%d passed, %d skipped, %d failed in %d s" % (
        len(results["passed"]), len(results["skipped"]),
        len(results["FAILED"]), time.monotonic() - began))
    if results["FAILED"]:
        print("Failed: " + " ".join(results["FAILED"]))
    return 1 if results["FAILED"] or (args.no_skips and results["skipped"]) else 0


if __name__ == "__main__":
    sys.exit(main())
