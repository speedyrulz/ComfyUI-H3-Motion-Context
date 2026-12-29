// SessionStart hook: install the CPU-only test packages in a Claude Code cloud session.
// It does nothing on your own computer. tests/run_all.py finds the packages by itself.
// By hand, when a session did not run it: node .claude/hooks/cloud-setup.mjs
import { spawn } from "node:child_process";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));

// The same packages as the "Tests" job in .github/workflows/tests.yml.
export const PIP_INSTALLS = [
  "torch torchvision --index-url https://download.pytorch.org/whl/cpu",
  "numpy scipy pillow av aiohttp safetensors",
];

// Run a program; reject with the end of its output.
function run(command, args) {
  return new Promise((done, fail) => {
    const child = spawn(command, args, { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] });
    let output = "";
    for (const stream of [child.stdout, child.stderr]) stream.on("data", (data) => { output += data; });
    child.on("error", fail);
    child.on("close", (code) => (code === 0
      ? done()
      : fail(new Error(`${command} ${args.join(" ")}: ${output.trim().slice(-500)}`))));
  });
}

async function main() {
  if (process.env.CLAUDE_CODE_REMOTE !== "true") return;
  const venv = join(homedir(), ".cache", "h3-motion-context-tests");
  const marker = join(venv, ".installed");    // what was installed, written last
  const wanted = PIP_INSTALLS.join("\n");
  try {
    if (!existsSync(marker) || readFileSync(marker, "utf8") !== wanted) {
      rmSync(marker, { force: true });
      await run("python3", ["-m", "venv", venv]);
      for (const packages of PIP_INSTALLS) {
        await run(join(venv, "bin", "python"), ["-m", "pip", "install", "-q", ...packages.split(" ")]);
      }
      writeFileSync(marker, wanted);
    }
    // Claude reads this output.
    console.log("The H3 test packages are installed. Run the tests with: python3 tests/run_all.py [part of a name]");
  } catch (error) {     // must not stop the session
    console.log(`H3 cloud test setup failed: ${error.message}`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
