// The Claude Code files in .claude: the GPU guard, the cloud test setup, the
// skills and the agent. No packages.
//   node tests/_claude_setup_test.mjs
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const at = (path) => fileURLToPath(new URL(`../${path}`, import.meta.url));
if (!existsSync(at(".claude"))) { console.log("SKIP: no .claude folder in this copy"); process.exit(0); }
const read = (path) => readFileSync(at(path), "utf8");
const { reasonToAsk } = await import(new URL("../.claude/hooks/gpu-guard.mjs", import.meta.url));
const { PIP_INSTALLS } = await import(new URL("../.claude/hooks/cloud-setup.mjs", import.meta.url));

let failed = 0;
const check = (name, ok) => { console.log(`${ok ? "PASS" : "FAIL"} ${name}`); if (!ok) failed += 1; };

// ---- the GPU guard ----
for (const line of [
  "python tests/_disk_torch_test.py",
  "cd tests && python _mv_flow_test.py",
  "timeout 60 ../../venv/Scripts/python.exe tests/_reference_torch_test.py",
  "CUDA_VISIBLE_DEVICES= python tests/_disk_torch_test.py",
  "python main.py --port 8199",
  "python -c 'import torch; print(torch.cuda.is_available())'",
  "vastai create instance 1",
  "CUDA_VISIBLE_DEVICES=-1 vastai create instance 1",
  "curl -X POST http://127.0.0.1:8188/prompt -d @job.json",
  "CUDA_VISIBLE_DEVICES=-1 curl http://127.0.0.1:8188/api/prompt -d @job.json",
]) check(`asks before: ${line}`, reasonToAsk(line, { env: {} }) !== "");
for (const line of [
  "python tests/run_all.py",
  "python3 tests/run_all.py mv_farm --comfyui C:/ai/ComfyUI",
  "CUDA_VISIBLE_DEVICES=-1 python tests/_disk_torch_test.py",
  "node tests/_mv_panel_test.mjs",
  "python .claude/skills/check-takes/take_check.py C:/ai/ComfyUI lilac 72",
  "curl http://127.0.0.1:8188/queue",
  "cat tests/_disk_torch_test.py",
  "git commit -m 'Run tests/_mv_farm_test.py on vast.ai'",
]) check(`lets through: ${line}`, reasonToAsk(line, { env: {} }) === "");
const ps = (line) => reasonToAsk(line, { powershell: true, env: {} });
check("PowerShell: asks before a test", ps("& 'C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe' tests\\_disk_torch_test.py") !== "");
check("PowerShell: asks before a render", ps("Invoke-RestMethod http://127.0.0.1:8188/prompt -Method Post -Body $job") !== "");
check("PowerShell: lets a hidden GPU through", ps("$env:CUDA_VISIBLE_DEVICES='-1'; python tests\\_disk_torch_test.py") === "");
const cloud = { CLAUDE_CODE_REMOTE: "true" };
check("cloud: tests run", reasonToAsk("python tests/_disk_torch_test.py", { env: cloud }) === "");
check("cloud: vast.ai is still asked about", reasonToAsk("vastai show instances", { env: cloud }) !== "");

const { CLAUDE_CODE_REMOTE, CUDA_VISIBLE_DEVICES, ...plain } = process.env;
const hook = (input) => spawnSync(process.execPath, [at(".claude/hooks/gpu-guard.mjs")], { input, encoding: "utf8", env: plain }).stdout;
const call = (command) => JSON.stringify({ tool_name: "Bash", tool_input: { command } });
check("the hook asks", JSON.parse(hook(call("vastai show instances"))).hookSpecificOutput.permissionDecision === "ask");
check("the hook is silent otherwise", hook(call("git status")) === "");
check("the hook asks when it cannot read the command", hook("nonsense").includes('"ask"'));

// ---- the settings, and the cloud setup ----
const { hooks } = JSON.parse(read(".claude/settings.json"));
for (const [event, file] of [["SessionStart", "cloud-setup.mjs"], ["PreToolUse", "gpu-guard.mjs"]])
  check(`${file} runs on ${event}`, JSON.stringify(hooks[event]).includes(`/.claude/hooks/${file}`));
const workflow = at(".github/workflows/tests.yml");
if (existsSync(workflow)) {
  const job = readFileSync(workflow, "utf8").split(/^ {2}comfyui:/m)[0];
  const installs = [...job.matchAll(/^ +pip install (.+)$/gm)].map((m) => m[1].trim());
  check("the cloud installs what the GitHub tests install", JSON.stringify(installs) === JSON.stringify(PIP_INSTALLS));
}
const home = mkdtempSync(join(tmpdir(), "h3-setup-"));
const local = spawnSync(process.execPath, [at(".claude/hooks/cloud-setup.mjs")],
  { encoding: "utf8", env: { ...plain, HOME: home, USERPROFILE: home } });
check("the setup does nothing on your own computer", local.status === 0 && local.stdout === "" && readdirSync(home).length === 0);
const broken = spawnSync(process.execPath, [at(".claude/hooks/cloud-setup.mjs")],
  { encoding: "utf8", env: { ...plain, HOME: home, USERPROFILE: home, PATH: home, CLAUDE_CODE_REMOTE: "true" } });
check("a failed setup lets the session start", broken.status === 0 && broken.stdout.includes("setup failed"));
rmSync(home, { recursive: true, force: true });

// ---- the skills and the agent ----
const head = (path) => read(path).replace(/\r/g, "").match(/^---\n([\s\S]+?)\n---\n/)?.[1] ?? "";
for (const name of readdirSync(at(".claude/skills")))
  check(`skill ${name} has its name and a description`, new RegExp(`^name: ${name}$`, "m").test(head(`.claude/skills/${name}/SKILL.md`))
    && /^description: \S/m.test(head(`.claude/skills/${name}/SKILL.md`)));
check("only the user starts ship-h3", /^disable-model-invocation: true$/m.test(head(".claude/skills/ship-h3/SKILL.md")));
check("the reviewer cannot edit", /^tools: Read, Grep, Glob, Bash$/m.test(head(".claude/agents/finished-work-reviewer.md")));
const review = read(".claude/agents/finished-work-reviewer.md");
for (const [, file] of review.matchAll(/`(\w+\.py)`/g))
  check(`the reviewer's ${file} exists`, existsSync(at(file)) || existsSync(at(`tests/${file}`)));
const code = ["mv_render", "nexus_pipeline", "nexus_registry", "nexus_models", "mv_project", "routes_mv", "mv_worker"].map((f) => read(`${f}.py`)).join("\n");
for (const name of ["hard_key", "look_key", "_look_base", "_Upscale", "CLIP_KEYS", "UPSCALE_KEYS", "stage_keys", "cond_key",
  "MODEL_PATCHES", "adapt", "every_pass", "applied", "DEFAULT_SETTINGS", "LOCKED", "TIMING", "SETTINGS", "known", "clean_state", "PROTOCOL"])
  check(`the reviewer's ${name} exists`, new RegExp(`^(def |class )?${name}\\b`, "m").test(code));

console.log(failed ? `${failed} failed` : "All Claude setup checks pass.");
process.exit(failed ? 1 : 0);
