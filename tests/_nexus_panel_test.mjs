// node tests/_nexus_panel_test.mjs [path to Edge or Chromium]
// Real DOM and Nexus modules, with ComfyUI's queue and HTTP API stubbed.
// No running ComfyUI, model files, network server or npm dependencies.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const browser = process.argv[2] || (process.platform === "win32"
  ? String.raw`C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe` : "chromium");
const web = (name) => readFileSync(new URL(`../web/h3_nexus${name}.js`, import.meta.url), "utf8");
const moduleURL = (code) => "data:text/javascript;base64," + Buffer.from(code).toString("base64");
const fileMenu = moduleURL(readFileSync(new URL("../web/h3_file_menu.js", import.meta.url), "utf8")
  .replace('import { api } from "../../scripts/api.js";', "const api = window.nexusApi;"));
const storyPanel = moduleURL(readFileSync(new URL("../web/h3_story_panel.js", import.meta.url), "utf8")
  .replace("./h3_file_menu.js", fileMenu)
  .replace('import { api } from "../../scripts/api.js";', "const api = window.nexusApi;"));
const panel = web("").replace('import { app } from "../../scripts/app.js";', "")
  .replace('import { api } from "../../scripts/api.js";', "")
  .replace("./h3_file_menu.js", fileMenu)
  .replace("./h3_story_panel.js", storyPanel)
  .replace("./h3_nexus_help.js", moduleURL(web("_help")))
  .replace("./h3_nexus_lyrics.js", moduleURL(web("_lyrics")))
  .replace("./h3_nexus_viewer.js", moduleURL(web("_viewer").replace(
    'import { api } from "../../scripts/api.js";', "const api = window.nexusApi;").replace("./h3_run_watch.js",
    moduleURL(readFileSync(new URL("../web/h3_run_watch.js", import.meta.url), "utf8")
      .replace('import { api } from "../../scripts/api.js";', "const api = window.nexusApi;")))));

async function test(app, api) {
  const check = (ok, msg) => { if (!ok) throw Error(msg); };
  const tick = () => new Promise((resolve) => setTimeout(resolve, 10));
  const nodes = [], queue = [], calls = [];
  const type = "MiniMaxH3MotionContextNexus";
  const emit = (name, detail) => api.dispatchEvent(new CustomEvent(name, { detail }));
  const spec = {
    modes: ["t2v", "ref", "i2v"], memory: { detected: "24" },
    samplers: ["res_multistep", "euler", "res_2m"], schedulers: ["simple", "beta", "beta57"],
    model_patches: [{ id: "shift", customizable: true, label: "Shift", params: { video: 12, audio: 3 } },
      { id: "sparse", label: "Sparse Attention", node: "BlockSparseAttention", default_enabled: false,
        params: { method: "sol-attn", tau: 1.3, spark_keep: 20, extra_tokens: 256 },
        param_meta: {
          method: { type: "combo", label: "Method", options: ["sol-attn", "spark-attn"] },
          tau: { type: "float", label: "Tau", when: { method: "sol-attn" } },
          spark_keep: { type: "float", label: "Keep percent", when: { method: "spark-attn" } },
          extra_tokens: { type: "int", label: "Extra", when: { method: ["sol-attn", "sla"] } } } }],
  };
  // Nexus plugins as /models lists them (nexus_plugins.find)
  const G = "GeiruMotionContextAdapter";
  const plugins = [
    { node: "BrokenPlugin", name: "Broken one", icon: "", order: [], always_on: [], lock_when: {},
      touches: [], problem: "Broken one can't run as a Nexus plugin: it does not say what it touches." },
    { node: G, name: "Geiru protection", icon: "M8 1.8l5 2v4c0 3.2-2.2 5.4-5 6.4-2.8-1-5-3.2-5-6.4v-4z",
      order: ["degradation_protection", "block_mode", "blocks"], always_on: ["geiru_protection"],
      lock_when: { blocks: { block_mode: ["lighting blocks"] } },
      touches: ["attention", "noise", "latent", "upscale_head"], problem: "" },
    { node: "GuardTwo", name: "Zed guard", icon: "", order: [], always_on: [], lock_when: {},
      touches: ["upscale_head"], problem: "" },
  ];
  const schemas = {
    [G]: { node: G, installed: true, params: [
      { name: "blocks", label: "blocks", type: "string", default: "31-33, 36-44, 47", tooltip: "Which blocks" },
      { name: "block_mode", label: "block mode", type: "combo", options: ["lighting blocks", "custom blocks"], default: "lighting blocks" },
      { name: "degradation_protection", label: "degradation protection", type: "combo",
        options: ["Motion Context", "MC and Upscale", "Upscale Only"], default: "MC and Upscale" },
      { name: "source_clip", label: "source clip", type: "int", default: 1, min: 1, max: 99999 } ] },
    GuardTwo: { node: "GuardTwo", installed: true, params: [] },
  };
  const saved = [];
  const history = {};
  let finishTest = null, slowKey = 0, loadedNow = null;
  let progressNow = "", storyView = null, finishCaption, videos, picked = 1, finishStatus, sigmaAsk = "";
  let cleared, restored;
  api.apiURL = (path) => path;
  api.fetchApi = async (path, options = {}) => {
    const url = new URL(path, "https://example.invalid");
    const body = JSON.parse(options.body || "{}");
    calls.push([url.pathname, body]);
    let data = {};
    if (path === "/queue") {
      if (body.delete) {
        const i = queue.findIndex((item) => body.delete.includes(item[1]));
        if (i >= 0) queue.splice(i, 1);
      }
      data = { queue_pending: queue };
    } else if (path.endsWith("/llm/models")) data = { models: [{ id: "a/one", note: "free, sees pictures", free: true, sees: true }, { id: "b/two", note: "text only", free: false, sees: false }] };
    else if (path.endsWith("/models")) data = { spec, plugins, refmods_ready: true, status: { loaded: true },
      loras: ["turbo.safetensors", "Style/Fine_Detail.safetensors", "Style/anime.safetensors"] };
    else if (url.pathname.endsWith("/patch_schema")) data = schemas[url.searchParams.get("node")] || { installed: false, params: [] };
    else if (path.endsWith("/presets/save")) saved.push(body.config);
    else if (url.pathname.startsWith("/history/")) data = history[url.pathname.slice(9)] ? { [url.pathname.slice(9)]: history[url.pathname.slice(9)] } : {};
    else if (url.pathname.endsWith("/chain")) data = { chain: url.searchParams.get("name"), clips: [1], cleared };
    else if (url.pathname.endsWith("/takes")) data = {
      chain: url.searchParams.get("chain"), clip: 1, picked,
      takes: [1, 2].map((take) => ({ take, filename: `take${take}.mp4` })),
    };
    else if (path.endsWith("/takes/pick")) {
      picked = body.take;
      data = { picked };
    }
    else if (path.endsWith("/upscales/clear")) data = body.sure ? { removed: 3, locked: 0 } : { upscales: 3, bytes: 2.44e9 };
    else if (path.endsWith("/chain/clear")) data = { slots: 1, removed: 1, locked: 0 };
    else if (path.endsWith("/chain/restore")) data = restored;
    else if (path.endsWith("/chain/cleared/delete")) { data = { clips: cleared.clips }; cleared = { ...cleared, id: "bbbbbbbb", clips: 2, older: { count: 0, bytes: 0 } }; }
    else if (path.endsWith("/upscale_status")) data = picked === 2 && !finishStatus
      ? await new Promise((resolve) => { finishStatus = resolve; }) : videos || { clips: 0 };
    else if (path.endsWith("/upscale_delete_movie")) { data = { deleted: true }; if (videos?.videos) videos.videos.movie = null; }
    else if (path.endsWith("/upscale_redo")) { data = { reset: true }; delete videos?.videos?.clips?.[body.clip_index]; }
    else if (url.pathname.endsWith("/sigmas")) {
      sigmaAsk = url.search;
      data = { sigmas: [1, 0.97297, 0.92308, 0.8, 0] };
    }
    else if (path.endsWith("/tile_plan")) data = { error: "mock" };
    else if (path.endsWith("/presets")) data = [{ id: "p", name: "Demo", config: { crf: 21 } }];
    else if (path.endsWith("/llm")) data = { models: ["tiny.gguf"], mmproj: ["vision.gguf"], running: loadedNow };
    else if (path.includes("/story/")) data = storyView;
    else if (path.endsWith("/caption")) data = await new Promise((resolve) => { finishCaption = resolve; });
    else if (path.endsWith("/prefs") && body.llm?.api_key && slowKey) await new Promise((r) => setTimeout(r, slowKey));
    else if (path.endsWith("/llm/test")) {
      const [ok, answer] = await new Promise((resolve) => { finishTest = resolve; });
      return { ok, status: ok ? 200 : 400, json: async () => answer };
    }
    else if (path.endsWith("/llm/now")) data = { now: progressNow };
    else if (path.endsWith("/enhance")) data = { text: "New text", kind: "ref" };
    return { ok: true, json: async () => data };
  };
  let pause, omitHook = false;
  app.queuePrompt = async () => {
    if (pause) await pause;
    const graph = Object.fromEntries(nodes.map((n) => [n.id, {
      class_type: type, inputs: { nexus_ui: n.widget.getValue() },
    }]));
    queue.push([0, `q${queue.length}`, graph]);
    if (!omitHook) for (const node of nodes) node.widget.afterQueued();
    return true;
  };
  class Node {
    setSize() {}
    addDOMWidget(name, type, el, opts) {
      this.root = el;
      el.style.width = "1800px";
      el.style.height = "520px";
      document.body.append(el);
      return this.widget = { name, type, ...opts };
    }
    state() { return JSON.parse(this.widget.getValue()).execState; }
    field(sel) { return this.root.querySelector(sel); }
    change(sel, value) {
      const el = this.field(sel);
      el.value = value;
      el.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }
  await app.extension.beforeRegisterNodeDef(Node, { name: type });
  for (let i = 1; i <= 2; i++) {
    const n = new Node();
    nodes.push(n);
    n.id = i;
    n.onNodeCreated();
    n.widget.setValue(JSON.stringify({ execState: {
      chain_folder: "My Movie", mode: "ref", refmods: [{name: "test"}],
      seed_control: "increment", token_budget: 60000, custom_budget: i === 2,
      patches: { shift: { custom: true } }, user_prompt: "Test",
    }, uiState: { open: { model: true, speed: true, presets: true, enhancer: true, video: true, midtab: "refs",
      [`plug_${G}`]: true, plug_BrokenPlugin: true, plug_GuardTwo: true } } }));
    n.onAdded();
  }
  await tick();
  const [a, b] = nodes;
  // plugins: one section each, after Speed and memory
  const plug = (n) => a.field(`[data-plugon="${n}"]`);
  const labels = [...a.root.querySelectorAll(".nx-sec-label")].map((el) => el.textContent);
  const at = labels.indexOf("Speed and memory");
  check(labels.slice(at + 1, at + 4).join() === "Broken one,Geiru protection,Zed guard",
    `plugin sections after Speed and memory, in name order: ${labels}`);
  check(plug("BrokenPlugin") && a.root.textContent.includes("does not say what it touches"), "a broken plugin says why");
  check(a.root.querySelector(`[data-sec="plug_${G}"] .nx-sec-ic svg path`)?.getAttribute("d")?.startsWith("M8 1.8"),
    "a plugin's own icon");
  plug(G).click();
  await tick();
  check(a.state().plugins[G].on === true, "plugin switched on");
  const blocks = () => a.field(`[data-pp="__plug:${G}"][data-pk="blocks"]`);
  const locked = () => a.root.querySelector(`[data-sec="plug_${G}"]`).parentElement.querySelector(".nx-locked input");
  check(!blocks() && locked()?.disabled && locked().value === "31-33, 36-44, 47", "blocks locked by lighting blocks");
  const order = [...a.root.querySelectorAll(`[data-pp="__plug:${G}"]`)].map((el) => el.dataset.pk);
  check(order[0] === "degradation_protection" && order[1] === "block_mode", `plugin's field order: ${order}`);
  a.change(`[data-pp="__plug:${G}"][data-pk="block_mode"]`, "custom blocks");
  check(blocks() && !locked(), "custom blocks unlocks the box");
  a.change(`[data-pp="__plug:${G}"][data-pk="blocks"]`, "1-2");
  a.change(`[data-pp="__plug:${G}"][data-pk="block_mode"]`, "lighting blocks");
  let vals = a.state().plugins[G].values;
  check(!("blocks" in vals) && vals.__kept_blocks === "1-2", "locking keeps the typed blocks aside");
  a.change(`[data-pp="__plug:${G}"][data-pk="block_mode"]`, "custom blocks");
  vals = a.state().plugins[G].values;
  check(vals.blocks === "1-2" && blocks().value === "1-2", "unlocking brings them back");
  // Sparse Attention shows the picked method's own settings
  a.field('[data-ptoggle="sparse"]').click();
  await tick();
  const sparse = () => [...a.root.querySelectorAll('[data-pp="sparse"]')].map((el) => el.dataset.pk).join();
  check(sparse() === "method,tau,extra_tokens", `Sol-Attn's settings: ${sparse()}`);
  a.change('[data-pp="sparse"][data-pk="method"]', "spark-attn");
  await tick();
  check(sparse() === "method,spark_keep" && a.field('[data-pk="spark_keep"]').value === "20", `Spark's settings: ${sparse()}`);
  a.change('[data-pk="spark_keep"]', "30");
  check(a.state().patches.sparse.method === "spark-attn" && a.state().patches.sparse.spark_keep === 30, "Spark saved");
  a.field('[data-ptoggle="sparse"]').click();
  await tick();
  // two upscale guards: warned in the section, and no run starts
  plug("GuardTwo").click();
  await tick();
  check(a.root.textContent.includes("Zed guard also guards the upscale"), "guard clash warned");
  a.field("[data-cb=reroll]").click();
  await tick();
  check(queue.length === 0 && a.root.textContent.includes("both guard the upscale"), "guard clash stops the run");
  plug("GuardTwo").click();
  // presets hold every plugin setting
  const name = a.field("[data-pname]");
  name.value = "With Geiru";
  name.dispatchEvent(new Event("input"));
  // Enter while picking a Japanese word is not Save
  const savedBefore = saved.length;
  name.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", isComposing: true, bubbles: true }));
  await tick();
  check(saved.length === savedBefore, "Enter inside a word being typed saves nothing");
  a.field("[data-psave]").click();
  await tick();
  const p = saved.at(-1)?.plugins?.[G];
  check(p?.on === true && p.values.blocks === "1-2" && p.values.degradation_protection === "MC and Upscale"
    && p.values.source_clip === 1, `preset holds the plugin: ${JSON.stringify(p)}`);
  // and a saved state keeps plugins, and drops what is not a plain value
  a.widget.setValue(JSON.stringify({ execState: { ...a.state(), plugins: { [G]: { on: true, values: { blocks: "3", bad: { x: 1 } } } } } }));
  check(a.state().plugins[G].values.blocks === "3" && !("bad" in a.state().plugins[G].values), "plugins survive a reload, cleaned");
  plug(G).click();
  await tick();
  check(a.state().token_budget === 74752 && b.state().token_budget === 60000, "auto vs manual budget");
  check(!a.field("[data-unload]").disabled, "loaded model status");
  const audio = a.field('[data-pk="audio"]');
  audio.focus(); audio.value = "7";
  a.field("[data-sec=look]").click();
  check(document.activeElement.dataset.pk === "audio" && document.activeElement.value === "7"
    && a.field('[data-pk="video"]').value === "12", "patch focus and draft isolation");
  a.field("[data-rmcop]").nextElementSibling.click();
  check(a.state().refmods[0].copies === 2, "RefMod stepper");
  // Chain/takes can respond several frames before the new upscale status.
  const rail = a.field(".nx-rail.right .nx-rail-scroll");
  rail.scrollTop = rail.scrollHeight;
  const finish = () => a.field('[data-useg="auto_upscale"]');
  const control = finish(), y = () => finish().getBoundingClientRect().top - rail.getBoundingClientRect().top;
  const before = y(), scroll = rail.scrollTop, bounds = rail.getBoundingClientRect();
  a.field('[data-take="2"]').click();
  check(y() === before && finish() === control, "preview leaves Finish in place");
  const after = rail.getBoundingClientRect();
  check(after.x === bounds.x && after.y === bounds.y,
    `preview moved Finish: ${bounds.x},${bounds.y} to ${after.x},${after.y}`);
  a.field("[data-lowcard] .nv-b.primary").click();
  await tick();
  check(finishStatus && picked === 2, "Use take awaits new upscale status");
  check(y() === before && rail.scrollTop === scroll && finish() === control,
    `Finish shifted during take switch: ${before} to ${y()}, scroll ${scroll} to ${rail.scrollTop}`);
  finishStatus({ clips: 1, states: [{ clip: 1, state: "new" }] });
  await tick();
  check(y() === before && rail.scrollTop === scroll && finish() === control
    && a.field("[data-upmain]").textContent.trim() === "Upscale clip 1", "Finish updates in place after pick");
  a.field("[data-cb=clear]").click();
  for (const [typed, folder] of [["\u30c6\u30b9\u30c8", "\u30c6\u30b9\u30c8"], ["\u6771\u4eac/\u591c 2", "\u6771\u4eac/\u591c_2"], ["e\u0301te\u0301", "\u00e9t\u00e9"], ["\u0939\u093f\u0928\u094d\u0926\u0940", "\u0939\u093f\u0928\u094d\u0926\u0940"], ["a<b>|?*c", "a_b____c"], ["../x", "x"]]) {
    a.change("[data-c=chain_folder]", typed);
    check(a.state().chain_folder === folder, `chain name ${typed}: ${a.state().chain_folder}`);
  }
  a.change("[data-c=chain_folder]", "Scene A");
  a.field("[data-cb=clear]").click();
  a.change("[data-c=chain_folder]", "Scene B");
  a.field("[data-cb=clear]").click();
  check(!calls.some(([path]) => path.endsWith("/chain/clear")), "old confirmation invalidated");
  // holding Enter is one press: the browser clicks again only when the page lets it
  const held = (o) => a.field("[data-cb=clear]").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true, ...o }));
  check(held({}) && !held({ repeat: true }), "holding Enter does not confirm Clear latents");
  a.field("[data-cb=clear]").click();
  await tick();
  check(calls.filter(([path]) => path.endsWith("/chain/clear")).map(([, data]) => data.chain).join() === "Scene_B", "confirmed folder");
  const upButton = () => a.field("[data-cb=clearup]"), upCalls = () => calls.filter(([path]) => path.endsWith("/upscales/clear")).map(([, data]) => data);
  const stopAt = a.field("[data-stopnow]").getBoundingClientRect(), latAt = a.field("[data-cb=clear]").getBoundingClientRect(), upAt = upButton().getBoundingClientRect();
  check(upAt.top === latAt.top && upAt.left > latAt.left && stopAt.top > latAt.top && stopAt.left === latAt.left && Math.abs(stopAt.right - upAt.right) < 1, "Clear upscales right of Clear latents, Stop full width below");
  upButton().click();
  await tick();
  check(/Sure/.test(upButton().textContent) && upCalls().length === 1 && !upCalls()[0].sure, "Clear upscales asks first");
  a.change("[data-c=chain_folder]", "Scene A");
  check(!/Sure/.test(upButton().textContent), "another chain asks again");
  a.change("[data-c=chain_folder]", "Scene B");
  upButton().click(); await tick();
  upButton().click(); await tick();
  check(upCalls().at(-1).sure === true && upCalls().at(-1).chain === "Scene_B" && !/Sure/.test(upButton().textContent), "Clear upscales on the second click");
  // what was cleared: one line, Restore at once, Delete now on the second click
  const line = () => a.field("[data-clearedrow]"), to = (end) => calls.filter(([path]) => path.endsWith(end)).map(([, data]) => data);
  const again = async () => { a.change("[data-c=chain_folder]", "Scene A"); a.change("[data-c=chain_folder]", "Scene B"); await tick(); };
  check(!line(), "nothing cleared, no line");
  cleared = { id: "aaaaaaaa", clips: 12, when: 1.7e9, until: 1.7e9 + 604800, bytes: 1.25e9, older: { count: 2, bytes: 3e6 } };
  await again();
  check(/12 cleared clips, 1\.3 GB, kept until .+\. 2 older clears are kept too, 3 MB\./.test(line()?.textContent), `the line: ${line()?.textContent}`);
  a.field("[data-cb=clear]").click();
  a.field("[data-cb=forget]").click();
  await tick();
  check(!to("/cleared/delete").length && /Sure/.test(a.field("[data-cb=forget]").textContent) && !/Sure/.test(a.field("[data-cb=clear]").textContent), "Delete now asks first, and takes Clear's question back");
  a.field("[data-cb=reset]").click();
  a.field("[data-cb=forget]").click();
  await tick();
  check(!to("/cleared/delete").length, "another button in between: it asks again");
  a.field("[data-cb=forget]").click();
  await tick();
  check(JSON.stringify(to("/cleared/delete")) === '[{"chain":"Scene_B","id":"aaaaaaaa"}]' && /^\s*2 cleared clips/.test(line().textContent) && !/Sure/.test(line().textContent), "it deletes what the line shows, then the older one is offered");
  restored = { chain: "Scene_B", beside: false, clips: 2, slots: 2, last: 2 };
  a.field("[data-cb=clear]").click();
  const clears = to("/chain/clear").length;
  a.field("[data-cb=restore]").click();
  await new Promise((r) => setTimeout(r, 250));
  check(JSON.stringify(to("/chain/restore")) === '[{"chain":"Scene_B","id":"bbbbbbbb"}]' && a.root.textContent.includes("Restored 2 clips.") && a.state().chain_folder === "Scene_B", "Restore");
  a.field("[data-cb=clear]").click();
  await new Promise((r) => setTimeout(r, 250));
  check(to("/chain/clear").length === clears, "a Restore in between never confirms Clear latents");
  restored = { chain: "Scene_B_restored", beside: true, clips: 2, slots: 2, last: 2 };
  a.field("[data-cb=restore]").click();
  await new Promise((r) => setTimeout(r, 250));
  check(a.state().chain_folder === "Scene_B_restored" && /new clips, so 2 clips came back beside it.*upscaling again/.test(a.root.textContent), "beside new clips: the panel shows that chain and says what to do");
  check(!/Sure/.test(a.field("[data-cb=clear]").textContent), "and nothing is armed there");
  a.change("[data-c=chain_folder]", "MusicVideo/song");
  await tick();
  check(/Music Video doesn't look/.test(line().textContent), "a Music Video chain is warned before the click");
  cleared = undefined;
  a.change("[data-c=chain_folder]", "Scene B");
  await tick();
  a.field("[data-pload]").click();
  await tick();
  const qualities = calls.filter(([p]) => p.endsWith("/upscale_status")).map(([, data]) => data.mp4.crf);
  check(qualities.includes(21), `preset refresh: ${a.state().crf}, ${qualities}, ${window.failure}`);
  const quality = a.field("[data-un=crf]");
  quality.nextElementSibling.dispatchEvent(new PointerEvent("pointerdown", { button: 0 }));
  check(a.state().crf === 22 && quality.isConnected, "adjust in place until release");
  window.dispatchEvent(new PointerEvent("pointerup"));
  await tick();
  check(calls.filter(([p, d]) => p.endsWith("/upscale_status") && d.mp4.crf === 22).length === 1,
    "one status refresh on release");
  const upMode = (v) => a.field(`[data-useg=upscale_mode][data-v=${v}]`);
  a.field("[data-sec=uprefine]").click();
  check(upMode("Refine").classList.contains("on") && a.field("[data-un=start_noise]") && !a.field("[data-un=reference_noise]"), "Refine first");
  upMode("Reference").click();
  await tick();
  check(a.state().upscale_mode === "Reference" && a.field("[data-un=reference_noise]").value === "83.5" && !a.field("[data-un=start_noise]"), "Reference has its own noise");
  upMode("Refine").click();
  await tick();
  check(a.state().upscale_mode === "Refine" && a.field("[data-un=start_noise]"), "back to Refine");
  a.field("[data-sec=uprefine]").click();
  a.change("[data-lf=model]", "tiny.gguf");
  a.field("[data-enhgo]").click();
  await tick();
  const actions = calls.filter(([path, data]) => path.endsWith("/enhance") || (path.endsWith("/prefs") && data.llm));
  check(actions.length === 2 && actions[0][1].llm.model === "tiny.gguf" && a.state().enhanced === "New text", "save before enhance");
  a.field("[data-cb=approve]").click();
  await tick();
  check(a.state().clip_index === 2 && a.state().seed === 1 && b.state().seed === 0, "Approve and skipped seed");
  b.field("[data-cb=reroll]").click();
  await tick();
  check(queue.length === 2 && b.state().seed === 1 && a.state().seed === 1, "separate submissions");
  const owner = JSON.parse(queue[0][2][1].inputs.nexus_ui);
  emit("h3mc-nexus/status", { stage: "started", io_id: owner.io_id, request_id: owner.job.request_id, prompt_id: "q0" });
  emit("execution_success", { prompt_id: "unrelated" });
  check(a.field("[data-cb=reroll]").disabled && b.field("[data-cb=reroll]").disabled, "ignore foreign completion");
  b.field("[data-stopnow]").click();
  await tick();
  check(queue.length === 1 && queue[0][1] === "q0", "only remove B from queue");
  a.field("[data-stopnow]").click();
  await tick();
  check(calls.some(([p, d]) => p === "/interrupt" && d.prompt_id === "q0"), "only interrupt A");
  emit("execution_interrupted", { prompt_id: "q0" });
  check(!a.field("[data-cb=reroll]").disabled && !b.field("[data-cb=reroll]").disabled, "both released");
  queue.length = 0;
  let resume;
  pause = new Promise((resolve) => { resume = resolve; });
  omitHook = true;
  a.field("[data-cb=reroll]").click();
  b.field("[data-cb=reroll]").click();
  await tick();
  b.field("[data-stopnow]").click();
  resume();
  await tick();
  check(queue.length === 1 && a.state().seed === 2 && b.state().seed === 1, "cancel before submission and fallback seed");
  const next = JSON.parse(queue[0][2][1].inputs.nexus_ui);
  const ids = { io_id: next.io_id, request_id: next.job.request_id, prompt_id: "q0" };
  emit("h3mc-nexus/status", { stage: "started", ...ids });
  emit("h3mc-nexus/status", { stage: "clip", state: "done", ...ids });
  emit("execution_success", { prompt_id: "q0" });
  await tick();
  check(!a.field("[data-cb=reroll]").disabled && !b.field("[data-cb=reroll]").disabled, "release on success");
  // ComfyUI answers false for a run it accepted when some other output
  // has an error: keep tracking it, unless this node was the one dropped
  const normal = app.queuePrompt;
  let errors = { 9: { dependent_outputs: ["9"] } }, accept = true;
  const post = api.queuePrompt = async (number, prompt) => {
    if (!accept) throw Error("refused");
    queue.push([0, "qE", prompt.output]);
    return { prompt_id: "qE", node_errors: errors };
  };
  app.queuePrompt = async () => {
    const output = Object.fromEntries(nodes.map((n) => [n.id, { class_type: type, inputs: { nexus_ui: n.widget.getValue() } }]));
    try { await api.queuePrompt(0, { output }); } catch { /* ComfyUI shows its own message */ }
    return false;
  };
  const aText = () => a.root.textContent;
  queue.length = 0;
  a.field("[data-cb=chain]").click();
  await tick();
  check(queue.length === 1 && a.field("[data-cb=reroll]").disabled && !aText().includes("Could not queue"), "accepted run is tracked");
  {
    const s = JSON.parse(queue[0][2][1].inputs.nexus_ui);
    const r = { io_id: s.io_id, request_id: s.job.request_id, prompt_id: "qE" };
    emit("h3mc-nexus/status", { stage: "started", ...r });
    emit("h3mc-nexus/status", { stage: "clip", state: "done", ...r });
    emit("execution_success", { prompt_id: "qE" });
    await tick();
  }
  check(queue.length === 2, `the chain goes on to the next clip: ${queue.length}`);
  emit("execution_interrupted", { prompt_id: "qE" });
  errors = { 7: { dependent_outputs: ["1"] } };
  a.field("[data-cb=reroll]").click();
  await tick();
  check(!a.field("[data-cb=reroll]").disabled && aText().includes("This Nexus node can't run"), "dropped node frees the buttons");
  accept = false;
  a.field("[data-cb=reroll]").click();
  await tick();
  check(!a.field("[data-cb=reroll]").disabled && aText().includes("ComfyUI did not take the run"), "a real refusal still stops");
  check(api.queuePrompt === post, "ComfyUI's own function is put back");
  delete api.queuePrompt;
  app.queuePrompt = normal;
  queue.length = 0; queue.push([0, "q0", {}]);
  b.mode = 4;
  b.field("[data-cb=reroll]").click();
  await tick();
  check(queue.length === 1 && !b.field("[data-cb=reroll]").disabled, "bypassed node cannot get stuck");
  const frame = (name) => b.widget.setValue(JSON.stringify({ execState: { mode: "i2v", start_image: name } }));
  frame("first.png");
  b.change("[data-lf=mmproj]", "vision.gguf");
  b.field("[data-describe]").click();
  await tick();
  // how it is going shows by the button pressed and under Enhance, with a Stop
  const nowOf = () => [...b.root.querySelectorAll("[data-llmnow]")].map((el) => el.textContent);
  check(nowOf().length === 2 && nowOf().every((t) => /^Describing the first frame/.test(t))
    && b.field(".nx-noterow + .nx-now"), "a Describe says it is working, beside its button too");
  progressNow = "waiting for OpenRouter, 5 s";
  await new Promise((r) => setTimeout(r, 1100));
  check(nowOf().every((t) => t === "Describing the first frame (waiting for OpenRouter, 5 s)"), "and how it is going");
  b.field("[data-llmcancel]").click();
  await tick();
  check(calls.some(([p]) => p.endsWith("/llm/cancel")) && nowOf().every((t) => t === "Stopping...")
    && b.field("[data-llmcancel]").disabled, "Stop is passed on");
  check(finishCaption && calls.filter(([p]) => p.endsWith("/prefs")).at(-1)[1].llm.mmproj === "vision.gguf",
    "save vision settings before Describe");
  // your own server: its key goes straight to the server, never into the page's settings
  b.field("[data-llmown='1']").click();
  b.change("[data-lf=url]", "http://box:8080");
  b.change("[data-ln=max_tokens]", "8000");
  b.change("[data-lkey]", "sk-secret");
  await tick(); await tick();
  const saves = calls.filter(([p]) => p.endsWith("/prefs")).map(([, d]) => d);
  const keyAt = saves.findIndex((d) => d.llm?.api_key);
  check(saves[keyAt]?.llm.api_key === "sk-secret" && saves.slice(0, keyAt).at(-1)?.llm.url === "http://box:8080"
    && saves.slice(0, keyAt).at(-1)?.llm.max_tokens === 8000, "address and length are saved before the key");
  check(!saves.some((d, i) => i !== keyAt && JSON.stringify(d).includes("sk-secret"))
    && b.field("[data-lkey]").value === "" && !JSON.stringify(b.state()).includes("sk-secret"), "the key is not kept in the page");
  b.change("[data-ln=max_tokens]", "");
  // an online service: its own model, and your server's setup is left alone
  const llmNow = async () => { await new Promise((r) => setTimeout(r, 400)); return calls.filter(([p]) => p.endsWith("/prefs")).at(-1)[1].llm; };
  b.field("[data-llmown='online']").click();
  let L = await llmNow();
  check(L.online === true && L.own_server === true && L.url === "http://box:8080", "Online service keeps your own server's address");
  check(b.field("[data-llmown='online']").classList.contains("on") && !b.field("[data-llmown='1']").classList.contains("on")
    && !b.field("[data-lf=url]") && !b.field("[data-lf=service_url]"), "a named service has no address box");
  check(b.field("[data-lf=service]").options.length === 5 && /sent to this service/.test(b.field("[data-lf=service]").closest(".nx-field").parentElement.textContent),
    "five services, and it says what is sent");
  b.field("[data-svcmodels]").click();
  await tick(); await new Promise((r) => setTimeout(r, 400));
  check(calls.some(([p]) => p.endsWith("/llm/models")) && b.root.querySelectorAll("#nx-svc-models option").length === 2, "Find models fills the list");
  b.change("[data-lf=model_openrouter]", "a/one");
  check(/2 models found, 1 of them free/.test(b.field("[data-svcmsg]").textContent) && b.root.querySelector("#nx-svc-models option").label === "free, sees pictures"
    && /free\. It can see pictures/.test(b.field("[data-svcpick]").textContent), "the list says what is free and what can see");
  check(!b.field("[data-svcmix]"), "one model has no warning about mixing");
  b.change("[data-lf=model_openrouter]", "openrouter/free");
  check(/free one at random/.test(b.field("[data-svcmix]")?.textContent || ""), "the random free pick says so");
  b.change("[data-lf=model_openrouter]", "openrouter/auto");
  check(/picks one for every request/.test(b.field("[data-svcmix]")?.textContent || ""), "and the automatic one");
  b.change("[data-lf=model_openrouter]", "a/one");
  b.change("[data-ln=online_max_tokens]", "9000");
  // changed on a Story node: shown here, and never saved over with the old one
  const storyMod = await import(window.storyPanelUrl);
  let told = null;
  const dropLlm = storyMod.onLlm((p) => { told = p; });
  storyMod.shareLlm({ model_openrouter: "c/three", api_key: "sk-never" });
  await tick();
  check(b.field("[data-lf=model_openrouter]").value === "c/three" && !("api_key" in told), "a Story node's change shows in Nexus, without the key");
  b.change("[data-ln=online_max_tokens]", "9000");
  check((await llmNow()).model_openrouter === "c/three" && told.online_max_tokens === 9000, "both changes are kept, and the Story node hears Nexus's");
  dropLlm();
  b.change("[data-lf=service]", "claude");
  check(b.field("[data-lf=model_claude]").value === "" && !b.field("[data-lf=model_openrouter]")
    && !b.root.querySelectorAll("#nx-svc-models option").length, "each service has its own model and list");
  b.change("[data-lf=service]", "other");
  check(!!b.field("[data-lf=service_url]"), "Other asks for an address");
  b.field("[data-llmown='1']").click();
  L = await llmNow();
  check(L.online === false && L.own_server === true && L.model_openrouter === "c/three" && L.online_max_tokens === 9000 && !L.max_tokens
    && b.field("[data-lf=url]").value === "http://box:8080", "and back to your own server as it was");
  // Thinking: off to start with, on both kinds of server
  const think = () => b.field('[data-lpt="thinking"]').getAttribute("aria-pressed");
  check(think() === "false", "Thinking starts off");
  b.field('[data-lpt="thinking"]').click();
  b.field("[data-llmown='0']").click();
  check(think() === "true", "Thinking stays on with Nexus's own LLM");
  await new Promise((r) => setTimeout(r, 400));
  check(calls.filter(([p]) => p.endsWith("/prefs")).at(-1)[1].llm.thinking === true, "Thinking is saved");
  b.field('[data-lpt="thinking"]').click();
  check(b.field("[data-llmtest]").disabled, "no Test while the LLM describes");
  frame("replacement.png");
  finishCaption({ text: "Description of the original frame" });
  await tick();
  check(!b.state().start_note && b.state().start_image === "replacement.png", "discard caption for a replaced frame");
  // Test, beside Refresh: what was just typed is saved first, and the first click counts
  {
    // a click as a mouse makes it: a box being typed in is left, which saves
    // it, unless the button keeps it; a button drawn again meanwhile loses it
    const mouse = (find, box, text) => {
      box.focus(); box.value = text;
      let first = null;
      box.addEventListener("blur", () => { first = !find().disabled; box.dispatchEvent(new Event("change", { bubbles: true })); }, { once: true });
      const b = find();
      b.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
      if (b.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, cancelable: true }))) box.blur();
      b.dispatchEvent(new PointerEvent("pointerup", { bubbles: true }));
      if (b.isConnected) b.click();
      check(first, "the box is left before anything else happens");
    };
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const testBtn = () => b.field("[data-llmtest]"), testSays = () => b.field("[data-llmtested]")?.textContent || "";
    const sentTo = (end) => calls.filter(([p]) => p.endsWith(end));
    check(!testBtn().disabled && testBtn().nextElementSibling.matches("[data-llmrefresh]"), "Test is back once the LLM is free");
    b.field("[data-llmown='online']").click();
    b.change("[data-lf=service]", "openrouter");
    await wait(400);
    slowKey = 200;
    progressNow = "loading tiny.gguf, 5 s";
    mouse(testBtn, b.field("[data-lkey]"), "sk-test");
    await wait(50);
    check(!sentTo("/llm/test").length && testBtn().disabled && b.field("[data-llmcancel]"), "the test waits for the key's save");
    await wait(400);
    const keysThen = calls.map(([p, d]) => p.endsWith("/llm/test") ? "test" : d.llm?.api_key).filter(Boolean);
    check(keysThen.slice(-2).join() === "sk-test,test" && JSON.stringify(sentTo("/llm/test")[0][1]) === "{}", `the key goes first (${keysThen})`);
    await wait(1100);
    check(nowOf().length === 2 && nowOf().every((t) => t === "Testing the LLM (loading tiny.gguf, 5 s)"), `how it goes is shown (${nowOf()})`);
    const stops = sentTo("/llm/cancel").length;
    b.field(".nx-sec [data-llmcancel], [data-sec] [data-llmcancel]").click();
    await tick();
    check(sentTo("/llm/cancel").length === stops + 1 && nowOf().every((t) => t === "Stopping..."), "Stop is passed on");
    finishTest([false, { error: "Stopped." }]);
    await tick();
    check(testSays() === "Stopped." && !b.field(".err[data-llmtested]") && !testBtn().disabled && !nowOf().length, "stopped, not failed");
    const tryIt = async (...answer) => { testBtn().click(); await wait(50); finishTest(answer); await tick(); };
    await tryIt(true, { text: "Text works.", warning: "It can't see.", running: null });
    check(testSays() === "Text works." && b.field("[data-llmtestwarn]").textContent === "It can't see.", "the answer and its warning");
    // a model typed in, then straight to Test
    mouse(testBtn, b.field("[data-lf=model_openrouter]"), "d/four");
    await wait(50);
    check(!testSays() && sentTo("/prefs").at(-1)[1].llm.model_openrouter === "d/four" && calls.at(-1)[0].endsWith("/llm/test"), "the model is saved first, and the old answer is gone");
    finishTest([false, { error: "No such model." }]);
    await tick();
    check(testSays() === "No such model." && b.field(".err[data-llmtested]"), "a failure");
    b.change("[data-lkey]", "sk-again");
    await wait(300);
    check(!testSays(), "another key clears it");
    // Find models waits for the key as well
    const lists = sentTo("/llm/models").length;
    mouse(() => b.field("[data-svcmodels]"), b.field("[data-lkey]"), "sk-find");
    await wait(50);
    check(sentTo("/llm/models").length === lists, "Find models waits for the key");
    await wait(400);
    check(sentTo("/llm/models").length === lists + 1, "then it asks");
    slowKey = 0;
    b.field("[data-llmown='0']").click();
    await wait(400);
    // which model is loaded, after a test that ended the one before
    loadedNow = { model: "tiny.gguf" };
    await tryIt(true, { text: "Works.", running: loadedNow });
    check(b.field("[data-llmstop]"), "the loaded model is shown");
    loadedNow = null;
    await tryIt(false, { error: "It stopped while loading." });
    await wait(50);
    check(!b.field("[data-llmstop]") && testSays() === "It stopped while loading.", "not loaded any more, and the failure stays");
    loadedNow = { model: "tiny.gguf" };
    await tryIt(true, { text: "Works.", running: loadedNow });
    loadedNow = null;
    testBtn().click(); await wait(50);
    b.field('[data-lpt="thinking"]').click();
    await wait(400);
    finishTest([true, { text: "Works.", running: null }]);
    await wait(50);
    check(!b.field("[data-llmstop]") && /changed during the test/.test(testSays()), "nor after a setup changed meanwhile");
    b.field('[data-lpt="thinking"]').click();
    await wait(400);
  }
  // Supply a real image to the browser without needing an encoded movie.
  const posters = [];
  const image = document.createElement("canvas");
  image.width = 640; image.height = 360;
  api.apiURL = (path) => {
    if (!path.includes("/upscale_frame?")) return path;
    const q = new URL(path, "https://example.invalid").searchParams;
    posters.push(q);
    const ctx = image.getContext("2d");
    ctx.fillStyle = q.get("v") === "movie:1" ? "red" : "blue";
    ctx.fillRect(0, 0, image.width, image.height);
    return image.toDataURL();
  };
  // Switching workflow tabs rebuilds the node: the run in flight carries
  // over to the new panel, clock and stages included.
  queue.length = 0;
  const rebuild = (old) => {
    const value = old.widget.getValue();
    old.onRemoved();
    old.root.remove();
    const n = new Node();
    n.id = old.id;
    nodes[nodes.indexOf(old)] = n;
    n.onNodeCreated();
    n.onAdded();
    n.widget.setValue(value);
    return n;
  };
  let c = nodes[0];
  c.field("[data-cb=reroll]").click();
  await tick();
  const sent = JSON.parse(queue[0][2][c.id].inputs.nexus_ui);
  const run = { io_id: sent.io_id, request_id: sent.job.request_id, prompt_id: queue[0][1] };
  emit("h3mc-nexus/status", { stage: "started", ...run });
  emit("h3mc-nexus/status", { stage: "sample", state: "live", note: "3 of 8", ...run });
  await tick(); await tick();
  const clockBefore = c.field("[data-timer]").textContent;
  c = rebuild(c);
  await tick();
  check(c.field("[data-timer]").classList.contains("running") && c.field("[data-timer]").textContent !== "00:00:000"
    && c.field("[data-timer]").textContent >= clockBefore, `clock carries on: ${clockBefore} then ${c.field("[data-timer]").textContent}`);
  check(c.root.querySelector(".nx-stagebox.live")?.textContent.includes("3 of 8"), "the live stage carries over");
  check(c.field("[data-cb=reroll]").disabled, "still running after the rebuild");
  emit("h3mc-nexus/status", { stage: "clip", state: "done", ...run });
  emit("execution_success", { prompt_id: run.prompt_id });
  await tick();
  check(!c.field("[data-cb=reroll]").disabled && !c.field("[data-timer]").classList.contains("running"),
    "the rebuilt panel finishes the run");
  // the run ends while no panel is listening: its result waits, and the
  // end of the prompt is read from ComfyUI's history
  queue.length = 0;
  c.field("[data-cb=reroll]").click();
  await tick();
  const sent2 = JSON.parse(queue[0][2][c.id].inputs.nexus_ui);
  const run2 = { io_id: sent2.io_id, request_id: sent2.job.request_id, prompt_id: queue[0][1] };
  emit("h3mc-nexus/status", { stage: "started", ...run2 });
  const value = c.widget.getValue();
  c.onRemoved(); c.root.remove();
  emit("h3mc-nexus/status", { stage: "clip", state: "done", ...run2 });
  emit("execution_success", { prompt_id: run2.prompt_id });
  queue.length = 0;
  history[run2.prompt_id] = { status: { status_str: "success", completed: true } };
  const d = new Node();
  d.id = c.id; nodes[nodes.indexOf(c)] = d;
  d.onNodeCreated(); d.onAdded(); d.widget.setValue(value);
  await tick(); await tick();
  check(!d.field("[data-cb=reroll]").disabled && !d.field("[data-timer]").classList.contains("running"),
    "a run that ended during the switch is settled from the history");
  // after a page reload nothing is handed over: the run is found in
  // ComfyUI's queue by the node's io_id
  const io = JSON.parse(d.widget.getValue()).io_id;
  queue.length = 0;
  queue.push([0, "qR", { [d.id]: { class_type: type, inputs: { nexus_ui: JSON.stringify({
    io_id: io, queued_by: io, job: { kind: "clip", clip: 1, request_id: "r9" } }) } } }]);
  const reload = d.widget.getValue();
  d.onRemoved(); d.root.remove();
  const e = new Node();
  e.id = d.id; nodes[nodes.indexOf(d)] = e;
  e.onNodeCreated(); e.onAdded(); e.widget.setValue(reload);
  await tick(); await tick();
  check(e.field("[data-cb=reroll]").disabled, "a reload finds this node's run waiting in the queue");
  emit("h3mc-nexus/status", { stage: "started", io_id: io, request_id: "r9", prompt_id: "qR" });
  await tick();
  check(e.field("[data-timer]").classList.contains("running"), "and follows it once it starts");
  queue.length = 0;
  emit("h3mc-nexus/status", { stage: "clip", state: "done", io_id: io, request_id: "r9", prompt_id: "qR" });
  emit("execution_success", { prompt_id: "qR" });
  await tick();
  check(!e.field("[data-cb=reroll]").disabled, "and finishes it");
  // coming back to the browser: both players check their files again,
  // not during a run, not twice in a row
  const looks = () => calls.filter(([p]) => p.endsWith("/upscale_status")).length;
  let n0 = looks();
  window.dispatchEvent(new Event("focus"));
  await tick();
  check(looks() === n0 + nodes.filter((n) => n.root.isConnected).length, `focus re-reads the upscale status: ${n0} to ${looks()}`);
  n0 = looks();
  window.dispatchEvent(new Event("focus"));
  await tick();
  check(looks() === n0, "a second focus right after does not read again");
  const viewer = createUpViewer({ chain: () => "Nexus/demo", out: () => "Nexus/custom" });
  videos = { clips: 1, videos: { clips: { 1: { filename: "one.mp4", v: 1 } } } };
  await viewer.refresh();
  check(viewer.showing() === 1, "show existing upscale");
  const original = viewer.player.current();
  await viewer.refresh();
  check(viewer.player.current() === original, "preserve unchanged playback");
  videos = null;
  await viewer.refresh();
  check(viewer.showing() === null && !viewer.player.current(), "clear a missing upscale");
  videos = { clips: 0, videos: { movie: { filename: "movie.mov", fps: 24, v: "movie:1" } } };
  const poster = () => viewer.root.querySelector('[data-w="movie"] .nv-uimg')?.style.backgroundImage;
  await viewer.refresh();
  await tick();
  const first = poster();
  check(first?.includes("data:image/jpeg") && posters[0].get("which") === "movie"
    && posters[0].get("chain_folder") === "Nexus/demo" && posters[0].get("output_folder") === "Nexus/custom",
    "movie gets its own thumbnail even without clip tiles");
  await viewer.refresh();
  await tick();
  check(posters.length === 1 && poster() === first, "reuse unchanged movie thumbnail");
  videos.videos.movie.v = "movie:2";
  await viewer.refresh();
  await tick();
  check(posters.length === 2 && poster()?.includes("data:image/jpeg") && poster() !== first,
    "replace thumbnail after movie rebuild");
  // the X on a tile deletes: asks once, then the movie or that clip's upscale
  videos = { clips: 1, states: [{ clip: 1, state: "done" }], videos: {
    movie: { filename: "movie.mov", fps: 24, v: "movie:3" }, clips: { 1: { filename: "one.mp4", v: 1 } } } };
  await viewer.refresh();
  await tick();
  const x = (w) => viewer.root.querySelector(`[data-w="${w}"] .nv-tx`);
  check(x("movie") && x(1), "movie and upscaled clip tiles have a delete X");
  x("movie").click();
  await tick();
  check(!calls.some(([p]) => p.endsWith("/upscale_delete_movie")), "the first click only asks");
  x("movie").click();
  await new Promise((r) => setTimeout(r, 250));   // the player lets go of the file first
  const del = calls.find(([p]) => p.endsWith("/upscale_delete_movie"));
  check(del && del[1].chain_folder === "Nexus/demo" && del[1].output_folder === "Nexus/custom", "the second click deletes the movie");
  check(!viewer.root.querySelector('[data-w="movie"] .nv-tx') && viewer.status()?.videos?.clips?.[1], "the movie is gone, clip 1 stays");
  x(1).click(); x(1).click();
  await new Promise((r) => setTimeout(r, 250));
  check(calls.find(([p]) => p.endsWith("/upscale_redo"))?.[1].clip_index === 1, "the clip X deletes that clip's upscale");
  const busyViewer = createUpViewer({ chain: () => "Nexus/demo", out: () => "Nexus/custom", busy: () => true });
  videos = { clips: 1, states: [{ clip: 1, state: "done" }], videos: { clips: { 1: { filename: "one.mp4", v: 1 } } } };
  await busyViewer.refresh();
  const redos = calls.filter(([p]) => p.endsWith("/upscale_redo")).length;
  const bx = busyViewer.root.querySelector('[data-w="1"] .nv-tx');
  bx.click(); bx.click();
  await tick();
  check(calls.filter(([p]) => p.endsWith("/upscale_redo")).length === redos, "no delete during a run");
  busyViewer.destroy();
  viewer.destroy();
  // ---- Story: the same panel as the Story node's, on Nexus's settings ----
  const SV = { chain: "demo", kind: "chain", plan: "TITLE: Demo", planned: 2, beats: [{ n: 1, text: "She sits.", locked: false }],
    clips: [{ clip: 1, prompt: "Clip one.", beat: "She sits.", lines: [], waiting: [], note: "", rendered: true }],
    run_clip: 1, next_write: 2, note: "", refs: [], mode: "ref", timing: { frames: 124, fps: 24, held: 22, trim: 0, unread: [], words: [12, 10] } };
  storyView = SV;
  const sn = new Node();
  nodes.length = 0; nodes.push(sn);
  sn.id = 9; sn.onNodeCreated();
  const n1 = calls.length;
  sn.widget.setValue(JSON.stringify({ io_id: "story-io", execState: { chain_folder: "demo", mode: "ref", clip_index: 1, segments: 0,
    ref_images: [{ name: "a.png", role: "scene" }, { name: "sub/it's \"b\".png" }], ref_videos: [{ name: "v.mp4" }], enhanced_versions: ["kept"], story: { clips: 2, idea: 7 } } }));
  sn.onAdded();
  await new Promise((r) => setTimeout(r, 700));
  check(sn.state().prompt_mode === "single" && !sn.field("[data-single]").hidden && sn.field("[data-story]").hidden, "Single clip to start with");
  // tiles show small copies, never the full-size file
  const tiles = [...sn.root.querySelectorAll(".nx-ref .nx-thumb")];
  const shows = tiles.map((t) => new URL(t.style.backgroundImage.slice(5, -2), "https://example.invalid"));
  check(shows.length === 3 && shows.every((u) => u.pathname.endsWith("/nexus/thumb")), "reference tiles ask for small copies");
  check(shows[1].searchParams.get("name") === "sub/it's \"b\".png" && shows[2].searchParams.get("name") === "v.mp4", "and name their file");
  check(!sn.root.querySelector(".nx-ref video"), "no video player in a tile");
  tiles[0].click();
  const peek = document.querySelector('img[src*="/view?"]');
  check(!!peek, "a closer look is the original");
  document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  peek.closest(".h3nx")?.remove();
  check(sn.state().story.clips === 2 && sn.state().story.idea === "", "story settings are checked on the way in");
  check(!calls.slice(n1).some(([p]) => p.includes("/story/")), "Single clip never asks for a story");
  check(!sn.field(".nx-strip").textContent.includes("Story"), "no Story step in Single clip");
  sn.field('[data-pm="story"]').click();
  await new Promise((r) => setTimeout(r, 400));
  const asked = calls.filter(([p]) => p.endsWith("/story/state"));
  check(asked.length && asked.at(-1)[1].nexus.ref_images[0].role === "scene" && asked.at(-1)[1].node === "story-io"
    && Array.isArray(asked.at(-1)[1].nexus.refmod_info), "Story is asked with Nexus's settings");
  check(!sn.field("[data-story]").hidden && sn.field("[data-single]").hidden && sn.root.querySelectorAll(".st-clip").length === 1
    && sn.field(".nx-strip").textContent.includes("Story"), "Story shown in its place");
  check(!sn.field('.h3st [data-sec="refs"]') && !sn.field('.h3st [data-sec="llm"]'), "Nexus's own references and LLM setup are used");
  const idea = sn.field('.h3st [data-k="idea"]');
  idea.value = "A heist"; idea.dispatchEvent(new Event("input"));
  check(sn.state().story.idea === "A heist" && sn.state().enhanced_versions[0] === "kept", "saved with the workflow, nothing else lost");
  api.dispatchEvent(new CustomEvent("h3mc-story/update", { detail: { node: "story-io", view: { ...SV, note: "Told by io id" } } }));
  await tick();
  check(sn.field(".h3st [data-status]").textContent.includes("Told by io id"), "messages reach the panel");
  // Chain stops at the story's last clip
  sn.field('[data-cb="chain"]').click();
  await new Promise((r) => setTimeout(r, 60));
  check(sn.state().clip_index === 2 && queue.length, "Chain moves on to clip 2");
  await new Promise((r) => setTimeout(r, 300));
  check(sn.field('.h3st [data-act="write"]').disabled && sn.field('[data-pm="single"]').disabled, "locked while a run is on");
  const jobUi = JSON.parse(queue.at(-1)[2][9].inputs.nexus_ui), had = queue.length;
  emit("execution_start", { prompt_id: queue.at(-1)[1] });
  emit("h3mc-nexus/status", { io_id: "story-io", stage: "started", request_id: jobUi.job.request_id, prompt_id: queue.at(-1)[1] });
  emit("h3mc-nexus/status", { io_id: "story-io", stage: "story", state: "live", note: "Planning the story", request_id: jobUi.job.request_id, prompt_id: queue.at(-1)[1] });
  check(sn.field(".nx-strip").textContent.includes("Planning the story"), "the strip shows what the LLM is doing");
  emit("h3mc-nexus/status", { io_id: "story-io", stage: "clip", state: "done", request_id: jobUi.job.request_id, prompt_id: queue.at(-1)[1],
    result: { clip: 2, chain: "demo", filename: "t.mp4", subfolder: "", type: "output", frames: 85, seconds: 3.5, take: 1, total: 9 } });
  emit("execution_success", { prompt_id: queue.at(-1)[1] });
  await new Promise((r) => setTimeout(r, 500));
  check(queue.length === had && sn.state().clip_index === 2 && sn.field("[data-ctl]").textContent.includes("the story's last one"),
    "Chain stops at the story's last clip");
  // Start over goes back to clip 1, where the new film starts
  window.confirm = () => { throw Error("a popup leaves full screen"); };
  const n2 = calls.length;
  const overBtn = sn.field('.h3st [data-act="over"]');
  overBtn.click(); await tick();
  check(overBtn.textContent.includes("Click again") && overBtn.classList.contains("sure")
    && !calls.some(([path]) => path.endsWith("/start_over")), "Start over asks in the button");
  overBtn.click();
  check(overBtn.textContent === "Start over" && !overBtn.classList.contains("sure"), "and is itself again after");
  await new Promise((r) => setTimeout(r, 200));
  const overs = calls.slice(n2).filter(([p]) => p.endsWith("/story/start_over"));
  check(sn.state().clip_index === 1 && overs.at(-1)?.[1].nexus.clip_index === 1, "Start over goes back to clip 1");
  // ---- one look for the Nexus and Story nodes ----
  const heard = [];
  const drop = onLook((p) => heard.push(p.look));
  sn.root.querySelector('.nx-head [data-look="cyber"]').click();
  check(sn.root.dataset.look === "cyber" && heard.at(-1) === "cyber", "the Story nodes hear of a look picked in Nexus");
  shareLook({ look: "mint", themes: [] });
  check(sn.root.dataset.look === "mint" && sn.root.querySelector('.nx-head [data-look="mint"]').classList.contains("on"), "Nexus wears a look picked on a Story node");
  drop();
  // ---- custom sigmas ----
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const f = (q) => sn.field(q);
  if (!f("[data-sigtog]") && !f('[data-more="clip"]')) f('[data-sec="clip"]').click();
  if (!f("[data-sigtog]")) f('[data-more="clip"]').click();
  check(f("[data-sigtog]") && !f("[data-sigmas]") && !f('[data-c="steps"]').disabled, "custom sigmas is off to start with");
  f("[data-sigtog]").click();
  await wait(100);
  check(f("[data-sigmas]").value === "1, 0.97297, 0.92308, 0.8, 0", "switched on empty: filled from the scheduler");
  check(sigmaAsk.includes("scheduler=simple") && sigmaAsk.includes(`steps=${sn.state().steps}`) && sigmaAsk.includes("shift=12")
    && f("[data-sigfill]").textContent.includes(`simple, ${sn.state().steps} steps`), "asked with this setup");
  check(f('[data-c="steps"]').disabled && f('[data-c="steps"]').value === "4" && f('[data-c="scheduler"]').disabled
    && !f('[data-c="sampler_name"]').disabled, "the list replaces Steps and Scheduler, not the sampler");
  const typed = (text) => { const el = f("[data-sigmas]"); el.value = text; el.dispatchEvent(new Event("input")); return f("[data-signote]"); };
  check(typed("1 0.5").textContent.includes("2 steps, 1 down to 0 (the 0") && f("[data-signote]").className === "nx-note"
    && f('[data-c="steps"]').value === "2" && f('[data-sec="clip"] .nx-sec-sum').textContent.includes("2 steps"), "the line follows the typing");
  check(typed("1, 0.5, 0.7").textContent.includes("0.7 comes after 0.5") && f("[data-signote]").className === "nx-warn", "a number going up is named");
  check(typed("1, 1.5x").textContent.includes('"1.5x" is not a number') && typed("1.5").textContent.includes("above 1")
    && typed("").textContent.includes("empty") && typed("0.6, 0").textContent.includes("starts below 1"), "the other problems are said");
  typed("1, 0.4, 0");
  check(sn.state().custom_sigmas === true && sn.state().sigmas === "1, 0.4, 0", "saved with the workflow");
  f("[data-sigtog]").click();
  check(!f("[data-sigmas]") && !f('[data-c="steps"]').disabled && f('[data-c="steps"]').value === String(sn.state().steps)
    && sn.state().sigmas === "1, 0.4, 0", "off: Steps is back and the list is kept");
  f("[data-sigtog]").click();
  await wait(60);
  check(f("[data-sigmas]").value === "1, 0.4, 0", "on again: the list is as it was left");
  f("[data-sigtog]").click();
  // ---- low-res video quality ----
  if (!f("[data-un=lr_crf]")) f('[data-sec="video"]').click();
  check(f("[data-un=lr_crf]")?.value === "16" && sn.state().lr_crf === 16, "low-res quality starts at 16");
  for (const [text, want] of [["11", 11], ["99", 51]]) {
    const el = f("[data-un=lr_crf]");
    el.value = text; el.dispatchEvent(new Event("change"));
    check(sn.state().lr_crf === want && sn.state().crf !== want, `low-res quality ${text} saved as ${want}, the upscale's left alone`);
  }
  // ---- LoRAs: type to search ----
  if (!f("[data-ladd]")) f('[data-sec="loras"]').click();
  f("[data-ladd]").click();
  const hitNames = () => [...sn.root.querySelectorAll("[data-lhit]")].map((b) => b.dataset.lhit);
  const search = (q) => { const el = f("[data-lfind]"); el.value = q; el.dispatchEvent(new Event("input")); };
  const press = (key) => f("[data-lfind]").dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
  check(f("[data-lfind]") && hitNames().length === 3, `Add LoRA opens the list: ${hitNames()}`);
  search("DETAIL style");
  check(hitNames().join() === "Style/Fine_Detail.safetensors", `every word, any order, any case, folders too: ${hitNames()}`);
  sn.widget.setValue(sn.widget.getValue ? sn.widget.getValue() : JSON.stringify({ execState: JSON.parse(JSON.stringify(sn.state())) }));
  await wait(50);
  if (f("[data-lfind]")) check(f("[data-lfind]").value === "DETAIL style" && hitNames().length === 1, "a redraw keeps the search");
  else { f("[data-lname='0']").click(); }
  search("safetensors"); press("ArrowDown"); press("Enter");
  check(sn.state().loras[0].name === "Style/Fine_Detail.safetensors" && !f("[data-lfind]")
    && f("[data-lname='0']").textContent.includes("Fine_Detail"), `arrow and Enter pick: ${sn.state().loras[0].name}`);
  check(!f("[data-lcivit='0']").disabled, "CivitAI follows the pick");
  f("[data-lname='0']").click(); search("zzz");
  check(!hitNames().length && f("[data-lhits]").textContent.includes("No LoRA matches"), "no match is said");
  f("[data-lname='0']").click();
  check(!f("[data-lfind]") && sn.state().loras[0].name === "Style/Fine_Detail.safetensors", "clicking the name again keeps the pick");
  f("[data-lname='0']").click(); f("[data-lhit='turbo.safetensors']").click();
  check(sn.state().loras[0].name === "turbo.safetensors", "a click picks");
  // a workflow saved with LoRAs comes back whole, a file that's gone included
  const rows = [{ name: "turbo.safetensors", strength_model: 0.65, strength_clip: 0.65, enabled: true, trigger_words: "neon city" },
    { name: "gone.safetensors", strength_model: 1.2, strength_clip: 1.2, enabled: false, trigger_words: "" }];
  sn.widget.setValue(JSON.stringify({ execState: { ...JSON.parse(JSON.stringify(sn.state())), loras: rows } }));
  await wait(50);
  check(JSON.stringify(sn.state().loras.map((l) => [l.name, l.strength_model, l.enabled, l.trigger_words]))
    === JSON.stringify(rows.map((l) => [l.name, l.strength_model, l.enabled, l.trigger_words])), `LoRAs come back: ${JSON.stringify(sn.state().loras)}`);
  check(f("[data-lname='0']").textContent === "turbo.safetensors" && f("[data-lstr='0']").value === "0.65"
    && f("[data-ltrig='0']").value === "neon city" && f("[data-lname='1']").textContent.includes("gone.safetensors (not found)"), "and show");
  // ---- samplers and schedulers from other packs ----
  const sched = () => f('[data-c="scheduler"]');
  check([...sched().options].some((o) => o.value === "beta57"), "a pack's scheduler is listed");
  const warns = () => [...sn.root.querySelectorAll('.nx-warn')].map((w) => w.textContent).join(" ");
  check(!warns().includes("isn't in this ComfyUI"), "nothing missing to start with");
  const kept = JSON.parse(JSON.stringify(sn.state()));
  sn.widget.setValue(JSON.stringify({ execState: { ...kept, scheduler: "bong_tangent" } }));
  await wait(100);
  check(sn.state().scheduler === "bong_tangent" && sched().value === "bong_tangent"
    && sched().selectedOptions[0].textContent.includes("(missing)") && warns().includes("scheduler bong_tangent isn't in this ComfyUI"), "a missing one stays picked and is said");
  // ---- the file menu ----
  {
  const fm = new Node();
  fm.id = 20; fm.onNodeCreated(); nodes.push(fm);
  fm.widget.setValue(JSON.stringify({ io_id: "files-io", execState: { chain_folder: "demo", mode: "ref", ref_images: [{ name: "a.png" }] } }));
  // reference size: Match, a size of your own, Max
  const sizeBtn = (v) => fm.field(`[data-refsize="${v}"]`), pxBox = () => fm.field("[data-refpx]");
  check(sizeBtn("match").classList.contains("on") && !pxBox(), "Match to start with, and no size box");
  sizeBtn("size").click();
  check(pxBox().value === "1024" && fm.state().ref_image_size === "size", "Size starts at 1024");
  fm.change("[data-refpx]", "1000");
  check(fm.state().ref_image_px === 992 && pxBox().value === "992", "in steps of 32");
  fm.change("[data-refpx]", "9000");
  check(fm.state().ref_image_px === 2048, "inside the limits");
  fm.change("[data-refpx]", "768");
  sizeBtn("max").click();
  check(!pxBox() && fm.state().ref_image_size === "max", "Max has no size box");
  sizeBtn("size").click();
  check(pxBox().value === "768", "the size picked is remembered");
  fm.onAdded(); await wait(300);
  const fetchPlain = api.fetchApi, urlPlain = api.apiURL, asked = [], small = [];
  api.apiURL = (path) => { if (path.includes("/thumb?")) { small.push(path); return "data:image/gif;base64,R0lGODlhAQABAAAAACwAAAAAAQABAAA="; } return urlPlain(path); };
  const answer = (d, ok = true) => ({ ok, status: ok ? 200 : 400, json: async () => d });
  api.fetchApi = async (path, o = {}) => {
    if (path.includes("/nexus/files/bring")) { asked.push(["bring", JSON.parse(o.body).name]); return answer({ name: "from_output/x_" + JSON.parse(o.body).name.split("/").pop() }); }
    if (path.includes("/nexus/files?")) {
      const q = new URL(path, "https://example.invalid").searchParams;
      asked.push([q.get("from"), q.get("kind")]);
      return answer({ more: 0, files: q.get("from") === "output" ? [{ name: "Nexus/demo/made.png", size: 5e6, time: 2 }]
        : [{ name: "one.png", size: 2000, time: 9 }, { name: "faces/<b>two.png", size: 2000, time: 8 }, { name: "faces/old/three.png", size: 2000, time: 7 }] });
    }
    return fetchPlain(path, o);
  };
  const menu = () => document.querySelector(".h3fm"), mq = (q) => menu().querySelector(q), tiles2 = () => [...menu().querySelectorAll(".tile")];
  fm.field("[data-refadd=ref_images]").click(); await wait(40);
  check(menu() && asked.join() === "input,image" && tiles2().length === 3, "Add opens a menu on the page, on the input folder");
  check(!menu().querySelector(".list b") && tiles2()[1].textContent.includes("<b>two"), "a file name is never read as HTML");
  check(small.some((p) => p.includes("/nexus/thumb?name=one.png&from=input")), "tiles are small copies");
  mq("input").value = "three"; mq("input").dispatchEvent(new Event("input"));
  check(tiles2().length === 1, "search");
  mq("input").value = ""; mq("select").value = "faces"; mq("select").dispatchEvent(new Event("change"));
  check(tiles2().length === 2, "a folder, with the ones in it");
  tiles2()[1].click(); tiles2()[0].click();
  mq("[data-in=output]").click(); await wait(40);
  tiles2()[0].click();
  check(mq("[data-go]").textContent === "Add 3" && tiles2()[0].querySelector(".no").textContent === "3", "several, in the order picked, from both folders");
  mq("[data-go]").click(); await wait(60);
  check(!menu() && fm.state().ref_images.map((r) => r.name).join() === "a.png,faces/old/three.png,faces/<b>two.png,from_output/x_made.png", `all added in order: ${JSON.stringify(fm.state().ref_images)}`);
  check(asked.filter((a) => a[0] === "bring").length === 1, "only the one from output is copied");
  // no more than H3 takes
  fm.widget.setValue(JSON.stringify({ io_id: "files-io", execState: { ...fm.state(), ref_images: Array.from({ length: 8 }, (_, i) => ({ name: `${i}.png` })) } })); await wait(40);
  fm.field("[data-refadd=ref_images]").click(); await wait(40);
  mq("[data-in=input]").click(); await wait(40);
  tiles2()[0].click(); await wait(60);
  check(!menu() && fm.state().ref_images.length === 9, "room for one: a click picks it");
  // the frame slots, and Esc
  fm.widget.setValue(JSON.stringify({ io_id: "files-io", execState: { ...fm.state(), mode: "i2v" } })); await wait(40);
  fm.field("[data-slot=start_image]").click(); await wait(40);
  check(menu() && !mq("[data-go]"), "a frame slot takes one");
  window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  check(!menu() && !fm.state().start_image, "Esc closes it and changes nothing");
  fm.field("[data-slot=start_image]").click(); await wait(40);
  tiles2()[0].click(); await wait(60);
  check(!menu() && fm.state().start_image === "one.png", "a click fills the slot");
  api.fetchApi = fetchPlain; api.apiURL = urlPlain;
  }

  // ---- live preview ----
  // a page nobody sees draws no frames: a timer stands in. The panel is
  // one of its own, with nothing queued.
  window.requestAnimationFrame = (fn) => setTimeout(() => fn(performance.now()), 16);
  window.cancelAnimationFrame = clearTimeout;
  const pn = new Node();
  for (const n of nodes) n.onRemoved();
  nodes.length = 0; nodes.push(pn); queue.length = 0;
  pn.id = 21; pn.onNodeCreated();
  pn.widget.setValue(JSON.stringify({ io_id: "live-io", execState: { chain_folder: "demo", mode: "t2v", user_prompt: "a", clip_index: 1, seed_control: "fixed" } }));
  pn.onAdded(); await wait(300);
  const pf = (q) => pn.field(q);
  const lsw = pf("[data-livetog]");
  check(!pn.state().live_preview && !lsw.classList.contains("on"), "live preview starts off");
  check(lsw.title.includes("taeh3.safetensors"), "and says how to make it sharp");
  const sheetOf = (cells) => {
    const c = document.createElement("canvas"); c.width = 32 * 2; c.height = 16 * Math.ceil(cells.length / 2);
    const g = c.getContext("2d");
    cells.forEach((col, i) => { g.fillStyle = col; g.fillRect((i % 2) * 32, Math.floor(i / 2) * 16, 32, 16); });
    return c.toDataURL("image/jpeg", 0.95).split(",")[1];
  };
  const loop = (step, cells, extra = {}) => ({ stage: "preview", state: "live", sheet: sheetOf(cells), cols: 2, width: 32, height: 16,
    times: cells.map((_, i) => i * 0.05), seconds: cells.length * 0.05, step, total: 8, refine: false, sharp: false, ...extra });
  const begin = async () => {
    pf("[data-cb=reroll]").click(); await wait(150);
    const ui = JSON.parse(queue.at(-1)[2][21].inputs.nexus_ui);
    const r = { io_id: ui.io_id, request_id: ui.job.request_id, prompt_id: queue.at(-1)[1] };
    emit("execution_start", { prompt_id: r.prompt_id });
    emit("h3mc-nexus/status", { stage: "started", ...r });
    return r;
  };
  const showing = () => pf("[data-lowcard] .nv-live");
  let lr = await begin();
  emit("h3mc-nexus/status", { ...loop(1, ["#f00", "#f00"]), ...lr }); await wait(60);
  check(!showing(), "off: a loop is not shown");
  api.dispatchEvent(new CustomEvent("execution_error", { detail: { prompt_id: lr.prompt_id, node_id: String(pn.id), exception_message: "x" } })); await wait(20);
  lsw.click();
  check(pn.state().live_preview === true && lsw.classList.contains("on"), "switched on");
  await wait(400);
  check(calls.filter(([p]) => p.endsWith("/prefs")).at(-1)[1].live_preview === true, "and saved for every workflow");
  pn.widget.setValue(JSON.stringify({ io_id: "live-io", execState: { ...pn.state(), live_preview: false } })); await wait(20);
  check(pn.state().live_preview === true && lsw.classList.contains("on"), "a workflow saved with it off doesn't turn it off");
  lr = await begin();
  emit("h3mc-nexus/status", { ...loop(3, ["#f00", "#00f", "#0f0"]), ...lr }); await wait(100);
  check(showing() && showing().textContent.includes("step 3 of 8"), "the loop covers the low-res player");
  const px = () => { const c = showing().querySelector("canvas"), p = c.getContext("2d").getImageData(16, 8, 1, 1).data; return [0, 1, 2].find((i) => p[i] > 180); };
  const hues = new Set();
  for (let i = 0; i < 60 && hues.size < 3; i++) { await wait(17); hues.add(px()); }
  check(hues.size === 3, `it plays every frame: ${[...hues]}`);
  emit("h3mc-nexus/status", { ...loop(1, ["#f00", "#f00"], { refine: true, total: 4 }), ...lr }); await wait(60);
  check(showing().textContent.includes("refine step 1 of 4"), "the refine is named");
  emit("h3mc-nexus/status", { stage: "decode", state: "live", ...lr });
  check(showing().textContent.includes("Decoding"), "it stays up while decoding");
  showing().querySelector(".nv-live-x").click();
  emit("h3mc-nexus/status", { ...loop(2, ["#f00", "#f00"]), ...lr }); await wait(60);
  check(!showing(), "x hides it for this run");
  api.dispatchEvent(new CustomEvent("execution_error", { detail: { prompt_id: lr.prompt_id, node_id: String(pn.id), exception_message: "x" } })); await wait(20);
  lr = await begin();
  emit("h3mc-nexus/status", { ...loop(1, ["#f00", "#f00"]), ...lr }); await wait(60);
  check(showing(), "and it is back on the next");
  api.dispatchEvent(new CustomEvent("execution_error", { detail: { prompt_id: lr.prompt_id, node_id: String(pn.id), exception_message: "x" } })); await wait(20);
  check(!showing(), "an error takes it away");

  {
    // ---- a second graphics card ----
    const g = new Node();
    nodes.push(g);
    g.id = 20;
    g.onNodeCreated();
    g.widget.setValue(JSON.stringify({ execState: { chain_folder: "Cards" }, uiState: { open: { model: true } } }));
    g.onAdded();
    await wait(100);
    const main = { id: "u0", name: "RTX 5060 Ti", gb: 15.9, main: true };
    const second = { id: 'u1"<x', name: "<img src=x>", gb: 15.9, main: false };
    const cards = async (list) => {
      spec.cards = list;
      if (!g.field("[data-refresh]")) g.field('[data-sec="model"]').click();
      g.field("[data-refresh]").click();
      await wait(150);
    };
    const enc = () => g.field('[data-f="text_encoder_gpu"]'), vae = () => g.field('[data-f="vae_gpu"]');
    const body = () => g.root.textContent.replace(/\s+/g, " ");
    await cards([main]);
    check(!enc() && !vae() && body().includes("sees both graphics cards") && !body().includes("not found; the main card"),
      "one card: one line and no selects");
    await cards([main, second]);
    check(enc() && vae() && enc().options.length === 2 && enc().value === "" && !enc().querySelector("img")
      && enc().options[0].textContent === "Main card (RTX 5060 Ti, 16 GB)" && enc().options[1].textContent === "<img src=x>, 16 GB"
      && enc().options[1].value === second.id, "two cards: two selects, names escaped");
    g.change('[data-f="text_encoder_gpu"]', second.id);
    await wait(50);
    check(g.state().text_encoder_gpu === second.id && g.state().vae_gpu === "" && enc().value === second.id, "the card is saved");
    const clear = () => g.field('[data-keepcard]');
    check(clear() && clear().getAttribute("aria-pressed") === "true" && g.state().clear_card === true, "the clean-up is on unless switched off");
    clear().click();
    await wait(50);
    check(g.state().clear_card === false && clear().getAttribute("aria-pressed") === "false" && body().includes("stays on the main card"), "switching it off is saved and said");
    await cards([main, { id: "other-abcd", name: "RTX 5060 Ti", gb: 15.9, main: false }]);
    check(enc().value === second.id && enc().selectedOptions[0].textContent === "Saved card (not found)"
      && body().includes("Text encoder on: not found; the main card is used.") && !body().includes("VAEs on: not found"),
    "a card that is gone stays chosen and says so");
    check(vae().options[0].textContent.includes("(…") && vae().options[1].textContent.endsWith("(…abcd)"), "two cards of one name are told apart");
    check(g.state().text_encoder_gpu === second.id, "and is kept");
    await cards([main]);
    check(!enc() && body().includes("Text encoder on: not found"), "also with one card");
  }
  // a panel of its own for the checks below
  const fresh = async (id, execState = {}, open = {}) => {
    const n = new Node();
    nodes.push(n);
    n.id = id;
    n.onNodeCreated();
    n.widget.setValue(JSON.stringify({ execState: { chain_folder: `Part ${id}`, mode: "t2v", user_prompt: "Test", ...execState }, uiState: { open } }));
    n.onAdded();
    await wait(60);
    return n;
  };
  const has = (n, sel) => document.activeElement === n.field(sel);
  const hit = (el, key) => el.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
  const real = api.fetchApi;
  const answers = (end, reply) => { api.fetchApi = (path, options) => path.endsWith(end) ? reply(path, options) : real(path, options); };

  {
    // ---- the end of a run is missed: the connection was down ----
    const n = await fresh(30, { segments: 3 });
    const reroll = () => n.field("[data-cb=reroll]"), strip = () => n.field(".nx-strip-msg").textContent;
    const go = async (start = true) => {
      await wait(20);
      const [, id, graph] = queue.at(-1), ui = JSON.parse(graph[n.id].inputs.nexus_ui);
      const run = { io_id: ui.io_id, request_id: ui.job.request_id, prompt_id: id, job: ui.job };
      if (start) emit("h3mc-nexus/status", { stage: "started", ...run });
      queue.length = 0;
      return { ...run, graph };
    };
    const back = async () => { api.dispatchEvent(new CustomEvent("reconnected")); await wait(60); };
    const ok = { status_str: "success", completed: true };
    queue.length = 0;
    reroll().click();
    let run = await go();
    queue.push([0, run.prompt_id, {}]);
    await back();
    check(reroll().disabled, "a run still going after a reconnect is left alone");
    queue.length = 0;
    history[run.prompt_id] = { status: ok };
    await back();
    check(!reroll().disabled && !n.field("[data-timer]").classList.contains("running") && n.root.textContent.includes("while the connection"),
      "a run that ended while the connection was down is over after the reconnect");
    reroll().click();
    run = await go();
    history[run.prompt_id] = { status: ok };
    n.field("[data-stopnow]").click();
    await wait(1700);
    check(!reroll().disabled, "Stop settles a run that is over already");
    reroll().click();
    run = await go();
    history[run.prompt_id] = { status: { status_str: "error", messages: [["execution_start", {}],
      ["execution_error", { node_id: String(n.id), exception_message: "Out of memory" }]] } };
    await back();
    check(!reroll().disabled && strip() === "Out of memory", "a run that failed meanwhile says why: " + strip());
    // Chain goes on with the next clip
    n.field("[data-cb=chain]").click();
    run = await go(false);
    const at = run.job.clip;
    history[run.prompt_id] = { status: ok, prompt: [0, run.prompt_id, run.graph] };
    await back();
    check(queue.length === 1 && n.state().clip_index === at + 1, "Chain carries on after the reconnect");
    // but not when this node wasn't in the run
    run = await go(false);
    history[run.prompt_id] = { status: ok, prompt: [0, run.prompt_id, {}] };
    await back();
    check(!queue.length && !reroll().disabled, "a run this node had no part in ends the chain");
  }
  {
    // ---- the keyboard: focus stays, and reaches everything ----
    const n = await fresh(31, { mode: "ref", ref_images: [{ name: "a.png" }, { name: "b.png" }] },
      { clip: true, model: true, loras: true, presets: true, upscale: true, midtab: "refs" });
    for (const sel of ['[data-sec="look"]', '[data-useg="scale"][data-v="3x"]', '[data-cb="reset"]', '[data-refsize="size"]', "[data-rmadd]",
      '[data-refon="ref_images"][data-i="1"]', '[data-tab="prompt"]', '[data-tab="refs"]', '[data-mode="ref"]']) {
      n.field(sel).focus(); n.field(sel).click();
      await wait(5);
      check(has(n, sel), `focus stays on ${sel}: ${document.activeElement.outerHTML.slice(0, 80)}`);
    }
    const plus = () => n.field('[data-c="steps"]').nextElementSibling;
    plus().focus(); plus().click();
    check(document.activeElement === plus() && n.state().steps === 21, "focus stays on the + of Steps");
    // every box has a name, every - and + says what it is for
    const bare = [...n.root.querySelectorAll(".nx-body input,.nx-body select,.nx-body textarea")].filter((el) => el.offsetParent && !el.labels?.length && !el.getAttribute("aria-label") && !el.title);
    check(!bare.length, "boxes without a name: " + bare.map((el) => el.outerHTML.slice(0, 90)));
    check(plus().getAttribute("aria-label") === "More: Steps", "the + of Steps says so: " + plus().getAttribute("aria-label"));
    // the search box shows that it has focus
    const box = n.field(".nx-search"), plain = getComputedStyle(box).borderColor;
    n.field("[data-search]").focus();
    check(getComputedStyle(box).borderColor !== plain, "the search box shows focus");
    // preset names, scene bar
    const preset = n.field("[data-ppick]");
    check(preset.tabIndex === 0 && preset.getAttribute("role") === "button", "a preset's name can be reached");
    hit(preset, "Enter");
    check(n.field("[data-pname]").value === "Demo", "Enter picks a preset");
    const shelf = n.field("[data-lowcard] .nv-shelf-h"), was = shelf.getAttribute("aria-expanded");
    hit(shelf, " ");
    check(shelf.tabIndex === 0 && shelf.getAttribute("aria-expanded") !== was, "Space folds the scene bar");
    hit(shelf, " ");
    n.widget.setValue(JSON.stringify({ ...JSON.parse(n.widget.getValue()), uiState: { open: { midtab: "refs" }, low: { history: [
      { filename: "one.mp4", kind: "take", clip: 1, take: 1, fps: 24, frames: 24 }, { filename: "two.mp4", kind: "take", clip: 1, take: 2, fps: 24, frames: 24 }], active: 1 } } }));
    await wait(40);
    const tiles = n.root.querySelectorAll("[data-lowcard] .nv-tile");
    check(tiles.length === 2 && tiles[0].tabIndex === 0 && tiles[0].getAttribute("aria-label").startsWith("C1"), "takes in the scene bar can be reached: " + tiles[0]?.outerHTML);
    hit(tiles[0], "Enter");
    check(tiles[0].classList.contains("nv-active"), "Enter shows a take");
    const add = n.field("[data-lowcard] .nv-add");
    add.focus(); hit(add, "Enter");
    await wait(20);
    const picker = document.querySelector(".nv-picker-o");
    check(picker?.contains(document.activeElement), "Enter on + opens the list");
    document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    check(!picker.isConnected && document.activeElement === add, "Escape closes it, and focus is back on +");
    // a look at a reference, and the system prompt: focus goes in and comes back
    const esc = () => window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    const from = n.field('[data-refon="ref_images"]');
    from.focus();
    n.field('[data-peek="a.png"]').click();
    const big = document.querySelector(".nv-lightbox");
    check(big && document.activeElement === big, "a closer look takes focus");
    let leaked = 0;
    const count = () => { leaked += 1; };
    document.addEventListener("keydown", count);
    hit(big, "Delete");
    document.removeEventListener("keydown", count);
    check(!leaked, "its keys don't reach ComfyUI");
    esc();
    check(!big.isConnected && document.activeElement === from, "and gives it back");
    n.field('[data-tab="prompt"]').click();
    const edit = n.field("[data-sysedit]");
    answers("/prompts/text?kind=ref&name=" + encodeURIComponent(n.field("[data-sysname]").value), async () => ({ ok: true, json: async () => ({ text: "Write well." }) }));
    edit.focus(); edit.click();
    await wait(30);
    check(document.querySelector(".nx-modal")?.contains(document.activeElement), "the prompt editor takes focus");
    esc();
    api.fetchApi = real;
    check(!document.querySelector(".nx-modal") && has(n, "[data-sysedit]"), "and gives it back to Edit");
    // First / Last: Enter opens the file menu, Escape goes back to the slot
    n.field('[data-mode="i2v"]').click(); n.field('[data-tab="refs"]').click();
    const slot = n.field('[data-slot="start_image"]');
    slot.focus(); hit(slot, "Enter");
    await wait(20);
    const menu = document.querySelector(".h3fm");
    check(menu && menu.contains(document.activeElement) && slot.getAttribute("aria-label") === "First frame", "Enter on a frame opens the file menu, which takes focus");
    esc();
    check(!menu.isConnected && document.activeElement === slot, "Escape closes it, and focus is back on the frame");
  }
  {
    // ---- numbers ----
    const n = await fresh(32, { steps: 20, loras: [{ name: "turbo.safetensors", strength_model: 0.8, strength_clip: 0.8, enabled: true }], mode: "ref", refmods: [{ name: "x", strength: 0.4, copies: 3 }] },
      { clip: true, loras: true, midtab: "refs" });
    for (const k of ["steps", "frames", "seconds", "width", "height", "seed", "segments"]) {
      const old = JSON.stringify(n.state()), shown = n.field(`[data-c="${k}"]`).value;
      n.change(`[data-c="${k}"]`, "");
      check(JSON.stringify(n.state()) === old && n.field(`[data-c="${k}"]`).value === shown, `${k} emptied: the old value comes back`);
    }
    for (const [k, typed, want] of [["steps", "500", 200], ["steps", "0", 1], ["seed", "-5", 0], ["width", "99999", 8192], ["segments", "-2", 0]]) {
      n.change(`[data-c="${k}"]`, typed);
      check(n.state()[k] === want && Number(n.field(`[data-c="${k}"]`).value) === want, `${k} ${typed} becomes ${want}: ${n.state()[k]}`);
    }
    for (const [sel, want] of [['[data-lstr="0"]', "0.8"], ['[data-rmstr="0"]', "0.4"], ['[data-rmcop="0"]', "3"]]) {
      n.field(sel).value = ""; n.field(sel).dispatchEvent(new Event("input", { bubbles: true }));
      n.change(sel, "");
      check(n.field(sel).value === want, `${sel} emptied: ${n.field(sel).value}`);
    }
    check(n.state().loras[0].strength_model === 0.8 && n.state().refmods[0].copies === 3, "and the old strength and copies stay");
  }
  {
    // ---- the LLM's text, while typing and after another workflow tab ----
    let n = await fresh(33, { mode: "ref", ref_images: [{ name: "a.png" }, { name: "b.png" }, { name: "c.png" }] }, { enhancer: true, midtab: "refs" });
    n.field('[data-llmown="0"]')?.click();
    n.change('[data-lf="model"]', "tiny.gguf"); n.change('[data-lf="mmproj"]', "vision.gguf");
    await wait(400);
    n.field("[data-describeall]").click();
    await wait(50);
    const note = (i) => n.field(`[data-note="${i}"]`);
    note(2).focus(); note(2).value = "red coat"; note(2).dispatchEvent(new Event("input", { bubbles: true })); note(2).setSelectionRange(3, 3);
    finishCaption({ text: "A man." });
    await wait(50);
    check(document.activeElement === note(2) && note(2).value === "red coat" && note(2).selectionStart === 3 && note(0).value === "A man.",
      "typing in a note goes on while Describe works");
    note(1).focus();
    finishCaption({ text: "A hat." });
    await wait(50);
    check(has(n, '[data-note="1"]') && note(1).value === "A hat.", "a note with only the cursor in it shows its description: " + note(1).value);
    check(note(2).value === "red coat" && !n.field('[data-describe="2"]').disabled, "a note written while it waited its turn is left alone");
    const rebuild = async () => {
      const saved = n.widget.getValue(), id = n.id;
      n.onRemoved(); n.root.remove();
      const m = new Node();
      m.id = id; nodes[nodes.indexOf(n)] = m;
      m.onNodeCreated(); m.widget.setValue(saved); m.onAdded();
      await wait(60);
      n = m;
    };
    note(0).value = ""; note(0).dispatchEvent(new Event("input", { bubbles: true }));
    n.field('[data-describe="0"]').click();
    await wait(50);
    await rebuild();
    finishCaption({ text: "Found again." });
    await wait(50);
    check(note(0).value === "Found again." && n.state().ref_images[0].note === "Found again.", "a description finished after a tab switch lands in the new panel");
    let finishWrite;
    answers("/enhance", () => new Promise((resolve) => { finishWrite = (text) => resolve({ ok: true, json: async () => ({ text, kind: "ref" }) }); }));
    n.field("[data-enhgo]").click();
    await wait(50);
    await rebuild();
    finishWrite("The written prompt");
    await wait(50);
    api.fetchApi = real;
    check(n.state().enhanced === "The written prompt" && n.state().enhanced_versions.length === 1 && n.state().use_enhanced
      && n.field("[data-enhta]").value === "The written prompt", "so does an enhanced prompt");
  }
  {
    // ---- what goes wrong is said ----
    const n = await fresh(34, { mode: "ref", ref_images: Array.from({ length: 9 }, (_, i) => ({ name: `${i}.png` })) }, { model: true, presets: true, loras: true, midtab: "refs" });
    const strip = () => n.field(".nx-strip-msg").textContent;
    const drop = async (...files) => {
      const dt = new DataTransfer();
      for (const [name, type] of files) dt.items.add(new File(["x"], name, { type }));
      n.field('[data-refdrop="ref_images"]').dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: dt }));
      await wait(40);
    };
    await drop(["IMG_1.HEIC", ""], ["ten.png", "image/png"]);
    check(strip().includes("IMG_1.HEIC") && strip().includes("ten.png") && strip().includes("up to 9"), "dropped files that aren't taken are named: " + strip());
    const loras = () => { const b = n.field("[data-lname],[data-ladd]"); return b && LISTS.loras.length; };
    const before = loras();
    answers("/models", async () => ({ ok: false, status: 500, json: async () => ({ error: "disk error" }) }));
    n.field("[data-refresh]").click();
    await wait(40);
    check(before === 3 && loras() === 3 && strip().includes("disk error"), "a failed Refresh lists says so and keeps the lists: " + strip());
    api.fetchApi = real;
    n.field("[data-refresh]").click();
    await wait(40);
    check(!strip().includes("disk error") && loras() === 3, "and the next good one takes the message away");
    answers("/presets/delete", async () => ({ ok: false, status: 500, json: async () => ({ error: "locked" }) }));
    n.field("[data-pdel]").click(); n.field("[data-pdel]").click();
    await wait(40);
    check(strip().includes("locked"), "a preset that can't be deleted says so");
    answers("/presets", async () => ({ ok: false, status: 500, json: async () => ({ error: "unreadable" }) }));
    const bad = await fresh(35, {}, { presets: true });
    api.fetchApi = real;
    check(bad.root.textContent.includes("unreadable") && !bad.root.textContent.includes("No presets yet"), "presets that can't be read aren't called missing");
  }
  {
    // ---- export, import and backups ----
    const n = await fresh(38, {}, { presets: true });
    const press = async (act) => { n.field(`[data-setup="${act}"]`).click(); await wait(60); };
    const says = () => n.field("[data-setmsg]")?.textContent || "", sum = () => n.field("[data-setsum]")?.textContent || "";
    const asked = () => calls.filter(([p]) => p.endsWith("/setup/import")).map(([, d]) => d);
    const NAME = `<img src=x onerror="window.failure='a name ran'">`;
    const sumUp = { new: 2, here: 1, different: [NAME], skipped: 4, full: 3, behind: { story: 1, settings: true }, left_out: 0, inside: { presets: 12, prompts: 3, story: 0, looks: 2, settings: true } };
    let fault = "", holdImport = null, done = {}, half = false;
    const setupReal = api.fetchApi;
    api.fetchApi = async (path, options = {}) => {
      if (half && path.endsWith("/prefs") && !options.method) return { ok: true, json: async () => ({ ...PREFS, font_px: 19, llm: PREFS.llm }) };
      if (!path.includes("/setup/")) return setupReal(path, options);
      const d = JSON.parse(options.body || "{}");
      calls.push([path, d]);
      const ok = (data) => ({ ok: true, json: async () => data });
      if (path.endsWith("/export")) return { ok: true, text: async () => '{"kind": "h3-nexus-setup"}', headers: new Headers({ "X-Nexus-Left-Out": "2" }) };
      if (path.endsWith("/backups")) return ok({ backups: [{ name: "before-20270131-175959.json", when: "2027-01-31 17:59:59", day: false }, { name: "day-20270131.json", when: "2027-01-31", day: true }] });
      if (fault) return { ok: false, status: 400, json: async () => ({ error: fault }) };
      if (!d.sure) return ok(sumUp);
      if (half) return { ok: false, status: 500, json: async () => ({ error: "Only part of it was saved" }) };
      if (holdImport) await holdImport;
      return ok({ ...sumUp, ...done, backup: "2027-01-31 18:00:00", prefs: { ...PREFS, look: "mint", llm: { ...PREFS.llm, model: "theirs.gguf" } } });
    };
    // Export waits for a key that is being saved, then downloads the file
    let down = null;
    const click = HTMLAnchorElement.prototype.click, makeURL = URL.createObjectURL;
    // The browser reads a file in real time, which this page's sped-up clock
    // does not wait for. So what is in one is taken from where it was made.
    const RealBlob = window.Blob, readFile = File.prototype.text;
    window.Blob = class extends RealBlob { constructor(parts, ...rest) { super(parts, ...rest); this.made = parts.join(""); } };
    let blob = null, given = "";
    File.prototype.text = async () => given;
    URL.createObjectURL = (b) => { blob = b; return makeURL.call(URL, b); };
    HTMLAnchorElement.prototype.click = function () { down = this.download; };
    slowKey = 200;
    setPrefs({ llm: { online: false, own_server: true, url: "http://box:8080" } });
    await wait(20);
    const own = await fresh(39, {}, { enhancer: true });
    own.change("[data-lkey]", "sk-new");
    await press("export");
    check(!down && says() === "Making the file...", "Export waits for the key: " + says());
    await wait(400);
    check(/^Nexus setup \d{4}-\d\d-\d\d\.json$/.test(down) && blob.made === '{"kind": "h3-nexus-setup"}', "Export downloads the file: " + down);
    check(says().includes("2 system prompt files can't be read and are not in it"), "and says what is not in it: " + says());
    slowKey = 0;
    HTMLAnchorElement.prototype.click = click; URL.createObjectURL = makeURL; window.Blob = RealBlob;
    // Import first shows what is inside
    const give = async (text) => {
      const dt = new DataTransfer();
      given = text;
      dt.items.add(new File([text], NAME, { type: "application/json" }));
      const box = n.field("[data-setfile]");
      box.files = dt.files;
      box.dispatchEvent(new Event("change", { bubbles: true }));
      await wait(60);
    };
    await give("the file");
    check(sum().includes("12 presets, 3 system prompts, 2 looks, settings") && sum().includes("New: 2. Already here: 1") && !asked().at(-1).sure, "what the file holds: " + sum());
    check(sum().includes("No room to add 3 looks") && sum().includes("Can't be used here: 1."), "looks without room are told apart: " + sum());
    const ONLY = "Only Replace mine brings what is different in: 1 Story prompt and settings.";
    check(sum().includes(ONLY), "what Add leaves alone: " + sum());
    check(sum().includes(NAME) && !n.field("[data-setsum] img") && !window.failure, "names from a file are text");
    await press("cancel");
    check(!sum() && !n.field('[data-setup="add"]') && asked().length === 1, "Cancel changes nothing");
    fault = "This is not a Nexus setup file, or it is damaged.";
    await give("rubbish");
    check(says() === fault && !n.field('[data-setup="add"]') && n.field("[data-setmsg]").classList.contains("err"), "a file that can't be used says so");
    fault = "";
    await give("the file");
    await press("add");
    check(asked().at(-1).mode === "add" && asked().at(-1).sure === true && asked().at(-1).text === "the file" && says().startsWith("Added: 2.")
      && says().includes("backup of 2027-01-31 18:00:00") && says().includes(ONLY), "Add to mine: " + says());
    for (const [what, all] of [[{ new: 0, skipped: 0, full: 0 }, false], [{ new: 0, skipped: 1, full: 1, behind: {} }, false], [{ new: 0, skipped: 0, full: 0, behind: {} }, true]]) {
      done = what;
      await give("the file");
      await press("add");
      check(says().includes("it is all here") === all && says().includes("Nothing was added.") === !all, "it is all here only when it is: " + says());
    }
    done = {};
    // Replace: a change of a moment ago is saved first, and the new settings show
    await give("the file");
    const told = [], off = onLlm((llm) => told.push(llm));
    setPrefs({ font_px: 16 });
    let go;
    holdImport = new Promise((resolve) => { go = resolve; });
    await press("replace");
    const order = calls.map(([p, d]) => p.endsWith("/prefs") && d.font_px === 16 ? "save" : p.endsWith("/setup/import") && d.sure ? "import" : "").filter(Boolean);
    check(order.slice(-2).join() === "save,import", "Replace waits for the settings being saved: " + order);
    check(n.field('[data-setup="add"]').disabled && n.field('[data-setup="export"]').disabled, "one at a time");
    go(); holdImport = null;
    await wait(60);
    check(says().includes("Reload any other open ComfyUI tab, and type your API keys under Enhancer."), "what to do after Replace: " + says());
    check(PREFS.look === "mint" && n.root.dataset.look === "mint" && PREFS.llm.model === "theirs.gguf" && told.at(-1)?.model === "theirs.gguf", "the new settings show, in Story nodes too");
    off();
    await wait(400);
    check(!calls.slice(calls.findLastIndex(([p, d]) => p.endsWith("/setup/import") && d.sure)).some(([p]) => p.endsWith("/prefs")), "and no old ones are saved over them");
    // a Replace that stops after the settings were written
    half = true;
    await give("the file");
    await press("replace");
    half = false;
    check(says() === "Only part of it was saved" && PREFS.font_px === 19, "a Replace that stops halfway shows the settings there are now: " + PREFS.font_px);
    setPrefs({ font_px_full: 12 });
    await wait(400);
    check(calls.filter(([p, d]) => p.endsWith("/prefs") && d.font_px_full).at(-1)[1].font_px === 19, "and the next change doesn't save the old ones over them");
    // a backup
    await press("restore");
    const pick = n.field("[data-setpick]");
    check([...pick.options].map((o) => o.textContent).join("|") === "Pick a backup...|2027-01-31 17:59:59, before a change|Start of 2027-01-31", "the backups are listed");
    pick.value = "day-20270131.json";
    pick.dispatchEvent(new Event("change", { bubbles: true }));
    await wait(60);
    check(asked().at(-1).backup === "day-20270131.json" && !asked().at(-1).sure && sum().includes("Missing here: 2") && n.field("[data-setpick]").value === "day-20270131.json", "a backup shows what it holds: " + sum());
    await press("missing");
    check(asked().at(-1).mode === "missing" && asked().at(-1).sure && says().startsWith("Added: 2.") && says().includes("Only Go back to this brings"), "Bring back what is missing: " + says());
    await press("restore");
    n.change("[data-setpick]", "day-20270131.json");
    await wait(60);
    await press("replace");
    check(asked().at(-1).mode === "replace" && asked().at(-1).backup === "day-20270131.json" && !says().includes("API keys"), "Go back to this: " + says());
    api.fetchApi = real; File.prototype.text = readFile;
  }
  {
    // ---- two nodes with the same plugin open ----
    delete SCHEMAS[G];
    const of = (n) => n.field(`[data-sec="plug_${G}"]`).parentElement.textContent;
    let send;
    answers(`/patch_schema?node=${G}`, () => new Promise((resolve) => { send = () => resolve({ ok: true, json: async () => schemas[G] }); }));
    const two = [];
    for (const id of [36, 37]) two.push(await fresh(id, { plugins: { [G]: { on: true, values: {} } } }, { [`plug_${G}`]: true }));
    check(two.every((n) => of(n).includes("Reading its settings")), "both wait for the settings");
    send();
    await wait(40);
    api.fetchApi = real;
    check(two.every((n) => !of(n).includes("Reading its settings") && of(n).includes("block mode")), "and both show them");
  }
  {
    // ---- an upscale that goes on with smaller tiles ----
    videos = { clips: 1, states: [{ clip: 1, state: "stale" }], videos: { clips: {} } };
    const n = await fresh(38);
    queue.length = 0;
    n.field("[data-upmain]").click();
    await wait(60);
    const [, id, graph] = queue.at(-1), ui = JSON.parse(graph[n.id].inputs.nexus_ui);
    check(ui.job.kind === "upscale", "the run is an upscale");
    emit("execution_start", { prompt_id: id });
    emit("h3mc-nexus/status", { stage: "started", io_id: ui.io_id, request_id: ui.job.request_id, prompt_id: id });
    const boxes = () => Object.fromEntries([...n.root.querySelectorAll(".nx-stagebox")].map((el) =>
      [el.querySelector("b").textContent, [el.classList[1], el.querySelector("span").textContent].join(": ")]));
    const stage = (text) => emit("h3mc.upscale", { node: n.id, stage: text });
    const step = (value) => emit("progress", { node: n.id, prompt_id: id, value, max: 4 });
    stage("upscaling 2x"); stage("refining"); step(1);
    check(boxes().Refine === "live: step 1 of 4" && boxes().Upscale.startsWith("done"), "the refine counts its steps: " + JSON.stringify(boxes()));
    stage("refining with smaller tiles, graphics memory ran out");
    check(boxes().Refine.includes("smaller tiles") && boxes().Upscale.startsWith("done"), "out of memory: the note is under Refine: " + JSON.stringify(boxes()));
    step(1);
    check(boxes().Refine === "live: step 1 of 4" && boxes().Upscale.startsWith("done"), "and the steps count on: " + JSON.stringify(boxes()));
    emit("execution_error", { prompt_id: id, node_id: String(n.id), exception_message: "x" });
  }
  {
    // ---- Check joins ----
    let made = [1], send;
    const row = (clip, more) => ({ clip, verdict: "Good", why: "The sound carries on.", match: 0.987, lag: null, volume: 0.01, background: 0.5, held: 22, drop: 17, ...more });
    const table = { chain: "x", clips: 3, warnings: ["Geiru drop is <i data-evil>on</i> for clip 2"], notes: [], rows: [row(2),
      row(3, { verdict: "Bad", why: "<img data-evil>", match: null, drop: null })] };
    picked = 1;
    const asked = [];
    api.fetchApi = async (path, options) => {
      const url = new URL(path, "https://example.invalid");
      if (url.pathname.endsWith("/nexus/chain")) return { ok: true, json: async () => ({ chain: url.searchParams.get("name"), clips: made }) };
      if (url.pathname.endsWith("/nexus/joins")) {
        asked.push(url.searchParams.get("chain"));
        return new Promise((resolve) => { send = (ok = true, d = table) => resolve({ ok, status: ok ? 200 : 404, json: async () => d }); });
      }
      return real(path, options);
    };
    const n = await fresh(39, { chain_folder: "Joined" });
    const button = () => n.field("[data-joins]"), box = () => n.field("[data-joinsbox]");
    const run = async () => { button().click(); send(); await wait(30); };
    check(button().disabled, "Check joins is off with one clip");
    made = [1, 2, 3];
    n.change("[data-c=chain_folder]", "Joined2");
    await wait(60);
    check(!button().disabled && !box(), "and on with more");
    button().click();
    check(button().disabled && /Checking/.test(button().textContent) && asked.join() === "Joined2", "it says that it is checking");
    send();
    await wait(30);
    const cells = [...box().querySelectorAll("[data-join='3'] td")].map((el) => el.textContent.trim());
    check(box().textContent.includes("sound only") && cells.join("|") === "2 to 3|Bad|-|0.01|0.50|22|not recorded|<img data-evil>", "the table: " + cells.join("|"));
    check(!n.field("[data-evil]") && box().textContent.includes("is <i data-evil>on</i> for clip 2"), "what the server says is text, never HTML");
    box().querySelector("[data-join='3'] button").click();
    check(n.state().clip_index === 3 && box(), "a click on a join picks its second clip and keeps the table");
    n.change("[data-c=chain_folder]", "Joined3");
    await wait(60);
    n.change("[data-c=chain_folder]", "Joined2");
    await wait(60);
    check(!box(), "another chain clears the table");
    // the other take of this clip is put to use
    n.change("[data-c=clip_index]", 1);
    await wait(60);
    await run();
    check(box(), "checked again");
    n.field('[data-take="2"]').click();
    await wait(60);
    n.field("[data-lowcard] .nv-b.primary").click();
    n.field("[data-lowcard] .nv-b.primary").click();     // clips after it: it asks first
    await wait(60);
    check(picked === 2 && !box(), "another take clears the table");
    // a clip finishes while the joins are read: that answer is out of date
    queue.length = 0;
    button().click();
    n.field("[data-cb=reroll]").click();
    await wait(60);
    const [, id, graph] = queue.at(-1), ui = JSON.parse(graph[n.id].inputs.nexus_ui);
    const status = (more) => emit("h3mc-nexus/status", { io_id: ui.io_id, request_id: ui.job.request_id, prompt_id: id, ...more });
    status({ stage: "started" });
    status({ stage: "clip", state: "done", result: { clip: 1, chain: "Joined2", take: 3, filename: "t.mp4", subfolder: "", type: "output", frames: 5, seconds: 1, fps: 24 } });
    emit("execution_success", { prompt_id: id });
    send();
    await wait(60);
    check(!box() && !button().disabled, "a new clip clears the table, and a late answer is not shown");
    button().click();
    send(false, {});
    await wait(30);
    check(n.root.textContent.includes("Could not check the joins: restart ComfyUI"), "an older server says to restart ComfyUI");
    await run();
    n.field("[data-joinsclose]").click();
    check(!box(), "Close closes it");
    await run();
    n.field("[data-cb=clear]").click();
    check(box(), "Clear latents asks first");
    n.field("[data-cb=clear]").click();
    await wait(30);
    check(n.field("[data-lowcard]").textContent.includes("Moving the clips"), "the player lets go of the take before its files are moved");
    await wait(220);
    check(!box(), "and then clears the table too");
    api.fetchApi = real;
  }
  for (const n of nodes) n.onRemoved();
}

// ComfyUI's page drops any request after 60 seconds unless told not to
for (const name of ["h3_chain_upscale", "h3_motion_context", "h3_nexus", "h3_nexus_viewer", "h3_story_panel"]) {
  const code = readFileSync(new URL(`../web/${name}.js`, import.meta.url), "utf8");
  for (const [i, line] of code.split("\n").entries())
    if (/api\.fetchApi\(/.test(line) && !/"\/queue"|\/history\//.test(line)
      && !code.split("\n").slice(i, i + 3).join(" ").includes("timeoutMs: null")) throw Error(`${name}.js:${i + 1}: this request stops after 60 seconds`);
}
const dir = mkdtempSync(join(tmpdir(), "nexus-dom-"));
try {
  const file = join(dir, "test.html");
  writeFileSync(file, `<!doctype html><body><pre id="result">Not finished</pre>
    <script>window.nexusApi = new EventTarget(); window.storyPanelUrl = "${storyPanel}";
    window.onerror = msg => window.failure = msg;
    window.onunhandledrejection = e => window.failure = e.reason.message;</script>
    <script type="module">
    const app = {registerExtension(ext){ this.extension = ext; }};
    const api = window.nexusApi;
    ${panel}
    (${test})(app, api).then(() => { document.getElementById("result").textContent = window.failure || "PASS"; },
      err => { document.getElementById("result").textContent = err.stack; });
    </script>`);
  const html = execFileSync(browser, ["--headless", "--disable-gpu", "--no-first-run",
    "--disable-background-networking", `--user-data-dir=${join(dir, "profile")}`,
    "--virtual-time-budget=40000", "--dump-dom", pathToFileURL(file).href],
    { encoding: "utf8", timeout: 90000, maxBuffer: 8 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"] });
  const result = /<pre id="result">([\s\S]*?)<\/pre>/.exec(html)?.[1];
  if (result !== "PASS") throw Error(result?.slice(0, 700) || "No browser result");
  console.log("All Nexus panel checks pass.");
} finally {
  rmSync(dir, {recursive: true, force: true, maxRetries: 4});
}
