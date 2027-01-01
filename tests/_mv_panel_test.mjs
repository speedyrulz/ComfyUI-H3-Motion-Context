// The H3 Music Video panel, in headless Chrome with a fake ComfyUI.
//
//   node tests/_mv_panel_test.mjs                     the checks
//   node tests/_mv_panel_test.mjs <chrome> <folder>   then a 1400x1000
//                                                     screenshot of each step
//
// The fake server answers like routes_mv.py: a project with revisions,
// 409 on a stale save, approval, a queue and the node's status events.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = join(dirname(fileURLToPath(import.meta.url)), "..", "web");
const browser = [process.argv[2], process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"]
  .find((p) => p && existsSync(p));
if (!browser) { console.log("SKIP: no Chrome or Edge found"); process.exit(0); }

const dataUrl = (code) => "data:text/javascript;base64," + Buffer.from(code).toString("base64");
const css = readFileSync(join(WEB, "h3_mv_css.js"), "utf8")
  .split("import.meta.url").join(JSON.stringify(pathToFileURL(join(WEB, "h3_mv_css.js")).href));
const panel = readFileSync(join(WEB, "h3_music_video.js"), "utf8")
  .replace(/import \{ app \} from "\.\.\/\.\.\/scripts\/app\.js";/, "const app = window.fakeApp;")
  .replace(/import \{ api \} from "\.\.\/\.\.\/scripts\/api\.js";/, "const api = window.fakeApi;")
  .split('"./h3_mv_css.js"').join(JSON.stringify(dataUrl(css)));

// ------------------------------------------------------------------ the page
function page() {
  return `<!doctype html><meta charset="utf-8"><title>mv</title>
<style>html,body{margin:0;background:#0b0c0f}#host{width:1400px;height:1000px;overflow:hidden}pre{color:#fff}</style>
<div id="host"></div><pre id="result">did not finish</pre>
<script>(${fakes.toString()})();</script>
<script type="module">
await import(${JSON.stringify(dataUrl(panel))});
await (${scenario.toString()})();
</script>`;
}

// ---- the fake ComfyUI, run in the page ----------------------------------
function fakes() {
  const clone = (v) => JSON.parse(JSON.stringify(v));
  window.errors = [];
  addEventListener("error", (e) => window.errors.push(String(e.message)));
  addEventListener("unhandledrejection", (e) => window.errors.push(String(e.reason?.stack || e.reason)));

  const picture = (hue) => "data:image/svg+xml," + encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200"><rect width="200" height="200" fill="hsl(${hue},45%,35%)"/>`
    + `<circle cx="100" cy="80" r="38" fill="hsl(${hue},40%,70%)"/><rect x="50" y="125" width="100" height="75" rx="30" fill="hsl(${hue},40%,60%)"/></svg>`);

  const FPS = 24;
  const lyric = ["City lights are calling me tonight", "I run until the morning comes",
    "Hold on to the neon sky with me", "We are never going home again", "City lights keep calling",
    "Hold me till the night is done"];
  const words = [], lines = [];
  const starts = [4, 9, 16, 21, 34, 41];
  lyric.forEach((text, i) => {
    const parts = text.split(" ");
    parts.forEach((w, k) => words.push({ w, start: starts[i] + k * 0.6, end: starts[i] + k * 0.6 + 0.5, score: 0.9 }));
    lines.push({ text, start: starts[i], end: starts[i] + parts.length * 0.6, singer: i === 4 ? "Ann" : "" });
  });
  const cuts = [0, 96, 216, 336, 384, 504, 648, 816, 984, 1128, 1248, 1440];
  const shots = cuts.slice(0, -1).map((start, i) => {
    const sings = [1, 2, 4, 5, 8, 9].includes(i);
    return { id: "s" + String(i + 1).padStart(2, "0"), start, end: cuts[i + 1], join: i === 2 || i === 5 ? "continue" : "cut",
      sings, show_singer: sings && i !== 9, singer: sings ? "Ann" : "", sound: "auto", section: "verse",
      setting: i % 2 ? "a rainy rooftop at night" : "a neon lit street", action: sings ? "she sings to the camera" : "traffic lights blur past",
      camera: i % 2 ? "slow push in" : "low tracking shot", prompt: "Shot " + (i + 1) + ": a neon city at night, 35mm film.",
      prompt_edited: false, seed: -1 };
  });
  const beats = Array.from({ length: 120 }, (_, i) => i * 0.5);
  const plan = {
    version: 1, id: "neon_nights-a1b2c3", name: "Neon Nights", revision: 3, approved: null,
    song: { name: "neon nights.wav", hash: "x", duration: 60, rate: 44100, samples: 2646000, start: 0, end: 1440 },
    stem: { name: "h3_music_video/abc_vocals.wav", source: "separated", samples: 2646000, rate: 44100 },
    analysis: { tempo: 120, beats, downbeats: beats.filter((_, i) => i % 4 === 0),
      sections: [{ start: 0, end: 8, label: "intro" }, { start: 8, end: 27, label: "verse" },
        { start: 27, end: 45, label: "chorus" }, { start: 45, end: 60, label: "outro" }],
      vocal: [[4, 27], [34, 45]] },
    lyrics: { language: "en", text: lyric.join("\n"), words, lines },
    cast: [{ name: "ann.png", role: "performer", who: "Ann", note: "red jacket, silver hair" },
      { name: "h3/rooftop.png", role: "scene", who: "rooftop", note: "wet concrete, neon signs" }],
    style: "a neon city at night in the rain, 35mm film, slow camera moves",
    settings: { source_type: "diffusion", model_file: "minimax_h3_fl2va.safetensors", clip_file: "umt5.safetensors",
      vae_file: "h3_video_vae.safetensors", vae_audio_file: "h3_audio_vae.safetensors", loras: [], patches: [],
      width: 864, height: 480, steps: 20, sampler_name: "res_multistep", scheduler: "simple", seed: 0,
      context_length: 22, geiru_drop: false, dense_after: 12, lr_refine: true, lr_start_noise: 63, lr_refine_steps: 4,
      min_frames: 124, max_frames: 192, pace: "medium", cutaways: true, use_llm: false },
    shots,
  };

  const S = window.server = {
    plan, made: {}, active: null, errors: [], last_error: null, failed: {}, running: null, movies: [], trouble: [],
    modelsReady: true, log: [], queued: [], appQueued: 0, listeners: {}, queue: { queue_running: [], queue_pending: [] },
    picture, clone,
    count(re) { return this.log.filter((r) => re.test(r.method + " " + r.path)).length; },
    emit(name, detail) { window.fakeApi.dispatchEvent(new CustomEvent(name, { detail })); },
    make(ids) {
      ids.forEach((id, i) => { this.made[id] = { chain: "MusicVideo/x/r_" + id, clip: 1, take: 1, sampled: 124, at_time: 1000 + i * 90 }; });
    },
    stale: {},
  };
  const models = () => [
    { id: "vocals", label: "Vocal separator (MelBand RoFormer)", licence: "MIT", size: 912887345, ready: S.modelsReady },
    { id: "lyrics", label: "Lyrics transcriber (HeartTranscriptor)", licence: "Apache-2.0", size: 3059916381, ready: S.modelsReady }];
  const layout = () => S.plan.shots.map((s, i) => ({ id: s.id, chain: "MusicVideo/x/r_" + s.id, clip: 1, kept: s.end - s.start,
    head: 8, sampled: s.end - s.start + 22, start: s.start, end: s.end, first: true, last_in_run: true, at: s.start - 8 }));
  const view = () => clone({
    plan: S.plan, fixed: Object.keys(S.made).length > 0, progress: { shots: S.made, last_error: S.last_error, failed: S.failed, running: S.running },
    status: Object.fromEntries(S.plan.shots.map((s) => [s.id, S.made[s.id] ? S.stale[s.id] || "done" : "missing"])),
    layout: layout(), problems: [{ shot: null, text: "There is no second performer picture." },
      { shot: "s10", text: "This shot sings but does not show the singer." }],
    cost: { shots: S.plan.shots.length, kept_frames: 1440, sampled_frames: 1682 },
    models: models(), movies: S.movies, active: S.active, trouble: S.trouble });

  function apply(body) {
    const p = S.plan;
    if (body.patch) {
      for (const [key, v] of Object.entries(body.patch)) {
        if (key === "settings") Object.assign(p.settings, v);
        else if (key === "lyrics") Object.assign(p.lyrics, v);
        else if (key === "stem") p.stem = { ...v, chosen: true, samples: 0, rate: 0 };
        else if (key === "song") Object.assign(p.song, v);
        else p[key] = v;
      }
    }
    if (body.op) {
      const op = body.op, i = p.shots.findIndex((s) => s.id === op.id), s = p.shots[i];
      if (op.op === "set") Object.assign(s, op.fields);
      else if (op.op === "split") { p.shots.splice(i + 1, 0, { ...s, id: s.id + "b", start: op.frame }); s.end = op.frame; }
      else if (op.op === "merge") { p.shots[i - 1].end = s.end; p.shots.splice(i, 1); }
      else if (op.op === "move") { s.start = op.start; p.shots[i - 1].end = op.start; }
    }
    p.revision += 1;
  }

  const target = new EventTarget();
  window.fakeApi = {
    addEventListener(name, fn) { (S.listeners[name] ||= new Set()).add(fn); target.addEventListener(name, fn); },
    removeEventListener(name, fn) { S.listeners[name]?.delete(fn); target.removeEventListener(name, fn); },
    dispatchEvent(e) { return target.dispatchEvent(e); },
    apiURL(path) {
      if (/ann\.png/.test(path)) return picture(340);
      if (/rooftop\.png/.test(path)) return picture(210);
      return "about:blank#" + path;
    },
    async fetchApi(url, options = {}) {
      const method = options.method || "GET";
      const path = url.replace("/h3_motion_context/", "");
      let body = null;
      if (typeof options.body === "string") body = JSON.parse(options.body);
      S.log.push({ method, path, body, endless: options.timeoutMs === null });
      const reply = (status, data) => ({ ok: status < 400, status, json: async () => clone(data) });
      await new Promise((r) => setTimeout(r, S.delay ?? 5));
      if (path === "music_video/projects") return reply(200, { projects: [{ id: S.plan.id, name: S.plan.name }] });
      if (path === "music_video/models") return reply(200, { models: models() });
      if (path.startsWith("music_video/gpus?")) return S.gpus ? reply(200, S.gpus) : reply(404, { error: "no such route" });
      if (path.startsWith("music_video/project?")) {
        return path.includes(S.plan.id) ? reply(200, view()) : reply(404, { error: "That music video project is gone." });
      }
      if (path === "music_video/create") return reply(200, view());
      if (path === "upload/image" || url === "/upload/image") return reply(200, { name: "new.png", subfolder: "" });
      if (/^music_video\/(save|edit|rebuild|downbeat|approve)$/.test(path)) {
        if (body.revision !== S.plan.revision) return reply(409, { error: "The project changed since you loaded it.", conflict: true });
        if (S.costs && !body.confirm) return reply(409, { error: `${S.costs} finished shots would have to be made again.`, needs_confirm: true, count: S.costs });
        if (path.endsWith("approve")) S.plan.approved = S.plan.revision;
        else { apply(body); if (S.plan.approved !== null) S.plan.approved = null; }
        return reply(200, view());
      }
      if (path === "music_video/drop") return S.dropFails ? reply(400, { error: "That shot is not being rendered any more." }) : reply(200, { asked: body.how });
      if (path === "music_video/delete") return reply(200, { deleted: body.id });
      if (path === "nexus/models") {
        return reply(200, { diffusion: ["minimax_h3_fl2va.safetensors", "minimax_h3_ref2va.safetensors"], gguf: [],
          clip: ["umt5.safetensors"], vae: ["h3_video_vae.safetensors", "h3_audio_vae.safetensors"],
          loras: ["h3_fast.safetensors"], upscale_models: ["4x-UltraSharp.pth"], smooth_models: ["rife49.pth"],
          spec: { cards: S.cards, samplers: ["res_multistep", "euler"], schedulers: ["simple", "beta"], hold: { windows: [5, 22, 39, 56] },
            memory: { classes: ["auto", "8", "16", "24", "32"] },
            upscale: { scales: ["1x", "1.5x", "2x", "3x", "4x", "Custom"], codecs: ["H.264", "H.265"], rates: ["24", "48"], speeds: ["slow", "medium"] },
            model_patches: [{ id: "sigma_shift", label: "Sigma Shift", required: true },
              { id: "sage", label: "Sage attention", default_enabled: true, note: "Faster attention." },
              { id: "sparse", label: "Sparse Attention", default_enabled: false, note: "Skips work.", exclusive_with: ["spark"] },
              { id: "spark", label: "Spark", default_enabled: false, note: "Another speed patch." },
              { id: "spectrum", label: "Spectrum", node: "Spec", default_enabled: false, note: "Predicts steps.", samplers: ["euler"] }] },
          installed: { Spec: !S.noSpectrum } });
      }
      if (path.startsWith("nexus/song?")) {
        const peaks = Array.from({ length: 700 }, (_, i) => {
          const t = i / 700 * 60, voice = (t > 4 && t < 27) || (t > 34 && t < 45) ? 0.35 : 0;
          return Math.min(1, 0.2 + voice + 0.3 * Math.abs(Math.sin(i * 0.7) * Math.sin(i * 0.13)) + (i % 8 === 0 ? 0.15 : 0));
        });
        return reply(200, { duration: 60, peaks, play: { filename: "song.wav", type: "input" } });
      }
      if (path.startsWith("nexus/takes?")) return reply(200, { picked: 1, takes: [{ take: 1, filename: "take.mp4", type: "output", subfolder: "x" }] });
      if (path === "nexus/prefs") return reply(200, { look: S.look || "obsidian" });
      if (url === "/queue" && method === "GET") return reply(200, S.queue);
      if (url === "/queue" || url === "/interrupt") return reply(200, {});
      return reply(404, { error: "no such route " + url });
    },
    async queuePrompt(number, payload) {
      S.queued.push(clone(payload));
      const id = "p" + S.queued.length;
      const entry = Object.values(payload.output)[0];
      const job = JSON.parse(entry.inputs.music_video_ui).job;
      S.active = { prompt_id: id, kind: job.kind, request_id: job.request_id, running: true };
      S.queue = { queue_running: [[0, id]], queue_pending: [] };
      return { prompt_id: id, node_errors: {} };
    },
  };

  const graph = { _nodes: [] };
  window.fakeApp = {
    graph, rootGraph: graph,
    registerExtension(ext) { this.extension = ext; },
    queuePrompt() { S.appQueued += 1; },
    async graphToPrompt() {
      const ours = graph._nodes.find((n) => n.comfyClass === "MiniMaxH3MusicVideo");
      return { workflow: { nodes: [] }, output: {
        3: { class_type: "MiniMaxH3MotionContextNexus", inputs: { nexus_ui: "{}" } },
        [ours.id]: { class_type: "MiniMaxH3MusicVideo", inputs: { music_video_ui: ours.widget.getValue() } },
        9: { class_type: "SaveImage", inputs: { images: ["3", 0] } } } };
    },
  };

  class FakeNode {
    constructor(id) {
      this.id = id; this.comfyClass = "MiniMaxH3MusicVideo"; this.mode = 0;
      // what the frontend makes for the STRING input
      this.widgets = [{ name: "music_video_ui", type: "text", value: "{}", options: {} }];
    }
    setSize(size) { this.size = size; }
    addDOMWidget(name, type, element, options) {
      this.widget = { name, type, element, ...options };
      this.widgets.push(this.widget);
      return this.widget;
    }
  }
  window.makeNode = async (id = 7, saved = null) => {
    await window.fakeApp.extension.beforeRegisterNodeDef(FakeNode, { name: "MiniMaxH3MusicVideo" });
    const node = new FakeNode(id);
    node.onNodeCreated();
    // a newer frontend puts the text widget back before the node is added
    node.widgets.unshift({ name: "music_video_ui", type: "text", value: "{}", options: {} });
    graph._nodes.push(node);
    document.querySelector("#host").replaceChildren(node.widget.element);
    node.onAdded();
    if (saved !== null) node.widget.setValue(saved);
    return node;
  };
  window.dropNode = (node) => {
    node.onRemoved();
    graph._nodes.splice(graph._nodes.indexOf(node), 1);
  };
}

// ---- what is checked, run in the page -----------------------------------
async function scenario() {
  const S = window.server, out = [];
  const scene = new URLSearchParams(location.search).get("scene") || location.hash.slice(1);
  const wait = (ms = 60) => new Promise((r) => setTimeout(r, ms));
  let root;
  const $ = (q) => root.querySelector(q);
  const $$ = (q) => [...root.querySelectorAll(q)];
  const text = () => root.innerText.replace(/\s+/g, " ");
  const check = (name, ok, extra) => out.push((ok ? "PASS " : "FAIL ") + name + (ok || extra === undefined ? "" : " :: " + JSON.stringify(extra).slice(0, 400)));
  const click = async (q) => {
    const el = typeof q === "string" ? $(q) : q;
    if (!el) { check("there is something to click: " + q, false, text().slice(0, 300)); return; }
    el.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, button: 0 }));
    el.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, button: 0 }));
    el.click();
    await wait();
  };
  const type = (q, value) => {
    const el = $(q);
    if (!el) { check("there is a field " + q, false, text().slice(0, 300)); return null; }
    el.focus();
    el.value = value;
    el.dispatchEvent(new Event("input", { bubbles: true }));
    return el;
  };
  const gets = () => S.count(/^GET music_video\/project\?/);
  const posts = (name) => S.log.filter((r) => r.method === "POST" && r.path === "music_video/" + name);
  const saved = (step, shot = "") => JSON.stringify({ version: 1, io_id: "panel-1", project: S.plan.id, job: null, ui: { step, shot } });
  const jobOf = (i) => JSON.parse(Object.values(S.queued[i].output)[0].inputs.music_video_ui).job;
  window.confirm = () => true;

  try {
    if (scene) return await show(scene);

    // ---- start: no project -------------------------------------------
    S.modelsReady = false;
    let node = await window.makeNode(7);
    root = node.widget.element;
    await wait(200);
    const mine = node.widgets.filter((w) => w.name === "music_video_ui");
    check("only the panel's widget is left", mine.length === 1 && mine[0].type === "div", node.widgets.map((w) => w.type));
    check("the node is made big", node.size?.[0] === 1400 && node.size?.[1] === 1000);
    check("with no project the next step is choosing a song", /Choose a song/.test($("[data-next]").innerText), text());
    check("each download shows name, size, licence and a button",
      /MelBand RoFormer/.test(text()) && /913 MB · licence MIT/.test(text()) && /3\.1 GB · licence Apache-2\.0/.test(text())
      && $$("[data-download]").length === 2, text());
    let before = S.log.length;
    await wait(9000);
    check("nothing is asked for while idle", S.log.length === before, S.log.slice(before));

    // ---- a download whose last event never came ------------------------
    await click('[data-download="lyrics"]');
    await wait(3600);
    check("a download goes on while ComfyUI has it", !$('[data-act="stop"]').hidden);
    S.queue = { queue_running: [], queue_pending: [] };
    await wait(3600);
    check("and ends when it is gone, without an event", $('[data-act="stop"]').hidden);
    S.active = null; S.queued.length = 0;

    // ---- a download is a job of this node -----------------------------
    await click('[data-download="vocals"]');
    check("Download queues only this node", S.queued.length === 1 && Object.keys(S.queued[0].output).join() === "7", Object.keys(S.queued[0]?.output || {}));
    check("with the model in the job", jobOf(0).kind === "download" && jobOf(0).model === "vocals", jobOf(0));
    S.modelsReady = true; S.active = null;
    S.emit("h3mc-mv/status", { io_id: JSON.parse(node.widget.getValue()).io_id, project: "", request_id: jobOf(0).request_id,
      prompt_id: "p1", kind: "download", stage: "download", state: "done", final: true });
    await wait(200);
    check("after the download the card says Ready", $$("[data-download]").length === 0 && /Ready/.test(text()), text());
    S.queued.length = 0;

    // ---- a project from the saved workflow ----------------------------
    S.plan.lyrics.text = "<img src=x onerror=window.XSS=1>\n" + S.plan.lyrics.text;
    S.plan.lyrics.lines[0].text = '<b id="xss">" onmouseover="window.XSS=2</b>';
    S.plan.cast[0].who = '"><img src=x onerror=window.XSS=3>';
    node.widget.setValue(saved("lyrics"));
    await wait(200);
    check("the project opens on the step that was saved", $('.step.on')?.dataset.step === "lyrics" && !!$("textarea.lyrics"), text());
    check("user text is shown as text, not run",
      !window.XSS && !root.querySelector("#xss") && $("textarea.lyrics").value.startsWith("<img") && text().includes('<b id="xss">'));
    await click('.step[data-step="cast"]');
    check("a cast name with quotes stays in its field", !window.XSS && $('[data-cast="who"]').value.startsWith('">'));
    before = S.log.length;
    await wait(7000);
    check("an open project is not polled", S.log.length === before, S.log.slice(before));
    S.plan.cast[0].who = "Ann";
    S.plan.lyrics.lines[0].text = "City lights are calling me tonight";
    S.plan.lyrics.text = S.plan.lyrics.text.split("\n").slice(1).join("\n");
    node.widget.setValue(JSON.stringify({ version: 1, io_id: "panel-1", project: "" }));
    node.widget.setValue(saved("shots"));
    await wait(200);

    // ---- edit a shot ----------------------------------------------------
    await click('tr[data-shot="s02"]');
    check("clicking a row selects the shot", $("tr.on")?.dataset.shot === "s02" && /Shot 2/.test($(".editor").innerText));
    let revision = S.plan.revision;
    type('[data-shotf="action"]', "she dances");
    check("typing says it is not saved yet", !$('[data-dirty="shot"]').hidden);
    await click('[data-act="shot-save"]');
    await wait(200);
    let edit = posts("edit").at(-1)?.body;
    check("Save sends the fields with the revision",
      edit && edit.revision === revision && edit.op.op === "set" && edit.op.id === "s02" && edit.op.fields.action === "she dances", edit);
    check("then nothing is unsaved", $('[data-dirty="shot"]').hidden && $('[data-shotf="action"]').value === "she dances");

    // ---- a stale save ----------------------------------------------------
    S.plan.revision += 1;                  // another tab changed it
    type('[data-shotf="setting"]', "the harbour at dawn");
    let asked = gets();
    await click('[data-act="shot-save"]');
    await wait(300);
    check("409: the panel reads the project again", gets() > asked);
    check("409: it says what happened and that typing is kept",
      /changed since you loaded it/.test($("[data-banner]").innerText) && /Nothing was overwritten/.test($("[data-banner]").innerText), $("[data-banner]").innerText);
    check("409: the typed text is still there", $('[data-shotf="setting"]').value === "the harbour at dawn", $('[data-shotf="setting"]').value);
    await click('[data-act="shot-save"]');
    await wait(300);
    check("409: saving again works", S.plan.shots[1].setting === "the harbour at dawn" && $("[data-banner]").hidden);

    // ---- a tick box saves at once, a drag moves a cut ---------------------
    await click('input[data-shotf="show_singer"]');
    await wait(200);
    check("a tick box saves at once", posts("edit").at(-1).body.op.fields.show_singer === false);
    const canvas = $("canvas[data-timeline]");
    const box = canvas.getBoundingClientRect(), y = box.top + 125;
    const x = (frame) => box.left + frame / 1440 * box.width;
    canvas.setPointerCapture = () => {};
    const count = posts("edit").length;
    canvas.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, button: 0, clientX: x(216), clientY: y }));
    canvas.dispatchEvent(new PointerEvent("pointermove", { bubbles: true, clientX: x(245), clientY: y }));
    canvas.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, clientX: x(245), clientY: y }));
    await wait(200);
    edit = posts("edit").at(-1).body.op;
    check("dragging a cut moves it onto a beat", posts("edit").length === count + 1 && edit.op === "move" && edit.id === "s03" && edit.start % 12 === 0 && edit.start > 216, edit);
    await click('tr[data-shot="s02"]');
    await click('[data-act="merge"]');
    await wait(200);
    check("Merge joins the shot onto the one before", S.plan.shots.length === 10 && posts("edit").at(-1).body.op.op === "merge");

    // ---- lyrics ------------------------------------------------------------
    await click('.step[data-step="lyrics"]');
    type("textarea.lyrics", "City lights\nAll night long");
    check("unsaved words are marked", !$('[data-dirty="lyrics"]').hidden);
    await click('.step[data-step="shots"]');
    await click('.step[data-step="lyrics"]');
    check("typed words survive changing steps", $("textarea.lyrics").value === "City lights\nAll night long");
    await click('[data-act="lyrics-save"]');
    await wait(200);
    check("Save lyrics sends the text and the language",
      JSON.stringify(posts("save").at(-1).body.patch) === JSON.stringify({ lyrics: { text: "City lights\nAll night long", language: "en" } }), posts("save").at(-1).body.patch);

    // ---- settings ------------------------------------------------------------
    await click('.step[data-step="settings"]');
    await wait(200);
    const steps = $('[data-set="steps"]');
    steps.value = "8";
    steps.dispatchEvent(new Event("change", { bubbles: true }));
    await wait(200);
    check("a setting saves only its own key", JSON.stringify(posts("save").at(-1).body.patch) === '{"settings":{"steps":8}}', posts("save").at(-1).body.patch);
    {
      const mode = () => $('[data-set="upscale_mode"]');
      check("Refine is the upscale mode to start with", mode()?.value === "Refine" && $('[data-set="start_noise"]') && !$('[data-set="reference_noise"]'));
      const pickMode = async (v) => { mode().value = v; mode().dispatchEvent(new Event("change", { bubbles: true })); await wait(200); };
      await pickMode("Reference");
      check("the upscale mode saves only its own key", JSON.stringify(posts("save").at(-1).body.patch) === '{"settings":{"upscale_mode":"Reference"}}', posts("save").at(-1).body.patch);
      check("Reference shows its own noise and steps", $('[data-set="reference_noise"]')?.value === "83.5" && $('[data-set="reference_steps"]')?.value === "4" && !$('[data-set="start_noise"]'));
      await pickMode("Refine");
      check("back to Refine shows Refine's noise", $('[data-set="start_noise"]')?.value === "63" && !$('[data-set="reference_noise"]'));
    }
    await click('[data-ptoggle="spark"]');
    await wait(200);
    await click('[data-ptoggle="sparse"]');
    await wait(200);
    const patches = posts("save").at(-1).body.patch.settings.patches;
    check("two patches that cannot run together are not both on", patches.sparse.enabled === true && patches.spark.enabled === false, patches);

    check("a switch that is off gives no warning", !/Spectrum (does nothing|is not installed)/.test(text()));
    await click('[data-ptoggle="spectrum"]');
    await wait(200);
    check("Spectrum on with a sampler it cannot help says so", /Spectrum does nothing with the res_multistep sampler\. Choose euler\./.test(text()));
    S.noSpectrum = true;
    await click('[data-act="refresh-lists"]');
    await wait(200);
    check("and so does one that is not installed", /Spectrum is not installed, so it is skipped\./.test(text()));

    // ---- a second graphics card ----------------------------------------------------
    const main = { id: "u0", name: "RTX 5060 Ti", gb: 15.9, main: true };
    const gpu2 = { id: 'u1"<x', name: "<img src=x>", gb: 15.9, main: false };
    const setCards = async (list) => { S.cards = list; await click('[data-act="refresh-lists"]'); await wait(200); };
    const enc = () => $('[data-set="text_encoder_gpu"]'), vae = () => $('[data-set="vae_gpu"]');
    const choose = async (el, value) => { el.value = value; el.dispatchEvent(new Event("change", { bubbles: true })); await wait(200); };
    await setCards([main]);
    check("one card: one line and no selects", !enc() && !vae() && /sees both graphics cards/.test(text()) && !/not found; the main card/.test(text()));
    await setCards([main, gpu2]);
    check("two cards: two selects, names escaped", enc() && vae() && enc().options.length === 2 && enc().value === ""
      && !enc().querySelector("img") && enc().options[0].textContent === "Main card (RTX 5060 Ti, 16 GB)"
      && enc().options[1].textContent === "<img src=x>, 16 GB" && enc().options[1].value === gpu2.id);
    await choose(enc(), gpu2.id);
    check("choosing a card saves only its key", JSON.stringify(posts("save").at(-1).body.patch) === JSON.stringify({ settings: { text_encoder_gpu: gpu2.id } })
      && enc().value === gpu2.id, posts("save").at(-1).body.patch);
    const clear = () => $('[data-set="clear_card"]');
    check("the clean-up between steps is on unless switched off", clear()?.checked === true);
    await click('[data-set="clear_card"]');
    await wait(200);
    check("switching it off saves only its key", JSON.stringify(posts("save").at(-1).body.patch) === '{"settings":{"clear_card":false}}' && clear().checked === false, posts("save").at(-1).body.patch);
    await setCards([main, { id: "other-abcd", name: "RTX 5060 Ti", gb: 15.9, main: false }]);
    check("a card that is gone stays chosen and says so", enc().value === gpu2.id && enc().selectedOptions[0].textContent === "Saved card (not found)"
      && /Text encoder on: not found; the main card is used\./.test(text()) && !/VAEs on: not found/.test(text()));
    check("two cards of one name are told apart", vae().options[0].textContent.includes("(…") && vae().options[1].textContent.endsWith("(…abcd)"));
    await setCards([main]);
    check("also said with one card", !enc() && /Text encoder on: not found/.test(text()));
    await setCards([main, gpu2]);
    await choose(enc(), "");
    await setCards(undefined);

    // ---- another GPU's own models ----------------------------------------------------
    {
      const again = async () => { await click('.step[data-step="song"]'); await click('.step[data-step="settings"]'); await wait(200); };
      const own = (id, key) => $$("[data-own]").find((el) => el.dataset.worker === id && el.dataset.own === key);
      const hint = /Use another quant of the same model\. A different finetune would make shots look different\./;
      const setGpus = async (...workers) => {
        S.gpus = { installed: true, master: true, gpus: [{ id: "master", name: "This PC", type: "master", state: "ready", why: "" }, ...workers] };
        await again();
      };
      const project = S.plan.settings.model_file;
      await again();
      check("a server without the GPU list: no models for other GPUs", !$("[data-own]") && !hint.test(text()));
      await setGpus({ id: "problem-0", name: "Broken", type: "", state: "out", why: "has no address" });
      check("nor without a worker", !$("[data-own]") && !hint.test(text()) && !/Broken/.test(text()));
      const odd = 'w"<b>1', q4 = 'sub/<img src=x onerror=window.XSS=7>"q4.gguf';
      const card4060 = { id: odd, name: "<img src=x onerror=window.XSS=8>4060", type: "local", state: "ready", why: "",
        models: [project, q4], clips: ["te_q4.gguf"] };
      const away = { id: "w9", name: "Attic", type: "remote", state: "offline", why: "it does not answer", models: [], clips: [] };
      const gone = { "not-listed": { clip_file: "x.safetensors" } };
      S.plan.settings.gpu_models = gone;
      await choose($('[data-set="steps"]'), "9");      // any save brings the plan back
      await choose($('[data-set="steps"]'), "8");
      await setGpus(card4060, away);
      const mo = () => own(odd, "model_file"), te = () => own(odd, "clip_file");
      check("each worker has a video model and a text encoder, first the project's", $$("[data-gpumodels]").length === 1 && mo().value === "" && te().value === ""
        && mo().options[0].textContent === `Same as this PC (${project.split("/").pop()})` && mo().options.length === 3 && te().options.length === 2, mo()?.outerHTML);
      check("with one line about what to pick", text().match(new RegExp(hint, "g")).length === 1);
      check("its name and files are text, not HTML", !window.XSS && !$("[data-gpumodels] img") && /<img src=x onerror=window\.XSS=8>4060/.test(text())
        && mo().options[2].value === q4 && mo().options[2].textContent === q4);
      check("one that is offline with nothing saved is not there, nor one that is not in the list", !/Attic|not-listed/.test(text()));
      const saved = () => posts("save").at(-1).body.patch;
      const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
      await choose(mo(), q4);
      check("a choice saves only that setting, and keeps the other workers'", same(saved(), { settings: { gpu_models: { ...gone, [odd]: { model_file: q4 } } } })
        && mo().value === q4, saved());
      await choose(te(), "te_q4.gguf");
      check("the second one is added to the first", same(saved().settings.gpu_models[odd], { model_file: q4, clip_file: "te_q4.gguf" }), saved());
      await setGpus({ ...card4060, models: [project] }, away);
      check("a file that is not there any more stays chosen and says so", mo().value === q4 && mo().selectedOptions[0].textContent === `${q4} (not found)`
        && te().selectedOptions[0].textContent === "te_q4.gguf" && !window.XSS, mo().selectedOptions[0].textContent);
      await setGpus({ ...card4060, state: "offline", why: "it does not answer", models: [], clips: [] }, away);
      check("one that is offline with something saved is there, and nobody claims the file is gone", mo()?.value === q4 && !/not found/.test(mo().textContent)
        && $$("[data-gpumodels]").length === 1);
      await choose(mo(), "");
      await choose(te(), "");
      check("Same as this PC takes the entry out again", same(saved(), { settings: { gpu_models: gone } }) && !mo(), saved());
      delete S.plan.settings.gpu_models;
      S.gpus = undefined;
    }

    window.fakeApp.graph._nodes.push({ id: 3, comfyClass: "MiniMaxH3MotionContextNexus", widgets: [{ name: "nexus_ui",
      value: JSON.stringify({ version: 1, io_id: "n", job: null, execState: { steps: 12, model_file: "minimax_h3_ref2va.safetensors",
        user_prompt: "not ours", frames: 124 } }) }] });
    await click('.step[data-step="shots"]');
    await click('.step[data-step="settings"]');
    await click('[data-act="copy-nexus"]');
    await wait(200);
    check("Copy from Nexus takes only the settings the project has",
      JSON.stringify(posts("save").at(-1).body.patch) === '{"settings":{"source_type":"diffusion","steps":12,"model_file":"minimax_h3_ref2va.safetensors"}}'
      || (posts("save").at(-1).body.patch.settings.steps === 12 && !("user_prompt" in posts("save").at(-1).body.patch.settings)
          && !("frames" in posts("save").at(-1).body.patch.settings)), posts("save").at(-1).body.patch);
    window.fakeApp.graph._nodes.pop();

    // ---- a change that costs finished shots ----------------------------------------
    await click('.step[data-step="song"]');
    let asks = [], answer = false;
    window.confirm = (words) => { asks.push(words); return answer; };
    S.costs = 3;
    const setEnd = async (value) => {
      const field = type('[data-song="end"]', value);
      field.dispatchEvent(new Event("change", { bubbles: true }));
      field.blur();
      await wait(200);
    };
    const endWas = S.plan.song.end, shownEnd = $('[data-song="end"]').value;
    let sent = posts("save").length;
    await setEnd("0:30");
    check("a change that costs finished shots asks first, with their number", asks.length === 1 && /^3 finished shots would have to be made again\./.test(asks[0]), asks);
    check("No changes nothing and shows the old time again", posts("save").length === sent + 1 && S.plan.song.end === endWas
      && $('[data-song="end"]').value === shownEnd && /Nothing was changed/.test($("[data-banner]").innerText), [$('[data-song="end"]').value, $("[data-banner]").innerText]);
    answer = true;
    await setEnd("0:30");
    check("Yes sends the same change again, confirmed", asks.length === 2 && S.plan.song.end === 720 && posts("save").at(-1).body.confirm === true
      && JSON.stringify(posts("save").at(-1).body.patch) === JSON.stringify(posts("save").at(-2).body.patch), posts("save").slice(-2).map((r) => r.body));
    S.costs = 0;
    await setEnd(shownEnd);
    check("a change that costs nothing does not ask", asks.length === 2 && S.plan.song.end === endWas && !("confirm" in posts("save").at(-1).body), S.plan.song.end);
    window.confirm = () => true;

    // ---- an emptied prompt ----------------------------------------------------------
    await click('.step[data-step="shots"]');
    await click('tr[data-shot="s01"]');
    type('[data-shotf="prompt"]', "");
    await click('[data-act="shot-save"]');
    await wait(200);
    check("an emptied prompt is not marked as your own", JSON.stringify(posts("edit").at(-1).body.op.fields) === '{"prompt":""}', posts("edit").at(-1).body.op);

    // ---- approve -----------------------------------------------------------------
    await click('.step[data-step="approve"]');
    const tiles = $(".tiles").innerText.replace(/\s+/g, " ");
    check("Approve shows shots, seconds kept and rendered, and no estimate yet",
      /10 shots/i.test(tiles) && /1:00\.0/.test(tiles) && /1:10\.1/.test(tiles) && /after the first shot/i.test(tiles), tiles);
    check("problems without a shot have no shot button", /no second performer/.test(text()) && !/Shot \?/.test(text()));
    revision = S.plan.revision;
    await click('[data-act="approve"]');
    await wait(200);
    check("Approve posts the revision", posts("approve").at(-1)?.body.revision === revision && S.plan.approved === revision);
    check("the next step is rendering", /Render the song/.test($("[data-next]").innerText), $("[data-next]").innerText);

    // ---- render ---------------------------------------------------------------------
    await click('.step[data-step="render"]');
    await click('.view [data-act="render-all"]');
    await wait(200);
    check("Render queues ONLY this node", S.queued.length === 1 && Object.keys(S.queued[0].output).join() === "7" && S.appQueued === 0,
      { keys: Object.keys(S.queued[0]?.output || {}), app: S.appQueued });
    check("the job travels in that prompt", jobOf(0).kind === "render" && jobOf(0).shots === "all" && jobOf(0).revision === revision
      && jobOf(0).project === S.plan.id && jobOf(0).request_id, jobOf(0));
    check("the saved workflow never holds the job", JSON.parse(node.widget.getValue()).job === null);
    const io = JSON.parse(node.widget.getValue()).io_id;
    const event = (extra) => S.emit("h3mc-mv/status", { io_id: io, project: S.plan.id, request_id: jobOf(0).request_id,
      prompt_id: "p1", kind: "render", stage: "render", state: "live", ...extra });
    S.running = { prompt_id: "p1", shot: "s01", n: 1, of: 10 };
    event({ shot: "s01", n: 1, of: 10 });
    await wait(100);
    check("progress says which shot", /Shot 1 of 10/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    check("a Stop button shows", !$('[data-act="stop"]').hidden);
    await click('.step[data-step="settings"]');
    window.fakeApp.graph._nodes.push({ comfyClass: "MiniMaxH3MotionContextNexus", widgets: [{ name: "nexus_ui", value: JSON.stringify({ execState: { width: 1280, geiru_drop: true, steps: 14 } }) }] });
    check("the size is fixed while the first shot is being made", !Object.keys(S.made).length
      && ["width", "height", "context_length", "geiru_drop"].every((k) => $(`[data-set="${k}"]`).disabled) && !$('[data-set="steps"]').disabled
      && /cannot change while shots are being made/.test(text()));
    await click('.step[data-step="song"]');
    await click('.step[data-step="settings"]');
    await click('[data-act="copy-nexus"]');
    await wait(150);
    check("Copy from Nexus leaves the fixed size out then", posts("save").at(-1).body.patch.settings?.steps === 14
      && !("width" in posts("save").at(-1).body.patch.settings) && !("geiru_drop" in posts("save").at(-1).body.patch.settings), posts("save").at(-1).body.patch);
    window.fakeApp.graph._nodes.pop();
    S.plan.approved = S.plan.revision;
    await click('.step[data-step="render"]');
    check("other jobs are greyed out while one runs", $$('[data-redo]').every((b) => b.disabled) && $('[data-act="upscale"]').disabled);
    asked = gets();
    await wait(7000);
    check("while a job runs the project is read every few seconds", gets() - asked >= 2, gets() - asked);
    S.make(["s01"]);
    S.running = { prompt_id: "p1", shot: "s02", n: 2, of: 10 };
    event({ shot: "s02", n: 2, of: 10 });
    await wait(100);
    check("a second run cannot be started", S.queued.length === 1);
    await click('.step[data-step="approve"]');
    check("after one shot there is an estimate", /to render the \d+ shots left/i.test($(".tiles").innerText.replace(/\s+/g, " ")), $(".tiles").innerText);

    // ---- reload in the middle of a render ------------------------------------------------
    // ---- the live preview, and giving the shot up ----
    const liveOn = () => !$("[data-live]").hidden;
    const tag = "h3mv-" + jobOf(0).request_id + "-3";
    const jpeg = btoa("not really a picture");
    await click('.step[data-step="render"]');
    check("a server that names no attempt gets no live strip", !liveOn());
    const second = S.plan.shots[1].id;
    S.running = { prompt_id: "p1", shot: second, n: 2, of: 10, attempt: 3, preview: true };
    event({ stage: "sample", shot: second, n: 2, of: 10, attempt: 3, preview: true });
    await wait(100);
    check("the shot being made shows on the Render step", liveOn() && /Shot 2 is being rendered/.test($("[data-live]").innerText)
      && /after the first step/.test($("[data-livewait]").innerText), $("[data-live]").innerText);
    S.emit("kj_preview_override", { node_id: tag, step: 0, total: 8, image: jpeg, mime: "image/jpeg" });
    check("the noise before step 1 is not shown", $("[data-liveimg]").hidden && !$("[data-livewait]").hidden);
    S.emit("kj_preview_override", { node_id: "7", step: 5, total: 8, image: jpeg, mime: "image/jpeg" });
    check("another node's preview is not ours", $("[data-liveimg]").hidden);
    S.emit("kj_preview_override", { node_id: tag, step: 2, total: 8, image: jpeg, mime: "image/webp" });
    check("a step's picture and number are shown", !$("[data-liveimg]").hidden && /^blob:/.test($("[data-liveimg]").src)
      && /Step 2 of 8/.test($("[data-livestep]").innerText) && $("[data-livewait]").hidden, $("[data-livestep]").innerText);
    S.emit("kj_preview_override", { node_id: tag, step: 3, total: 8, image: jpeg, mime: "video/mp4" });
    const film = $("[data-livevideo]");
    check("a film plays in the player", !film.hidden && /^blob:/.test(film.src) && $("[data-liveimg]").hidden);
    await click('.step[data-step="shots"]');
    check("it stays on the shot list, the same player", liveOn() && $("[data-livevideo]") === film);
    await click('.step[data-step="lyrics"]');
    check("and is away on the other steps", !liveOn());
    await click('.step[data-step="render"]');
    await click('[data-act="live-again"]');
    await wait(50);
    const drops = () => S.log.filter((r) => r.path === "music_video/drop");
    check("Try a new seed names the shot and the try", drops().length === 1 && drops()[0].body.how === "again"
      && drops()[0].body.shot === second && drops()[0].body.attempt === 3 && drops()[0].body.id === S.plan.id, drops());
    check("both buttons wait then", $('[data-act="live-again"]').disabled && $('[data-act="live-skip"]').disabled
      && /Starting over/.test($("[data-liveask]").innerText));
    event({ stage: "shot", state: "dropped", shot: second, n: 2, of: 10, attempt: 3, preview: true });
    S.running.attempt = 4;
    event({ stage: "render", shot: second, n: 2, of: 10, attempt: 4, preview: true });
    await wait(100);
    check("the next try starts empty", film.hidden && !film.getAttribute("src") && !$('[data-act="live-skip"]').disabled
      && !/Step 3/.test($("[data-livestep]").innerText));
    S.emit("kj_preview_override", { node_id: tag, step: 8, total: 8, image: jpeg, mime: "image/jpeg" });
    check("a late picture of the try before is not shown", $("[data-liveimg]").hidden && !/Step 8/.test($("[data-livestep]").innerText));
    S.dropFails = true;
    await click('[data-act="live-skip"]');
    await wait(100);
    check("a refused Skip says why and can be pressed again", /not being rendered/.test($("[data-banner]").innerText)
      && !$('[data-act="live-skip"]').disabled, $("[data-banner]").innerText);
    event({ stage: "render", shot: second, n: 2, of: 10, attempt: 5, preview: false });
    check("without KJNodes it says what to install", /Install the KJNodes/.test($("[data-livewait]").innerText));
    S.running = { prompt_id: "p1", shot: "s02", n: 2, of: 10 };

    const kept = node.widget.getValue();
    window.dropNode(node);
    check("removing the node takes its listeners away", Object.values(S.listeners).every((set) => set.size === 0),
      Object.fromEntries(Object.entries(S.listeners).map(([k, v]) => [k, v.size])));
    before = S.log.length;
    await wait(8000);
    check("a removed node asks for nothing", S.log.length === before, S.log.slice(before));
    node = await window.makeNode(7, kept);
    root = node.widget.element;
    await wait(300);
    check("a running job is not said to be waiting", !/waiting its turn/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    check("after a reload the running job is shown again", !$('[data-act="stop"]').hidden && /Shot 2 of 10/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    asked = gets();
    await wait(7000);
    check("and it is followed again", gets() - asked >= 2);

    // ---- stop --------------------------------------------------------------------------
    await click('[data-act="stop"]');
    await wait(200);
    const stop = S.log.filter((r) => r.path === "/interrupt").at(-1);
    check("Stop interrupts this run only", stop?.body.prompt_id === "p1", stop);
    S.active = null; S.running = null;
    S.emit("execution_interrupted", { prompt_id: "p1" });
    await wait(200);
    check("after Stop it says so", /Stopped/.test($("[data-banner]").innerText) && $('[data-act="stop"]').hidden, $("[data-banner]").innerText);
    asked = gets();
    await wait(8000);
    check("and polling stops", gets() === asked, gets() - asked);

    // ---- a job that ends while we were not listening -------------------------------------
    await click('.step[data-step="render"]');
    await click('.view [data-act="render-all"]');
    await wait(200);
    S.active = null;                       // it ran and ended, no event arrived
    await wait(3500);
    check("a job ComfyUI no longer has is dropped", $('[data-act="stop"]').hidden);
    asked = gets();
    await wait(8000);
    check("and polling stops then too", gets() === asked);

    // ---- Stop when it has just ended: nobody else's run is interrupted
    await click('.view [data-act="render-all"]');
    await wait(200);
    S.queue = { queue_running: [], queue_pending: [] }; S.active = null;
    const interrupts = S.count(/\/interrupt/);
    await click('[data-act="stop"]');
    await wait(200);
    check("Stop on an ended job interrupts nothing", S.count(/\/interrupt/) === interrupts && /already ended/.test($("[data-banner]").innerText), $("[data-banner]").innerText);

    // ---- an error -------------------------------------------------------------------------
    await click('.view [data-act="render-all"]');
    await wait(200);
    S.active = null; S.last_error = { shot: "s03", text: "out of memory <x>" };
    S.emit("h3mc-mv/status", { io_id: io, project: S.plan.id, request_id: jobOf(3).request_id, prompt_id: "p4",
      kind: "render", stage: "render", state: "error", error: "out of memory <x>", final: true });
    await wait(300);
    check("a failed render says why, on the page it matters",
      /did not finish: out of memory <x>/.test($("[data-banner]").innerText) && /Shot 2 stopped the last run: out of memory <x>/.test(text()), text());
    S.failed = { s03: { kind: "render", text: "out of memory <x>" } };
    S.emit("reconnected", {});
    await wait(300);
    check("also when the shot has its own mark", /Shot 2 stopped the last run: out of memory <x>/.test(text()), text());
    S.last_error.text = S.failed.s03.text = "[Errno 28] No space left on device";
    S.emit("reconnected", {});
    await wait(300);
    check("after a full disk the page still says that the job stopped, and why",
      /Shot 2 stopped the last run: \[Errno 28\] No space left on device/.test(text()), text());
    S.last_error = null; S.failed = {};

    // ---- the last event comes while ComfyUI still has the run --------------------------------
    await click('.view [data-act="render-all"]');
    await wait(200);
    S.emit("h3mc-mv/status", { io_id: io, project: S.plan.id, request_id: jobOf(4).request_id, prompt_id: "p5",
      kind: "render", stage: "render", state: "done", final: true, result: { made: ["s01"], notes: ["Mind the gap."] } });
    await wait(200);
    check("a finished run is not picked up again", !!S.active && $('[data-act="stop"]').hidden);
    S.emit("execution_success", { prompt_id: "p5" });
    await wait(100);
    check("and its notes stay", /Mind the gap/.test($("[data-banner]").innerText), $("[data-banner]").innerText);
    S.active = null;

    // ---- an error that says nothing ----------------------------------------------------------
    S.queued.length = 0;
    await click('.view [data-act="render-all"]');
    await wait(200);
    S.active = null;
    S.emit("h3mc-mv/status", { io_id: io, project: S.plan.id, request_id: jobOf(0).request_id, prompt_id: "p6",
      kind: "render", stage: "render", state: "error", error: "", final: true });
    await wait(200);
    check("an error without words is not a success", /did not finish/.test($("[data-banner]").innerText)
      && !$("[data-banner]").classList.contains("info"), $("[data-banner]").innerText);

    // ---- some shots failed, the others are made -------------------------------------------
    const nasty = '<img src=x onerror=window.XSS=3>" onmouseover="window.XSS=4';
    S.queued.length = 0;
    await click('.view [data-act="render-all"]');
    await wait(200);
    const some = { io_id: io, project: S.plan.id, request_id: jobOf(0).request_id, prompt_id: "p1", kind: "render" };
    asked = gets();
    S.failed = { s03: { kind: "render", text: nasty }, s01: { kind: "upscale", text: "no room" } };
    S.emit("h3mc-mv/status", { ...some, stage: "shot", state: "failed", shot: "s03", error: nasty, note: "Shot 2", n: 1, of: 3, done: 0, gpus: 1, running: [] });
    await wait(300);
    const marks = () => $$(".rshot .chip").filter((c) => c.textContent === "Failed");
    check("a shot that failed is marked at once, with the reason", gets() === asked + 1 && marks().length === 2
      && marks()[1].title === "The render failed: " + nasty && !window.XSS, [gets() - asked, marks().map((c) => c.title)]);
    check("so is a finished shot whose upscale failed, beside its own mark", marks()[0]?.title === "The upscale failed: no room"
      && /Done|Look changed/.test(marks()[0].parentElement.innerText), marks()[0]?.parentElement.innerText);
    S.active = null;
    S.emit("h3mc-mv/status", { ...some, stage: "render", state: "done", final: true, result: { made: ["s04"], of: 3,
      failed: [{ shot: "s03", text: nasty }], after: ["s05"], notes: ["Shot 2 failed: " + nasty] } });
    await wait(300);
    const said = $("[data-banner]");
    check("the end says how many failed and how many are done, as an error", !said.classList.contains("info") && !window.XSS
      && said.innerText.includes("Rendering finished, but 1 shot failed. 1 of 3 done.") && said.innerText.includes("Shot 2 failed: " + nasty), said.innerText);
    check("the marks stay until the shots are made", marks().length === 2);
    S.failed.s01.kind = "render";
    S.emit("reconnected", {});
    await wait(300);
    check("a finished shot whose change was put back has no mark of a failed render", marks().length === 1
      && /Done/.test($(".rshot").innerText), $(".rshot").innerText);
    S.failed = {};
    S.emit("reconnected", {});
    await wait(300);
    check("and go then", !marks().length);

    // ---- a new take of a finished shot ----------------------------------------------------
    S.queued.length = 0;
    const seed = S.plan.shots[0].seed;
    await click('[data-redo="s01"]');
    await wait(300);
    check("Redo gives a finished shot a new seed", S.plan.shots[0].seed !== seed && S.plan.shots[0].seed > 0);
    check("the list stays approved", S.plan.approved === S.plan.revision);
    check("and only that shot is queued", jobOf(0).shots.join() === "s01" && jobOf(0).revision === S.plan.revision, jobOf(0));
    S.active = null;
    S.emit("execution_success", { prompt_id: "p1" });
    await wait(300);

    // ---- the movie ----------------------------------------------------------------------------
    S.make(S.plan.shots.map((s) => s.id));
    S.queued.length = 0;
    await click('.step[data-step="movie"]');
    S.emit("reconnected", {});
    await wait(300);
    await click('.view [data-act="movie"]');
    await wait(200);
    check("Make the movie queues a movie job", jobOf(0)?.kind === "movie" && jobOf(0).upscaled === false, jobOf(0));
    S.active = null;
    S.movies = [{ filename: "neon_00001.mp4", subfolder: "Nexus/MusicVideo/x/movie", type: "output", upscaled: false, made: 1 }];
    S.emit("h3mc-mv/status", { io_id: JSON.parse(node.widget.getValue()).io_id, project: S.plan.id, request_id: jobOf(0).request_id,
      prompt_id: "p1", kind: "movie", stage: "movie", state: "done", final: true, result: { warnings: [] } });
    await wait(300);
    check("the movie is there to watch", $$(".view video").length === 1 && /neon_00001\.mp4/.test(text()), text());

    // ---- a job of another project -------------------------------------------------------------
    S.emit("h3mc-mv/status", { io_id: JSON.parse(node.widget.getValue()).io_id, project: "other-000000", request_id: "r-other",
      prompt_id: "p77", kind: "render", stage: "render", state: "live", shot: "x", n: 1, of: 3 });
    await wait(100);
    check("a job of another project does not show here", $('[data-act="stop"]').hidden);

    // ---- what is typed or lost before a render -------------------------------------------------
    delete S.made.s05;
    S.plan.approved = null;
    S.emit("reconnected", {});
    await wait(300);
    await click('.step[data-step="shots"]');
    await click('tr[data-shot="s05"]');
    type('[data-shotf="prompt"]', "typed, not saved");
    await click('.step[data-step="approve"]');
    await click('.view [data-act="approve"]');
    await wait(300);
    check("Approve saves what was still being typed first", S.plan.shots.find((x) => x.id === "s05").prompt === "typed, not saved"
      && S.plan.approved === S.plan.revision);
    S.queued.length = 0;
    await click('.step[data-step="shots"]');
    await click('tr[data-shot="s05"]');
    type('[data-shotf="prompt"]', "typed after approving");
    await click('.step[data-step="render"]');
    await click('.view [data-act="render-all"]');
    await wait(300);
    check("Render never leaves out typed changes: they are saved and approved again first", !S.queued.length
      && S.plan.shots.find((x) => x.id === "s05").prompt === "typed after approving" && /approve it again/.test($("[data-banner]").innerText), $("[data-banner]").innerText);
    await click('.step[data-step="approve"]');
    await click('.view [data-act="approve"]');
    await wait(300);
    await click('.step[data-step="settings"]');
    S.plan.revision += 1;                // another window saved in between
    S.plan.approved = S.plan.revision;
    const late = $('[data-set="steps"]');
    S.delay = 400;                       // slow enough to press Render meanwhile
    late.value = "6";
    late.dispatchEvent(new Event("change", { bubbles: true }));
    await click('.step[data-step="render"]');
    await click('.view [data-act="upscale"]');
    await wait(1200);
    S.delay = 5;
    check("a change that was not saved stops the job", !S.queued.length && /Not started/.test($("[data-banner]").innerText), $("[data-banner]").innerText);
    await click('.view [data-act="upscale"]');
    await wait(300);
    check("and only that once", S.queued.length === 1, S.queued.length);
    S.active = null;
    S.emit("h3mc-mv/status", { io_id: JSON.parse(node.widget.getValue()).io_id, project: S.plan.id, request_id: jobOf(0).request_id,
      prompt_id: "p1", kind: "upscale", stage: "upscale", state: "done", final: true, result: {} });
    await wait(300);

    // ---- several GPUs --------------------------------------------------------------------------
    const gpuGets = () => S.count(/^GET music_video\/gpus\?/);
    const reopen = async () => { await click('.step[data-step="song"]'); await click('.step[data-step="render"]'); await wait(100); };
    const inView = () => $(".view").innerText.replace(/\s+/g, " ");
    await reopen();
    check("an older server has no GPU list: nothing new shows", !/GPUs|Distributed/.test(inView()) && $("[data-banner]").innerText.indexOf("route") < 0, inView());
    const master = { id: "master", name: "This PC", type: "master", state: "ready", why: "" };
    S.gpus = { installed: false, master: true, gpus: [master] };
    await reopen();
    check("without Distributed there is one line about it and no switch", /ComfyUI-Distributed lets|With ComfyUI-Distributed installed/.test(inView()) && !$("[data-pick]"), inView());
    const evil = '<img src=x onerror=window.XSS=9>PC2';
    S.gpus = { installed: true, master: true, gpus: [master] };
    await reopen();
    check("Distributed with no worker shows no GPU row", !$("[data-pick]") && !/Distributed/.test(inView()), inView());
    S.gpus = { installed: true, master: true, gpus: [master,
      { id: "w1", name: evil, type: "remote", state: "ready", why: "" },
      { id: "w2", name: "Old PC", type: "local", state: "out", why: 'has another version "<b id=why>old</b>"' },
      { id: "w3", name: "Cloud", type: "cloud", state: "offline", why: "" },
      { id: "w4", name: "Attic", type: "remote", state: "busy", why: "" }] };
    S.delay = 400;
    await click('.step[data-step="song"]');
    await click('.step[data-step="render"]');
    check("while the GPUs are asked it says so and the buttons are there", /Checking\.\.\./.test(inView()) && !!$('.view [data-act="upscale"]'), inView());
    await wait(500);
    S.delay = 5;
    check("each GPU has a chip with its state", $$(".chip.gpu").map((c) => c.innerText.split(" · ").pop()).join() === "ready,ready,cannot be used,offline,busy", $$(".chip.gpu").map((c) => c.innerText));
    check("and why it cannot be used is there to read", /Old PC: has another version "<b id=why>old<\/b>"/.test(inView()), inView());
    check("names and reasons from other computers are text, not HTML", !window.XSS && !root.querySelector("#why") && inView().includes(evil), inView());
    const allGpus = S.gpus;
    S.gpus = { ...allGpus, gpus: [master, { id: "w5", name: "Loft", type: "remote", state: "ready", why: "It cannot upscale: the upscale model is not there" }] };
    await click('[data-act="gpus-refresh"]');
    await wait(100);
    check("a ready GPU that cannot upscale says so", /Loft: It cannot upscale: the upscale model is not there/.test(inView()), inView());
    S.gpus = allGpus;
    await click('[data-act="gpus-refresh"]');
    await wait(100);
    let gpuAsked = gpuGets();
    S.emit("reconnected", {});
    await wait(300);
    check("the GPUs are not asked again on every draw", gpuGets() === gpuAsked);
    await click('[data-act="gpus-refresh"]');
    await wait(100);
    check("Refresh asks again", gpuGets() === gpuAsked + 1);
    check("All GPUs is the choice at first", $('[data-pick="all"]').getAttribute("aria-pressed") === "true");
    await click('[data-pick="this"]');
    check("Only this one is kept and dims the workers", $('[data-pick="this"]').getAttribute("aria-pressed") === "true"
      && localStorage.getItem("h3mv-gpus") === "this" && $$(".chip.gpu.off").length === 4);
    const ioNow = () => JSON.parse(node.widget.getValue()).io_id;
    const tell = (extra, kind = "render") => S.emit("h3mc-mv/status", { io_id: ioNow(), project: S.plan.id, request_id: jobOf(0).request_id,
      prompt_id: "p1", kind, stage: kind, state: "live", ...extra });
    const end = async (kind = "render") => { S.active = null; S.running = null; tell({ state: "done", final: true, result: {} }, kind); await wait(200); };
    S.queued.length = 0;
    await click('.view [data-act="upscale"]');
    await wait(200);
    check("the switch goes with an upscale job", jobOf(0).gpus === "this", jobOf(0));
    await end("upscale");
    await click('[data-pick="all"]');

    // a render shared by two GPUs
    const ids = S.plan.shots.map((s) => s.id);
    for (const s of S.plan.shots) s.join = "cut";
    S.make(ids);
    for (const i of [4, 5, 6, 7]) delete S.made[ids[i]];
    S.dropFails = false;
    S.plan.approved = S.plan.revision;
    S.emit("reconnected", {});
    await wait(300);
    Object.keys(localStorage).filter((k) => k.startsWith("h3mv-rate")).forEach((k) => localStorage.removeItem(k));
    const urls = new Set(), make = URL.createObjectURL.bind(URL), free = URL.revokeObjectURL.bind(URL);
    URL.createObjectURL = (b) => { const u = make(b); urls.add(u); return u; };
    URL.revokeObjectURL = (u) => { urls.delete(u); free(u); };
    S.queued.length = 0;
    await click('.view [data-act="render-all"]');
    await wait(200);
    check("and with a render job", jobOf(0).gpus === "all" && jobOf(0).kind === "render", jobOf(0));
    gpuAsked = gpuGets();
    const job = (i, attempt, gpu, stage = "sample") => ({ shot: ids[i], attempt, gpu, stage, note: "Shot " + (i + 1), preview: true });
    const A = job(4, 1, "This PC"), B = job(5, 2, evil), C = job(6, 3, "This PC");
    const both = { done: 0, gpus: 2, n: 2, of: 4, fraction: 0, running: [A, B], left_out: [{ name: "Old <PC>", why: "another version" }] };
    tell({ ...both, shot: ids[4], attempt: 1, gpu: "This PC", stage: "sample" });
    tell({ ...both, shot: ids[5], attempt: 2, gpu: evil, stage: "sample" });
    await wait(100);
    const cards = () => $$("[data-live] [data-card]");
    const title = (c) => c.querySelector("[data-livetitle]").textContent;
    check("there is a card for each running shot, oldest first", cards().length === 2
      && title(cards()[0]) === "Shot 5 on This PC" && title(cards()[1]) === "Shot 6 on " + evil && !window.XSS, cards().map(title));
    check("the job bar counts finished shots and working GPUs", /Rendering shots · 0 of 4 done, 2 GPUs working$/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    const marked = () => $$(".rshot.now");
    check("every running shot's tile is marked with its GPU", marked().length === 2 && /on This PC/.test(marked()[0].innerText)
      && marked()[1].innerText.includes("on " + evil) && !window.XSS, marked().map((m) => m.innerText));
    check("workers that are not used are named once", $$(".view p").filter((p) => /Not used for this job/.test(p.textContent)).length === 1
      && inView().includes("Not used for this job: Old <PC> (another version)"), inView());
    check("the GPU row is away while a job runs", !$("[data-pick]"));
    const pic = (c, q) => c.querySelector(q);
    const [a, b] = cards();
    S.emit("kj_preview_override", { node_id: "h3mv-" + jobOf(0).request_id + "-2", step: 2, total: 8, image: jpeg, mime: "image/jpeg" });
    check("a picture goes to its own card", !pic(b, "[data-liveimg]").hidden && pic(a, "[data-liveimg]").hidden && pic(a, "[data-livevideo]").hidden
      && /Step 2 of 8/.test(b.innerText) && !/Step 2/.test(a.innerText), [a.innerText, b.innerText]);
    S.emit("kj_preview_override", { node_id: "h3mv-" + jobOf(0).request_id + "-1", step: 6, total: 8, image: jpeg, mime: "video/mp4" });
    check("and the other keeps its own", !pic(a, "[data-livevideo]").hidden && !pic(b, "[data-liveimg]").hidden
      && /Step 6 of 8/.test(a.innerText) && /Step 2 of 8/.test(b.innerText)
      && pic(a, "[data-livebar] i").style.width === "75%" && pic(b, "[data-livebar] i").style.width === "25%", [a.innerText, b.innerText]);
    const film1 = pic(a, "[data-livevideo]");
    const dropsWas = drops().length;
    await click(pic(b, '[data-act="live-skip"]'));
    check("Skip names the shot and try of its own card", drops().length === dropsWas + 1 && drops().at(-1).body.shot === ids[5]
      && drops().at(-1).body.attempt === 2 && drops().at(-1).body.how === "skip", drops().at(-1)?.body);
    check("and only that card waits", pic(b, '[data-act="live-again"]').disabled && !pic(a, '[data-act="live-again"]').disabled);
    await click(pic(a, '[data-act="live-again"]'));
    check("the other can still be asked", drops().at(-1).body.shot === ids[4] && drops().at(-1).body.attempt === 1 && drops().at(-1).body.how === "again", drops().at(-1)?.body);

    // B ends while the server still lists it; a late answer must not bring it back
    tell({ ...both, done: 1, shot: ids[5], attempt: 2, gpu: evil, stage: "shot", state: "done", seconds: (S.plan.shots[5].end - S.plan.shots[5].start + 22) * 2 });
    await wait(50);
    check("a finished shot's card goes and its picture is freed", cards().length === 1 && cards()[0] === a && urls.size === 1, [cards().length, urls.size]);
    check("the other player is left alone", pic(a, "[data-livevideo]") === film1 && /^blob:/.test(film1.src));
    check("the bar is finished shots of all", $("[data-jobbar] i").style.width === "25%", $("[data-jobbar] i").style.width);
    tell({ done: 1, gpus: 2, n: 2, of: 4, running: [A, B], shot: ids[4], attempt: 1, gpu: "This PC" });
    check("nor does an event sent late by the other GPU", cards().length === 1 && marked().length === 1, cards().map(title));
    S.running = { prompt_id: "p1", shot: ids[5], n: 2, of: 4, attempt: 2, preview: true, jobs: [A, B], done: 0, gpus: 2 };
    await wait(3500);
    check("an old answer from the project does not bring it back", cards().length === 1 && /1 of 4 done/.test($("[data-jobtext]").innerText), [cards().length, $("[data-jobtext]").innerText]);

    // the estimate: 2 seconds a frame, from the server's own timing
    const minutes = () => Number(/about (\d+) minutes left/.exec(inView())?.[1]);
    const left = [4, 5, 6, 7].reduce((sum, i) => sum + S.plan.shots[i].end - S.plan.shots[i].start + 22, 0);
    const next = (gpus) => tell({ done: 1, gpus, n: 3, of: 4, running: [A, C], shot: ids[6], attempt: 3, gpu: "This PC" });
    next(2);
    await wait(1500);
    tell({ done: 1, gpus: 2, n: 3, of: 4, running: [A, C], shot: ids[4], attempt: 1, gpu: "This PC" });
    const rates = Object.keys(localStorage).filter((k) => k.startsWith("h3mv-rate")).map((k) => JSON.parse(localStorage.getItem(k)));
    check("the time a shot took comes from the server, not from the events' timing", rates.length === 1 && rates[0].rate === 2, rates);
    check("two GPUs halve the time left", minutes() === Math.round(left * 2 / 2 / 60), [minutes(), left]);
    next(1);
    check("one GPU does not", minutes() === Math.round(left * 2 / 60), [minutes(), left]);
    check("and the job bar says so", /1 of 4 done, 1 GPU working/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    for (const i of [5, 6, 7]) S.plan.shots[i].join = "continue";
    S.running = { prompt_id: "p1", shot: ids[6], n: 3, of: 4, attempt: 3, preview: true, jobs: [A, C], done: 1, gpus: 2 };
    S.emit("reconnected", {});
    await wait(300);
    next(2);
    check("shots that carry on from each other cannot be shared", minutes() === Math.round(left * 2 / 60), [minutes(), left]);

    // a reload in the middle of it
    const asIs = node.widget.getValue();
    window.dropNode(node);
    check("removing the node frees every picture", urls.size === 0, urls.size);
    node = await window.makeNode(7, asIs);
    root = node.widget.element;
    await wait(300);
    check("after a reload the cards come back from the project", cards().length === 2 && title(cards()[0]) === "Shot 5 on This PC"
      && title(cards()[1]) === "Shot 7 on This PC" && /1 of 4 done, 2 GPUs working/.test($("[data-jobtext]").innerText)
      && marked().length === 2, [cards().map(title), $("[data-jobtext]").innerText]);
    S.emit("kj_preview_override", { node_id: "h3mv-" + jobOf(0).request_id + "-3", step: 1, total: 8, image: jpeg, mime: "image/jpeg" });
    check("and take their pictures again", !pic(cards()[1], "[data-liveimg]").hidden && pic(cards()[0], "[data-liveimg]").hidden);
    check("the GPUs are not asked while a job runs", gpuGets() === gpuAsked, gpuGets() - gpuAsked);
    await end();
    check("at the end the cards are gone", !cards().length && $("[data-live]").hidden && urls.size === 0);
    await wait(100);
    check("and the GPUs are asked again", gpuGets() === gpuAsked + 1 && !!$("[data-pick]"), gpuGets() - gpuAsked);

    // one GPU on a server that lists what runs: as before
    S.queued.length = 0;
    await click('.view [data-act="render-all"]');
    await wait(200);
    tell({ done: 0, gpus: 1, n: 1, of: 4, shot: ids[4], attempt: 1, gpu: "This PC", running: [A] });
    await wait(50);
    check("on one GPU the card and the job bar read as before", cards().length === 1 && title(cards()[0]) === "Shot 5 is being rendered"
      && !$("[data-live]").classList.contains("many") && /Rendering shots · Shot 1 of 4$/.test($("[data-jobtext]").innerText)
      && marked().length === 1 && !/on This PC/.test(marked()[0].innerText), [cards().map(title), $("[data-jobtext]").innerText]);
    S.emit("kj_preview_override", { node_id: "h3mv-" + jobOf(0).request_id + "-1", step: 4, total: 16, image: jpeg, mime: "image/jpeg" });
    check("and takes its picture, step and bar", !pic(cards()[0], "[data-liveimg]").hidden && /Step 4 of 16/.test(cards()[0].innerText)
      && pic(cards()[0], "[data-livebar] i").style.width === "25%", cards()[0].innerText);
    tell({ done: 1, gpus: 1, n: 1, of: 4, shot: ids[4], attempt: 1, gpu: "This PC", running: [], stage: "shot", state: "done", seconds: 300 });
    await wait(50);
    check("and stays until the next shot starts", cards().length === 1);
    await end();
    S.queued.length = 0;
    await click('.view [data-act="render-all"]');
    await wait(200);
    tell({ done: 0, gpus: 1, n: 1, of: 4, shot: ids[4], attempt: 1, gpu: "Attic", running: [{ ...A, gpu: "Attic", stage: "send", note: "Sending the song" }] });
    await wait(50);
    check("a shot made somewhere else says where", title(cards()[0]) === "Shot 5 on Attic" && /Sending the song/.test(cards()[0].innerText), cards()[0]?.innerText);
    await end();

    // a shared upscale
    S.queued.length = 0;
    await click('.view [data-act="upscale"]');
    await wait(200);
    tell({ done: 0, gpus: 1, n: 1, of: 6, shot: ids[0], gpu: "This PC", stage: "upscale", running: [{ shot: ids[0], attempt: null, gpu: "This PC", stage: "upscale", note: "", preview: false }] }, "upscale");
    check("an upscale on one GPU has no cards, as before", !cards().length && $("[data-live]").hidden && !marked().length);
    tell({ done: 2, gpus: 2, n: 4, of: 6, shot: ids[1], gpu: evil, stage: "upscale", running: [
      { shot: ids[0], attempt: null, gpu: "This PC", stage: "upscale", note: "", preview: false },
      { shot: ids[1], attempt: null, gpu: evil, stage: "load", note: "Loading models", preview: false }] }, "upscale");
    await wait(50);
    check("a shared upscale has a card each, with no picture and no buttons", cards().length === 2 && title(cards()[1]) === "Shot 2 on " + evil
      && cards().every((c) => c.querySelector(".screen").hidden && c.querySelector("[data-livebtns]").hidden
        && c.querySelector("[data-livebar]").classList.contains("busy")) && /Upscaling/.test(cards()[0].innerText), cards().map((c) => c.innerText));
    check("and marks the shots it works on", marked().length === 2 && /Upscaling/.test(marked()[1].innerText) && !window.XSS, marked().map((m) => m.innerText));
    tell({ done: 2, gpus: 2, n: 4, of: 6, shot: null, gpu: null, stage: "upscale", running: [], note: "Waiting: Attic is busy with other work." }, "upscale");
    await wait(50);
    check("a job that waits for a GPU says so, with no cards", !cards().length
      && /2 of 6 done\. Waiting: Attic is busy with other work\.$/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    tell({ done: 2, gpus: 2, n: 4, of: 6, shot: ids[1], gpu: "Attic", stage: "upscale", running: [
      { shot: ids[1], attempt: null, gpu: "Attic", stage: "load", note: "Loading models", preview: false }] }, "upscale");
    await wait(50);
    check("its bar counts finished shots", /Upscaling · 2 of 6 done, 2 GPUs working$/.test($("[data-jobtext]").innerText), $("[data-jobtext]").innerText);
    await end("upscale");
    URL.createObjectURL = make;
    URL.revokeObjectURL = free;

    // ---- the keyboard --------------------------------------------------
    S.active = null; S.queue = { queue_running: [], queue_pending: [] };
    const press = (key) => document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
    const at = () => document.activeElement;
    for (const q of ['[data-step="settings"]', '[data-step="shots"]']) {
      $(q).focus(); $(q).click();
      await wait();
      check("a step keeps the focus when it is pressed: " + q, at() === $(q), at().outerHTML.slice(0, 120));
    }
    $("tr.on")?.focus();
    check("the selected shot can be reached with Tab", at().matches("tr.on") && at().tabIndex === 0 && $$("tr[data-shot]").filter((r) => r.tabIndex === 0).length === 1);
    const order = $$("tr[data-shot]").map((r) => r.dataset.shot), first = order.indexOf(at().dataset.shot);
    for (const [key, to] of [["ArrowDown", first + 1], ["ArrowDown", first + 2], ["ArrowUp", first + 1]]) {
      press(key);
      await wait();
      check(`${key} selects the next shot and stays on it`, at().dataset.shot === order[to] && $("tr.on") === at()
        && $(".editor h3").innerText === `Shot ${to + 1}`, [at().dataset.shot, order[to]]);
    }
    await click(`tr[data-shot="${order[1]}"]`);
    $('input[data-shotf="sings"]').focus();
    $('input[data-shotf="sings"]').click();
    await wait(100);
    check("a box that is ticked keeps the focus, and is saved", at() === $('input[data-shotf="sings"]') && posts("edit").at(-1).body.op.fields.sings === at().checked);
    $('input[data-shotf="sings"]').click();
    await wait(100);

    // a button that can't be pressed again hands the focus to the shot
    const whole = S.clone(S.plan.shots);
    $('[data-act="merge"]').focus();
    $('[data-act="merge"]').click();
    await wait(100);
    check("after Merge the keyboard is on the selected shot", $('[data-act="merge"]').disabled && at() === $("tr.on"), at().outerHTML.slice(0, 120));
    S.plan.shots = whole;
    S.emit("reconnected");
    await wait(100);

    // ---- the timeline reads the styles once for each picture -----------
    let reads = 0;
    const styles = window.getComputedStyle;
    window.getComputedStyle = (...args) => { reads++; return styles(...args); };
    await click(`tr[data-shot="${order[2]}"]`);
    window.getComputedStyle = styles;
    check("the timeline reads the styles once", reads > 0 && reads <= 2, reads);

    // ---- only the language was changed ---------------------------------
    await click('[data-step="lyrics"]');
    type('[data-draft="language"]', "fr");
    await click('[data-act="go:approve"], [data-step="approve"]');
    await click('.view [data-act="approve"]');
    await wait(200);
    check("Approve saves a language that was changed on its own", S.plan.lyrics.language === "fr", S.plan.lyrics.language);
    await click('[data-step="lyrics"]');
    type('[data-draft="language"]', "de");
    S.queued.length = 0;
    await click('[data-step="song"]');
    await click('.view [data-act="analyse"]');
    await wait(200);
    check("so does Analyse", S.queued.length === 1 && S.plan.lyrics.language === "de", S.plan.lyrics.language);
    S.active = null; S.queue = { queue_running: [], queue_pending: [] };
    S.emit("h3mc-mv/status", { io_id: JSON.parse(node.widget.getValue()).io_id, project: S.plan.id, request_id: jobOf(0).request_id,
      prompt_id: "p1", kind: "analyse", stage: "analyse", state: "done", final: true });
    await wait(200);

    // ---- another workflow tab and back ---------------------------------
    const again = async () => {
      const kept = node.widget.getValue();
      window.dropNode(node);
      node = await window.makeNode(7, kept);
      root = node.widget.element;
      await wait(200);
    };
    await click('[data-step="lyrics"]');
    type("textarea.lyrics", "typed for ten minutes");
    await again();
    check("typed text is back after the node is made again", $("textarea.lyrics")?.value === "typed for ten minutes" && !$('[data-dirty="lyrics"]').hidden, $("textarea.lyrics")?.value);
    await click('[data-act="lyrics-save"]');
    await again();
    check("and is let go once it is saved", $("textarea.lyrics").value === "typed for ten minutes" && $('[data-dirty="lyrics"]').hidden && S.plan.lyrics.text === "typed for ten minutes");
    await click('[data-step="cast"]');
    type('[data-text="style"]', "typed, never left the box");
    await again();
    check("a style that is not saved yet says so", /not saved yet/.test($(".banner")?.textContent || "") && $('[data-text="style"]').value === "typed, never left the box" && S.plan.style !== "typed, never left the box", $(".banner")?.textContent);
    await click('[data-act="save-boxes"]');
    await wait(100);
    check("and Save it saves it", S.plan.style === "typed, never left the box" && $("[data-banner]").hidden, S.plan.style);
    S.delay = 100;
    type('[data-text="style"]', "typed just before").dispatchEvent(new Event("change", { bubbles: true }));
    await again();
    S.delay = 5;
    await wait(300);
    window.confirm = () => { throw Error("nothing is unsaved"); };
    check("a save on its way takes its text out", S.plan.style === "typed just before");
    type('[data-project]', "");
    $("[data-project]").dispatchEvent(new Event("change", { bubbles: true }));
    window.confirm = () => true;
    node.widget.setValue(saved("shots", "s02"));
    await wait(200);

    // ---- taken out and put back ----------------------------------------
    const plays = [], playMedia = HTMLMediaElement.prototype.play;
    HTMLMediaElement.prototype.play = function () { plays.push(this.getAttribute("src")); return Promise.resolve(); };
    node.onRemoved(); node.onAdded();
    await wait(200);
    await click('[data-act="play"]');
    HTMLMediaElement.prototype.play = playMedia;
    check("a node put back has its song again", plays.length === 1 && /song\.wav/.test(plays[0] || ""), plays);

    // ---- a change still waiting when another project is opened ---------
    const neon = S.plan, song2 = S.clone(neon), fetchOne = window.fakeApi.fetchApi;
    Object.assign(song2, { id: "other_song-ffff00", name: "Other song", cast: [] });
    window.fakeApi.fetchApi = async function (url, options) {
      const id = /project\?id=(.+)$/.exec(url)?.[1] || (typeof options?.body === "string" && JSON.parse(options.body).id);
      if (/music_video\/(edit|save)$|upload/.test(url)) await wait(150);
      if (id) S.plan = [neon, song2].find((p) => p.id === id) || S.plan;
      return fetchOne.call(this, url, options);
    };
    const revision2 = song2.revision;
    const openIn = (plan) => node.widget.setValue(JSON.stringify({ version: 1, io_id: "panel-1", project: plan.id, job: null, ui: { step: "shots", shot: plan.shots[1].id } }));
    await click(`tr[data-shot="${neon.shots[1].id}"]`);
    const before2 = S.clone(song2.shots[1]), quiet = { sings: !neon.shots[1].sings, show_singer: !neon.shots[1].show_singer };
    $('input[data-shotf="sings"]').click();
    await wait(5);
    $('input[data-shotf="show_singer"]').click();
    await wait(30);
    openIn(song2);
    await wait(900);
    check("both changes are saved in their own project", neon.shots[1].sings === quiet.sings && neon.shots[1].show_singer === quiet.show_singer, neon.shots[1]);
    check("the project opened since is left alone", JSON.stringify(song2.shots[1]) === JSON.stringify(before2) && song2.revision === revision2
      && !posts("edit").slice(-2).some((r) => r.body.id === song2.id), posts("edit").slice(-2).map((r) => r.body));
    check("and stays on screen", $("[data-project]").value === song2.id && $('input[data-shotf="sings"]').checked === before2.sings && $("[data-banner]").hidden, $("[data-banner]").innerText);
    // one that cannot be saved there is said, with the project's name
    openIn(neon);
    await wait(200);
    $('input[data-shotf="sings"]').click();
    await wait(5);
    $('input[data-shotf="show_singer"]').click();
    await wait(30);
    openIn(song2);
    const lose = window.fakeApi.fetchApi;
    window.fakeApi.fetchApi = function (url, options) { return /edit$/.test(url) ? Promise.reject(Error("no answer")) : lose.call(this, url, options); };
    await wait(900);
    window.fakeApi.fetchApi = lose;
    check("a change that fails there names its project", /A change to "Neon Nights" was not saved: no answer/.test($("[data-banner]").innerText), $("[data-banner]").innerText);
    // and with the panel gone: the one that took its place hears about it
    openIn(neon);
    await wait(200);
    const now = neon.shots[1].show_singer;
    $('input[data-shotf="sings"]').click();
    await wait(5);
    $('input[data-shotf="show_singer"]').click();
    await wait(30);
    await again();
    await wait(900);
    check("a waiting change is saved when the tab is switched", neon.shots[1].show_singer === !now && $('input[data-shotf="show_singer"]').checked === !now, neon.shots[1]);
    // a picture being copied goes to the project it was dropped on
    const picture = new DataTransfer(), cast = neon.cast.length;
    picture.items.add(new File(["x"], "new.png", { type: "image/png" }));
    await click('[data-step="cast"]');
    $('[data-drop="cast"]').dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: picture }));
    await wait(30);
    openIn(song2);
    await wait(900);
    check("a picture goes to the project it was dropped on", neon.cast.length === cast + 1 && !song2.cast.length, [neon.cast.length, song2.cast.length]);
    openIn(neon);
    await wait(200);
    window.fakeApi.fetchApi = fetchOne;
    S.plan = neon;

    check("no request is cut off after a minute", S.log.filter((r) => /^(music_video|nexus|\/?upload)/.test(r.path)).every((r) => r.endless),
      [...new Set(S.log.filter((r) => /^(music_video|nexus|\/?upload)/.test(r.path) && !r.endless).map((r) => r.path))]);

    // ---- every field has a name, and Mint can be read ------------------
    S.look = "mint"; S.movies = [];
    await again();
    const shade = (rgb) => rgb.match(/[\d.]+/g).slice(0, 3).map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; })
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    const nameless = [], faint = [];
    for (const name of ["song", "cast", "lyrics", "shots", "approve", "render", "movie", "settings"]) {
      await click(`[data-step="${name}"]`);
      for (const f of $$("input:not([type=file]),select,textarea")) {
        if (!f.labels?.length && !f.getAttribute("aria-label")) nameless.push(f.outerHTML.slice(0, 90));
      }
      for (const e of $$(".view *")) {
        if (!e.getClientRects().length || ![...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim())) continue;
        let under = e;
        while (under !== root && styles(under).backgroundColor === "rgba(0, 0, 0, 0)") under = under.parentElement;
        const [x, y] = [shade(styles(e).color), shade(styles(root).backgroundColor)].sort((m, n) => n - m);
        if (under === root && (x + 0.05) / (y + 0.05) < 4.5) faint.push(`${name}: ${e.textContent.trim().slice(0, 30)}`);
      }
    }
    check("every field has a name for screen readers", !nameless.length, nameless);
    check("text on Mint's light background can be read", root.dataset.look === "mint" && !faint.length, faint);

    // ---- copies and removal -----------------------------------------------------------------
    const copy = await window.makeNode(8, node.widget.getValue());
    check("a copied node gets its own id", JSON.parse(copy.widget.getValue()).io_id !== JSON.parse(node.widget.getValue()).io_id);
    window.dropNode(copy);
    window.dropNode(node);
    before = S.log.length;
    await wait(8000);
    check("after removal nothing runs on", S.log.length === before && Object.values(S.listeners).every((set) => set.size === 0));
    check("no errors in the page", window.errors.length === 0, window.errors);
  } catch (e) {
    out.push("FAIL the run stopped :: " + (e.stack || e));
  }
  document.querySelector("#result").textContent = out.join("\n");

  // ------------------------------------------------ one screen per scene
  async function show(name) {
    document.querySelector("#result").remove();
    const step = { start: "song", download: "song", song: "song", cast: "cast", settings: "settings", lyrics: "lyrics",
      shots: "shots", approve: "approve", render: "render", movie: "movie", error: "render",
      bigshots: "shots", bigapprove: "approve", bigrender: "render" }[name] || "song";
    if (name === "start") S.modelsReady = false;
    if (name === "approve") S.made = {};
    if (["render", "error"].includes(name)) {
      S.plan.approved = S.plan.revision;
      S.make(["s01", "s02", "s03", "s04"]);
      S.stale.s04 = "look";
      S.stale.s03 = "hard";
    }
    if (name === "shots") { S.make(["s01", "s02", "s03"]); S.stale.s03 = "look"; }
    if (name === "movie") {
      S.plan.approved = S.plan.revision;
      S.make(S.plan.shots.map((s) => s.id));
      S.movies = [{ filename: "neon_nights_00001.mp4", subfolder: "Nexus/MusicVideo/neon_nights-a1b2c3/movie", type: "output" },
        { filename: "neon_nights_up_00002.mp4", subfolder: "Nexus/MusicVideo/neon_nights-a1b2c3/movie", type: "output", upscaled: true }];
    }
    if (name === "render") {
      S.active = { prompt_id: "p9", kind: "render", request_id: "r9", running: true };
      S.running = { prompt_id: "p9", shot: "s05", n: 2, of: 8, attempt: 2, preview: true };
    }
    if (name.startsWith("big")) {
      const base = S.plan.shots;
      S.plan.shots = Array.from({ length: 66 }, (_, i) => ({ ...base[i % base.length], id: "b" + i, start: i * 72, end: (i + 1) * 72,
        join: i % 3 === 2 ? "continue" : "cut" }));
      Object.assign(S.plan.song, { duration: 198, end: 4752 });
      S.plan.name = "The Very Long Name Of A Song That Goes On And On (Extended Club Remix, 2026 Remaster)";
      S.plan.approved = S.plan.revision;
      S.make(S.plan.shots.slice(0, 20).map((s) => s.id));
      S.trouble = ["Counting the frames failed: something long went wrong here and the message keeps going to see how it wraps.",
        "Reading the progress failed: a second line.", "And a third line."];
      if (name !== "bigapprove") {
        S.active = { prompt_id: "p9", kind: "render", request_id: "r9", running: true };
        S.running = { prompt_id: "p9", shot: "b20", n: 1, of: 46 };
      }
    }
    if (name === "error") S.last_error = { shot: "s05", text: "Ran out of graphics card memory. Lower the size or set Graphics card memory." };
    const node = await window.makeNode(7, name === "start" ? null : saved(step, name === "shots" ? "s02" : ""));
    root = node.widget.element;
    await wait(1200);
    if (name === "shots") { S.emit("h3mc-mv/status", null); await wait(200); }
  }
}

// ------------------------------------------------------------------- run it
const work = mkdtempSync(join(tmpdir(), "mv-panel-"));
const file = join(work, "panel.html");
writeFileSync(file, page());
const chrome = (args) => execFileSync(browser, ["--headless", "--disable-gpu", "--no-first-run",
  "--disable-background-networking", "--allow-file-access-from-files", "--hide-scrollbars",
  `--user-data-dir=${join(work, "profile")}`, "--window-size=1400,1000", ...args],
  { encoding: "utf8", maxBuffer: 64 * 1024 * 1024, stdio: ["ignore", "pipe", "ignore"], timeout: 120000 });

let failed = 1;
try {
  const dom = chrome(["--virtual-time-budget=200000", "--dump-dom", pathToFileURL(file).href]);
  const found = /<pre id="result">([\s\S]*?)<\/pre>/.exec(dom);
  const report = (found?.[1] || "did not finish").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
  console.log(report);
  const lines = report.split("\n");
  failed = lines.filter((l) => !l.startsWith("PASS ")).length;
  console.log(`${lines.length - failed} passed, ${failed} failed`);
  const shots = process.argv[3];
  if (shots) {
    mkdirSync(shots, { recursive: true });
    for (const scene of ["start", "song", "cast", "settings", "lyrics", "shots", "approve", "render", "movie", "error",
      "bigshots", "bigapprove", "bigrender"]) {
      const png = resolve(shots, `mv_${scene}.png`);
      chrome(["--virtual-time-budget=6000", `--screenshot=${png}`, pathToFileURL(file).href + "#" + scene]);
      console.log("screenshot " + png);
    }
  }
} finally {
  try { rmSync(work, { recursive: true, force: true }); } catch { /* Chrome may still hold it */ }
}
process.exit(failed ? 1 : 0);
