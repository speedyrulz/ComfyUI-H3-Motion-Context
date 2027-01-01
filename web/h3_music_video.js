// H3 Music Video: the panel.
//
// One DOM widget named "music_video_ui". The project on the server is the
// truth; the workflow only remembers which project and which step is open.
//   - Every run is queued on its own: only this node and what it needs, so
//     no other node in the workflow runs with it (as Chain Upscale does).
//     The job travels in that one prompt, never in the saved workflow.
//   - The panel reads the project when it opens, when the server comes back
//     and every 3 s while a job runs. It never polls when nothing is on.
//   - Changes are saved one after another, each from the revision the last
//     one returned. Text being typed is kept until it has been saved.
//   - Every string from a file, a project or the server is escaped.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { injectCSS } from "./h3_mv_css.js";

const NODE_ID = "MiniMaxH3MusicVideo";
const NEXUS_ID = "MiniMaxH3MotionContextNexus";
const WIDGET = "music_video_ui";
const EVENT = "h3mc-mv/status";
const BASE = "/h3_motion_context/music_video";
const NEXUS = "/h3_motion_context/nexus";
const FPS = 24;
const POLL_MS = 3000;
const GPU_KEY = "h3mv-gpus";
// what /gpus says about a GPU: the word shown, and the chip's look
const GPU_STATE = { ready: ["ready", "done"], busy: ["busy", "look"], offline: ["offline", "missing"], out: ["cannot be used", "hard"] };
// stages the pack itself names; on any other, a shared card shows the server's note
const STAGES = ["started", "render", "shot", "load", "prompt", "hold", "sample", "refine"];

const STEPS = [["song", "Song"], ["cast", "Cast"], ["lyrics", "Lyrics"], ["shots", "Shot list"],
  ["approve", "Approve"], ["render", "Render"], ["movie", "Movie"]];
const KIND = {
  analyse: "Analysing the song", plan: "Making the shot list", write: "Writing new ideas",
  render: "Rendering shots", upscale: "Upscaling", movie: "Making the movie", download: "Downloading a model",
};
const DONE = {
  analyse: "The song is analysed and there is a shot list.", plan: "The shot list is ready.",
  write: "New ideas are written.", render: "Rendering finished.", upscale: "Upscaling finished.",
  movie: "The movie is made.", download: "The model is downloaded.",
};
const STATUS = {
  done: ["Done", "Rendered and up to date."],
  look: ["Look changed", "The words of the prompt, the models or the pictures changed since it was rendered."],
  hard: ["Render again", "Its timing, its sound or the shot before it changed."],
  missing: ["Not rendered", "No video for this shot yet."],
};
const SOUND = [["auto", "Automatic"], ["vocals", "The vocals"], ["mix", "The whole music"],
  ["silence", "Silence"], ["free", "Its own sound (not locked)"]];
const DEFAULTS = {
  source_type: "diffusion", model_file: "", clip_file: "", vae_file: "", vae_audio_file: "", loras: [],
  text_encoder_gpu: "", vae_gpu: "", clear_card: true, gpu_models: {},
  patches: {}, width: 864, height: 480, steps: 20, sampler_name: "res_multistep", scheduler: "simple",
  seed: 0, context_length: 22, geiru_drop: false, dense_after: 12, lr_refine: true, lr_start_noise: 63,
  lr_refine_steps: 4, memory: "auto", upscale_model: "", scale: "2x", custom_scale: 2, frame_rate: "24",
  smooth_model: "", refine: true, start_noise: 63, upscale_steps: 4, upscale_mode: "Refine", reference_noise: 83.5, reference_steps: 4, token_budget: 50176, codec: "H.264",
  crf: 14, encoder_speed: "slow", keep_frames: true, sharpen: false, sharpen_amount: 0.35,
  min_frames: 124, max_frames: 192, pace: "medium", cutaways: true, use_llm: false,
};
const OWN_ONLY = ["min_frames", "max_frames", "pace", "cutaways", "use_llm", "gpu_models"];
const FIXED = ["width", "height", "context_length", "geiru_drop"];
const MODEL_KEYS = ["model_file", "clip_file", "vae_file", "vae_audio_file"];

const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
const newId = () => globalThis.crypto?.randomUUID?.() ?? `mv-${Date.now()}-${Math.random().toString(36).slice(2)}`;
const leaf = (n) => String(n || "").split("/").pop();
const clock = (sec) => {
  const tenths = Math.max(0, Math.round((Number(sec) || 0) * 10));
  return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
};
// "1:05.5" or "65.5" as seconds, or null
const readClock = (text) => {
  const m = /^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$/.exec(String(text));
  return m ? Number(m[1] || 0) * 60 + Number(m[2]) : null;
};
const spell = (sec) => {
  if (sec < 90) return `${Math.max(1, Math.round(sec))} seconds`;
  const min = Math.round(sec / 60);
  return min < 90 ? `${min} minutes` : `${Math.floor(min / 60)} h ${min % 60} min`;
};
const bytes = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`);
const many = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const viewURL = (f) => api.apiURL(`/view?${new URLSearchParams({
  filename: f.filename, subfolder: f.subfolder || "", type: f.type || "output" })}`);
const inputURL = (name) => {
  const i = name.lastIndexOf("/");
  return viewURL({ filename: name.slice(i + 1), subfolder: i < 0 ? "" : name.slice(0, i), type: "input" });
};
const isTyping = (el) => !!el && (el.tagName === "TEXTAREA"
  || (el.tagName === "INPUT" && !["checkbox", "radio", "button", "file", "range"].includes(el.type))
  || el.tagName === "SELECT");

const PANELS = new Map();       // io_id -> panel, so a copied node gets its own
// project id -> what was typed and not saved when its panel was taken away:
// ComfyUI makes the node again when the workflow tab is switched or undone
const KEPT = new Map();

function createPanel(node) {
  injectCSS();
  let ioId = "", projectId = "", data = null, projects = [], models = [];
  let step = "song", shotId = "", zoom = 1;
  let job = null, notice = null, notes = [], ended = "";
  const lives = new Map();             // a card for each shot being made, by try
  const farm = { for: "", seq: 0, busy: false, project: "", answer: null };     // the GPUs /gpus listed
  let picked = "all";                   // the switch, when the browser cannot keep it
  let seq = 0, applied = 0, removed = false, attached = false, poll = null;
  let restored = false;                  // drafts came from a panel that is gone
  let drafts = {}, lists = null, listsAsked = false;
  let songName = "", songInfo = null;
  let pointerDown = false, pending = false, drag = null, playTo = null, raf = 0, sizer = null;
  let line = Promise.resolve();
  let seen = { shot: null, at: 0, clean: false };
  const takes = new Map();
  const audio = new Audio();
  audio.preload = "auto";

  // ---------------------------------------------------------------- DOM
  const root = document.createElement("div");
  root.className = "h3mv";
  root.innerHTML = `
    <div class="card head">
      <div class="brand"><svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="var(--accent)" stroke-width="1.8"><path d="M9 17V5l11-2v12"/><circle cx="6" cy="17" r="3"/><circle cx="17" cy="15" r="3"/></svg>H3 Music Video</div>
      <select data-project title="Your music video projects. Each one is saved on this PC." aria-label="Project"></select>
      <button class="btn sm danger" data-act="delete" title="Removes this project's lyrics and shot list. Videos already made stay in the output folder.">Delete project</button>
      <div class="jobline" data-jobline hidden><div class="t" data-jobtext></div><div class="bar" data-jobbar><i></i></div></div>
      <span class="sp" data-jobgap></span>
      <button class="btn stop" data-act="stop" hidden title="Stops the job. Finished shots are kept.">Stop</button>
    </div>
    <nav class="steps" data-steps></nav>
    <div class="next-bar" data-next></div>
    <div class="banner" data-banner role="alert" hidden></div>
    <div class="lives" data-live hidden></div>
    <div class="view" data-view></div>
    <input type="file" data-file hidden>`;
  const $ = (q) => root.querySelector(q);
  const viewEl = $("[data-view]"), stepsEl = $("[data-steps]"), nextEl = $("[data-next]");
  const bannerEl = $("[data-banner]"), projectEl = $("[data-project]"), fileEl = $("[data-file]");

  // Replaces an area's HTML, but never under the user's cursor.
  function put(el, html) {
    if (el._html === html) return false;
    const a = document.activeElement;
    if (a && el.contains(a) && isTyping(a)) { pending = true; return false; }
    // the button or row the keyboard is on is made again: find it by its data
    const on = a && el.contains(a) && Object.keys(a.dataset).length ? a.tagName + [...a.attributes]
      .filter((x) => x.name.startsWith("data-")).map((x) => `[${x.name}="${CSS.escape(x.value)}"]`).join("") : "";
    const scroll = [...el.querySelectorAll("[data-scroll]")].map((s) => [s.dataset.scroll, s.scrollTop, s.scrollLeft]);
    const top = el.scrollTop;
    el._html = html;
    el.innerHTML = html;
    el.scrollTop = top;
    for (const [name, y, x] of scroll) {
      const s = el.querySelector(`[data-scroll="${name}"]`);
      if (s) { s.scrollTop = y; s.scrollLeft = x; }
    }
    if (on) {
      const back = el.querySelector(on);           // gone or off now: the selected shot
      (back && !back.disabled ? back : el.querySelector("tr.on"))?.focus({ preventScroll: true });
    }
    return true;
  }
  const say = (kind, text) => { notice = text ? { kind, text } : null; render(); };

  // ---------------------------------------------------------------- server
  async function call(path, body) {
    // newer ComfyUI versions give up after a minute without timeoutMs: null
    const r = await api.fetchApi(path, body === undefined ? { timeoutMs: null, cache: "no-store" } : {
      timeoutMs: null, method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error(j.error || `The server answered HTTP ${r.status}.`), { status: r.status, body: j });
    return j;
  }
  async function loadProjects() {
    try {
      const [p, m] = await Promise.all([call(`${BASE}/projects`), call(`${BASE}/models`)]);
      projects = p.projects || [];
      models = m.models || [];
      // no project to ask, so ComfyUI's queue says whether a download goes on
      const mine = job;
      if (mine && !projectId && mine.prompt_id && !mine.queuing) {
        const q = await call("/queue");
        const there = [...(q.queue_running || []), ...(q.queue_pending || [])].some((item) => item[1] === mine.prompt_id);
        if (!there && job === mine) { job = null; stopPoll(); }
      }
    } catch (e) { if (!removed) say("error", `Could not reach Music Video on the server: ${e.message}`); }
    if (!removed) render();
  }
  async function loadLists(force) {
    if (listsAsked && !force) return;
    listsAsked = true;
    try { lists = await call(`${NEXUS}/models`); } catch (e) { listsAsked = false; say("error", `Could not read the model folders: ${e.message}`); }
    if (!removed) render();
  }
  async function load() {
    if (removed) return;
    if (!projectId) return loadProjects();
    const asked = ++seq, id = projectId;
    try {
      const view = await call(`${BASE}/project?id=${encodeURIComponent(id)}`);
      if (removed || id !== projectId || asked < applied) return;
      apply(view, asked);
    } catch (e) {
      if (removed || id !== projectId) return;
      if (e.status === 404) {
        open("");
        return say("error", "That project is no longer on this PC.");
      }
      say("error", `Could not read the project: ${e.message}`);
    }
    render();
  }
  // a project view from the server; `asked` orders it against what we queued
  function apply(view, asked) {
    applied = asked;
    data = view;
    models = view.models?.length ? view.models : models;
    // the node's last word comes a moment before ComfyUI lets go of the run
    const active = view.active && view.active.request_id !== ended ? view.active : null;
    if (active) {
      if (!job || (job.request_id !== active.request_id && !(job.since > asked))) {
        job = { request_id: active.request_id, kind: active.kind, prompt_id: active.prompt_id, since: asked };
      } else job.prompt_id = job.prompt_id || active.prompt_id;
      startPoll();
      job.waiting = !active.running;
      const mark = view.progress?.running;
      if (mark && active.running) {
        const { shot, n, of, attempt, preview, jobs, done, gpus } = mark;
        if (Array.isArray(jobs)) {
          job.told = true;
          // status events are newer than what was last written down
          if (!job.heard) {
            Object.assign(job, { shot, n, of, attempt, preview, gpus });
            if (done != null) job.done = Math.max(done, job.done || 0);
            const list = jobs.filter((e) => e && !job.gone?.has(tryOf(e)));
            spread(list);
            if (list.length || job.shared) job.running = list;
          }
        // a status event may be ahead of this answer
        } else if (!(attempt < job.attempt)) Object.assign(job, { shot, n, of, attempt, preview });
      }
      track();
    } else if (job && !job.queuing && job.since < asked) {
      job = null;                 // ComfyUI no longer has it
      stopPoll();
    }
    if (!(data.plan.shots || []).some((s) => s.id === shotId)) shotId = data.plan.shots?.[0]?.id || "";
    loadSong();
    if (!listsAsked) loadLists();
  }
  async function loadSong() {
    const name = data?.plan?.song?.name || "";
    if (!name || name === songName) return;
    songName = name; songInfo = null;
    try {
      const info = await call(`${NEXUS}/song?name=${encodeURIComponent(name)}`);
      if (removed || songName !== name) return;
      songInfo = info;
      if (info.play) audio.src = viewURL(info.play);
    } catch (e) { if (!removed) say("error", `Could not read the song: ${e.message}`); }
    if (!removed) render();
  }
  function startPoll() {
    if (!poll && job && !removed) poll = setInterval(load, POLL_MS);
  }
  function stopPoll() { clearInterval(poll); poll = null; }

  // One change at a time, each from the revision the last one gave back.
  let failed = 0;                        // changes that were not saved
  // It goes to the project it was made in, also when another one is open by
  // the time its turn comes, or the panel is gone. True: saved, and still here.
  function change(route, make, done, id = projectId) {
    const here = () => !removed && id === projectId;
    const run = async () => {
      if (!id) return false;
      let from = here() ? data : null;
      try {
        from ||= await call(`${BASE}/project?id=${encodeURIComponent(id)}`);
        const body = inside(from, make);
        if (!body) return true;
        const send = { id, revision: from.plan.revision, ...body };
        let view;
        try { view = await call(`${BASE}/${route}`, send); } catch (e) {
          if (!e.body?.needs_confirm) throw e;
          const n = e.body.count;
          if (!window.confirm(`${here() ? "" : `In "${from.plan.name || id}": `}${n} finished ${n === 1 ? "shot" : "shots"} would have to be made again. Make this change anyway? To get ${n === 1 ? "it" : "them"} back, undo the change before you render again.`)) {
            if (!here()) return false;
            failed += 1;
            delete drafts.start; delete drafts.end;
            viewEl._html = null;        // show the values that stay
            say("info", "Nothing was changed.");
            return false;
          }
          view = await call(`${BASE}/${route}`, { ...send, confirm: true });
        }
        if (!here()) {
          if (id === projectId) done?.();         // what is saved is not kept for the next panel
          for (const p of PANELS.values()) p.saved(id);
          return false;
        }
        apply(view, ++seq);
        done?.();
        if (notice?.kind === "error") notice = null;
        render();
        return true;
      } catch (e) {
        if (!here()) {
          if (e.status === 404) return false;     // deleted meanwhile
          const text = `A change to "${from?.plan.name || id}" was not saved: ${e.message}`;
          if (removed) for (const p of PANELS.values()) p.saved(id, text);
          else say("error", text);
          return false;
        }
        failed += 1;
        if (e.status === 409) await load();
        viewEl._html = null;            // put the server's values back
        say("error", e.status === 409
          ? `${e.message} Nothing was overwritten, and what you typed is still here: save it again.`
          : e.message);
        return false;
      }
    };
    line = line.then(run, run);
    return line;
  }
  // make() reads the open project: show it the one the change is for
  function inside(view, make) {
    const was = data;
    data = view;
    try { return make(); } finally { data = was; }
  }
  const patch = (make, done, id) => change("save", () => ({ patch: make() }), done, id);
  const drop = (key, value) => () => { if (drafts[key] === value) delete drafts[key]; };
  const settings = () => ({ ...DEFAULTS, ...(data?.plan?.settings || {}) });
  const editShot = (op, done) => change("edit", () => ({ op }), done);

  // ---------------------------------------------------------------- facts
  const plan = () => data?.plan || null;
  const shots = () => plan()?.shots || [];
  // the server looks for the files: videos the user deleted fix nothing
  const made = () => !!data?.fixed;
  // the size of a project is fixed from its first shot on, also while that is made
  const sized = () => made() || ["render", "upscale"].includes(job?.kind);
  const status = (id) => data?.status?.[id] || "missing";
  const approved = () => !!plan() && plan().approved != null && plan().approved === plan().revision;
  const number = (id) => shots().findIndex((s) => s.id === id) + 1;
  const todo = () => shots().filter((s) => ["missing", "hard"].includes(status(s.id)));
  const frames = () => Math.max(1, Math.round((plan()?.song?.duration || 0) * FPS));
  const modelsPicked = () => MODEL_KEYS.every((k) => settings()[k]);
  const shotWords = (s) => (plan().lyrics?.words || []).filter((w) => {
    const mid = (w.start + w.end) / 2 * FPS;
    return mid >= s.start && mid < s.end;
  }).map((w) => w.w).join(" ");
  const kindOf = (s) => s.sings ? (s.show_singer ? ["Singing", "sing"] : ["Voice only", "sing"])
    : s.show_singer ? ["Singer quiet", ""] : shotWords(s) ? ["Cutaway", "cutaway"] : ["Instrumental", "cutaway"];
  // another way of finding the voice was picked and Analyse has not run since
  const stemWaits = () => !!plan()?.analysis && ["separated", "file"].includes(plan().stem?.source) && !plan().stem?.samples;
  const needsVocalsModel = () => {
    const stem = plan()?.stem || {};
    return stem.source !== "file" && !(stem.source === "none" && stem.chosen) && !stem.samples
      && models.some((m) => m.id === "vocals" && !m.ready);
  };

  // ---- how long it will take, from the shots timed on this PC ----
  const rateKey = () => `h3mv-rate:${settings().width}x${settings().height}:${settings().steps}`;
  const storedRate = () => { try { return JSON.parse(localStorage.getItem(rateKey()) || "null"); } catch { return null; } };
  const sampledOf = (id) => (data?.layout || []).find((r) => r.id === id)?.sampled || 0;
  function record(id, seconds, clean) {
    const n = sampledOf(id);
    if (!n || !(seconds > 1) || (!clean && storedRate()?.clean)) return;
    try { localStorage.setItem(rateKey(), JSON.stringify({ rate: seconds / n, clean })); } catch { /* private window */ }
  }
  // called whenever the shot being rendered may have changed
  function track(over) {
    // a server that lists the running shots times each one itself ("seconds")
    if (job?.told) { seen = { shot: null, at: 0, clean: false }; return; }
    const shot = !over && job?.kind === "render" ? job.shot || null : null;
    if (shot === seen.shot) return;
    const now = Date.now();
    if (seen.shot && seen.timed) record(seen.shot, (now - seen.at) / 1000, seen.clean);
    // The first shot of a run also loads the models: a rough figure only.
    // After a page reload its start is not known at all, so it is not timed.
    seen = { shot, at: now, clean: !!seen.shot, timed: !!seen.shot || !!job?.own };
  }
  function rate() {
    const kept = storedRate()?.rate;
    if (kept) return kept;
    const list = Object.entries(data?.progress?.shots || {}).filter(([, m]) => m.at_time && m.sampled)
      .map(([, m]) => m).sort((a, b) => a.at_time - b.at_time);
    const gaps = list.slice(1).map((m, i) => (m.at_time - list[i].at_time) / m.sampled)
      .filter((v, i) => v > 0 && list[i + 1].at_time - list[i].at_time < 3600).sort((a, b) => a - b);
    return gaps.length ? gaps[Math.floor(gaps.length / 2)] : null;
  }
  function estimate() {
    const list = todo();
    const left = list.reduce((sum, s) => sum + sampledOf(s.id), 0);
    const r = rate();
    if (!r || !left) return null;
    // Only a time per shot is divided by the GPUs at work: the one worked out
    // from when shots finished already has their shared work in it.
    const n = job?.kind === "render" && storedRate()?.rate ? job.gpus || 1 : 1;
    if (n <= 1) return spell(r * left);
    // shots that carry on from each other are made one after the other
    let run = 0, longest = 0;
    for (const s of shots()) {
      run = (s.join === "continue" ? run : 0) + (list.includes(s) ? sampledOf(s.id) : 0);
      longest = Math.max(longest, run);
    }
    return spell(r * Math.max(left / n, longest));
  }

  // ---- the GPUs (ComfyUI-Distributed's workers) ----
  function choice() {
    try { picked = localStorage.getItem(GPU_KEY) || picked; } catch { /* private window */ }
    return picked === "this" ? "this" : "all";
  }
  function choosePick(value) {
    picked = value;
    try { localStorage.setItem(GPU_KEY, value); } catch { /* private window */ }
    render();
  }
  // asked once each time the Render step or the settings are opened, never while a job runs
  function checkGpus() {
    const want = !removed && ["render", "settings"].includes(step) && !job && plan() ? `${step}|${projectId}` : "";
    if (want === farm.for) return;
    farm.for = want;
    if (want) fetchGpus();
  }
  async function fetchGpus() {
    const id = projectId, asked = ++farm.seq;
    if (farm.project !== id) { farm.project = id; farm.answer = null; }
    farm.busy = true;                    // the answer can take 10 seconds
    let answer = null;                   // an older server has no such list: show nothing
    try { answer = await call(`${BASE}/gpus?id=${encodeURIComponent(id)}`); } catch { /* nothing to show */ }
    if (asked !== farm.seq) return;
    farm.answer = answer;
    farm.busy = false;
    if (!removed) render();
  }
  // ---- which shots are being made, and where ----
  const tryOf = (e) => `${e.shot}|${e.attempt ?? ""}`;
  // several GPUs, or one that is not this one: from then on the panel names them
  function spread(list) {
    const home = farm.answer?.gpus?.find((g) => g.id === "master")?.name;
    if (job.gpus > 1 || list.length > 1 || (home && list.some((e) => e.gpu && e.gpu !== home))) job.shared = true;
  }
  function runs() {
    if (!job) return [];
    if (Array.isArray(job.running)) return job.running.filter((e) => e && e.shot);
    // an older server says one shot at a time
    return job.shot ? [{ shot: job.shot, attempt: job.attempt, gpu: "", stage: job.stage, preview: job.preview }] : [];
  }
  // the running list of a status event
  function hear(list, detail) {
    job.heard = true;
    spread(list);
    // on one GPU the card stays until the next shot starts
    if (job.shared && detail.stage === "shot" && ["done", "dropped", "failed"].includes(detail.state)) (job.gone ||= new Set()).add(tryOf(detail));
    // an event sent late by another GPU does not bring a finished one back
    const now = list.filter((e) => !job.gone?.has(tryOf(e)));
    // no shot in the event: the job waits for a GPU, and the note says for which
    job.idle = detail.shot === null && !now.length ? detail.note || "" : "";
    if (now.length || job.shared || job.idle) job.running = now;
  }
  // "3 of 24 done, 2 GPUs working"
  const tally = () => (job?.shared && job.of && job.done != null
    ? `${job.done} of ${job.of} done${job.idle ? `. ${job.idle}` : job.gpus ? `, ${many(job.gpus, "GPU")} working` : ""}` : "");

  // ---------------------------------------------------------------- queueing
  function pathOf(graph, prefix, seenGraphs) {
    for (const n of graph?._nodes || graph?.nodes || []) {
      if (n === node) return prefix + n.id;
      if (n.subgraph && !seenGraphs.has(n.subgraph)) {
        seenGraphs.add(n.subgraph);
        const got = pathOf(n.subgraph, `${prefix}${n.id}:`, seenGraphs);
        if (got) return got;
      }
    }
    return null;
  }
  async function queueJob(kind, extra = {}) {
    if (job) return say("error", "Something is already running. Wait for it, or press Stop.");
    if (node.mode === 2 || node.mode === 4) return say("error", "This node is switched off (muted or bypassed). Switch it on first.");
    const mine = job = { request_id: newId(), kind, since: ++seq, queuing: true, own: true, waiting: true };
    notice = null; notes = [];
    seen = { shot: null, at: 0, clean: false };
    const before = failed;
    render();
    try {
      await line;                        // what you changed is saved first
      if (removed || job !== mine) return;
      if (failed !== before) {           // never run on what you did not mean
        job = null;
        return say("error", `Not started, because your last change was not saved. ${notice?.text || ""}`.trim());
      }
      const p = await app.graphToPrompt();
      const out = p?.output || {};
      const path = pathOf(app.rootGraph || app.graph, "", new Set()) || String(node.id);
      const key = out[path]?.class_type === NODE_ID ? path : null;
      if (!key) throw new Error("This node is not in the workflow that would run. Is it muted or bypassed?");
      // only this node and whatever is wired into it
      const keep = {}, wanted = [key];
      while (wanted.length) {
        const id = wanted.pop();
        if (keep[id] || !out[id]) continue;
        keep[id] = { ...out[id], inputs: { ...out[id].inputs } };
        for (const v of Object.values(keep[id].inputs)) if (Array.isArray(v) && v.length === 2) wanted.push(String(v[0]));
      }
      const sent = { kind, project: projectId, revision: data?.plan?.revision ?? null, request_id: mine.request_id,
        ...(["render", "upscale"].includes(kind) ? { gpus: choice() } : {}), ...extra };
      keep[key].inputs[WIDGET] = JSON.stringify({ version: 1, io_id: ensureIoId(), project: projectId, job: sent });
      if (job !== mine) return;          // Stop was pressed meanwhile
      const result = await api.queuePrompt(0, { output: keep, workflow: p.workflow });
      if (mine.cancelled && result?.prompt_id) {
        await api.fetchApi("/queue", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ delete: [result.prompt_id] }) });
        await api.fetchApi("/interrupt", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ prompt_id: result.prompt_id }) });
        return;
      }
      if (!result?.prompt_id) throw new Error("ComfyUI did not take the run.");
      if (Object.keys(result.node_errors || {}).length) throw new Error("ComfyUI says this node has an error.");
      if (job !== mine) return;          // it has already finished
      mine.prompt_id = result.prompt_id;
      mine.queuing = false;
      mine.since = ++seq;
      startPoll();
    } catch (e) {
      if (job !== mine) return;
      job = null;
      notice = { kind: "error", text: `Could not start: ${e?.response?.error?.message || e?.message || e}` };
    }
    if (!removed) render();
  }
  async function stopJob() {
    const running = job;
    if (!running) return;
    const id = running.prompt_id || data?.active?.prompt_id;
    if (!id) { running.cancelled = true; job = null; stopPoll(); return say("info", "Cancelled before it started."); }
    try {
      const q = await call("/queue");
      const waiting = (q.queue_pending || []).some((item) => item[1] === id);
      if (!waiting && !(q.queue_running || []).some((item) => item[1] === id)) {
        if (job === running) { job = null; stopPoll(); say("info", "That job has already ended."); load(); }
        return;
      }
      const r = await api.fetchApi(waiting ? "/queue" : "/interrupt", { method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(waiting ? { delete: [id] } : { prompt_id: id }) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      if (waiting && job === running) { job = null; stopPoll(); say("info", "Taken out of the queue before it started."); load(); }
      else say("info", "Stopping after the current step. Finished shots are kept.");
    } catch (e) { say("error", `Could not stop: ${e.message}`); }
  }
  function finish(detail) {
    const kind = detail.kind || job?.kind;
    ended = detail.request_id || job?.request_id || "";
    const error = detail.error || (detail.state === "error" ? "no reason was given." : "");
    if (!error && detail.state !== "stopped") track(true);
    seen = { shot: null, at: 0, clean: false };
    job = null;
    stopPoll();
    takes.clear();
    if (error) notice = { kind: "error", text: `${KIND[kind] || "The job"} did not finish: ${error}` };
    else if (detail.state === "stopped") notice = { kind: "info", text: "Stopped. Finished shots are kept." };
    else {
      notes = [].concat(detail.result?.notes || [], detail.result?.warnings || []);
      const bad = detail.result?.failed?.length || 0;
      const nothing = kind === "render" && detail.result?.made && !detail.result.made.length && !detail.result.skipped?.length;
      const first = bad ? `${(DONE[kind] || "Finished.").slice(0, -1)}, but ${many(bad, "shot")} failed. ${detail.result.made?.length || 0} of ${detail.result.of} done.`
        : nothing ? "Every shot was already rendered." : DONE[kind] || "Finished.";
      notice = { kind: bad ? "error" : "info", text: [first, ...notes].join("\n") };
    }
    render();
    load();
  }
  function onStatus({ detail }) {
    if (!detail || detail.stage === "idle") return;
    if (detail.io_id !== ioId && !(projectId && detail.project === projectId)) return;
    // this panel may have started it and moved on to another project since
    if (detail.project && detail.project !== projectId) return;
    if (!job) {
      if (detail.final) return void load();
      job = { request_id: detail.request_id, kind: detail.kind, prompt_id: detail.prompt_id, since: ++seq };
      startPoll();
    } else if (job.request_id && detail.request_id && detail.request_id !== job.request_id) return;
    if (detail.final) return finish(detail);
    job.prompt_id = detail.prompt_id || job.prompt_id;
    job.waiting = false;
    const list = Array.isArray(detail.running) ? detail.running : null;
    const seconds = Number(detail.seconds);
    if (list || seconds > 0) job.told = true;
    if (job.kind === "render" && detail.stage === "shot" && detail.state === "done" && seconds > 0) {
      // a GPU's first shot also loads the models: a rough figure only
      const gpu = detail.gpu || "";
      job.warm ||= new Set();
      record(detail.shot, seconds, job.warm.has(gpu));
      job.warm.add(gpu);
    }
    if (detail.state === "dropped" || detail.state === "failed") {
      seen = { shot: null, at: 0, clean: false };       // not a time to go by
      track();
      load();                            // the shot has a new seed, or its mark
    }
    for (const k of ["stage", "note", "fraction", "shot", "n", "of", "attempt", "preview", "done", "gpus", "left_out"]) {
      if (detail[k] !== undefined && detail[k] !== null) job[k] = detail[k];
    }
    if (list) hear(list, detail);
    track();
    render();
  }
  // ---- the shots being made, step by step (KJNodes' Model Preview Override) ----
  const cardKey = (e) => `${job.request_id}|${e.attempt || `u:${e.shot}`}`;
  function makeCard(key) {
    const el = document.createElement("div");
    el.className = "card live";
    el.dataset.card = key;
    el.innerHTML = `
      <div class="screen"><video data-livevideo muted loop autoplay playsinline hidden></video><img data-liveimg alt="" hidden><span class="dim" data-livewait></span></div>
      <div class="stack"><h3 data-livetitle></h3><span class="dim" data-livestep></span>
        <div class="bar wide" data-livebar><i></i></div>
        <div class="words" data-livewords></div>
        <div class="row" data-livebtns><button class="btn primary" data-act="live-again" title="Gives up this try and starts the same shot again with a new seed">Try a new seed</button>
          <button class="btn" data-act="live-skip" title="Gives up this shot and goes on with the next one. Render makes it later, with a new seed.">Skip this shot</button></div>
        <span class="dim small" data-liveask></span></div>`;
    el.querySelector("video").muted = true;
    return { key, el, shot: "", attempt: null, url: "", step: 0, total: 0, asked: "" };
  }
  function freeCard(card) {
    if (card.url) URL.revokeObjectURL(card.url);
    card.url = "";
    const video = card.el.querySelector("[data-livevideo]"), img = card.el.querySelector("[data-liveimg]");
    video.hidden = img.hidden = true;
    if (video.src) { video.removeAttribute("src"); video.load(); }
    img.removeAttribute("src");
    card.el.remove();
    lives.delete(card.key);
  }
  function clearLive() { for (const card of [...lives.values()]) freeCard(card); }
  function onPreview({ detail }) {
    const tag = `h3mv-${job?.request_id}-`, id = String(detail?.node_id ?? "");
    if (removed || job?.kind !== "render" || !id.startsWith(tag)) return;
    renderLive();                        // a new shot starts empty
    const card = lives.get(`${job.request_id}|${id.slice(tag.length)}`);
    if (!card) return;                   // a try that is over
    card.step = detail.step || 0;
    card.total = detail.total || 0;
    // step 0 is only noise
    if (card.step && detail.image) {
      const raw = Uint8Array.from(atob(detail.image), (c) => c.charCodeAt(0));
      const old = card.url, video = card.el.querySelector("[data-livevideo]"), img = card.el.querySelector("[data-liveimg]");
      const film = /^video\//.test(detail.mime || "");
      card.url = URL.createObjectURL(new Blob([raw], { type: detail.mime || "image/jpeg" }));
      video.hidden = !film; img.hidden = film;
      if (film) {
        const at = video.currentTime || 0;       // goes on where it was
        video.onloadedmetadata = () => { if (at < video.duration) video.currentTime = at; };
        video.src = card.url;
        video.play()?.catch(() => {});
      } else img.src = card.url;
      if (old) URL.revokeObjectURL(old);
    }
    renderLive();
  }
  function renderLive() {
    // an older server names no attempt: then there is nothing to show or drop.
    // An upscale has no tries; it gets cards only when it is shared.
    const list = job?.kind === "render" ? runs().filter((e) => e.attempt)
      : job?.kind === "upscale" && job.shared ? runs() : [];
    const keys = new Set(list.map(cardKey));
    for (const card of [...lives.values()]) if (!keys.has(card.key)) freeCard(card);
    const box = $("[data-live]");
    box.hidden = !list.length || !["shots", "render"].includes(step);
    box.classList.toggle("many", !!job?.shared);
    list.forEach((e, i) => {
      const key = cardKey(e);
      let card = lives.get(key);
      if (!card) lives.set(key, card = makeCard(key));
      // only moved when it must be: moving a video stops it
      if (box.children[i] !== card.el) {
        box.insertBefore(card.el, box.children[i] || null);
        const video = card.el.querySelector("video");
        if (video.src) video.play()?.catch(() => {});
      }
      paint(card, e);
    });
  }
  function paint(card, e) {
    card.shot = e.shot;
    card.attempt = e.attempt || null;
    const q = (sel) => card.el.querySelector(sel);
    const s = shots().find((x) => x.id === e.shot), no = number(e.shot) || "?", upscale = !card.attempt;
    const sampling = ["sample", "refine"].includes(e.stage);
    q("[data-livetitle]").textContent = job.shared && e.gpu ? `Shot ${no} on ${e.gpu}` : `Shot ${no} is being ${upscale ? "upscaled" : "rendered"}`;
    q("[data-livestep]").textContent = card.total && sampling
      ? `${e.stage === "refine" ? "Refining, step" : "Step"} ${card.step} of ${card.total}`
      : { save: "Saving", decode: "Making the video", upscale: "Upscaling" }[e.stage]
        || (job.shared && !STAGES.includes(e.stage) && e.note) || "Getting ready";
    const bar = q("[data-livebar]");
    bar.classList.toggle("busy", upscale);       // an upscale has no steps to count
    bar.firstElementChild.style.width = upscale ? "" : `${card.total ? Math.round(card.step / card.total * 100) : 0}%`;
    q("[data-livewords]").textContent = s ? shotWords(s) || s.action || "" : "";
    q(".screen").hidden = q("[data-livebtns]").hidden = upscale;
    const wait = q("[data-livewait]");
    wait.hidden = !!card.url;
    wait.textContent = e.preview ? "The picture appears after the first step"
      : "Install the KJNodes pack to see the shot while it is made";
    for (const b of card.el.querySelectorAll("button")) b.disabled = !!card.asked;
    q("[data-liveask]").textContent = card.asked === "again" ? "Starting over after the current step..."
      : card.asked === "skip" ? "Skipping after the current step..." : "";
  }
  async function dropShot(how, button) {
    const card = lives.get(button?.closest("[data-card]")?.dataset.card);
    if (job?.kind !== "render" || !card?.attempt || card.asked) return;
    card.asked = how;
    renderLive();
    try {
      await call(`${BASE}/drop`, { id: projectId, shot: card.shot, attempt: card.attempt, how });
    } catch (e) {
      card.asked = "";
      if (!removed && lives.get(card.key) === card) say("error", e.message);
    }
  }
  const mineRun = (detail) => job?.prompt_id && detail?.prompt_id === job.prompt_id;
  const onSuccess = ({ detail }) => { if (mineRun(detail)) finish({ kind: job.kind }); };
  const onError = ({ detail }) => { if (mineRun(detail)) finish({ kind: job.kind, error: detail.exception_message || "ComfyUI reported an error." }); };
  const onStopped = ({ detail }) => { if (mineRun(detail)) finish({ kind: job.kind, state: "stopped" }); };
  const onReconnect = () => {
    if (job) job.heard = false;          // events may have been missed
    load();
  };
  const onUp = () => {
    if (!pointerDown) return;
    pointerDown = false;
    // after the click this pointer-up belongs to
    if (pending) setTimeout(() => { pending = false; render(); });
  };

  // ---------------------------------------------------------------- drawing
  function renderHead() {
    const opts = [`<option value="">${projects.length || projectId ? "New project..." : "No project yet"}</option>`];
    const list = projects.some((p) => p.id === projectId) || !projectId ? projects
      : [{ id: projectId, name: plan()?.name || projectId }, ...projects];
    for (const p of list) opts.push(`<option value="${esc(p.id)}"${p.id === projectId ? " selected" : ""}>${esc(p.name || p.id)}</option>`);
    put(projectEl, opts.join(""));
    if (document.activeElement !== projectEl) projectEl.value = projectId;
    $('[data-act="delete"]').hidden = !projectId;
    $('[data-act="delete"]').disabled = !!job;
    $('[data-act="stop"]').hidden = !job;
    $("[data-jobline]").hidden = !job;
    $("[data-jobgap]").hidden = !!job;
    if (!job) return;
    const share = tally();
    const where = share || (job.kind === "render" && job.of ? `Shot ${job.n} of ${job.of}` : "");
    // a shared job's note is about one of its shots only
    $("[data-jobtext]").textContent = [KIND[job.kind] || "Working", where, (share ? "" : job.note) || (job.waiting ? "waiting its turn" : "")]
      .filter(Boolean).join(" · ");
    const bar = $("[data-jobbar]"), f = fraction();
    bar.classList.toggle("busy", f === null);
    bar.firstElementChild.style.width = f === null ? "" : `${Math.round(f * 100)}%`;
  }
  function fraction() {
    if (!job) return null;
    if (["render", "upscale"].includes(job.kind) && job.of && job.done != null) return Math.min(1, Math.max(0, job.done) / job.of);
    if (job.kind === "render" && job.of) return Math.min(1, Math.max(0, job.n - 1) / job.of);
    return Number.isFinite(job.fraction) ? Math.min(1, Math.max(0, job.fraction)) : null;
  }
  function stepDone(key) {
    if (!plan()) return false;
    if (key === "song") return !!plan().analysis;
    if (key === "cast") return !!plan().cast?.length || !!plan().style;
    if (key === "lyrics") return !!plan().lyrics?.text;
    if (key === "shots") return shots().length > 0;
    if (key === "approve") return approved();
    if (key === "render") return shots().length > 0 && shots().every((s) => ["done", "look"].includes(status(s.id)));
    return !!data.movies?.length;
  }
  // the one thing to do now
  function nextStep() {
    if (job) return { where: "", text: `${KIND[job.kind] || "Working"}. You can leave this open or close the page: ComfyUI keeps going.` };
    const need = models.filter((m) => !m.ready);
    if (!projectId) return { where: "song", text: need.length ? "Download the audio models once (below), then choose your song." : "Choose the song you want a music video for.", act: "choose-song", label: "Choose a song" };
    if (!plan()) return { where: "", text: "Opening the project..." };
    if (!plan().analysis || !shots().length) {
      if (needsVocalsModel()) return { where: "song", text: "Download the vocal separator on the Song step, then analyse the song.", act: "go:song", label: "Open Song" };
      return { where: "song", text: "Analyse the song: it finds the words and the beat and proposes the shots.", act: "analyse", label: "Analyse the song" };
    }
    if (stemWaits()) return { where: "song", text: "You changed how the voice is found. Analyse again so it is used.", act: "analyse", label: "Analyse again" };
    if (!modelsPicked()) return { where: "settings", text: "Pick your MiniMax H3 models once, so shots can be rendered.", act: "go:settings", label: "Open Settings" };
    if (!approved() && todo().length) {
      if (step === "cast") return { where: "lyrics", text: "Add pictures of your singer if you have them, then check the words.", act: "go:lyrics", label: "Check the lyrics" };
      if (step === "song" && !plan().cast?.length && !plan().style) return { where: "cast", text: "Add pictures of your singer and describe the look (both optional).", act: "go:cast", label: "Open Cast" };
      if (step === "song") return { where: "lyrics", text: "Check that the words are right.", act: "go:lyrics", label: "Check the lyrics" };
      if (step === "lyrics") return { where: "shots", text: "Correct any wrong words and save, then look through the shots.", act: "go:shots", label: "Open the shot list" };
      if (step === "approve") return { where: "approve", text: "Happy with the shot list? Approve it to unlock Render.", act: "approve", label: "Approve shot list" };
      return { where: "approve", text: "Look through the shots, change anything you like, then approve the list.", act: "go:approve", label: "Go to Approve" };
    }
    if (todo().length) return { where: "render", text: `${many(todo().length, "shot")} still to render. One press does them all.`, act: "render-all", label: "Render the song" };
    if (!data.movies?.length) return { where: "movie", text: "Every shot is rendered. Join them into one video.", act: "movie", label: "Make the movie" };
    return { where: "movie", text: "Your music video is ready. Change any shot and render it again if you like.", act: "go:movie", label: "Watch it" };
  }
  function renderSteps() {
    const next = nextStep();
    put(stepsEl, STEPS.map(([key, label], i) =>
      `<button class="step${step === key ? " on" : ""}${stepDone(key) ? " done" : ""}${next.where === key ? " next" : ""}" data-step="${key}"${step === key ? ' aria-current="step"' : ""}>`
      + `<span class="num">${stepDone(key) ? "&#10003;" : i + 1}</span>${label}</button>`).join("")
      + `<button class="step gear${step === "settings" ? " on" : ""}${next.where === "settings" ? " next" : ""}" data-step="settings" title="Models, size, speed and upscale">Settings</button>`);
    put(nextEl, `<b>Next</b><span>${esc(next.text)}</span>${next.act
      ? `<button class="btn primary" data-act="${next.act}">${esc(next.label)}</button>` : ""}`);
  }
  function renderBanner() {
    const trouble = data?.trouble?.length ? data.trouble.join("\n") : "";
    const left = !notice && !trouble && restored && plan() && boxes().length > 0;
    const show = notice || (trouble ? { kind: "error", text: trouble } : null)
      || (left ? { kind: "info", text: "What you typed last (style, cast or song times) is not saved yet." } : null);
    bannerEl.hidden = !show;
    if (!show) return;
    bannerEl.classList.toggle("info", show.kind === "info");
    put(bannerEl, `<span>${esc(show.text)}</span>${notice ? '<button class="btn sm" data-act="dismiss" title="Close this message">Close</button>' : ""}${left ? `<button class="btn sm" data-act="save-boxes"${writing()}>Save it</button>` : ""}`);
  }
  function render() {
    if (removed) return;
    if (pointerDown || drag) { pending = true; return; }
    checkGpus();
    renderHead();
    renderSteps();
    renderBanner();
    renderLive();
    let html;
    if (step === "settings" && plan()) html = settingsView();
    else if (step === "song") html = songView();
    else if (!projectId) html = emptyView("Choose a song first, on the Song step.", "go:song", "Open Song");
    else if (!plan()) html = emptyView("Opening the project...");
    else html = { cast: castView, lyrics: lyricsView, shots: shotsView, approve: approveView,
                  render: renderView, movie: movieView }[step]();
    put(viewEl, html);
    draw();
    if (step === "shots") loadTake();
  }
  const emptyView = (text, act, label) => `<div class="card"><p>${esc(text)}</p>${act
    ? `<div class="row"><button class="btn primary" data-act="${act}">${esc(label)}</button></div>` : ""}</div>`;
  const off = (busyKinds) => (job && (!busyKinds || busyKinds.includes(job.kind)) ? " disabled" : "");
  const writing = () => off(["analyse", "plan", "write"]);
  const jobBar = (kinds) => job && kinds.includes(job.kind)
    ? `<div class="bar wide${fraction() === null ? " busy" : ""}"><i style="${fraction() === null ? "" : `width:${Math.round(fraction() * 100)}%`}"></i></div>
       <p class="dim">${esc(tally() || job.note || KIND[job.kind])}</p>` : "";

  // ---- Song ----
  function modelsCard() {
    if (!models.length) return "";
    return `<div class="card"><h3>Audio models</h3><p class="dim small">Downloaded once, only when you press Download.</p>${models.map((m) =>
      `<div class="model"><div><b>${esc(m.label)}</b><div class="dim small">${bytes(m.size)} · licence ${esc(m.licence)}</div></div>${m.ready
        ? '<span class="ok">Ready</span>'
        : `<button class="btn sm primary" data-download="${esc(m.id)}"${off()} title="Downloads ${esc(bytes(m.size))} from huggingface.co">Download</button>`}</div>`).join("")}
      ${jobBar(["download"])}</div>`;
  }
  function songView() {
    if (!projectId) {
      return `<div class="drop" data-drop="song" data-act="choose-song"><b>Drop your song here</b>
          <span class="dim">WAV, MP3, FLAC, M4A or OGG. A copy goes into ComfyUI's input folder.</span>
          <button class="btn primary big" data-act="choose-song">Choose a song</button></div>
        <div class="cols c2">${projects.length ? `<div class="card"><h3>Or open a project</h3><div class="row">${projects.map((p) =>
          `<button class="btn" data-open="${esc(p.id)}">${esc(p.name || p.id)}</button>`).join("")}</div></div>` : ""}${modelsCard()}</div>`;
    }
    if (!plan()) return emptyView("Opening the project...");
    const s = plan().song || {}, stem = plan().stem || {};
    const source = stem.source === "file" ? "file" : stem.source === "none" && stem.chosen ? "none" : "separated";
    const radio = (value, title, sub) => `<label class="check"><input type="radio" name="stem-${esc(ioId)}" data-stem="${value}"${source === value ? " checked" : ""}${writing()}>
      <span><b>${title}</b><small>${sub}</small></span></label>`;
    return `<div class="cols c2"><div class="stack">
      <div class="card"><div class="row"><h3>Your song</h3><span class="dim">${esc(leaf(s.name))}${s.duration ? ` · ${clock(s.duration)}` : ""}</span></div>
        <canvas class="wave" data-wave title="Click to listen from there"></canvas>
        <div class="row"><button class="btn" data-act="play">${audio.paused ? "Play" : "Pause"}</button><span class="mono" data-clock>${clock(audio.currentTime)}</span>
          <span class="sp"></span><span class="dim">Use from</span>
          <input type="text" class="time" data-song="start" aria-label="Start time" value="${esc(drafts.start ?? clock((s.start || 0) / FPS))}"${writing()}>
          <span class="dim">to</span>
          <input type="text" class="time" data-song="end" aria-label="End time" value="${esc(drafts.end ?? clock((s.end || frames()) / FPS))}"${writing()}>
          <button class="btn sm" data-act="whole"${writing()}>Whole song</button></div>
        <p class="dim small">Only this part of the song becomes the video. Write times as 1:05.5.</p></div>
      <div class="card"><h3>${plan().analysis ? "Analysed" : "Analyse the song"}</h3>
        <p class="dim">Separates the voice, writes down the words, finds the beat and proposes a shot list. It takes a few minutes.</p>
        ${jobBar(["analyse"])}
        <div class="row"><button class="btn primary big" data-act="analyse"${off()}>${plan().analysis ? "Analyse again" : "Analyse the song"}</button>
          ${plan().analysis ? `<span class="ok">${Math.round(plan().analysis.tempo || 0)} beats a minute · ${many(shots().length, "shot")}</span>` : ""}</div></div>
    </div><div class="stack">
      <div class="card"><h3>The voice on its own</h3><p class="dim small">The singer's lips follow this.</p>
        ${radio("separated", "Separate it automatically (recommended)", "Needs the vocal separator model.")}
        ${radio("file", "I have my own vocals file", source === "file" && stem.name ? esc(leaf(stem.name)) : "The same recording, voice only.")}
        ${source === "file" ? `<div class="row"><button class="btn sm" data-act="choose-stem"${writing()}>Choose another file</button></div>` : ""}
        ${radio("none", "Use the whole music", "No separation. The lips may follow the music too.")}
        ${stemWaits() ? '<p class="warn small">Press Analyse again so this choice is used.</p>' : ""}</div>
      ${modelsCard()}
    </div></div>`;
  }

  // ---- Cast ----
  function castView() {
    const cast = plan().cast || [], s = settings();
    const field = (i, key, label, placeholder) => `<label class="field"><span>${label}</span>
      <input type="text" data-cast="${key}" data-i="${i}" value="${esc(drafts[`cast:${i}:${key}`] ?? cast[i][key] ?? "")}" placeholder="${placeholder}"${writing()}></label>`;
    return `<div class="cols c2"><div class="card">
      <h3>Cast and places</h3><p class="dim">Pictures of who sings and where it happens. Optional: without pictures H3 invents them.</p>
      ${cast.length ? `<div class="cast">${cast.map((c, i) => `<div class="person">
        <img src="${esc(inputURL(c.name))}" alt="${esc(c.who || leaf(c.name))}">
        <label class="field"><span>This picture is</span><select data-cast="role" data-i="${i}"${writing()}>
          <option value="performer"${c.role !== "scene" ? " selected" : ""}>A person who sings or plays</option>
          <option value="scene"${c.role === "scene" ? " selected" : ""}>A place or a look</option></select></label>
        ${field(i, "who", "Who or what", "Ann, the lead singer")}
        ${field(i, "note", "Note", "red jacket, silver hair")}
        <button class="btn sm danger" data-uncast="${i}"${writing()}>Remove</button></div>`).join("")}</div>` : ""}
      <div class="drop slim" data-drop="cast"><span class="dim">Drop pictures here, or</span>
        <button class="btn" data-act="add-cast"${writing()}>Add pictures</button></div></div>
    <div class="stack"><div class="card"><h3>Style of the video</h3>
        <textarea rows="5" data-text="style" aria-label="Style of the video" placeholder="Example: a neon city at night in the rain, 35mm film, slow camera moves"${writing()}>${esc(drafts.style ?? plan().style ?? "")}</textarea>
        <label class="field" title="Roughly how long a shot lasts before the picture cuts"><span>Cutting pace</span><select data-set="pace"${writing()}>
          ${[["slow", "Slow, about 8 seconds a shot"], ["medium", "Medium, about 5 seconds"], ["fast", "Fast, about 3 seconds"]]
            .map(([v, l]) => `<option value="${v}"${s.pace === v ? " selected" : ""}>${l}</option>`).join("")}</select></label>
        ${check("cutaways", "Cut away from the singer now and then", "Some sung lines play over other pictures.")}
        ${check("use_llm", "Write shot ideas with your LLM", "Uses the LLM set up in Nexus. If that is an online service, your lyrics are sent to it. Off: built-in ideas.")}
        <p class="dim small">Pace and cutaways take effect when you press "Rebuild shot list" on the Shot list step.</p>
      </div></div></div>`;
  }
  const check = (key, title, sub, disabled = writing()) => `<label class="check"><input type="checkbox" data-set="${key}"${settings()[key] ? " checked" : ""}${disabled}>
    <span><b>${title}</b>${sub ? `<small>${sub}</small>` : ""}</span></label>`;

  // Which card holds the text encoder and the VAEs. spec.cards: the cards
  // ComfyUI sees; a saved one that is not there stays chosen
  function cardFields(spec) {
    const cards = spec.cards;
    if (!Array.isArray(cards)) return "";
    const s = settings();
    const found = (id) => cards.find((c) => c.id === id);
    const lost = (key) => s[key] && !found(s[key]);
    const text = (c) => `${c.name}, ${Math.round(c.gb)} GB${cards.filter((o) => o.name === c.name).length > 1 ? ` (…${String(c.id).slice(-4)})` : ""}`;
    const note = (label) => `<p class="warn small">${label}: not found; the main card is used.</p>`;
    const names = { text_encoder_gpu: "Text encoder on", vae_gpu: "VAEs on" };
    if (cards.length < 2) {
      const gone = Object.keys(names).filter(lost).map((k) => note(names[k])).join("");
      return (cards.length || gone ? '<span class="dim small">Start ComfyUI so that it sees both graphics cards to put the text encoder or VAEs on the second one. See the README.</span>' : "") + gone;
    }
    const main = cards.find((c) => c.main);
    const field = (key, extra) => {
      const value = lost(key) ? String(s[key]) : found(s[key]) && !found(s[key]).main ? s[key] : "";
      const opts = [["", main ? `Main card (${text(main)})` : "Main card"],
        ...cards.filter((c) => !c.main).map((c) => [c.id, text(c)]),
        ...(lost(key) ? [[s[key], "Saved card (not found)"]] : [])];
      return `<label class="field"><span>${names[key]}</span><select data-set="${key}"${writing()}>${opts.map(([v, l]) =>
        `<option value="${esc(v)}"${String(v) === value ? " selected" : ""}>${esc(l)}</option>`).join("")}</select></label>${
        extra}${lost(key) ? note(names[key]) : ""}`;
    };
    const gguf = String(s.clip_file || "").toLowerCase().endsWith(".gguf")
      ? '<span class="dim small">A GGUF text encoder stays on the main card.</span>' : "";
    return field("text_encoder_gpu", gguf) + field("vae_gpu", "");
  }

  // A video model and a text encoder of its own for each worker: another
  // quant for a smaller card. Names and lists come from other computers.
  const ownFiles = (id) => {
    const every = settings().gpu_models || {};
    return Object.hasOwn(every, id) ? every[id] || {} : {};
  };
  function gpuModels() {
    // the rows without lists are this PC and what Distributed itself reports
    const got = farm.project === projectId ? farm.answer?.gpus || [] : [];
    const workers = got.filter((g) => Array.isArray(g.models) && Array.isArray(g.clips))
      .filter((g) => g.state !== "offline" || Object.keys(ownFiles(g.id)).length);
    if (!workers.length) return "";
    const s = settings();
    const field = (g, key, label, names) => {
      const value = ownFiles(g.id)[key] || "";
      const answered = g.models.length || g.clips.length;     // else nobody knows whether it is there
      const opts = [["", `Same as this PC (${leaf(s[key]) || "none picked"})`], ...names.map((n) => [n, n]),
        ...(value && !names.includes(value) ? [[value, answered ? `${value} (not found)` : value]] : [])];
      return `<label class="field"><span>${label}</span><select data-own="${key}" data-worker="${esc(g.id)}"${writing()}>${opts.map(([v, l]) =>
        `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(l)}</option>`).join("")}</select></label>`;
    };
    return `${workers.map((g) => `<div class="stack" data-gpumodels><b class="why">${esc(g.name)}</b><div class="grid2">${
      field(g, "model_file", "Video model", g.models)}${field(g, "clip_file", "Text encoder", g.clips)}</div></div>`).join("")}
      <span class="dim small">Use another quant of the same model. A different finetune would make shots look different.</span>`;
  }

  // ---- Settings ----
  function select(key, label, options, tip = "", disabled = writing()) {
    const value = String(settings()[key] ?? "");
    const opts = options.map((o) => (Array.isArray(o) ? o : [o, o]));
    if (value && !opts.some(([v]) => String(v) === value)) opts.unshift([value, `${value} (not found)`]);
    return `<label class="field" title="${esc(tip)}"><span>${label}</span><select data-set="${key}"${disabled}>${opts.map(([v, l]) =>
      `<option value="${esc(v)}"${String(v) === value ? " selected" : ""}>${esc(l)}</option>`).join("")}</select></label>`;
  }
  const num = (key, label, tip = "", step_ = 1, disabled = writing()) => `<label class="field" title="${esc(tip)}"><span>${label}</span>
    <input type="number" step="${step_}" data-set="${key}" value="${esc(settings()[key])}"${disabled}></label>`;
  function settingsView() {
    if (!lists) return emptyView("Reading the model folders...");
    const s = settings(), spec = lists.spec || {}, fixed = sized() ? " disabled" : writing();
    const pick = (l) => [["", "Pick one"], ...(l || [])];
    const lengths = [];
    for (let n = 56; n <= 362; n += 17) lengths.push([n, `${(n / FPS).toFixed(1)} s`]);
    const nexus = findNexus();
    return `${nexus ? `<div class="row"><button class="btn" data-act="copy-nexus"${writing()}>Copy the settings of your Nexus node</button>
        <span class="dim">Models, LoRAs, size, sampling and upscale.</span></div>` : ""}
    <div class="cols c3">
      <div class="card"><h3>Models</h3>
        ${select("source_type", "Model type", [["diffusion", "Diffusion"], ["gguf", "GGUF"]])}
        ${select("model_file", "H3 model", pick(s.source_type === "gguf" ? lists.gguf : lists.diffusion))}
        ${select("clip_file", "Text encoder", pick(lists.clip))}
        ${select("vae_file", "Video VAE", pick(lists.vae))}
        ${select("vae_audio_file", "Audio VAE", pick(lists.vae))}
        ${cardFields(spec)}
        ${check("clear_card", "Clear the main card between steps", settings().clear_card === false
          ? "Off: the H3 model stays on the main card. Best with the text encoder and VAEs on a second card."
          : "Turn off to keep the H3 model on the main card, when a second card holds the text encoder and VAEs.")}
        ${gpuModels()}
        <span class="dim small">LoRAs</span>
        ${(s.loras || []).map((l, i) => `<div class="row" style="flex-wrap:nowrap"><select data-lora="${i}" aria-label="LoRA"${writing()}>${pick(lists.loras).concat(
          l.name && !(lists.loras || []).includes(l.name) ? [[l.name, `${l.name} (not found)`]] : []).map((o) => {
            const [v, label] = Array.isArray(o) ? o : [o, o];
            return `<option value="${esc(v)}"${v === l.name ? " selected" : ""}>${esc(label)}</option>`; }).join("")}</select>
          <input type="number" step="0.05" style="width:74px" title="Strength" aria-label="LoRA strength" data-strength="${i}" value="${esc(l.strength_model ?? 1)}"${writing()}>
          <button class="btn sm" data-unlora="${i}"${writing()}>Remove</button></div>`).join("")}
        <div class="row"><button class="btn sm" data-act="add-lora"${writing()}>Add a LoRA</button>
          <button class="btn sm" data-act="refresh-lists" title="Read the model folders again">Refresh lists</button></div>
        ${(spec.model_patches || []).filter((p) => !p.required && !p.customizable).map((p) => {
          const cur = (s.patches || {})[p.id] || {};
          const on = typeof cur.enabled === "boolean" ? cur.enabled : p.default_enabled !== false;
          const why = !on ? "" : lists.installed?.[p.node] === false ? `${p.label} is not installed, so it is skipped.`
            : p.samplers?.length && !p.samplers.includes(s.sampler_name) ? `${p.label} does nothing with the ${s.sampler_name} sampler. Choose ${p.samplers.join(" or ")}.` : "";
          return `<label class="check" title="${esc(p.note)}"><input type="checkbox" data-ptoggle="${esc(p.id)}"${on ? " checked" : ""}${writing()}><span><b>${esc(p.label)}</b></span></label>${why ? `<p class="warn small">${esc(why)}</p>` : ""}`;
        }).join("")}
      </div>
      <div class="card"><h3>Picture and sampling</h3>
        ${made() ? '<p class="warn small">Size, overlap and Geiru drop are fixed: shots are already rendered. Make a new project to change them, or delete this project\u2019s videos and refresh the page.</p>'
          : sized() ? '<p class="warn small">Size, overlap and Geiru drop cannot change while shots are being made.</p>' : ""}
        <div class="grid2">${num("width", "Width", "A multiple of 32", 32, fixed)}${num("height", "Height", "A multiple of 32", 32, fixed)}</div>
        <div class="grid2">${num("steps", "Steps")}${num("seed", "Seed", "The same seed and settings give the same video")}</div>
        ${select("sampler_name", "Sampler", spec.samplers || [s.sampler_name])}
        ${select("scheduler", "Scheduler", spec.schedulers || [s.scheduler])}
        ${select("context_length", "Overlap of continued shots", (spec.hold?.windows || [5, 22, 39, 56]).map((v) => [v, `${v} frames`]), "How much of the shot before is held when a shot continues it", fixed)}
        ${select("memory", "Graphics card memory", (spec.memory?.classes || ["auto", "8", "16", "24", "32"]).map((v) => [v, v === "auto" ? "Auto" : `${v} GB`]))}
        ${check("geiru_drop", "Geiru drop", "Remakes each shot's last 17 frames in the next one.", fixed)}
        ${check("lr_refine", "Refine each clip", "A short second pass for a cleaner picture.")}
        <div class="grid2">${num("lr_start_noise", "Refine noise %")}${num("lr_refine_steps", "Refine steps")}</div>
        ${num("dense_after", "Dense frames after a join", "Sparse Attention only")}
      </div>
      <div class="stack"><div class="card"><h3>Shot length</h3>
        <div class="grid2">${select("min_frames", "Shortest render", lengths, "H3 is trained on 5 seconds and longer")}
          ${select("max_frames", "Longest render", lengths, "Longer lines are split into continued shots")}</div></div>
      <div class="card"><h3>Upscale</h3>
        ${select("upscale_model", "Upscale model", pick(lists.upscale_models))}
        <div class="grid2">${select("scale", "Scale", spec.upscale?.scales || ["1x", "1.5x", "2x", "3x", "4x", "Custom"])}${num("custom_scale", "Custom scale", "", 0.1)}</div>
        <div class="grid2">${select("frame_rate", "Frames a second", spec.upscale?.rates || ["24", "48"])}${select("smooth_model", "Smoothing model", [["", "None"], ...(lists.smooth_models || [])], "Needed for 48")}</div>
        ${check("refine", "Refine while upscaling", "")}
        ${select("upscale_mode", "Upscale mode", spec.upscale?.modes || ["Refine", "Reference"], "Reference redraws much more, with the low-res shot guiding it. It is slower and may come out slightly darker")}
        <div class="grid3">${s.upscale_mode === "Reference" ? num("reference_noise", "Noise %") + num("reference_steps", "Steps") : num("start_noise", "Noise %") + num("upscale_steps", "Steps")}${num("token_budget", "Tile budget")}</div>
        <div class="grid3">${select("codec", "Codec", spec.upscale?.codecs || ["H.264", "H.265", "ProRes"])}${num("crf", "Quality (CRF)", "Lower is better and bigger")}${select("encoder_speed", "Encoder speed", spec.upscale?.speeds || ["slow"])}</div>
        ${check("keep_frames", "Keep upscaled frames", "")}
        <div class="grid2">${check("sharpen", "Sharpen", "")}${num("sharpen_amount", "Amount", "", 0.05)}</div>
      </div></div>
    </div>`;
  }
  function findNexus() {
    return (app.graph?._nodes || []).find((n) => n.comfyClass === NEXUS_ID || n.type === NEXUS_ID) || null;
  }
  function copyNexus() {
    let st;
    try {
      const w = findNexus().widgets.find((x) => x.name === "nexus_ui");
      st = JSON.parse(w.value ?? w.options.getValue()).execState;
    } catch { return say("error", "Could not read the Nexus node's settings."); }
    const got = {};
    for (const key of Object.keys(DEFAULTS)) {
      if (OWN_ONLY.includes(key) || st?.[key] === undefined || (sized() && FIXED.includes(key))) continue;
      got[key] = st[key];
    }
    patch(() => ({ settings: got }), () => { notice = { kind: "info", text: "Copied the Nexus node's settings." }; });
  }

  // ---- Lyrics ----
  function lyricsView() {
    const ly = plan().lyrics || {}, lines = ly.lines || [];
    const dirty = drafts.lyrics !== undefined && drafts.lyrics !== (ly.text || "")
      || drafts.language !== undefined && drafts.language !== (ly.language || "en");
    return `<div class="cols c2"><div class="card"><h3>Lyrics</h3>
      <p class="dim">One sung line per line. Fix any wrong words, then save. A time like [00:12.50] in front of a line pins it there, and a name like "Ann:" says who sings.</p>
      <textarea class="lyrics" data-draft="lyrics" aria-label="Lyrics" spellcheck="true" placeholder="${plan().analysis
        ? "No words were found. Type or paste the lyrics here."
        : "Analyse the song and the words appear here. Or paste your own now, with [mm:ss.xx] times if you have them."}"${writing()}>${esc(drafts.lyrics ?? ly.text ?? "")}</textarea>
      <div class="row"><span class="dim">Language code</span><input type="text" data-draft="language" aria-label="Language code" style="width:70px" maxlength="3" value="${esc(drafts.language ?? ly.language ?? "en")}" title="en, fr, ja ...">
        <span class="sp"></span><span class="warn" data-dirty="lyrics"${dirty ? "" : " hidden"}>Not saved yet</span>
        <button class="btn" data-act="lyrics-undo">Undo changes</button>
        <button class="btn primary" data-act="lyrics-save"${writing()}>Save lyrics</button></div></div>
    <div class="card"><h3>When each line is sung</h3>${lines.length ? `<p class="dim small">Click a line to hear it.</p><div class="lines" data-scroll="lines">${lines.map((l) =>
      `<button class="line" data-at="${Number(l.start) || 0}" data-to="${Number(l.end) || 0}"><span class="mono">${clock(l.start)}</span>
        <span>${l.singer ? `<b>${esc(l.singer)}:</b> ` : ""}${esc(l.text)}</span></button>`).join("")}</div>`
      : '<p class="dim">No lines yet.</p>'}</div></div>`;
  }

  // ---- Shot list ----
  function shotsView() {
    if (!shots().length) {
      return `<div class="card"><p>There is no shot list yet. Analyse the song first.</p><div class="row">
        <button class="btn primary" data-act="analyse"${off()}>Analyse the song</button>
        ${plan().analysis ? `<button class="btn" data-act="rebuild"${writing()}>Make the shot list</button>` : ""}</div>${jobBar(["analyse", "plan"])}</div>`;
    }
    const sel = shots().find((s) => s.id === shotId) || shots()[0];
    const index = number(sel.id) - 1;
    return `<div class="row">
        <button class="btn" data-act="play">${audio.paused ? "Play" : "Pause"}</button>
        <button class="btn" data-act="play-shot" title="Listen to the selected shot">Play this shot</button>
        <span class="mono" data-clock>${clock(audio.currentTime)}</span>
        <button class="btn" data-act="split"${writing()} title="Click the song where the new cut should be, then press this">Split at the playhead</button>
        <button class="btn" data-act="merge"${index < 1 ? " disabled" : writing()} title="Joins the selected shot onto the one before it">Merge with the one before</button>
        <span class="sp"></span><span class="dim">Bar starts</span>
        <button class="btn sm" data-beat="-1"${writing()} title="The strong beat is one beat earlier">Earlier</button>
        <button class="btn sm" data-beat="1"${writing()} title="The strong beat is one beat later">Later</button>
        <label class="row"><span class="dim">Zoom</span><select data-zoom style="width:66px">${[1, 2, 4, 8].map((z) =>
          `<option value="${z}"${z === zoom ? " selected" : ""}>${z}x</option>`).join("")}</select></label>
        <button class="btn" data-act="rebuild"${writing()} title="Makes the shot list again from the lyrics, beats and pace">Rebuild shot list</button>
      </div>
      <div class="timeline" data-scroll="timeline"><canvas data-timeline title="Click a shot to select it. Drag the edge between two shots to move the cut; it snaps to the beat."></canvas></div>
      <div class="shots"><div class="card" data-scroll="table"><table>
          <thead><tr><th>#</th><th>Starts</th><th>Length</th><th>Join</th><th>Kind</th><th>Words</th><th>Video</th></tr></thead>
          <tbody>${shots().map((s, i) => {
            const [kind, cls] = kindOf(s), st = status(s.id), words = shotWords(s);
            return `<tr data-shot="${esc(s.id)}"${s.id === sel.id ? ' class="on" tabindex="0" aria-current="true"' : ' tabindex="-1"'}>
              <td class="mono">${i + 1}</td><td class="mono">${clock(s.start / FPS)}</td><td class="mono">${((s.end - s.start) / FPS).toFixed(1)} s</td>
              <td>${s.join === "continue" ? "Carries on" : "Cut"}</td><td><span class="chip ${cls}">${kind}</span></td>
              <td class="words" title="${esc(words)}">${words ? esc(words) : '<span class="dim">no words</span>'}</td>
              <td><span class="chip ${st}" title="${STATUS[st]?.[1] || ""}">${STATUS[st]?.[0] || esc(st)}</span></td></tr>`;
          }).join("")}</tbody></table></div>
        <div class="card editor" data-scroll="editor">${editor(sel, index)}</div></div>`;
  }
  const value = (s, key) => drafts[`shot:${s.id}:${key}`] ?? s[key] ?? "";
  const unsaved = (id) => Object.keys(drafts).some((k) => k.startsWith(`shot:${id}:`));
  function editor(s, index) {
    const st = status(s.id);
    const problems = (data.problems || []).filter((p) => p.shot === s.id);
    const singers = (plan().cast || []).filter((c) => c.role !== "scene").map((c) => c.who).filter(Boolean);
    const text = (key, label, placeholder) => `<label class="field"><span>${label}</span>
      <input type="text" data-shotf="${key}" value="${esc(value(s, key))}" placeholder="${placeholder}"${writing()}></label>`;
    const box = (key, label, tip) => `<label class="check" title="${tip}"><input type="checkbox" data-shotf="${key}"${s[key] ? " checked" : ""}${writing()}><span>${label}</span></label>`;
    const take = takes.get(takeKey(s.id));
    return `<div class="row"><h3>Shot ${index + 1}</h3><span class="dim mono">${clock(s.start / FPS)} to ${clock(s.end / FPS)} · ${((s.end - s.start) / FPS).toFixed(1)} s</span>
        <span class="sp"></span><span class="chip ${st}">${STATUS[st]?.[0] || esc(st)}</span></div>
      ${problems.map((p) => `<p class="warn">${esc(p.text)}</p>`).join("")}
      <div class="grid2">
        <label class="field" title="Cut: a new picture. Carry on: the camera keeps rolling from the shot before."><span>How it starts</span>
          <select data-shotf="join"${index === 0 ? " disabled" : writing()}>
            <option value="cut"${s.join !== "continue" ? " selected" : ""}>Cut to a new picture</option>
            <option value="continue"${s.join === "continue" ? " selected" : ""}>Carry on from the shot before</option></select></label>
        <label class="field" title="What H3 listens to while it makes this shot. The finished movie always plays your song."><span>H3 listens to</span>
          <select data-shotf="sound"${writing()}>${SOUND.map(([v, l]) => `<option value="${v}"${(s.sound || "auto") === v ? " selected" : ""}>${l}</option>`).join("")}</select></label>
      </div>
      <div class="row">${box("sings", "Sings the words", "The mouth follows the lyrics in this shot")}${box("show_singer", "Singer on screen", "Off: a picture of something else")}
        <span class="sp"></span><input type="text" data-shotf="singer" list="mv-singers-${esc(ioId)}" value="${esc(value(s, "singer"))}" placeholder="Who sings" aria-label="Who sings" style="width:150px"${writing()}>
        <datalist id="mv-singers-${esc(ioId)}">${singers.map((w) => `<option value="${esc(w)}"></option>`).join("")}</datalist></div>
      ${text("setting", "Place", "a rooftop at dusk")}${text("action", "What happens", "she walks toward the camera")}${text("camera", "Camera", "slow push in")}
      <label class="field"><span>Prompt sent to H3${s.prompt_edited ? " (your own text)" : ""}</span>
        <textarea rows="5" data-shotf="prompt"${writing()}>${esc(value(s, "prompt"))}</textarea></label>
      <div class="row"><button class="btn primary" data-act="shot-save"${writing()}>Save shot</button>
        <span class="warn" data-dirty="shot"${unsaved(s.id) ? "" : " hidden"}>Not saved yet</span>
        <span class="sp"></span>
        ${s.prompt_edited ? `<button class="btn sm" data-act="auto-prompt"${writing()} title="Throw away your own text and write the prompt from the fields above">Back to automatic prompt</button>` : ""}
        <button class="btn sm" data-act="ideas"${off()} title="Writes a new place, action and camera for this shot">New ideas</button>
        <button class="btn sm" data-redo="${esc(s.id)}"${off()}>${st === "missing" ? "Render this shot" : "Render a new take"}</button></div>
      ${take && !job ? `<video controls preload="metadata" src="${esc(take)}"></video>` : ""}`;
  }
  const takeKey = (id) => `${id}|${data?.progress?.shots?.[id]?.take ?? ""}`;
  // the selected shot's video, from Nexus's takes
  async function loadTake() {
    const row = (data?.layout || []).find((r) => r.id === shotId);
    const key = takeKey(shotId);
    if (job || !row || status(shotId) === "missing" || takes.has(key)) return;
    takes.set(key, null);
    try {
      const got = await call(`${NEXUS}/takes?chain=${encodeURIComponent(row.chain)}&clip=${row.clip}`);
      const take = (got.takes || []).find((t) => t.take === got.picked);
      if (!take || removed) return;
      takes.set(key, viewURL(take));
      render();
    } catch { takes.delete(key); }
  }

  // ---- Approve ----
  function approveView() {
    if (!shots().length) return emptyView("There is no shot list to approve yet.", "go:song", "Open Song");
    const cost = data.cost || {}, left = todo().length;
    const tile = (big, small, tip = "") => `<div class="tile" title="${tip}"><b>${big}</b><span>${small}</span></div>`;
    const time = !left ? "All done" : estimate() ?? "Not timed yet";
    const problems = data.problems || [];
    const edits = shots().filter((s) => unsaved(s.id)).map((s) => number(s.id));
    return `<div class="tiles">
        ${tile(cost.shots ?? shots().length, "shots")}
        ${tile(cost.kept_frames != null ? clock(cost.kept_frames / FPS) : "-", "of video you keep")}
        ${tile(cost.sampled_frames != null ? clock(cost.sampled_frames / FPS) : "-", "rendered by H3", "H3 renders a little more than it keeps: overlaps and fixed lengths are trimmed off")}
        ${tile(esc(time), !left ? "nothing left to render" : estimate() ? `to render the ${many(left, "shot")} left` : "an estimate appears after the first shot")}
      </div>
      ${problems.length ? `<div class="card"><h3 class="warn">Worth a look first</h3><ul>${problems.map((p) =>
        `<li>${number(p.shot) ? `<button class="btn sm" data-goshot="${esc(p.shot)}">Shot ${number(p.shot)}</button> ` : ""}${esc(p.text)}</li>`).join("")}</ul></div>` : ""}
      <div class="card"><h3>${approved() ? "Approved" : "Approve the shot list"}</h3>
        <p class="dim">${approved()
          ? "This list is approved. If you change shots, lyrics, cast or style, approve it again."
          : "Approving means: render these shots, with these words, pictures and style."}</p>
        ${edits.length ? `<p class="warn">Shot ${edits.join(", ")} has changes that are not saved yet. Approving saves them first.</p>` : ""}
        ${modelsPicked() ? "" : '<p class="warn">No H3 models are picked yet. Open Settings before rendering.</p>'}
        <div class="row"><button class="btn primary big" data-act="approve"${approved() ? " disabled" : writing()}>${approved() ? "Approved &#10003;" : "Approve shot list"}</button>
          ${approved() ? '<button class="btn" data-act="go:render">Go to Render</button>' : ""}</div></div>`;
  }

  // ---- Render ----
  // while a job runs: the workers it does without at the moment
  function leftOut() {
    const list = ["render", "upscale"].includes(job?.kind) && Array.isArray(job.left_out) ? job.left_out : [];
    return list.length ? `<p class="dim small why">Not used right now: ${list.map((w) => `${esc(w.name)} (${esc(w.why)})`).join("; ")}</p>` : "";
  }
  function gpuRow() {
    if (job) return leftOut();
    const got = farm.answer, checking = farm.busy ? '<p class="dim small">GPUs: Checking...</p>' : "";
    if (!got) return checking;
    if (!got.installed) return '<p class="dim small">With ComfyUI-Distributed installed, several GPUs can share the shots.</p>';
    const list = got.gpus || [];
    if (!list.some((g) => g.id !== "master")) return checking;
    const only = choice() === "this";
    const chip = (g) => {
      const [word, look] = GPU_STATE[g.state] || GPU_STATE.out;
      return `<span class="chip gpu ${look}${only && g.id !== "master" ? " off" : ""}" title="${esc(g.why || "")}">${esc(g.name)} · ${word}</span>`;
    };
    const side = (value, label, title) => `<button class="btn sm${(value === "this") === only ? " on" : ""}" data-pick="${value}" aria-pressed="${(value === "this") === only}" title="${title}">${label}</button>`;
    return `<div class="row"><b>GPUs</b>${list.map(chip).join("")}
        <button class="btn sm" data-act="gpus-refresh" title="Ask every GPU again"${farm.busy ? " disabled" : ""}>Refresh</button>
        ${farm.busy ? '<span class="dim small">Checking...</span>' : ""}<span class="sp"></span>
        <span class="seg" role="group" aria-label="Which GPUs make the shots">${side("all", "All GPUs", "Render and upscale share the shots between the GPUs")}${side("this", "Only this one", "Only this ComfyUI renders and upscales")}</span></div>
      ${list.filter((g) => g.why).map((g) => `<p class="small why ${g.state === "out" ? "warn" : "dim"}">${esc(g.name)}: ${esc(g.why)}</p>`).join("")}`;
  }
  function renderView() {
    if (!shots().length) return emptyView("There is nothing to render yet.", "go:song", "Open Song");
    const count = (name) => shots().filter((s) => status(s.id) === name).length;
    const left = todo().length, changed = left + count("look"), ready = shots().length - left;
    const last = data.progress?.last_error, failed = data.progress?.failed || {};
    const gate = approved() ? "" : " disabled";
    // a shared upscale marks its shots too
    const making = job?.kind === "render" || (job?.kind === "upscale" && job.shared) ? runs() : [];
    return `<div class="card">
        ${approved() ? "" : '<div class="row"><span class="warn">Approve the shot list first, then render.</span><button class="btn sm" data-act="go:approve">Go to Approve</button></div>'}
        <div class="row">
          <button class="btn primary big" data-act="render-all"${gate || (!left ? " disabled" : off())} title="Renders every shot that is missing or has to be made again">${left ? `Render ${many(left, "shot")}` : "Every shot is rendered"}</button>
          <button class="btn" data-act="render-changed"${gate || (!count("look") ? " disabled" : off())} title="Also renders shots whose prompt, models or pictures changed">${count("look") ? `Render ${many(changed, "shot")}, changed ones too` : "No changed shots"}</button>
          <button class="btn" data-act="upscale"${!ready ? " disabled" : off()} title="Upscales the finished shots with the Upscale settings">Upscale finished shots</button>
          <span class="sp"></span><span class="dim">${ready} of ${shots().length} rendered${estimate() ? ` · about ${estimate()} left` : ""}</span></div>
        ${gpuRow()}
        ${jobBar(["render", "upscale"])}
        ${last && !job ? `<p class="warn">${number(last.shot) ? `Shot ${number(last.shot)} stopped the last run: ` : "The last run stopped: "}${esc(last.text)}</p>` : ""}
      </div>
      <div class="renders">${shots().map((s, i) => {
        const st = status(s.id), words = shotWords(s), on = making.find((e) => e.shot === s.id), now = !!on;
        // a change that failed and was put back: the shot is finished all the same
        const bad = failed[s.id]?.kind === "render" && st === "done" ? null : failed[s.id];
        return `<div class="rshot${now ? " now" : ""}"><div class="row"><b>Shot ${i + 1}</b><span class="dim mono">${clock(s.start / FPS)}</span><span class="sp"></span>
            ${bad ? `<span class="chip hard" title="${bad.kind === "upscale" ? "The upscale" : "The render"} failed: ${esc(bad.text)}">Failed</span>` : ""}
            <span class="chip ${now ? "look" : st}" title="${STATUS[st]?.[1] || ""}">${now ? (job.kind === "upscale" ? "Upscaling" : "Rendering") : STATUS[st]?.[0] || esc(st)}</span></div>
          ${now && job.shared && on.gpu ? `<div class="who small" title="${esc(on.gpu)}">on ${esc(on.gpu)}</div>` : ""}
          <div class="words dim small" title="${esc(words)}">${esc(words || s.action || "no words")}</div>
          <div class="row"><button class="btn sm" data-goshot="${esc(s.id)}">Edit</button>
            <button class="btn sm" data-redo="${esc(s.id)}"${off()} title="${st === "missing" ? "Renders only this shot" : "Renders only this shot again with a new seed"}">${st === "missing" ? "Render" : "Redo"}</button></div></div>`;
      }).join("")}</div>`;
  }

  // ---- Movie ----
  function movieView() {
    const list = data.movies || [], ready = shots().length > 0 && !todo().length;
    return `<div class="card"><div class="row">
          <button class="btn primary big" data-act="movie"${!ready ? " disabled" : off()}>Make the movie</button>
          <button class="btn" data-act="movie-up"${!ready ? " disabled" : off()} title="Uses the upscaled shots: upscale them on the Render step first">Make the upscaled movie</button>
          <span class="dim">${ready ? "One video with your song, from start to end." : "Render every shot first."}</span></div>
        ${jobBar(["movie"])}</div>
      ${job ? '<p class="dim">The players are off while a job runs, so they do not slow it down.</p>'
        : list.length ? `<div class="movies">${list.map((m) => `<div class="card"><div class="row"><b>${esc(m.filename)}</b>${m.upscaled ? '<span class="chip done">Upscaled</span>' : ""}</div>
          ${/\.mov$/i.test(m.filename) ? '<p class="warn">A ProRes movie does not play in the browser. Open it from the folder below.</p>'
            : `<video controls preload="metadata" src="${esc(viewURL(m))}"></video>`}
          <p class="dim small">Saved in output/${esc(m.subfolder)}</p></div>`).join("")}</div>`
        : '<p class="dim">No movie yet.</p>'}`;
  }

  // ---------------------------------------------------------------- canvases
  let colors = null;                     // read once for each picture drawn
  const color = (name) => (colors ||= {})[name]
    ??= (colors.css ||= getComputedStyle(root)).getPropertyValue(name).trim() || "#888";
  function surface(canvas, width, height) {
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, height);
    return g;
  }
  function peaks(g, width, mid, half, fill) {
    const list = songInfo?.peaks || [];
    if (!list.length) return;
    g.fillStyle = fill;
    for (let x = 0; x < width; x += 2) {
      const a = Math.floor(x / width * list.length);
      const b = Math.max(a + 1, Math.floor((x + 2) / width * list.length));
      let top = 0;
      for (let i = a; i < b && i < list.length; i++) top = Math.max(top, list[i]);
      g.fillRect(x, mid - top * half, 1.4, Math.max(1, top * half * 2));
    }
  }
  function playhead(g, width, height, total) {
    g.fillStyle = color("--warn");
    g.fillRect(Math.min(width - 2, audio.currentTime * FPS / total * width), 0, 2, height);
  }
  function outside(g, width, height, x) {
    const s = plan().song || {};
    g.fillStyle = "rgba(0,0,0,.62)";
    g.fillRect(0, 0, x(s.start || 0), height);
    g.fillRect(x(s.end || frames()), 0, width - x(s.end || frames()), height);
  }
  function drawWave(canvas) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !plan()) return;
    const g = surface(canvas, width, height), total = frames(), x = (f) => f / total * width;
    peaks(g, width, height / 2, height / 2 - 6, color("--accent"));
    outside(g, width, height, x);
    playhead(g, width, height, total);
  }
  function drawTimeline(canvas) {
    const box = canvas.parentElement;
    if (!box.clientWidth || !plan()) return;
    const width = box.clientWidth * zoom, height = 150;
    canvas.style.width = `${width}px`;
    const g = surface(canvas, width, height), total = frames(), x = (f) => f / total * width;
    const a = plan().analysis || {};
    g.font = `600 10px ${color("--sans")}`;
    g.textBaseline = "middle";
    (a.sections || []).forEach((s, i) => {
      const l = x(s.start * FPS), w = x(s.end * FPS) - l;
      g.fillStyle = i % 2 ? "#1d2129" : "#272c36";
      g.fillRect(l, 0, w - 1, 15);
      if (w > 30) { g.fillStyle = color("--dim"); g.fillText(String(s.label || ""), l + 4, 8, w - 8); }
    });
    peaks(g, width, 45, 27, "#56627a");
    let free = 0;
    for (const w of plan().lyrics?.words || []) {
      const l = x(w.start * FPS);
      if (l < free) continue;
      g.fillStyle = color("--text");
      g.fillText(String(w.w), l, 82);
      free = l + g.measureText(String(w.w)).width + 4;
    }
    const downs = new Set((a.downbeats || []).map((t) => t.toFixed(3)));
    for (const t of a.beats || []) {
      const down = downs.has(t.toFixed(3));
      g.fillStyle = down ? color("--accent") : "#59606c";
      g.fillRect(x(t * FPS), down ? 90 : 96, down ? 1.5 : 1, down ? 14 : 8);
    }
    const fill = { sing: "#2f4a82", cutaway: "#4a3c73", "": "#3a414d" };
    shots().forEach((s, i) => {
      const l = x(s.start), w = Math.max(1, x(s.end) - l);
      g.fillStyle = fill[kindOf(s)[1]];
      g.fillRect(l + 1, 108, w - 2, 34);
      g.fillStyle = { done: color("--ok"), look: color("--accent"), hard: color("--warn") }[status(s.id)] || "#59606c";
      g.fillRect(l + 1, 143, w - 2, 4);
      if (s.join === "continue") {            // no cut here: tie it to the one before
        g.fillStyle = color("--text");
        g.fillRect(l - 4, 123, 9, 3);
      }
      if (s.id === shotId) {
        g.strokeStyle = "#fff"; g.lineWidth = 2;
        g.strokeRect(l + 1, 108, w - 2, 34);
      }
      if (w > 14) {
        g.fillStyle = "#fff";
        g.textAlign = "center";
        g.fillText(String(i + 1), l + w / 2, 125);
        g.textAlign = "left";
      }
    });
    outside(g, width, height, x);
    if (drag?.moved) { g.fillStyle = "#fff"; g.fillRect(x(drag.frame) - 1, 0, 2, height); }
    playhead(g, width, height, total);
  }
  function draw() {
    colors = null;
    const wave = viewEl.querySelector("[data-wave]"), tl = viewEl.querySelector("[data-timeline]");
    if (wave) drawWave(wave);
    if (tl) drawTimeline(tl);
  }

  // ---------------------------------------------------------------- playing
  function tick() {
    cancelAnimationFrame(raf);
    if (removed) return;
    if (playTo !== null && audio.currentTime >= playTo) { playTo = null; audio.pause(); }
    const t = viewEl.querySelector("[data-clock]");
    if (t) t.textContent = clock(audio.currentTime);
    draw();
    if (!audio.paused) raf = requestAnimationFrame(tick);
  }
  const onPlaying = () => {
    for (const b of viewEl.querySelectorAll('[data-act="play"]')) b.textContent = audio.paused ? "Play" : "Pause";
    tick();
  };
  function play(from, to = null) {
    if (!songInfo) return say("info", "The song is still loading.");
    playTo = to;
    if (from !== undefined) audio.currentTime = from;
    audio.play().catch(() => say("error", "The browser would not play the song."));
  }

  // ---------------------------------------------------------------- actions
  // unsaved text goes with the project it belongs to
  const mayLeave = () => !Object.keys(drafts).length
    || window.confirm("Some of what you typed is not saved yet. Leave this project without it?");
  function open(id) {
    projectId = id;
    data = null; restored = KEPT.has(id); drafts = KEPT.get(id) || {}; KEPT.delete(id); job = null; notice = null; notes = []; shotId = "";
    songName = ""; songInfo = null; takes.clear();
    stopPoll();
    audio.pause(); audio.removeAttribute("src");
    viewEl._html = null;
    render();
    load();
  }
  async function upload(file) {
    const body = new FormData();
    body.append("image", file, file.name);
    const r = await api.fetchApi("/upload/image", { timeoutMs: null, method: "POST", body });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || !d.name) throw new Error(d.error || `The upload failed (HTTP ${r.status}).`);
    return d.subfolder ? `${d.subfolder}/${d.name}` : d.name;
  }
  const SOUNDS = /\.(wav|mp3|flac|ogg|opus|m4a|aac|mp4|mkv|webm|mov)$/i;
  const PICTURES = /\.(png|jpe?g|webp|bmp|gif)$/i;
  async function take(files, kind) {
    const good = [...files].filter((f) => (kind === "cast" ? PICTURES : SOUNDS).test(f.name));
    const home = projectId;              // a copy can take long enough to open another project
    if (!good.length) return say("error", kind === "cast" ? "Choose PNG, JPG or WebP pictures." : "Choose a sound file (WAV, MP3, FLAC, M4A or OGG).");
    try {
      if (kind === "cast") {
        say("info", "Copying the pictures...");
        const names = [];
        for (const f of good) names.push(await upload(f));
        await patch(() => ({ cast: [...(plan().cast || []), ...names.map((name) => ({ name, role: "performer", who: "", note: "" }))] }), null, home);
        if (notice?.kind === "info") say("info", "");
      } else if (kind === "stem") {
        say("info", "Copying your vocals file...");
        const name = await upload(good[0]);
        if (await patch(() => ({ stem: { source: "file", name } }), null, home)) say("info", "Vocals file set. Press Analyse so it is used.");
      } else {
        if (!mayLeave()) return;
        say("info", "Copying the song...");
        const name = await upload(good[0]);
        const view = await call(`${BASE}/create`, { song: name, name: good[0].name.replace(/\.[^.]+$/, "") });
        if (removed) return;
        open(view.plan.id);
        apply(view, ++seq);
        step = "song";
        render();
        loadProjects();
      }
    } catch (e) { if (!removed) say("error", e.message); }
  }
  function choose(kind) {
    fileEl.value = "";
    fileEl.accept = kind === "cast" ? "image/*" : "audio/*,video/*";
    fileEl.multiple = kind === "cast";
    fileEl.onchange = () => take(fileEl.files, kind);
    fileEl.click();
  }
  function saveLyrics() {
    const ly = plan().lyrics || {};
    const text = drafts.lyrics ?? ly.text ?? "", language = drafts.language ?? ly.language ?? "en";
    return patch(() => ({ lyrics: { text, language } }), () => {
      drop("lyrics", text)(); drop("language", language)();
      notice = { kind: "info", text: "Lyrics saved." };
    });
  }
  // the boxes that save themselves when you leave them: style, cast, song times
  const boxes = () => Object.entries(drafts).filter(([k]) => /^(style|start|end)$|^cast:/.test(k));
  function saveBoxes() {
    for (const [k, v] of boxes()) {
      if ((k === "start" || k === "end") && readClock(v) === null) {
        say("error", "Write the time as 1:05.5 (minutes and seconds).");
        return false;
      }
    }
    let sent = [];
    return change("save", () => {
      sent = boxes();
      if (!sent.length) return null;
      const out = {}, song = { start: plan().song.start || 0, end: plan().song.end || frames() };
      for (const [k, v] of sent) {
        const [, i, key] = k.split(":");
        if (k === "style") out.style = v;
        else if (key) out.cast = (out.cast || plan().cast || []).map((c, n) => (n === Number(i) ? { ...c, [key]: v } : c));
        else out.song = Object.assign(song, { [k]: Math.round(readClock(v) * FPS) });
      }
      return { patch: out };
    }, () => { for (const [k, v] of sent) drop(k, v)(); });
  }
  const wordsTyped = () => drafts.lyrics !== undefined || drafts.language !== undefined;
  // false when something typed could not be saved
  async function saveTyped() {
    if (!await saveBoxes()) return false;
    if (wordsTyped() && !await saveLyrics()) return false;
    for (const s of shots()) if (await saveShot(s.id) === false) return false;
    return true;
  }
  function saveShot(id = shotId) {
    const prefix = `shot:${id}:`, sent = {};
    for (const [k, v] of Object.entries(drafts)) if (k.startsWith(prefix)) sent[k.slice(prefix.length)] = v;
    if (!Object.keys(sent).length) return;
    // mv_shots marks a prompt with text as yours; an emptied one is automatic again
    return editShot({ op: "set", id, fields: { ...sent } }, () => {
      for (const [k, v] of Object.entries(sent)) drop(prefix + k, v)();
    });
  }
  async function redo(id) {
    if (job) return say("error", "Something is already running. Wait for it, or press Stop.");
    if (await saveShot(id) === false) return;
    if (status(id) !== "missing") {
      // the same seed would give the same video again
      const was = approved();
      const seed = 1 + Math.floor(Math.random() * 2147483000);
      if (!await editShot({ op: "set", id, fields: { seed } })) return;
      // only the seed changed, so an approved list stays approved
      if (was && !approved() && !await change("approve", () => ({}))) return;
    }
    return queueJob("render", { shots: [id] });
  }
  async function renderList(which) {
    if (!await saveTyped()) return;
    // what was still being typed is part of the list now
    if (!approved()) return say("info", "Your unsaved changes are saved. Look the shot list over and approve it again.");
    return queueJob("render", { shots: which });
  }
  const ACTS = {
    "choose-song": () => choose("song"),
    "choose-stem": () => choose("stem"),
    "add-cast": () => choose("cast"),
    dismiss: () => say("info", ""),
    "save-boxes": () => saveBoxes(),
    delete: async () => {
      if (!window.confirm(`Delete the project "${plan()?.name || projectId}"? Its lyrics and shot list are removed. Videos already made stay.`)) return;
      try { await call(`${BASE}/delete`, { id: projectId }); open(""); step = "song"; render(); } catch (e) { say("error", e.message); }
    },
    stop: stopJob,
    "live-again": (button) => dropShot("again", button),
    "live-skip": (button) => dropShot("skip", button),
    "gpus-refresh": () => { if (!job) { fetchGpus(); render(); } },
    analyse: async () => {
      if (shots().length && !window.confirm("Analyse again? The shot list is made again. Shots whose times stay the same keep their video and ideas; other changes you made to shots are lost.")) return;
      step = "song"; render();
      if (wordsTyped() && !await saveLyrics()) return;
      return queueJob("analyse");
    },
    play: () => (audio.paused ? play() : audio.pause()),
    "play-shot": () => { const s = shots().find((x) => x.id === shotId); if (s) play(s.start / FPS, s.end / FPS); },
    whole: () => { delete drafts.start; delete drafts.end; patch(() => ({ song: { start: 0, end: frames() } })); },
    "add-lora": () => patch(() => ({ settings: { loras: [...(settings().loras || []), { name: "", strength_model: 1, enabled: true }] } })),
    "refresh-lists": () => loadLists(true),
    "copy-nexus": copyNexus,
    "lyrics-save": saveLyrics,
    "lyrics-undo": () => { delete drafts.lyrics; delete drafts.language; viewEl._html = null; render(); },
    split: () => {
      const frame = Math.round(audio.currentTime * FPS);
      const s = shots().find((x) => frame > x.start && frame < x.end);
      if (!s) return say("error", "Click the song where the new cut should be, then press Split.");
      return editShot({ op: "split", id: s.id, frame });
    },
    merge: () => editShot({ op: "merge", id: shotId }),
    rebuild: () => {
      if (shots().length && !window.confirm("Make the shot list again from the lyrics, beats and pace? Shots whose times stay the same keep their video. Other changes you made to shots may be lost.")) return;
      drafts = Object.fromEntries(Object.entries(drafts).filter(([k]) => !k.startsWith("shot:")));
      return change("rebuild", () => ({}), () => {
        if (settings().use_llm) notice = { kind: "info", text: "New shots got built-in ideas. Press New ideas on a shot to have the LLM write them." };
      });
    },
    "shot-save": () => saveShot(),
    "auto-prompt": () => {
      delete drafts[`shot:${shotId}:prompt`];
      return editShot({ op: "set", id: shotId, fields: { prompt_edited: false } });
    },
    ideas: async () => {
      const id = shotId;
      if (await saveShot(id) !== false) return queueJob("write", { shots: [id] });
    },
    approve: async () => {
      step = "approve"; render();
      if (!await saveTyped()) return;
      if (await change("approve", () => ({}))) say("info", "Approved. Press Render when you are ready.");
    },
    "render-all": () => { step = "render"; return renderList("all"); },
    "render-changed": () => renderList("changed"),
    upscale: () => queueJob("upscale"),
    movie: () => { step = "movie"; return queueJob("movie", { upscaled: false }); },
    "movie-up": () => queueJob("movie", { upscaled: true }),
  };
  function go(to) {
    step = to;
    viewEl.scrollTop = 0;
    if (to === "settings") loadLists();
    render();
  }

  root.addEventListener("click", (e) => {
    const t = e.target.closest("button,[data-act],tr[data-shot]");
    if (!t || !root.contains(t) || t.disabled) return;
    // Nothing redraws under a field that has the focus, and not every
    // browser moves the focus to a button that is clicked.
    const field = document.activeElement;
    if (field && field !== t && root.contains(field) && isTyping(field)) field.blur();
    const d = t.dataset;
    if (d.step) return go(d.step);
    if (d.act?.startsWith("go:")) return go(d.act.slice(3));
    if (d.act) { e.stopPropagation(); return void ACTS[d.act]?.(t); }
    if (d.pick) return choosePick(d.pick);
    if (d.open) return void (mayLeave() && open(d.open));
    if (d.shot) { shotId = d.shot; return render(); }
    if (d.goshot) { shotId = d.goshot; return go("shots"); }
    if (d.redo) return void redo(d.redo);
    if (d.download) return void queueJob("download", { model: d.download });
    if (d.beat) return void change("downbeat", () => ({ by: Number(d.beat) }), () => {
      notice = { kind: "info", text: "Bar starts moved. Press Rebuild shot list to cut on the new ones." };
    });
    if (d.at !== undefined) return play(Number(d.at), Number(d.to) || null);
    if (d.uncast !== undefined) {
      const i = Number(d.uncast);
      drafts = Object.fromEntries(Object.entries(drafts).filter(([k]) => !k.startsWith("cast:")));
      return void patch(() => ({ cast: plan().cast.filter((_, n) => n !== i) }));
    }
    if (d.unlora !== undefined) {
      return void patch(() => ({ settings: { loras: (settings().loras || []).filter((_, n) => n !== Number(d.unlora)) } }));
    }
  });
  // what is typed is kept until it has been saved
  root.addEventListener("input", (e) => {
    const el = e.target, d = el.dataset;
    if (d.draft) drafts[d.draft] = el.value;
    else if (d.text) drafts[d.text] = el.value;
    else if (d.song) drafts[d.song] = el.value;
    else if (d.cast && el.tagName === "INPUT") drafts[`cast:${d.i}:${d.cast}`] = el.value;
    else if (d.shotf && isTyping(el) && el.tagName !== "SELECT") drafts[`shot:${shotId}:${d.shotf}`] = el.value;
    else return;
    const mark = viewEl.querySelector(`[data-dirty="${d.shotf ? "shot" : "lyrics"}"]`);
    if (mark && (d.shotf || d.draft)) mark.hidden = false;
  });
  root.addEventListener("change", (e) => {
    const el = e.target, d = el.dataset;
    if (el === projectEl) { const id = el.value;
      el.blur();
      if (!mayLeave()) { projectEl.value = projectId; return; }
      step = "song";
      return open(id);
    }
    if (d.zoom !== undefined) { zoom = Number(el.value) || 1; el.blur(); return render(); }
    if (d.set) {
      let v = el.type === "checkbox" ? el.checked : el.value;
      if (el.type === "number") { v = Number(el.value); if (!Number.isFinite(v) || el.value === "") return; }
      if (["context_length", "min_frames", "max_frames"].includes(d.set)) v = Number(v);
      if (isTyping(el)) el.blur();       // a box that is ticked holds nothing up
      return void patch(() => ({ settings: { [d.set]: v } }));
    }
    if (d.own) {
      const id = d.worker, v = el.value;
      el.blur();
      return void patch(() => {
        const files = { ...ownFiles(id), [d.own]: v };
        if (!v) delete files[d.own];
        // the whole setting is sent, with the workers that are not listed now
        const every = Object.entries(settings().gpu_models || {}).filter(([k]) => k !== id);
        return { settings: { gpu_models: Object.fromEntries(Object.keys(files).length ? [...every, [id, files]] : every) } };
      });
    }
    if (d.ptoggle) {
      const on = el.checked, specs = lists.spec?.model_patches || [];
      return void patch(() => {
        const patches = { ...(settings().patches || {}) };
        patches[d.ptoggle] = { ...patches[d.ptoggle], enabled: on };
        const me = specs.find((p) => p.id === d.ptoggle);
        for (const other of specs) {          // two that cannot run together
          if (on && (me?.exclusive_with?.includes(other.id) || other.exclusive_with?.includes(d.ptoggle))) {
            patches[other.id] = { ...patches[other.id], enabled: false };
          }
        }
        return { settings: { patches } };
      });
    }
    if (d.lora !== undefined || d.strength !== undefined) {
      const i = Number(d.lora ?? d.strength);
      const next = d.lora !== undefined ? { name: el.value } : { strength_model: Number(el.value) || 0 };
      el.blur();
      return void patch(() => ({ settings: { loras: (settings().loras || []).map((l, n) => (n === i ? { ...l, ...next } : l)) } }));
    }
    if (d.stem) {
      if (d.stem === "file") { viewEl._html = null; render(); return choose("stem"); }
      return void patch(() => ({ stem: { source: d.stem } }));
    }
    if (d.text === "style") {
      const v = el.value;
      return void patch(() => ({ style: v }), drop("style", v));
    }
    if (d.cast) {
      const i = Number(d.i), key = d.cast, v = el.value;
      if (el.tagName === "SELECT") el.blur();
      return void patch(() => ({ cast: plan().cast.map((c, n) => (n === i ? { ...c, [key]: v } : c)) }), drop(`cast:${i}:${key}`, v));
    }
    if (d.song) {
      const sec = readClock(el.value), typed = el.value, which = d.song;
      if (sec === null) return say("error", "Write the time as 1:05.5 (minutes and seconds).");
      return void patch(() => ({ song: { start: plan().song.start || 0, end: plan().song.end || frames(), [which]: Math.round(sec * FPS) } }), drop(which, typed));
    }
    if (d.shotf && (el.type === "checkbox" || el.tagName === "SELECT")) {
      const v = el.type === "checkbox" ? el.checked : el.value;
      if (isTyping(el)) el.blur();
      return void editShot({ op: "set", id: shotId, fields: { [d.shotf]: v } });
    }
  });
  root.addEventListener("focusout", () => {
    if (pending) setTimeout(() => {
      if (!pending || pointerDown) return;
      pending = false;
      render();
    });
  });
  // drop files anywhere on a drop area
  root.addEventListener("dragover", (e) => {
    const area = e.target.closest("[data-drop]");
    if (!area) return;
    e.preventDefault(); e.stopPropagation();
    area.classList.add("over");
  });
  root.addEventListener("dragleave", (e) => e.target.closest("[data-drop]")?.classList.remove("over"));
  root.addEventListener("drop", (e) => {
    const area = e.target.closest("[data-drop]");
    if (!area) return;
    e.preventDefault(); e.stopPropagation();
    area.classList.remove("over");
    take(e.dataTransfer?.files || [], area.dataset.drop);
  });

  // the waveform and the timeline
  const frameAt = (canvas, clientX) => {
    const r = canvas.getBoundingClientRect();     // includes the graph's zoom
    return Math.max(0, Math.min(frames(), Math.round((clientX - r.left) / r.width * frames())));
  };
  const edgeAt = (canvas, clientX) => {
    const r = canvas.getBoundingClientRect(), frame = frameAt(canvas, clientX);
    const near = 6 / r.width * frames();
    return shots().slice(1).find((s) => Math.abs(s.start - frame) <= near) || null;
  };
  const snap = (frame) => {
    let best = frame, gap = FPS / 3;
    for (const t of plan().analysis?.beats || []) {
      const at = Math.round(t * FPS);
      if (Math.abs(at - frame) <= gap) { gap = Math.abs(at - frame); best = at; }
    }
    return best;
  };
  root.addEventListener("pointerdown", (e) => {
    e.stopPropagation();                          // or the graph drags the node
    const canvas = e.target.closest("canvas");
    if (canvas && plan() && e.button === 0) {
      const edge = canvas.hasAttribute("data-timeline") && !job ? edgeAt(canvas, e.clientX) : null;
      if (edge) {
        e.preventDefault();
        canvas.setPointerCapture?.(e.pointerId);
        drag = { id: edge.id, x: e.clientX, frame: edge.start, moved: false, canvas };
      } else {
        const frame = frameAt(canvas, e.clientX);
        audio.currentTime = frame / FPS;
        playTo = null;
        const s = canvas.hasAttribute("data-timeline") && shots().find((x) => frame >= x.start && frame < x.end);
        if (s) { shotId = s.id; render(); } else tick();
      }
      return;
    }
    pointerDown = true;
  });
  root.addEventListener("pointermove", (e) => {
    if (drag) {
      drag.moved = drag.moved || Math.abs(e.clientX - drag.x) > 3;
      drag.frame = snap(frameAt(drag.canvas, e.clientX));
      draw();
    } else if (e.target.hasAttribute?.("data-timeline") && plan()) {
      e.target.style.cursor = !job && edgeAt(e.target, e.clientX) ? "col-resize" : "pointer";
    }
  });
  const endDrag = () => {
    if (!drag) return;
    const { id, frame, moved } = drag;
    drag = null;
    if (moved) editShot({ op: "move", id, start: frame });
    else { shotId = id; render(); }
    if (pending) { pending = false; render(); }
    draw();
  };
  root.addEventListener("pointerup", endDrag);
  root.addEventListener("pointercancel", () => { drag = null; render(); });
  // the arrow keys go through the shot list
  root.addEventListener("keydown", (e) => {
    const to = e.target.matches("tr[data-shot]") && { ArrowUp: "previousElementSibling", ArrowDown: "nextElementSibling" }[e.key];
    if (!to) return;
    e.preventDefault();
    const row = e.target[to];
    if (row) { row.focus(); row.click(); }
  });
  for (const ev of ["wheel", "keydown", "keyup", "dblclick"]) root.addEventListener(ev, (e) => e.stopPropagation());

  // ---------------------------------------------------------------- lifecycle
  const API_EVENTS = [[EVENT, onStatus], ["execution_success", onSuccess], ["execution_error", onError],
    ["execution_interrupted", onStopped], ["reconnected", onReconnect], ["kj_preview_override", onPreview]];
  function attach() {
    if (attached) return;
    attached = true; removed = false;
    for (const [name, fn] of API_EVENTS) api.addEventListener(name, fn);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onUp, true);
    for (const ev of ["play", "pause", "seeked"]) audio.addEventListener(ev, onPlaying);
    sizer = new ResizeObserver(() => draw());
    sizer.observe(root);
  }
  function detach() {
    removed = true; attached = false;
    stopPoll();
    cancelAnimationFrame(raf);
    for (const [name, fn] of API_EVENTS) api.removeEventListener(name, fn);
    window.removeEventListener("pointerup", onUp, true);
    window.removeEventListener("pointercancel", onUp, true);
    for (const ev of ["play", "pause", "seeked"]) audio.removeEventListener(ev, onPlaying);
    sizer?.disconnect();
    audio.pause(); audio.removeAttribute("src");
    clearLive();
    for (const v of root.querySelectorAll("video")) { v.pause(); v.removeAttribute("src"); v.load(); }
    if (PANELS.get(ioId) === self) PANELS.delete(ioId);
    // the same object, so a save still on its way takes its text out
    if (projectId && Object.keys(drafts).length) KEPT.set(projectId, Object.assign(drafts, { ...KEPT.get(projectId), ...drafts }));
    songName = ""; viewEl._html = null;  // put back later, it loads them again
  }
  function ensureIoId() {
    if (!ioId) ioId = newId();
    const owner = PANELS.get(ioId);
    if (owner && owner !== self) ioId = newId();          // a copied node
    PANELS.set(ioId, self);
    return ioId;
  }
  async function loadLook() {
    try {
      const p = await call(`${NEXUS}/prefs`);
      if (p.look && p.look !== "obsidian") root.dataset.look = p.look;
    } catch { /* the default look */ }
  }

  const self = {
    root,
    getValue: () => JSON.stringify({ version: 1, io_id: ensureIoId(), project: projectId, job: null,
                                     ui: { step, shot: shotId } }),
    setValue(raw) {
      let o;
      try { o = JSON.parse(raw); } catch { return; }
      if (!o || typeof o !== "object") return;
      if (typeof o.io_id === "string" && o.io_id && o.io_id !== ioId) {
        if (PANELS.get(ioId) === self) PANELS.delete(ioId);
        ioId = o.io_id;
      }
      ensureIoId();
      if (o.ui?.step && [...STEPS.map((s) => s[0]), "settings"].includes(o.ui.step)) step = o.ui.step;
      const id = typeof o.project === "string" ? o.project : "";
      if (id !== projectId) {
        open(id);
        shotId = typeof o.ui?.shot === "string" ? o.ui.shot : "";
      } else render();
    },
    saved(id, error) {                   // by a panel that has another project, or is gone
      if (removed || id !== projectId) return;
      if (error) say("error", error);
      load();
    },
    added() {
      attach();
      if (KEPT.get(projectId) === drafts) KEPT.delete(projectId);
      ensureIoId();
      render();
      load();
    },
    detach,
  };
  attach();
  loadLook();
  render();
  return self;
}

app.registerExtension({
  name: "H3MotionContext.MusicVideo",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_ID) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      created?.apply(this, arguments);
      const node = this;
      const panel = createPanel(node);
      const auto = node.widgets?.findIndex((w) => w.name === WIDGET);
      if (auto >= 0) node.widgets.splice(auto, 1);
      node.addDOMWidget(WIDGET, "div", panel.root, {
        hideOnZoom: false, getValue: panel.getValue, setValue: panel.setValue });
      // Newer frontends can add the plain text widget back. Its empty "{}"
      // would be sent instead of the panel's settings.
      const dropAutoUi = () => {
        const ws = node.widgets || [];
        for (let i = ws.length - 1; i >= 0; i--) {
          if (ws[i]?.name === WIDGET && ws[i].type !== "div") {
            ws[i].serialize = false;
            if (ws[i].options) ws[i].options.serialize = false;
            ws.splice(i, 1);
          }
        }
      };
      dropAutoUi();
      node.setSize?.([1400, 1000]);
      const added = node.onAdded, removedHook = node.onRemoved;
      node.onAdded = function () {
        added?.apply(this, arguments);
        dropAutoUi();
        panel.added();
      };
      node.onRemoved = function () {
        panel.detach();
        removedHook?.apply(this, arguments);
      };
    };
  },
});
