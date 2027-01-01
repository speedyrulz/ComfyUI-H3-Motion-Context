// H3 Music Video: the panel's styles. The colors, type, radii and looks are
// Nexus's (h3_nexus.js), under the panel's own class, so the panel is styled
// in a workflow with no Nexus node in it.

const font = (file) => {
  try { return new URL(`./fonts/${file}`, import.meta.url).href; } catch { return ""; }
};
const face = (family, file, weights) => {
  const url = font(file);
  return url ? `@font-face{font-family:"${family}";src:url("${url}") format("woff2");font-weight:${weights};font-style:normal;font-display:swap;}` : "";
};

const CSS = `
.h3mv{
  --bg:#07080A;--panel:#14171B;--panel2:#1B1F24;--line:#2A2F36;--text:#E8EAED;
  --dim:#9AA1AB;--accent:#7AA7FF;--ink:#0A0B0D;--warn:#F0A64A;--ok:#5BC48A;--alt:#B99CFF;
  --stage:#000;--shadow:0 1px 0 rgba(255,255,255,.04) inset,0 12px 32px rgba(0,0,0,.45);
  --r:12px;--rs:7px;--fs:13px;
  --sans:"Nexus Inter",'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  --mono:"Nexus Mono",'JetBrains Mono',ui-monospace,'Cascadia Mono',Consolas,monospace;
  --edge:color-mix(in srgb,var(--accent) 55%,var(--line));
  --edge-soft:color-mix(in srgb,var(--accent) 28%,var(--line));
  --glow:color-mix(in srgb,var(--accent) 14%,transparent);
  box-sizing:border-box;width:100%;height:100%;display:flex;flex-direction:column;gap:10px;
  padding:12px;color:var(--text);font-family:var(--sans);font-size:var(--fs);line-height:1.4;
  background:radial-gradient(1100px 520px at 0% 0%,var(--glow),transparent 65%),
             radial-gradient(900px 480px at 100% 100%,color-mix(in srgb,var(--accent) 9%,transparent),transparent 65%),var(--bg);
  border-radius:var(--r);overflow:hidden;text-align:left;
}
.h3mv[data-look="console"]{--bg:#111214;--panel:#1E1F22;--panel2:#26282C;--line:#393C42;--text:#F2EFE9;--dim:#ADA89F;--accent:#FF7A2F;--ink:#161719;--warn:#FFC24B;--ok:#7CCB6B;--stage:#0B0B0C;}
.h3mv[data-look="mint"]{--bg:#96DCFF;--panel:#100B05;--panel2:#1B1610;--line:#342F29;--text:#F1ECE4;--dim:#A09B94;--accent:#85BC95;--ink:#100B05;}
.h3mv[data-look="cyber"]{--bg:#1F1F1F;--panel:#0A0A14;--panel2:#15151F;--line:#2E2E37;--text:#ECEEF1;--dim:#96979D;--accent:#5AFFB9;--ink:#0A0B0D;}
.h3mv *{box-sizing:border-box;}
/* text and focus rings straight on Mint's light background, as in the Story panel */
.h3mv[data-look="mint"] :is(.view>.row :is(.mono,.dim),.view>p.dim){color:#17120B;}
.h3mv[data-look="mint"] :is(.steps,.view>.row) :focus-visible{outline-color:#17120B;}
.h3mv :focus-visible{outline:2px solid var(--accent);outline-offset:1px;}
.h3mv [hidden]{display:none !important;}
.h3mv h3{margin:0;font-size:1.05em;font-weight:700;}
.h3mv p{margin:0;}
.h3mv .dim{color:var(--dim);}
.h3mv .warn{color:var(--warn);}
.h3mv .ok{color:var(--ok);}
.h3mv .mono{font-family:var(--mono);font-variant-numeric:tabular-nums;}
.h3mv .small{font-size:.86em;}

.h3mv .card{background:var(--panel);border:1px solid var(--edge-soft);border-top:2px solid var(--edge);border-radius:var(--r);box-shadow:var(--shadow);padding:12px 14px;display:flex;flex-direction:column;gap:10px;min-width:0;}
.h3mv .row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-width:0;}
.h3mv .sp{flex:1;}

.h3mv button{font-family:inherit;}
.h3mv .btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;min-height:32px;padding:4px 13px;border-radius:var(--rs);border:1px solid var(--edge-soft);background:var(--panel2);color:var(--text);font-weight:600;font-size:.92em;cursor:pointer;white-space:nowrap;}
.h3mv .btn:hover{border-color:var(--accent);}
.h3mv .btn:disabled{opacity:.45;cursor:default;border-color:var(--edge-soft);}
.h3mv .btn.primary{background:var(--accent);border-color:var(--accent);color:var(--ink);font-weight:700;}
.h3mv .btn.primary:hover{filter:brightness(1.08);}
.h3mv .btn.big{min-height:40px;padding:6px 22px;font-size:1.05em;}
.h3mv .btn.sm{min-height:26px;padding:2px 9px;font-size:.84em;}
.h3mv .btn.stop,.h3mv .btn.danger{color:var(--warn);}

.h3mv input[type=text],.h3mv input[type=number],.h3mv select,.h3mv textarea{
  font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--line);border-radius:var(--rs);padding:5px 8px;min-width:0;outline:none;width:100%;}
.h3mv input:focus,.h3mv select:focus,.h3mv textarea:focus{border-color:var(--accent);}
.h3mv input:disabled,.h3mv select:disabled,.h3mv textarea:disabled{opacity:.5;}
.h3mv textarea{resize:vertical;line-height:1.45;}
.h3mv input[type=checkbox],.h3mv input[type=radio]{accent-color:var(--accent);margin:2px 0 0;flex-shrink:0;}
.h3mv .field{display:flex;flex-direction:column;gap:4px;min-width:0;}
.h3mv .field>span{font-size:.82em;color:var(--dim);font-weight:600;}
.h3mv .check{display:flex;gap:8px;align-items:flex-start;cursor:pointer;}
.h3mv .check small{display:block;color:var(--dim);font-size:.86em;}
.h3mv .grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.h3mv .grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;}

/* header */
.h3mv .head{display:flex;align-items:center;gap:10px;min-height:44px;padding:6px 12px;flex-shrink:0;flex-direction:row;border-top-width:1px;}
.h3mv .brand{display:flex;align-items:center;gap:9px;font-weight:700;font-size:1.15em;white-space:nowrap;}
.h3mv .head select{width:260px;flex-shrink:1;}
.h3mv .jobline{flex:1;min-width:0;display:flex;flex-direction:column;gap:3px;align-items:flex-end;}
.h3mv .jobline .t{font-size:.88em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%;}
.h3mv .bar{height:6px;border-radius:3px;background:var(--panel2);border:1px solid var(--line);overflow:hidden;width:260px;max-width:100%;}
.h3mv .bar i{display:block;height:100%;background:var(--accent);width:0;transition:width .3s;}
.h3mv .bar.busy i{width:35%;animation:h3mv-slide 1.4s ease-in-out infinite;}
.h3mv .bar.wide{width:100%;height:10px;border-radius:5px;}
@keyframes h3mv-slide{0%{margin-left:-35%}100%{margin-left:100%}}
@media (prefers-reduced-motion: reduce){.h3mv *{transition:none !important;animation:none !important;}}

/* steps */
.h3mv .steps{display:flex;gap:4px;flex-shrink:0;align-items:stretch;}
.h3mv .step{flex:1;display:flex;align-items:center;justify-content:center;gap:8px;min-height:36px;border:1px solid var(--line);border-radius:var(--rs);background:var(--panel);color:var(--dim);font-weight:600;cursor:pointer;min-width:0;white-space:nowrap;}
.h3mv .step:hover{color:var(--text);border-color:var(--accent);}
.h3mv .step .num{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;border-radius:50%;border:1px solid var(--line);font-size:.8em;flex-shrink:0;}
.h3mv .step.done .num{background:var(--ok);border-color:var(--ok);color:var(--ink);}
.h3mv .step.next .num{border-color:var(--warn);color:var(--warn);}
.h3mv .step.on{color:var(--text);border-color:var(--accent);background:color-mix(in srgb,var(--accent) 18%,var(--panel));}
.h3mv .step.gear{flex:0 0 auto;padding:0 16px;margin-left:10px;}

.h3mv .next-bar{display:flex;align-items:center;gap:12px;padding:8px 14px;border-radius:var(--rs);border:1px solid var(--edge);background:color-mix(in srgb,var(--accent) 12%,var(--panel));flex-shrink:0;min-height:50px;}
.h3mv .next-bar b{color:var(--accent);text-transform:uppercase;font-size:.78em;letter-spacing:.06em;white-space:nowrap;}
.h3mv .next-bar span{flex:1;min-width:0;}
.h3mv .banner{display:flex;gap:10px;align-items:flex-start;padding:8px 12px;border-radius:var(--rs);border:1px solid var(--warn);background:color-mix(in srgb,var(--warn) 12%,var(--panel));flex-shrink:0;max-height:120px;overflow:auto;}
.h3mv .banner span{flex:1;min-width:0;white-space:pre-wrap;word-break:break-word;}
.h3mv .banner.info{border-color:var(--edge);background:var(--panel);}

.h3mv .view{flex:1;min-height:0;overflow:auto;display:flex;flex-direction:column;gap:10px;}
.h3mv .cols{display:grid;gap:10px;align-items:start;}
.h3mv .cols.c2{grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);}
.h3mv .cols.c3{grid-template-columns:repeat(3,minmax(0,1fr));}
.h3mv .stack{display:flex;flex-direction:column;gap:10px;min-width:0;}

/* song */
.h3mv .drop{border:2px dashed var(--edge);border-radius:var(--r);padding:44px 20px;text-align:center;display:flex;flex-direction:column;gap:12px;align-items:center;background:var(--panel);cursor:pointer;flex-shrink:0;}
.h3mv .drop.over{background:color-mix(in srgb,var(--accent) 18%,var(--panel));}
.h3mv .drop.slim{padding:14px;border-width:1px;}
.h3mv .drop b{font-size:1.2em;}
.h3mv canvas{display:block;width:100%;background:var(--stage);border-radius:var(--rs);touch-action:none;}
.h3mv canvas.wave{height:120px;cursor:pointer;}
.h3mv .model{display:flex;align-items:center;gap:10px;padding:8px 10px;border:1px solid var(--line);border-radius:var(--rs);background:var(--panel2);}
.h3mv .model>div{flex:1;min-width:0;}
.h3mv .time{width:96px !important;font-family:var(--mono) !important;}

/* cast */
.h3mv .cast{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;}
.h3mv .person{border:1px solid var(--line);border-radius:var(--rs);background:var(--panel2);padding:8px;display:flex;flex-direction:column;gap:6px;min-width:0;}
.h3mv .person img{width:100%;height:170px;object-fit:contain;background:var(--stage);border-radius:var(--rs);}

/* lyrics */
.h3mv .lyrics{height:470px;font-family:var(--mono);font-size:.95em;}
.h3mv .lines{max-height:520px;overflow:auto;display:flex;flex-direction:column;}
.h3mv .line{display:flex;gap:10px;padding:4px 6px;border:0;border-bottom:1px solid var(--line);background:transparent;color:var(--text);text-align:left;cursor:pointer;font:inherit;width:100%;}
.h3mv .line:hover{background:var(--panel2);}
.h3mv .line .mono{color:var(--accent);flex-shrink:0;width:64px;}

/* shot list */
.h3mv .timeline{overflow-x:auto;overflow-y:hidden;flex-shrink:0;border:1px solid var(--edge-soft);border-radius:var(--rs);background:var(--stage);}
.h3mv .timeline canvas{height:150px;border-radius:0;cursor:pointer;}
.h3mv .shots{flex:1;min-height:250px;display:grid;grid-template-columns:minmax(0,1.5fr) minmax(360px,1fr);gap:10px;}
.h3mv .shots>.card{min-height:0;overflow:auto;padding:0;gap:0;}
.h3mv .shots>.card.editor{padding:12px 14px;gap:8px;}
.h3mv .editor>*{flex-shrink:0;}
.h3mv table{border-collapse:collapse;width:100%;}
.h3mv th{position:sticky;top:0;background:var(--panel);text-align:left;font-size:.8em;color:var(--dim);padding:8px 8px 6px;border-bottom:1px solid var(--line);white-space:nowrap;}
.h3mv td{padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top;white-space:nowrap;}
.h3mv td.words{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:0;width:100%;}
.h3mv tbody tr{cursor:pointer;}
.h3mv tbody tr:focus-visible{outline-offset:-2px;}
.h3mv tbody tr:hover{background:var(--panel2);}
.h3mv tbody tr.on{background:color-mix(in srgb,var(--accent) 20%,var(--panel));}
.h3mv .chip{display:inline-block;padding:0 8px;border-radius:999px;border:1px solid var(--line);font-size:.8em;font-weight:600;white-space:nowrap;}
.h3mv .chip.done{color:var(--ok);border-color:var(--ok);}
.h3mv .chip.hard{color:var(--warn);border-color:var(--warn);}
.h3mv .chip.look{color:var(--accent);border-color:var(--accent);}
.h3mv .chip.missing{color:var(--dim);}
.h3mv .chip.sing{color:var(--accent);border-color:var(--edge);}
.h3mv .chip.cutaway{color:var(--alt);border-color:var(--alt);}
.h3mv video{width:100%;max-height:420px;background:var(--stage);border-radius:var(--rs);}
.h3mv .editor video{max-height:200px;}

/* approve, render, movie */
.h3mv .lives{display:flex;flex-direction:column;gap:10px;flex-shrink:0;}
.h3mv .live{flex-direction:row;gap:14px;flex-shrink:0;align-items:stretch;}
.h3mv .live .screen{flex:0 0 auto;width:520px;height:292px;display:flex;align-items:center;justify-content:center;text-align:center;background:var(--stage);border-radius:var(--rs);overflow:hidden;}
.h3mv .live .screen>*{max-width:100%;}
.h3mv .live video,.h3mv .live img{width:100%;height:100%;max-height:none;object-fit:contain;}
.h3mv .live [hidden]{display:none;}
.h3mv .live .stack{flex:1;justify-content:center;}
/* several GPUs: cards side by side, one below the other in a narrow node */
.h3mv .lives.many{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));grid-auto-rows:max-content;max-height:52%;overflow:auto;}
.h3mv .lives.many .live{flex-direction:column;gap:8px;}
.h3mv .lives.many .live .screen{width:100%;height:200px;}
.h3mv .lives.many .live .stack{justify-content:flex-start;gap:6px;}
.h3mv .live h3,.h3mv .why{overflow-wrap:anywhere;}
.h3mv .chip.gpu{max-width:100%;overflow:hidden;text-overflow:ellipsis;}
.h3mv .chip.off{opacity:.5;}
.h3mv .seg{display:inline-flex;}
.h3mv .seg .btn{border-radius:0;}
.h3mv .seg .btn:first-child{border-radius:var(--rs) 0 0 var(--rs);}
.h3mv .seg .btn:last-child{border-radius:0 var(--rs) var(--rs) 0;}
.h3mv .seg .btn.on{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 22%,var(--panel2));}
.h3mv .rshot .who{color:var(--accent);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.h3mv .tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;}
.h3mv .tile{background:var(--panel);border:1px solid var(--edge-soft);border-radius:var(--r);padding:12px 14px;}
.h3mv .tile b{display:block;font-size:1.9em;font-weight:700;line-height:1.2;}
.h3mv .tile span{color:var(--dim);font-size:.86em;}
.h3mv .renders{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:8px;}
.h3mv .rshot{border:1px solid var(--line);border-radius:var(--rs);background:var(--panel2);padding:8px 10px;display:flex;flex-direction:column;gap:5px;min-width:0;}
.h3mv .rshot.now{border-color:var(--accent);box-shadow:0 0 0 2px var(--glow);}
.h3mv .rshot .words{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.h3mv .movies{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:10px;}
.h3mv ul{margin:0;padding-left:18px;}
`;

export function injectCSS() {
  if (document.getElementById("h3mv-styles")) return;
  const s = document.createElement("style");
  s.id = "h3mv-styles";
  s.textContent = face("Nexus Inter", "inter-latin-wght-normal.woff2", "100 900")
    + face("Nexus Mono", "jetbrains-mono-latin-wght-normal.woff2", "100 800") + CSS;
  document.head.appendChild(s);
}
