"use strict";
// Solstice Prompt Library: search + category tree + entry cards (data/index.json, data/d/<chunk>.json loaded lazily)
// and the prompt checker (tokenizer.js). Plain script, no build step.
(() => {
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n) => Number(n).toLocaleString("en");
const PAGE = 60;
const F = { SPLIT: 2, PU: 4, PHRASE: 16 };
const METHOD_TEXT = { "lexicon": "a hand-made word list", "llm-assisted": "an LLM-assisted pass (checked against example captions)",
  "wordnet": "WordNet (automatic)", "rule": "a word-shape rule (e.g. -shaped, -skinned, colour compounds)",
  "head word": "the phrase's last word", "manual": "a manual fix", "none": "not categorised yet" };
const QUALITY = new Set("masterpiece quality best detailed highly hd hdr 4k 8k uhd realistic photorealistic trending artstation ultra intricate award winning sharp focus".split(" "));

let META = null, IDX = null, NE = 0, VERS = null, MODEL = "", PRISM = "Prism";
// the selected model is known once versions.json is read; the checker waits for it before loading that model's Prism map
let modelReady = null; const modelKnown = new Promise((r) => { modelReady = r; });
const capFirst = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const dataUrl = (f) => `data/${MODEL}/${f}`;
let byTerm = new Map(), forms = new Map(), phraseFirst = new Map(), leafTop = [], grammarLeaf = -1;
const chunkCache = new Map();
let SYN = null, synLoading = null;
const state = { q: "", cat: "", show: "all", sort: "rel", word: "", tab: "lib", prompt: "" };
let results = [], shown = 0, current = -1;

// --- loading ------------------------------------------------------------------------------------------------------------
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
// fetch JSON and report download progress against the expected (uncompressed) size
async function getJSONProgress(url, bytes, onp) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  if (!r.body || !r.body.getReader || !bytes) return r.json();
  const rd = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); got += value.length; onp(Math.min(1, got / bytes));
  }
  const all = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  return JSON.parse(new TextDecoder().decode(all));
}
function modelFromHash() { return new URLSearchParams(location.hash.slice(1)).get("model") || ""; }
function showProgress(f) {
  const bar = $("loadBar");
  bar.hidden = f >= 1;
  bar.value = f;
  $("libStatus").textContent = f >= 1 ? "" : `Loading the ${MODEL} library… ${Math.round(f * 100)}%`;
}
async function boot() {
  VERS = await getJSON("versions.json");
  const want = modelFromHash();
  const v = VERS.models.find((m) => m.id === want) || VERS.models.find((m) => m.id === VERS.default) || VERS.models[0];
  MODEL = v.id; PRISM = v.prism || "Prism"; modelReady();
  const sel = $("model");
  sel.innerHTML = VERS.models.map((m) => `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join("");
  sel.value = MODEL;
  $("modelName").textContent = v.label;
  document.querySelectorAll(".prismName").forEach((e) => { e.textContent = capFirst(PRISM); });
  showProgress(0);
  [META, IDX] = await Promise.all([getJSON(dataUrl("meta.json")), getJSONProgress(dataUrl("index.json"), v.indexBytes, showProgress)]);
  showProgress(1);
  NE = IDX.t.length;
  for (let i = 0; i < NE; i++) {
    byTerm.set(IDX.t[i], i);
    if (IDX.v[i]) for (const v of IDX.v[i]) if (!forms.has(v)) forms.set(v, i);
    if (IDX.f[i] & F.PHRASE) {
      const w = IDX.t[i].split(" ");
      if (!phraseFirst.has(w[0])) phraseFirst.set(w[0], []);
      phraseFirst.get(w[0]).push(i);
    }
  }
  for (const list of phraseFirst.values()) list.sort((a, b) => IDX.t[b].split(" ").length - IDX.t[a].split(" ").length);
  leafTop = META.leaves.map((l) => l.split("/")[0]);
  grammarLeaf = META.leaves.indexOf("Grammar/Function words");
  buildTree();
  readHash();
  applyState(true);
  $("libStatus").textContent = "";
}
function chunkOf(i) { return Math.floor(i / META.chunk); }
async function detailOf(i) {
  const c = chunkOf(i);
  if (!chunkCache.has(c)) chunkCache.set(c, getJSON(dataUrl(`d/${c}.json`)).catch((e) => { chunkCache.delete(c); throw e; }));
  return (await chunkCache.get(c))[IDX.t[i]];
}
function loadSyn() {
  if (SYN) return Promise.resolve(SYN);
  if (!synLoading) synLoading = getJSON(dataUrl("syn.json")).then((s) => (SYN = s)).catch(() => (SYN = {}));
  return synLoading;
}

// --- categories -----------------------------------------------------------------------------------------------------------
function catName(li) { return META.leaves[li].replace("/", " › "); }
function inCat(i, cat) {
  if (!cat) return true;
  const want = (li) => (cat.includes("/") ? META.leaves[li] === cat : leafTop[li] === cat);
  if (want(IDX.c[i])) return true;
  const a = IDX.a[i];
  return !!a && a.some(want);
}
function buildTree() {
  const ul = $("tree");
  let h = `<li class="top"><button type="button" data-cat="" aria-pressed="true"><span>All entries</span><span class="n">${fmt(NE)}</span></button></li>`;
  for (const sec of META.tree) {
    h += `<li class="sec" aria-hidden="true">${esc(sec.s)}</li>`;
    for (const top of sec.tops) {
      const n = top.leaves.reduce((s, l) => s + l.n, 0);
      if (!n) continue;
      const single = top.leaves.length === 1;
      h += `<li class="top"><button type="button" data-cat="${esc(single ? top.t + "/" + top.leaves[0].l : top.t)}" aria-pressed="false"><span>${esc(top.t)}</span><span class="n">${fmt(n)}</span></button>`;
      if (!single) {
        h += "<ul>";
        for (const l of top.leaves) if (l.n) h += `<li><button type="button" data-cat="${esc(top.t + "/" + l.l)}" aria-pressed="false"><span>${esc(l.l)}</span><span class="n">${fmt(l.n)}</span></button></li>`;
        h += "</ul>";
      }
      h += "</li>";
    }
  }
  ul.innerHTML = h;
  ul.addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-cat]"); if (!b) return;
    state.cat = b.dataset.cat; state.word = state.word;
    if (matchMedia("(max-width: 760px)").matches) $("treeBox").open = false;
    applyState(); writeHash(false);
  });
  if (matchMedia("(max-width: 760px)").matches) $("treeBox").open = false;
}
function syncTree() {
  for (const b of $("tree").querySelectorAll("button[data-cat]")) b.setAttribute("aria-pressed", String(b.dataset.cat === state.cat));
  $("treeSel").textContent = state.cat ? state.cat.replace("/", " › ") : "";
}

// --- search -----------------------------------------------------------------------------------------------------------------
const norm = (s) => s.toLowerCase().replace(/[’]/g, "'").replace(/[^\p{L}\p{N}'\- ]+/gu, " ").replace(/\s+/g, " ").trim();
function damerau(a, b, max) {
  const la = a.length, lb = b.length;
  if (Math.abs(la - lb) > max) return max + 1;
  let prev2 = null, prev = Array.from({ length: lb + 1 }, (_, j) => j);
  for (let i = 1; i <= la; i++) {
    const cur = [i]; let best = i;
    for (let j = 1; j <= lb; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      if (prev2 && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) v = Math.min(v, prev2[j - 2] + 1);
      cur.push(v); if (v < best) best = v;
    }
    if (best > max) return max + 1;
    prev2 = prev; prev = cur;
  }
  return prev[lb];
}
function passesShow(i) {
  const f = IDX.f[i];
  switch (state.show) {
    case "words": return !(f & F.PHRASE);
    case "phrases": return !!(f & F.PHRASE);
    case "split": return !!(f & F.SPLIT);
    case "pu": return !!(f & F.PU);
    default: return true;
  }
}
function computeResults() {
  const q = norm(state.q);
  const score = new Float64Array(NE);
  const out = [];
  if (q) {
    const lem = lemma(q);
    const qs = q.split(" ");
    for (let i = 0; i < NE; i++) {
      if (!inCat(i, state.cat) || !passesShow(i)) continue;
      const t = IDX.t[i];
      let s = 0;
      if (t === q) s = 1000;
      else if (lem && byTerm.get(lem) === i) s = 950;
      else if (IDX.v[i] && IDX.v[i].includes(q)) s = 900;
      else if (t.startsWith(q)) s = 700 - Math.min(100, t.length - q.length);
      else if (IDX.v[i] && IDX.v[i].some((v) => v.startsWith(q))) s = 650;
      else if (t.includes(" ") && (" " + t).includes(" " + q)) s = 500;
      else if (qs.length > 1 && qs.every((w) => t.includes(w))) s = 420;
      else if (q.length >= 3 && t.includes(q)) s = 300;
      if (s) { score[i] = s + Math.log10(1 + IDX.n[i]); out.push(i); }
    }
    if (out.length < 12 && q.length >= 3 && !q.includes(" ")) {
      const max = q.length >= 7 ? 2 : 1;
      for (let i = 0; i < NE; i++) {
        if (score[i] || !inCat(i, state.cat) || !passesShow(i)) continue;
        const t = IDX.t[i];
        if (t.includes(" ")) continue;
        const d = damerau(q, t, max);
        if (d <= max) { score[i] = 200 - 60 * d + Math.log10(1 + IDX.n[i]); out.push(i); }
      }
    }
  } else {
    // small function words stay out of the browse list unless their category is picked (search still finds them)
    for (let i = 0; i < NE; i++) if (inCat(i, state.cat) && passesShow(i) && (state.cat || IDX.c[i] !== grammarLeaf)) out.push(i);
  }
  const by = {
    rel: (a, b) => (q ? score[b] - score[a] : a - b),
    freq: (a, b) => IDX.n[b] - IDX.n[a],
    designs: (a, b) => IDX.d[b] - IDX.d[a] || IDX.n[b] - IDX.n[a],
    az: (a, b) => (IDX.t[a] < IDX.t[b] ? -1 : IDX.t[a] > IDX.t[b] ? 1 : 0),
    rare: (a, b) => IDX.n[a] - IDX.n[b],
  }[state.sort] || ((a, b) => a - b);
  out.sort(by);
  return out;
}
function badges(i) {
  const f = IDX.f[i]; let h = "";
  if (f & F.SPLIT) h += '<span class="badge split" title="A word splits into 3 or more tokenizer pieces">3+ pieces</span>';
  if (f & F.PU) h += `<span class="badge pu" title="${esc(`A piece that ${PRISM} reads as unknown`)}">Prism-unknown</span>`;
  return h;
}
const maxLog = () => Math.log10(1 + IDX.n[0]);
function rowHtml(i) {
  const n = IDX.n[i];
  const w = Math.max(2, (Math.log10(1 + n) / maxLog()) * 100);
  const cnt = `${fmt(n)} caption${n === 1 ? "" : "s"}`;
  return `<li><a class="row" href="#${esc(hashFor({ word: IDX.t[i] }))}" data-i="${i}"${i === current ? ' aria-current="true"' : ""}>` +
    `<span class="term">${esc(IDX.t[i])}${badges(i)}</span><span class="cnt">${cnt}</span>` +
    `<span class="cat">${esc(catName(IDX.c[i]))}${IDX.d[i] ? ` · ${fmt(IDX.d[i])} design${IDX.d[i] === 1 ? "" : "s"}` : ""}</span><span class="cnt"></span>` +
    `<span class="bar" aria-hidden="true"><i style="width:${w}%"></i></span></a></li>`;
}
function renderResults(reset) {
  if (reset) { results = computeResults(); shown = 0; $("results").innerHTML = ""; }
  const next = results.slice(shown, shown + PAGE);
  $("results").insertAdjacentHTML("beforeend", next.map(rowHtml).join(""));
  shown += next.length;
  const q = state.q.trim();
  $("libStatus").textContent = results.length
    ? `${fmt(results.length)} entr${results.length === 1 ? "y" : "ies"}${q ? ` for “${q}”` : ""}${state.cat ? " in " + state.cat.replace("/", " › ") : ""}`
    : "";
  if (!results.length) $("results").innerHTML = `<li class="empty">No entries match${q ? ` “${esc(q)}”` : ""}${state.cat ? " in this category" : ""}. ${q ? "Try a shorter word, the singular, or the prompt checker for close words." : ""}</li>`;
  $("moreBox").hidden = shown >= results.length;
  $("moreNote").textContent = shown < results.length ? `showing ${fmt(shown)} of ${fmt(results.length)}` : "";
  const chips = [];
  if (state.cat) chips.push(`<button type="button" class="chip" data-clear="cat" aria-label="Remove category filter ${esc(state.cat)}">${esc(state.cat.replace("/", " › "))} ✕</button>`);
  if (state.show !== "all") chips.push(`<button type="button" class="chip" data-clear="show" aria-label="Remove filter">${esc($("show").selectedOptions[0].textContent)} ✕</button>`);
  $("filt").innerHTML = chips.join("");
}

// --- entry card ---------------------------------------------------------------------------------------------------------
function highlight(text, i) {
  const words = [IDX.t[i], ...(IDX.v[i] || [])].sort((a, b) => b.length - a.length).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/ /g, "[ ,]+"));
  const re = new RegExp(`(^|[^\\p{L}\\p{N}])(${words.join("|")})(?=$|[^\\p{L}\\p{N}])`, "giu");
  let out = "", last = 0, m;
  while ((m = re.exec(text))) {
    const s = m.index + m[1].length;
    out += esc(text.slice(last, s)) + "<mark>" + esc(m[2]) + "</mark>"; last = s + m[2].length;
  }
  return out + esc(text.slice(last));
}
function tokChips(tk) {
  if (!tk) return "";
  const pu = new Set(tk.u || []);
  return tk.p.map((p, k) => {
    const isPu = pu.has(tk.i[k]);
    const lab = `token ${k + 1}: "${p.replace(/▁/g, "␣")}", id ${tk.i[k]}${isPu ? `, ${PRISM} reads it as unknown` : ""}`;
    const body = esc(p).replace(/▁/g, '<span class="sp" aria-hidden="true">␣</span>');
    return `<span class="tk c${k % 4}${isPu ? " pu" : ""}" title="${esc(lab)}" aria-label="${esc(lab)}"><span class="p">${body}</span>${isPu ? '<span class="lab">P?</span>' : ""}</span>`;
  }).join("");
}
function termLink(t, c) {
  const i = byTerm.get(t);
  if (i === undefined) return `<span class="w">${esc(t)}${c != null ? `<span class="c">${fmt(c)}</span>` : ""}</span>`;
  return `<a href="#${esc(hashFor({ word: t }))}" data-i="${i}">${esc(t)}${c != null ? `<span class="c">${fmt(c)}</span>` : ""}</a>`;
}
async function showDetail(i, focus) {
  current = i;
  for (const a of $("results").querySelectorAll("a.row")) a.toggleAttribute("aria-current", +a.dataset.i === i);
  const box = $("detail");
  box.innerHTML = `<p class="empty">Loading “${esc(IDX.t[i])}”…</p>`;
  let d;
  try { d = await detailOf(i); } catch (e) { box.innerHTML = `<p class="empty">Could not load this entry: ${esc(e.message)}</p>`; return; }
  if (current !== i) return;
  d = d || {};
  const t = IDX.t[i], n = IDX.n[i];
  const cats = [IDX.c[i], ...(IDX.a[i] || [])];
  const path = cats.map((li) => { const [top, leaf] = META.leaves[li].split("/"); return `<button type="button" data-cat="${esc(top)}">${esc(top)}</button> › <button type="button" data-cat="${esc(top + "/" + leaf)}">${esc(leaf)}</button>`; }).join("<br>also: ");
  const s = d.s || [], st = s.reduce((a, b) => a + b, 0);
  const GC = ["var(--k-krea)", "var(--k-az)", "var(--k-other)"], G = (META.groups || []).map((g, k) => ({ g, n: s[k] || 0, c: GC[k] })).filter((x) => x.n);
  const pct = (v) => (st ? (v / st) * 100 : 0);
  let h = `<button type="button" class="btn back" data-back>← Back to results</button>`;
  h += `<h2 class="big">${esc(t)}</h2><div class="path">${path}</div><div>${badges(i)}</div>`;
  h += `<div class="stats"><div class="stat"><b>${fmt(n)}</b><span>captions</span></div><div class="stat"><b>${fmt(IDX.d[i])}</b><span>designs</span></div></div>`;
  if (st) {
    h += `<h3>Sources</h3><div class="mix" role="img" aria-label="${esc(G.map((x) => `${x.g} ${Math.round(pct(x.n))}%`).join(", "))}">` +
      G.map((x) => `<i style="width:${pct(x.n)}%;background:${x.c}"></i>`).join("") + `</div>` +
      `<div class="mixl">${G.map((x) => `<span><span class="sw" style="background:${x.c}"></span>${esc(x.g)} ${fmt(x.n)}</span>`).join("")}</div>`;
  }
  if (IDX.v[i]) h += `<p class="note">Also written: ${IDX.v[i].map(esc).join(", ")}</p>`;
  if (d.th) h += `<h3>Training sprites</h3><div class="thumbs" id="thumbs" aria-label="Four training sprites whose captions use “${esc(t)}”"></div>`;
  if (d.e && d.e.length) h += `<h3>Example captions</h3><ul class="exlist">${d.e.map((c) => `<li>${highlight(c, i)}</li>`).join("")}</ul>`;
  if (d.tk) {
    const multi = d.tk.w.some((k) => k >= 3), pu = (d.tk.u || []).length;
    h += `<h3>How it tokenizes</h3><div class="toksmall">${tokChips(d.tk)}</div><p class="note">${d.tk.p.length} piece${d.tk.p.length === 1 ? "" : "s"} after a space, as it appears mid-prompt.` +
      `${multi ? " A word here splits into 3 or more pieces, so the encoder sees it as a rarer, spelled-out word." : ""}` +
      `${pu ? ` ${pu} piece${pu === 1 ? " is" : "s are"} outside ${esc(PRISM)}'s vocabulary and read${pu === 1 ? "s" : ""} as unknown with that encoder (T5Gemma 2B reads ${pu === 1 ? "it" : "them"} normally).` : ""}</p>`;
  }
  if (d.nb && d.nb.length) h += `<h3>Appears with</h3><div class="words">${[...d.nb].sort((a, b) => b[1] - a[1]).map(([w, c]) => termLink(w, c)).join("")}</div><p class="note">Words and phrases that share captions with it more often than chance, sorted by the number of shared captions.</p>`;
  if ((d.b && d.b.length) || (d.af && d.af.length)) {
    const li = (arr, before) => arr.map(([w, c]) => { const ph = before ? `${w} ${t}` : `${t} ${w}`; return `<li>${byTerm.has(ph) ? termLink(ph) : `<span>${esc(ph)}</span>`}<span>${fmt(c)}</span></li>`; }).join("");
    h += `<h3>Common combinations</h3><div class="combos"><div><h4>word before</h4><ol>${li(d.b || [], true) || '<li class="note">none</li>'}</ol></div><div><h4>word after</h4><ol>${li(d.af || [], false) || '<li class="note">none</li>'}</ol></div></div>`;
  }
  const mname = META.methods[d.m] || "none";
  h += `<p class="note">Category from ${esc(METHOD_TEXT[mname] || mname)}.</p>`;
  h += `<div class="cardactions"><button type="button" class="btn" data-try>Try it in the prompt checker</button><button type="button" class="btn" data-copy>Copy link</button></div>`;
  box.innerHTML = h;
  if (d.th) drawThumbs(d.th, t);
  if (focus) { box.focus({ preventScroll: true }); if (matchMedia("(max-width: 1180px)").matches) box.scrollIntoView({ block: "start" }); }
}
const sheetCache = new Map();
function drawThumbs([sheet, slot], term) {
  const T = META.thumbs, box = $("thumbs"); if (!box) return;
  if (!sheetCache.has(sheet)) sheetCache.set(sheet, new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error("sheet")); im.src = `thumbs/${MODEL}/s${sheet}.webp`; }));
  sheetCache.get(sheet).then((im) => {
    if (!box.isConnected) return;
    for (let k = 0; k < T.per; k++) {
      const cell = slot * T.per + k, x = (cell % T.cols) * T.size, y = Math.floor(cell / T.cols) * T.size;
      const c = document.createElement("canvas"); c.width = c.height = T.size; c.className = "spr";
      c.setAttribute("role", "img"); c.setAttribute("aria-label", `training sprite ${k + 1} for ${term}`);
      const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(im, x, y, T.size, T.size, 0, 0, T.size, T.size);
      box.appendChild(c);
    }
  }).catch(() => { sheetCache.delete(sheet); box.textContent = "Thumbnails could not be loaded."; });
}

// --- normalisation shared with the checker ------------------------------------------------------------------------------
const IRREG = { men: "man", women: "woman", children: "child", feet: "foot", teeth: "tooth", geese: "goose", mice: "mouse", people: "person",
  leaves: "leaf", knives: "knife", wolves: "wolf", halves: "half", shelves: "shelf", elves: "elf", dwarves: "dwarf", hooves: "hoof", scarves: "scarf",
  cacti: "cactus", fungi: "fungus", tomatoes: "tomato", potatoes: "potato" };
function lemma(w) {
  if (byTerm.has(w)) return w;
  if (forms.has(w)) return IDX.t[forms.get(w)];
  if (IRREG[w] && byTerm.has(IRREG[w])) return IRREG[w];
  if (w.endsWith("'s") && byTerm.has(w.slice(0, -2))) return w.slice(0, -2);
  const c = [];
  if (w.length >= 4 && w.endsWith("s") && !/(ss|us|is)$/.test(w)) {
    if (w.endsWith("ies")) c.push(w.slice(0, -3) + "y");
    if (w.endsWith("ves")) c.push(w.slice(0, -3) + "f", w.slice(0, -3) + "fe");
    if (/(ches|shes|xes|zes|oes)$/.test(w)) c.push(w.slice(0, -2));
    c.push(w.slice(0, -1));
  }
  for (const x of c) if (byTerm.has(x)) return x;
  return null;
}

// --- prompt checker -------------------------------------------------------------------------------------------------------
const SEG = /[,;:()[\]]|\.(?:\s|$)/;
function matchPrompt(text) {
  const units = [];
  const low = text.toLowerCase().replace(/’/g, "'");
  // split into segments, keep offsets
  let start = 0;
  const segs = [];
  for (let k = 0; k <= low.length; k++) {
    const ch = low[k];
    if (k === low.length || /[,;:()[\]]/.test(ch) || (ch === "." && (k + 1 === low.length || /\s/.test(low[k + 1])))) { segs.push([start, k]); start = k + 1; }
  }
  const wre = /[\p{L}\p{N}]+(?:['-][\p{L}\p{N}]+)*/gu;
  for (const [s0, s1] of segs) {
    const seg = low.slice(s0, s1);
    if (/^\s*"/.test(seg)) { /* quoted text is left alone */ }
    const ws = []; let m;
    wre.lastIndex = 0;
    while ((m = wre.exec(seg))) ws.push({ w: m[0], s: s0 + m.index, e: s0 + m.index + m[0].length, l: lemma(m[0]) });
    for (let k = 0; k < ws.length;) {
      let hit = null;
      const cand = phraseFirst.get(ws[k].l || ws[k].w) || [];
      for (const pi of cand) {
        const pw = IDX.t[pi].split(" ");
        if (k + pw.length > ws.length) continue;
        let ok = true;
        for (let j = 0; j < pw.length; j++) { const x = ws[k + j]; if ((x.l || x.w) !== pw[j]) { ok = false; break; } }
        if (ok) { hit = { i: pi, len: pw.length }; break; }
      }
      if (hit) { units.push({ text: text.slice(ws[k].s, ws[k + hit.len - 1].e), s: ws[k].s, e: ws[k + hit.len - 1].e, i: hit.i, words: ws.slice(k, k + hit.len) }); k += hit.len; }
      else { const x = ws[k]; units.push({ text: text.slice(x.s, x.e), s: x.s, e: x.e, i: x.l != null ? byTerm.get(x.l) : -1, words: [x] }); k++; }
    }
  }
  for (const u of units) {
    if (u.i == null || u.i < 0) u.st = /^\d+$/.test(u.text) ? "func" : "unknown";
    else if (IDX.c[u.i] === grammarLeaf) u.st = "func";
    else if (IDX.n[u.i] >= META.rareBelow) u.st = "known";
    else u.st = "rare";
  }
  return units;
}
let units = [], openUnit = -1, tkResult = null;
function unitSub(u) {
  if (u.st === "func") return "small word";
  if (u.i < 0) return "not in captions";
  return `${fmt(IDX.n[u.i])} caption${IDX.n[u.i] === 1 ? "" : "s"}`;
}
function renderUnits() {
  const text = $("pr").value;
  units = matchPrompt(text);
  if (openUnit >= units.length) openUnit = -1;
  $("wm").innerHTML = units.length ? units.map((u, k) => {
    const lab = `${u.text}: ${u.st === "known" ? "common" : u.st === "rare" ? "rare" : u.st === "func" ? "small word" : "not in the captions"}, ${unitSub(u)}`;
    return u.st === "func" ? `<span class="wm func" data-k="${k}" aria-label="${esc(lab)}"><span class="w"><span class="dot"></span>${esc(u.text)}</span></span>`
      : `<button type="button" class="wm ${u.st}" data-k="${k}" aria-expanded="${k === openUnit}" aria-label="${esc(lab)}"><span class="w"><span class="dot"></span>${esc(u.text)}</span><span class="s">${unitSub(u)}${u.i >= 0 && IDX.t[u.i] !== u.text.toLowerCase() ? " · " + esc(IDX.t[u.i]) : ""}</span></button>`;
  }).join("") : '<span class="empty">Type a prompt above.</span>';
  if (openUnit >= 0) openWord(openUnit); else $("wmDetail").innerHTML = "";
}
async function suggestions(u) {
  const w = u.text.toLowerCase(), out = new Map();
  const add = (t, why) => { const i = byTerm.get(t); if (i === undefined || i === u.i || out.has(t) || IDX.c[i] === grammarLeaf) return; if (IDX.n[i] < META.rareBelow) return; out.set(t, why); };
  const syn = await loadSyn();
  for (const key of [w, u.words.length === 1 ? u.words[0].l : null, u.words.map((x) => x.l || x.w).join(" ")]) if (key && syn[key]) syn[key].forEach((t) => add(t, "similar meaning"));
  if (u.words.length === 1 && w.length >= 3) {
    const max = w.length >= 7 ? 2 : 1, cands = [];
    for (let i = 0; i < NE; i++) {
      if (IDX.n[i] < META.rareBelow || (IDX.f[i] & F.PHRASE)) continue;
      const t = IDX.t[i];
      if (Math.abs(t.length - w.length) > max) continue;
      const d = damerau(w, t, max);
      if (d > 0 && d <= max) cands.push([d, -IDX.n[i], t]);
    }
    cands.sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, 4).forEach((c) => add(c[2], "close spelling"));
    if (w.length >= 4) {
      const pre = [];
      for (let i = 0; i < NE; i++) if (IDX.n[i] >= META.rareBelow && IDX.t[i].startsWith(w) && IDX.t[i] !== w) pre.push(i);
      pre.sort((a, b) => IDX.n[b] - IDX.n[a]).slice(0, 3).forEach((i) => add(IDX.t[i], "starts the same"));
    }
    if (w.includes("-")) w.split("-").forEach((p) => { const l = lemma(p); if (l) add(l, "part of the word"); });
  }
  if (u.words.length > 1) u.words.forEach((x) => { if (x.l) add(x.l, "single word"); });
  if (u.i >= 0) {   // rare: also its strongest neighbours
    try { const d = await detailOf(u.i); (d && d.nb || []).slice(0, 3).forEach(([t]) => add(t, "appears with it")); } catch (_) { /* ignore */ }
  }
  return [...out].slice(0, 8);
}
async function openWord(k) {
  openUnit = k;
  for (const b of $("wm").querySelectorAll("button.wm")) b.setAttribute("aria-expanded", String(+b.dataset.k === k));
  const u = units[k], box = $("wmDetail"); if (!u) { box.innerHTML = ""; return; }
  const w = u.text.toLowerCase();
  let h = `<b>${esc(u.text)}</b> `;
  if (u.st === "known") h += `is common in the captions: ${fmt(IDX.n[u.i])} captions, ${fmt(IDX.d[u.i])} designs.`;
  else if (u.st === "rare") h += `is rare: only ${fmt(IDX.n[u.i])} caption${IDX.n[u.i] === 1 ? "" : "s"}. The model may not draw it reliably.`;
  else h += QUALITY.has(w) ? "is not in the captions. Solstice captions only describe the sprite, so quality and camera tags have no learned meaning." : "is not in the captions, so the model has not learned it from its training text (the encoder may still place it near similar words).";
  if (u.i >= 0) h += ` <a href="#${esc(hashFor({ word: IDX.t[u.i] }))}" data-lib="${u.i}">Open “${esc(IDX.t[u.i])}” in the library</a>`;
  box.innerHTML = h + '<div class="sugg" aria-label="Suggestions"><span class="note" style="margin:0">Finding close words…</span></div>';
  const sg = await suggestions(u);
  if (openUnit !== k || !box.isConnected) return;
  box.querySelector(".sugg").innerHTML = sg.length
    ? `<span class="note" style="margin:0">Try:</span>` + sg.map(([t, why]) => { const i = byTerm.get(t); return `<button type="button" data-rep="${esc(t)}" title="${esc(why)}: ${fmt(IDX.n[i])} captions. Click to use it in the prompt.">${esc(t)}<span class="c">${fmt(IDX.n[i])}</span></button>`; }).join("")
    : '<span class="note" style="margin:0">No close library words found.</span>';
  if (tkResult) highlightTokens(u);
}
function highlightTokens(u) {
  const out = $("tkOut");
  out.querySelectorAll(".tk.hl").forEach((x) => x.classList.remove("hl"));
  if (!u || !tkResult) return;
  for (const w of tkResult.words) if (w.s >= u.s && w.e <= u.e) for (const k of w.toks) { const el = out.querySelector(`.tk[data-k="${k}"]`); if (el) el.classList.add("hl"); }
}
function replaceUnit(k, t) {
  const u = units[k], ta = $("pr"); if (!u) return;
  ta.value = ta.value.slice(0, u.s) + t + ta.value.slice(u.e);
  openUnit = -1;
  checkerChanged();
  const nk = units.findIndex((x) => x.s === u.s);
  if (nk >= 0) openWord(nk);
}

// tokens (chip rendering from the Embedding Atlas viewer)
const hex = (n, w) => n.toString(16).toUpperCase().padStart(w, "0");
const uplus = (ch) => "U+" + hex(ch.codePointAt(0), 4);
function showPiece(t) {
  if (t.kind === "byte") return esc(hex(t.byte, 2));
  if (t.kind === "unk") return "?";
  let out = "";
  for (const ch of t.p) {
    if (ch === "▁") out += '<span class="sp" aria-hidden="true">␣</span>';
    else if (ch === "\n" || ch === "\r") out += '<span class="sp">↵</span>';
    else if (/[\p{C}\p{Z}]/u.test(ch)) out += `<span class="sp">${uplus(ch)}</span>`;
    else out += esc(ch);
  }
  return out;
}
function readable(t) {
  if (t.kind === "byte") return `byte 0x${hex(t.byte, 2)} (${t.jb + 1} of ${t.nb} for ${t.ch ? `"${t.ch}" ${uplus(t.ch)}` : "a character"})`;
  if (t.kind === "unk") return "unknown token";
  return '"' + t.p.replace(/▁/g, "␣").replace(/[\p{C}]/gu, (c) => uplus(c)) + '"';
}
function tokLabel(t) {
  const flags = [t.pre && "prefix", t.kind === "byte" && "byte fallback", t.kind === "unk" && "unknown", t.kind === "spec" && "special token",
    t.rare && "part of a rare word", (t.pu || t.pub) && `${PRISM} reads it as unknown`, t.cut && "past the 64-token limit, dropped"].filter(Boolean);
  return `Token ${t.k + 1}: ${readable(t)}, id ${t.id}${flags.length ? ", " + flags.join(", ") : ""}`;
}
function renderTokens() {
  const out = $("tkOut");
  if (!SPLTok.ready) { out.innerHTML = ""; tkResult = null; return; }
  const usePrefix = $("prPrefix").checked, showIds = $("prIds").checked, TK = SPLTok.TKZ;
  const R = SPLTok.analyse($("pr").value, usePrefix); tkResult = R;
  const kept = Math.min(R.total, TK.max), cut = R.total - kept, cap = R.total - R.nPre;
  const sum = [`<span><b>${R.total}</b> / ${TK.max} tokens</span>`,
    usePrefix ? `<span>prefix ${R.nPre} · prompt ${cap} (room for ${Math.max(0, TK.max - R.nPre)})</span>` : "<span>no prefix</span>",
    R.nUnk ? `<span class="warn">⚠ ${R.nUnk} unknown</span>` : "", R.nByte ? `<span class="warn">⚠ ${R.nByte} byte-fallback</span>` : "",
    SPLTok.remapReady ? `<span class="${R.nPu ? "warn" : ""}">${R.nPu ? "⚠ " : ""}${R.nPu} Prism-unknown</span>` : "",
    cut > 0 ? `<span class="warn">✂ ${cut} past the limit, dropped</span>` : `<span>${TK.max - R.total} to spare</span>`].join("");
  const preW = (Math.min(R.nPre, TK.max) / TK.max) * 100, capW = (Math.min(cap, TK.max - Math.min(R.nPre, TK.max)) / TK.max) * 100;
  let chips = "";
  for (const t of R.T) {
    if (t.k === TK.max) chips += `<div class="cutline" role="separator">64-token limit · ${cut} token${cut === 1 ? "" : "s"} below never reach the encoder</div>`;
    const cls = ["tk", "c" + (t.k % 4)];
    if (t.pre) cls.push("pre"); if (t.rare) cls.push("rare"); if (t.pu) cls.push("pu"); if (t.kind !== "norm") cls.push(t.kind); if (t.cut) cls.push("cut");
    const lab = t.kind === "byte" ? '<span class="lab">⚠ byte</span>' : t.kind === "unk" ? '<span class="lab">unk</span>' : t.pu ? '<span class="lab">P?</span>' : "";
    const l = esc(tokLabel(t));
    chips += `<button type="button" class="${cls.join(" ")}" data-k="${t.k}" tabindex="${t.k === 0 ? 0 : -1}" title="${l}" aria-label="${l}"><span class="p">${showPiece(t)}</span>${lab}${showIds ? `<span class="n">${t.id}</span>` : ""}</button>`;
  }
  out.innerHTML = `<div class="tkz-sum">${sum}</div>` +
    `<div class="meter${cut > 0 ? " over" : ""}" role="img" aria-label="${kept} of ${TK.max} token positions used"><i class="pre" style="width:${preW}%"></i><i class="cap" style="left:${preW}%;width:${capW}%"></i></div>` +
    `<div class="chips" role="group" aria-label="Tokens">${chips || '<span class="empty">No tokens: the prompt is empty.</span>'}</div><div class="tkz-detail" aria-live="polite"></div>`;
  if (openUnit >= 0) highlightTokens(units[openUnit]);
}
function selectToken(k) {
  const R = tkResult, t = R && R.T[k]; if (!t) return;
  const out = $("tkOut");
  out.querySelectorAll(".tk.sel").forEach((x) => x.classList.remove("sel"));
  const el = out.querySelector(`.tk[data-k="${k}"]`); if (el) el.classList.add("sel");
  let h = `<b>#${k + 1}</b> ${esc(readable(t))} · id <b>${t.id}</b>`;
  if (t.pre) h += " · prefix"; if (t.cut) h += " · past the limit, dropped";
  if (t.pu) h += ` · ${esc(capFirst(PRISM))} maps this id to its unknown row (T5Gemma 2B keeps it)`;
  if (t.kind === "byte") h += " · byte fallback: spelled as UTF-8 bytes";
  if (t.kind === "unk") h += " · unknown token: the text it covers is lost";
  if (t.word) h += ` · word "${esc(t.word.text)}" = ${t.word.toks.length} piece${t.word.toks.length > 1 ? "s" : ""}`;
  out.querySelector(".tkz-detail").innerHTML = h;
}
let ckTimer = 0;
function checkerChanged() {
  renderUnits(); renderTokens();
  state.prompt = $("pr").value;
  clearTimeout(ckTimer); ckTimer = setTimeout(() => writeHash(false), 400);
}
let tkStarted = false;
function startTokenizer() {
  if (tkStarted) return; tkStarted = true;
  const st = $("tkStatus"), ps = $("puStatus");
  const status = (s, err) => { st.textContent = s; st.classList.toggle("err", !!err); };
  const go = () => {
    SPLTok.load(status).then(() => {
      const m = SPLTok.meta;
      status(`Tokenizer ready · ${fmt(m.size)} pieces · unknown id ${m.unkId}`);
      renderTokens();
    }).catch((e) => {
      tkStarted = false;
      st.innerHTML = `Could not load the tokenizer: ${esc(e.message)}. <button type="button" class="btn" id="tkRetry">Retry</button>`; st.classList.add("err");
      $("tkRetry").addEventListener("click", startTokenizer); console.error(e);
    });
    ps.textContent = "Loading the Prism vocabulary map…";
    modelKnown.then(() => SPLTok.loadRemap(dataUrl("prism_keep.bin"))).then(() => SPLTok.load(() => {})).then(() => {
      ps.textContent = `${capFirst(PRISM)} vocabulary map ready (${MODEL}) · keeps ${fmt(SPLTok.prismRows())} of ${fmt(SPLTok.meta.size)} pieces; dashed red tokens read as unknown in ${PRISM}`;
      renderTokens();
    }).catch((e) => { ps.textContent = `Prism-unknown flags unavailable (${e.message}).`; ps.classList.add("err"); console.warn(e); });
  };
  if (navigator.connection && navigator.connection.saveData) {
    st.innerHTML = 'Data saver is on. <button type="button" class="btn" id="tkLoad">Load the tokenizer (about 35 MB, once)</button>';
    $("tkLoad").addEventListener("click", go);
  } else go();
}

// --- hash state ------------------------------------------------------------------------------------------------------------
function hashFor(over) {
  const s = Object.assign({}, state, over), p = new URLSearchParams();
  if (VERS && MODEL !== VERS.default) p.set("model", MODEL);
  if (s.tab === "chk") { p.set("prompt", s.prompt); return p.toString().replace(/\+/g, "%20"); }
  if (s.tab === "stats") { p.set("tab", "stats"); return p.toString(); }
  if (s.word) p.set("word", s.word);
  if (s.q) p.set("q", s.q);
  if (s.cat) p.set("cat", s.cat);
  if (s.show !== "all") p.set("show", s.show);
  if (s.sort !== "rel") p.set("sort", s.sort);
  return p.toString().replace(/\+/g, "%20");
}
function writeHash(push) {
  const h = "#" + hashFor({});
  if (h === location.hash || (h === "#" && !location.hash)) return;
  if (push) history.pushState(null, "", h); else history.replaceState(null, "", h === "#" ? location.pathname + location.search : h);
}
function readHash() {
  const raw = location.hash.slice(1);
  const p = new URLSearchParams(raw);
  if (p.get("tab") === "stats") { state.tab = "stats"; return; }
  if (raw === "checker" || p.has("prompt")) { state.tab = "chk"; if (p.has("prompt")) state.prompt = p.get("prompt"); return; }
  state.tab = "lib";
  state.word = p.get("word") || ""; state.q = p.get("q") || ""; state.cat = p.get("cat") || "";
  state.show = p.get("show") || "all"; state.sort = p.get("sort") || "rel";
  if (state.cat && !META.leaves.some((l) => l === state.cat || l.split("/")[0] === state.cat)) state.cat = "";
}
let lastQuery = null;
function applyState(first) {
  setTab(state.tab, false);
  if (state.tab === "stats") return;
  if (state.tab === "chk") {
    if (state.prompt && $("pr").value !== state.prompt) $("pr").value = state.prompt;
    renderUnits(); startTokenizer(); renderTokens();
    return;
  }
  $("q").value = state.q; $("show").value = state.show; $("sort").value = state.sort;
  syncTree();
  const key = [state.q, state.cat, state.show, state.sort].join("\u0001");
  if (key !== lastQuery) { lastQuery = key; renderResults(true); }
  const i = state.word ? (byTerm.has(state.word) ? byTerm.get(state.word) : forms.get(state.word)) : undefined;
  if (i !== undefined && i !== current) showDetail(i, !first || matchMedia("(max-width: 1180px)").matches);
  else if (state.word && i === undefined) $("detail").innerHTML = `<p class="empty">“${esc(state.word)}” is not in the library. Try the search box or the prompt checker for close words.</p>`;
}
const TABS = [["lib", "tabLib", "panelLib"], ["chk", "tabChk", "panelChk"], ["stats", "tabStats", "panelStats"]];
function setTab(tab, write) {
  state.tab = tab;
  for (const [t, bt, pn] of TABS) {
    $(bt).setAttribute("aria-selected", String(t === tab)); $(bt).tabIndex = t === tab ? 0 : -1; $(pn).hidden = t !== tab;
  }
  if (tab === "chk") { startTokenizer(); }
  if (tab === "stats") loadStats();
  if (write) {
    if (tab === "chk") { state.prompt = $("pr").value; }
    writeHash(true);
    if (tab === "chk") { renderUnits(); renderTokens(); } else if (tab === "lib") { lastQuery = null; applyState(); }
  }
}

// --- model stats tab ----------------------------------------------------------------------------------------------------------
let statsLoading = null;
const SERIES_COLOUR = { krea: "var(--k-krea)", azyg0s: "var(--k-az)", other: "var(--k-other)", mixed: "var(--k-mix)" };
const pct = (a, b) => (100 * a / b).toFixed(1) + "%";
function loadStats() {
  if (statsLoading) return;
  statsLoading = getJSON(dataUrl("stats.json")).then(renderStats).catch((e) => {
    statsLoading = null; $("stStatus").textContent = "Could not load the stats: " + e.message; $("stStatus").classList.add("err");
  });
}
function renderStats(S) {
  const G = S.groups, tot = (m, i) => G.reduce((t, g) => t + m[g.id][i], 0), sum = (m, a, b) => { let t = 0; for (let i = a; i < b; i++) t += tot(m, i); return t; };
  const name = (id) => G.find((g) => g.id === id).name;
  const label = MODEL === S.model && VERS ? VERS.models.find((m) => m.id === S.model).label : S.model;
  $("stTitle").textContent = `Model stats: ${label}`;
  $("stLede").textContent = "Every training sprite belongs to a design: one subject drawn several times. Here is how many 32 px sprites each design has in this model's training set, and where they come from.";
  $("stKpis").innerHTML = [[fmt(S.designs), "designs"], [fmt(S.sprites), "sprites"], [String(S.median), "median sprites per design"], [S.mean.toFixed(1), "mean sprites per design"]]
    .map(([b, t]) => `<div class="kpi"><b>${b}</b><span>${t}</span></div>`).join("");
  $("stLegend").innerHTML = G.map((g) => `<span><i class="sw" style="background:${SERIES_COLOUR[g.id]}"></i>${esc(g.name)}</span>`).join("");
  const bars = (host, keys, data, max, unit) => {
    host.innerHTML = keys.map((k, i) => {
      const t = tot(data, i), lab = unit ? `${k} sprite${k === "1" ? "" : "s"}` : k.replace("-", "–");
      const segs = G.filter((g) => data[g.id][i] > 0).map((g) => `<i style="width:max(${data[g.id][i] / max * 100}%,2px);background:${SERIES_COLOUR[g.id]}"></i>`).join("");
      const tip = `${lab} per design: ${fmt(t)} designs (${pct(t, S.designs)}). ` + G.map((g) => `${g.name}: ${fmt(data[g.id][i])}`).join(", ");
      return `<div class="st-row" tabindex="0" title="${esc(tip)}" aria-label="${esc(tip)}"><span class="k">${esc(lab)}</span><div class="st-bar">${segs}</div><span class="v">${fmt(t)}</span></div>`;
    }).join("");
  };
  const nH = S.histLabels.length;
  bars($("stHist"), S.histLabels, S.hist, Math.max(...S.histLabels.map((_, i) => tot(S.hist, i))), true);
  const thin = sum(S.hist, 0, 3), core = sum(S.hist, 3, 6), tail = sum(S.hist, 6, nH);
  $("stCallout").innerHTML = `<b>${pct(core, S.designs)}</b> of designs have 4 to 6 sprites. <b>${pct(thin, S.designs)}</b> have 1 to 3, and <b>${pct(tail, S.designs)}</b> have 7 or more.`;
  $("stTailNote").textContent = `Designs with 7 or more sprites. They are ${pct(S.tailDesigns, S.designs)} of designs but hold ${pct(S.tailSprites, S.sprites)} of the sprites.`;
  bars($("stTail"), S.tailLabels, S.tail, Math.max(...S.tailLabels.map((_, i) => tot(S.tail, i))), false);
  $("stTop").innerHTML = S.top.map(([n, c]) => `<li><span>${esc(n)}</span><b>${fmt(c)}</b></li>`).join("");
  const ids = Object.keys(S.spritesBySource);
  $("stSplitNote").textContent = `Share of all ${fmt(S.sprites)} sprites.`;
  $("stSplit").innerHTML = ids.map((id) => `<i style="width:${S.spritesBySource[id] / S.sprites * 100}%;background:${SERIES_COLOUR[id]}"></i>`).join("");
  $("stSplitLab").innerHTML = ids.map((id) => `<span><i class="sw" style="background:${SERIES_COLOUR[id]}"></i>${esc(name(id))} · <b>${fmt(S.spritesBySource[id])}</b> (${pct(S.spritesBySource[id], S.sprites)})</span>`).join("");
  const NOTES = {
    krea: "<p><b>Krea 2.</b> Renders made for the project with Krea 2 and the project's own pixel-art LoRA. A Krea design is one written description, drawn several times.</p>",
    azyg0s: '<p><b>azyg0s.</b> The MIT-licensed <a href="https://huggingface.co/datasets/azygod/pixelart-172k">azygod/pixelart-172k</a> dataset on Hugging Face (formerly azyg0s). Its card says every image is AI-generated: mostly Krea 2 renders, plus sprites cut from generated sprite sheets.</p>',
    other: "<p><b>Older sources.</b> Sprites from the earlier datasets used for the beta. Later models train only on Krea 2 and azyg0s.</p>",
    mixed: "<p><b>" + (G.find((g) => g.id === "mixed") ? esc(name("mixed")) : "") + ".</b> Designs that hold sprites from more than one source.</p>",
  };
  $("stSources").innerHTML = G.map((g) => NOTES[g.id] || "").join("");
  const row = (lab, f) => `<tr><td>${lab}</td>${G.map((g) => `<td>${f(g.id)}</td>`).join("")}<td>${f(null)}</td></tr>`;
  $("stTable").innerHTML = `<thead><tr><th>Sprites per design</th>${G.map((g) => `<th>${esc(g.name)}</th>`).join("")}<th>All designs</th></tr></thead><tbody>` +
    S.histLabels.map((k, i) => row(k, (id) => fmt(id ? S.hist[id][i] : tot(S.hist, i)))).join("") +
    row("Total", (id) => fmt(id ? S.hist[id].reduce((a, b) => a + b, 0) : S.designs)) + "</tbody>";
  const V = VERS && VERS.models.find((m) => m.id === S.model);
  if (V && V.prismRows) {
    const k = [[fmt(V.prismRows), "rows in its embedding table"]];
    if (V.prismWords) k.push([fmt(V.prismWords), "most common English words covered"]);
    if (V.prismReserved) k.push([String(V.prismReserved), "reserved LoRA trigger tokens"]);
    $("stEnc").innerHTML = k.map(([b, t]) => `<div class="kpi"><b>${b}</b><span>${t}</span></div>`).join("");
    $("stEncNote").textContent = `${capFirst(V.prism || "Prism")} turns a prompt into what Solstice reads. A tokenizer piece without its own row reads as unknown; the prompt checker flags those pieces.` +
      (V.prismReserved ? ` The reserved tokens <unused0> to <unused${V.prismReserved - 1}> have their own rows for LoRA triggers.` : "");
    $("stEncBox").hidden = false;
  } else $("stEncBox").hidden = true;
  $("stStatus").textContent = ""; $("stBody").hidden = false;
}

// --- events ------------------------------------------------------------------------------------------------------------------
let qTimer = 0;
$("q").addEventListener("input", () => { clearTimeout(qTimer); qTimer = setTimeout(() => { state.q = $("q").value; if (state.q && state.sort !== "rel" && !$("sort").dataset.user) state.sort = "rel"; applyState(); writeHash(false); }, 80); });
$("q").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") { ev.preventDefault(); clearTimeout(qTimer); state.q = $("q").value; applyState(); if (results.length) { state.word = IDX.t[results[0]]; writeHash(true); showDetail(results[0], true); } }
  else if (ev.key === "Escape") { $("q").value = ""; state.q = ""; applyState(); writeHash(false); }
  else if (ev.key === "ArrowDown") { const a = $("results").querySelector("a.row"); if (a) { ev.preventDefault(); a.focus(); } }
});
$("show").addEventListener("change", () => { state.show = $("show").value; applyState(); writeHash(false); });
$("sort").addEventListener("change", () => { state.sort = $("sort").value; $("sort").dataset.user = "1"; applyState(); writeHash(false); });
$("more").addEventListener("click", () => { const k = shown; renderResults(false); const a = $("results").querySelectorAll("a.row")[k]; if (a) a.focus(); });
$("filt").addEventListener("click", (ev) => { const b = ev.target.closest("[data-clear]"); if (!b) return; if (b.dataset.clear === "cat") state.cat = ""; else state.show = "all"; applyState(); writeHash(false); });
function openFromLink(ev, i) {
  if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.button) return;
  ev.preventDefault();
  if (state.tab !== "lib") setTab("lib", false);
  state.word = IDX.t[i]; writeHash(true); applyState(); showDetail(i, true);
}
$("results").addEventListener("click", (ev) => { const a = ev.target.closest("a[data-i]"); if (a) openFromLink(ev, +a.dataset.i); });
$("results").addEventListener("keydown", (ev) => {
  const a = ev.target.closest("a.row"); if (!a) return;
  const all = [...$("results").querySelectorAll("a.row")], k = all.indexOf(a);
  if (ev.key === "ArrowDown" && k + 1 < all.length) { ev.preventDefault(); all[k + 1].focus(); }
  else if (ev.key === "ArrowUp") { ev.preventDefault(); (k > 0 ? all[k - 1] : $("q")).focus(); }
});
$("detail").addEventListener("click", (ev) => {
  const a = ev.target.closest("a[data-i]"); if (a) return openFromLink(ev, +a.dataset.i);
  const c = ev.target.closest("button[data-cat]"); if (c) { state.cat = c.dataset.cat; state.q = ""; applyState(); writeHash(false); $("resBox").scrollIntoView({ block: "start" }); return; }
  if (ev.target.closest("[data-back]")) { const r = $("results").querySelector('a.row[aria-current="true"]') || $("results").querySelector("a.row"); $("resBox").scrollIntoView({ block: "start" }); if (r) r.focus({ preventScroll: true }); return; }
  if (ev.target.closest("[data-try]")) { $("pr").value = IDX.t[current]; openUnit = -1; setTab("chk", true); return; }
  const cp = ev.target.closest("[data-copy]");
  if (cp) { const url = location.href.split("#")[0] + "#" + hashFor({ word: IDX.t[current], q: "", cat: "", show: "all", sort: "rel" }); copy(url, cp); }
});
function copy(text, btn) {
  const done = () => { const o = btn.textContent; btn.textContent = "Copied"; setTimeout(() => { btn.textContent = o; }, 1200); };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, () => prompt("Copy this link:", text));
  else prompt("Copy this link:", text);
}
// tabs
for (const [id, tab] of [["tabLib", "lib"], ["tabChk", "chk"], ["tabStats", "stats"]]) $(id).addEventListener("click", () => { if (state.tab !== tab) setTab(tab, true); });
$("tabLib").parentElement.addEventListener("keydown", (ev) => {
  if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft") return;
  const i = TABS.findIndex((t) => t[0] === state.tab), n = TABS.length, to = TABS[(i + (ev.key === "ArrowRight" ? 1 : n - 1)) % n];
  setTab(to[0], true); $(to[1]).focus();
});
// checker
let prTimer = 0;
$("pr").addEventListener("input", () => { clearTimeout(prTimer); prTimer = setTimeout(() => { openUnit = -1; checkerChanged(); }, 90); });
for (const id of ["prPrefix", "prIds"]) $(id).addEventListener("change", renderTokens);
$("prLink").addEventListener("click", () => { state.prompt = $("pr").value; copy(location.href.split("#")[0] + "#" + hashFor({ tab: "chk" }), $("prLink")); });
$("wm").addEventListener("click", (ev) => { const b = ev.target.closest("button.wm"); if (b) { const k = +b.dataset.k; if (k === openUnit) { openUnit = -1; b.setAttribute("aria-expanded", "false"); $("wmDetail").innerHTML = ""; highlightTokens(null); } else openWord(k); } });
$("wm").addEventListener("mouseover", (ev) => { const b = ev.target.closest(".wm[data-k]"); if (b) highlightTokens(units[+b.dataset.k]); });
$("wm").addEventListener("mouseleave", () => highlightTokens(openUnit >= 0 ? units[openUnit] : null));
$("wmDetail").addEventListener("click", (ev) => {
  const r = ev.target.closest("[data-rep]"); if (r) { replaceUnit(openUnit, r.dataset.rep); return; }
  const a = ev.target.closest("a[data-lib]"); if (a) openFromLink(ev, +a.dataset.lib);
});
const tkOut = $("tkOut");
tkOut.addEventListener("mouseover", (ev) => { const c = ev.target.closest(".tk[data-k]"); if (c) selectToken(+c.dataset.k); });
tkOut.addEventListener("focusin", (ev) => { const c = ev.target.closest(".tk[data-k]"); if (c) selectToken(+c.dataset.k); });
tkOut.addEventListener("click", (ev) => { const c = ev.target.closest(".tk[data-k]"); if (c) { tkOut.querySelectorAll(".tk[data-k]").forEach((x) => { x.tabIndex = -1; }); c.tabIndex = 0; c.focus(); selectToken(+c.dataset.k); } });
tkOut.addEventListener("keydown", (ev) => {
  const c = ev.target.closest(".tk[data-k]"); if (!c) return;
  const all = [...tkOut.querySelectorAll(".tk[data-k]")], i = all.indexOf(c);
  const j = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: all.length - 1 }[ev.key];
  if (j === undefined) return;
  ev.preventDefault(); const n = all[Math.max(0, Math.min(all.length - 1, j))];
  all.forEach((x) => { x.tabIndex = -1; }); n.tabIndex = 0; n.focus();
});
const EXAMPLES = [
  { label: "Short caption", p: "red potion bottle" },
  { label: "Typical caption", p: "knight in silver plate armour with a blue cape, holding a longsword, side view, facing left" },
  { label: "Unusual words", p: "a gonfalon and a brigandine, chiaroscuro lighting, bioluminescent axolotl, masterpiece" },
  { label: "US spelling", p: "gray armored robot with a colorful jewelry box" },
];
for (const ex of EXAMPLES) {
  const b = document.createElement("button"); b.type = "button"; b.className = "btn"; b.textContent = ex.label;
  b.addEventListener("click", () => { $("pr").value = ex.p; openUnit = -1; checkerChanged(); });
  $("prEx").appendChild(b);
}
// theme
const THEMES = ["auto", "light", "dark"];
function showTheme() { const t = document.documentElement.dataset.theme || "auto"; $("theme").textContent = `Theme: ${t}`; $("theme").setAttribute("aria-label", `Colour theme: ${t}. Click to change.`); }
$("theme").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme || "auto", nx = THEMES[(THEMES.indexOf(cur) + 1) % 3];
  if (nx === "auto") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = nx;
  try { if (nx === "auto") localStorage.removeItem("spl-theme"); else localStorage.setItem("spl-theme", nx); } catch (_) { /* private mode */ }
  showTheme();
});
showTheme();
// another model's data is a different library: reload the page for it (only one version is ever loaded)
function modelChanged() {
  if (!VERS) return false;
  const want = modelFromHash() || VERS.default;
  if (want === MODEL || !VERS.models.some((m) => m.id === want)) return false;
  location.reload();
  return true;
}
$("model").addEventListener("change", (e) => {
  const id = e.target.value;
  location.hash = id === VERS.default ? "" : "model=" + encodeURIComponent(id);
  if (!modelChanged()) location.reload();
});
window.addEventListener("popstate", () => { if (!modelChanged()) { readHash(); applyState(); } });
window.addEventListener("hashchange", () => { if (!modelChanged()) { readHash(); applyState(); } });
// test hooks
window.splDebug = { lemma, matchPrompt: (t) => matchPrompt(t).map((u) => ({ text: u.text, term: u.i >= 0 ? IDX.t[u.i] : null, st: u.st })),
  search: (q) => { const o = state.q; state.q = q; const r = computeResults().slice(0, 10).map((i) => IDX.t[i]); state.q = o; return r; },
  tokens: (t, p = true) => { const R = SPLTok.analyse(t, p); return { ids: R.T.map((x) => x.id), pu: R.T.filter((x) => x.pu).map((x) => x.id) }; } };
boot().catch((e) => { $("libStatus").textContent = "Could not load the library: " + e.message; $("libStatus").classList.add("err"); console.error(e); });
})();
