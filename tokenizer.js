"use strict";
// T5Gemma tokenizer + Prism 60M vocabulary map, loaded at runtime. Adapted from the Solstice Embedding Atlas tokenizer
// viewer: the tokenizer is used exactly as generate.py uses it (Gemma tokenizer from the ungated Prism 60M repo, pinned
// to the revision generate.py uses; prompt template "pixel art, 32px, <caption>"; no BOS/EOS; 64 tokens). Nothing is
// vendored: the tokenizer files and the Prism weights stay on Hugging Face.
window.SPLTok = (() => {
const TKZ = {
  repo: "ThalisAI/solstice-prism-60m-t5gemma2b",
  rev: "7ad3eea2abb2c4c181ad48a847303baf5f6181a8",
  lib: "https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.2.0/dist/tokenizers.min.mjs",
  libSri: "sha384-Tl2lMbeE3RCGFLOUGQ7LhvaagysxiOw/9dulz2sD6jxNa1MckRJQBbYdVHhOoqEs",
  prefix: "pixel art, 32px, ",
  max: 64,
  rareMin: 3,
  cache: "solstice-tokenizer-v1",
  remapCache: "solstice-prism-remap-v1",
};
const hub = (f) => `https://huggingface.co/${TKZ.repo}/resolve/${TKZ.rev}/${f}`;
let tok = null, meta = null, loading = null, remap = null, remapLoading = null, unkRow = -1;

async function openCache(name) { try { return await caches.open(name || TKZ.cache); } catch (_) { return null; } }
async function cachedFetch(url, label, onProgress) {
  const cache = await openCache();
  if (cache) { try { const hit = await cache.match(url); if (hit) return hit; } catch (_) { /* no cache */ } }
  let r;
  try { r = await fetch(url, { mode: "cors", credentials: "omit" }); }
  catch (e) { throw new Error(`${label} could not be downloaded (network error${navigator.onLine === false ? ", you are offline" : ""})`); }
  if (!r.ok) throw new Error(`${label}: HTTP ${r.status}`);
  const total = +r.headers.get("content-length") || 0, type = r.headers.get("content-type") || "application/octet-stream";
  let blob;
  if (r.body && r.body.getReader) {
    const reader = r.body.getReader(), parts = []; let got = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; if (onProgress) onProgress(got, total); }
    blob = new Blob(parts, { type });
  } else blob = await r.blob();
  const res = new Response(blob, { headers: { "content-type": type } });
  if (cache) { try { await cache.put(url, res.clone()); } catch (_) { /* quota: fine */ } }
  return res;
}
async function importPinned() {
  const code = await (await cachedFetch(TKZ.lib, "tokenizers.js")).text();
  if (!(window.crypto && crypto.subtle)) throw new Error("this page needs HTTPS (or localhost) to verify the tokenizer library");
  const dig = new Uint8Array(await crypto.subtle.digest("SHA-384", new TextEncoder().encode(code)));
  const sri = "sha384-" + btoa(String.fromCharCode(...dig));
  if (sri !== TKZ.libSri) { try { (await openCache())?.delete(TKZ.lib); } catch (_) { /* ignore */ } throw new Error("tokenizers.js failed its integrity check"); }
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  try { return await import(url); } finally { URL.revokeObjectURL(url); }
}
function buildMeta(tj) {
  const vocab = tj.model.vocab || {}, added = tj.added_tokens || [];
  const unkPiece = tj.model.unk_token;
  let unkId = unkPiece != null ? vocab[unkPiece] : undefined;
  if (unkId === undefined) { const a = added.find((t) => t.content === unkPiece); unkId = a ? a.id : -1; }
  return { unkId, unkPiece, byteFallback: !!tj.model.byte_fallback, special: new Set(added.filter((t) => t.special).map((t) => t.id)),
    size: Math.max(Object.keys(vocab).length, ...added.map((t) => t.id + 1)) };
}
function load(status) {
  if (tok) return Promise.resolve();
  if (loading) return loading;
  const mb = (n) => (n / 1048576).toFixed(1);
  loading = (async () => {
    status("Loading the tokenizer…");
    const mod = await importPinned();
    const [cfgRes, jsonRes] = await Promise.all([
      cachedFetch(hub("tokenizer_config.json"), "tokenizer_config.json"),
      cachedFetch(hub("tokenizer.json"), "tokenizer.json", (g, t) => status(`Downloading tokenizer.json from Hugging Face… ${mb(g)}${t ? " / " + mb(t) : ""} MB`)),
    ]);
    const cfg = await cfgRes.json();
    status("Building the tokenizer…");
    const tj = await jsonRes.json();
    tok = new mod.Tokenizer(tj, cfg); meta = buildMeta(tj);
  })().catch((e) => { loading = null; throw e; });
  return loading;
}

// --- Prism 60M vocabulary map ------------------------------------------------------------------------------------------
// model.safetensors holds `remap`, an int64 [256000] buffer: Gemma id -> row of Prism's pruned embedding table. Ids it
// does not keep map to the <unk> row. Only that tensor is read: 8-byte header length, the JSON header, then the slice.
async function rangeBytes(url, start, end) {
  let r;
  try { r = await fetch(url, { headers: { Range: `bytes=${start}-${end}` }, mode: "cors", credentials: "omit" }); }
  catch (e) { throw new Error("network error"); }
  if (r.status !== 206) { try { r.body && r.body.cancel(); } catch (_) { /* ignore */ } throw new Error(`no byte-range support (HTTP ${r.status})`); }
  const buf = new Uint8Array(await r.arrayBuffer());
  if (buf.length !== end - start + 1) throw new Error("short byte-range reply");
  return buf;
}
function loadRemap() {
  if (remap) return Promise.resolve(remap);
  if (remapLoading) return remapLoading;
  remapLoading = (async () => {
    const url = hub("model.safetensors"), key = url + "?tensor=remap";
    const cache = await openCache(TKZ.remapCache);
    let bytes = null;
    if (cache) { try { const hit = await cache.match(key); if (hit) bytes = new Uint8Array(await hit.arrayBuffer()); } catch (_) { /* ignore */ } }
    if (!bytes) {
      const head = await rangeBytes(url, 0, 7);
      const n = Number(new DataView(head.buffer).getBigUint64(0, true));
      if (!(n > 0 && n < 1e7)) throw new Error("unexpected safetensors header");
      const header = JSON.parse(new TextDecoder().decode(await rangeBytes(url, 8, 8 + n - 1)));
      const info = header.remap;
      if (!info || info.dtype !== "I64") throw new Error("no int64 remap tensor in the Prism weights");
      const [a, b] = info.data_offsets;
      bytes = await rangeBytes(url, 8 + n + a, 8 + n + b - 1);
      if (cache) { try { await cache.put(key, new Response(bytes, { headers: { "content-type": "application/octet-stream" } })); } catch (_) { /* quota */ } }
    }
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), len = bytes.byteLength / 8, out = new Int32Array(len);
    for (let i = 0; i < len; i++) out[i] = dv.getInt32(i * 8, true);   // values are < 2^31
    remap = out;
    return remap;
  })().catch((e) => { remapLoading = null; throw e; });
  return remapLoading;
}
function prismRows() { if (!remap) return 0; let m = 0; for (let i = 0; i < remap.length; i++) if (remap[i] > m) m = remap[i]; return m + 1; }
function isPrismUnknown(id) {
  if (!remap || !meta) return false;
  if (unkRow < 0) unkRow = remap[meta.unkId];
  return id !== meta.unkId && id < remap.length && remap[id] === unkRow;
}

// --- analysis (same as the atlas viewer, plus Prism-unknown flags) --------------------------------------------------
function analyse(text, usePrefix) {
  const full = (usePrefix ? TKZ.prefix : "") + text;
  const enc = tok.encode(full, { add_special_tokens: true });
  const ids = Array.from(enc.ids), pieces = enc.tokens;
  const norm = full.replace(/ /g, "▁");   // the tokenizer's only normalizer: " " -> "▁" (same length)
  const T = ids.map((id, k) => ({ k, id, p: pieces[k], s: -1, e: -1, kind: "norm" }));
  const byteRe = /^<0x([0-9A-F]{2})>$/;
  let pos = 0, aligned = true;
  for (let k = 0; k < T.length; k++) {
    const t = T[k], m = meta.byteFallback ? byteRe.exec(t.p) : null;
    if (meta.special.has(t.id) && t.id !== meta.unkId) t.kind = "spec";
    if (t.id === meta.unkId) {
      t.kind = "unk"; t.s = pos;
      const nx = T[k + 1]; let end = norm.length;
      if (nx && !byteRe.test(nx.p)) { const f = norm.indexOf(nx.p, pos + 1); if (f > pos) end = f; }
      t.e = end; pos = end; continue;
    }
    if (m && !norm.startsWith(t.p, pos)) {
      const lead = parseInt(m[1], 16), n = lead < 0x80 ? 1 : lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 1;
      const run = T.slice(k, k + n), bytes = run.map((r) => { const mm = byteRe.exec(r.p); return mm ? parseInt(mm[1], 16) : -1; });
      const ch = bytes.includes(-1) ? "" : new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes));
      const ok = ch && norm.startsWith(ch, pos);
      run.forEach((r, j) => { r.kind = "byte"; r.byte = bytes[j]; r.nb = n; r.jb = j; r.ch = ch; r.s = ok ? pos : -1; r.e = ok ? pos + ch.length : -1; });
      if (ok) pos += ch.length; else aligned = false;
      k += n - 1; continue;
    }
    if (norm.startsWith(t.p, pos)) { t.s = pos; t.e = pos + t.p.length; pos = t.e; }
    else aligned = false;
  }
  if (pos !== norm.length) aligned = false;
  const preLen = usePrefix ? TKZ.prefix.length - 1 : 0;
  let nPre = 0;
  if (usePrefix) nPre = aligned ? T.filter((t) => t.e <= preLen && t.e >= 0).length : tok.encode(TKZ.prefix.trimEnd(), { add_special_tokens: true }).ids.length;
  T.forEach((t) => { t.pre = t.k < nPre; t.cut = t.k >= TKZ.max; t.pu = t.kind === "norm" && isPrismUnknown(t.id); t.pub = t.kind === "byte" && isPrismUnknown(t.id); });
  const words = [];
  if (aligned) {
    const wre = /[\p{L}\p{N}\p{M}]+(?:['’-][\p{L}\p{N}\p{M}]+)*/gu; let mm;
    while ((mm = wre.exec(full))) {
      const ws = mm.index, we = ws + mm[0].length; if (ws < preLen) continue;
      const cover = T.filter((t) => t.s >= 0 && t.s < we && t.e > ws);
      const counted = cover.filter((t) => !/^▁?\p{Nd}$/u.test(t.p));
      const w = { text: mm[0], s: ws - (usePrefix ? TKZ.prefix.length : 0), e: we - (usePrefix ? TKZ.prefix.length : 0), toks: cover.map((t) => t.k), n: counted.length };
      cover.forEach((t) => { if (!t.word) t.word = w; });
      if (w.n >= TKZ.rareMin && /\p{L}/u.test(w.text) && !cover.some((t) => t.kind === "byte" || t.kind === "unk")) cover.forEach((t) => { t.rare = true; });
      words.push(w);
    }
  }
  return { full, T, words, aligned, nPre, total: T.length,
    nUnk: T.filter((t) => t.kind === "unk").length, nByte: T.filter((t) => t.kind === "byte").length, nPu: T.filter((t) => t.pu).length };
}
return {
  TKZ, load, loadRemap, analyse, isPrismUnknown, prismRows,
  get ready() { return !!tok; }, get remapReady() { return !!remap; }, get meta() { return meta; },
  encode: (t) => Array.from(tok.encode(t, { add_special_tokens: true }).ids),
};
})();
