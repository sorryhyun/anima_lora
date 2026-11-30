"""The review page's ``mainsub_det`` rows on a phone: one crop per screen, swiped, crops
embedded (one self-contained HTML file to send to a phone).

The rows are ``review_page.py``'s (same builders, reads and meta line) and the page keeps
its sorts, its ``has`` filter and ``reviewed last``. Every crop has to be in the file, so a
sort lists its first ``--n`` unreviewed rows (the rows the desktop page shows first with
``reviewed last`` on); the file holds the union. The export is the desktop page's TSV
(source, id, status, orig, new, sfx, sub), so ``apply_review.py`` takes it as is. State
lives in the phone browser's localStorage (when the viewer allows it), under one key for
every build: a row applied since shows as reviewed and leaves the export.

    python project/ocr_reader/labeling/mobile_review.py --out ~/m109_mobile/review.html \
        --flags output/ocr/eval/mainsub_det_reads_mainsub_1128_1413.parquet \
        --ruby output/ocr/furigana/ruby_all_read_u3p12.jsonl --ruby_fix output/ocr/furigana/agent \
        --mainsub output/ocr/mainsub/m109_mainsub.jsonl --n 300
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

from project.ocr_reader.core import manga109 as m109
from project.ocr_reader.labeling.review_page import (
    applied_state,
    furigana_rows,
    mainsub_rows,
    mark_over_cap,
    mark_read_match,
)

SRC = "mainsub_det"

PAGE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>M109 swipe review</title>
<style>
:root { --bg:#f6f5f1; --card:#fff; --ink:#1f1e1b; --mute:#6b6a64; --line:#dddbd3;
        --ok:#2f8a4c; --edit:#2a6fbf; --drop:#b8452f; --hl:#f3d36b; }
@media (prefers-color-scheme: dark) { :root { --bg:#161615; --card:#222220; --ink:#ecebe6;
        --mute:#9c9a93; --line:#3a3936; --hl:#6b5a1c; } }
* { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
html, body { margin:0; height:100%; background:var(--bg); color:var(--ink);
       font:15px/1.45 system-ui,"Hiragino Sans","Noto Sans CJK JP",sans-serif; overscroll-behavior:none; }
body { display:flex; flex-direction:column; height:100dvh; }
header { flex:none; padding:6px 10px; padding-top:max(6px, env(safe-area-inset-top));
         border-bottom:1px solid var(--line); }
header .l1 { display:flex; align-items:center; gap:6px; }
header .l2 { display:flex; gap:6px; margin-top:6px; align-items:center; }
header .pos { font-weight:600; font-variant-numeric:tabular-nums; }
header .st { color:var(--mute); font-size:12px; flex:1; font-variant-numeric:tabular-nums; }
select { font:inherit; font-size:13px; padding:4px; background:var(--card); color:var(--ink);
         border:1px solid var(--line); border-radius:6px; min-width:0; flex:1; }
header label { font-size:12px; color:var(--mute); display:flex; gap:3px; align-items:center; white-space:nowrap; }
button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink);
         border-radius:8px; padding:5px 10px; }
#track { flex:1; display:flex; overflow-x:auto; overflow-y:hidden; scroll-snap-type:x mandatory;
         scrollbar-width:none; }
#track::-webkit-scrollbar { display:none; }
.empty { padding:24px; color:var(--mute); }
.slide { flex:none; width:100vw; height:100%; scroll-snap-align:center; scroll-snap-stop:always;
         overflow-y:auto; padding:10px 12px 16px; }
.slide.ok { box-shadow: inset 0 4px 0 var(--ok); } .slide.edit { box-shadow: inset 0 4px 0 var(--edit); }
.slide.drop { box-shadow: inset 0 4px 0 var(--drop); } .slide.drop .boxes { opacity:.45; }
.crop { background:#fff; border-radius:8px; display:flex; justify-content:center; align-items:center;
        min-height:80px; padding:4px; }
.crop img { max-width:100%; max-height:42dvh; object-fit:contain; }
.crop img.small { height:min(160px, 42dvh); width:auto; }  /* small crops drawn larger */
.meta { color:var(--mute); font-size:12px; margin:4px 0 2px; word-break:break-all; }
.orig { font-size:14px; white-space:pre-wrap; margin:2px 0; }
.rd { font-size:14px; margin:4px 0; padding:6px 8px; border:1px dashed var(--line); border-radius:6px;
      display:flex; gap:8px; align-items:flex-start; }
.rd .t { flex:1; white-space:pre-wrap; word-break:break-all; }
.rd mark { background:var(--hl); color:inherit; border-radius:2px; } .rd del { color:var(--drop); }
.rd button { padding:2px 8px; font-size:12px; }
textarea { width:100%; font:inherit; font-size:18px; padding:8px; border:1px solid var(--line);
           border-radius:8px; background:var(--card); color:var(--ink); resize:none; }
.subta { font-size:16px; } .hassub .subta { border-color:#2a7fbf; }
footer { flex:none; display:flex; gap:8px; padding:8px 12px; padding-bottom:max(8px, env(safe-area-inset-bottom));
         border-top:1px solid var(--line); background:var(--bg); }
footer button { flex:1; padding:12px 0; font-size:16px; font-weight:600; }
footer .okb { background:var(--ok); color:#fff; border-color:var(--ok); flex:2; }
footer .drb { color:var(--drop); }
footer .rdb { color:var(--edit); border-color:var(--edit); flex:1.5; } footer .rdb:disabled { opacity:.35; }
#zoom { position:fixed; inset:0; background:#000; z-index:9; overflow:auto; display:none; }
#zoom img { display:block; margin:auto; background:#fff; }
#zoom .x { position:fixed; top:max(10px, env(safe-area-inset-top)); right:10px; z-index:10; }
#menu { position:fixed; inset:0; background:var(--bg); z-index:8; display:none; overflow:auto; padding:16px; }
#menu h2 { font-size:16px; margin:0 0 8px; } #menu .r { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0; }
#menu textarea { font-size:11px; height:30dvh; font-family:ui-monospace,monospace; }
.note { color:var(--mute); font-size:12px; }
.warnbar { background:var(--drop); color:#fff; font-size:12px; padding:4px 12px; display:none; }
</style></head><body>
<div class="warnbar" id="nostore">이 뷰어는 저장(localStorage)이 안 됩니다 — 닫기 전에 ☰ → 내보내기</div>
<header>
  <div class="l1"><span class="pos" id="pos"></span><span class="st" id="st"></span>
    <button id="prev">‹</button><button id="next">›</button><button id="menub">☰</button></div>
  <div class="l2"><select id="sort"></select>
    <select id="has" style="flex:0 1 auto"><option value="">has: all</option><option value="main">main only</option>
      <option value="sub">sub only</option><option value="both">main + sub</option>
      <option value="part">partly visible</option></select>
    <label><input type="checkbox" id="donelast" checked> reviewed last</label></div>
</header>
<div id="track"></div>
<footer><button class="drb" id="drop">✗ drop</button><button id="reset">↺</button>
  <button class="rdb" id="rdok">reader →</button><button class="okb" id="ok">✓ ok →</button></footer>
<div id="zoom"><button class="x" id="zx">✕</button><img id="zimg" alt=""></div>
<div id="menu">
  <h2>__TITLE__</h2>
  <div class="note" id="mstat"></div>
  <div class="r"><button id="copy">TSV 복사</button><button id="share">공유 (파일)</button>
    <button id="dl">다운로드</button></div>
  <div class="note">바뀐 행만 담깁니다 (데스크톱 Export와 같은 TSV). 채팅에 붙여넣거나 파일로 보내면 apply_review.py로 반영합니다.</div>
  <textarea id="tsv" readonly></textarea>
  <div class="r"><button id="mclose">닫기</button></div>
  <div class="note">스와이프 = 다음/이전 · ✓ ok = 칸에 있는 그대로 확정, 다음 · 칸을 고치면 바로 edit ·
    reader → = main을 reader 읽기 그대로 (sub는 칸 그대로), 다음 · main 비우기 = sub-only 행 · sub 비우기 = sub 없음 · 사진 탭 = 확대 (탭마다 ×2 / ×4 / 맞춤) ·
    정렬마다 미검토 앞쪽 __N__행이 들어 있습니다</div>
</div>
<script>
const ROWS = __ROWS__;
const ORDERS = __ORDERS__;
const SORTS = __SORTS__;
const READER = __READER__;
const SRC = "mainsub_det";
const KEY = "m109_mobile_v1";
const $ = id => document.getElementById(id);
let store = {}, canStore = true;
try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); localStorage.setItem(KEY + ":t", "1"); }
catch (e) { canStore = false; }
if (!canStore) $("nostore").style.display = "block";
const lsGet = (k, d) => { try { const v = localStorage.getItem(KEY + ":" + k); return v == null ? d : v; } catch (e) { return d; } };
const lsSet = (k, v) => { try { localStorage.setItem(KEY + ":" + k, v); } catch (e) {} };
let saveT = null;
const saveNow = () => { clearTimeout(saveT); saveT = null;
  try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} };
const save = () => { clearTimeout(saveT); saveT = setTimeout(saveNow, 300); };
addEventListener("pagehide", saveNow);
document.addEventListener("visibilitychange", () => { if (document.hidden) saveNow(); });
const esc = s => (s || "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
// a box's text as apply stores it (collapse_keep_lines; a typed "\n" is a break)
const norm = t => (t || "").replace(/\\n/g, "\n").split("\n").map(l => l.trim().replace(/\s+/g, " "))
                   .filter(l => l).join("\n");
const BR = "\n";
// one character as the diff compares it: NFKC (… kept; U+3000 → space) and curly quotes → straight
const foldCh = c => c === "…" ? c : c.normalize("NFKC").replace(/[“”„‟″]/g, '"').replace(/[‘’‚‛′]/g, "'");
// a text as the training target spaces it: whitespace runs → one space, line breaks kept
const tgt = t => [...(t || "").replace(/\\n/g, "\n")].map(foldCh).join("").split(/\r?\n/)
                 .map(l => l.trim().replace(/\s+/g, " ")).filter(l => l).join("\n");
// the read with its differences from the box marked (LCS, line breaks and spaces counted):
// <mark> = only in the read, <del> = box text the read lacks, at its place in the read
function readDiff(rd, box) {
  const a = [...tgt(rd)], b = [...tgt(box)];
  const n = a.length, m = b.length;
  const L = Array.from({length: n + 1}, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const tag = new Array(n).fill(""), miss = new Array(n + 1).fill("");
  let i = 0, j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && a[i] === b[j]) { i++; j++; }
    else if (j < m && (i >= n || L[i][j + 1] >= L[i + 1][j])) { miss[i] += b[j]; j++; }
    else { tag[i] = "x"; i++; }
  }
  const ws = s => esc(s).replace(/\n/g, "⏎").replace(/ /g, "␣");
  let out = "";
  for (let k = 0; k <= n; k++) {
    if (miss[k]) out += `<del>${ws(miss[k])}</del>`;
    if (k < n) out += tag[k] ? `<mark>${ws(a[k])}</mark>${a[k] === "\n" ? BR : ""}` : (a[k] === "\n" ? BR : esc(a[k]));
  }
  return out;
}
const readHtml = (x, box) => (box === x.text ? x.rm : tgt(x.rd) === tgt(box)) ? esc(tgt(x.rd)) : readDiff(x.rd, box);
// a row's state: the phone's edit, else what apply wrote (ap), else none
const stOf = x => { const v = store[x.id]; return v ? v.st : x.ap ? (x.ap === "drop" ? "drop" : "ok") : ""; };
const mainOf = x => { const v = store[x.id]; return v && v.main != null ? v.main : x.text; };
const subOf = x => { const v = store[x.id]; return v && v.sub != null ? v.sub : (x.sub || ""); };
const track = $("track"), sortSel = $("sort"), hasSel = $("has"), doneLast = $("donelast");
for (const [k, label] of SORTS) sortSel.add(new Option(`${label} (${ORDERS[k].length})`, k));
sortSel.value = lsGet("sort", SORTS[0][0]); if (!ORDERS[sortSel.value]) sortSel.value = SORTS[0][0];
hasSel.value = lsGet("has", ""); doneLast.checked = lsGet("donelast", "1") === "1";
let list = [], slides = [], cur = 0;
function stats() {
  let ok = 0, ed = 0, dr = 0;
  for (const x of list) { const s = stOf(x); if (s === "ok") ok++; else if (s === "edit") ed++; else if (s === "drop") dr++; }
  $("st").textContent = `ok ${ok} · edit ${ed} · drop ${dr} · 남음 ${list.length - ok - ed - dr}`;
  let n = 0; for (const x of ROWS) if (store[x.id]) n++;
  $("mstat").textContent = `이 폰에서 손댄 행 ${n} (전체 ${ROWS.length}행 중)`;
}
const cls = i => { const x = list[i], s = stOf(x);
  slides[i].className = "slide" + (s ? " " + s : "") + (subOf(x).trim() ? " hassub" : ""); };
function paint(i) { cls(i); stats(); if (i === cur) setRdb(); }
// a slide's content is built when it comes near the current one and emptied when far
// (thousands of textareas at once stall a phone browser); its values live in store
function fill(i) {
  const d = slides[i], x = d._x;
  d.innerHTML = `<div class="crop"><img alt="" decoding="async"${Math.max(x.w, x.h) < 160 ? ' class="small"' : ""}></div>
    <div class="meta">${esc(x.id)}${x.status ? " · " + esc(x.status) : ""} · sus ${x.sus.toFixed(1)}${x.why ? " (" + esc(x.why) + ")" : ""} · ${x.w}×${x.h}</div>
    ${x.note ? `<div class="meta">${esc(x.note)}</div>` : ""}
    <div class="boxes">
    ${x.rd != null ? `<div class="meta">${esc(x.rn || READER)}${x.rsfx ? " SFX:" : ""} (${x.conf.toFixed(3)})${x.rwhy ? " [" + esc(x.rwhy) + "]" : ""}</div>
      <div class="rd"><span class="t"></span><button class="use">↓ main</button></div>` : ""}
    <div class="meta">main (OCR:) · the largest text</div>
    <textarea class="mainta" rows="${Math.max(2, x.text.split("\n").length + 1)}" lang="ja"></textarea>
    <div class="meta">sub (OCR2:) · same crop · one item per line, reading order</div>
    <textarea class="subta" rows="${Math.max(2, (x.sub || "").split("\n").length + 1)}" lang="ja"></textarea>
    </div>`;
  const ta = d.querySelector(".mainta"), sa = d.querySelector(".subta"), rt = d.querySelector(".rd .t");
  ta.value = mainOf(x); sa.value = subOf(x);
  const paintRead = () => { if (rt) rt.innerHTML = readHtml(x, ta.value); };
  paintRead();
  const touch = () => {
    store[x.id] = {main: ta.value, sub: sa.value, st: norm(ta.value) === norm(x.text) ? "ok" : "edit"};
    save(); paint(i); paintRead();
  };
  ta.oninput = sa.oninput = touch;
  const use = d.querySelector(".use");
  if (use) use.onclick = () => { ta.value = x.rd; touch(); };
  d.querySelector(".crop img").onclick = () => openZoom(x.img);
  d._ta = ta; d._sa = sa; d._paintRead = paintRead; d._img = d.querySelector(".crop img");
  d._img.src = x.img;
}
function unfill(i) { const d = slides[i]; d.innerHTML = ""; d._ta = d._sa = d._img = d._paintRead = null; }
// the order is taken when a control changes, then held while swiping (desktop: per page)
function build() {
  const hv = hasSel.value;
  let r = ORDERS[sortSel.value].map(i => ROWS[i]);
  if (hv === "part") r = r.filter(x => x.part);
  else if (hv) r = r.filter(x => { const m = stOf(x) !== "drop" && !!mainOf(x).trim(), b = !!subOf(x).trim();
    return hv === "main" ? m && !b : hv === "sub" ? !m && b : m && b; });
  if (doneLast.checked) r = r.filter(x => !stOf(x)).concat(r.filter(x => stOf(x)));
  list = r; track.innerHTML = ""; loaded = new Set();
  const frag = document.createDocumentFragment();
  slides = list.map(x => { const d = document.createElement("section"); d._x = x; frag.appendChild(d); return d; });
  track.appendChild(frag);
  if (!list.length) track.innerHTML = `<div class="empty">이 조건에 맞는 행이 없습니다</div>`;
  list.forEach((_, i) => cls(i)); stats();
  cur = 0; track.scrollLeft = 0; setPos();
}
const go = i => { i = Math.max(0, Math.min(list.length - 1, i));
  track.scrollTo({left: i * track.clientWidth, behavior: "smooth"}); };
// crops are attached to the slides near the current one and dropped from far ones
let loaded = new Set();
function loadNear() {
  const want = new Set();
  for (let i = Math.max(0, cur - 3); i < Math.min(slides.length, cur + 5); i++) want.add(i);
  for (const i of loaded) if (!want.has(i) && Math.abs(i - cur) > 12 && slides[i]) {
    unfill(i); loaded.delete(i); }
  for (const i of want) if (!loaded.has(i)) { fill(i); loaded.add(i); }
}
const setRdb = () => { $("rdok").disabled = !list.length || list[cur].rd == null; };
const setPos = () => { $("pos").textContent = list.length ? `${cur + 1} / ${list.length}` : "0 / 0";
  loadNear(); setRdb(); };
let scT = null;
track.addEventListener("scroll", () => { clearTimeout(scT); scT = setTimeout(() => {
  const i = Math.round(track.scrollLeft / track.clientWidth);
  if (i !== cur) { if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
    cur = i; setPos(); } }, 60); }, {passive: true});
addEventListener("resize", () => { track.scrollLeft = cur * track.clientWidth; });
sortSel.onchange = () => { lsSet("sort", sortSel.value); build(); };
hasSel.onchange = () => { lsSet("has", hasSel.value); build(); };
doneLast.onchange = () => { lsSet("donelast", doneLast.checked ? "1" : "0"); build(); };
$("prev").onclick = () => go(cur - 1);
$("next").onclick = () => go(cur + 1);
$("ok").onclick = () => { if (!list.length) return;
  const x = list[cur], d = slides[cur];
  store[x.id] = {main: d._ta.value, sub: d._sa.value, st: norm(d._ta.value) === norm(x.text) ? "ok" : "edit"};
  save(); paint(cur); go(cur + 1); };
// the reader's read as the main, as it stands; the sub box kept
$("rdok").onclick = () => { if (!list.length) return;
  const x = list[cur], d = slides[cur]; if (x.rd == null) return;
  d._ta.value = x.rd;
  store[x.id] = {main: x.rd, sub: d._sa.value, st: norm(x.rd) === norm(x.text) ? "ok" : "edit"};
  d._paintRead(); save(); paint(cur); go(cur + 1); };
$("drop").onclick = () => { if (!list.length) return;
  store[list[cur].id] = {st: "drop", main: null, sub: null}; save(); paint(cur); };
$("reset").onclick = () => { if (!list.length) return;
  const x = list[cur], d = slides[cur];
  delete store[x.id]; d._ta.value = x.text; d._sa.value = x.sub || ""; d._paintRead(); save(); paint(cur); };
let zl = 0;
const zimg = $("zimg");
function openZoom(src) { zl = 0; zimg.src = src; zimg.style.width = "100vw"; $("zoom").style.display = "block"; }
zimg.onclick = () => { zl = (zl + 1) % 3; zimg.style.width = [100, 200, 400][zl] + "vw"; };
$("zx").onclick = () => { $("zoom").style.display = "none"; };
// export: the desktop page's TSV, rows whose state differs from what apply wrote
function tsv() {
  saveNow();
  const q = t => (t == null ? "" : t).replace(/\\/g, "\\\\").replace(/\t/g, "\\t").replace(/\n/g, "\\n");
  const lines = ["source\tid\tstatus\torig\tnew\tsfx\tsub"];
  for (const x of ROWS) {
    const v = store[x.id]; if (!v || !v.st) continue;
    if (v.st === "drop") { if (x.ap !== "drop") lines.push([SRC, x.id, "drop", q(x.text), "", "", ""].join("\t")); continue; }
    const m = norm(v.main), s = norm(v.sub), st = m === norm(x.text) ? "ok" : "edit";
    if (x.ap && x.ap !== "drop" && st === "ok" && s === norm(x.sub)) continue;
    lines.push([SRC, x.id, st, q(x.text), st === "edit" ? q(m) : "", "", s ? q(s) : "-"].join("\t"));
  }
  return lines.join("\n") + "\n";
}
// the phone's local time, MMDDHHMM
const fname = () => { const d = new Date(), z = n => String(n).padStart(2, "0");
  return `m109_mobile_${z(d.getMonth() + 1)}${z(d.getDate())}${z(d.getHours())}${z(d.getMinutes())}.tsv`; };
$("menub").onclick = () => { $("tsv").value = tsv(); stats(); $("menu").style.display = "block"; };
$("mclose").onclick = () => { $("menu").style.display = "none"; };
$("copy").onclick = async () => {
  const t = tsv(); $("tsv").value = t;
  try { await navigator.clipboard.writeText(t); $("copy").textContent = "복사됨 ✓"; }
  catch (e) { const a = $("tsv"); a.focus(); a.select();
    try { document.execCommand("copy"); $("copy").textContent = "복사됨 ✓"; }
    catch (e2) { $("copy").textContent = "직접 선택해서 복사"; } }
};
$("share").onclick = async () => {
  const t = tsv(), f = new File([t], fname(), {type: "text/plain"});
  try { if (navigator.canShare && navigator.canShare({files: [f]})) await navigator.share({files: [f], title: f.name});
        else await navigator.share({text: t}); }
  catch (e) { $("share").textContent = "공유 불가 — 복사 사용"; }
};
$("dl").onclick = () => { const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([tsv()], {type: "text/tab-separated-values"}));
  a.download = fname(); a.click(); };
build();
</script></body></html>
"""

# the desktop page's two read-based sorts (the reader's read against the box)
SORTS = [
    ("hd", "reader sure but disagrees"),
    ("lp", "lowest logprob first"),
]


def orders(rows: list[dict]) -> dict[str, list[dict]]:
    """Each sort's rows in the desktop page's order (``rows()`` in ``review_page.py``)."""

    def lp_key(x):
        if x.get("rd") is not None:
            lc = math.log(max(x["conf"], 1e-9))
            return 1e6 + lc if x.get("rm") else lc
        return 1e9

    def st(f, key):
        return sorted(filter(f, rows), key=key)

    return {
        "sus": st(None, lambda x: (-x["sus"], x["id"])),
        "lp": st(None, lambda x: (lp_key(x), x["id"])),
        "hd": st(lambda x: x.get("rd") and not x.get("rm"), lambda x: (-x["conf"], x["id"])),
        "nolf": st(None, lambda x: (x["lf"], -x["len"])),
        "furi": st(lambda x: x.get("rb"), lambda x: x["id"]),
        "furisus": st(lambda x: x.get("rb"), lambda x: (-x["rsus"], x["id"])),
        "mo": st(lambda x: x.get("mo"), lambda x: (x["mo"] not in ("wait", "held"), x["id"])),
        "id": st(None, lambda x: x["id"]),
        "todo": list(rows),
    }


def encode(path: Path, max_side: int, quality: int) -> tuple[str, int, int]:
    """The crop as a WebP data URI, its long side capped at ``max_side``; its source size."""
    im = Image.open(path)
    w, h = im.size
    im = im.convert("L" if im.mode in ("L", "1", "LA") else "RGB")
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=quality, method=4)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode(), w, h


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True, help="the HTML file to write")
    ap.add_argument("--flags", type=Path, nargs="+", help="ko_read.py reads (mainsub_det)")
    ap.add_argument("--ruby", type=Path)
    ap.add_argument("--ruby_fix", type=Path)
    ap.add_argument("--mainsub", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4000, help="unreviewed rows per sort")
    ap.add_argument("--max_side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip (deflate)")
    ap.add_argument(
        "--trained_main",
        action="store_true",
        help="only rows whose main trains (no main_out: wait / held / trim / empty)",
    )
    a = ap.parse_args()

    d = m109.derived_root()
    flags, readers = {}, []
    for p in a.flags or []:
        fl = pd.read_parquet(p)
        name = str(fl.reader.iloc[0]) if "reader" in fl else "v6"
        readers += [name] if name not in readers else []
        for f in fl.itertuples():
            flags[(f.source, f.id)] = f
    fur = furigana_rows(d, a.ruby, a.ruby_fix).get("furigana")
    applied = applied_state()
    data = {SRC: mainsub_rows(d, a.mainsub, fur, applied, flags)[SRC]}
    mark_over_cap(data, applied)
    mark_read_match(data)
    # the desktop page lists every row under the cap; the phone takes each sort's first
    # unreviewed rows (its order with ``reviewed last`` on)
    todo = [x for x in data[SRC] if not x.get("over") and not x.get("ap")]
    if a.trained_main:
        todo = [x for x in todo if not x.get("mo")]
    every = orders(todo)
    picked = {k: every[k][: a.n] for k, _ in SORTS}
    pool: dict[str, int] = {}
    for v in picked.values():
        for x in v:
            pool.setdefault(x["id"], len(pool))
    by_id = {x["id"]: x for x in todo}
    base = d.parent
    with ThreadPoolExecutor(8) as ex:
        enc = list(ex.map(lambda i: encode(base / by_id[i]["img"], a.max_side, a.quality), pool))
    rows = []
    for i, (img, w, h) in zip(pool, enc):
        x = by_id[i]
        rows.append(
            {k: x.get(k) for k in ("id", "text", "sub", "note", "status", "sus", "why", "part",
                                   "mo", "rb", "rd", "rm", "rn", "rwhy", "rsfx", "ap")}
            | dict(conf=x.get("conf", 0.0), img=img, w=w, h=h)
        )
    order_idx = {k: [pool[x["id"]] for x in v] for k, v in picked.items()}
    stamp = datetime.now().strftime("%m-%d %H:%M")
    html = (
        PAGE.replace(
            "__TITLE__",
            f"mainsub_det{' (trained main)' if a.trained_main else ''} · built {stamp}"
            f" · {len(todo)} unreviewed",
        )
        .replace("__N__", str(a.n))
        .replace("__READER__", json.dumps(" / ".join(readers) or "reader"))
        .replace("__SORTS__", json.dumps(SORTS))
        .replace("__ORDERS__", json.dumps(order_idx))
        .replace("__ROWS__", json.dumps(rows, ensure_ascii=False))
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    mb = a.out.stat().st_size / 1e6
    if a.zip:
        z = a.out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.write(a.out, a.out.name)
        print(f"[mobile] → {z} ({z.stat().st_size / 1e6:.1f} MB)")
    print(
        f"[mobile] {len(rows)} crops ({a.n} per sort of {len(todo)} unreviewed) → {a.out} ({mb:.1f} MB)"
    )


if __name__ == "__main__":
    main()
