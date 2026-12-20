/* chordscope web app: plain JavaScript, no build step.
 *
 * Talks to the FastAPI backend (src/chordscope/server.py):
 *   GET  /api/songs                 library
 *   POST /api/songs                 upload
 *   GET  /api/songs/{id}/result     chords + lyrics + sheet (chords placed over words)
 *   GET  /api/songs/{id}/audio      the audio, with seeking
 *   PUT  /api/songs/{id}/lyrics     save corrected lyrics
 *
 * While a song plays, one requestAnimationFrame loop moves the chord lane, highlights the current
 * line, word and chord, and keeps the current line in view. */
"use strict";

const $ = (s) => document.querySelector(s);
// Demo mode: the page runs as a static site (GitHub Pages) with one pre-analysed song and no
// server. scripts/build_demo.py turns it on with <html data-demo>; GET requests then read
// pre-built JSON files and anything that would change the library is switched off.
const DEMO = document.documentElement.hasAttribute("data-demo");
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

// ------------------------------------------------------------------ chord names and capo
const NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const ROOTS = { C: 0, "C#": 1, Db: 1, D: 2, "D#": 3, Eb: 3, E: 4, F: 5, "F#": 6, Gb: 6, G: 7, "G#": 8,
                Ab: 8, A: 9, "A#": 10, Bb: 10, B: 11 };

function shapeOf(label, capo) {          // "F:min", capo 1 -> {pc: 4, minor: true}
  const [root, qual] = label.split(":");
  return { pc: (ROOTS[root] - capo + 120) % 12, minor: qual === "min" };
}
function chordName(label, capo = 0) {
  if (!label || label === "N") return "";
  const s = shapeOf(label, capo);
  return NAMES[s.pc] + (s.minor ? "m" : "");
}
function keyName(key, capo) {
  if (!key) return "";
  const pc = (key.tonic - capo + 120) % 12;
  return `${NAMES[pc]} ${key.mode === "min" ? "minor" : "major"}`;
}

// ------------------------------------------------------------------ chord colours
// Every chord is coloured by its job in the song's key, so the colours mean the same thing in every
// song: the home chord is always amber, IV teal, V rose and so on. Chords outside the key are slate.
// The capo doesn't change a chord's job, so colours stay put when the capo moves.
const HUE_MAJ = { 0: "amber", 5: "teal", 7: "rose", 9: "violet", 2: "blue", 4: "green" };
const HUE_MIN = { 0: "amber", 5: "teal", 7: "rose", 3: "violet", 8: "blue", 10: "green" };
const NUMERAL = ["I", "♭II", "II", "♭III", "III", "IV", "♯IV", "V", "♭VI", "VI", "♭VII", "VII"];
const NUMERAL_MIN = ["I", "♭II", "II", "III", "♯III", "IV", "♯IV", "V", "VI", "♯VI", "VII", "♯VII"];
function roleOf(label) {
  const key = state.result?.key;
  if (!label || label === "N" || !key) return { hue: "slate", num: "" };
  const { pc, minor } = shapeOf(label, 0);
  const iv = (pc - key.tonic + 12) % 12;
  const isMin = key.mode === "min";
  const num = (isMin ? NUMERAL_MIN : NUMERAL)[iv];
  return { hue: (isMin ? HUE_MIN : HUE_MAJ)[iv] || "slate", num: minor ? num.toLowerCase() : num };
}
const hued = (node, label) => { node.dataset.hue = roleOf(label).hue; return node; };

// ------------------------------------------------------------------ chord diagrams (SVG)
// Frets per string, low E to high e. -1 = don't play the string.
const OPEN_SHAPES = {
  C: [-1, 3, 2, 0, 1, 0], D: [-1, -1, 0, 2, 3, 2], E: [0, 2, 2, 1, 0, 0], G: [3, 2, 0, 0, 0, 3],
  A: [-1, 0, 2, 2, 2, 0], F: [1, 3, 3, 2, 1, 1], Am: [-1, 0, 2, 2, 1, 0], Dm: [-1, -1, 0, 2, 3, 1],
  Em: [0, 2, 2, 0, 0, 0], Bm: [-1, 2, 4, 4, 3, 2],
};
const OPEN_BARRE = { F: 1, Bm: 2 };       // the two open-position chords played with a barre
function shapeFrets(name) {                // -> {frets, barre: fret number or 0}
  if (OPEN_SHAPES[name]) return { frets: OPEN_SHAPES[name], barre: OPEN_BARRE[name] || 0 };
  const minor = name.endsWith("m");
  const pc = ROOTS[minor ? name.slice(0, -1) : name];
  // Barre chords: "E shape" with the root on the low E string, or "A shape" on the A string.
  const fE = (pc - 4 + 12) % 12, fA = (pc - 9 + 12) % 12;
  const useE = fE > 0 && (fE <= fA || fA === 0);
  const f = useE ? fE : fA;
  const base = useE ? (minor ? [0, 2, 2, 0, 0, 0] : [0, 2, 2, 1, 0, 0])
                    : (minor ? [-1, 0, 2, 2, 1, 0] : [-1, 0, 2, 2, 2, 0]);
  return { frets: base.map((x) => (x < 0 ? -1 : x + f)), barre: f };
}
function diagramSVG(name) {
  const { frets, barre } = shapeFrets(name);
  const fretted = frets.filter((f) => f > 0);
  const maxF = Math.max(0, ...fretted), minF = Math.min(99, ...fretted);
  const base = maxF <= 4 ? 1 : minF;
  const X = (s) => 9 + s * 8, Y = (f) => 14 + (f - base + 0.5) * 11;
  let svg = `<svg class="diag" viewBox="0 0 62 72" aria-hidden="true">`;
  for (let s = 0; s < 6; s++) svg += `<line class="str" x1="${X(s)}" y1="14" x2="${X(s)}" y2="69"/>`;
  for (let k = 0; k <= 5; k++) svg += `<line class="fret" x1="9" y1="${14 + k * 11}" x2="49" y2="${14 + k * 11}"/>`;
  if (base === 1) svg += `<line class="nut" x1="8.4" y1="14" x2="49.6" y2="14"/>`;
  else svg += `<text class="base" x="54" y="${Y(base) + 3}">${base}</text>`;
  // barre: the index finger lies flat from the lowest string at that fret up to the high e
  if (barre) {
    const first = frets.indexOf(barre);
    svg += `<rect class="barre" x="${X(first) - 3.2}" y="${Y(barre) - 3.2}" width="${X(5) - X(first) + 6.4}" height="6.4" rx="3.2"/>`;
  }
  frets.forEach((f, s) => {
    if (f < 0) svg += `<text class="mark" x="${X(s)}" y="10" text-anchor="middle">×</text>`;
    else if (f === 0) svg += `<circle cx="${X(s)}" cy="7" r="2.4" fill="none" stroke="#536176" stroke-width="1"/>`;
    else if (f !== barre) svg += `<circle class="dot" cx="${X(s)}" cy="${Y(f)}" r="3.3"/>`;
  });
  return svg + "</svg>";
}

// ------------------------------------------------------------------ state
const state = {
  songs: [],
  id: null,            // selected song
  result: null,        // /result payload
  sig: "",             // detects when the backend has a newer result
  capo: 0,
  editing: false,
  health: null,
  // sync tables, rebuilt on every render
  lane: [],            // display chords
  blocks: [],          // {el, start, end}
  words: [],           // {el, start, end, line}
  chordEls: [],        // {el, start}
  shapeEls: {},        // chord name -> diagram element
  beats: [],           // {start} for every beat, drives the beat pulse in the player
  cur: { block: -1, chord: -1, lane: -1, word: -1, wordNow: -1, beat: -1 },
  lastUserScroll: 0,
  libSig: "",          // the library list is only rebuilt when this changes
  laneW: 0,            // width of the chord lane, kept up to date by a ResizeObserver
  seeking: false,      // true while the seek slider is held, so playback doesn't move it
};
const audio = $("#audio");
const PX_PER_SEC = 70;

const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
};

// ------------------------------------------------------------------ helpers
const fmt = (t) => {
  if (!isFinite(t)) return "0:00";
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
};
function lastIndexAtOrBefore(arr, t, key = "start") {      // binary search
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid][key] <= t) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}
let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 3200);
}
async function api(path, opts = {}) {
  if (DEMO) {
    if (opts.method && opts.method !== "GET") throw new Error("Not available in the online demo");
    path = "demo" + path.replace(/^\/api/, "") + ".json";
  }
  const r = await fetch(path, opts);
  if (!r.ok && r.status !== 409) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch { /* not json */ }
    throw new Error(detail);
  }
  return r.status === 204 ? null : r.json();
}
const busy = (m) => m && (m.status === "queued" || m.status === "running" || m.refining);

// ------------------------------------------------------------------ status text
function stageText(m) {
  if (!m) return "";
  if (m.status === "error") return "";
  switch (m.stage) {
    case "queued": return "Waiting for the song before it to finish.";
    case "starting": case "chords": return "Finding the chords…";
    case "separating": case "refining": return "Fine-tuning the chords and lyric timing. You can play along already.";
    case "lyrics": return m.lyrics_status === "transcribing" || m.lyrics_status === "queued"
      ? "Writing down the lyrics. This takes a few minutes; the chords are ready to play."
      : "Chords are ready. Looking up the lyrics…";
    default: return "";
  }
}
function shortState(m) {
  if (m.status === "error") return ["Couldn't analyse", "err"];
  if (m.status === "queued") return ["Waiting", ""];
  if (m.status === "running") return ["Finding chords", ""];
  if (m.refining) return [m.stage === "lyrics" ? "Writing lyrics" : m.stage === "separating" ? "Separating" : "Improving", ""];
  return [null, ""];
}

// ------------------------------------------------------------------ library
function renderLibrary() {
  const nav = $("#library");
  const sig = state.id + "#" + state.songs.map((m) => [m.id, m.title, m.artist, m.key, m.status, m.stage, m.refining].join("|")).join("~");
  if (sig === state.libSig) return;
  const firstPaint = !state.libSig;
  state.libSig = sig;
  nav.replaceChildren();
  if (firstPaint) { nav.dataset.anim = ""; setTimeout(() => delete nav.dataset.anim, 1200); }
  if (!state.songs.length) {
    nav.append(el("p", "library-empty", "Songs you add appear here."));
    return;
  }
  state.songs.forEach((m, i) => {
    const b = el("button", "song-item");
    b.style.setProperty("--i", Math.min(i, 12));
    b.setAttribute("aria-current", m.id === state.id ? "true" : "false");
    b.append(el("span", "si-title", m.title || m.filename));
    const sub = el("span", "si-sub");
    const [st, cls] = shortState(m);
    if (st) sub.append(el("span", "si-state " + cls, st));
    if (m.artist) sub.append(el("span", null, m.artist));
    else if (m.key && !st) sub.append(el("span", null, m.key));
    b.append(sub);
    if (busy(m)) { const bar = el("span", "si-bar"); bar.append(el("span")); b.append(bar); }
    b.onclick = () => { selectSong(m.id); closeSide(); };
    nav.append(b);
  });
}

async function refreshLibrary() {
  try {
    state.songs = await api("/api/songs");
  } catch { return; }
  renderLibrary();
  const m = state.songs.find((s) => s.id === state.id);
  if (m) {
    const sig = [m.status, m.stage, (m.result_stems || []).join(), m.lyrics_status, m.lyrics_source, m.lyrics_edited, m.title].join("|");
    if (sig !== state.sig && !state.editing) loadResult(m.id, sig);
    else renderStatus(m);
  }
}

// ------------------------------------------------------------------ selecting / loading a song
async function selectSong(id) {
  if (state.editing) exitEdit();
  state.id = id;
  state.sig = "";
  history.replaceState(null, "", "#song=" + id);
  audio.pause();
  if (DEMO) {
    // load the (small) demo file whole, so seeking works on any static host
    const url = state.songs.find((s) => s.id === id)?.demo_audio;
    if (url) fetch(url).then((r) => r.blob()).then((b) => { if (state.id === id) audio.src = URL.createObjectURL(b); });
  } else {
    audio.src = `/api/songs/${id}/audio`;
  }
  audio.playbackRate = Number($("#speed").value);
  renderLibrary();
  $("#empty").hidden = true;
  $("#song").hidden = false;
  $("#player").hidden = false;
  $("#main").scrollTop = 0;
  const m = state.songs.find((s) => s.id === id);
  if (m) { renderHeader(m, null); renderStatus(m); }
  $("#sheet").replaceChildren();
  $("#shapes").replaceChildren();
  await loadResult(id);
}

async function loadResult(id, sig) {
  let res;
  try { res = await api(`/api/songs/${id}/result`); } catch (e) { toast(e.message); return; }
  if (id !== state.id) return;
  const m = res.meta || state.songs.find((s) => s.id === id);
  if (sig) state.sig = sig;
  else if (m) state.sig = [m.status, m.stage, (m.result_stems || []).join(), m.lyrics_status, m.lyrics_source, m.lyrics_edited, m.title].join("|");
  if (res.detail === "not ready") {          // chords not found yet
    state.result = null;
    renderHeader(m, null); renderStatus(m);
    $("#sheet").replaceChildren(el("p", "sheet-empty", m && m.status === "error" ? "" : "The chord sheet appears here in about a minute."));
    return;
  }
  const first = !state.result || state.result.meta?.id !== id;
  state.result = res;
  if (first) state.capo = store.get("capo:" + id, res.capo?.[0]?.capo ?? 0);
  renderAll(first ? "song" : "");
}

function renderAll(anim = "") {
  const r = state.result, m = r.meta;
  $("#song").dataset.anim = anim;        // CSS plays the matching entrance on the freshly built parts
  state.beats = (r.beats || []).map((b) => ({ start: b }));
  renderHeader(m, r);
  renderStatus(m);
  renderCapo();
  renderShapes();
  renderSheet();
  renderLane();
  $("#jsonLink").href = `/api/songs/${m.id}/result`;
  $("#revertBtn").hidden = !m.lyrics_edited;
  $("#editBtn").hidden = !(r.lyrics && r.lyrics.lines && r.lyrics.lines.length);
  renderFind(m, r);
  state.cur = { block: -1, chord: -1, lane: -1, word: -1, wordNow: -1, beat: -1 };
  sync(true);
}

function renderHeader(m, r) {
  if (!m) return;
  $("#title").textContent = m.title || m.filename || "Untitled";
  $("#artist").textContent = m.artist || "";
  const facts = $("#facts");
  facts.replaceChildren();
  const fact = (dt, dd) => { const d = el("div"); d.append(el("dt", null, dt), el("dd", null, dd)); facts.append(d); };
  const key = r?.key;
  if (key) fact("Key", keyName(key, 0));
  if (key && state.capo) fact(`Plays like`, keyName(key, state.capo));
  if (r?.tempo) fact("Tempo", `${Math.round(r.tempo)} bpm`);
  if (r?.duration || m.duration) fact("Length", fmt(r?.duration || m.duration));
}

function renderStatus(m) {
  const box = $("#status");
  box.className = "status";
  box.replaceChildren();
  if (m.status === "error") {
    box.classList.add("err");
    box.append(el("span", null, `Couldn't analyse this file: ${m.error || "unknown error"}. Try another MP3 or WAV file.`));
  } else {
    const text = stageText(m);
    if (text && busy(m)) { box.append(el("span", "spin"), el("span", null, text)); }
  }
  const notes = $("#notes");
  notes.replaceChildren();
  if (state.result && m.lyrics_status === "none" && !busy(m)) notes.append(el("li", null, "No singing was found, so this sheet shows chords only."));
}

// ------------------------------------------------------------------ finding lyrics
let findOpenedByUser = false;
function renderFind(m, r) {
  const box = $("#find");
  const noLyrics = !(r?.lyrics?.lines?.length);
  const show = findOpenedByUser || (noLyrics && ["not_found", "error"].includes(m.lyrics_status) && !state.editing);
  box.hidden = !show;
  if (!show) return;
  $("#findClose").hidden = !findOpenedByUser;
  $("#findTitle").textContent = noLyrics ? "Find the lyrics" : "Find different lyrics";
  const lead = $("#findLead");
  if (m.lyrics_status === "error") lead.textContent = "Couldn't reach the lyrics database. Check your internet connection and search again, or paste the lyrics.";
  else if (noLyrics) lead.textContent = `No lyrics found for “${m.title}”. Check the title and artist (the artist from a file name is often wrong), or paste the lyrics.`;
  else lead.textContent = "Search with a different title or artist, or paste the lyrics yourself. This replaces the current lyrics.";
  if (!$("#findSong").value || !findOpenedByUser) $("#findSong").value = m.title || "";
  if (!findOpenedByUser) $("#findArtist").value = m.artist || "";
  $("#whisperRow").hidden = !state.health?.whisper;
}
function openFind() {
  findOpenedByUser = true;
  if (state.result) renderFind(state.result.meta, state.result);
  $("#find").scrollIntoView({ behavior: "smooth", block: "start" });
  $("#findSong").focus();
}
function closeFind() { findOpenedByUser = false; if (state.result) renderFind(state.result.meta, state.result); }

async function searchLyrics(e) {
  e.preventDefault();
  const btn = $("#findBtn");
  btn.disabled = true; btn.textContent = "Searching…";
  try {
    const r = await api(`/api/songs/${state.id}/lyrics/search`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: $("#findSong").value.trim(), artist: $("#findArtist").value.trim() }),
    });
    if (r.found) {
      findOpenedByUser = false;
      toast(`Found lyrics for “${r.match?.title}”${r.match?.artist ? ` by ${r.match.artist}` : ""}`);
      await loadResult(state.id);
    } else if (r.status === "error") {
      $("#findLead").textContent = "Couldn't reach the lyrics database. Check your internet connection and try again.";
    } else {
      $("#findLead").textContent = `No match for “${$("#findSong").value.trim()}”. Try the title without extra words, a different artist, or leave the artist empty. You can also paste the lyrics.`;
    }
  } catch (err) { toast(err.message); }
  btn.disabled = false; btn.textContent = "Search lyrics";
  refreshLibrary();
}
async function pasteLyrics() {
  const text = $("#pasteText").value.trim();
  if (!text) { toast("Paste some lyrics first"); return; }
  try {
    const r = await api(`/api/songs/${state.id}/lyrics/text`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }),
    });
    findOpenedByUser = false; $("#pasteText").value = "";
    toast(r.synced ? "Lyrics added with their timings" : "Lyrics added. Check the line times with Edit lyrics");
    await loadResult(state.id);
  } catch (err) { toast(err.message); }
}
async function transcribeLyrics() {
  try {
    await api(`/api/songs/${state.id}/lyrics/transcribe`, { method: "POST" });
    findOpenedByUser = false;
    toast("Transcribing the lyrics. This takes a while");
    await refreshLibrary();
  } catch (err) { toast(err.message); }
}

// ------------------------------------------------------------------ capo
function renderCapo() {
  const box = $("#capoFrets");
  box.replaceChildren();
  const suggested = state.result.capo?.[0]?.capo ?? 0;
  for (let k = 0; k <= 7; k++) {
    const b = el("button", k === suggested ? "suggested" : null, k === 0 ? "None" : String(k));
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(k === state.capo));
    if (k === 0) b.style.padding = "0 10px";
    b.title = k === suggested ? "Suggested: easiest shapes for this song" : (k ? `Capo on fret ${k}` : "No capo");
    b.onclick = () => setCapo(k);
    box.append(b);
  }
  const hint = $("#capoHint");
  if (state.capo === suggested && suggested) hint.textContent = "Suggested: the easiest shapes for this song.";
  else if (state.capo === suggested) hint.textContent = "Suggested: no capo needed.";
  else if (state.capo === 0) hint.textContent = "Chords as they sound.";
  else hint.textContent = `Shapes to play with a capo on fret ${state.capo}.`;
}
function setCapo(k) {
  state.capo = k;
  store.set("capo:" + state.id, k);
  const t = audio.currentTime;
  renderAll("capo");
  audio.currentTime = t;
}

// ------------------------------------------------------------------ chord diagrams
function renderShapes() {
  const box = $("#shapes");
  box.replaceChildren();
  state.shapeEls = {};
  const lane = state.result.display_chords || [];
  const total = {};
  for (const c of lane) {
    const n = chordName(c.label, state.capo);
    total[n] = (total[n] || 0) + (c.end - c.start);
  }
  // in order of first appearance; skip chords that barely appear
  const seen = [], labelOf = {};
  for (const c of lane) {
    const n = chordName(c.label, state.capo);
    if (!seen.includes(n) && total[n] >= 1.5) { seen.push(n); labelOf[n] = c.label; }
  }
  seen.slice(0, 14).forEach((n, i) => {
    const b = el("button", "shape");
    b.style.setProperty("--i", i);
    const role = roleOf(labelOf[n]);
    b.dataset.hue = role.hue;
    b.innerHTML = `<span class="shape-name">${n}</span>${diagramSVG(n)}<span class="shape-role">${role.num}</span>`;
    b.title = `Jump to the next ${n}`;
    b.setAttribute("aria-label", `${n} chord shape. Jump to the next ${n}`);
    b.onclick = () => {
      const next = lane.find((c) => chordName(c.label, state.capo) === n && c.start > audio.currentTime + 0.5)
        || lane.find((c) => chordName(c.label, state.capo) === n);
      if (next) seek(next.start);
    };
    state.shapeEls[n] = b;
    box.append(b);
  });
}

// ------------------------------------------------------------------ the sheet
function renderSheet() {
  const sheet = $("#sheet");
  sheet.replaceChildren();
  state.blocks = []; state.words = []; state.chordEls = [];
  const blocks = state.result.sheet || [];
  if (!blocks.length) {
    sheet.append(el("p", "sheet-empty", "No chords were found in this file."));
    return;
  }
  for (const b of blocks) {
    if (b.type === "inst") {
      const row = el("div", "inst");
      row.append(el("span", "inst-label" + (b.label ? "" : " is-time"), b.label || fmt(b.chords[0]?.start ?? b.start)));
      const chips = el("div", "inst-chords");
      for (const c of b.chords) {
        const chip = hued(el("button", "ch", chordName(c.label, state.capo)), c.label);
        chip.onclick = (e) => { e.stopPropagation(); seek(c.start); };
        state.chordEls.push({ el: chip, start: c.start });
        chips.append(chip);
      }
      row.append(chips);
      row.onclick = () => seek(b.start);
      row.style.setProperty("--i", Math.min(state.blocks.length, 16));
      state.blocks.push({ el: row, start: b.chords[0]?.start ?? b.start, end: b.end });
      sheet.append(row);
      continue;
    }
    const p = el("p", "line");
    const li = state.blocks.length;
    p.style.setProperty("--i", Math.min(li, 16));
    b.words.forEach((w, i) => {
      const box = el("span", "w");
      const c = el("span", "c");
      if (i === 0 && b.carry && !w.chords.length) {
        c.append(hued(el("span", "ch carry", chordName(b.carry, state.capo)), b.carry));
      }
      for (const ch of w.chords) {
        const s = hued(el("span", "ch", chordName(ch.label, state.capo)), ch.label);
        state.chordEls.push({ el: s, start: ch.start });
        c.append(s);
      }
      const t = el("span", "t" + (w.p != null && w.p < 0.35 ? " unsure" : ""), w.text);
      if (w.p != null && w.p < 0.35) t.title = "This word may be wrong";
      t.style.setProperty("--wd", `${Math.max(0.15, w.end - w.start).toFixed(2)}s`);
      box.append(c, t);
      p.append(box);
      state.words.push({ el: t, start: w.start, end: w.end, line: li });
    });
    p.onclick = () => seek(Math.max(0, b.start - 0.4));
    state.blocks.push({ el: p, start: b.start, end: b.end });
    sheet.append(p);
  }
  state.chordEls.sort((a, b) => a.start - b.start);
  if (state.result.meta?.lyrics_status === "running" || state.result.meta?.stage === "lyrics") {
    if (!state.result.lyrics) sheet.prepend(el("p", "sheet-empty", "Lyrics are on their way. Chords are below."));
  }
}

// ------------------------------------------------------------------ chord lane
function renderLane() {
  const lane = $("#lane");
  lane.replaceChildren();
  state.lane = (state.result.display_chords || []).map((c, i) => {
    const b = hued(el("div", "blk", chordName(c.label, state.capo)), c.label);
    b.style.left = `${c.start * PX_PER_SEC}px`;
    b.style.width = `${Math.max(2, (c.end - c.start) * PX_PER_SEC)}px`;
    lane.append(b);
    return { ...c, el: b };
  });
  lane.style.width = `${(state.result.duration || 0) * PX_PER_SEC}px`;
}

// ------------------------------------------------------------------ playback sync
function setCurrent(list, key, idx, cls = "is-now") {
  if (state.cur[key] === idx) return false;
  const prev = list[state.cur[key]];
  if (prev) prev.el.classList.remove(cls);
  if (list[idx]) list[idx].el.classList.add(cls);
  state.cur[key] = idx;
  return true;
}

function sync(force = false) {
  if (!state.result) return;
  const t = audio.currentTime || 0;
  const dur = audio.duration || state.result.duration || 1;

  // lane + big chord (laneW comes from a ResizeObserver: no layout reads in the frame loop)
  $("#lane").style.transform = `translateX(${state.laneW * 0.3 - t * PX_PER_SEC}px)`;
  const li = lastIndexAtOrBefore(state.lane, t);
  const onChord = li >= 0 && t < state.lane[li].end + 0.3 ? li : -1;
  if (setCurrent(state.lane, "lane", onChord) || force) {
    const now = state.lane[onChord];
    const nc = $("#nowChord");
    nc.textContent = now ? chordName(now.label, state.capo) : "\u00a0";
    nc.dataset.hue = now ? roleOf(now.label).hue : "slate";
    nc.dataset.flip = nc.dataset.flip === "a" ? "b" : "a";   // alternating names restart the CSS entrance
    const nowName = now ? chordName(now.label, state.capo) : null;
    const nxt = state.lane.slice(li + 1).find((c) => chordName(c.label, state.capo) !== nowName);
    $("#nextChord").textContent = nxt ? `Next: ${chordName(nxt.label, state.capo)}` : "";
    for (const [n, b] of Object.entries(state.shapeEls)) b.classList.toggle("is-now", n === nowName);
  }
  $("#time").textContent = `${fmt(t)} / ${fmt(dur)}`;
  if (!audio.paused) {
    const bt = lastIndexAtOrBefore(state.beats, t);
    if (bt >= 0 && bt !== state.cur.beat) {
      state.cur.beat = bt;
      $("#player").dataset.beat = bt % 2 ? "a" : "b";        // alternating names restart the pulse
    }
  }
  const seekEl = $("#seek");
  if (!state.seeking) {
    seekEl.max = String(dur);
    seekEl.value = String(t);
  }
  seekEl.style.setProperty("--p", `${(100 * Number(seekEl.value)) / dur}%`);
  seekEl.setAttribute("aria-valuetext", `${fmt(Number(seekEl.value))} of ${fmt(dur)}`);

  // sheet: current block, chord, words
  const bi = lastIndexAtOrBefore(state.blocks, t + 0.15);
  if (setCurrent(state.blocks, "block", bi) && bi >= 0) autoScroll(state.blocks[bi].el);
  setCurrent(state.chordEls, "chord", lastIndexAtOrBefore(state.chordEls, t + 0.05));
  const wi = lastIndexAtOrBefore(state.words, t + 0.05);
  if (wi !== state.cur.word || force) {
    // mark words of the current line as sung up to wi
    const lineIdx = wi >= 0 ? state.words[wi].line : -1;
    for (let i = Math.max(0, Math.min(wi, state.cur.word) - 40); i < Math.min(state.words.length, Math.max(wi, state.cur.word) + 40); i++) {
      const w = state.words[i];
      w.el.classList.toggle("sung", w.line === lineIdx && i <= wi);
    }
    state.cur.word = wi;
  }
  const wn = wi >= 0 && t < state.words[wi].end + 0.05 ? wi : -1;
  setCurrent(state.words, "wordNow", wn, "is-word");
}

function autoScroll(target) {
  // only follow along while playing, and not right after the user scrolled by hand
  if (audio.paused || state.editing || Date.now() - state.lastUserScroll < 4000) return;
  const main = $("#main");
  const top = target.getBoundingClientRect().top - main.getBoundingClientRect().top + main.scrollTop;
  main.scrollTo({ top: Math.max(0, top - main.clientHeight * 0.3), behavior: "smooth" });
}

let raf = 0;
function loop() { sync(); raf = audio.paused ? 0 : requestAnimationFrame(loop); }
audio.addEventListener("play", () => {
  $("#player").classList.add("is-playing"); $("#sheet").classList.add("is-playing");
  $("#playBtn").setAttribute("aria-label", "Pause");
  const b = state.blocks[state.cur.block];
  if (b) autoScroll(b.el);
  if (!raf) raf = requestAnimationFrame(loop);
});
audio.addEventListener("pause", () => {
  $("#player").classList.remove("is-playing"); $("#sheet").classList.remove("is-playing");
  $("#playBtn").setAttribute("aria-label", "Play");
});
audio.addEventListener("seeked", () => sync(true));
audio.addEventListener("loadedmetadata", () => sync(true));
audio.addEventListener("ended", () => sync(true));

function seek(t) {
  if (!isFinite(t)) return;
  audio.currentTime = Math.max(0, Math.min(t, (audio.duration || t + 1) - 0.05));
  state.lastUserScroll = 0;
  sync(true);
}
function togglePlay() { if (audio.paused) audio.play().catch(() => toast("Press play again to start the audio.")); else audio.pause(); }

// ------------------------------------------------------------------ editing lyrics
function enterEdit() {
  const lines = state.result?.lyrics?.lines;
  if (!lines) return;
  state.editing = true;
  findOpenedByUser = false; $("#find").hidden = true;
  audio.pause();
  $("#editBar").hidden = false;
  $("#editBtn").hidden = true;
  const sheet = $("#sheet");
  sheet.replaceChildren();
  for (const ln of lines) {
    const row = el("div", "edit-line");
    const time = el("input", "et");
    time.value = fmtPrecise(ln.start);
    time.dataset.orig = ln.start; time.dataset.end = ln.end;
    time.setAttribute("aria-label", "Line start time");
    time.addEventListener("focus", () => { audio.currentTime = Math.max(0, (parseTime(time.value) ?? ln.start) - 0.3); });
    const inp = el("input", "etext");
    inp.value = ln.words.map((w) => w.text).join(" ");
    inp.setAttribute("aria-label", `Line at ${fmt(ln.start)}`);
    inp.addEventListener("focus", () => { audio.currentTime = Math.max(0, (parseTime(time.value) ?? ln.start) - 0.3); });
    row.append(time, inp);
    sheet.append(row);
  }
  sheet.querySelector("input")?.focus();
}
function exitEdit() {
  state.editing = false;
  $("#editBar").hidden = true;
  if (state.result) renderAll();
}
function fmtPrecise(t) {
  const m = Math.floor(t / 60), s = (t % 60).toFixed(2).padStart(5, "0");
  return `${m}:${s}`;
}
function parseTime(v) {
  const m = String(v).trim().match(/^(\d+):(\d{1,2}(?:\.\d+)?)$|^(\d+(?:\.\d+)?)$/);
  if (!m) return null;
  return m[3] != null ? Number(m[3]) : Number(m[1]) * 60 + Number(m[2]);
}
function shiftAll(delta) {
  for (const t of document.querySelectorAll(".edit-line input.et")) {
    const v = parseTime(t.value);
    if (v != null) t.value = fmtPrecise(Math.max(0, v + delta));
  }
}
async function saveEdit() {
  const rows = [...document.querySelectorAll(".edit-line")].map((r) => {
    const t = r.querySelector("input.et"), x = r.querySelector("input.etext");
    const orig = Number(t.dataset.orig), oldEnd = Number(t.dataset.end);
    const start = parseTime(t.value);
    return { start: start ?? orig, len: oldEnd - orig, text: x.value.trim(), bad: start == null };
  });
  if (rows.some((r) => r.bad)) { toast("Use times like 1:23.45"); return; }
  const kept = rows.filter((r) => r.text).sort((a, b) => a.start - b.start);
  const lines = kept.map((r, i) => {
    const next = kept[i + 1]?.start ?? Infinity;
    return { start: r.start, end: Math.max(r.start + 0.3, Math.min(r.start + r.len, next - 0.05)), text: r.text };
  });
  try {
    await api(`/api/songs/${state.id}/lyrics`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lines }),
    });
  } catch (e) { toast(`Couldn't save lyrics: ${e.message}`); return; }
  state.editing = false;
  $("#editBar").hidden = true;
  toast("Lyrics saved");
  await loadResult(state.id);
  refreshLibrary();
}

// ------------------------------------------------------------------ upload
function upload(file) {
  if (!file) return;
  const ok = /\.(mp3|wav|flac|ogg|m4a)$/i.test(file.name);
  if (!ok) { toast("That file type isn't supported. Use MP3, WAV, FLAC, OGG or M4A."); return; }
  if (DEMO) { toast("The online demo can't analyse songs. Run chordscope on your computer for that."); return; }
  const fd = new FormData();
  fd.append("file", file);
  const bar = $("#dropProgress"), fill = bar.firstElementChild;
  bar.hidden = false; fill.style.width = "0";
  $(".drop-main").textContent = "Uploading…";
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/songs");
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) fill.style.width = `${(100 * e.loaded) / e.total}%`; };
  xhr.onload = async () => {
    bar.hidden = true; $(".drop-main").textContent = "Add a song";
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
    if (xhr.status >= 300) { toast(`Upload failed: ${body.detail || xhr.statusText}`); return; }
    toast(xhr.status === 200 ? "Already in your library" : `Added “${body.title}”`);
    await refreshLibrary();
    selectSong(body.id);
  };
  xhr.onerror = () => { bar.hidden = true; $(".drop-main").textContent = "Add a song"; toast("Upload failed: is the server still running?"); };
  xhr.send(fd);
}

// ------------------------------------------------------------------ wiring
$("#fileInput").addEventListener("change", (e) => { upload(e.target.files[0]); e.target.value = ""; });
let dragDepth = 0;
window.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { dragDepth++; $("#dragVeil").hidden = false; } });
window.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $("#dragVeil").hidden = true; });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; $("#dragVeil").hidden = true;
  upload(e.dataTransfer.files[0]);
});

$("#playBtn").onclick = togglePlay;
$("#speed").onchange = (e) => {
  audio.playbackRate = Number(e.target.value); audio.preservesPitch = true;
  $("#sheet").style.setProperty("--rate", e.target.value);
};
$("#backBtn").onclick = () => seek(audio.currentTime - 10);
$("#fwdBtn").onclick = () => seek(audio.currentTime + 10);

// Seek slider: a native range input. While it's held, playback stops moving it.
const seekEl = $("#seek"), seekWrap = seekEl.parentElement, seekTip = $("#seekTip");
let seekRect = null;
seekEl.addEventListener("pointerdown", () => { state.seeking = true; });
seekEl.addEventListener("input", () => {
  audio.currentTime = Number(seekEl.value);
  state.lastUserScroll = 0;
  sync(true);
});
// keyboard: arrows move 5 s and Page Up/Down 30 s (the slider's own step is tiny so dragging is smooth)
seekEl.addEventListener("keydown", (e) => {
  const jump = { ArrowRight: 5, ArrowUp: 5, ArrowLeft: -5, ArrowDown: -5, PageUp: 30, PageDown: -30 }[e.key];
  if (jump) { e.preventDefault(); seek(audio.currentTime + jump); }
});
const endSeek = () => { state.seeking = false; };
seekEl.addEventListener("change", endSeek);
seekEl.addEventListener("pointerup", endSeek);
seekEl.addEventListener("pointercancel", endSeek);
// hover tooltip: measure once on enter, not on every move
seekEl.addEventListener("pointerenter", () => { seekRect = seekEl.getBoundingClientRect(); seekWrap.setAttribute("data-hover", ""); });
seekEl.addEventListener("pointerleave", () => { seekWrap.removeAttribute("data-hover"); });
seekEl.addEventListener("pointermove", (e) => {
  if (!seekRect) return;
  const f = Math.min(1, Math.max(0, (e.clientX - seekRect.left) / seekRect.width));
  seekTip.textContent = fmt(f * (Number(seekEl.max) || 0));
  seekTip.style.left = `${f * 100}%`;
});

// Chord lane: drag it like tape to scrub; a click without dragging jumps to that spot.
// Chord preview: one shared card, moved next to whichever chord name the mouse is over.
const chordPop = $("#chordPop");
if (matchMedia("(hover: hover)").matches) {
  $("#sheet").addEventListener("pointerover", (e) => {
    const ch = e.target.closest(".ch");
    if (!ch || state.editing) return;
    const name = ch.textContent.trim();
    if (!name || name === "N") return;
    chordPop.dataset.hue = ch.dataset.hue || "slate";
    if (chordPop.dataset.name !== name) {
      chordPop.innerHTML = `<span class="shape-name">${name}</span>${diagramSVG(name)}`;
      chordPop.dataset.name = name;
    }
    const r = ch.getBoundingClientRect(), s = $("#song").getBoundingClientRect();   // once per hover, not per move
    chordPop.style.left = `${r.left - s.left + r.width / 2}px`;
    chordPop.style.top = `${r.top - s.top}px`;
    chordPop.setAttribute("data-open", "");
  });
  $("#sheet").addEventListener("pointerout", (e) => {
    if (e.target.closest(".ch") && !e.relatedTarget?.closest?.(".ch")) chordPop.removeAttribute("data-open");
  });
}

const laneWrap = $("#laneWrap");
let drag = null;
laneWrap.addEventListener("pointerdown", (e) => {
  if (!state.result || e.button !== 0) return;
  laneWrap.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, t: audio.currentTime, moved: false, playing: !audio.paused,
           left: laneWrap.getBoundingClientRect().left };
});
laneWrap.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x;
  if (!drag.moved && Math.abs(dx) < 5) return;
  if (!drag.moved) {
    drag.moved = true;
    laneWrap.setAttribute("data-dragging", "");
    if (drag.playing) audio.pause();
  }
  audio.currentTime = Math.max(0, Math.min(drag.t - dx / PX_PER_SEC, (audio.duration || 1) - 0.05));
  sync(true);
});
const endDrag = (e) => {
  if (!drag) return;
  if (!drag.moved && e.type === "pointerup") {
    seek(audio.currentTime + (e.clientX - drag.left - state.laneW * 0.3) / PX_PER_SEC);
  }
  laneWrap.removeAttribute("data-dragging");
  if (drag.moved && drag.playing) audio.play().catch(() => {});
  state.lastUserScroll = 0;
  drag = null;
};
laneWrap.addEventListener("pointerup", endDrag);
laneWrap.addEventListener("pointercancel", endDrag);
new ResizeObserver(([entry]) => { state.laneW = entry.contentRect.width; sync(true); }).observe(laneWrap);

const setSize = (px) => {
  px = Math.max(16, Math.min(40, px));
  document.documentElement.style.setProperty("--sheet-size", px + "px");
  store.set("sheetSize", px);
};
$("#sizeUp").onclick = () => setSize(parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sheet-size")) + 2);
$("#sizeDown").onclick = () => setSize(parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sheet-size")) - 2);
const savedSize = store.get("sheetSize", null);
if (savedSize) setSize(savedSize);

$("#editBtn").onclick = enterEdit;
$("#shiftEarlier").onclick = () => shiftAll(-0.5);
$("#shiftLater").onclick = () => shiftAll(0.5);
$("#findForm").addEventListener("submit", searchLyrics);
$("#findClose").onclick = closeFind;
$("#pasteBtn").onclick = pasteLyrics;
$("#transcribeBtn").onclick = transcribeLyrics;
$("#editCancel").onclick = exitEdit;
$("#editSave").onclick = saveEdit;

// rename: click the title
$("#title").addEventListener("click", () => {
  const h = $("#title");
  if (h.isContentEditable || !state.id || DEMO) return;
  const old = h.textContent;
  h.contentEditable = "true"; h.focus();
  document.getSelection().selectAllChildren(h);
  const finish = async (save) => {
    h.contentEditable = "false";
    h.removeEventListener("keydown", onKey); h.removeEventListener("blur", onBlur);
    const name = h.textContent.trim();
    if (!save || !name || name === old) { h.textContent = old; return; }
    try { await api(`/api/songs/${state.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: name }) }); toast("Renamed"); refreshLibrary(); }
    catch (e) { h.textContent = old; toast(e.message); }
  };
  const onKey = (e) => { if (e.key === "Enter") { e.preventDefault(); finish(true); } if (e.key === "Escape") finish(false); };
  const onBlur = () => finish(true);
  h.addEventListener("keydown", onKey); h.addEventListener("blur", onBlur);
});

// more menu
$("#menuBtn").onclick = (e) => {
  e.stopPropagation();
  const open = $("#menuList").hidden;
  $("#menuList").hidden = !open;
  $("#menuBtn").setAttribute("aria-expanded", String(open));
};
document.addEventListener("click", () => { $("#menuList").hidden = true; $("#menuBtn").setAttribute("aria-expanded", "false"); });
$("#menuList").addEventListener("click", async (e) => {
  const action = e.target.dataset.action;
  if (!action) return;
  try {
    if (action === "find") {
      openFind();
      return;
    } else if (action === "reanalyze") {
      const fd = new FormData(); fd.append("stems", "default");
      await api(`/api/songs/${state.id}/reanalyze`, { method: "POST", body: fd });
      toast("Analysing again");
    } else if (action === "revert") {
      await api(`/api/songs/${state.id}/lyrics/edits`, { method: "DELETE" });
      toast("Original lyrics restored");
      await loadResult(state.id);
    } else if (action === "delete") {
      const m = state.songs.find((s) => s.id === state.id);
      if (!window.confirm(`Remove “${m?.title}” from the library? The original file on your computer isn't touched.`)) return;
      await api(`/api/songs/${state.id}`, { method: "DELETE" });
      audio.pause(); audio.removeAttribute("src");
      state.id = null; state.result = null;
      history.replaceState(null, "", "#");
      $("#song").hidden = true; $("#player").hidden = true; $("#empty").hidden = false;
      toast("Removed");
    }
  } catch (err) { toast(err.message); }
  refreshLibrary();
});

// keyboard: space = play/pause, arrows = 5 s
document.addEventListener("keydown", (e) => {
  const tgt = e.target;
  if (tgt.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(tgt.tagName)) return;
  if (!state.result) return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowRight") { e.preventDefault(); seek(audio.currentTime + 5); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); seek(audio.currentTime - 5); }
});

// manual scrolling pauses auto-scroll for a few seconds
["wheel", "touchmove"].forEach((ev) => $("#main").addEventListener(ev, () => (state.lastUserScroll = Date.now()), { passive: true }));

// small screens: library drawer
const closeSide = () => $("#app").classList.remove("side-is-open");
$("#sideOpen").onclick = () => $("#app").classList.add("side-is-open");
$("#sideClose").onclick = closeSide;



// ------------------------------------------------------------------ start
(async function start() {
  if (DEMO) {
    $("#demoNote").hidden = false;
    $("#title").removeAttribute("title");
    // on GitHub Pages (<user>.github.io/<repo>/) the code lives at github.com/<user>/<repo>
    const m = location.hostname.match(/^([^.]+)\.github\.io$/);
    const repo = location.pathname.split("/").filter(Boolean)[0];
    if (m && repo) $("#repoLink").href = `https://github.com/${m[1]}/${repo}`;
  }
  try { state.health = await api("/api/health"); } catch { /* server down */ }
  await refreshLibrary();
  const fromHash = (location.hash.match(/song=([a-z0-9]+)/) || [])[1];
  const pick = state.songs.find((s) => s.id === fromHash) ? fromHash : (DEMO ? state.songs[0]?.id : null);
  if (pick) selectSong(pick);
  if (DEMO) return;                     // nothing changes in the demo, so no polling
  setInterval(() => {
    if (state.songs.some(busy) || document.visibilityState === "visible") refreshLibrary();
  }, 2500);
})();
