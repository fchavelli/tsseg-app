// Online replay player: the js_on_load of a gr.HTML (arguments: element, trigger, props).
//
// props.series: raw values of the streamed channels (src/online.py, series_payload)
// props.stream: alarms computed so far for one replay (stream_payload); its token
//   increases from one replay to the next, so late messages of an earlier one are ignored
// props.evaluation: scores of the replay on screen for another deadline D
//
// The server runs the detector; this player plays the replay back. The playhead
// reveals the samples in order and raises each alarm once the stream reaches its
// detection time. Play, pause, seek and speed never call the server. Events sent
// to the server: "play" (start the detector), "submit" (new deadline D), "select"
// (write the Python script). The Stop button of the rail sends "tsseg-stop" to the window.
const $ = (selector) => element.querySelector(selector);
const root = $(".tsp");
const canvas = $(".tsp-stage canvas");
const ctx = canvas.getContext("2d");
const ui = {
  name: $(".tsp-name"), sub: $(".tsp-sub"), start: $(".tsp-start"), startNote: $(".tsp-start small"),
  tip: $(".tsp-tip"), play: $(".tsp-play"), next: $(".tsp-next"), end: $(".tsp-end"), restart: $(".tsp-restart"),
  scrub: $(".tsp-scrub"), buffer: $(".tsp-buffer"), time: $(".tsp-time"), speed: $(".tsp-speed"),
  state: $(".tsp-state"), msg: $(".tsp-msg"), count: $(".tsp-count"), rows: $(".tsp-rows-body"),
  empty: $(".tsp-empty"), csv: $(".tsp-csv"), deadline: $(".tsp-deadline"), kpis: $(".tsp-kpis"),
  note: $(".tsp-score-note"), script: $(".tsp-script"),
  used: $(".tsp-used"), params: $(".tsp-params"), outcome: $(".tsp-note"),
};
const ICON = {
  play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.2v13.6L18.6 12z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.6v14H7zM13.4 5H17v14h-3.6z"/></svg>',
};
const DURATION = 12; // seconds to play the whole series at 1x
const MAX_ROWS = 300; // alarm rows kept in the log
const FLASH_MS = 900;
const LIGHT_CHANNELS = ["#1f2328", "#4b5563", "#6b7685", "#8c959f", "#3d4a5c", "#a3acb7", "#2f3b4e", "#7d8794"];
const DARK_CHANNELS = ["#e8edf4", "#c3cbd6", "#a2adbb", "#86919f", "#d5dce6", "#6f7a88", "#b4bfcc", "#949fad"];

let series = null; // parsed props.series
let stream = null; // latest props.stream of the current configuration
let seenSeries; // last props.series and props.stream read
let seenStream;
let seenEvaluation;
let token = 0; // replay on screen: payloads of earlier ones are stale
let cursor = 0; // samples observed: indices 0 .. cursor - 1
let playing = false;
let pending = null; // what to do once the detector has started: "play", "next", "end" or {seek}
let lastTime = null;
let revealed = 0; // alarms raised so far (detection_time < cursor)
const flashes = new Map(); // alarm index -> time it was raised on screen
let selected = -1; // alarm picked in the log
let yLo = 0, yHi = 1, yReady = false, easing = false;
let dirty = true;
let colors = null;
let size = { w: 0, h: 0, dpr: 1 };
let hover = null;
let geometry = null; // plot area of the last frame
let deadlineTimer = null;

const fmt = (v) => Math.round(v).toLocaleString("en-US");
const plural = (k, word) => `${fmt(k)} ${word}${k === 1 ? "" : "s"}`;
const computed = () => !!stream && ["computing", "done", "stopped", "error"].includes(stream.status);
const frontier = () => (series && computed() ? Math.min(series.n, stream.frontier) : 0);
const events = () => (stream && token === stream.token && stream.events) || [];
const deadline = () => Math.max(1, Math.round(Number(ui.deadline.value) || 50));

// ------------------------------------------------------------------ data
function loadSeries(payload) {
  seenSeries = payload;
  if (!payload || !payload.n) {
    series = null;
  } else {
    const lo = payload.lo.map((a) => Float64Array.from(a));
    const hi = payload.hi ? payload.hi.map((a) => Float64Array.from(a)) : lo;
    const m = lo[0].length;
    const pmin = new Float64Array(m);
    const pmax = new Float64Array(m);
    let a = Infinity, b = -Infinity;
    for (let j = 0; j < m; j++) {
      for (let c = 0; c < lo.length; c++) {
        if (lo[c][j] < a) a = lo[c][j];
        if (hi[c][j] > b) b = hi[c][j];
      }
      pmin[j] = a;
      pmax[j] = b;
    }
    series = { ...payload, lo, hi, m, pmin, pmax, dims: lo.length };
    ui.scrub.max = String(payload.n);
    ui.deadline.value = String(payload.deadline || 50);
  }
  rewind();
}

function loadStream(payload) {
  seenStream = payload;
  if (!payload || payload.token < token) return; // late message of an earlier replay
  if (payload.token > token) {
    // a new configuration or a new run: back to the start
    token = payload.token;
    const wanted = pending;
    rewind();
    pending = payload.status === "idle" ? null : wanted || (payload.autoplay ? "play" : null);
  }
  stream = payload;
  if (payload.status === "idle") {
    updateUI();
    return;
  }
  if (revealed > stream.events.length) rebuildRows();
  if (stream.status === "error" || stream.status === "stopped") {
    pending = null;
    if (stream.status === "stopped" || cursor >= frontier()) playing = false;
  }
  if (pending) runPending();
  syncReveal();
  dirty = true;
  updateUI();
}

function loadEvaluation(payload) {
  seenEvaluation = payload;
  if (!payload || !stream || payload.token !== token) return;
  stream = { ...stream, evaluation: payload };
  updateUI();
}

function rewind() {
  cursor = 0;
  playing = false;
  pending = null;
  revealed = 0;
  selected = -1;
  flashes.clear();
  ui.rows.textContent = "";
  yReady = false;
  lastTime = null;
  dirty = true;
  updateUI();
}

// ------------------------------------------------------------------ transport
function requestDetector(action) {
  // true when the alarms can be shown; otherwise start the detector and do `action` later
  if (!series || !stream) return false;
  if (computed()) return true;
  pending = action;
  if (stream.status === "idle") {
    stream = { ...stream, status: "starting" };
    trigger("play", { token, deadline: deadline() });
  }
  updateUI();
  return false;
}

function runPending() {
  const action = pending;
  pending = null;
  if (action === "play") startPlaying();
  else if (action === "next") nextAlarm();
  else if (action === "end") showEnd();
  else if (action && action.seek != null) seek(action.seek);
}

function startPlaying() {
  if (cursor >= series.n) {
    cursor = 0;
    syncReveal();
  }
  playing = true;
  lastTime = null;
  updateUI();
}

function togglePlay() {
  if (playing) {
    playing = false;
    updateUI();
    return;
  }
  if (pending === "play") {
    pending = null;
    updateUI();
    return;
  }
  if (stream && (stream.status === "stopped" || stream.status === "error") && cursor >= frontier()) {
    stream = { ...stream, status: "idle" }; // nothing more to show: run again
  }
  if (requestDetector("play")) startPlaying();
}

function showEnd() {
  // every alarm at once, without waiting for the playback
  if (!requestDetector("end")) return;
  playing = false;
  if (stream.status === "computing") pending = "end";
  seek(frontier());
}

function halt() {
  playing = false;
  pending = null;
  if (stream && stream.status === "starting") stream = { ...stream, status: "idle" };
  updateUI();
}

function nextAlarm() {
  if (!requestDetector("next")) return;
  playing = false;
  const list = events();
  const i = list.findIndex((e) => e[1] >= cursor);
  if (i >= 0) {
    seek(list[i][1] + 1);
    selected = i;
  } else if (stream.status === "computing") {
    pending = "next";
  } else {
    seek(series.n);
  }
  updateUI();
}

function seek(position) {
  if (!series) return;
  cursor = Math.max(0, Math.min(Math.round(position), frontier()));
  syncReveal();
  dirty = true;
  updateUI();
}

function seekRequest(position) {
  playing = false;
  if (requestDetector({ seek: position })) seek(position);
  else updateUI();
}

// ------------------------------------------------------------------ alarms
function countRaised() {
  // alarms are sorted by detection time: binary search for detection_time < cursor
  const list = events();
  let lo = 0, hi = list.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid][1] < cursor) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function syncReveal() {
  const k = countRaised();
  if (k > revealed) {
    const now = performance.now();
    for (let i = Math.max(revealed, k - 12); i < k; i++) flashes.set(i, now);
    addRows(revealed, k);
  } else if (k < revealed) {
    revealed = k;
    rebuildRows();
  }
  revealed = k;
}

const fmtScore = (s) => (s == null ? "–" : Number(s).toLocaleString("en-US", { maximumSignificantDigits: 3 }));

function rowHTML(i, e) {
  const score = fmtScore(e[2]);
  return `<span>${i + 1}</span><span>${fmt(e[0])}</span><span>${fmt(e[1])}</span><span>+${fmt(e[1] - e[0])}</span><span>${score}</span>`;
}

function addRows(from, to) {
  const list = events();
  const first = Math.max(from, to - MAX_ROWS);
  const fragment = document.createDocumentFragment();
  for (let i = to - 1; i >= first; i--) {
    const row = document.createElement("div");
    row.className = "tsp-row is-new";
    row.setAttribute("role", "row");
    row.dataset.index = String(i);
    row.innerHTML = rowHTML(i, list[i]);
    fragment.appendChild(row);
  }
  ui.rows.prepend(fragment);
  while (ui.rows.childElementCount > MAX_ROWS) ui.rows.lastElementChild.remove();
}

function rebuildRows() {
  ui.rows.textContent = "";
  addRows(Math.max(0, revealed - MAX_ROWS), revealed);
  ui.rows.querySelectorAll(".is-new").forEach((row) => row.classList.remove("is-new"));
}

// ------------------------------------------------------------------ status and controls
function statusText() {
  if (!series) return ["No series", "Pick a series in the rail."];
  if (!stream) return ["Ready", ""];
  const n = series.n;
  const raised = plural(revealed, "alarm");
  if (stream.status === "error") return ["Error", stream.message || "The detector failed."];
  if (stream.status === "idle") return ["Ready", `Press play: ${fmt(n)} samples arrive one by one, the detector sees each only when it arrives.`];
  if (stream.status === "stopped" && cursor >= frontier()) return ["Stopped", `${raised} up to sample ${fmt(frontier())}. Run again to restart.`];
  if (stream.status === "starting") return ["Starting", "Starting the detector…"];
  const waiting = playing && cursor >= frontier() && frontier() < n;
  if (waiting) return ["Waiting", `The detector is at sample ${fmt(frontier())}.`];
  if (cursor >= n && stream.status === "done") return ["Complete", `${raised} · ${stream.compute.toFixed(2)} s of detector time`];
  if (playing) return ["Playing", raised];
  return [cursor > 0 ? "Paused" : "Ready", cursor > 0 ? raised : "Press play to stream the series."];
}

function updateUI() {
  const n = series ? series.n : 0;
  const [state, message] = statusText();
  ui.state.textContent = state;
  ui.state.dataset.state = state.toLowerCase();
  ui.msg.textContent = message;
  const busy = pending === "play" && stream && stream.status === "starting";
  const icon = playing || busy ? "pause" : "play";
  if (ui.play.dataset.icon !== icon) {
    ui.play.dataset.icon = icon;
    ui.play.innerHTML = ICON[icon];
  }
  ui.play.setAttribute("aria-label", playing ? "Pause" : "Play");
  ui.play.title = playing ? "Pause (space)" : "Play (space)";
  const usable = !!series && !!stream && stream.status !== "error";
  for (const button of [ui.play, ui.next, ui.end, ui.restart]) button.disabled = !series || !stream;
  ui.play.disabled = !series || !stream;
  ui.scrub.disabled = !series;
  ui.start.hidden = !(usable && cursor === 0 && !playing && !pending);
  if (series && stream) {
    const what = stream.title ? `${stream.title} sees` : "The detector sees";
    ui.startNote.textContent = `${fmt(n)} samples · ${what} each one as it arrives`;
  }
  ui.name.textContent = (stream && stream.title) || "Online replay";
  ui.sub.textContent = (stream && stream.subtitle) || (series ? series.name : "");
  ui.used.hidden = !(stream && stream.params);
  ui.params.textContent = (stream && stream.params) || "";
  // like the scores, what the run shows waits for the end of the playback
  const over = !!series && cursor >= series.n;
  ui.outcome.hidden = !(over && stream && stream.note);
  ui.outcome.textContent = (stream && stream.note) || "";
  const list = events();
  ui.count.textContent = String(revealed);
  ui.empty.hidden = revealed > 0;
  ui.empty.textContent = cursor > 0 ? "No alarm so far." : "Alarms appear here as the detector raises them.";
  ui.csv.disabled = revealed === 0;
  tick();
  renderScores(list);
}

function tick() {
  const n = series ? series.n : 0;
  ui.time.textContent = `${fmt(Math.floor(cursor))} / ${fmt(n)}`;
  if (document.activeElement !== ui.scrub) ui.scrub.value = String(Math.floor(cursor));
  const pct = (v) => (n ? (100 * v) / n : 0);
  ui.buffer.style.width = `${pct(frontier())}%`;
  ui.scrub.style.setProperty("--tsp-played", `${pct(cursor)}%`);
}

let scoresKey = "";
function renderScores() {
  const done = !!series && !!stream && stream.status === "done" && cursor >= series.n;
  const evaluation = stream && stream.evaluation;
  const key = JSON.stringify([done, evaluation, token]);
  if (key === scoresKey) return;
  scoresKey = key;
  ui.script.disabled = !stream || stream.status !== "done";
  if (!done || !evaluation) {
    ui.kpis.innerHTML = "";
    ui.note.textContent = "Scores appear when the replay reaches the last sample.";
    return;
  }
  if (!evaluation.rows) {
    ui.kpis.innerHTML = "";
    ui.note.textContent = evaluation.note || "";
    return;
  }
  ui.kpis.innerHTML = evaluation.rows
    .map((row) => {
      let value = "–";
      if (row.value != null) value = row.unit ? Number(row.value).toFixed(1) : Number(row.value).toFixed(2);
      return `<div class="tsp-kpi"><b>${value}</b><span>${row.label}</span>${row.unit ? `<i>${row.unit}</i>` : ""}</div>`;
    })
    .join("");
  ui.note.textContent =
    `An alarm counts if it comes within D = ${evaluation.deadline} points after a true change, before the next one; ` +
    "repeated or late alarms are false alarms. Delay counts from the true change, latency in the log from the estimated one.";
}

// ------------------------------------------------------------------ drawing
function palette() {
  if (colors) return colors;
  const style = getComputedStyle(root);
  const v = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
  const ink = v("--ts-ink", "#0f172a");
  const dark = luminance(ink) > 0.5; // light ink: dark theme
  colors = {
    ink, dark,
    muted: v("--ts-muted", "#5b6b80"),
    line: v("--ts-line", "#e3e8ef"),
    card: v("--ts-card", "#ffffff"),
    surface: v("--ts-surface", "#f5f7fa"),
    blue: v("--ts-blue", "#3f73c2"),
    orange: v("--ts-orange", "#c65a22"),
    primary: v("--ts-primary", "#2d5fb4"),
    channels: dark ? DARK_CHANNELS : LIGHT_CHANNELS,
    font: v("--ts-font", "Inter, system-ui, sans-serif"),
  };
  return colors;
}

function luminance(color) {
  let rgb = [15, 23, 42];
  const hex = color.match(/^#([0-9a-f]{6})$/i);
  const fn = color.match(/rgba?\(\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)/i);
  if (hex) rgb = [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16));
  else if (fn) rgb = [fn[1], fn[2], fn[3]].map(Number);
  return (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255;
}

function niceStep(span, count) {
  const raw = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw || 1));
  const r = raw / mag;
  return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * mag;
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (rect.width !== size.w || rect.height !== size.h || dpr !== size.dpr) {
    size = { w: rect.width, h: rect.height, dpr };
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    dirty = true;
  }
}

function targetRange() {
  // range of the samples observed so far (whole buckets only for long series)
  const k = Math.floor(cursor);
  let j;
  if (series.step === 1) j = Math.min(series.m - 1, Math.max(0, k - 1));
  else j = Math.min(series.m - 1, Math.max(0, Math.floor(k / series.step) - 1));
  let lo = series.pmin[j], hi = series.pmax[j];
  if (!(hi > lo)) {
    lo -= 1;
    hi += 1;
  }
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}

function draw(now) {
  dirty = false;
  const { w, h, dpr } = size;
  if (!w || !h) return;
  const C = palette();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = `500 11px ${C.font}`;
  if (!series) {
    ctx.fillStyle = C.muted;
    ctx.textAlign = "center";
    ctx.fillText("No series to stream", w / 2, h / 2);
    return;
  }
  const n = series.n;
  const L = 54, R = 14, T = 12, B = 26, LANE = 30, GAP = 14;
  const pw = Math.max(10, w - L - R);
  const ph = Math.max(40, h - T - B - LANE - GAP);
  const laneTop = T + ph + GAP;
  const laneMid = laneTop + LANE / 2;
  const XB = (p) => L + (p / n) * pw; // boundary before sample p
  const XS = (i) => L + ((i + 0.5) / n) * pw; // centre of sample i
  const head = XB(cursor);
  geometry = { L, R, T, pw, ph, laneTop, LANE, XB, XS, head };

  const [tlo, thi] = targetRange();
  if (!yReady) {
    yLo = tlo;
    yHi = thi;
    yReady = true;
  }
  const ease = 0.18;
  yLo += (tlo - yLo) * ease;
  yHi += (thi - yHi) * ease;
  easing = Math.abs(tlo - yLo) + Math.abs(thi - yHi) > (thi - tlo) * 1e-3;
  const Y = (v) => T + ph - ((v - yLo) / (yHi - yLo)) * ph;

  // panels: observed part, then the part the stream has not reached
  ctx.fillStyle = C.surface;
  ctx.fillRect(head, T, L + pw - head, ph);
  ctx.fillRect(head, laneTop, L + pw - head, LANE);
  if (L + pw - head > 150) {
    ctx.fillStyle = C.muted;
    ctx.textAlign = "center";
    ctx.globalAlpha = 0.75;
    ctx.fillText(cursor > 0 ? "not observed yet" : "the stream starts here", (head + L + pw) / 2, T + ph / 2);
    ctx.globalAlpha = 1;
  }

  // grid and axes
  ctx.strokeStyle = C.line;
  ctx.lineWidth = 1;
  ctx.fillStyle = C.muted;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const ys = niceStep(yHi - yLo, 4);
  for (let v = Math.ceil(yLo / ys) * ys; v <= yHi; v += ys) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(L, y);
    ctx.lineTo(L + pw, y);
    ctx.stroke();
    if (cursor >= 1) ctx.fillText(Math.abs(v) < ys / 1e6 ? "0" : Number(v.toPrecision(4)).toLocaleString("en-US"), L - 8, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const xs = Math.max(1, niceStep(n, Math.max(2, Math.floor(pw / 110))));
  for (let v = 0; v <= n; v += xs) {
    const label = fmt(v);
    const half = ctx.measureText(label).width / 2;
    ctx.fillText(label, Math.min(XB(v), w - half - 2), laneTop + LANE + 8);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("alarms", L - 8, laneMid);
  ctx.strokeStyle = C.line;
  ctx.strokeRect(L + 0.5, T + 0.5, pw - 1, ph - 1);
  ctx.beginPath();
  ctx.moveTo(L, Math.round(laneMid) + 0.5);
  ctx.lineTo(L + pw, Math.round(laneMid) + 0.5);
  ctx.stroke();

  // true changes the stream has passed
  if (series.truth) {
    ctx.save();
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 1.2;
    for (const cp of series.truth) {
      if (cp >= cursor) break;
      const x = Math.round(XB(cp)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, T);
      ctx.lineTo(x, laneTop + LANE);
      ctx.stroke();
    }
    ctx.restore();
  }

  // estimated changes of the alarms raised so far
  const list = events();
  const dense = revealed > 150;
  let lastPx = -1;
  for (let i = 0; i < revealed; i++) {
    const age = flashes.has(i) ? (now - flashes.get(i)) / FLASH_MS : 1;
    const x = XB(list[i][0]);
    // hundreds of alarms: one line per pixel is enough
    if (dense && i !== selected && age >= 1 && Math.round(x) === lastPx) continue;
    lastPx = Math.round(x);
    ctx.strokeStyle = C.blue;
    ctx.globalAlpha = i === selected ? 1 : dense ? 0.35 : 0.75;
    ctx.lineWidth = i === selected || age < 1 ? 2.2 : dense ? 1 : 1.5;
    ctx.beginPath();
    ctx.moveTo(x, T + ph);
    ctx.lineTo(x, T + ph - ph * Math.min(1, 0.25 + age * 1.5));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // the observed signal
  ctx.save();
  ctx.beginPath();
  ctx.rect(L, T, Math.max(0, head - L), ph);
  ctx.clip();
  drawSignal(C, XS, Y, pw);
  ctx.restore();

  // the alarm lane: latency from the estimated change to the alarm
  lastPx = -1;
  for (let i = 0; i < revealed; i++) {
    const [p, d] = list[i];
    const x0 = XB(p), x1 = XS(d);
    if (dense && i !== selected && Math.round(x1) === lastPx) continue;
    lastPx = Math.round(x1);
    ctx.globalAlpha = i === selected ? 0.9 : 0.4;
    ctx.strokeStyle = C.orange;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x0, laneMid);
    ctx.lineTo(Math.max(x1, x0 + 0.5), laneMid);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = C.blue;
    ctx.beginPath();
    ctx.arc(x0, laneMid, dense ? 2 : 3, 0, 2 * Math.PI);
    ctx.fill();
    diamond(x1, laneMid, i === selected ? 6.5 : dense ? 3.5 : 5, C.orange);
  }
  // alarms just raised: a ring that widens and fades
  for (const [i, t] of flashes) {
    const age = (now - t) / FLASH_MS;
    if (age >= 1 || i >= revealed) {
      flashes.delete(i);
      continue;
    }
    ctx.strokeStyle = C.orange;
    ctx.globalAlpha = 1 - age;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(XS(list[i][1]), laneMid, 5 + 14 * age, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // hover guide
  if (hover && hover.x >= L && hover.x <= Math.min(head, L + pw)) {
    ctx.strokeStyle = C.muted;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(Math.round(hover.x) + 0.5, T);
    ctx.lineTo(Math.round(hover.x) + 0.5, laneTop + LANE);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // playhead
  if (cursor > 0 && cursor < n) {
    ctx.strokeStyle = C.primary;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(head, T - 2);
    ctx.lineTo(head, laneTop + LANE + 2);
    ctx.stroke();
    ctx.fillStyle = C.primary;
    ctx.beginPath();
    ctx.arc(head, T - 2, 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function diamond(x, y, r, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x, y - r);
  ctx.lineTo(x + r, y);
  ctx.lineTo(x, y + r);
  ctx.lineTo(x - r, y);
  ctx.closePath();
  ctx.fill();
}

function drawSignal(C, XS, Y, pw) {
  const { n, step, lo, hi, dims } = series;
  const k = Math.floor(cursor);
  if (k <= 0) return;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  const units = step === 1 ? k : Math.floor(k / step); // complete samples or buckets
  const total = step === 1 ? n : series.m;
  const perPx = total / pw;
  for (let c = dims - 1; c >= 0; c--) {
    ctx.strokeStyle = C.channels[c % C.channels.length];
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = dims > 1 ? 1.25 : 1.5;
    if (step === 1 && perPx <= 1.5) {
      ctx.beginPath();
      for (let i = 0; i < units; i++) {
        const x = XS(i), y = Y(lo[c][i]);
        if (i) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
      }
      ctx.stroke();
      continue;
    }
    // several samples per pixel: one min-max column per pixel
    const cols = Math.ceil(units / perPx);
    const top = new Float64Array(cols), bottom = new Float64Array(cols);
    for (let q = 0; q < cols; q++) {
      const a = Math.floor(q * perPx), b = Math.max(a + 1, Math.min(units, Math.floor((q + 1) * perPx)));
      let mn = Infinity, mx = -Infinity;
      for (let u = a; u < b; u++) {
        if (lo[c][u] < mn) mn = lo[c][u];
        if (hi[c][u] > mx) mx = hi[c][u];
      }
      top[q] = Y(mx);
      bottom[q] = Y(mn);
    }
    const x0 = geometry.L;
    ctx.beginPath();
    for (let q = 0; q < cols; q++) {
      const x = x0 + q + 0.5;
      if (q) ctx.lineTo(x, top[q]);
      else ctx.moveTo(x, top[q]);
    }
    for (let q = cols - 1; q >= 0; q--) ctx.lineTo(x0 + q + 0.5, bottom[q]);
    ctx.closePath();
    ctx.globalAlpha = 0.9;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

// ------------------------------------------------------------------ hover and tooltip
function sampleAt(x) {
  if (!geometry || !series) return 0;
  return Math.max(0, Math.min(series.n, Math.round(((x - geometry.L) / geometry.pw) * series.n)));
}

function showTip() {
  if (!hover || !geometry || !series) {
    ui.tip.hidden = true;
    return;
  }
  const { XB, XS, laneTop, LANE, T } = geometry;
  const list = events();
  let html = "";
  let best = 7;
  for (let i = 0; i < revealed; i++) {
    const [p, d, s] = list[i];
    const inLane = hover.y >= laneTop - 4 && hover.y <= laneTop + LANE + 4;
    const dist = Math.min(Math.abs(hover.x - XB(p)), inLane ? Math.abs(hover.x - XS(d)) : Infinity);
    if (dist < best) {
      best = dist;
      html =
        `<b>Alarm ${i + 1}</b><span>change estimated at ${fmt(p)}</span>` +
        `<span>raised at ${fmt(d)}, ${plural(d - p, "point")} later</span>` +
        (s == null ? "" : `<span>score ${fmtScore(s)}</span>`);
    }
  }
  if (!html && series.truth) {
    for (const cp of series.truth) {
      if (cp >= cursor) break;
      if (Math.abs(hover.x - XB(cp)) < 5) html = `<b>True change</b><span>at ${fmt(cp)}</span>`;
    }
  }
  const i = Math.floor(((hover.x - geometry.L) / geometry.pw) * series.n);
  if (!html && i >= 0 && i < Math.floor(cursor) && hover.y >= T) {
    if (series.step === 1) {
      const values = series.lo
        .slice(0, 4)
        .map((a, c) => `<span>${series.channels[c]}: ${Number(a[i].toPrecision(4)).toLocaleString("en-US")}</span>`)
        .join("");
      html = `<b>Sample ${fmt(i)}</b>${values}`;
    } else {
      html = `<b>Sample ${fmt(i)}</b>`;
    }
  }
  if (!html) {
    ui.tip.hidden = true;
    return;
  }
  ui.tip.innerHTML = html;
  ui.tip.hidden = false;
  const box = ui.tip.getBoundingClientRect();
  const left = hover.x + 14 + box.width > size.w ? hover.x - 14 - box.width : hover.x + 14;
  ui.tip.style.left = `${Math.max(0, left)}px`;
  ui.tip.style.top = `${Math.max(0, Math.min(hover.y - box.height / 2, size.h - box.height))}px`;
}

// ------------------------------------------------------------------ events
ui.play.addEventListener("click", togglePlay);
ui.start.addEventListener("click", togglePlay);
ui.next.addEventListener("click", nextAlarm);
ui.end.addEventListener("click", showEnd);
ui.restart.addEventListener("click", () => {
  playing = false;
  seek(0);
});
ui.speed.addEventListener("change", () => (lastTime = null));
ui.scrub.addEventListener("input", () => seekRequest(Number(ui.scrub.value)));
canvas.addEventListener("mousemove", (event) => {
  hover = { x: event.offsetX, y: event.offsetY };
  canvas.style.cursor = series && computed() && event.offsetX >= (geometry ? geometry.L : 0) ? "pointer" : "default";
  dirty = true;
  showTip();
});
canvas.addEventListener("mouseleave", () => {
  hover = null;
  dirty = true;
  showTip();
});
canvas.addEventListener("click", (event) => {
  if (!series || !stream || stream.status === "error") return;
  seekRequest(sampleAt(event.offsetX));
});
ui.rows.addEventListener("click", (event) => {
  const row = event.target.closest(".tsp-row");
  if (!row) return;
  const i = Number(row.dataset.index);
  const list = events();
  if (!list[i]) return;
  playing = false;
  selected = i;
  ui.rows.querySelectorAll(".is-picked").forEach((r) => r.classList.remove("is-picked"));
  row.classList.add("is-picked");
  dirty = true;
  updateUI();
});
root.addEventListener("keydown", (event) => {
  if (event.target === ui.deadline || event.target === ui.speed) return;
  const n = series ? series.n : 0;
  if (event.key === " " || event.key === "k") {
    if (event.target.tagName === "BUTTON" && event.key === " ") return; // the button handles it
    event.preventDefault();
    togglePlay();
  } else if (event.key === "ArrowRight" && event.target !== ui.scrub) {
    event.preventDefault();
    seekRequest(cursor + Math.max(1, n / 100));
  } else if (event.key === "ArrowLeft" && event.target !== ui.scrub) {
    event.preventDefault();
    seekRequest(cursor - Math.max(1, n / 100));
  } else if (event.key === "n") {
    nextAlarm();
  } else if (event.key === "e") {
    showEnd();
  }
});
ui.csv.addEventListener("click", () => {
  const list = events().slice(0, revealed);
  const lines = ["position,detection_time,latency,score"];
  for (const [p, d, s] of list) lines.push([p, d, d - p, s == null ? "" : s].join(","));
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  link.download = "tsseg_online_alarms.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 2000);
});
ui.deadline.addEventListener("input", () => {
  clearTimeout(deadlineTimer);
  deadlineTimer = setTimeout(() => {
    if (stream && stream.status === "done") trigger("submit", { token, deadline: deadline() });
  }, 350);
});
ui.script.addEventListener("click", () => {
  if (stream && stream.status === "done") trigger("select", { action: "script", token, deadline: deadline() });
});
const themeWatch = new MutationObserver(() => {
  colors = null;
  dirty = true;
});
for (const node of [document.documentElement, document.body]) {
  themeWatch.observe(node, { attributes: true, attributeFilter: ["class", "style"] });
}
new ResizeObserver(resize).observe(canvas);

window.addEventListener("tsseg-stop", halt);

// ------------------------------------------------------------------ loop
function frame(now) {
  if (!element.isConnected) {
    themeWatch.disconnect();
    window.removeEventListener("tsseg-stop", halt);
    return;
  }
  if (props.series !== seenSeries) loadSeries(props.series);
  if (props.stream !== seenStream) loadStream(props.stream);
  if (props.evaluation !== seenEvaluation) loadEvaluation(props.evaluation);
  if (playing && series) {
    if (lastTime != null) {
      const speed = Number(ui.speed.value) || 1;
      const before = cursor;
      cursor = Math.min(cursor + ((now - lastTime) / 1000) * (series.n / DURATION) * speed, frontier());
      if (cursor >= series.n) {
        cursor = series.n;
        playing = false;
      }
      if (cursor !== before) {
        syncReveal();
        dirty = true;
      }
      updateUI();
    }
    lastTime = now;
  } else {
    lastTime = null;
  }
  if (flashes.size || easing) dirty = true;
  if (dirty && size.w) draw(now);
  requestAnimationFrame(frame);
}
resize();
updateUI();
requestAnimationFrame(frame);
