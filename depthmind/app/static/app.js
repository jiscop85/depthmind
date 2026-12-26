"use strict";
const $ = id => document.getElementById(id);
const STEPS = ["board", "calibrate", "scene", "measure", "live", "accuracy"];
let S = null, step = "board", stream = null, device = "", points = [], view = "photo", cloud = null, loaded = "", liveOn = false, cursor = [.5, .5], phoneShown = false;
const history = []; // measurements of the current scene that stay visible on the picture

// ---------------------------------------------------------------- helpers
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", body: body instanceof Blob ? body : JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok || d.error) throw new Error(d.error || r.statusText);
  return d;
}
function say(text, bad = false) { const m = $("message"); m.hidden = !text; m.textContent = text || ""; m.className = bad ? "bad" : ""; if (bad) m.scrollIntoView({ block: "nearest" }); }
async function work(button, action) { // one action at a time, with a visible reason if it fails
  say(T("working")); document.querySelector("main").classList.add("busy"); if (button) button.disabled = true;
  try { await action(); if ($("message").textContent === T("working")) say(""); } catch (e) { say(e.message, true); }
  document.querySelector("main").classList.remove("busy"); if (button) button.disabled = false; render();
}
const number = text => { // Persian digits and the Persian decimal sign are fine too
  const t = text.trim().replace(/[۰-۹]/g, c => "۰۱۲۳۴۵۶۷۸۹".indexOf(c)).replace(/[٠-٩]/g, c => "٠١٢٣٤٥٦٧٨٩".indexOf(c)).replace(/[٫,،]/g, ".");
  return t === "" ? NaN : Number(t);
};
let UNITS = /^en-(US|LR)/.test(navigator.language) ? "imperial" : "metric";
try { UNITS = localStorage.getItem("units") || UNITS; } catch { /* private mode */ }
const INCH = .0254, imperial = () => UNITS === "imperial", small = () => imperial() ? INCH : .01; // the unit in which people type
const metres = v => imperial() ? (v < 1 ? `${(v / INCH).toFixed(2)} in` : `${(v / INCH / 12).toFixed(2)} ft`) : v < 1 ? `${(100 * v).toFixed(1)} cm` : `${v.toFixed(v < 10 ? 2 : 1)} m`;
const plusminus = (v, s) => imperial() ? (v < 1 ? `${(v / INCH).toFixed(2)} ± ${(2 * s / INCH).toFixed(2)} in` : `${(v / INCH / 12).toFixed(2)} ± ${(2 * s / INCH / 12).toFixed(2)} ft`)
  : v < 1 ? `${(100 * v).toFixed(1)} ± ${(200 * s).toFixed(1)} cm` : `${v.toFixed(3)} ± ${(2 * s).toFixed(3)} m`;
const steps = v => imperial() ? `${(v / INCH).toFixed(1)}` : `${(100 * v).toFixed(1)}`; // short list without the unit
function facts(list, rows) { list.replaceChildren(...rows.flatMap(([k, v]) => { const a = document.createElement("dt"), b = document.createElement("dd"), i = document.createElement("bdi"); a.textContent = k; i.textContent = v; b.append(i); return [a, b]; })); }
const isPhone = () => S && S.camera_name === "phone";

// ---------------------------------------------------------------- navigation
async function go(next) {
  if (next === "measure" && !S.map) return say(T("need_map"), true);
  say(""); liveOn = false; $("live-run").textContent = T("live_start");
  // Which camera it is, and whether it is calibrated, is known only after the browser has opened it.
  if (next === "scene" && !S.camera && !isPhone()) try { await openCamera(); } catch { /* feed() explains it */ }
  if (next === "scene" && !S.camera) { say(T("need_cal"), true); next = "calibrate"; }
  step = next; S = await api("/api/mode", { mode: next });
  render(); await feed();
}
function render() {
  if (!S) return;
  translate(); $("units").value = UNITS; for (const e of document.querySelectorAll(".small-unit")) e.textContent = imperial() ? "in" : "cm";
  $("live-run").textContent = T(liveOn ? "live_stop" : "live_start");
  for (const id of STEPS) $(id).hidden = id !== step;
  const done = { board: S.camera || S.calibration.count, calibrate: S.camera, scene: S.map, measure: history.length };
  for (const b of $("steps").children) { b.toggleAttribute("aria-current", b.dataset.step === step); b.classList.toggle("done", !!done[b.dataset.step]); }
  for (const e of document.querySelectorAll(".stage.camera")) e.classList.toggle("phone", isPhone());
  const none = new Option(T("sample_none"), ""); $("samples").replaceChildren(none, ...S.samples.map(s => new Option(s.title, s.name))); $("samples").value = S.sample || "";
  if (document.activeElement !== $("line")) $("line").value = S.line_mm;
  renderCalibration(); renderScene(); if (step === "measure") renderMeasure(); if (step === "accuracy") renderAccuracy();
  if (isPhone() && (step === "calibrate" || step === "scene")) showPhone();
}

// ---------------------------------------------------------------- cameras
const slug = label => label.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 32) || "laptop";
async function listCameras() {
  let found = [];
  try { found = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput"); } catch { /* no camera support */ }
  const options = found.map((d, i) => new Option(d.label || `${T("default_cam")}${i ? " " + (i + 1) : ""}`, d.deviceId || "laptop"));
  if (!options.length) options.push(new Option(T("default_cam"), "laptop"));
  options.push(new Option(T("phone"), "phone")); $("camera").replaceChildren(...options);
  if (isPhone()) $("camera").value = "phone"; else if (device && found.some(d => d.deviceId === device)) $("camera").value = device;
}
async function openCamera() {
  if (stream && stream.active && stream.wanted === device) return stream;
  closeCamera();
  const video = { width: { ideal: 1280 }, height: { ideal: 720 } }; if (device) video.deviceId = { exact: device };
  stream = await navigator.mediaDevices.getUserMedia({ video, audio: false }); stream.wanted = device;
  const track = stream.getVideoTracks()[0], can = track.getCapabilities ? track.getCapabilities() : {};
  if (can.focusMode && can.focusMode.includes("manual")) { // a focus that moves changes the focal length
    const now = track.getSettings().focusDistance;
    try { await track.applyConstraints({ advanced: [now ? { focusMode: "manual", focusDistance: now } : { focusMode: "manual" }] }); } catch { /* the calibration error will show it */ }
  }
  await listCameras();
  const name = track.label ? slug(track.label) : "laptop"; device = track.getSettings().deviceId || device; stream.wanted = device; $("camera").value = device;
  if (S.camera_name !== name && !isPhone()) { S = await api("/api/camera", { name }); render(); }
  return stream;
}
function closeCamera() { if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; }
let feeding = 0;
async function feed() { // connect the camera to the visible step and look at its frames
  const mine = ++feeding, uses = ["calibrate", "scene", "live"].includes(step) && !(isPhone() && step !== "live");
  if (!uses) return closeCamera();
  if (step === "live" && isPhone()) return say(T("phone_live"), true);
  const box = $(step), video = box.querySelector("video"), over = box.querySelector("canvas.over");
  try { video.srcObject = await openCamera(); await video.play(); } catch (e) { if (mine === feeding) say(T("no_cam"), true); return; }
  if (step === "scene" && !S.camera) { say(T("need_cal"), true); return go("calibrate"); }
  while (mine === feeding && step === "calibrate") {
    try {
      const d = await api("/api/photo?live=1", await grab(video, .92));
      S.calibration = d.calibration; drawCorners(over, d.look, d.look.accepted); renderCalibration(d.look.hint);
      if (d.look.accepted) await new Promise(r => setTimeout(r, 450));
    } catch (e) { say(e.message, true); await new Promise(r => setTimeout(r, 1500)); }
    await new Promise(r => setTimeout(r, 60));
  }
}
function grab(video, quality = .97) {
  const c = grab.c ||= document.createElement("canvas"); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext("2d").drawImage(video, 0, 0);
  return new Promise((ok, no) => c.toBlob(b => b ? ok(b) : no(new Error(T("no_cam"))), "image/jpeg", quality));
}
function drawCorners(canvas, look, accepted) {
  [canvas.width, canvas.height] = look.size; const g = canvas.getContext("2d"); g.fillStyle = accepted ? "#fff" : "#2fd6ee";
  for (const [x, y] of look.corners) { g.beginPath(); g.arc(x, y, accepted ? 9 : 5, 0, 7); g.fill(); }
}

// ---------------------------------------------------------------- phone
let polling = false;
async function showPhone() {
  if (!phoneShown) {
    phoneShown = true;
    const { url, others, qr } = await api("/api/phone", {}), n = qr.length, m = 3;
    const cells = qr.flatMap((row, y) => row.map((v, x) => v ? `M${x + m} ${y + m}h1v1h-1z` : "")).join("");
    for (const box of document.querySelectorAll(".qr")) {
      box.innerHTML = `<svg viewBox="0 0 ${n + 2 * m} ${n + 2 * m}" shape-rendering="crispEdges" role="img" aria-label="QR"><path d="${cells}"/></svg><p data-t="phone_text"></p><a></a><p class="hint"></p>`;
      box.querySelector("a").textContent = url; box.querySelector(".hint").textContent = others.join("   ");
    }
    translate();
  }
  if (polling) return; polling = true;
  while (isPhone() && (step === "calibrate" || step === "scene")) {
    await new Promise(r => setTimeout(r, 1200));
    try { const d = await api("/api/state"); if (d.changes !== S.changes) { S = d; render(); } } catch { /* the program was closed */ }
  }
  polling = false;
}

// ---------------------------------------------------------------- calibration
const TILTS = { front: "", left: "rotateY(38deg)", right: "rotateY(-38deg)", up: "rotateX(-38deg)", down: "rotateX(38deg)" };
$("tilts").append(...Object.entries(TILTS).map(([k, v]) => { const e = document.createElement("span"); e.dataset.goal = k; e.style.transform = v; return e; }));
function renderCalibration(hint) {
  const c = S.calibration, has = g => c.goals.includes(g);
  for (const e of $("tilts").children) e.classList.toggle("on", has(e.dataset.goal));
  for (const [k, g] of [["l", "edge_left"], ["r", "edge_right"], ["t", "edge_top"], ["b", "edge_bottom"]]) $("calibrate").querySelector(`.edge.${k}`).classList.toggle("on", has(g));
  $("cal-bar").style.width = `${Math.min(100, 100 * c.count / c.target)}%`; $("cal-count").textContent = T("cal_count", c.count, c.target);
  $("cal-solve").disabled = !c.ready;
  let text = hint ? T("h_" + hint) : T(isPhone() ? (c.ready ? "h_ready" : "p_cal") : "h_start");
  if (hint === "move" || hint === "good") {
    if (c.ready && c.count >= c.target) text = T("h_ready"); else if (c.count >= 5) text = Object.keys(TILTS).every(has) ? (c.all.every(has) ? text : T("h_edges")) : T("h_tilt");
  }
  $("cal-hint").textContent = text;
  if (S.camera) facts($("cal-result"), [[T("f_views"), S.camera.views], [T("f_error"), `${S.camera.error_px} px`], [T("f_focal"), `${S.camera.focal_uncertainty_pct} %`], [T("f_fov"), `${S.camera.fov}°`]]); else $("cal-result").replaceChildren();
}
$("cal-solve").onclick = e => work(e.target, async () => { const d = await api("/api/calibrate", {}); S = await api("/api/state"); say(T("verdict_" + d.verdict[0]), d.verdict[0] === "bad"); });
$("cal-reset").onclick = async () => { S = await api("/api/calibrate/reset", {}); render(); };

// ---------------------------------------------------------------- scene
let sceneNote = "";
function renderScene() {
  $("shoot").hidden = isPhone(); $("solve").disabled = S.photos < 2; $("scene-hint").textContent = S.photos ? sceneNote : "";
  const box = $("thumbs"); box.replaceChildren(...Array.from({ length: S.sample ? 0 : S.photos }, (_, i) => Object.assign(new Image(), { src: `/img/photo/${i}?${S.changes}`, alt: `${i + 1}` })));
}
$("shoot").onclick = e => work(e.target, async () => {
  const d = await api("/api/photo", await grab($("scene").querySelector("video"))), s = d.scene; S = await api("/api/state");
  if (s.corners < 8) sceneNote = T("step_noboard");
  else if (s.step_cm === null) sceneNote = T("step_first", metres(s.distance_m), metres(.07 * s.distance_m));
  else { const q = s.step_cm / (100 * s.distance_m); sceneNote = `${T("step_next", metres(s.step_cm / 100))} ${q < .03 ? T("step_near") : q > .3 ? T("step_far") : ""}`; }
});
$("solve").onclick = e => work(e.target, async () => { const b = number($("ruler").value); S = await api("/api/scene/solve", Number.isFinite(b) && b > 0 ? { baseline_cm: 100 * b * small() } : {}); fresh(); await go("measure"); });
$("clear").onclick = async () => { S = await api("/api/scene/clear", {}); sceneNote = ""; fresh(); render(); };

// ---------------------------------------------------------------- measuring
function fresh() { points = []; history.length = 0; view = "photo"; loaded = ""; shown = null; paintValue(); $("truth-form").hidden = true; }
function renderMeasure() {
  const m = S.map; if (!m) return;
  const key = `${S.changes}|${S.sample}|${m.features}|${m.coverage}`;
  if (loaded !== key) { loaded = key; $("photo").src = `/img/scene.jpg?${Math.random()}`; cloud && (cloud.key = ""); }
  const layer = view === "ai" ? `/img/ai.png?${key}` : view === "depth" ? `/img/depth.png?${key}` : "";
  $("layer").hidden = !layer; if (layer && $("layer").getAttribute("src") !== layer) { $("layer").src = layer; $("layer").classList.remove("sweep"); $("layer").decode().then(() => $("layer").classList.add("sweep")).catch(() => {}); }
  if (!layer) $("layer").removeAttribute("src");
  $("measure-hint").textContent = T(view === "cloud" ? "cloud_hint" : "measure_hint");
  $("plate").hidden = view === "cloud"; $("cloud").hidden = view !== "cloud"; $("scale").hidden = view === "photo" || view === "cloud";
  $("near").textContent = metres(m.near); $("far").textContent = metres(m.far); $("ai").hidden = m.ai; $("export").hidden = !!S.sample;
  for (const b of $("views").children) { b.setAttribute("aria-pressed", b.dataset.view === view); if (b.dataset.view === "ai") b.disabled = !m.ai; }
  facts($("facts"), [[T("f_photos"), m.photos], [T("f_steps"), m.steps_cm.map(v => steps(v / 100)).join(", ") + (imperial() ? " in" : " cm")], [T("f_cover"), `${Math.round(100 * m.coverage)} %`], [T("f_repro"), `${m.reprojection_px} px`]]);
  paintValue(); drawLines(); if (view === "cloud") showCloud(key);
}
async function showCloud(key) {
  cloud ||= new CloudView($("cloud")); if (cloud.key === key) return cloud.draw(); cloud.key = key;
  const data = await (await fetch("/cloud.bin")).arrayBuffer(); cloud.load(data, S.map);
}
function drawLines() { // dimension lines as on a technical drawing
  const [w, h] = S.map.size, svg = $("lines"), k = w / ($("plate").clientWidth || w); svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const parts = [...history, points.length ? { points } : null].filter(Boolean).map(({ points: p, value }) => {
    const text = value === undefined ? "" : metres(value),  [a, b] = p, tick = 9 * k; let d;
    if (b) { const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l], n = [-u[1] * tick, u[0] * tick]; d = `M${a[0] - n[0]} ${a[1] - n[1]}l${2 * n[0]} ${2 * n[1]}M${b[0] - n[0]} ${b[1] - n[1]}l${2 * n[0]} ${2 * n[1]}M${a}L${b}`; }
    else d = `M${a[0] - tick} ${a[1]}h${2 * tick}M${a[0]} ${a[1] - tick}v${2 * tick}`;
    const flat = b && Math.abs(b[0] - a[0]) > Math.abs(b[1] - a[1]); // the label stands beside the line, never on it
    const mid = !b || flat ? [b ? (a[0] + b[0]) / 2 : a[0], Math.min(a[1], (b || a)[1]) - 28 * k] : [Math.max(a[0], b[0]) + (text.length * 4.7 + 22) * k, (a[1] + b[1]) / 2], tw = text.length * 9.4 + 16;
    const label = text ? `<g transform="translate(${Math.min(w - tw * k / 2, Math.max(tw * k / 2, mid[0]))} ${Math.max(15 * k, mid[1])}) scale(${k})"><rect x="${-tw / 2}" y="-15" width="${tw}" height="28" rx="3"/><text text-anchor="middle" y="6">${text}</text></g>` : "";
    return `<g fill="none"><path class="under" vector-effect="non-scaling-stroke" d="${d}"/><path class="main" vector-effect="non-scaling-stroke" d="${d}"/></g>${label}`;
  });
  svg.innerHTML = parts.join("");
}
const place = e => { const r = $("photo").getBoundingClientRect(), [w, h] = S.map.size; return [Math.max(0, Math.min(w - 1, (e.clientX - r.left) / r.width * w)), Math.max(0, Math.min(h - 1, (e.clientY - r.top) / r.height * h))]; };
$("plate").addEventListener("pointermove", e => { // a loupe, because one pixel can be a centimetre
  const c = $("loupe"), [x, y] = place(e), g = c.getContext("2d"), z = 5, s = c.width / z, r = $("plate").getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  c.hidden = e.pointerType === "touch"; g.imageSmoothingEnabled = false; g.fillStyle = "#071222"; g.fillRect(0, 0, c.width, c.height); g.drawImage($("photo"), x - s / 2, y - s / 2, s, s, 0, 0, c.width, c.height);
  g.fillStyle = "#2fd6ee"; g.fillRect(89, 60, 2, 60); g.fillRect(60, 89, 60, 2); c.style.left = `${px + (px > r.width - 230 ? -205 : 25)}px`; c.style.top = `${Math.min(r.height - 185, Math.max(0, py - 90))}px`;
});
$("plate").addEventListener("pointerleave", () => { $("loupe").hidden = true; });
$("plate").addEventListener("click", async e => {
  if (points.length === 2 || (points.length && !history.pending)) points = [];
  if (history.pending) history.pop();
  points = [...points, place(e)]; history.pending = false; drawLines();
  try {
    const m = await api("/api/measure", { points }); say(""); history.push({ points, value: m.value }); history.pending = points.length === 1; showValue(m);
  } catch (err) { points.pop(); history.pending = false; $("truth-form").hidden = true; shown = null; paintValue(); points = []; say(err.message, true); }
  drawLines();
});
let shown = null;
function showValue(m) {
  shown = m; paintValue(); $("truth-form").hidden = false; $("truth").value = ""; $("truth-form").points = points;
}
function paintValue() {
  const m = shown; if (!m) return $("value").replaceChildren();
  const big = document.createElement("bdi"); big.className = "big"; big.textContent = plusminus(m.value, m.sigma);
  const what = document.createElement("div"); what.textContent = T(m.kind); const out = [big, what];
  for (const k of ["ai_board", "ai_raw"]) if (m[k + "_m"]) { const e = document.createElement("span"); e.className = "guess"; e.textContent = T(k, metres(m[k + "_m"])); out.push(e); }
  $("value").replaceChildren(...out);
}
$("truth-form").onsubmit = async e => { e.preventDefault(); const v = number($("truth").value); if (!(v > 0)) return $("truth").focus(); try { await api("/api/record", { points: e.target.points, truth_cm: 100 * v * small() }); say(T("saved")); $("truth-form").hidden = true; history.pending = false; points = []; } catch (err) { say(err.message, true); } };
$("views").onclick = e => { if (e.target.dataset.view) { view = e.target.dataset.view; renderMeasure(); } };
$("ai").onclick = e => work(e.target, async () => { S = await api("/api/ai", {}); view = "ai"; });
$("export").onclick = async () => { const name = prompt(T("export_name"), "my_desk"); if (name) try { say(T("exported", (await api("/api/export", { name, title: name })).folder)); S = await api("/api/state"); } catch (e) { say(e.message, true); } };

// ---------------------------------------------------------------- live
$("live-run").onclick = async () => {
  if (liveOn) { liveOn = false; return render(); }
  liveOn = true; $("live-run").textContent = T("live_stop"); say(T("live_first")); if (!stream) await feed();
  const video = $("live").querySelector("video"); let rate = 0, before = performance.now(), url = "";
  while (liveOn && step === "live" && stream) {
    try {
      const r = await fetch(`/api/live?side=${$("live-side").value}&x=${cursor[0]}&y=${cursor[1]}`, { method: "POST", body: await grab(video, .85) });
      if (!r.ok) throw new Error((await r.json()).error);
      const d = JSON.parse(r.headers.get("X-Depth")), next = URL.createObjectURL(await r.blob()); $("live-depth").src = next; if (url) URL.revokeObjectURL(url); url = next; say("");
      const now = performance.now(); rate = rate ? .85 * rate + .15 * 1000 / (now - before) : 1000 / (now - before); before = now;
      const big = document.createElement("bdi"); big.className = "big"; big.style.color = "var(--guessed)"; big.textContent = d.metric ? metres(d.value) : "–"; $("live-value").replaceChildren(big);
      $("live-state").textContent = !d.metric ? T("live_rel") : d.board ? T("live_metric") : T("live_age", Math.round(d.scale_age_s));
      facts($("live-facts"), [[T("f_rate"), rate.toFixed(1)], [T("f_ms"), `${d.ms} ms`], [T("f_device"), d.device]]);
    } catch (e) { liveOn = false; say(e.message, true); }
  }
  liveOn = false; $("live-run").textContent = T("live_start");
};
for (const box of $("live").querySelectorAll(".view")) box.onclick = e => { const r = box.getBoundingClientRect(); cursor = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; for (const c of $("live").querySelectorAll(".cross")) { c.style.left = `${100 * cursor[0]}%`; c.style.top = `${100 * cursor[1]}%`; } };

// ---------------------------------------------------------------- accuracy
async function renderAccuracy() {
  const d = await api("/api/measurements"), out = [];
  for (const kind of ["distance", "length"]) {
    if (!d[kind].length) continue;
    const h = document.createElement("h2"), t = document.createElement("table"), head = t.insertRow(); h.textContent = T(kind === "distance" ? "distance" : "length");
    for (const k of ["t_method", "t_n", "t_mean", "t_bias", "t_worst"]) { const c = document.createElement("th"); c.textContent = T(k); head.append(c); }
    for (const s of d[kind]) { const r = t.insertRow(); for (const v of [T(s.key), s.n, `${s.mean_abs_pct.toFixed(1)} %  (${metres(s.mae_cm / 100)})`, `${s.bias_pct > 0 ? "+" : ""}${s.bias_pct.toFixed(1)} %`, `${s.worst_pct.toFixed(1)} %`]) { const c = r.insertCell(), b = document.createElement("bdi"); b.textContent = v; c.append(b); } }
    out.push(h, t); const p = d[kind][0].inside_2_sigma_pct; if (p !== undefined) out.push(Object.assign(document.createElement("p"), { textContent: T("t_inside", Math.round(p)), className: "hint" }));
  }
  if (d.rows.length) {
    const h = document.createElement("summary"), box = document.createElement("details"), t = document.createElement("table"); h.textContent = T("acc_rows"); box.append(h, t); box.open = renderAccuracy.open; box.ontoggle = () => { renderAccuracy.open = box.open; };
    d.rows.forEach((r, i) => {
      const line = t.insertRow(), drop = Object.assign(document.createElement("button"), { type: "button", className: "plain", textContent: T("remove") });
      for (const v of [r.time, r.camera, T(r.kind), metres(r.truth_m), metres(r.stereo_m)]) { const b = document.createElement("bdi"); b.textContent = v; line.insertCell().append(b); }
      drop.onclick = async () => { await api("/api/forget", { index: i }); renderAccuracy(); }; line.insertCell().append(drop);
    });
    out.push(box);
  } else out.push(Object.assign(document.createElement("p"), { textContent: T("acc_none") }));
  $("tables").replaceChildren(...out);
}
$("units").onchange = e => { UNITS = e.target.value; try { localStorage.setItem("units", UNITS); } catch { /* private mode */ } sceneNote = ""; render(); };

// ---------------------------------------------------------------- start
$("steps").onclick = e => { const b = e.target.closest("button"); if (b) go(b.dataset.step).catch(err => say(err.message, true)); };
$("lang").onclick = () => { LANG = LANG === "fa" ? "en" : "fa"; try { localStorage.setItem("lang", LANG); } catch { /* private mode */ } listCameras(); render(); };
$("line-form").onsubmit = async e => { e.preventDefault(); try { S = await api("/api/board", { line_mm: number($("line").value) || 0 }); say("✓"); render(); } catch (err) { say(err.message, true); } };
$("board-full").onclick = () => $("board").querySelector(".stage").requestFullscreen();
$("camera").onchange = async e => { closeCamera(); const v = e.target.value; try { if (v === "phone") { S = await api("/api/camera", { name: "phone" }); fresh(); } else { device = v === "laptop" ? "" : v; if (isPhone()) S = await api("/api/camera", { name: "laptop" }); } render(); if (step !== "board" && step !== "accuracy") await go(step === "measure" ? "scene" : step); } catch (err) { say(err.message, true); } };
$("samples").onchange = e => { const name = e.target.value; if (!name) return $("clear").onclick(); work(null, async () => { S = await api("/api/sample", { name }); fresh(); await go("measure"); }); };
addEventListener("resize", () => { if (step === "measure" && S.map) drawLines(); });
api("/api/state").then(async s => { S = s; await listCameras(); if (S.map) step = "measure"; else if (S.camera) step = "scene"; await go(step); }).catch(e => say(e.message, true));
