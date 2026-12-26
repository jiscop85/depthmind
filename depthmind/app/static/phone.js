"use strict";
const $ = id => document.getElementById(id);
let last = null;
function show(s) {
  last = s; translate();
  $("task").textContent = T({ scene: "p_scene", calibrate: "p_cal" }[s.mode] || "p_wait");
  $("count").textContent = s.mode === "scene" ? `${T("f_photos")}: ${s.photos}` : T("cal_count", s.calibration.count, s.calibration.target);
}
function say(text, bad) { const m = $("message"); m.hidden = !text; m.textContent = text; m.className = bad ? "bad" : ""; }
async function send(files) {
  const notes = [];
  for (const [i, f] of [...files].entries()) {
    say(`${T("p_sending")} ${i + 1} / ${files.length}`);
    try {
      const r = await fetch("photo", { method: "POST", body: f }), d = await r.json();
      if (d.error) { notes.push(`${i + 1}: ${d.error}`); continue; }
      show(d); if (d.look && !d.look.accepted) notes.push(`${i + 1}: ${T("h_" + d.look.hint)}`);
    } catch { notes.push(`${i + 1}: ${T("no_net")}`); }
  }
  say(notes.length ? notes.join("  ") : T("p_sent"), notes.length > 0);
}
for (const id of ["one", "many"]) $(id).addEventListener("change", e => { if (e.target.files.length) send(e.target.files); setTimeout(() => { e.target.value = ""; }, 500); });
$("lang").onclick = () => { LANG = LANG === "fa" ? "en" : "fa"; try { localStorage.setItem("lang", LANG); } catch { /* private mode */ } show(last); };
const poll = () => fetch("status").then(r => r.json()).then(show).catch(() => {});
translate(); poll(); setInterval(poll, 3000);
