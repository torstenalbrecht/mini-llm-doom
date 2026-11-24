// mini·llm doom – Dashboard
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (n, d = 2) => (n == null ? "–" : Number(n).toFixed(d));
const fmtInt = (n) => Number(n || 0).toLocaleString("de-DE");

async function api(path, body, method) {
  const r = await fetch(path, {
    method: method || (body ? "POST" : "GET"),
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
let toastT;
function toast(msg, bad) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast on" + (bad ? " bad" : "");
  clearTimeout(toastT); toastT = setTimeout(() => (t.className = "toast"), 3500);
}
async function act(fn, okMsg) {
  try { const r = await fn(); if (okMsg) toast(okMsg); return r; }
  catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ state
let S = null;                    // letzter Status
let actions = [], grid = [6, 8];
let epHist = [], updHist = [];
const spark = { value: [], reward: [] };
let lastStep = null;

// ------------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "status") onStatus(m);
    else if (m.type === "step") onStep(m);
    else if (m.type === "episode") onEpisode(m);
    else if (m.type === "update") onUpdate(m);
  };
  ws.onclose = () => { $("#screen-msg").textContent = "Verbindung getrennt …"; $("#screen-msg").hidden = false; setTimeout(connect, 1500); };
}

// ------------------------------------------------------------------ status
function onStatus(s) {
  S = s;
  actions = s.model.actions; grid = s.model.grid;
  const c = s.model.config;
  $("#badge").innerHTML = `DoomGPT · ${c.n_layer} Layer · ${c.n_head} Heads · Breite ${c.n_embd} · <b>${fmtInt(s.model.params)}</b> Param. · ${(s.model.bytes / 1e6).toFixed(2)} MB`;
  // Spielwahl
  $$("input[name=game]").forEach((r) => (r.checked = r.value === s.env.game));
  const maps = s.games[s.env.game].maps;
  $("#map").innerHTML = maps.map((m) => `<option ${m === s.env.map ? "selected" : ""}>${m}</option>`).join("");
  $("#skill").value = s.env.skill;
  $("#game-info").textContent = `${s.env.title} · ${s.env.map} · ${s.env.wad}${s.env.original ? "" : " (Freedoom)"}`;
  // Steuerung
  $("#play").textContent = s.running ? "⏸ Pause" : "▶ Start";
  $("#play").classList.toggle("primary", !s.running);
  $("#learning").checked = s.learning;
  $$("input[name=speed]").forEach((r) => (r.checked = r.value === s.speed));
  $("#screen-msg").hidden = s.running || !!lastStep;
  if (!s.running && !lastStep) $("#screen-msg").textContent = "Drücke ▶ Start";
  $("#learn-state").textContent = s.learning ? `lernt · Stand: ${s.stats.loaded_from}` : `spielt nur (lernt nicht) · Stand: ${s.stats.loaded_from}`;
  // Statistik & Verläufe
  epHist = s.episode_hist; updHist = s.update_hist;
  setStats(s.stats);
  drawEpisodes(); drawUpdates(); renderEpTable();
  buildHeads(c.n_layer, c.n_head);
  // Reset-Dialog vorbelegen
  $("#r-layer").value = c.n_layer; $("#r-head").value = c.n_head; $("#r-embd").value = c.n_embd;
}

function setStats(st) {
  $("#l-steps").textContent = fmtInt(st.steps);
  $("#l-eps").textContent = fmtInt(st.episodes);
  $("#l-upd").textContent = fmtInt(st.updates);
  $("#l-best").textContent = st.best_return == null ? "–" : fmt(st.best_return);
}

// ------------------------------------------------------------------ step
const frameImg = new Image(), viewImg = new Image(), motionImg = new Image();
frameImg.onload = () => $("#screen").getContext("2d").drawImage(frameImg, 0, 0, 640, 480);
viewImg.onload = () => $("#view").getContext("2d").drawImage(viewImg, 0, 0);
motionImg.onload = () => $("#motion").getContext("2d").drawImage(motionImg, 0, 0);

// Kontrast-Skalierung: zeigt, welche Kacheln *mehr* Aufmerksamkeit bekommen als andere
function heat(ctx, vals, rows, cols, color) {
  const mx = Math.max(...vals), mn = Math.min(...vals), span = mx - mn || 1;
  ctx.clearRect(0, 0, cols, rows);
  vals.forEach((v, i) => {
    ctx.fillStyle = color((v - mn) / span);
    ctx.fillRect(i % cols, Math.floor(i / cols), 1, 1);
  });
}
const amber = (t) => `rgba(255,176,0,${0.8 * Math.pow(t, 1.6)})`;
const cyan = (t) => `rgba(76,201,240,${0.05 + 0.95 * t})`;

function onStep(m) {
  lastStep = m;
  $("#screen-msg").hidden = true;
  frameImg.src = "data:image/jpeg;base64," + m.frame;
  viewImg.src = "data:image/png;base64," + m.view;
  motionImg.src = "data:image/png;base64," + m.motion;
  $("#stepno").textContent = fmtInt(m.step);

  // Aufmerksamkeit: Mittel über alle Layer und Heads
  const [rows, cols] = grid, N = rows * cols;
  const avg = new Array(N).fill(0); let cnt = 0;
  m.attn.forEach((L) => L.forEach((h) => { h.forEach((v, i) => (avg[i] += v)); cnt++; }));
  avg.forEach((_, i) => (avg[i] /= cnt));
  const oc = $("#overlay-c");
  oc.style.opacity = $("#overlay").checked ? 0.75 : 0;
  heat(oc.getContext("2d"), avg, rows, cols, amber);
  heat($("#attnview").getContext("2d"), avg, rows, cols, cyan);
  // Heads
  m.attn.forEach((L, li) => L.forEach((h, hi) => {
    const c = document.getElementById(`hd-${li}-${hi}`);
    if (c) heat(c.getContext("2d"), h, rows, cols, cyan);
  }));
  const st = m.attn_state.flat();
  $("#s-statetok").textContent = (st.reduce((a, b) => a + b, 0) / st.length * 100).toFixed(1) + " %";

  // Entscheidung
  const mx = Math.max(...m.probs);
  $("#bars").innerHTML = m.probs.map((p, i) => `
    <div class="bar ${i === m.action ? "chosen" : ""}">
      <span class="lbl">${esc(actions[i] || i)}</span>
      <span class="track"><span class="fill" style="display:block;width:${(p / mx) * 100}%"></span></span>
      <span class="val">${(p * 100).toFixed(1)}%</span>
    </div>`).join("");
  $("#action-tag").textContent = "→ " + (actions[m.action] || "");
  const ent = -m.probs.reduce((s, p) => s + (p > 0 ? p * Math.log(p) : 0), 0);
  $("#s-entropy").textContent = (ent / Math.log(m.probs.length) * 100).toFixed(0) + " %";
  $("#s-value").textContent = fmt(m.value);
  $("#s-reward").textContent = (m.reward >= 0 ? "+" : "") + fmt(m.reward, 3);
  spark.value.push(m.value); spark.reward.push(m.reward);
  if (spark.value.length > 300) { spark.value.shift(); spark.reward.shift(); }
  drawSpark();

  // HUD
  $("#h-health").textContent = Math.round(m.vars.HEALTH);
  $("#h-armor").textContent = Math.round(m.vars.ARMOR);
  $("#h-ammo").textContent = Math.round(m.vars.SELECTED_WEAPON_AMMO);
  $("#h-kills").textContent = m.ep.kills;
  $("#h-cells").textContent = m.ep.cells;
  $("#h-ret").textContent = fmt(m.ep.return);
  $("#h-health").style.color = m.vars.HEALTH < 30 ? "var(--bad)" : "";

  // Belohnungs-Ereignisse
  const names = { kill: "Gegner besiegt", item: "Gegenstand", secret: "Geheimraum!", damage_taken: "Treffer kassiert",
    damage_dealt: "Treffer gelandet", death: "gestorben", exit: "Level geschafft!" };
  for (const [k, v] of Object.entries(m.parts || {})) {
    if (!names[k]) continue;
    const d = document.createElement("div");
    d.className = "pop " + (v >= 0 ? "pos" : "neg");
    d.textContent = `${v >= 0 ? "+" : ""}${v.toFixed(2)} ${names[k]}`;
    $("#pops").prepend(d); setTimeout(() => d.remove(), 2300);
  }

  // Schritte live mitzählen
  if (S) { S.stats.steps = m.step; $("#l-steps").textContent = fmtInt(m.step); }
}

function buildHeads(L, H) {
  const box = $("#heads");
  if (box.dataset.shape === `${L}x${H}`) return;
  box.dataset.shape = `${L}x${H}`;
  const [rows, cols] = grid;
  let html = `<div class="heads-row" style="--h:${H}"><span></span>${[...Array(H).keys()].map((h) => `<span class="heads-head">Head ${h + 1}</span>`).join("")}</div>`;
  for (let l = 0; l < L; l++) {
    html += `<div class="heads-row" style="--h:${H}"><span class="hl">L${l + 1}</span>${[...Array(H).keys()].map((h) => `<canvas id="hd-${l}-${h}" width="${cols}" height="${rows}"></canvas>`).join("")}</div>`;
  }
  box.innerHTML = html;
}

// ------------------------------------------------------------------ episodes / updates
function onEpisode(e) {
  epHist.push(e); if (epHist.length > 300) epHist.shift();
  if (S) { S.stats.episodes = e.n; S.stats.best_return = e.best; setStats(S.stats); }
  drawEpisodes(); renderEpTable();
  if (e.outcome === "Level geschafft") toast(`🎉 ${e.map} geschafft!`);
}
function onUpdate(u) {
  updHist.push(u); if (updHist.length > 300) updHist.shift();
  if (S) { S.stats.updates = u.n; setStats(S.stats); }
  drawUpdates();
}
function renderEpTable() {
  $("#eps").innerHTML = epHist.slice(-10).reverse().map((e) => `
    <tr><td>${e.n}</td><td>${esc(e.map)}</td><td>${esc(e.outcome)}</td><td>${e.steps}</td><td>${e.kills}</td><td>${e.cells}</td>
    <td class="${e.return >= 0 ? "pos" : "neg"}">${fmt(e.return)}</td></tr>`).join("")
    || `<tr><td colspan="7" class="muted">Noch keine Episode beendet.</td></tr>`;
}

// ------------------------------------------------------------------ charts
function setup(c) {
  const dpr = devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  if (c.width !== W * dpr || c.height !== H * dpr) { c.width = W * dpr; c.height = H * dpr; }
  const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  return [ctx, W, H];
}
function axes(ctx, W, H, lo, hi, L, R, T, B) {
  ctx.strokeStyle = "#2a2f38"; ctx.fillStyle = "#8b93a1"; ctx.font = "11px monospace"; ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const v = lo + (hi - lo) * i / 3, y = T + (1 - i / 3) * (H - T - B);
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - R, y); ctx.stroke(); ctx.fillText(v.toFixed(1), 2, y + 4);
  }
}
function empty(ctx, msg) { ctx.fillStyle = "#8b93a1"; ctx.font = "13px system-ui"; ctx.fillText(msg, 12, 24); }

function drawEpisodes() {
  const [ctx, W, H] = setup($("#ep-chart"));
  if (!epHist.length) return empty(ctx, "Erscheint, sobald die erste Episode endet.");
  const ys = epHist.map((e) => e.return);
  const lo = Math.min(0, ...ys), hi = Math.max(0.5, ...ys);
  const L = 36, R = 8, T = 8, B = 16, n = ys.length;
  const x = (i) => L + (n === 1 ? 0.5 : i / (n - 1)) * (W - L - R), y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  axes(ctx, W, H, lo, hi, L, R, T, B);
  ctx.strokeStyle = "#555"; ctx.beginPath(); ctx.moveTo(L, y(0)); ctx.lineTo(W - R, y(0)); ctx.stroke();
  ctx.fillStyle = "rgba(139,147,161,.6)";
  ys.forEach((v, i) => { ctx.beginPath(); ctx.arc(x(i), y(v), 2.5, 0, 7); ctx.fill(); });
  ctx.strokeStyle = "#ffb000"; ctx.lineWidth = 2; ctx.beginPath();
  ys.forEach((_, i) => {
    const w = ys.slice(Math.max(0, i - 19), i + 1), m = w.reduce((a, b) => a + b, 0) / w.length;
    i ? ctx.lineTo(x(i), y(m)) : ctx.moveTo(x(i), y(m));
  });
  ctx.stroke();
  ctx.fillStyle = "#8b93a1"; ctx.textAlign = "right"; ctx.fillText(`Episode ${epHist[n - 1].n}`, W - R, H - 2); ctx.textAlign = "left";
}

function drawUpdates() {
  const [ctx, W, H] = setup($("#upd-chart"));
  if (!updHist.length) return empty(ctx, "Erscheint nach dem ersten Lernschritt (256 Spielschritte).");
  const L = 8, R = 8, T = 8, B = 8, n = updHist.length;
  const x = (i) => L + (n === 1 ? 0.5 : i / (n - 1)) * (W - L - R);
  const series = [
    ["value_loss", "#4cc9f0", null], ["entropy", "#ffb000", [0, Math.log(actions.length || 11)]], ["explained_var", "#5ad19a", [-1, 1]],
  ];
  ctx.strokeStyle = "#2a2f38"; ctx.strokeRect(L, T, W - L - R, H - T - B);
  for (const [k, col, range] of series) {
    const ys = updHist.map((u) => u[k]);
    const lo = range ? range[0] : Math.min(...ys), hi = range ? range[1] : Math.max(...ys) + 1e-9;
    const y = (v) => T + (1 - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo || 1)) * (H - T - B);
    ctx.strokeStyle = col; ctx.lineWidth = 1.8; ctx.beginPath();
    ys.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.stroke();
  }
  const u = updHist[n - 1];
  ctx.fillStyle = "#8b93a1"; ctx.font = "11px monospace"; ctx.textAlign = "right";
  ctx.fillText(`#${u.n} · Value-Fehler ${u.value_loss.toFixed(3)} · Entropie ${u.entropy.toFixed(2)} · erkl. Var. ${u.explained_var.toFixed(2)}`, W - R - 4, T + 14);
  ctx.textAlign = "left";
}

function drawSpark() {
  const [ctx, W, H] = setup($("#spark"));
  const v = spark.value, r = spark.reward, n = v.length;
  if (n < 2) return;
  const all = [...v, ...r], lo = Math.min(...all, -0.1), hi = Math.max(...all, 0.1);
  const x = (i) => (i / (n - 1)) * W, y = (val) => 4 + (1 - (val - lo) / (hi - lo)) * (H - 8);
  ctx.strokeStyle = "#2a2f38"; ctx.beginPath(); ctx.moveTo(0, y(0)); ctx.lineTo(W, y(0)); ctx.stroke();
  ctx.fillStyle = "#5ad19a";
  r.forEach((val, i) => { if (Math.abs(val) > 0.002) ctx.fillRect(x(i) - 1, Math.min(y(0), y(val)), 2, Math.abs(y(val) - y(0)) || 1); });
  ctx.strokeStyle = "#4cc9f0"; ctx.lineWidth = 1.6; ctx.beginPath();
  v.forEach((val, i) => (i ? ctx.lineTo(x(i), y(val)) : ctx.moveTo(x(i), y(val))));
  ctx.stroke();
}
addEventListener("resize", () => { drawEpisodes(); drawUpdates(); drawSpark(); });

// ------------------------------------------------------------------ Steuerung
$("#play").onclick = () => act(() => api("/api/control", { running: !S.running }));
$("#learning").onchange = (e) => act(() => api("/api/control", { learning: e.target.checked }),
  e.target.checked ? "Lernen eingeschaltet" : "Nur spielen – das Modell verändert sich nicht");
$$("input[name=speed]").forEach((r) => (r.onchange = () => act(() => api("/api/control", { speed: r.value }))));
$$("input[name=game]").forEach((r) => (r.onchange = () => {
  lastStep = null;
  act(() => api("/api/game", { game: r.value, skill: +$("#skill").value }), `${r.value === "doom" ? "Doom" : "Doom II"} geladen`);
}));
$("#map").onchange = () => act(() => api("/api/game", { game: S.env.game, map: $("#map").value, skill: +$("#skill").value }), `Karte ${$("#map").value}`);
$("#skill").onchange = () => act(() => api("/api/game", { game: S.env.game, map: S.env.map, skill: +$("#skill").value }), "Schwierigkeit geändert");

async function loadCkpts(sel) {
  const list = await api("/api/checkpoints");
  $("#ckpts").innerHTML = list.length
    ? list.map((c) => `<option value="${esc(c.name)}" ${c.name === sel ? "selected" : ""}>${esc(c.name)} · ${fmtInt(c.steps)} Schr. · ${esc(c.saved_at || "")}</option>`).join("")
    : `<option value="">– keine Spielstände –</option>`;
}
$("#save").onclick = async () => {
  const name = $("#save-name").value.trim() || `stand-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}`;
  const r = await act(() => api("/api/save", { name }), `Gespeichert: ${name}`);
  if (r) { $("#save-name").value = ""; loadCkpts(r.name); }
};
$("#load").onclick = () => {
  const n = $("#ckpts").value; if (!n) return;
  spark.value = []; spark.reward = [];
  act(() => api("/api/load", { name: n }), `Geladen: ${n}`);
};
$("#del").onclick = async () => {
  const n = $("#ckpts").value; if (!n || !confirm(`Spielstand „${n}“ löschen?`)) return;
  await act(() => api("/api/checkpoints/" + encodeURIComponent(n), null, "DELETE"), "Gelöscht");
  loadCkpts();
};
$("#reset-open").onclick = () => { $("#r-err").textContent = ""; $("#reset-dlg").showModal(); };
$("#reset-go").onclick = async (e) => {
  e.preventDefault();
  try {
    await api("/api/reset", { arch: { n_layer: +$("#r-layer").value, n_head: +$("#r-head").value, n_embd: +$("#r-embd").value },
      allow_large: $("#r-large").checked });
    spark.value = []; spark.reward = []; $("#heads").dataset.shape = "";
    $("#reset-dlg").close(); toast("Auf Anfangszustand zurückgesetzt");
  } catch (err) { $("#r-err").textContent = err.message; }
};

connect(); loadCkpts();
