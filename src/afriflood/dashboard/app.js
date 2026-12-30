/* AfriFlood Explorer: a thin client over the AfriFlood REST API (/v1/basins). */
"use strict";

const I18N = {
  en: {
    notice: "Research hindcast · not an official warning", api: "API",
    title: "African flood basins",
    lead: "Pick a basin to replay the flood forecast on any day since 2015 and compare it with what the radar and optical satellites actually saw.",
    tiers: "Radar reference: <b>corroborated</b> = trustworthy flood labels; <b>screened</b> = usable with care; <b>excluded</b> = radar labels unreliable here.",
    all: "All basins", issued: "Issue date", d: "d", layers: "Map layers",
    l_fc: "Forecast probability", l_s1: "Flood seen by radar (S1)", l_s2: "Flood seen by optical (S2)",
    l_blind: "Not seen by optical (clouds)", l_riv: "Main channels",
    year: "The year around this date", chart_hint: "Click the chart to jump to a date.",
    corroborated: "corroborated", screened: "screened", excluded: "excluded", unknown: "unrated", user: "your data", synthetic: "synthetic",
    model_ready: "model ready", no_model: "no model yet",
    max_p: "highest risk", area50: "cells ≥ 10 % (~1 km² each)", rain3: "rain, last 3 days (basin mean)",
    s1seen: "radar saw", s2seen: "optical saw", of_basin: "of the basin",
    no_model_msg: "No trained model for this basin yet. Satellite layers still work. To add a forecast, run",
    rain_mm: "Rain (mm/day)", seen: "Share of basin seen",
    bias_h: "Why labels matter here",
    bias_txt: (b) => `In dry weather the optical satellite sees <b>${pct(b.s2_obs_dry)}</b> of the basin; after heavy rain only <b>${pct(b.s2_obs_heavy)}</b> (radar: <b>${pct(b.s1_obs_heavy)}</b>).`,
    bias_miss: (b) => `Of the floods radar detects after heavy rain, the optical satellite misses <b>${pct(b.s2_unobs_of_s1_floods_heavy)}</b> behind clouds. Treating "not seen" as "dry" erases <b>${pct(b.naive_false_negative_season)}</b> of flood-season floods.`,
    model_h: "Model", trained: "trained", test: "test period", prauc: "PR-AUC (3-day)", base: "base rate",
    vs_h: (h) => `Skill at ${h} day${h > 1 ? "s" : ""}, test period`, vs_model: "this model", vs_clim: "climatology",
    vs_pers: "persistence", vs_chance: "chance", vs_bss: "Brier skill",
    vs_help: "PR-AUC: how well flooded cells are ranked above dry ones (1 = perfect; chance = share of flooded cells). Brier skill: how good the probabilities are (0 = no better than the base rate). Climatology = how often each cell flooded in that month in the training years; persistence = the last satellite image.",
    vs_win: "Beats both reference forecasts at this lead.",
    vs_lose: (n) => n.length > 1
      ? "Both simple references do at least as well at this lead: the model adds no skill here yet."
      : `${n[0][0].toUpperCase() + n[0].slice(1)} does at least as well at this lead: the model adds no skill over it yet.`,
    vs_none: "Reference forecasts not computed yet: run afriflood evaluate.",
    vs_mixed: (c, r) => [
      c.length ? `Ranks risk better than ${c.join(" and ")}, whose probabilities are slightly better calibrated at this lead.` : "",
      r.length ? `Better calibrated than ${r.join(" and ")}, which ranks risk at least as well at this lead.` : ""].join(" ").trim(),
    seeds: "ensemble members", sensor: "trained on",
    excluded_warn: "Radar labels are unreliable in this basin: treat forecasts and radar layers as illustrative only.",
    loading: "Loading…", err: "Could not load", synthetic: "synthetic demo",
    tip_p: "forecast", tip_s1: "radar", tip_s2: "optical", flood: "flood", dry: "dry", unseen: "not seen",
  },
  fr: {
    notice: "Rejeu de recherche · pas une alerte officielle", api: "API",
    title: "Bassins inondables africains",
    lead: "Choisissez un bassin pour rejouer la prévision de crue n’importe quel jour depuis 2015 et la comparer à ce que les satellites radar et optique ont réellement vu.",
    tiers: "Référence radar : <b>corroborée</b> = labels de crue fiables ; <b>filtrée</b> = utilisable avec prudence ; <b>exclue</b> = labels radar non fiables ici.",
    all: "Tous les bassins", issued: "Date d’émission", d: "j", layers: "Couches",
    l_fc: "Probabilité prévue", l_s1: "Crue vue par le radar (S1)", l_s2: "Crue vue par l’optique (S2)",
    l_blind: "Non vu par l’optique (nuages)", l_riv: "Chenaux principaux",
    year: "L’année autour de cette date", chart_hint: "Cliquez sur le graphique pour changer de date.",
    corroborated: "corroborée", screened: "filtrée", excluded: "exclue", unknown: "non évaluée", user: "vos données", synthetic: "synthétique",
    model_ready: "modèle prêt", no_model: "pas encore de modèle",
    max_p: "risque maximal", area50: "cellules ≥ 10 % (~1 km² chacune)", rain3: "pluie, 3 derniers jours (moyenne)",
    s1seen: "le radar a vu", s2seen: "l’optique a vu", of_basin: "du bassin",
    no_model_msg: "Pas encore de modèle entraîné pour ce bassin. Les couches satellite fonctionnent. Pour ajouter une prévision, lancez",
    rain_mm: "Pluie (mm/j)", seen: "Part du bassin vue",
    bias_h: "Pourquoi les labels comptent ici",
    bias_txt: (b) => `Par temps sec, le satellite optique voit <b>${pct(b.s2_obs_dry)}</b> du bassin ; après de fortes pluies, seulement <b>${pct(b.s2_obs_heavy)}</b> (radar : <b>${pct(b.s1_obs_heavy)}</b>).`,
    bias_miss: (b) => `Parmi les crues que le radar détecte après de fortes pluies, l’optique en manque <b>${pct(b.s2_unobs_of_s1_floods_heavy)}</b> sous les nuages. Traiter « non vu » comme « sec » efface <b>${pct(b.naive_false_negative_season)}</b> des crues de saison.`,
    model_h: "Modèle", trained: "entraîné le", test: "période de test", prauc: "PR-AUC (3 jours)", base: "taux de base",
    vs_h: (h) => `Performance à ${h} jour${h > 1 ? "s" : ""}, période de test`, vs_model: "ce modèle", vs_clim: "climatologie",
    vs_pers: "persistance", vs_chance: "hasard", vs_bss: "score Brier",
    vs_help: "PR-AUC : à quel point les cellules inondées sont classées au-dessus des sèches (1 = parfait ; hasard = part de cellules inondées). Score Brier : qualité des probabilités (0 = pas mieux que le taux de base). Climatologie = fréquence d'inondation de chaque cellule ce mois-là pendant les années d'entraînement ; persistance = la dernière image satellite.",
    vs_win: "Fait mieux que les deux prévisions de référence à cette échéance.",
    vs_lose: (n) => n.length > 1
      ? "Les deux références simples font au moins aussi bien à cette échéance : le modèle n'apporte pas encore de gain ici."
      : `La ${n[0]} fait au moins aussi bien à cette échéance : le modèle n'apporte pas encore de gain sur elle.`,
    vs_none: "Prévisions de référence pas encore calculées : lancez afriflood evaluate.",
    vs_mixed: (c, r) => [
      c.length ? `Classe mieux le risque que la ${c.join(" et la ")}, dont les probabilités sont un peu mieux calibrées à cette échéance.` : "",
      r.length ? `Mieux calibré que la ${r.join(" et la ")}, qui classe le risque au moins aussi bien à cette échéance.` : ""].join(" ").trim(),
    seeds: "membres de l’ensemble", sensor: "entraîné sur",
    excluded_warn: "Les labels radar ne sont pas fiables dans ce bassin : prévisions et couches radar à titre indicatif seulement.",
    loading: "Chargement…", err: "Échec du chargement", synthetic: "démo synthétique",
    tip_p: "prévision", tip_s1: "radar", tip_s2: "optique", flood: "crue", dry: "sec", unseen: "non vu",
  },
};

const $ = (s) => document.querySelector(s);
const pct = (v, d = 0) => (v == null || Number.isNaN(v) ? "—" : `${(100 * v).toFixed(d)} %`);
const state = {
  lang: "en",
  basins: [], basin: null, date: null, horizon: 3,
  fc: null, obs: null, rivers: null, ts: null,
  layers: { forecast: true, s1: true, s2: false, blind: false, rivers: true },
};
state.lang = localGet("lang") || ((navigator.language || "en").startsWith("fr") ? "fr" : "en");
const t = (k) => I18N[state.lang][k] ?? I18N.en[k] ?? k;

function localGet(k) { try { return localStorage.getItem(`afriflood.${k}`); } catch { return null; } }
function localSet(k, v) { try { localStorage.setItem(`afriflood.${k}`, v); } catch { /* private mode */ } }

async function api(path) {
  const r = await fetch(path);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(body.detail || `${r.status}`); e.status = r.status; throw e; }
  return body;
}
function decode(b64) {
  const s = atob(b64); const a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
  return a;
}
function toast(msg, ms = 2500) {
  const el = $("#toast"); el.textContent = msg; el.hidden = !msg;
  clearTimeout(toast.t); if (msg && ms) toast.t = setTimeout(() => (el.hidden = true), ms);
}

/* ------------------------------------------------------------------ i18n */
function applyLang() {
  document.documentElement.lang = state.lang;
  $("#lang").textContent = state.lang === "fr" ? "EN" : "FR";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const v = t(el.dataset.i18n); if (typeof v === "string") el.innerHTML = v;
  });
  renderList();
  if (state.basin) { renderHeader(); renderStats(); renderBias(); renderModel(); renderChart(); }
}

/* ------------------------------------------------------------------ map */
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;
const map = L.map("map", { zoomControl: true, attributionControl: true, worldCopyJump: true })
  .setView([2, 20], 3);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 15,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);
const overlays = {};
let markers = L.layerGroup().addTo(map);

function bounds(g) { return [[g.south, g.west], [g.north, g.east]]; }

function rasterLayer(key, W, H, paint) {
  if (overlays[key]) { map.removeLayer(overlays[key]); delete overlays[key]; }
  if (!state.layers[key]) return;
  const c = document.createElement("canvas"); c.width = W; c.height = H;
  const ctx = c.getContext("2d"); const img = ctx.createImageData(W, H);
  let any = false;
  for (let i = 0; i < W * H; i++) {
    const rgba = paint(i, (i / W) | 0, i % W);
    if (rgba) { img.data.set(rgba, 4 * i); any = true; }
  }
  if (!any) return;
  ctx.putImageData(img, 0, 0);
  overlays[key] = L.imageOverlay(c.toDataURL(), bounds(state.basin.grid), { interactive: false }).addTo(map);
}

const P_MIN = 0.015; // cells below this are left clear
const API_V = "3"; // bump when response fields change (responses are browser-cached)
const RAMP = [[207, 227, 251], [31, 122, 224], [11, 61, 145]];
function rampColor(v) {
  const x = Math.min(1, v) * 2; const k = Math.min(1, Math.floor(x)); const f = x - k;
  const a = RAMP[k], b = RAMP[k + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

function drawLayers() {
  const b = state.basin; if (!b) return;
  const [H, W] = b.shape;
  const fc = state.fc && decode(state.fc.horizons.find((h) => h.days === state.horizon).probability);
  rasterLayer("forecast", W, H, (i) => {
    if (!fc) return null;
    // square-root ramp over 0-100 %: low risks stay visible, high ones separate
    const p = fc[i] / 255; if (p < P_MIN) return null;
    const v = Math.sqrt(p);
    const [r, g, bl] = rampColor(v);
    return [r, g, bl, Math.round(70 + 170 * v)];
  });
  const s1 = state.obs?.sensors?.s1, s2 = state.obs?.sensors?.s2;
  const f1 = s1 && decode(s1.flood), f2 = s2 && decode(s2.flood), o2 = s2 && decode(s2.observed);
  rasterLayer("blind", W, H, (i, r, c) => (o2 && !o2[i] && (r + c) % 3 === 0 ? [138, 148, 163, 150] : null));
  rasterLayer("s2", W, H, (i) => (f2 && f2[i] ? [27, 175, 122, 235] : null));
  rasterLayer("s1", W, H, (i) => (f1 && f1[i] ? [235, 104, 52, 235] : null));
  const rv = state.rivers;
  rasterLayer("rivers", W, H, (i) => (rv && rv[i] ? (dark() ? [159, 179, 200, 170] : [74, 90, 112, 150]) : null));
  // keep a stable stacking order
  ["forecast", "blind", "s2", "s1", "rivers"].forEach((k) => overlays[k]?.bringToFront());
}

/* ------------------------------------------------------------------ list view */
function tierBadge(tier) { return `<span class="tier ${tier}">${t(tier) || tier}</span>`; }

function renderList() {
  const ul = $("#basins"); ul.replaceChildren();
  markers.clearLayers();
  for (const b of state.basins) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.innerHTML = `<span class="row"><span class="name">${b.name}</span>${tierBadge(b.tier)}</span>
      <span class="sub">${b.regime ?? ""}${b.regime ? " · " : ""}${b.model_available ? t("model_ready") : t("no_model")}</span>`;
    btn.addEventListener("click", () => openBasin(b.id));
    li.append(btn); ul.append(li);
    if (b.grid && !state.basin) {
      const color = { corroborated: "#1a7f4b", screened: "#a76a00", synthetic: "#6b7785", user: "#1f7ae0" }[b.tier] || "#b3261e";
      const m = L.rectangle(bounds(b.grid), { color, weight: 2, fillOpacity: 0.12 })
        .bindTooltip(b.name.split(",")[0], { permanent: false, direction: "top", className: "basin-label" })
        .on("click", () => openBasin(b.id));
      markers.addLayer(m);
    }
  }
}

/* ------------------------------------------------------------------ basin view */
async function openBasin(id, date) {
  toast(t("loading"), 0);
  try {
    const b = await api(`/v1/basins/${id}`);
    state.basin = b; state.ts = null; state.fc = null; state.obs = null;
    const rv = await api(`/v1/basins/${id}/layers/rivers`);
    state.rivers = decode(rv.rivers);
    $("#view-list").hidden = true; $("#view-basin").hidden = false;
    $("#date").min = b.issue_dates.min; $("#date").max = b.issue_dates.max;
    markers.clearLayers();
    map.fitBounds(bounds(b.grid), { padding: [20, 20] });
    renderHeader(); renderBias(); renderModel();
    const want = date || b.suggested_date || defaultDate(b);
    await setDate(want);
    toast("");
  } catch (e) { toast(`${t("err")}: ${e.message}`, 5000); }
}

function defaultDate(b) {
  // the last flood-season peak is more telling than the dry season
  const max = new Date(b.issue_dates.max);
  const season = b.flood_season?.length ? b.flood_season : [8];
  const month = season[Math.floor(season.length / 2)];
  let y = max.getUTCFullYear();
  if (new Date(Date.UTC(y, month - 1, 15)) > max) y -= 1;
  return `${y}-${String(month).padStart(2, "0")}-15`;
}

function fitAfrica() {
  const real = state.basins.filter((b) => b.grid && b.tier !== "synthetic");
  if (!real.length) return map.setView([2, 20], 3);
  const lat = real.flatMap((b) => [b.grid.south, b.grid.north]);
  const lon = real.flatMap((b) => [b.grid.west, b.grid.east]);
  map.fitBounds([[Math.min(...lat), Math.min(...lon)], [Math.max(...lat), Math.max(...lon)]], { padding: [40, 40] });
}

function closeBasin() {
  state.basin = null;
  Object.keys(overlays).forEach((k) => { map.removeLayer(overlays[k]); delete overlays[k]; });
  $("#view-basin").hidden = true; $("#view-list").hidden = false;
  history.replaceState(null, "", "#");
  renderList(); fitAfrica();
}

function renderHeader() {
  const b = state.basin;
  $("#b-name").textContent = b.name;
  $("#b-regime").textContent = b.regime || "";
  $("#b-tier").outerHTML = `<span id="b-tier" class="tier ${b.tier}">${t(b.tier)}</span>`;
}

/* shareable state: #basin/date/horizon/layer,layer */
function syncHash() {
  const b = state.basin; if (!b) return;
  const on = Object.keys(state.layers).filter((k) => state.layers[k]).join(",");
  history.replaceState(null, "", `#${b.id}/${state.date}/${state.horizon}/${on}`);
}
function applyHashView(h, layers) {
  if ([1, 3, 7].includes(+h)) {
    state.horizon = +h;
    document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-checked", +x.dataset.h === state.horizon));
  }
  if (layers) {
    const on = new Set(layers.split(","));
    for (const k of Object.keys(state.layers)) state.layers[k] = on.has(k);
    document.querySelectorAll("[data-layer]").forEach((cb) => (cb.checked = state.layers[cb.dataset.layer]));
  }
}

let reqId = 0;
async function setDate(d) {
  const b = state.basin; if (!b) return;
  if (d < b.issue_dates.min) d = b.issue_dates.min;
  if (d > b.issue_dates.max) d = b.issue_dates.max;
  state.date = d; $("#date").value = d;
  syncHash();
  const my = ++reqId;
  const [fc, obs] = await Promise.all([
    b.model ? api(`/v1/basins/${b.id}/forecast?issued=${d}&v=${encodeURIComponent(b.model.trained_at)}`).catch((e) => ({ error: e })) : null,
    api(`/v1/basins/${b.id}/observations?issued=${d}&v=${API_V}`),
  ]);
  if (my !== reqId) return; // a newer request won
  state.fc = fc && !fc.error ? fc : null; state.obs = obs;
  const y = d.slice(0, 4);
  if (!state.ts || state.ts.year !== y) {
    const ts = await api(`/v1/basins/${b.id}/timeseries?start=${y}-01-01&end=${y}-12-31`);
    ts.year = y; state.ts = ts;
  }
  drawLayers(); renderStats(); renderChart();
}

function shift(days) {
  const d = new Date(`${state.date}T00:00:00Z`); d.setUTCDate(d.getUTCDate() + days);
  setDate(d.toISOString().slice(0, 10));
}

function stat(v, k, cls = "") { return `<div class="stat ${cls}"><div class="v">${v}</div><div class="k">${k}</div></div>`; }

function renderStats() {
  const el = $("#stats"); const b = state.basin; if (!b) return;
  let html = "";
  if (state.fc) {
    const h = state.fc.horizons.find((x) => x.days === state.horizon);
    html += stat(pct(h.max, 1), t("max_p")) + stat((h.cells_above_10pct ?? 0).toLocaleString(), t("area50"));
  } else {
    html += `<div class="stat wide msg">${t("no_model_msg")} <code>afriflood train --basin ${b.id}</code></div>`;
  }
  const o = state.obs?.sensors || {};
  if (o.s1) html += stat(pct(o.s1.observed_share), `${t("s1seen")} ${t("of_basin")}`);
  if (o.s2) html += stat(pct(o.s2.observed_share), `${t("s2seen")} ${t("of_basin")}`);
  if (state.obs?.rain_3d_mean_mm != null) html += stat(`${state.obs.rain_3d_mean_mm.toFixed(1)} mm`, t("rain3"), "wide");
  if (b.tier === "excluded") html += `<div class="stat wide msg">⚠ ${t("excluded_warn")}</div>`;
  el.innerHTML = html;
}

function renderBias() {
  const lb = state.basin?.label_bias || {};
  const el = $("#bias");
  if (lb.s2_obs_dry == null) { el.innerHTML = ""; return; }
  el.innerHTML = `<h2>${t("bias_h")}</h2><p>${t("bias_txt")(lb)}</p>` +
    (lb.s2_unobs_of_s1_floods_heavy ? `<p>${t("bias_miss")(lb)}</p>` : "");
}

function renderModel() {
  const m = state.basin?.model; const el = $("#model");
  if (!m) { el.innerHTML = ""; return; }
  el.innerHTML = `<h2>${t("model_h")}</h2>${renderVersus(m.test_metrics?.[`${state.horizon}d`])}<div class="kv">
    <span>${t("test")}</span><span>${m.test_period.join(" → ")}</span>
    <span>${t("sensor")}</span><span>${m.sensor.toUpperCase()}</span>
    <span>${t("seeds")}</span><span>${m.seeds.length}</span>
    <span>${t("trained")}</span><span>${m.trained_at.slice(0, 10)}</span></div>
    <p class="fine">${m.note}</p>`;
}

/* the model against reference forecasts, for the selected lead time */
function renderVersus(k) {
  if (!k || k.pr_auc == null) return "";
  const ref = k.baselines || {};
  const rows = [["vs_model", k, "model"]];
  if (ref.climatology) rows.push(["vs_clim", ref.climatology, "ref"]);
  if (ref.persistence) rows.push(["vs_pers", ref.persistence, "ref"]);
  rows.push(["vs_chance", { pr_auc: k.base_rate, brier_skill_vs_base_rate: 0 }, "chance"]);
  const top = Math.max(...rows.map((r) => r[1].pr_auc));
  const bar = (r) => `<span class="vs-row ${r[2]}"><span class="vs-name">${t(r[0])}</span>
      <span class="vs-track"><i style="width:${(100 * r[1].pr_auc / top).toFixed(1)}%"></i></span>
      <b>${r[1].pr_auc.toFixed(2)}</b><span class="vs-bss">${r[1].brier_skill_vs_base_rate.toFixed(2)}</span></span>`;
  let verdict = t("vs_none");
  if (ref.climatology) {
    const nm = (n) => t(n === "climatology" ? "vs_clim" : "vs_pers");
    const ent = Object.entries(ref);
    const both = ent.filter(([, v]) => v.pr_auc >= k.pr_auc && v.brier_skill_vs_base_rate >= k.brier_skill_vs_base_rate);
    const calib = ent.filter(([, v]) => v.pr_auc < k.pr_auc && v.brier_skill_vs_base_rate >= k.brier_skill_vs_base_rate);
    const rank = ent.filter(([, v]) => v.pr_auc >= k.pr_auc && v.brier_skill_vs_base_rate < k.brier_skill_vs_base_rate);
    if (both.length) verdict = t("vs_lose")(both.map(([n]) => nm(n)));
    else if (calib.length || rank.length) verdict = t("vs_mixed")(calib.map(([n]) => nm(n)), rank.map(([n]) => nm(n)));
    else verdict = t("vs_win");
  }
  return `<div class="vs" role="table" aria-label="${t("vs_h")(state.horizon)}">
    <div class="vs-head"><span>${t("vs_h")(state.horizon)}</span><span>PR-AUC</span><span>${t("vs_bss")}</span></div>
    ${rows.map(bar).join("")}</div><p class="vs-verdict">${verdict}</p>
    <details class="fine"><summary>?</summary>${t("vs_help")}</details>`;
}

/* ------------------------------------------------------------------ chart */
function renderChart() {
  const ts = state.ts, el = $("#chart"); if (!ts) return;
  const n = ts.dates.length, W = 340, P = 30, h1 = 62, h2 = 62, gap = 22, H = h1 + h2 + gap + 34;
  const x = (i) => P + (i / Math.max(1, n - 1)) * (W - P - 6);
  const rmax = Math.max(10, ...ts.rain_mm.map((v) => v ?? 0));
  const css = getComputedStyle(document.documentElement);
  const c = (v) => css.getPropertyValue(v).trim();
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${t("rain_mm")}, ${t("seen")}">`;
  s += `<text x="${P}" y="10">${t("rain_mm")}</text>`;
  const y1 = (v) => 14 + h1 - (v / rmax) * h1;
  s += `<line x1="${P}" x2="${W - 6}" y1="${14 + h1}" y2="${14 + h1}" stroke="${c("--line")}"/>`;
  const bw = Math.max(1, (W - P - 6) / n - 0.2);
  ts.rain_mm.forEach((v, i) => { if (v > 0.2) s += `<rect x="${x(i) - bw / 2}" y="${y1(v)}" width="${bw}" height="${14 + h1 - y1(v)}" fill="${c("--water")}"/>`; });
  s += `<text x="${P - 4}" y="${y1(rmax) + 4}" text-anchor="end">${Math.round(rmax)}</text>`;
  const top2 = 14 + h1 + gap;
  s += `<text x="${P}" y="${top2 - 4}">${t("seen")}</text>`;
  const y2 = (v) => top2 + h2 - v * h2;
  s += `<line x1="${P}" x2="${W - 6}" y1="${y2(0)}" y2="${y2(0)}" stroke="${c("--line")}"/>`;
  s += `<line x1="${P}" x2="${W - 6}" y1="${y2(1)}" y2="${y2(1)}" stroke="${c("--line")}" stroke-dasharray="2 3"/>`;
  s += `<text x="${P - 4}" y="${y2(1) + 4}" text-anchor="end">100%</text><text x="${P - 4}" y="${y2(0) + 3}" text-anchor="end">0</text>`;
  for (const [key, col, shape] of [["s2_observed", "--s2", "sq"], ["s1_observed", "--s1", "ci"]]) {
    (ts[key] || []).forEach((v, i) => {
      if (v == null) return;
      s += shape === "ci"
        ? `<circle cx="${x(i)}" cy="${y2(v)}" r="2.4" fill="${c(col)}"/>`
        : `<rect x="${x(i) - 2}" y="${y2(v) - 2}" width="4" height="4" fill="${c(col)}"/>`;
    });
  }
  const months = state.lang === "fr" ? "JFMAMJJASOND" : "JFMAMJJASOND";
  ts.dates.forEach((d, i) => { if (d.endsWith("-01")) s += `<text x="${x(i)}" y="${H - 18}">${months[+d.slice(5, 7) - 1]}</text>`; });
  s += `<circle cx="${P + 4}" cy="${H - 5}" r="3" fill="${c("--s1")}"/><text x="${P + 11}" y="${H - 2}">S1 radar</text>`;
  s += `<rect x="${P + 72}" y="${H - 8}" width="6" height="6" fill="${c("--s2")}"/><text x="${P + 82}" y="${H - 2}">S2 ${state.lang === "fr" ? "optique" : "optical"}</text>`;
  const sel = ts.dates.indexOf(state.date);
  if (sel >= 0) s += `<line x1="${x(sel)}" x2="${x(sel)}" y1="10" y2="${y2(0)}" stroke="${c("--sun")}" stroke-width="2"/>`;
  s += `<rect class="hit" x="${P}" y="0" width="${W - P - 6}" height="${y2(0)}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  const svg = el.querySelector("svg");
  svg.addEventListener("click", (ev) => {
    const r = svg.getBoundingClientRect(); const px = ((ev.clientX - r.left) / r.width) * W;
    const i = Math.round(((px - P) / (W - P - 6)) * (n - 1));
    if (i >= 0 && i < n) setDate(ts.dates[i]);
  });
}

/* ------------------------------------------------------------------ hover tooltip */
map.on("mousemove", (ev) => {
  const b = state.basin, tip = $("#tip");
  if (!b) { tip.hidden = true; return; }
  const g = b.grid, [H, W] = b.shape;
  const r = Math.floor((g.north - ev.latlng.lat) / g.res), c = Math.floor((ev.latlng.lng - g.west) / g.res);
  if (r < 0 || r >= H || c < 0 || c >= W) { tip.hidden = true; return; }
  const i = r * W + c;
  const lines = [`${ev.latlng.lat.toFixed(3)}°, ${ev.latlng.lng.toFixed(3)}°`];
  if (state.fc) {
    const h = state.fc.horizons.find((x) => x.days === state.horizon);
    const p = decode(h.probability)[i] / 255, lo = decode(h.lower)[i] / 255, hi = decode(h.upper)[i] / 255;
    lines.push(`${t("tip_p")} ${state.horizon} ${t("d")}: <b>${pct(p, 1)}</b> <span class="muted">[${pct(lo, 1)}–${pct(hi, 1)}]</span>`);
  }
  for (const s of ["s1", "s2"]) {
    const o = state.obs?.sensors?.[s]; if (!o) continue;
    const seen = decode(o.observed)[i], fl = decode(o.flood)[i];
    lines.push(`${t(`tip_${s}`)}: <b>${!seen ? t("unseen") : fl ? t("flood") : t("dry")}</b>`);
  }
  tip.innerHTML = lines.join("<br>");
  const p = ev.containerPoint; tip.style.left = `${p.x + 14}px`; tip.style.top = `${p.y + 14}px`; tip.hidden = false;
});
map.on("mouseout", () => ($("#tip").hidden = true));

/* ------------------------------------------------------------------ wiring */
$("#back").addEventListener("click", closeBasin);
$("#prev").addEventListener("click", () => shift(-1));
$("#next").addEventListener("click", () => shift(1));
$("#date").addEventListener("change", (e) => e.target.value && setDate(e.target.value));
document.querySelectorAll(".seg button").forEach((btn) => btn.addEventListener("click", () => {
  state.horizon = +btn.dataset.h;
  document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-checked", x === btn));
  drawLayers(); renderStats(); renderModel(); syncHash();
}));
document.querySelectorAll("[data-layer]").forEach((cb) => cb.addEventListener("change", () => {
  state.layers[cb.dataset.layer] = cb.checked; drawLayers(); syncHash();
}));
$("#lang").addEventListener("click", () => { state.lang = state.lang === "fr" ? "en" : "fr"; localSet("lang", state.lang); applyLang(); });
document.addEventListener("keydown", (e) => {
  if (!state.basin || e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") shift(-1);
  if (e.key === "ArrowRight") shift(1);
});

(async function init() {
  applyLang();
  try {
    const res = await api("/v1/basins");
    state.basins = res.basins;
    renderList();
    if (!location.hash.slice(1)) fitAfrica();
    const [id, d, h, layers] = location.hash.slice(1).split("/");
    applyHashView(h, layers);
    if (id && state.basins.some((b) => b.id === id)) openBasin(id, d);
  } catch (e) { toast(`${t("err")}: ${e.message}`, 6000); }
})();

/* a pasted or edited link on an open page: follow it */
window.addEventListener("hashchange", () => {
  const [id, d, h, layers] = location.hash.slice(1).split("/");
  const b = state.basin;
  if (b && id === b.id && d === state.date && +h === state.horizon) return; // our own syncHash
  applyHashView(h, layers);
  if (b && id === b.id) {
    if (d && d !== state.date) setDate(d);
    else { drawLayers(); renderStats(); renderModel(); }
  } else if (id && state.basins.some((x) => x.id === id)) openBasin(id, d);
  else if (!id && b) closeBasin();
});
