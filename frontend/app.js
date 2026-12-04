// LiverGuard frontend: talks only to the API (/api/...). No model logic lives here.
// Server text is always inserted with textContent (never parsed as HTML).
"use strict";

const API = "/api";
const FIELDS = ["albumin", "alp", "alt", "ast", "bilirubin"];

// Frontend-only presentation data. Ranges are in the canonical unit and are replaced by /api/models when it loads.
//   technical_range: the API rejects values outside it     training_range: the model warns (extrapolation)
//   reference_range: a typical adult lab interval, shown for orientation only (never used by the model)
const FALLBACK_INPUTS = {
  albumin:   { label: "Albumin", canonical_unit: "g/L", unit_factors: { "g/L": 1, "g/dL": 10 },
               technical_range: [5, 80], training_range: null, reference_range: [35, 50] },
  alp:       { label: "ALP", canonical_unit: "U/L", unit_factors: { "U/L": 1, "IU/L": 1, "ukat/L": 60 },
               technical_range: [5, 1500], training_range: null, reference_range: [40, 130] },
  alt:       { label: "ALT (SGPT)", canonical_unit: "U/L", unit_factors: { "U/L": 1, "IU/L": 1, "ukat/L": 60 },
               technical_range: [0.5, 2000], training_range: null, reference_range: [7, 56] },
  ast:       { label: "AST (SGOT)", canonical_unit: "U/L", unit_factors: { "U/L": 1, "IU/L": 1, "ukat/L": 60 },
               technical_range: [1, 2000], training_range: null, reference_range: [10, 40] },
  bilirubin: { label: "Bilirubin (total)", canonical_unit: "umol/L", unit_factors: { "umol/L": 1, "mg/dL": 17.1 },
               technical_range: [0, 600], training_range: null, reference_range: [3, 21] },
};
const MARKER_INFO = {
  albumin:   { name: "Albumin", abbr: "ALB", log: false, uln: false,
               desc: "Main blood protein made by the liver." },
  alp:       { name: "Alkaline phosphatase", abbr: "ALP", log: true, uln: true,
               desc: "Enzyme from bile ducts and bone." },
  alt:       { name: "Alanine aminotransferase", abbr: "ALT", log: true, uln: true,
               desc: "Enzyme concentrated in liver cells (SGPT)." },
  ast:       { name: "Aspartate aminotransferase", abbr: "AST", log: true, uln: true,
               desc: "Enzyme in liver and muscle cells (SGOT)." },
  bilirubin: { name: "Total bilirubin", abbr: "BIL", log: true, uln: true,
               desc: "Breakdown product of haemoglobin cleared by the liver." },
};
const PRESETS = {
  typical: { albumin: [42, "g/L"], alp: [66, "U/L"], alt: [23, "U/L"], ast: [25, "U/L"], bilirubin: [7, "umol/L"] },
  raised:  { albumin: [36, "g/L"], alp: [118, "U/L"], alt: [142, "U/L"], ast: [128, "U/L"], bilirubin: [19, "umol/L"] },
  us:      { albumin: [4.2, "g/dL"], alp: [66, "U/L"], alt: [23, "U/L"], ast: [25, "U/L"], bilirubin: [0.4, "mg/dL"] },
};
const STATUS_TEXT = {
  ok: ["Valid output", "ok"], rejected_input: ["Input rejected", "bad"], unavailable: ["Model unavailable", "neutral"],
  error: ["Model error", "bad"], not_provided: ["Not provided", "neutral"],
};
const CONSISTENCY = {
  consistent: { title: "Both models rank the same class first", tone: "ok", link: "=" },
  disagreement: { title: "The models disagree", tone: "warn", link: "≠" },
  not_directly_comparable: { title: "Not directly comparable", tone: "info", link: "≈" },
  single_modality: { title: "Only one valid result", tone: "info", link: "·" },
  no_valid_prediction: { title: "No valid result", tone: "bad", link: "×" },
};
const ICONS = {
  ok: "M6 12.5 10 16.5 18 8",
  warn: "M12 4 2.8 19.5h18.4L12 4ZM12 10v4.2M12 16.9v.1",
  info: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18ZM12 11v5.5M12 7.6v.1",
  bad: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18ZM9 9l6 6M15 9l-6 6",
  blood: "M12 3c4 5.6 6.5 9.2 6.5 12a6.5 6.5 0 0 1-13 0C5.5 12.2 8 8.6 12 3Z",
  scan: "M12 4 3.5 18.5a10 10 0 0 0 17 0L12 4ZM7.5 15a6 6 0 0 1 9 0",
  empty: "M4 12h16M12 4v16",
};

let config = { blood_inputs: FALLBACK_INPUTS, blood_max_missing: 1, upload: { max_bytes: 10 * 1024 * 1024 } };
let health = null;
let usAvailable = null;
let lastResult = null;
let lastRequestBlood = null;

// ---- DOM helpers --------------------------------------------------------------------------------------------------
function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style" && typeof v === "object") Object.assign(n.style, v);
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false)
    n.append(c instanceof Node ? c : String(c));
  return n;
}
const SVGNS = "http://www.w3.org/2000/svg";
function icon(pathD, viewBox = "0 0 24 24") {
  const s = document.createElementNS(SVGNS, "svg");
  s.setAttribute("viewBox", viewBox); s.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(SVGNS, "path"); p.setAttribute("d", pathD); s.append(p);
  return s;
}
const $ = (id) => document.getElementById(id);
// replaceChildren that skips null/false, so optional parts can be passed inline.
function fill(node, ...kids) { node.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false)); }
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

function fmt(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  const d = a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3;
  return String(Number(v.toFixed(d)));
}
function fmtBytes(b) { return b >= 1048576 ? `${Number((b / 1048576).toFixed(1))} MB` : `${Math.max(1, Math.round(b / 1024))} KB`; }

function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => { t.hidden = true; }, 2200);
}

// ---- startup ------------------------------------------------------------------------------------------------------
async function init() {
  buildBloodFields();
  setupImage();
  setupChrome();
  updateReadiness();
  try {
    const [h, models] = await Promise.all([getJSON(`${API}/health`), getJSON(`${API}/models`)]);
    health = h;
    config = { ...models, blood_inputs: mergeInputs(models.blood_inputs) };
    $("disclaimer-text").textContent = models.disclaimer.replace(/^.*?not a medical device\.\s*/i, "");
    $("print-disclaimer").textContent = models.disclaimer;
    $("max-missing").textContent = models.blood_max_missing;
    if (models.upload) {
      $("max-size").textContent = fmtBytes(models.upload.max_bytes);
      $("fmt-list").textContent = listJoin(models.upload.formats);
    }
    $("api-version").textContent = `API v${h.version}`;
    usAvailable = !!h.models.ultrasound?.available;
    renderModelStatus(h);
    renderUsNotice(h.models.ultrasound);
    buildBloodFields();
    renderModelCards(models, h);
  } catch (e) {
    fill($("model-status"), el("span", { class: "pill no" }, el("span", { class: "pill-dot" }),
      el("span", { class: "pl" }, "API offline")));
    fill($("model-cards"), el("div", { class: "callout error" },
      el("strong", {}, "Could not reach the LiverGuard API."),
      "Start the backend (see HOW_TO_RUN.md) and reload this page."));
  }
  updateReadiness();
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
function mergeInputs(server) {
  const out = {};
  for (const f of FIELDS) out[f] = { ...FALLBACK_INPUTS[f], ...(server?.[f] || {}) };
  return out;
}
function listJoin(a) { return a.length > 1 ? `${a.slice(0, -1).join(", ")} or ${a[a.length - 1]}` : a.join(""); }

function renderModelStatus(h) {
  fill($("model-status"), ...Object.entries(h.models).map(([m, s]) =>
    el("span", { class: `pill ${s.available ? "ok" : "no"}`, title: s.reason || s.model_version || "" },
      el("span", { class: "pill-dot" }),
      el("span", { class: "pn" }, m[0].toUpperCase() + m.slice(1)),
      el("span", { class: "pl" }, s.available ? " ready" : " offline"))));
}
function renderUsNotice(s) {
  const box = $("us-notice");
  if (!s || s.available) { box.hidden = true; return; }
  fill(box, icon(ICONS.info), el("span", {},
    el("strong", {}, "Ultrasound model not loaded on this server. "),
    "An uploaded image will be reported as unavailable; the blood model still runs."));
  box.hidden = false;
}

// ---- blood fields -------------------------------------------------------------------------------------------------
function unitOf(f) { return $(`u-${f}`)?.value || config.blood_inputs[f].canonical_unit; }
function factorOf(f, unit = unitOf(f)) { return config.blood_inputs[f].unit_factors?.[unit] ?? 1; }

function buildBloodFields() {
  const box = $("blood-fields");
  const old = Object.fromEntries(FIELDS.map((f) => [f, { v: $(`v-${f}`)?.value ?? "", u: $(`u-${f}`)?.value }]));
  fill(box, ...FIELDS.map((f) => {
    const spec = config.blood_inputs[f], info = MARKER_INFO[f];
    const units = Object.keys(spec.unit_factors || { [spec.canonical_unit]: 1 });
    const unit = units.includes(old[f].u) ? old[f].u : spec.canonical_unit;
    const input = el("input", { id: `v-${f}`, type: "number", step: "any", inputmode: "decimal", autocomplete: "off",
      value: old[f].v, placeholder: "Not measured", "aria-describedby": `s-${f}` });
    input.addEventListener("input", () => { refreshField(f); updateReadiness(); });
    const sel = el("select", { id: `u-${f}`, "aria-label": `${spec.label} unit` },
      units.map((u) => el("option", { value: u, selected: u === unit }, u)));
    sel.addEventListener("change", () => { refreshField(f); updateReadiness(); });

    return el("div", { class: "marker", id: `m-${f}`, "data-state": "empty" },
      el("div", { class: "m-label" },
        el("label", { class: "m-name", for: `v-${f}` }, info.name, el("span", { class: "m-abbr" }, info.abbr)),
        el("span", { class: "m-desc" }, info.desc)),
      el("div", { class: "m-body" },
        el("div", { class: "m-input-row" },
          el("div", { class: "num-wrap" }, input, el("span", { class: "conv", id: `c-${f}`, hidden: true })),
          el("div", { class: "unit-select" }, sel)),
        el("div", { class: "gauge", "aria-hidden": "true" },
          el("div", { class: "g-track" },
            el("span", { class: "g-band g-train", id: `gt-${f}` }),
            el("span", { class: "g-band g-ref", id: `gr-${f}` }),
            el("span", { class: "g-marker", id: `gm-${f}` })),
          el("div", { class: "g-ticks", id: `gk-${f}` })),
        el("div", { class: "m-status", id: `s-${f}` })));
  }));
  FIELDS.forEach(refreshField);
}

// Position on the gauge (0-100 %), in canonical units. Enzymes and bilirubin span orders of magnitude: log scale.
function gaugePos(f, c) {
  const [lo, hi] = config.blood_inputs[f].technical_range;
  const t = MARKER_INFO[f].log ? (x) => Math.log10(Math.max(0, x) + 1) : (x) => x;
  return clamp((t(c) - t(lo)) / (t(hi) - t(lo)), 0, 1) * 100;
}

// Classify one field against the thresholds. Returns {state, value (canonical), tags, notes, suggestion}.
function evaluate(f) {
  const spec = config.blood_inputs[f], info = MARKER_INFO[f];
  const raw = $(`v-${f}`).value.trim();
  const unit = unitOf(f), factor = factorOf(f, unit), cu = spec.canonical_unit;
  const inUnit = (c) => c / factor;
  if (raw === "") {
    // A partially typed number ("4.", "-") reports as empty with badInput; treat it as invalid, not missing.
    if ($(`v-${f}`).validity.badInput) return { state: "error", tags: [["Not a number", "bad"]], notes: [] };
    return { state: "empty", tags: [["Not measured", "neutral"]], notes: [] };
  }
  const v = Number(raw);
  if (!Number.isFinite(v)) return { state: "error", tags: [["Not a number", "bad"]], notes: [] };
  if (v < 0) return { state: "error", tags: [["Negative value", "bad"]], notes: [["Enter a value of 0 or more.", "bad"]] };
  const c = v * factor;
  const [lo, hi] = spec.technical_range;
  const out = { value: c, tags: [], notes: [] };

  if (c < lo || c > hi) {
    out.state = "error";
    out.tags.push([c < lo ? "Below accepted range" : "Above accepted range", "bad"]);
    out.notes.push([`Accepted: ${fmt(inUnit(lo))}–${fmt(inUnit(hi))} ${unit}. The model would reject this value.`, "bad"]);
    out.suggestion = suggestUnit(f, v, unit, true);
    return out;
  }
  const [rlo, rhi] = spec.reference_range || [null, null];
  if (rlo !== null && c < rlo) { out.state = "flag"; out.tags.push(["Below typical range", "warn"]); }
  else if (rhi !== null && c > rhi) {
    out.state = "flag";
    const x = c / rhi;
    out.tags.push([info.uln && x >= 1.5 ? `${x.toFixed(1)}× upper limit` : "Above typical range", "warn"]);
  } else { out.state = "normal"; out.tags.push(["Within typical range", "ok"]); }

  const tr = spec.training_range;
  if (tr && (c < tr[0] || c > tr[1])) {
    if (out.state === "normal") out.state = "train";
    out.tags.push(["Outside training data", "info"]);
    out.notes.push([`Training saw ${fmt(inUnit(tr[0]))}–${fmt(inUnit(tr[1]))} ${unit}; the model will extrapolate.`, "warn"]);
    out.suggestion = suggestUnit(f, v, unit, false);
  }
  if (factor !== 1) out.converted = `= ${fmt(c)} ${cu}`;
  return out;
}

// If a value only makes sense in another unit (e.g. albumin 4.2 entered as g/L), offer to switch.
function suggestUnit(f, v, unit, rejected) {
  const spec = config.blood_inputs[f];
  const [lo, hi] = spec.technical_range;
  const target = spec.reference_range || spec.training_range;
  if (!target) return null;
  // A wider plausibility window than the reference range, so a mildly abnormal value still gets a suggestion.
  const near = (c) => c >= target[0] / 3 && c <= target[1] * 4;
  if (!rejected && near(v * factorOf(f, unit))) return null;
  for (const [u, k] of Object.entries(spec.unit_factors || {})) {
    if (u === unit || k === factorOf(f, unit)) continue;
    const c = v * k;
    if (c >= lo && c <= hi && near(c)) return u;
  }
  return null;
}

function refreshField(f) {
  const r = evaluate(f), spec = config.blood_inputs[f];
  const unit = unitOf(f), factor = factorOf(f, unit);
  const m = $(`m-${f}`), input = $(`v-${f}`);
  m.dataset.state = r.state;
  if (r.state === "error") input.setAttribute("aria-invalid", "true"); else input.removeAttribute("aria-invalid");
  input.min = String(spec.technical_range[0] / factor);
  input.max = String(spec.technical_range[1] / factor);

  // gauge bands + marker
  const band = (id, range) => {
    const b = $(id);
    if (!range) { b.style.width = "0"; return; }
    const a = gaugePos(f, range[0]), z = gaugePos(f, range[1]);
    b.style.left = `${a}%`; b.style.width = `${Math.max(1, z - a)}%`;
  };
  band(`gt-${f}`, spec.training_range);
  band(`gr-${f}`, spec.reference_range);
  const mk = $(`gm-${f}`);
  if (r.value !== undefined) { mk.style.left = `${gaugePos(f, r.value)}%`; mk.classList.add("show"); }
  else mk.classList.remove("show");

  const [lo, hi] = spec.technical_range;
  const ticks = [[gaugePos(f, lo), fmt(lo / factor), "edge-l"], [gaugePos(f, hi), `${fmt(hi / factor)} ${unit}`, "edge-r"]];
  if (spec.reference_range) {
    ticks.push([gaugePos(f, spec.reference_range[0]), fmt(spec.reference_range[0] / factor), "ref"]);
    ticks.push([gaugePos(f, spec.reference_range[1]), fmt(spec.reference_range[1] / factor), "ref"]);
  }
  fill($(`gk-${f}`), ...ticks.map(([p, t, cls]) => el("span", { class: cls, style: { left: `${p}%` } }, t)));

  const conv = $(`c-${f}`);
  conv.hidden = !r.converted; conv.textContent = r.converted || "";

  const status = $(`s-${f}`);
  fill(status, 
    ...r.tags.map(([t, cls]) => el("span", { class: `tag ${cls}` }, t)),
    ...r.notes.map(([t, cls]) => el("span", { class: `m-note ${cls}` }, t)),
    r.suggestion ? el("button", { type: "button", class: "suggest", onclick: () => {
      $(`u-${f}`).value = r.suggestion; refreshField(f); updateReadiness(); input.focus();
    } }, `Did you mean ${input.value} ${r.suggestion}?`) : null);
}

function setServerFieldError(f, msg) {
  const m = $(`m-${f}`); if (!m) return;
  m.dataset.state = "error";
  $(`v-${f}`).setAttribute("aria-invalid", "true");
  fill($(`s-${f}`), el("span", { class: "tag bad" }, "Rejected by API"), el("span", { class: "m-note bad" }, msg));
}

function bloodSummary() {
  const states = FIELDS.map((f) => evaluate(f).state);
  const filled = states.filter((s) => s !== "empty").length;
  const errors = states.filter((s) => s === "error").length;
  const missing = FIELDS.length - filled;
  return { states, filled, errors, missing, tooMany: filled > 0 && missing > config.blood_max_missing };
}

function collectBlood() {
  const s = bloodSummary();
  if (s.filled === 0) return { body: null };
  if (s.errors) return { error: "Fix the highlighted blood values before running the analysis." };
  if (s.tooMany) return { error: `${s.missing} blood values are empty; at most ${config.blood_max_missing} may be missing. ` +
    "Fill them in, or clear all blood values to analyse the image only." };
  const body = {};
  for (const f of FIELDS) {
    const raw = $(`v-${f}`).value.trim();
    body[f] = raw === "" ? { value: null } : { value: Number(raw), unit: unitOf(f) };
  }
  return { body };
}

function updateReadiness() {
  const s = bloodSummary();
  fill($("cdots"), ...s.states.map((st) =>
    el("i", { class: st === "error" ? "err" : st !== "empty" ? "on" : null })));
  const okCount = s.filled - s.errors;
  $("ctext").textContent = `${okCount} of ${FIELDS.length}`;
  $("completeness").classList.toggle("done", okCount === FIELDS.length);

  const file = $("file").files[0];
  const imgOk = !!file && !imageError;
  const bloodOk = s.filled > 0 && !s.errors && !s.tooMany;
  const bloodBad = s.filled > 0 && (s.errors || s.tooMany);
  const rb = $("ready-blood"), ri = $("ready-image"), hint = $("ready-hint");
  rb.className = `ready-item ${bloodOk ? "on" : bloodBad ? "err" : ""}`;
  ri.className = `ready-item ${imgOk ? "on" : imageError ? "err" : ""}`;
  let msg = "", bad = false;
  if (s.errors) { msg = `Fix ${s.errors} blood value${s.errors > 1 ? "s" : ""}.`; bad = true; }
  else if (s.tooMany) { msg = `Enter at least ${FIELDS.length - config.blood_max_missing} blood values, or clear them.`; bad = true; }
  else if (imageError) { msg = imageError; bad = true; }
  else if (!bloodOk && !imgOk) msg = "Add at least one input to begin.";
  else if (bloodOk && imgOk) msg = "Ready: both models will run.";
  else msg = bloodOk ? "Ready: blood model only." : "Ready: ultrasound model only.";
  hint.textContent = msg; hint.classList.toggle("bad", bad);
  $("submit").disabled = bad || (!bloodOk && !imgOk) || $("submit").classList.contains("loading");
}

// ---- image input --------------------------------------------------------------------------------------------------
let imageError = null;
let previewUrl = null;
function setupImage() {
  const fileInput = $("file"), drop = $("drop");
  fileInput.addEventListener("change", () => setPreview(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) {
      const dt = new DataTransfer(); dt.items.add(e.dataTransfer.files[0]);
      fileInput.files = dt.files; setPreview(fileInput.files[0]);
    }
  });
  $("clear-image").addEventListener("click", clearImage);
}
function clearImage() { $("file").value = ""; setPreview(null); }

function setPreview(file) {
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  imageError = null;
  const err = $("file-error");
  err.hidden = true;
  if (!file) {
    $("drop-empty").hidden = false; $("drop-filled").hidden = true; $("clear-image").disabled = true;
    updateReadiness(); return;
  }
  const okType = /^image\/(png|jpe?g|bmp|x-ms-bmp)$/i.test(file.type) || /\.(png|jpe?g|bmp)$/i.test(file.name);
  const max = config.upload?.max_bytes || 10 * 1024 * 1024;
  if (!okType) imageError = "That file type is not supported. Use PNG, JPEG or BMP.";
  else if (file.size > max) imageError = `The image is ${fmtBytes(file.size)}; the limit is ${fmtBytes(max)}.`;
  $("clear-image").disabled = false;
  if (imageError) {
    err.textContent = imageError; err.hidden = false;
    $("drop-empty").hidden = false; $("drop-filled").hidden = true;
    $("drop").classList.add("shake"); setTimeout(() => $("drop").classList.remove("shake"), 400);
    updateReadiness(); return;
  }
  previewUrl = URL.createObjectURL(file);
  const img = $("preview");
  img.onload = () => {
    $("file-sub").textContent = `${img.naturalWidth}×${img.naturalHeight} · ${fmtBytes(file.size)} · ` +
      (file.type.split("/")[1] || "image").toUpperCase();
    // A 224x224 file is almost certainly a dataset image: preselect the matching mode.
    if (img.naturalWidth === 224 && img.naturalHeight === 224)
      document.querySelector('input[name="input-kind"][value="preprocessed_224"]').checked = true;
  };
  img.src = previewUrl;
  $("file-name").textContent = file.name;
  $("file-sub").textContent = fmtBytes(file.size);
  $("drop-empty").hidden = true; $("drop-filled").hidden = false;
  updateReadiness();
}

// ---- submit -------------------------------------------------------------------------------------------------------
function showFormError(msg, details) {
  const box = $("form-error");
  if (!msg) { box.hidden = true; fill(box, ); return; }
  fill(box, el("strong", {}, msg),
    details && details.length ? el("ul", {}, details.map((d) => el("li", {}, d.message || String(d)))) : null);
  box.hidden = false;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function submit() {
  showFormError(null);
  const blood = collectBlood();
  if (blood.error) { showFormError(blood.error); return; }
  const file = imageError ? null : $("file").files[0];
  if (!blood.body && !file) { showFormError("Provide blood values, an ultrasound image, or both."); return; }

  const fd = new FormData();
  if (blood.body) fd.append("blood", JSON.stringify(blood.body));
  if (file) { fd.append("file", file); fd.append("input_kind", document.querySelector('input[name="input-kind"]:checked').value); }
  lastRequestBlood = blood.body;

  const btn = $("submit");
  btn.classList.add("loading"); btn.disabled = true; btn.querySelector(".btn-label").textContent = "Analysing…";
  const steps = showProgress(!!blood.body, !!file);
  try {
    const started = performance.now();
    const req = fetch(`${API}/predict/combined`, { method: "POST", body: fd });
    await sleep(260); steps(1);
    const r = await req;
    const data = await r.json().catch(() => null);
    const left = 700 - (performance.now() - started);
    if (left > 0) await sleep(left);
    steps(2); await sleep(220);
    if (!r.ok) {
      const err = data && data.error;
      $("res-progress").hidden = true;
      if (!lastResult) $("results").hidden = true;
      (err?.details || []).forEach((d) => d.field && FIELDS.includes(d.field) && setServerFieldError(d.field, d.message));
      showFormError(err ? err.message : `Request failed (HTTP ${r.status}).`, err && err.details);
      return;
    }
    steps(3);
    renderResults(data);
  } catch (err) {
    $("res-progress").hidden = true;
    if (!lastResult) $("results").hidden = true;
    showFormError("Could not reach the LiverGuard API. Is the backend running?");
  } finally {
    btn.classList.remove("loading"); btn.querySelector(".btn-label").textContent = "Run analysis";
    updateReadiness();
  }
}

function showProgress(hasBlood, hasImage) {
  const labels = ["Validating inputs", `Running ${hasBlood && hasImage ? "both models" : hasBlood ? "blood model" : "ultrasound model"}`,
    "Consistency check"];
  const items = labels.map((t) => el("div", { class: "pstep" }, el("i"), el("span", {}, t)));
  const box = $("res-progress");
  fill(box, ...items); box.hidden = false;
  $("res-consistency").hidden = true; document.querySelector(".res-grid").hidden = true;
  $("results").hidden = false;
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  const set = (n) => items.forEach((it, i) => { it.className = `pstep ${i < n ? "done" : i === n ? "active" : ""}`; });
  set(0);
  return set;
}

// ---- results ------------------------------------------------------------------------------------------------------
function renderResults(d) {
  lastResult = d;
  $("res-progress").hidden = true;
  $("res-consistency").hidden = false; document.querySelector(".res-grid").hidden = false;
  const now = new Date();
  $("results-time").textContent = `Generated ${now.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}` +
    (health ? ` · API v${health.version}` : "");
  renderConsistency($("res-consistency"), d.consistency);
  renderModel($("res-blood"), "Blood model", ICONS.blood, d.blood);
  renderModel($("res-ultrasound"), "Ultrasound model", ICONS.scan, d.ultrasound);
  if (d.blood.status === "rejected_input")
    (d.blood.errors || []).forEach((e) => e.field && FIELDS.includes(e.field) && setServerFieldError(e.field, e.message));
  requestAnimationFrame(() => requestAnimationFrame(() =>
    document.querySelectorAll("#results .bar span[data-w]").forEach((s) => { s.style.width = s.dataset.w; })));
}

function callout(title, list, cls) {
  if (!list || !list.length) return null;
  return el("div", { class: `callout ${cls}` }, el("strong", {}, title),
    el("ul", {}, list.map((w) => el("li", {}, typeof w === "string" ? w : w.message))));
}
function disclosure(title, count, ...body) {
  return el("details", { class: "disc" },
    el("summary", {}, el("span", {}, title), count !== null && count !== undefined ? el("span", { class: "count" }, count) : null),
    el("div", { class: "disc-body" }, ...body));
}

function renderConsistency(card, c) {
  const meta = CONSISTENCY[c.status] || { title: c.status, tone: "info", link: "·" };
  card.dataset.tone = meta.tone;
  const top = c.top_classes || {};
  const side = (label, v) => el("div", { class: "v-side" }, el("small", {}, label),
    el("b", { class: v ? null : "none" }, v || "No valid result"));
  fill(card, 
    el("div", { class: "v-top" },
      el("div", { class: "v-icon" }, icon(ICONS[meta.tone] || ICONS.info)),
      el("div", {},
        el("div", { class: "v-kicker" }, "Consistency check", el("span", { class: "mono" }, `${c.method} v${c.method_version}`)),
        el("h3", { class: "v-title" }, meta.title),
        el("p", { class: "v-summary" }, c.summary))),
    el("div", { class: "v-compare" }, side("Blood · top class", top.blood), el("span", { class: "v-link" }, meta.link),
      side("Ultrasound · top class", top.ultrasound)),
    callout("Flags", c.flags, "warn"),
    el("p", { class: "v-note" }, "Only the top-ranked class of each model is compared. The models are never combined " +
      "into a single diagnosis, because no data exist in which both tests come from the same patient."),
    c.limitations?.length ? disclosure("Why this check cannot validate a diagnosis", c.limitations.length,
      el("ul", {}, c.limitations.map((l) => el("li", {}, l)))) : null);
}

function renderModel(card, title, iconPath, p) {
  const [statusText, statusCls] = STATUS_TEXT[p.status] || [p.status, "neutral"];
  const ok = p.status === "ok";
  const parts = [el("div", { class: "rc-head" },
    el("div", { class: "rc-icon" }, icon(iconPath)),
    el("div", {}, el("h3", {}, title), p.model_version ? el("span", { class: "mono" }, p.model_version) : null),
    el("span", { class: `tag ${statusCls}` }, statusText))];

  if (ok) {
    const entries = Object.entries(p.class_scores).sort((a, b) => b[1] - a[1]);
    parts.push(
      el("div", { class: "top-class" },
        el("small", {}, "Highest-scoring class · not a diagnosis"),
        el("div", { class: "tc-name" }, p.predicted_class),
        el("div", { class: "tc-sub" }, `Ranked first of ${entries.length} classes`)),
      el("div", {},
        el("p", { class: "sub-h" }, "Raw class scores"),
        el("div", { class: "bars", role: "list" }, entries.map(([c, s], i) =>
          el("div", { class: `bar-row ${i === 0 ? "top" : ""}`, role: "listitem", "aria-label": `${c}: ${s.toFixed(2)}` },
            el("span", { class: "bl" }, c),
            el("span", { class: "bar", "aria-hidden": "true" }, el("span", { "data-w": `${(s * 100).toFixed(1)}%` })),
            el("span", { class: "num" }, s.toFixed(2))))),
        el("p", { class: "score-note" },
          `${cap((p.score_type || "raw model score").replaceAll("_", " "))}. Not calibrated probabilities. ` +
          (p.metadata?.score_note || ""))),
      el("div", { class: "margin-meter", title: "Top score minus second score. A ranking gap, not a confidence." },
        el("span", {}, "Gap to 2nd"),
        el("span", { class: "bar" }, el("span", { "data-w": `${(p.top_margin * 100).toFixed(1)}%` })),
        el("b", {}, p.top_margin.toFixed(2))));
    if (p.modality === "blood") parts.push(usedValues(p.metadata));
  } else if (p.status === "not_provided") {
    parts.push(el("div", { class: "empty-state" }, icon(ICONS.empty),
      p.modality === "blood" ? "No blood values were entered." : "No ultrasound image was uploaded."));
  }

  parts.push(callout("Errors", p.errors, "error"), callout("Warnings", p.warnings, "warn"));
  if (ok && p.metadata?.evaluation_summary) parts.push(evalBlock(p.metadata.evaluation_summary));
  if (p.limitations?.length)
    parts.push(disclosure("Known limitations", p.limitations.length, el("ul", {}, p.limitations.map((l) => el("li", {}, l)))));
  fill(card, ...parts.filter(Boolean));
}

function usedValues(meta) {
  const conv = meta?.unit_conversions || {}, imp = meta?.imputed_values || {}, units = meta?.canonical_units || {};
  const tiles = FIELDS.map((f) => {
    let v = null, note = "entered";
    if (f in imp) { v = imp[f]; note = "imputed median"; }
    else if (conv[f]) { v = conv[f].converted_value; note = `from ${fmt(conv[f].original_value)} ${conv[f].from_unit}`; }
    else if (lastRequestBlood?.[f]?.value !== null && lastRequestBlood?.[f]?.value !== undefined) v = lastRequestBlood[f].value;
    return el("div", { class: `uv ${f in imp ? "imputed" : ""}` },
      el("small", {}, MARKER_INFO[f].abbr),
      el("b", {}, fmt(v)), " ", el("span", {}, units[f] || ""),
      el("div", {}, el("span", {}, note)));
  });
  return el("div", {}, el("p", { class: "sub-h" }, "Values the model received (training units)"),
    el("div", { class: "used-values" }, tiles));
}

function evalBlock(ev) {
  const body = [el("p", { class: "muted-s" }, "Computed when the model was trained. Read together with the limitations.")];
  const ba = ev.balanced_accuracy, ci = ev.balanced_accuracy_95ci;
  if (typeof ba === "number") {
    const ciEl = Array.isArray(ci) ? el("div", { class: "ci" },
      el("div", { class: "ml" }, `95% CI ${ci[0]}–${ci[1]}`),
      el("div", { class: "ci-track" },
        el("span", { class: "ci-range", style: { left: `${ci[0] * 100}%`, width: `${(ci[1] - ci[0]) * 100}%` } }),
        el("span", { class: "ci-point", style: { left: `${ba * 100}%` } })),
      el("div", { class: "ci-scale" }, el("span", {}, "0"), el("span", {}, "0.5"), el("span", {}, "1"))) : null;
    body.push(el("div", { class: "metric-hero" },
      el("div", {}, el("div", { class: "mv" }, ba.toFixed(2)), el("div", { class: "ml" }, "Balanced accuracy (test)")), ciEl));
  }
  if (ev.recall && typeof ev.recall === "object") {
    const classes = Object.keys(ev.recall);
    body.push(el("table", { class: "eval-table" },
      el("thead", {}, el("tr", {}, el("th", {}, "Class"), el("th", {}, "Recall"), ev.precision ? el("th", {}, "Precision") : null)),
      el("tbody", {}, classes.map((c) => el("tr", {}, el("td", {}, c), el("td", {}, String(ev.recall[c])),
        ev.precision ? el("td", {}, ev.precision[c] !== undefined ? String(ev.precision[c]) : "–") : null)))));
  }
  const skip = new Set(["balanced_accuracy", "balanced_accuracy_95ci", "recall", "precision"]);
  const rows = [];
  const flat = (obj, prefix = "") => {
    for (const [k, v] of Object.entries(obj)) {
      if (!prefix && skip.has(k)) continue;
      if (v && typeof v === "object" && !Array.isArray(v)) flat(v, `${prefix}${k} › `);
      else rows.push([`${prefix}${k}`.replaceAll("_", " "), Array.isArray(v) ? v.join(" – ") : String(v)]);
    }
  };
  flat(ev);
  if (rows.length) body.push(el("dl", { class: "kv" }, rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])));
  return disclosure("Saved evaluation results", null, ...body);
}

// ---- model cards --------------------------------------------------------------------------------------------------
function renderModelCards(models, h) {
  const cards = ["blood", "ultrasound"].map((m) => {
    const d = models.models[m] || {}, s = h.models[m] || {};
    const ev = d.evaluation_summary || {};
    const tc = d.training_data?.train_counts;
    const stats = [];
    if (typeof ev.balanced_accuracy === "number") stats.push(["Balanced acc.", ev.balanced_accuracy.toFixed(2)]);
    if (tc && typeof tc === "object") stats.push(["Training rows", Object.values(tc).reduce((a, b) => a + b, 0)]);
    if (d.supported_classes?.length) stats.push(["Classes", d.supported_classes.length]);
    return el("article", { class: "mc reveal in" },
      el("div", { class: "mc-head" },
        el("div", { class: "rc-icon" }, icon(m === "blood" ? ICONS.blood : ICONS.scan)),
        el("h3", {}, `${m} model`),
        el("span", { class: `tag ${s.available ? "ok" : "neutral"}` }, s.available ? "Loaded" : "Not loaded")),
      d.description ? el("p", {}, d.description) : null,
      !s.available ? el("div", { class: "callout info" }, el("strong", {}, "Not available on this server"),
        d.unavailable_reason || s.reason || "No artifact found.") : null,
      d.supported_classes?.length ? el("div", { class: "classes" },
        d.supported_classes.map((c) => el("span", { class: "tag neutral" }, c))) : null,
      stats.length ? el("div", { class: "mc-stats" }, stats.map(([k, v]) =>
        el("div", { class: "mc-stat" }, el("small", {}, k), el("b", {}, String(v))))) : null,
      d.intended_use ? el("p", { class: "muted-s" }, d.intended_use) : null,
      d.training_data?.source ? disclosure("Training data", null, el("p", {}, d.training_data.source)) : null,
      el("div", { class: "mc-version" }, d.model_version || s.model_version || "no version",
        d.created_utc ? ` · trained ${new Date(d.created_utc).toLocaleDateString(undefined, { dateStyle: "medium" })}` : ""));
  });
  fill($("model-cards"), ...cards);
}

// ---- page chrome: nav, theme, reveal, keyboard -------------------------------------------------------------------
function setupChrome() {
  $("form").addEventListener("submit", (e) => { e.preventDefault(); if (!$("submit").disabled) submit(); });
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$("submit").disabled) { e.preventDefault(); submit(); }
  });
  $("clear-blood").addEventListener("click", () => {
    FIELDS.forEach((f) => { $(`v-${f}`).value = ""; refreshField(f); }); showFormError(null); updateReadiness();
  });
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
    const p = PRESETS[b.dataset.preset];
    FIELDS.forEach((f, i) => {
      const [v, u] = p[f];
      if ([...$(`u-${f}`).options].some((o) => o.value === u)) $(`u-${f}`).value = u;
      $(`v-${f}`).value = v;
      setTimeout(() => refreshField(f), i * 60);
    });
    showFormError(null);
    setTimeout(updateReadiness, FIELDS.length * 60);
  }));
  $("new-analysis").addEventListener("click", () => {
    FIELDS.forEach((f) => { $(`v-${f}`).value = ""; refreshField(f); });
    clearImage(); showFormError(null);
    $("results").hidden = true; lastResult = null;
    $("analyse").scrollIntoView({ behavior: "smooth" });
  });
  $("copy-json").addEventListener("click", async () => {
    if (!lastResult) return;
    try { await navigator.clipboard.writeText(JSON.stringify(lastResult, null, 2)); toast("Report JSON copied"); }
    catch { toast("Copy failed: clipboard not available"); }
  });
  $("print-report").addEventListener("click", () => window.print());
  let opened = [];
  window.addEventListener("beforeprint", () => {
    opened = [...document.querySelectorAll("#results details:not([open])")];
    opened.forEach((d) => { d.open = true; });
  });
  window.addEventListener("afterprint", () => opened.forEach((d) => { d.open = false; }));

  // theme
  $("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("lg-theme", root.dataset.theme); } catch (e) { /* storage unavailable */ }
  });

  // nav border on scroll
  const nav = $("nav");
  const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 8);
  window.addEventListener("scroll", onScroll, { passive: true }); onScroll();

  // reveal on scroll
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((ents) => ents.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
    }), { rootMargin: "0px 0px -8% 0px" });
    document.querySelectorAll(".reveal").forEach((n) => io.observe(n));

    // scroll-spy
    const links = [...document.querySelectorAll(".nav-links a")];
    const spy = new IntersectionObserver((ents) => ents.forEach((e) => {
      if (e.isIntersecting) links.forEach((a) => a.classList.toggle("active", a.dataset.spy === e.target.id));
    }), { rootMargin: "-45% 0px -50% 0px" });
    ["analyse", "how", "models", "limits"].forEach((id) => spy.observe($(id)));
  } else {
    document.querySelectorAll(".reveal").forEach((n) => n.classList.add("in"));
  }
}

init();
