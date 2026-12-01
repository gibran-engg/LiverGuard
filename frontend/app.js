// LiverGuard frontend: talks only to the API (/api/...). No model logic lives here.
"use strict";

const API = "/api";
const FIELDS = ["albumin", "alp", "alt", "ast", "bilirubin"];
const STATUS_TEXT = {
  ok: "valid output", rejected_input: "input rejected", unavailable: "model unavailable",
  error: "model error", not_provided: "not provided",
};
const CONSISTENCY_TEXT = {
  consistent: "Same top class", disagreement: "Models disagree",
  not_directly_comparable: "Not directly comparable", single_modality: "Only one valid result",
  no_valid_prediction: "No valid result",
};
let config = { blood_inputs: {}, blood_max_missing: 1 };

// ---- tiny DOM helper (textContent only: server text is never parsed as HTML) -------------------------------------
function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else n.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) n.append(c instanceof Node ? c : String(c));
  return n;
}
const $ = (id) => document.getElementById(id);

// ---- startup -----------------------------------------------------------------------------------------------------
async function init() {
  buildBloodFields(null);
  try {
    const [health, models] = await Promise.all([getJSON(`${API}/health`), getJSON(`${API}/models`)]);
    config = models;
    $("disclaimer-text").textContent = models.disclaimer.replace(/^.*?not a medical device\.\s*/i, "");
    $("max-missing").textContent = models.blood_max_missing;
    buildBloodFields(models.blood_inputs);
    const box = $("model-status");
    box.replaceChildren(...Object.entries(health.models).map(([m, s]) =>
      el("span", { class: `pill ${s.available ? "ok" : "no"}`, title: s.reason || s.model_version || "" },
        `${m}: ${s.available ? "ready" : "unavailable"}`)));
  } catch (e) {
    $("model-status").replaceChildren(el("span", { class: "pill no" }, "API not reachable"));
  }
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

function buildBloodFields(inputs) {
  const fallback = { albumin: ["Albumin", ["g/L"]], alp: ["ALP", ["U/L"]], alt: ["ALT (SGPT)", ["U/L"]],
                     ast: ["AST (SGOT)", ["U/L"]], bilirubin: ["Bilirubin (total)", ["umol/L"]] };
  const box = $("blood-fields");
  const old = Object.fromEntries(FIELDS.map((f) => [f, $(`v-${f}`)?.value ?? ""]));
  box.replaceChildren(...FIELDS.map((f) => {
    const label = inputs ? inputs[f].label : fallback[f][0];
    const units = inputs ? inputs[f].units : fallback[f][1];
    const canonical = inputs ? inputs[f].canonical_unit : units[0];
    const sel = el("select", { id: `u-${f}`, "aria-label": `${label} unit` },
      units.map((u) => el("option", { value: u, selected: u === canonical ? "selected" : null },
        u === canonical ? `${u} (model unit)` : u)));
    return el("div", { class: "bf" },
      el("label", { for: `v-${f}` }, label),
      el("input", { id: `v-${f}`, type: "number", step: "any", min: "0", inputmode: "decimal", value: old[f],
                    placeholder: "not measured" }),
      sel,
      el("div", { class: "err", id: `e-${f}`, hidden: "hidden" }));
  }));
}

// ---- image input -------------------------------------------------------------------------------------------------
const fileInput = $("file");
function setPreview(file) {
  const img = $("preview");
  if (!file) { img.hidden = true; img.removeAttribute("src"); $("drop-text").textContent =
    "Choose an image or drop it here"; return; }
  img.src = URL.createObjectURL(file);
  img.hidden = false;
  $("drop-text").textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
}
fileInput.addEventListener("change", () => setPreview(fileInput.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault();
  drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault();
  drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) { fileInput.files = e.dataTransfer.files; setPreview(fileInput.files[0]); }
});
$("clear-image").addEventListener("click", () => { fileInput.value = ""; setPreview(null); });
$("clear-blood").addEventListener("click", () => FIELDS.forEach((f) => { $(`v-${f}`).value = ""; fieldError(f); }));

// ---- validation + submit -----------------------------------------------------------------------------------------
function fieldError(f, msg) {
  const e = $(`e-${f}`), i = $(`v-${f}`);
  if (!e) return;
  e.hidden = !msg; e.textContent = msg || "";
  if (msg) i.setAttribute("aria-invalid", "true"); else i.removeAttribute("aria-invalid");
}

function collectBlood() {
  const body = {}; let filled = 0; let ok = true;
  for (const f of FIELDS) {
    fieldError(f);
    const raw = $(`v-${f}`).value.trim();
    if (raw === "") { body[f] = { value: null }; continue; }
    const v = Number(raw);
    if (!Number.isFinite(v) || v < 0) { fieldError(f, "Enter a non-negative number."); ok = false; continue; }
    body[f] = { value: v, unit: $(`u-${f}`).value }; filled++;
  }
  if (!ok) return { error: "Fix the highlighted blood values." };
  if (filled === 0) return { body: null };
  const missing = FIELDS.length - filled;
  if (missing > config.blood_max_missing)
    return { error: `${missing} blood values are empty; at most ${config.blood_max_missing} may be missing. ` +
                    "Fill them in, or clear all blood values to analyse the image only." };
  return { body };
}

function showFormError(msg, details) {
  const box = $("form-error");
  if (!msg) { box.hidden = true; box.replaceChildren(); return; }
  box.replaceChildren(el("strong", {}, msg),
    details && details.length ? el("ul", {}, details.map((d) => el("li", {}, d.message || String(d)))) : null);
  box.hidden = false;
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  showFormError(null);
  const blood = collectBlood();
  if (blood.error) return showFormError(blood.error);
  const file = fileInput.files[0];
  if (!blood.body && !file) return showFormError("Provide blood values, an ultrasound image, or both.");

  const fd = new FormData();
  if (blood.body) fd.append("blood", JSON.stringify(blood.body));
  if (file) { fd.append("file", file); fd.append("input_kind", $("input-kind").value); }

  const btn = $("submit");
  btn.disabled = true; btn.textContent = "Analysing…";
  try {
    const r = await fetch(`${API}/predict/combined`, { method: "POST", body: fd });
    const data = await r.json().catch(() => null);
    if (!r.ok) {
      const err = data && data.error;
      return showFormError(err ? err.message : `Request failed (HTTP ${r.status}).`, err && err.details);
    }
    renderResults(data);
  } catch (err) {
    showFormError("Could not reach the LiverGuard API. Is the backend running?");
  } finally {
    btn.disabled = false; btn.textContent = "Analyse";
  }
});

// ---- results -----------------------------------------------------------------------------------------------------
function renderResults(d) {
  renderModel($("res-blood"), "Blood model", d.blood);
  renderModel($("res-ultrasound"), "Ultrasound model", d.ultrasound);
  renderConsistency($("res-consistency"), d.consistency);
  $("results").hidden = false;
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function issues(title, list, cls) {
  if (!list || !list.length) return null;
  return el("div", { class: `alert ${cls}` }, el("strong", {}, title),
    el("ul", {}, list.map((w) => el("li", {}, w.message))));
}

function evalSummary(ev) {
  if (!ev) return null;
  const rows = [];
  const flat = (obj, prefix = "") => {
    for (const [k, v] of Object.entries(obj)) {
      if (v && typeof v === "object" && !Array.isArray(v)) flat(v, `${prefix}${k} › `);
      else rows.push([`${prefix}${k}`, Array.isArray(v) ? v.join(" – ") : String(v)]);
    }
  };
  flat(ev);
  return el("details", {}, el("summary", {}, "Saved evaluation results"),
    el("p", { class: "meta" }, "Computed when the model was trained. Read them together with the limitations."),
    el("div", { class: "kv" }, rows.flatMap(([k, v]) => [el("span", { class: "meta" }, k), el("span", {}, v)])));
}

function renderModel(card, title, p) {
  const ok = p.status === "ok";
  const head = el("div", { class: "res-head" }, el("h2", {}, title),
    el("span", { class: `status ${ok ? "ok" : p.status === "not_provided" ? "neutral" : "bad"}` },
      STATUS_TEXT[p.status] || p.status));
  const parts = [head];
  if (ok) {
    const entries = Object.entries(p.class_scores).sort((a, b) => b[1] - a[1]);
    parts.push(
      el("div", { class: "top-class-label" }, "Highest-scoring class (not a diagnosis)"),
      el("div", { class: "top-class" }, p.predicted_class),
      el("div", { class: "bars", role: "list", "aria-label": "Raw class scores" },
        entries.map(([c, s], i) => el("div", { class: `bar-row ${i === 0 ? "top" : ""}`, role: "listitem" },
          el("span", {}, c),
          el("span", { class: "bar", "aria-hidden": "true" }, el("span", { style: `width:${(s * 100).toFixed(1)}%` })),
          el("span", { class: "num" }, s.toFixed(2))))),
      el("p", { class: "meta" },
        `Raw model scores (${p.score_type.replaceAll("_", " ")}). They are not calibrated probabilities. ` +
        `Gap between the top two: ${p.top_margin.toFixed(2)}.`),
      el("p", { class: "meta" }, `Possible classes: ${p.supported_classes.join(", ")}.`));
    if (p.metadata && p.metadata.score_note) parts.push(el("p", { class: "meta" }, p.metadata.score_note));
  } else if (p.status === "not_provided") {
    parts.push(el("p", { class: "hint" }, "No input was given for this model."));
  }
  parts.push(issues("Errors", p.errors, "error"), issues("Warnings", p.warnings, "warn"));
  if (p.limitations && p.limitations.length)
    parts.push(el("details", {}, el("summary", {}, `Known limitations (${p.limitations.length})`),
      el("ul", {}, p.limitations.map((l) => el("li", {}, l)))));
  if (ok) parts.push(evalSummary(p.metadata && p.metadata.evaluation_summary));
  if (p.model_version) parts.push(el("p", { class: "meta" }, `Model: ${p.model_version}`));
  card.replaceChildren(...parts.filter(Boolean));
}

function renderConsistency(card, c) {
  card.replaceChildren(...[
    el("div", { class: "res-head" }, el("h2", {}, "Consistency check"),
      el("span", { class: "status neutral" }, `${c.method} v${c.method_version}`)),
    el("div", { class: "cons-status" }, CONSISTENCY_TEXT[c.status] || c.status),
    el("p", {}, c.summary),
    el("p", { class: "meta" }, "This check compares only which class each model ranks highest. It never combines the " +
      "models into a single diagnosis, because no data exist in which both tests come from the same patient."),
    issues("Flags", c.flags, "warn"),
    el("details", {}, el("summary", {}, "Why this check cannot validate a diagnosis"),
      el("ul", {}, c.limitations.map((l) => el("li", {}, l)))),
  ].filter(Boolean));
}

init();
