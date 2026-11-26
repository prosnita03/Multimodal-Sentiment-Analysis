/* MVSA Sentiment Lab — frontend logic (vanilla JS, palette-safe SVG) */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const PALETTE = {
  brown: "#2B211B",
  black: "#111111",
  white: "#FFFFFF",
  paper: "#F5F0E8",
  brownMid: "#6B5B4C",
  brownFaint: "#C9BBA9",
  paperDim: "rgba(245,240,232,0.62)",
  cardDark: "#1A1512",
  lineDark: "rgba(245,240,232,0.16)",
};
const CLASS_LABELS = ["negative", "neutral", "positive"];
const COND_LABELS = {
  full: "Full modality · image + text",
  image_missing: "Text only · image missing",
  text_missing: "Image only · text missing",
};

/* ================================================================ init === */
async function init() {
  await loadCheckpoints();
  loadResults();
  bindDemo();
}

/* ------------------------------------------------------- checkpoints ----- */
async function loadCheckpoints() {
  const sel = $("#checkpoint");
  const status = $("#ckpt-status");
  try {
    const res = await fetch("/api/checkpoints");
    const data = await res.json();
    const cks = data.checkpoints || [];
    if (!cks.length) {
      status.textContent = "No checkpoints found — train a model first.";
      sel.disabled = true;
      $("#predictBtn").disabled = true;
      return;
    }
    // prefer the proposed model as default
    const preferred = cks.find(c => c.name.includes("proposed")) || cks[0];
    sel.innerHTML = cks
      .map(c => `<option value="${c.name}" ${c.name === preferred.name ? "selected" : ""}>${c.name}</option>`)
      .join("");
    status.textContent = `${cks.length} checkpoint${cks.length > 1 ? "s" : ""} available`;
  } catch (e) {
    status.textContent = "Could not reach the API.";
  }
}

/* ----------------------------------------------------------------- demo --- */
function bindDemo() {
  const input = $("#imageInput");
  const dz = $("#dropzone");
  const preview = $("#imagePreview");

  input.addEventListener("change", () => showPreview(input.files[0]));
  ["dragover", "dragenter"].forEach(ev =>
    dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach(ev =>
    dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", e => {
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith("image/")) {
      const dt = new DataTransfer();
      dt.items.add(f);
      input.files = dt.files;
      showPreview(f);
    }
  });

  $("#predictBtn").addEventListener("click", runPredict);
}

function showPreview(file) {
  const preview = $("#imagePreview");
  if (!file) { preview.classList.add("hidden"); return; }
  const url = URL.createObjectURL(file);
  preview.innerHTML = `<img src="${url}" alt="preview">`;
  preview.classList.remove("hidden");
}

async function runPredict() {
  const err = $("#predictError");
  err.classList.add("hidden");

  const cond = document.querySelector('input[name="cond"]:checked').value;
  const ckpt = $("#checkpoint").value;
  const text = $("#textInput").value.trim();
  const imgFile = $("#imageInput").files[0];

  const fd = new FormData();
  fd.append("checkpoint", ckpt);
  fd.append("condition", cond);
  fd.append("text", text);
  if (imgFile) fd.append("image", imgFile);

  const btn = $("#predictBtn");
  btn.disabled = true;
  btn.textContent = "Running inference…";
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    renderResult(data);
  } catch (e) {
    err.textContent = e.message;
    err.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict sentiment";
  }
}

/* ------------------------------------------------------------- render ----- */
function renderResult(r) {
  $("#emptyState").classList.add("hidden");
  $("#resultPanel").classList.remove("hidden");

  $("#resCondition").textContent = COND_LABELS[r.condition] || r.condition;
  $("#resClass").textContent = r.predicted_class;
  const conf = r.probabilities[r.predicted_class];
  $("#resConf").textContent = `confidence · ${(conf * 100).toFixed(1)}%`;

  // probability tiles
  const top = r.predicted_class;
  $("#probGrid").innerHTML = CLASS_LABELS.map(n => `
    <div class="prob-card ${n === top ? "top" : ""}">
      <div class="pv">${(r.probabilities[n] * 100).toFixed(1)}%</div>
      <div class="pk">${n}</div>
    </div>`).join("");

  // gate explorer
  if (r.importance_weights) {
    $("#gateCard").classList.remove("hidden");
    $("#noGateNote").classList.add("hidden");
    const w = r.importance_weights;
    const imgW = w.slice(0, r.img_dim);
    const txtW = w.slice(r.img_dim);
    const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
    $("#gateStats").innerHTML = `
      <span class="gate-stat">Image-block mean gate <b>${mean(imgW).toFixed(3)}</b></span>
      <span class="gate-stat">Text-block mean gate <b>${mean(txtW).toFixed(3)}</b></span>
      <span class="gate-stat">Features gated &lt; 0.5 ·
        <b>${(imgW.filter(x => x < 0.5).length + txtW.filter(x => x < 0.5).length)} / ${w.length}</b></span>`;
    $("#imgDim").textContent = r.img_dim;
    $("#txtDim").textContent = r.txt_dim;
    $("#imgHist").innerHTML = svgHistogram(imgW, PALETTE.brown);
    $("#txtHist").innerHTML = svgHistogram(txtW, PALETTE.black);
  } else {
    $("#gateCard").classList.add("hidden");
    $("#noGateNote").classList.remove("hidden");
  }
}

function svgHistogram(values, color) {
  const bins = 40, w = 100, h = 110;
  const counts = new Array(bins).fill(0);
  values.forEach(v => {
    const i = Math.min(bins - 1, Math.max(0, Math.floor(v * bins)));
    counts[i]++;
  });
  const mx = Math.max(...counts, 1);
  const bw = w / bins;
  const bars = counts.map((c, i) => {
    const bh = (c / mx) * (h - 18);
    return `<rect x="${(i * bw).toFixed(2)}" y="${(h - 12 - bh).toFixed(2)}" ` +
      `width="${(bw - 0.6).toFixed(2)}" height="${bh.toFixed(2)}" fill="${color}" opacity="0.85"/>`;
  }).join("");
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${bars}` +
    `<line x1="0" y1="${h - 12}" x2="${w}" y2="${h - 12}" stroke="${PALETTE.brown}" stroke-width="0.6"/></svg>`;
}

/* =========================================================== results ====== */
async function loadResults() {
  const body = $("#resultsBody");
  try {
    const res = await fetch("/api/results");
    const data = await res.json();
    body.innerHTML = "";

    const comps = data.comparisons || {};
    const strategies = Object.keys(comps);
    if (!strategies.length) {
      body.innerHTML = '<p class="loading">No evaluation results yet — ' +
        'run <code>python -m src.evaluation.run</code> after training.</p>';
      return;
    }

    for (const strat of strategies) {
      const comp = comps[strat];
      body.insertAdjacentHTML("beforeend", `
        <p class="sec-label light" style="margin-top:34px">Label strategy · ${strat}</p>`);
      body.insertAdjacentHTML("beforeend", renderMetricsTable(comp));
      body.insertAdjacentHTML("beforeend", renderMacroF1Chart(comp));
      body.insertAdjacentHTML("beforeend", renderConfusionGrid(comp));
    }

    if (data.figures && data.figures.length) {
      body.insertAdjacentHTML("beforeend", `
        <p class="sec-label light" style="margin-top:34px">Saved figures</p>
        <div class="fig-grid">${data.figures.map(f =>
          `<img src="/figures/${f}" alt="${f}" loading="lazy">`).join("")}</div>`);
    }
  } catch (e) {
    body.innerHTML = `<p class="loading">Failed to load results: ${e.message}</p>`;
  }
}

const MODEL_DISPLAY = {
  baseline: "Baseline (concat + MLP)",
  proposed: "Proposed (AFI + mask)",
  proposed_nomask: "Proposed w/o mask",
};
const CONDS = ["full", "image_missing", "text_missing"];
const COND_SHORT = { full: "Full", image_missing: "Image missing", text_missing: "Text missing" };

function renderMetricsTable(comp) {
  const models = Object.keys(comp.models);
  const metricKeys = ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"];
  const labels = {
    accuracy: "Accuracy", macro_f1: "Macro-F1", weighted_f1: "Weighted-F1",
    macro_precision: "Macro-P", macro_recall: "Macro-R",
  };
  // find best macro_f1 per condition for highlighting
  const best = {};
  CONDS.forEach(c => {
    best[c] = Math.max(...models.map(m => comp.models[m].conditions[c].macro_f1));
  });
  let html = `<div class="chart-card"><h3>Test metrics · n=260 per cell</h3>
    <p class="card-sub">Bold = best macro-F1 in that condition.</p>
    <div class="res-table-wrap"><table class="res-table"><thead><tr>
      <th>Model</th><th>Condition</th>` +
    metricKeys.map(k => `<th>${labels[k]}</th>`).join("") +
    `</tr></thead><tbody>`;
  models.forEach(m => {
    CONDS.forEach(c => {
      const met = comp.models[m].conditions[c];
      html += `<tr><td>${MODEL_DISPLAY[m] || m}</td><td>${COND_SHORT[c]}</td>` +
        metricKeys.map(k => {
          const isBest = k === "macro_f1" && Math.abs(met[k] - best[c]) < 1e-9;
          return `<td class="${isBest ? "best" : ""}">${met[k].toFixed(4)}</td>`;
        }).join("") + `</tr>`;
    });
  });
  html += `</tbody></table></div></div>`;
  return html;
}

function renderMacroF1Chart(comp) {
  const models = Object.keys(comp.models);
  const W = 720, H = 300, padL = 44, padB = 52, padT = 24, padR = 16;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const groupW = plotW / CONDS.length;
  const barW = (groupW * 0.7) / models.length;
  const colors = [PALETTE.brown, PALETTE.black, PALETTE.brownMid];

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  // gridlines
  for (let g = 0; g <= 4; g++) {
    const y = padT + plotH - (g / 4) * plotH;
    const val = (g / 4).toFixed(2);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${PALETTE.lineDark}" stroke-width="1"/>` +
      `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${PALETTE.brownFaint}">${val}</text>`;
  }
  CONDS.forEach((c, ci) => {
    const gx = padL + ci * groupW + groupW * 0.15;
    models.forEach((m, mi) => {
      const v = comp.models[m].conditions[c].macro_f1;
      const h = v * plotH;
      const x = gx + mi * barW;
      const y = padT + plotH - h;
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 4).toFixed(1)}" ` +
        `height="${h.toFixed(1)}" fill="${colors[mi % colors.length]}" rx="3">` +
        `<title>${MODEL_DISPLAY[m] || m} · ${COND_SHORT[c]}: ${v.toFixed(4)}</title></rect>` +
        `<text x="${(x + barW / 2 - 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" ` +
        `font-size="10.5" fill="${PALETTE.paper}">${v.toFixed(3)}</text>`;
    });
    svg += `<text x="${(padL + ci * groupW + groupW / 2).toFixed(1)}" y="${H - padB + 24}" ` +
      `text-anchor="middle" font-size="12" fill="${PALETTE.paper}">${COND_SHORT[c]}</text>`;
  });
  svg += `<text x="${padL - 34}" y="${padT - 6}" font-size="11" fill="${PALETTE.brownFaint}">macro-F1</text></svg>`;

  // legend
  const legend = models.map((m, i) =>
    `<span style="display:inline-flex;align-items:center;gap:6px;margin-right:18px;` +
    `font-size:12.5px;color:${PALETTE.paper}">` +
    `<span style="width:10px;height:10px;border-radius:2px;background:${colors[i % colors.length]};display:inline-block"></span>` +
    `${MODEL_DISPLAY[m] || m}</span>`).join("");

  return `<div class="chart-card"><h3>Macro-F1 by condition</h3>
    <p class="card-sub">Higher is better. Hover bars for exact values.</p>
    <div style="margin-bottom:10px">${legend}</div>${svg}</div>`;
}

function renderConfusionGrid(comp) {
  const models = Object.keys(comp.models);
  const names = CLASS_LABELS;
  let html = `<div class="chart-card"><h3>Confusion matrices · test split</h3>
    <p class="card-sub">Rows = true class, columns = predicted. Shading = count.</p>`;
  models.forEach(m => {
    html += `<p style="margin:22px 0 10px;font-size:13px;letter-spacing:.12em;` +
      `text-transform:uppercase;color:${PALETTE.brownFaint}">${MODEL_DISPLAY[m] || m}</p>` +
      `<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px">`;
    CONDS.forEach(c => {
      const cm = comp.models[m].conditions[c].confusion_matrix;
      html += `<div><p style="font-size:11.5px;color:${PALETTE.paperDim || PALETTE.paperDim};margin-bottom:6px">${COND_SHORT[c]}</p>` +
        confusionSVG(cm, names) + `</div>`;
    });
    html += `</div>`;
  });
  return html + `</div>`;
}

function confusionSVG(cm, names) {
  const n = cm.length;
  const cell = 34, pad = 78, size = pad + n * cell + 8;
  const mx = Math.max(...cm.flat(), 1);
  let s = `<svg viewBox="0 0 ${size} ${size + 20}" style="width:100%;max-width:230px">`;
  // cells
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = cm[i][j];
      const t = v / mx;
      // brown intensity via opacity on paper-dark card
      const alpha = 0.08 + t * 0.75;
      const x = pad + j * cell, y = pad - 30 + i * cell;
      s += `<rect x="${x}" y="${y}" width="${cell - 2}" height="${cell - 2}" rx="3" ` +
        `fill="${PALETTE.paper}" opacity="${alpha.toFixed(2)}"/>`;
      s += `<text x="${x + cell / 2 - 1}" y="${y + cell / 2 + 4}" text-anchor="middle" ` +
        `font-size="11" fill="${t > 0.45 ? PALETTE.black : PALETTE.paper}">${v}</text>`;
    }
  }
  // axis labels
  names.forEach((nm, i) => {
    s += `<text x="${pad - 8}" y="${pad - 30 + i * cell + cell / 2 + 4}" text-anchor="end" font-size="10.5" fill="${PALETTE.brownFaint}">${nm}</text>`;
    s += `<text x="${pad + i * cell + cell / 2 - 1}" y="${pad - 36}" text-anchor="middle" font-size="10" fill="${PALETTE.brownFaint}">${nm.slice(0, 4)}</text>`;
  });
  s += `<text x="${pad + n * cell / 2}" y="${size + 12}" text-anchor="middle" font-size="10" fill="${PALETTE.brownFaint}">predicted</text>`;
  return s + `</svg>`;
}

init();
