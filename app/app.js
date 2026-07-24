// Playground main thread: registry-driven model picker, sealed-bank
// loading with hash verification, seeded draws, worker-computed
// observables, plots, and provenance-stamped downloads.
import { drawIndices, parseBank, sampleSpins, sha256Hex } from "./core.js";

const $ = (id) => document.getElementById(id);
const BANKS_BASE = await (async () => {
  for (const base of ["banks/", "../banks/"]) {
    try {
      const r = await fetch(base + "registry.json", { method: "HEAD" });
      if (r.ok) return base;
    } catch { /* try next */ }
  }
  throw new Error("banks/registry.json not found");
})();

const registry = (await (await fetch(BANKS_BASE + "registry.json")).json()).banks;
const worker = new Worker("worker.js", { type: "module" });

const state = {
  bank: null, // {entry, header, payload}
  drawn: null, // {indices, seed, m}
  results: null,
  cfgIndex: 0,
  playTimer: null,
};

// ---- model picker -----------------------------------------------------

const lattices = [...new Set(registry.map((b) => b.facets.lattice))].sort(
  (a, b) => parseInt(a) - parseInt(b)
);

function pick(latt, phase) {
  const inLatt = registry.filter((b) => b.facets.lattice === latt);
  const entry = inLatt.find((b) => b.facets.phase === phase) ?? inLatt[0];
  renderChips($("lattice-chips"), lattices, latt, (v) => pick(v, phase));
  renderChips($("phase-chips"), inLatt.map((b) => b.facets.phase), entry.facets.phase, (v) => pick(latt, v));
  loadBank(entry);
}

function renderChips(el, values, selected, onpick) {
  el.replaceChildren(
    ...values.map((v) => {
      const b = document.createElement("button");
      b.className = "chip" + (v === selected ? " selected" : "");
      b.textContent = v.replace("J2=", "J₂ = ");
      b.onclick = () => onpick(v);
      return b;
    })
  );
}

// ---- bank loading -----------------------------------------------------

const bankCache = new Map();

async function loadBank(entry) {
  $("model-info").textContent = "fetching bank…";
  $("draw-button").disabled = true;
  let bank = bankCache.get(entry.id);
  if (!bank) {
    const buffer = await (await fetch(BANKS_BASE + entry.file)).arrayBuffer();
    const fileSha = await sha256Hex(new Uint8Array(buffer));
    if (fileSha !== entry.sha256) {
      $("model-info").textContent = "bank hash mismatch — refusing to use it";
      return;
    }
    const { header, payload } = parseBank(buffer);
    bank = { entry, header, payload };
    bankCache.set(entry.id, bank);
    worker.postMessage({ type: "load", id: entry.id, payload: payload.slice().buffer, header });
  }
  state.bank = bank;
  state.drawn = null;
  state.results = null;
  const h = bank.header;
  $("model-info").innerHTML =
    `<span class="badge badge-ok">verified ✓</span> ${h.arch}, ${h.num_sites} sites, ` +
    `${h.num_samples.toLocaleString()} exact samples · checkpoint ` +
    `<code>${h.provenance.checkpoint_sha256.slice(0, 12)}</code>`;
  $("num-samples").max = h.num_samples;
  $("draw-button").disabled = false;
  syncHash();
  draw(); // draw immediately with current controls
}

// ---- drawing + observables -------------------------------------------

function draw() {
  const bank = state.bank;
  if (!bank) return;
  const m = Math.min(Math.max(parseInt($("num-samples").value) || 4096, 16), bank.header.num_samples);
  const seed = (parseInt($("seed").value) || 0) >>> 0;
  $("num-samples").value = m;
  const indices = drawIndices(seed, bank.header.num_samples, m);
  state.drawn = { indices, seed, m };
  state.cfgIndex = 0;
  $("draw-button").disabled = true;
  $("draw-button").textContent = "computing…";
  worker.postMessage({ type: "compute", id: bank.entry.id, indices });
  syncHash();
}

worker.onmessage = (e) => {
  if (e.data.type !== "result" || e.data.id !== state.bank?.entry.id) return;
  state.results = e.data.results;
  $("draw-button").disabled = false;
  $("draw-button").textContent = "Draw samples";
  for (const id of ["dl-csv", "dl-json", "dl-npy", "cfg-prev", "cfg-next", "cfg-play"]) {
    $(id).disabled = false;
  }
  renderResults();
};

const OBS_ROWS = [
  ["order_neel_z2", "Néel order ⟨m²_st⟩ (S(π,π)/N)"],
  ["order_stripe_x_z2", "stripe-x order"],
  ["order_stripe_y_z2", "stripe-y order"],
  ["order_ferro_z2", "ferro ⟨m²⟩"],
  ["order_abs_magnetization_z", "⟨|m|⟩"],
  ["order_magnetization_z", "⟨m⟩ (Sz=0 sector)"],
  ["order_checkerboard_density2", "checkerboard density²"],
];

function renderResults() {
  const r = state.results;
  const h = state.bank.header;
  const refs = h.references.training_tail_orders ?? {};
  const rows = [
    "<tr><th>observable</th><th>value</th><th>SEM</th><th>training ref</th></tr>",
  ];
  const badges = [];
  for (const [key, label] of OBS_ROWS) {
    const v = r[key];
    const ref = refs[key];
    let refCell = "—";
    if (ref) {
      const ok = Math.abs(v.value - ref.mean) <= 3 * (ref.std + (v.sem ?? 0));
      refCell = `${ref.mean.toFixed(5)} <span class="obs-ref">±${ref.std.toFixed(5)}</span>`;
      badges.push(ok);
    }
    rows.push(
      `<tr><td>${label}</td><td>${v.value.toFixed(6)}</td>` +
        `<td>${v.sem !== null ? v.sem.toExponential(1) : "—"}</td><td>${refCell}</td></tr>`
    );
  }
  $("obs-table").innerHTML = rows.join("");
  const allOk = badges.every(Boolean);
  $("obs-badges").innerHTML =
    `<span class="badge ${allOk ? "badge-ok" : "badge-warn"}">` +
    `${badges.filter(Boolean).length}/${badges.length} match training</span>` +
    `<span class="badge badge-quiet">${r.num_samples.toLocaleString()} samples · ${r.elapsed_ms.toFixed(0)} ms</span>`;

  renderCorr(r, h);
  renderHist(r);
  renderSk(r);
  {
    const { nk, grid, max } = r.sk;
    const peak = grid.indexOf(max);
    $("sk-hint").textContent =
      `peak S(k)/N = ${max.toFixed(3)} at k = (${(peak % nk / (nk - 1)).toFixed(2)}π, ` +
      `${(Math.floor(peak / nk) / (nk - 1)).toFixed(2)}π)`;
  }
  renderConfig();
  $("corr-hint").textContent = `C(d) = ⟨sᵢ sᵢ₊d⟩ along x and y (open pairs), ${r.num_samples.toLocaleString()} samples`;
  $("footing").textContent =
    `bank ${state.bank.entry.sha256.slice(0, 12)} · checkpoint ${h.provenance.checkpoint_sha256.slice(0, 12)} · ` +
    `seed ${state.drawn.seed} · ${state.drawn.m} samples · nqsw-draw-v1 · no server involved`;
}

// ---- plots ------------------------------------------------------------

const SVGNS = "http://www.w3.org/2000/svg";
function el(name, attrs, parent) {
  const n = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.appendChild(n);
  return n;
}

function renderCorr(r, h) {
  const svg = $("corr-plot");
  svg.replaceChildren();
  const W = svg.clientWidth || 520, H = svg.clientHeight || 220;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const pad = { l: 44, r: 10, t: 10, b: 24 };
  const series = [
    { data: r.corr_x, cls: "trace-0", label: "x" },
    { data: r.corr_y, cls: "trace-1", label: "y" },
  ];
  const maxD = Math.max(r.corr_x.length, r.corr_y.length);
  let lo = Math.min(0, ...series.flatMap((s) => s.data));
  let hi = Math.max(0, ...series.flatMap((s) => s.data));
  const span = hi - lo || 1;
  lo -= span * 0.08; hi += span * 0.08;
  const X = (d) => pad.l + ((d - 1) / Math.max(maxD - 1, 1)) * (W - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);
  el("line", { x1: pad.l, y1: Y(0), x2: W - pad.r, y2: Y(0), class: "plot-grid" }, svg);
  for (const v of [lo + span * 0.08, hi - span * 0.08]) {
    el("text", { x: 4, y: Y(v) + 4, class: "plot-tick" }, svg).textContent = v.toFixed(2);
  }
  for (let d = 1; d <= maxD; d++) {
    el("text", { x: X(d) - 3, y: H - 8, class: "plot-tick" }, svg).textContent = d;
  }
  for (const s of series) {
    const pts = s.data.map((v, i) => `${X(i + 1)},${Y(v)}`).join(" ");
    el("polyline", { points: pts, fill: "none", class: `plot-trace ${s.cls}`, "stroke-width": 2, opacity: 0.9 }, svg);
    s.data.forEach((v, i) => el("circle", { cx: X(i + 1), cy: Y(v), r: 3, class: s.cls === "trace-0" ? "plot-point" : "", fill: "currentColor" }, svg));
    el("text", { x: X(s.data.length) + 2, y: Y(s.data[s.data.length - 1]), class: "plot-tick" }, svg).textContent = s.label;
  }
}

function renderHist(r) {
  const svg = $("hist-plot");
  svg.replaceChildren();
  const W = svg.clientWidth || 250, H = svg.clientHeight || 140;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const { counts, max } = r.neel_histogram;
  const peak = Math.max(...counts, 1);
  const bw = (W - 30) / counts.length;
  counts.forEach((c, i) => {
    const h = (c / peak) * (H - 26);
    el("rect", { x: 24 + i * bw, y: H - 18 - h, width: Math.max(bw - 1, 1), height: h, class: "plot-band", fill: "var(--accent-soft)", stroke: "var(--accent)", "stroke-width": 0.5 }, svg);
  });
  el("text", { x: 24, y: H - 4, class: "plot-tick" }, svg).textContent = "0";
  el("text", { x: W - 34, y: H - 4, class: "plot-tick" }, svg).textContent = max.toFixed(2);
  el("text", { x: 24, y: 10, class: "plot-tick" }, svg).textContent = "|m_st| per sample";
}

function renderSk(r) {
  const svg = $("sk-plot");
  svg.replaceChildren();
  const W = svg.clientWidth || 330, H = svg.clientHeight || 280;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const { nk, grid, max } = r.sk;
  const pad = { l: 30, r: 56, t: 18, b: 26 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const cw = pw / nk, ch = ph / nk;
  const scale = max || 1;
  const mix = (t) =>
    `color-mix(in oklch, var(--heat-hi) ${(Math.max(0, Math.min(t, 1)) * 100).toFixed(1)}%, var(--heat-lo))`;
  const cells = el("g", {}, svg);
  for (let iy = 0; iy < nk; iy++) {
    for (let ix = 0; ix < nk; ix++) {
      const v = grid[iy * nk + ix];
      // iy indexes ky, drawn bottom-up; +0.5 overlap hides hairline seams
      const rect = el("rect", {
        x: pad.l + ix * cw, y: pad.t + (nk - 1 - iy) * ch,
        width: cw + 0.5, height: ch + 0.5, fill: mix(v / scale),
      }, cells);
      const tip = document.createElementNS(SVGNS, "title");
      tip.textContent =
        `S(k)/N = ${v.toFixed(4)} at k = (${(ix / (nk - 1)).toFixed(2)}π, ${(iy / (nk - 1)).toFixed(2)}π)`;
      rect.appendChild(tip);
    }
  }
  const corners = [
    ["Γ (0,0)", pad.l, H - pad.b + 12, "start"],
    ["X (π,0)", pad.l + pw, H - pad.b + 12, "end"],
    ["(0,π)", pad.l, pad.t - 5, "start"],
    ["M (π,π)", pad.l + pw, pad.t - 5, "end"],
  ];
  for (const [label, x, y, anchor] of corners) {
    el("text", { x, y, class: "plot-tick", "text-anchor": anchor }, svg).textContent = label;
  }
  const bx = pad.l + pw + 14, steps = 24, sh = ph / steps;
  for (let s = 0; s < steps; s++) {
    el("rect", {
      x: bx, y: pad.t + (steps - 1 - s) * sh, width: 10, height: sh + 0.5,
      fill: mix((s + 0.5) / steps),
    }, svg);
  }
  el("text", { x: bx, y: pad.t - 5, class: "plot-tick" }, svg).textContent = max.toFixed(2);
  el("text", { x: bx + 2, y: H - pad.b + 12, class: "plot-tick" }, svg).textContent = "0";
}

// ---- configuration viewer ----------------------------------------------

function renderConfig() {
  const { bank, drawn } = state;
  if (!drawn) return;
  const h = bank.header;
  const spins = sampleSpins(bank.payload, drawn.indices[state.cfgIndex], h);
  const svg = $("lattice");
  svg.replaceChildren();
  const W = svg.clientWidth || 520, H = svg.clientHeight || 260;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const { Lx, Ly } = h.lattice;
  const cell = Math.min((W - 20) / Ly, (H - 20) / Lx);
  const ox = (W - cell * (Ly - 1)) / 2, oy = (H - cell * (Lx - 1)) / 2;
  const g = el("g", { class: "lattice-sites" }, svg);
  for (let i = 0; i < h.num_sites; i++) {
    const x = Math.floor(i / Ly), y = i % Ly;
    el("circle", {
      cx: ox + y * cell, cy: oy + x * cell, r: Math.min(cell * 0.32, 14),
      class: spins[i] > 0 ? "" : "dn",
    }, g);
  }
  $("cfg-label").textContent = `sample ${state.cfgIndex + 1}/${drawn.m} (bank #${drawn.indices[state.cfgIndex]})`;
}

function stepConfig(delta) {
  state.cfgIndex = (state.cfgIndex + delta + state.drawn.m) % state.drawn.m;
  renderConfig();
}

$("cfg-prev").onclick = () => stepConfig(-1);
$("cfg-next").onclick = () => stepConfig(1);
$("cfg-play").onclick = () => {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
    $("cfg-play").textContent = "play";
  } else {
    state.playTimer = setInterval(() => stepConfig(1), 350);
    $("cfg-play").textContent = "stop";
  }
};

// ---- downloads ---------------------------------------------------------

function provenance() {
  const h = state.bank.header;
  return {
    model_id: h.model_id,
    bank_sha256: state.bank.entry.sha256,
    checkpoint_sha256: h.provenance.checkpoint_sha256,
    draw: { scheme: "nqsw-draw-v1", seed: state.drawn.seed, count: state.drawn.m },
    spin_encoding: "+1/-1 (sigma_z)",
    site_order: "row-major, x = i // Ly, y = i % Ly",
  };
}

function drawnSpins() {
  const { bank, drawn } = state;
  // indices is a Uint32Array; its .map() would coerce each spin row to a number
  return Array.from(drawn.indices, (idx) => sampleSpins(bank.payload, idx, bank.header));
}

function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}

$("dl-csv").onclick = () => {
  const meta = provenance();
  const lines = [`# ${JSON.stringify(meta)}`];
  for (const s of drawnSpins()) lines.push(s.join(","));
  save(new Blob([lines.join("\n")], { type: "text/csv" }), `${meta.model_id}_seed${meta.draw.seed}_n${meta.draw.count}.csv`);
};

$("dl-json").onclick = () => {
  const meta = provenance();
  const payload = { provenance: meta, samples: drawnSpins().map((s) => [...s]) };
  save(new Blob([JSON.stringify(payload)], { type: "application/json" }), `${meta.model_id}_seed${meta.draw.seed}_n${meta.draw.count}.json`);
};

$("dl-npy").onclick = () => {
  const meta = provenance();
  const spins = drawnSpins();
  const [m, sites] = [spins.length, spins[0].length];
  let headerStr = `{'descr': '|i1', 'fortran_order': False, 'shape': (${m}, ${sites}), }`;
  const pad = 64 - ((10 + headerStr.length + 1) % 64);
  headerStr += " ".repeat(pad) + "\n";
  const buf = new Uint8Array(10 + headerStr.length + m * sites);
  buf.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]); // \x93NUMPY v1.0
  buf[8] = headerStr.length & 0xff;
  buf[9] = headerStr.length >> 8;
  new TextEncoder().encodeInto(headerStr, buf.subarray(10));
  let off = 10 + headerStr.length;
  for (const s of spins) {
    for (let i = 0; i < sites; i++) buf[off++] = s[i] < 0 ? 0xff : 1; // int8 two's complement
  }
  save(new Blob([buf], { type: "application/octet-stream" }), `${meta.model_id}_seed${meta.draw.seed}_n${meta.draw.count}.npy`);
};

// ---- misc chrome -------------------------------------------------------

$("draw-button").onclick = draw;
$("theme-toggle").onclick = () => {
  const root = document.documentElement;
  const dark = getComputedStyle(root).colorScheme.includes("dark");
  root.dataset.theme = dark ? "light" : "dark";
};

function syncHash() {
  if (!state.bank) return;
  const p = new URLSearchParams({
    model: state.bank.entry.id,
    seed: $("seed").value,
    n: $("num-samples").value,
  });
  history.replaceState(null, "", "#" + p.toString());
}

// Boot: restore from URL hash or default to the 6x6 J2=0.5 story.
{
  const p = new URLSearchParams(location.hash.slice(1));
  const wanted = registry.find((b) => b.id === p.get("model"));
  if (p.get("seed")) $("seed").value = p.get("seed");
  if (p.get("n")) $("num-samples").value = p.get("n");
  const entry = wanted ?? registry.find((b) => b.id === "j1j2-6x6-dpmixer-J2_0.5") ?? registry[0];
  pick(entry.facets.lattice, entry.facets.phase);
}
