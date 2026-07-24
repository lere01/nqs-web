// Shared core: bank parsing, the nqsw-draw-v1 seeded draw, and the
// observables engine. Imported by the page, the worker, and the node
// parity tests - one implementation everywhere.
//
// Conventions (sealed in every bank header): bit 0 -> sigma_z = +1,
// bit 1 -> sigma_z = -1; sites row-major with x = i // Ly, y = i % Ly;
// bit-packing MSB-first per sample row ("big" bit order).

// ---- nqsw-draw-v1 ----------------------------------------------------
// PRNG: mulberry32 over a uint32 seed. Draw: partial Fisher-Yates over
// 0..N-1; for i in 0..m-1: j = i + floor(rand() * (N - i)); swap.
// The first m entries are the drawn indices. Deterministic across
// platforms (IEEE-754 float64 arithmetic only).

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function drawIndices(seed, total, m) {
  if (m > total) throw new Error(`cannot draw ${m} of ${total}`);
  const idx = new Uint32Array(total);
  for (let i = 0; i < total; i++) idx[i] = i;
  const rand = mulberry32(seed);
  for (let i = 0; i < m; i++) {
    const j = i + Math.floor(rand() * (total - i));
    const t = idx[i];
    idx[i] = idx[j];
    idx[j] = t;
  }
  return idx.slice(0, m);
}

// ---- nqsb-v1 reader ---------------------------------------------------

export function parseBank(buffer) {
  const view = new DataView(buffer);
  const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
  if (magic !== "NQSB") throw new Error("not an nqsb file");
  const hlen = view.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, hlen)));
  const payload = new Uint8Array(buffer, 8 + hlen);
  return { header, payload };
}

export async function sha256Hex(bytes) {
  // WebCrypto in the browser and in node >= 19.
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// ---- observables ------------------------------------------------------
// Definitions mirror ncli.training.core.estimate_order_parameters, in
// float64. Per-sample scalars are accumulated with sum/sumsq so every
// reported value carries a standard error of the mean.

const POP = new Uint8Array(256);
for (let i = 0; i < 256; i++) POP[i] = (i & 1) + POP[i >> 1];

function signPattern(numSites, Ly, kind) {
  const s = new Int8Array(numSites);
  for (let i = 0; i < numSites; i++) {
    const x = Math.floor(i / Ly);
    const y = i % Ly;
    const even = kind === "neel" ? (x + y) % 2 === 0 : kind === "stripe_x" ? x % 2 === 0 : y % 2 === 0;
    s[i] = even ? 1 : -1;
  }
  return s;
}

function packedMasks(signs, rowBytes) {
  // Sum_i sign_i * b_i = pop(bits & plus) - pop(bits & minus)
  const plus = new Uint8Array(rowBytes);
  const minus = new Uint8Array(rowBytes);
  for (let i = 0; i < signs.length; i++) {
    const byte = i >> 3;
    const bit = 0x80 >> (i & 7);
    if (signs[i] > 0) plus[byte] |= bit;
    else minus[byte] |= bit;
  }
  return { plus, minus };
}

class Acc {
  constructor() {
    this.n = 0;
    this.sum = 0;
    this.sumsq = 0;
  }
  add(v) {
    this.n += 1;
    this.sum += v;
    this.sumsq += v * v;
  }
  get mean() {
    return this.sum / this.n;
  }
  get std() {
    return Math.sqrt(Math.max(this.sumsq / this.n - this.mean * this.mean, 0));
  }
  get sem() {
    return this.std / Math.sqrt(this.n);
  }
  out() {
    return { value: this.mean, sem: this.sem };
  }
}

export function computeObservables(payload, indices, header) {
  const numSites = header.num_sites;
  const Ly = header.lattice.Ly;
  const Lx = header.lattice.Lx;
  const rowBytes = (numSites + 7) >> 3;

  const patterns = {
    neel: signPattern(numSites, Ly, "neel"),
    stripe_x: signPattern(numSites, Ly, "stripe_x"),
    stripe_y: signPattern(numSites, Ly, "stripe_y"),
  };
  const masks = Object.fromEntries(
    Object.entries(patterns).map(([k, s]) => [k, packedMasks(s, rowBytes)])
  );
  const signSums = Object.fromEntries(
    Object.entries(patterns).map(([k, s]) => [k, s.reduce((a, b) => a + b, 0)])
  );

  const acc = {
    m_z: new Acc(),
    abs_m_z: new Acc(),
    ferro_z2: new Acc(),
    neel_z2: new Acc(),
    stripe_x_z2: new Acc(),
    stripe_y_z2: new Acc(),
    density: new Acc(),
    checkerboard_density2: new Acc(),
  };
  const neelOrderPerSample = new Float64Array(indices.length);

  // Axis correlators over open pairs: C_x(d) = <s_i s_j>, j = (x+d, y).
  const corrPairs = { x: [], y: [] };
  for (let d = 1; d < Lx; d++) {
    const px = [];
    for (let i = 0; i < numSites; i++) if (Math.floor(i / Ly) + d < Lx) px.push([i, i + d * Ly]);
    corrPairs.x.push(px);
  }
  for (let d = 1; d < Ly; d++) {
    const py = [];
    for (let i = 0; i < numSites; i++) if ((i % Ly) + d < Ly) py.push([i, i + d]);
    corrPairs.y.push(py);
  }
  const corrSum = { x: new Float64Array(corrPairs.x.length), y: new Float64Array(corrPairs.y.length) };
  const spins = new Int8Array(numSites);

  for (let s = 0; s < indices.length; s++) {
    const off = indices[s] * rowBytes;
    let bitsum = 0;
    const signed = { neel: 0, stripe_x: 0, stripe_y: 0 };
    for (let b = 0; b < rowBytes; b++) {
      const byte = payload[off + b];
      bitsum += POP[byte];
      signed.neel += POP[byte & masks.neel.plus[b]] - POP[byte & masks.neel.minus[b]];
      signed.stripe_x += POP[byte & masks.stripe_x.plus[b]] - POP[byte & masks.stripe_x.minus[b]];
      signed.stripe_y += POP[byte & masks.stripe_y.plus[b]] - POP[byte & masks.stripe_y.minus[b]];
    }
    const mz = (numSites - 2 * bitsum) / numSites;
    acc.m_z.add(mz);
    acc.abs_m_z.add(Math.abs(mz));
    acc.ferro_z2.add(mz * mz);
    const ords = {};
    for (const k of ["neel", "stripe_x", "stripe_y"]) {
      const ord = (signSums[k] - 2 * signed[k]) / numSites;
      ords[k] = ord * ord;
    }
    acc.neel_z2.add(ords.neel);
    acc.stripe_x_z2.add(ords.stripe_x);
    acc.stripe_y_z2.add(ords.stripe_y);
    neelOrderPerSample[s] = Math.sqrt(ords.neel);
    acc.density.add(bitsum / numSites);
    const checker = signed.neel / numSites; // sum(neel_i * b_i) / N
    acc.checkerboard_density2.add(checker * checker);

    for (let i = 0; i < numSites; i++) {
      spins[i] = payload[off + (i >> 3)] & (0x80 >> (i & 7)) ? -1 : 1;
    }
    for (const axis of ["x", "y"]) {
      const groups = corrPairs[axis];
      for (let d = 0; d < groups.length; d++) {
        let sum = 0;
        const pairs = groups[d];
        for (let p = 0; p < pairs.length; p++) sum += spins[pairs[p][0]] * spins[pairs[p][1]];
        corrSum[axis][d] += sum / pairs.length;
      }
    }
  }

  const n = indices.length;
  const stripeMax =
    acc.stripe_x_z2.mean >= acc.stripe_y_z2.mean ? acc.stripe_x_z2 : acc.stripe_y_z2;
  return {
    num_samples: n,
    order_magnetization_z: acc.m_z.out(),
    order_magnetization_z_std: { value: acc.m_z.std, sem: null },
    order_abs_magnetization_z: acc.abs_m_z.out(),
    order_ferro_z2: acc.ferro_z2.out(),
    order_neel_z2: acc.neel_z2.out(),
    order_stripe_x_z2: acc.stripe_x_z2.out(),
    order_stripe_y_z2: acc.stripe_y_z2.out(),
    order_stripe_z2: stripeMax.out(),
    order_density: acc.density.out(),
    order_checkerboard_density2: acc.checkerboard_density2.out(),
    corr_x: [...corrSum.x].map((v) => v / n),
    corr_y: [...corrSum.y].map((v) => v / n),
    neel_histogram: histogram(neelOrderPerSample, 40),
  };
}

function histogram(values, bins) {
  let max = 0;
  for (const v of values) if (v > max) max = v;
  max = max || 1;
  const counts = new Array(bins).fill(0);
  for (const v of values) counts[Math.min(Math.floor((v / max) * bins), bins - 1)] += 1;
  return { max, counts };
}

// Unpack one sample to Int8Array spins (+1/-1) for display.
export function sampleSpins(payload, index, header) {
  const numSites = header.num_sites;
  const rowBytes = (numSites + 7) >> 3;
  const off = index * rowBytes;
  const spins = new Int8Array(numSites);
  for (let i = 0; i < numSites; i++) {
    spins[i] = payload[off + (i >> 3)] & (0x80 >> (i & 7)) ? -1 : 1;
  }
  return spins;
}
