// Parity gates: the browser core vs the Python float64 mirror (1e-12),
// draw vectors (exact), and consistency with the bank header's
// torch-float32 observables (2e-4). Run: node tests/stats_parity.mjs
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { computeObservables, drawIndices, parseBank, sha256Hex } from "../app/core.js";

const here = dirname(fileURLToPath(import.meta.url));
const refDir = join(here, "reference");
let failures = 0;

function check(label, ok, detail = "") {
  if (!ok) {
    failures += 1;
    console.error(`FAIL ${label} ${detail}`);
  }
}

for (const refFile of readdirSync(refDir).filter((f) => f.endsWith(".json"))) {
  const ref = JSON.parse(readFileSync(join(refDir, refFile), "utf8"));
  const buffer = readFileSync(join(here, "..", "banks", ref.bank));
  const { header, payload } = parseBank(
    buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)
  );

  const payloadSha = await sha256Hex(payload);
  check(`${ref.bank} payload sha`, payloadSha === header.payload_sha256);

  // Draw vectors: exact.
  for (const v of ref.draw_vectors) {
    const got = [...drawIndices(v.seed, v.total, v.m)];
    check(
      `${ref.bank} draw seed=${v.seed}`,
      JSON.stringify(got) === JSON.stringify(v.indices),
      `got ${got.slice(0, 4)} want ${v.indices.slice(0, 4)}`
    );
  }

  // Full-bank observables vs float64 mirror: 1e-12 relative.
  const all = new Uint32Array(header.num_samples);
  for (let i = 0; i < all.length; i++) all[i] = i;
  const got = computeObservables(payload, all, header);
  const want = ref.observables_f64;
  const close = (a, b) => Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b));
  for (const key of Object.keys(want)) {
    if (key.startsWith("corr_")) {
      want[key].forEach((w, i) =>
        check(`${ref.bank} ${key}[${i}]`, close(got[key][i], w), `${got[key][i]} vs ${w}`)
      );
    } else {
      check(`${ref.bank} ${key}`, close(got[key].value, want[key].value),
        `${got[key].value} vs ${want[key].value}`);
      if (want[key].sem !== null) {
        check(`${ref.bank} ${key}.sem`, close(got[key].sem, want[key].sem));
      }
    }
  }

  // S(k) self-consistency: the [0,pi]^2 grid corners are the high-symmetry
  // points, which must reproduce the order parameters computed by the
  // independent popcount-mask path.
  {
    const { nk, grid } = got.sk;
    const corner = (ix, iy) => grid[iy * nk + ix];
    const identities = [
      ["S(0,0)/N = ferro", corner(0, 0), got.order_ferro_z2.value],
      ["S(pi,0)/N = stripe_x", corner(nk - 1, 0), got.order_stripe_x_z2.value],
      ["S(0,pi)/N = stripe_y", corner(0, nk - 1), got.order_stripe_y_z2.value],
      ["S(pi,pi)/N = neel", corner(nk - 1, nk - 1), got.order_neel_z2.value],
    ];
    for (const [label, a, b] of identities) {
      check(`${ref.bank} ${label}`, close(a, b), `${a} vs ${b}`);
    }
  }

  // Header consistency (torch float32 pipeline): loose.
  for (const key of ["order_neel_z2", "order_stripe_x_z2", "order_stripe_y_z2", "order_ferro_z2"]) {
    const h = header.observables_full_bank[key];
    check(`${ref.bank} header ${key}`, Math.abs(got[key].value - h) < 2e-4, `${got[key].value} vs ${h}`);
  }
  console.log(`ok ${ref.bank}`);
}

if (failures > 0) {
  console.error(`${failures} parity failure(s)`);
  process.exit(1);
}
console.log("stats parity: all gates green");
