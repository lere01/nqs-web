# nqs-web — three-phase plan

The sampling playground, rebuilt: visitors draw exact samples from trained
mixer-family NQS models and compute observables — with the models
themselves never leaving the training machine until the paper is
published. Ships as part of https://lere01.github.io/ at `/playground/`.

Settled decisions (design review, 2026-07-23):

- **Sample-bank architecture.** Client-side inference would publish the
  weights (names+shapes reveal the skeleton; compiled wasm reveals the
  wiring; a black-box sampler enables distillation). Pre-paper, the only
  architecture honoring Pages-only + hidden models + interactivity is:
  sample locally, publish sealed banks, ship the "manager" to the browser.
- Banks hold 2^17 = 131,072 exact i.i.d. samples per model — any subset
  is itself i.i.d. from |psi|^2; error floor ~ 1/sqrt(N); larger banks buy
  ~nothing per byte.
- Standalone repo (`lere01/nqs-web`, public — it never contains weights),
  consumed by the hub via the proven fetch-a-pinned-tag pattern into
  `static/playground/`. The current HF Space page retires.
- The librarian is the supply line: `libr release` manifests select the
  roster and seal provenance; model classes come from the shelved
  `run_j1j2_gauge_matched.py`.
- Observables v1 in plain JS (Web Worker) behind a narrow engine
  interface; Rust/wasm takes over in Phase 3 when the toolchain arrives
  anyway. Energy is not computable from samples — stated on the page.
- Roster wave 1 (mixer family, j1j2): ga25k 4x4 dpmixer (J2 grid),
  ga6x6 dpmixer (J2 grid), hdpm10x10 hdpmixer (J2 grid).
  Wave 2: TFIM/Rydberg benchmark mixer/hmixer/hdpmixer (need predecessor
  `cli` classes; same pipeline, different import path).

## Phase 1 — The supply line (generator + sealed banks)  — COMPLETE 2026-07-23

- [x] Repo scaffold: `generator/` (uv project: torch, numpy), `app/`,
      `banks/`, `tests/`; CI runs JS gates only — never torch, never
      models.
- [x] Spike the riskiest link first: load ga6x6 dpmixer J2=0.5 from a
      `libr release` drop using the shelved run-script classes; sample
      131,072 configurations; batched, seeded, versions recorded.
- [x] **Physics gate**: bank-computed Neel/stripe order must sit within a
      few sigma of the shelved training-time `final_order_*` values.
      Catches wrong class wiring or state_dict mismatch before anything
      publishes.
- [x] `nqsb-v1` bank format: magic + u32 header length + JSON header
      (model id, lattice, spin encoding, sample count, payload sha256,
      provenance: checkpoint sha256 + facets from the release manifest,
      references: ED/Choo energy + final_order_* values, generator
      versions, torch seed) + bit-packed row-major payload.
- [x] Python reference pass: full-bank observables written next to each
      bank — the golden values for the browser engine.
- [x] Generate wave-1 roster; `registry.json` (path, sha256, facets,
      references per bank) — the index that drives the UI.
- [x] Pack/unpack round-trip test (Python writer vs independent reader).

Exit: wave-1 banks + registry exist, every bank passes the physics gate,
and provenance chains: catalog -> release manifest -> bank header.

## Phase 2 — The reading room (app + hub integration)  — COMPLETE 2026-07-23 (tag + push = user actions)

- [x] `nqsw-draw-v1`: specified seeded PRNG (mulberry32-class) + partial
      Fisher-Yates, O(m) draw of m from N; test vectors fixed in JS and
      mirrored in Python so any visitor's subset is reproducible from
      (bank hash, seed, m).
- [x] Bank reader in JS (DataView bit-ops) + WebCrypto sha256
      verification against the registry before use.
- [x] Observables engine in a Web Worker behind
      `computeObservables(packed, indices, lattice)`: m, |m|, staggered
      magnetization, S(pi,pi)/S(pi,0)/S(0,pi), C(r) along axes,
      Rydberg-ready occupancy/checkerboard (wave 2). SEM error bars
      (i.i.d. — no autocorrelation caveats). Reference badges against
      bank-header values.
- [x] **Stats parity gate**: JS engine over a full bank == Python
      references to 1e-12 (both exact sums; sse-web discipline).
- [x] UI in the house design system (sse-web idioms): facet-driven model
      picker from registry.json, lattice SVG animating drawn
      configurations, results cards with badges, history rail, URL-hash
      sharing of (model, seed, m). Honest-limits copy: energy, bank
      ceiling, between-request reuse.
- [x] Downloads: CSV / JSON / NPY, each with a provenance stub
      (model, bank sha256, seed, m) — citable, re-derivable datasets.
- [x] Hub integration: tag a bundle; hub workflow fetches the pinned tag
      into `static/playground/`; playground page becomes the app shell
      (URL unchanged); HF Space call removed. Space retirement = user
      action after cutover.
- [ ] Tag nqs-web v0.1.0 (user: push repo, tag; then push hub).

Exit: lere01.github.io/playground/ serves the bank-backed playground with
all three gates (round-trip, draw vectors, stats parity) green in CI, and
no request leaves the visitor's machine after the bank download.

## Phase 3 — Live sampling (post-paper; gated on publication)

- [ ] Weights released deliberately: safetensors + model cards shelved,
      then published (the disclosure decision is made once, by you — not
      leaked by architecture).
- [x] `nqs-core` Rust crate: mixer forward pass + exact autoregressive
      sampling (hand-rolled f32, decided — the models are tiny). Patch
      mode (all 7 dpmixer models) DONE 2026-07-23: parity vs torch golden
      vectors at ~1e-6 intermediates / ~1e-7 probabilities; statistical
      gate vs banks agrees to fractions of a sigma; 6.8k samples/s
      single-thread native. Hierarchical mode (10x10 hdpmixer) still to
      port. Weights/vectors live in gitignored models/ until release.
      wasm bindings + chain-per-worker: remaining.
- [ ] Observables move behind the same engine interface into the Rust
      core (SIMD popcount correlators — full C(i,j) at full bank goes
      from seconds to ~hundreds of ms); JS engine retires; parity gates
      carry over unchanged.
- [ ] Live mode beside bank mode in the same UI: banks stay as the
      instant-start path; live sampling offers arbitrary sample counts
      and (with amplitudes now public) energy estimation.
- [ ] Model download cards: weights + config + provenance manifest.
- [ ] Wave-2 roster (TFIM/Rydberg benchmark mixers) if not already done.

Exit: visitors can sample any released model live in-browser,
bit-reproducibly; banks remain for instant start; every number on the
page is either exactly reproducible or carries an error bar.

## Risks

- **State_dict -> class mismatch** (Phase 1 spike exists to surface this
  first; physics gate is the backstop).
- **Bank reuse across requests** is disclosed, not hidden — the page says
  what a bank is.
- **Sample publication is distribution disclosure** — accepted by design;
  ratified 2026-07-23 (visitors may collect samples pre-paper).
- **Hub coupling**: pinned-tag fetch means a broken nqs-web tag cannot
  break the hub — it just stays on the old pin.

## Definition of done (phases 1–2; phase 3 awaits the paper)

The playground at lere01.github.io/playground/ runs entirely on GitHub
Pages, serves exact mixer-model samples with verifiable provenance and
client-side observables, passes its three parity gates in CI, exposes no
weights anywhere, and the HF Space is retired.
