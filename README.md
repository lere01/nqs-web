# nqs-web

The sampling playground for lere01.github.io: visitors draw exact samples
from trained neural-quantum-state models and compute observables — while
the models themselves never leave the training machine.

**Architecture: sample banks.** Each model is sampled once, locally
(131,072 exact i.i.d. draws from |psi|^2 — autoregressive models sample
exactly, so any subset of a bank is itself i.i.d.). Only the sealed banks
publish; the browser verifies the seal, draws seeded subsets, and computes
observables client-side. No server, no weights anywhere in this repo, no
request leaves the visitor's machine after the bank download.

- `generator/` — runs only on the training machine, inside the ncli
  environment; fed by the librarian (`libr`), which supplies checkpoints
  with provenance. Every bank passes a physics gate (full-bank order
  parameters vs the training-time tail of the same metrics) before it can
  exist.
- `banks/` — sealed `nqsb-v1` files + `registry.json`. Immutable;
  regeneration produces new files.
- `app/` — the static playground page (house design system). No build
  step.
- `tests/` — round-trip, draw-determinism, and stats-parity gates. CI
  runs these only; it never touches torch or models.

See `PLAN.md` for the three-phase roadmap (phase 3, post-paper: live
in-browser sampling from released weights).
