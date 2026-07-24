"""Generate sealed sample banks from mixer-family checkpoints in the library.

Runs ONLY on the training machine, inside the ncli environment:

    cd ~/Documents/ncli && uv run python ~/Documents/nqs-web/generator/generate_banks.py [model_id ...]

The librarian is the supply line: checkpoints are fetched from the library
shelf and their provenance (sha256, facets) is sealed into each bank
header. Model classes are ncli's own; the state_dict load is strict, so a
wrong architecture config fails loudly rather than sampling nonsense.

Physics gate: full-bank order parameters (computed with ncli's own
estimate_order_parameters) must agree with the training-time tail of the
same metrics from the shelved per-cell MLflow DB. Gross wiring errors move
these by orders of magnitude; the gate tolerance is engineering-loose,
deliberately.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nqsb import write_bank  # noqa: E402

from ncli.models import DynaPatchAutoregressiveMixer  # noqa: E402
from ncli.training.core import estimate_order_parameters  # noqa: E402

LIBR = Path.home() / "Documents/librarian/target/release/libr"
LIBRARY = Path.home() / "Documents/data_backups/library"
OUT = Path(__file__).resolve().parent.parent / "banks"
BANK_SIZE = 131_072
BATCH = 4_096
GEN_SEED = 20_260_723

# Wave-1 roster. Marshall sublattice follows the training recipe:
# "A" for J2 < 0.6, "col" otherwise. Checkpoint paths are library-relative.
GA25K = "collections/j1j2-gauge-anneal-4x4/j1j2_ga25k_dpm_dpmixer_gauge_{j2}_model.pt"
GA6X6 = (
    "collections/j1j2-gauge-anneal-6x6/databases/"
    "j1j2_ga6x6_dpmixer_gauge_J2{j2}_dpmixer_gauge_{j2}_model.pt"
)
HDPM = (
    "collections/j1j2-hdpm-10x10/data/"
    "j1j2_hdpm10x10_neel_J2_{j2}_hdpmixer_gauge_{j2}_model.pt"
)

ROSTER = [
    *(
        {
            "id": f"j1j2-4x4-dpmixer-J2_{j2}",
            "arch": "dpmixer", "L": 4, "d_model": 24, "j2": j2,
            "checkpoint": GA25K.format(j2=j2),
            # Full member path: this DB exists in two indexed archives.
            "metrics_db": f"databases/j1j2_ga25k_dpm_dpmixer_gauge_{j2}.db",
            "experiment": "ga25k", "reference_energy_kind": "ed",
        }
        for j2 in ["-1.0", "0.5", "1.0", "2.0"]
    ),
    *(
        {
            "id": f"j1j2-6x6-dpmixer-J2_{j2}",
            "arch": "dpmixer", "L": 6, "d_model": 36, "j2": j2,
            "checkpoint": GA6X6.format(j2=j2),
            "metrics_db": f"j1j2_ga6x6_dpmixer_gauge_J2{j2}_dpmixer_gauge_{j2}.db",
            "experiment": "ga6x6", "reference_energy_kind": "choo_exact",
        }
        # J2=0.0 and 0.2 were Colab cells imported without checkpoints.
        for j2 in ["0.5", "0.8", "1.0"]
    ),
    *(
        {
            "id": f"j1j2-10x10-hdpmixer-J2_{j2}",
            "arch": "hdpmixer", "L": 10, "d_model": 26, "j2": j2,
            "checkpoint": HDPM.format(j2=j2),
            "metrics_db": f"j1j2_hdpm10x10_neel_J2_{j2}_hdpmixer_gauge_{j2}.db",
            "experiment": "hdpm10x10", "reference_energy_kind": "choo_cnn/dmrg",
        }
        for j2 in ["0.0", "0.2", "0.5", "0.8", "1.0"]
    ),
]

GATE_KEYS = ["order_neel_z2", "order_stripe_x_z2", "order_stripe_y_z2", "order_ferro_z2"]


def libr_json(*args: str):
    out = subprocess.run(
        [str(LIBR), "--format", "json", *args], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def build_model(entry: dict, device: str):
    L, j2 = entry["L"], float(entry["j2"])
    sub = "col" if j2 >= 0.6 else "A"
    common = dict(
        Lx=L, Ly=L, patch_h=2, patch_w=2, d_model=entry["d_model"], num_layers=2,
        device=device, total_ones=L * L // 2, use_phase=True,
        marshall_sign=True, marshall_sublattice=sub,
    )
    if entry["arch"] == "dpmixer":
        return DynaPatchAutoregressiveMixer(mode="patch", **common)
    if entry["arch"] == "hdpmixer":
        from ncli.models.subsamplers.dynapatch_subsampler import DynaPatchSubSampler

        subsampler = DynaPatchSubSampler(
            S_big=4, S_micro=2, d_model=entry["d_model"], device=device
        )
        return DynaPatchAutoregressiveMixer(
            mode="hierarchical", subsampler=subsampler, **common
        )
    raise ValueError(entry["arch"])


def training_tail_references(entry: dict) -> dict:
    """Mean/std of the order metrics over the last 1000 training epochs,
    pulled from the shelved per-cell MLflow DB via deep storage or shelf."""
    import sqlite3

    # The per-cell DBs for 6x6 and ga25k live in deep storage; hdpm's are on
    # the shelf. Ask the librarian either way.
    shelf = LIBRARY / "collections/j1j2-hdpm-10x10/data" / Path(entry["metrics_db"]).name
    if shelf.is_file():
        db_path = shelf
    else:
        rows = libr_json("fetch", f"deep:{entry['metrics_db']}")
        db_path = Path(rows[0]["path"])
    conn = sqlite3.connect(db_path)
    refs = {}
    for key in GATE_KEYS:
        vals = [
            v
            for (v,) in conn.execute(
                "SELECT value FROM metrics WHERE key=? ORDER BY step DESC LIMIT 1000",
                (key,),
            )
        ]
        if vals:
            arr = np.array(vals)
            refs[key] = {"mean": float(arr.mean()), "std": float(arr.std())}
    conn.close()
    return refs


def physics_gate(bank_orders: dict, refs: dict) -> list[str]:
    failures = []
    for key, ref in refs.items():
        got = bank_orders[key]
        tol = max(4.0 * ref["std"] / np.sqrt(1000.0) + 0.25 * ref["std"], 0.003)
        if abs(got - ref["mean"]) > tol:
            failures.append(
                f"{key}: bank {got:.5f} vs training tail {ref['mean']:.5f} "
                f"(std {ref['std']:.5f}, tol {tol:.5f})"
            )
    return failures


def generate(entry: dict, device: str) -> dict:
    t0 = time.time()
    ckpt = LIBRARY / entry["checkpoint"]
    items = libr_json("inventory", f"path={entry['checkpoint']}")
    if len(items) != 1:
        raise SystemExit(f"{entry['id']}: checkpoint not cataloged: {entry['checkpoint']}")
    item = items[0]

    torch.manual_seed(GEN_SEED)
    model = build_model(entry, device)
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    chunks = []
    with torch.no_grad():
        remaining = BANK_SIZE
        while remaining > 0:
            n = min(BATCH, remaining)
            chunks.append(model.sample(n).to("cpu", torch.uint8).numpy())
            remaining -= n
    samples = np.concatenate(chunks)
    assert samples.shape == (BANK_SIZE, entry["L"] ** 2)

    orders = estimate_order_parameters(
        torch.from_numpy(samples).to(torch.float32), Lx=entry["L"], Ly=entry["L"]
    )
    refs = training_tail_references(entry)
    failures = physics_gate(orders, refs)
    if failures:
        raise SystemExit(f"PHYSICS GATE FAILED for {entry['id']}:\n  " + "\n  ".join(failures))

    ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    header = {
        "model_id": entry["id"],
        "system": "j1j2",
        "lattice": {"Lx": entry["L"], "Ly": entry["L"]},
        "arch": entry["arch"],
        "phase": {"J1": 1.0, "J2": float(entry["j2"])},
        "sector": {"total_ones": entry["L"] ** 2 // 2, "note": "U(1) Sz=0"},
        "provenance": {
            "checkpoint_path": entry["checkpoint"],
            "checkpoint_sha256": ckpt_sha,
            "catalog_sha256": item["sha256"],
            "experiment": entry["experiment"],
            "generator_seed": GEN_SEED,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "device": device,
        },
        "references": {
            "energy_kind": entry["reference_energy_kind"],
            "training_tail_orders": refs,
        },
        "observables_full_bank": {k: float(v) for k, v in orders.items()},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT.mkdir(exist_ok=True)
    bank_path = OUT / f"{entry['id']}.nqsb"
    file_sha = write_bank(bank_path, header, samples)
    print(
        f"[{entry['id']}] {BANK_SIZE} samples, {bank_path.stat().st_size/1e3:.0f} KB, "
        f"gate ok, {time.time()-t0:.1f}s"
    )
    return {
        "id": entry["id"],
        "file": bank_path.name,
        "sha256": file_sha,
        "bytes": bank_path.stat().st_size,
        "facets": {
            "system": "j1j2",
            "arch": entry["arch"],
            "lattice": f"{entry['L']}x{entry['L']}",
            "phase": f"J2={entry['j2']}",
            "method": "gauge-anneal",
        },
        "num_samples": BANK_SIZE,
        "num_sites": entry["L"] ** 2,
        "observables": {k: float(v) for k, v in orders.items()},
    }


def register(entry: dict) -> int:
    """Merge one bank into the registry immediately - a crash mid-roster
    must never lose the registrations of banks already sealed."""
    registry_path = OUT / "registry.json"
    existing = (
        json.loads(registry_path.read_text())["banks"] if registry_path.is_file() else []
    )
    merged = {e["id"]: e for e in existing}
    merged[entry["id"]] = entry
    registry_path.write_text(
        json.dumps(
            {"format": "nqsw-registry-v1", "banks": sorted(merged.values(), key=lambda e: e["id"])},
            indent=1,
        )
    )
    return len(merged)


def main() -> None:
    only = set(sys.argv[1:])
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    roster = [e for e in ROSTER if not only or e["id"] in only]
    n = 0
    for e in roster:
        n = register(generate(e, device))
    print(f"registry: {n} banks")


if __name__ == "__main__":
    main()
