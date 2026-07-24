# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Float64 mirror of the browser engine - generates golden references.

Writes tests/reference/<bank-id>.json with full-bank observables,
axis correlators, and nqsw-draw-v1 vectors. The node parity test holds
app/core.js to these values at 1e-12. Run:

    uv run tests/make_reference.py banks/j1j2-4x4-dpmixer-J2_0.5.nqsb
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generator"))
from nqsb import read_bank  # noqa: E402


def mulberry32(seed: int):
    """Exact mirror of the JS mulberry32 in app/core.js (uint32 wrap-around;
    the final division produces identical IEEE-754 float64 on both sides)."""
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return ((x & 0xFFFFFFFF) * (y & 0xFFFFFFFF)) & 0xFFFFFFFF

    def rand():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(a ^ (a >> 15), (1 | a) & 0xFFFFFFFF)
        t = ((t + imul(t ^ (t >> 7), (61 | t) & 0xFFFFFFFF)) ^ t) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rand


def draw_indices(seed: int, total: int, m: int) -> list[int]:
    idx = list(range(total))
    rand = mulberry32(seed)
    for i in range(m):
        j = i + int(rand() * (total - i))
        idx[i], idx[j] = idx[j], idx[i]
    return idx[:m]


def observables(bits: np.ndarray, Lx: int, Ly: int) -> dict:
    n, num_sites = bits.shape
    b = bits.astype(np.float64)
    i = np.arange(num_sites)
    x, y = i // Ly, i % Ly
    patterns = {
        "neel": np.where((x + y) % 2 == 0, 1.0, -1.0),
        "stripe_x": np.where(x % 2 == 0, 1.0, -1.0),
        "stripe_y": np.where(y % 2 == 0, 1.0, -1.0),
    }
    bitsum = b.sum(axis=1)
    mz = (num_sites - 2.0 * bitsum) / num_sites

    def stats(v):
        return {"value": float(v.mean()), "sem": float(v.std(ddof=0) / np.sqrt(n))}

    out = {
        "order_magnetization_z": stats(mz),
        "order_abs_magnetization_z": stats(np.abs(mz)),
        "order_ferro_z2": stats(mz * mz),
        "order_density": stats(bitsum / num_sites),
    }
    ord2 = {}
    for k, signs in patterns.items():
        signed = signs.sum() - 2.0 * (b * signs).sum(axis=1)
        ord2[k] = (signed / num_sites) ** 2
        out[f"order_{k}_z2"] = stats(ord2[k])
    out["order_stripe_z2"] = stats(
        ord2["stripe_x"] if ord2["stripe_x"].mean() >= ord2["stripe_y"].mean() else ord2["stripe_y"]
    )
    checker = (b * patterns["neel"]).sum(axis=1) / num_sites
    out["order_checkerboard_density2"] = stats(checker * checker)

    spins = 1.0 - 2.0 * b
    corr = {"x": [], "y": []}
    for d in range(1, Lx):
        mask = (x + d) < Lx
        out_i = i[mask]
        corr["x"].append(float((spins[:, out_i] * spins[:, out_i + d * Ly]).mean()))
    for d in range(1, Ly):
        mask = (y + d) < Ly
        out_i = i[mask]
        corr["y"].append(float((spins[:, out_i] * spins[:, out_i + d]).mean()))
    out["corr_x"], out["corr_y"] = corr["x"], corr["y"]
    return out


def main() -> None:
    bank_path = Path(sys.argv[1])
    header, bits = read_bank(bank_path)
    Lx, Ly = header["lattice"]["Lx"], header["lattice"]["Ly"]
    ref = {
        "bank": bank_path.name,
        "observables_f64": observables(bits, Lx, Ly),
        "draw_vectors": [
            {"seed": s, "total": header["num_samples"], "m": 16,
             "indices": draw_indices(s, header["num_samples"], 16)}
            for s in (0, 1, 24301, 4294967295)
        ],
    }
    out = Path(__file__).parent / "reference" / f"{bank_path.stem}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(ref, indent=1))
    print(f"reference: {out}")


if __name__ == "__main__":
    main()
