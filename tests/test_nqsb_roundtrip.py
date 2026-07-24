# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""nqsb-v1 round-trip and tamper-detection test.

Run: uv run tests/test_nqsb_roundtrip.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "generator"))
from nqsb import read_bank, write_bank  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(7)
    for sites in (16, 36, 100):  # 4x4, 6x6, 10x10 - incl. non-byte-aligned rows
        samples = (rng.random((257, sites)) < 0.5).astype(np.uint8)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.nqsb"
            write_bank(p, {"model_id": "test"}, samples)
            header, back = read_bank(p)
            assert header["num_sites"] == sites
            assert np.array_equal(samples, back), f"round-trip mismatch at {sites} sites"

            # Tamper detection: flip one payload byte.
            blob = bytearray(p.read_bytes())
            blob[-1] ^= 0xFF
            p.write_bytes(bytes(blob))
            try:
                read_bank(p)
            except ValueError as e:
                assert "hash mismatch" in str(e)
            else:
                raise AssertionError("tampered bank was accepted")
    print("nqsb round-trip: ok")


if __name__ == "__main__":
    main()
