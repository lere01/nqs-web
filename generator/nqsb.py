"""nqsb-v1: the sealed sample-bank format.

Layout: b"NQSB" | u32 little-endian header length | UTF-8 JSON header |
bit-packed payload (numpy packbits, bitorder="big", row-major samples).

Spin convention (the ncli codebase convention, stated in
ncli.training.core.estimate_order_parameters): bit 0 -> sigma_z = +1,
bit 1 -> sigma_z = -1. Sites are row-major over (x, y) with y fastest:
site index i has x = i // Ly, y = i % Ly.
"""

from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

MAGIC = b"NQSB"
VERSION = 1


def pack_samples(samples: np.ndarray) -> bytes:
    """Bit-pack (N, sites) uint8 0/1 samples, one padded row per sample."""
    if samples.ndim != 2:
        raise ValueError("samples must be (N, sites)")
    if not np.isin(samples, (0, 1)).all():
        raise ValueError("samples must be 0/1")
    return np.packbits(samples.astype(np.uint8), axis=1, bitorder="big").tobytes()


def unpack_samples(payload: bytes, num_samples: int, num_sites: int) -> np.ndarray:
    row_bytes = (num_sites + 7) // 8
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(num_samples, row_bytes)
    bits = np.unpackbits(raw, axis=1, bitorder="big")[:, :num_sites]
    return bits


def write_bank(path, header: dict, samples: np.ndarray) -> str:
    payload = pack_samples(samples)
    header = dict(header)
    header["format"] = f"nqsb-v{VERSION}"
    header["num_samples"] = int(samples.shape[0])
    header["num_sites"] = int(samples.shape[1])
    header["spin_encoding"] = "bit0=+1,bit1=-1"
    header["bit_order"] = "big"
    header["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    blob = json.dumps(header, sort_keys=True).encode()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(blob)))
        f.write(blob)
        f.write(payload)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def read_bank(path) -> tuple[dict, np.ndarray]:
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError(f"{path}: not an nqsb file")
        (hlen,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(hlen))
        payload = f.read()
    if hashlib.sha256(payload).hexdigest() != header["payload_sha256"]:
        raise ValueError(f"{path}: payload hash mismatch")
    return header, unpack_samples(payload, header["num_samples"], header["num_sites"])
