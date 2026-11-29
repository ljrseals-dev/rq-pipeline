"""Reference ternary codec: quantize -> pack -> store -> inflate.

NOT Realm-Quant's format (unread). Built from published schemes:
  - absmean ternary quantizer per block (BitNet b1.58 style): scale = mean(|w|), q = clip(round(w/scale), -1, 1)
  - "base3": 5 trits per byte (1.6 bits/weight), "2bit": 4 per byte (2.0 bits/weight), plus an fp16 scale per block
Inflation = unpack -> map back to {-1,0,+1} -> multiply by scale into a dense dtype. The file on disk stays small;
only the in-memory tensor is dense.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MAGIC = b"RQT1"
SCHEMES = ("base3", "2bit")


# ---- quantizer -------------------------------------------------------------
def quantize_ternary(w: np.ndarray, block: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return (trits int8 in {-1,0,1} of length n, scales float16 per block)."""
    flat = np.asarray(w, dtype=np.float32).ravel()
    n = flat.size
    pad = (-n) % block
    padded = np.concatenate([flat, np.zeros(pad, np.float32)]).reshape(-1, block)
    scale = np.abs(padded).mean(axis=1, keepdims=True)
    scale = np.where(scale == 0, 1.0, scale).astype(np.float16)
    q = np.clip(np.rint(padded / scale.astype(np.float32)), -1, 1).astype(np.int8)
    return q.ravel()[:n], scale.ravel()


def dequantize(trits: np.ndarray, scales: np.ndarray, block: int = 256, dtype=np.float32) -> np.ndarray:
    n = trits.size
    pad = (-n) % block
    t = np.concatenate([trits.astype(np.float32), np.zeros(pad, np.float32)]).reshape(-1, block)
    out = t * scales.astype(np.float32)[:, None]
    return out.ravel()[:n].astype(dtype)


# ---- packing ---------------------------------------------------------------
def pack_base3(trits: np.ndarray) -> np.ndarray:
    t = (np.asarray(trits, np.int16) + 1)
    t = np.concatenate([t, np.ones((-t.size) % 5, np.int16)])  # pad with 0-trits (stored as 1)
    g = t.reshape(-1, 5)
    return (g * (3 ** np.arange(5))).sum(axis=1).astype(np.uint8)


def unpack_base3(packed: np.ndarray, n: int) -> np.ndarray:
    v = packed.astype(np.int16)
    out = np.empty((v.size, 5), np.int16)
    for i in range(5):
        out[:, i] = v % 3
        v //= 3
    return (out.ravel()[:n] - 1).astype(np.int8)


def pack_2bit(trits: np.ndarray) -> np.ndarray:
    t = (np.asarray(trits, np.int16) + 1).astype(np.uint8)
    t = np.concatenate([t, np.ones((-t.size) % 4, np.uint8)])
    g = t.reshape(-1, 4)
    return (g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)).astype(np.uint8)


def unpack_2bit(packed: np.ndarray, n: int) -> np.ndarray:
    p = packed.astype(np.uint8)
    out = np.stack([(p >> s) & 3 for s in (0, 2, 4, 6)], axis=1).ravel()[:n]
    if (out > 2).any():
        raise ValueError("corrupt 2-bit payload: value 3 is not a valid ternary code")
    return (out.astype(np.int16) - 1).astype(np.int8)


_PACK = {"base3": (pack_base3, unpack_base3), "2bit": (pack_2bit, unpack_2bit)}


# ---- container -------------------------------------------------------------
def save(path: str | Path, tensors: dict[str, np.ndarray], scheme: str = "base3", block: int = 256) -> dict:
    """Quantize + pack every tensor into one file. Returns size stats."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    payload, entries, off = bytearray(), [], 0
    total_w = 0
    for name, w in tensors.items():
        trits, scales = quantize_ternary(w, block)
        packed = _PACK[scheme][0](trits).tobytes()
        sbytes = scales.tobytes()
        entries.append({"name": name, "shape": list(np.shape(w)), "n": int(trits.size),
                        "offset": off, "nbytes": len(packed),
                        "scale_offset": off + len(packed), "scale_nbytes": len(sbytes)})
        payload += packed + sbytes
        off += len(packed) + len(sbytes)
        total_w += trits.size
    header = json.dumps({"scheme": scheme, "block": block, "tensors": entries}).encode()
    data = MAGIC + struct.pack("<I", len(header)) + header + bytes(payload)
    Path(path).write_bytes(data)
    return {"file_bytes": len(data), "weights": total_w, "bits_per_weight": len(data) * 8 / max(total_w, 1)}


def inflate(path: str | Path, dtype=np.float32) -> dict[str, np.ndarray]:
    """Load the file and inflate every tensor to a dense array (in memory only)."""
    raw = Path(path).read_bytes()
    if raw[:4] != MAGIC:
        raise ValueError("bad magic: not a ternary container")
    (hlen,) = struct.unpack("<I", raw[4:8])
    header = json.loads(raw[8:8 + hlen])
    base = 8 + hlen
    unpack = _PACK[header["scheme"]][1]
    out = {}
    for e in header["tensors"]:
        packed = np.frombuffer(raw, np.uint8, e["nbytes"], base + e["offset"])
        scales = np.frombuffer(raw, np.float16, e["scale_nbytes"] // 2, base + e["scale_offset"])
        trits = unpack(packed, e["n"])
        out[e["name"]] = dequantize(trits, scales, header["block"], dtype).reshape(e["shape"])
    return out
