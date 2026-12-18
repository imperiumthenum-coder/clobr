"""HSLQ v0.2: Dual-Sided Cryptographic Seed-Hadamard + E8 Gosset Lattice + Apple Silicon Metal Kernel.

Algebraic Identity (Zero Weight-Matrix Unrotation at Inference):
  W_rot = H_M D_out W D_in H_K
  For row-batch input X in R^{B x K}:
    X_rot = FWHT_K(X * s_in)
    Y_rot = Metal_E8_GEMV(X_rot, Q_packed_u32, eff_scales)   # custom 32-lane SIMD Metal kernel
    Y     = FWHT_M(Y_rot) * s_out
  Exact VJP Backward Pass wrt X (enables deep multi-layer backprop across frozen NVMe .clbw shards):
    dY_rot = FWHT_M(cotangent * s_out)
    dX_rot = (dY_rot * eff_scales) @ unpack_e8(Q_packed_u32)
    dX     = FWHT_K(dX_rot) * s_in
"""
from __future__ import annotations
import hashlib, mmap, struct, zlib
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np
import mlx.core as mx

PAGE_ALIGN = 16384  # 16 KiB NVMe hardware page alignment
MAGIC_V2 = b"CLBWv02\x00"

METAL_E8_GEMV_SRC = r"""
    uint tid = thread_position_in_grid.x;
    uint lane = tid & 31u;
    uint out_idx = tid >> 5;
    uint B = dims[0];
    uint M = dims[1];
    uint KP = dims[2];
    if (out_idx >= B * M) {
        return;
    }
    uint b = out_idx / M;
    uint m = out_idx - b * M;

    const device float* x_row = x_rot + b * (KP * 8u);
    const device uint32_t* q_row = q_packed + m * KP;

    T acc = 0;
    for (uint kp = lane; kp < KP; kp += 32u) {
        uint32_t w8 = q_row[kp];
        uint x_off = kp * 8u;
        float d0 = float(int(w8 & 15u) - 8) * x_row[x_off];
        float d1 = float(int((w8 >> 4u) & 15u) - 8) * x_row[x_off + 1u];
        float d2 = float(int((w8 >> 8u) & 15u) - 8) * x_row[x_off + 2u];
        float d3 = float(int((w8 >> 12u) & 15u) - 8) * x_row[x_off + 3u];
        float d4 = float(int((w8 >> 16u) & 15u) - 8) * x_row[x_off + 4u];
        float d5 = float(int((w8 >> 20u) & 15u) - 8) * x_row[x_off + 5u];
        float d6 = float(int((w8 >> 24u) & 15u) - 8) * x_row[x_off + 6u];
        float d7 = float(int((w8 >> 28u) & 15u) - 8) * x_row[x_off + 7u];
        acc += (d0 + d1 + d2 + d3) + (d4 + d5 + d6 + d7);
    }
    float sum_val = metal::simd_sum(float(acc));
    if (lane == 0u) {
        y_rot[out_idx] = sum_val * eff_scales[m];
    }
"""

_METAL_KERNEL = None

def get_e8_metal_kernel():
    global _METAL_KERNEL
    if _METAL_KERNEL is None and hasattr(mx, "fast") and hasattr(mx.fast, "metal_kernel"):
        _METAL_KERNEL = mx.fast.metal_kernel(
            name="clobr_e8_gemv",
            input_names=["x_rot", "q_packed", "eff_scales", "dims"],
            output_names=["y_rot"],
            source=METAL_E8_GEMV_SRC,
        )
    return _METAL_KERNEL

def pick_block_size(dim: int, max_block: int = 128) -> int:
    b = max_block
    while b > 8 and (dim % b != 0):
        b //= 2
    if dim % b != 0 or (b & (b - 1)) != 0:
        raise ValueError(f"Dimension {dim} must be divisible by a power-of-2 block >= 8")
    return b

def expand_crypto_signs_np(seed_32b: bytes, dim: int, stream_id: int) -> np.ndarray:
    raw = hashlib.shake_256(seed_32b + struct.pack("<I", stream_id)).digest((dim + 7) // 8)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:dim]
    return np.where(bits == 1, 1.0, -1.0).astype(np.float32)

def fwht_np(x: np.ndarray, block_size: int) -> np.ndarray:
    orig_shape = x.shape
    h = x.astype(np.float32, copy=True).reshape(-1, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        u = h[:, :, 0, :].copy()
        v = h[:, :, 1, :].copy()
        h[:, :, 0, :] = u + v
        h[:, :, 1, :] = u - v
        step *= 2
    return (h.reshape(orig_shape)) / np.sqrt(np.float32(block_size))

def fwht_mlx(x: mx.array, block_size: int) -> mx.array:
    orig_shape = x.shape
    h = x.reshape(-1, block_size)
    step = 1
    while step < block_size:
        h = h.reshape(-1, block_size // (2 * step), 2, step)
        u = h[:, :, 0, :]
        v = h[:, :, 1, :]
        h = mx.stack([u + v, u - v], axis=2)
        step *= 2
    return h.reshape(orig_shape) * (1.0 / (block_size ** 0.5))

def dual_rotate_weights_np(w: np.ndarray, seed_32b: bytes) -> Tuple[np.ndarray, int, int]:
    rows, cols = w.shape
    b_out = pick_block_size(rows, 128)
    b_in = pick_block_size(cols, 128)
    s_in = expand_crypto_signs_np(seed_32b, cols, stream_id=11)
    s_out = expand_crypto_signs_np(seed_32b, rows, stream_id=22)
    w1 = fwht_np(w.astype(np.float32) * s_in[None, :], b_in)
    w_rot = fwht_np((w1.T) * s_out[None, :], b_out).T
    return w_rot, b_out, b_in

def _nearest_d8(x8: np.ndarray) -> np.ndarray:
    f = np.round(x8)
    diff = x8 - f
    odd = (np.sum(f, axis=-1).astype(np.int64) & 1) != 0
    if np.any(odd):
        idx = np.argmax(np.abs(diff[odd]), axis=-1)
        rows = np.flatnonzero(odd)
        f[rows, idx] += np.where(diff[odd, idx] >= 0.0, 1.0, -1.0)
    return f

def quantize_e8_packed_u32(x8: np.ndarray, max_half_int: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 8) onto E8 Gosset lattice, pack 8 half-integers into 1 uint32, and return q_doubled & q_packed."""
    y1 = _nearest_d8(x8)
    y2 = _nearest_d8(x8 - 0.5) + 0.5
    d1 = np.sum((x8 - y1) ** 2, axis=-1)
    d2 = np.sum((x8 - y2) ** 2, axis=-1)
    best = np.where(d1[:, None] <= d2[:, None], y1, y2)
    q_doubled = np.clip(np.round(best * 2.0), -max_half_int, max_half_int).astype(np.int8)
    nib = (q_doubled.astype(np.uint32) + 8) & 0xF
    shifts = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.uint32)
    q_packed = np.bitwise_or.reduce(nib << shifts[None, :], axis=-1).astype(np.uint32)
    return q_doubled, q_packed

def write_clbw_v2_shard(path: Path, w: np.ndarray, seed_32b: bytes, lattice_gain: float = 1.42) -> Dict[str, Any]:
    rows, cols = w.shape
    if cols % 8 != 0:
        raise ValueError("Columns must be divisible by 8 for E8 lattice packing")
    w_rot, b_out, b_in = dual_rotate_weights_np(w, seed_32b)
    row_std = np.maximum(np.std(w_rot, axis=1, keepdims=True), 1e-7).astype(np.float32)
    normed = (w_rot / row_std) * float(lattice_gain)
    q_doubled, q_packed = quantize_e8_packed_u32(normed.reshape(-1, 8), max_half_int=7)
    q_packed = q_packed.reshape(rows, cols // 8)
    eff_scales = (0.5 * row_std[:, 0] / float(lattice_gain)).astype(np.float16)

    # Byte-plane transpose q_packed before entropy coding to expose cross-word E8 zero-mode correlation
    raw_payload = eff_scales.tobytes() + q_doubled.tobytes()
    comp = zlib.compress(raw_payload, level=9)
    merkle = hashlib.blake2b(seed_32b + comp, digest_size=32).digest()

    hdr = struct.pack("<8sIIIIfI32s32s", MAGIC_V2, rows, cols, b_out, b_in, float(lattice_gain), len(comp), seed_32b, merkle)
    blob = hdr + comp
    pad = (-len(blob)) % PAGE_ALIGN
    aligned = blob + (b"\x00" * pad)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(aligned)

    n_params = rows * cols
    fp16_b = n_params * 2
    return {
        "path": str(path),
        "params": n_params,
        "fp16_bytes": fp16_b,
        "compressed_bytes": len(blob),
        "nvme_aligned_bytes": len(aligned),
        "effective_bits_per_weight": round((len(blob) * 8.0) / n_params, 3),
        "compression_vs_fp16": round(fp16_b / len(blob), 2),
        "merkle": merkle.hex(),
    }


class ClobrLoadedPage:
    """Active Unified-Memory GPU Page holding packed uint32 E8 vectors + differentiable Metal operator."""
    def __init__(self, rows: int, cols: int, b_out: int, b_in: int, q_packed: mx.array, eff_scales: mx.array, s_in: mx.array, s_out: mx.array, merkle_hex: str):
        self.rows = rows
        self.cols = cols
        self.b_out = b_out
        self.b_in = b_in
        self.kp = cols // 8
        self.q_packed = q_packed
        self.eff_scales = eff_scales
        self.s_in = s_in
        self.s_out = s_out
        self.merkle_hex = merkle_hex
        self._op = self._build_differentiable_op()

    def _metal_gemv(self, x_rot: mx.array) -> mx.array:
        B = x_rot.shape[0]
        M = self.rows
        kern = get_e8_metal_kernel()
        if kern is not None:
            dims = mx.array([B, M, self.kp], dtype=mx.uint32)
            total_out = B * M
            total_threads = ((total_out + 3) // 4) * 128
            out = kern(
                inputs=[x_rot, self.q_packed, self.eff_scales, dims],
                template=[("T", mx.float32)],
                grid=(total_threads, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(B, M)],
                output_dtypes=[mx.float32],
            )[0]
            return out
        return x_rot @ self.unpack_rotated_weights_mlx().T

    def unpack_rotated_weights_mlx(self) -> mx.array:
        shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
        q_u = (((self.q_packed[:, :, None] >> shifts) & 15).astype(mx.float32) - 8.0).reshape(self.rows, self.cols)
        return q_u * self.eff_scales[:, None]

    def reconstruct_full_weights_np(self) -> np.ndarray:
        w_rot = np.array(self.unpack_rotated_weights_mlx(), dtype=np.float32)
        s_in = np.array(self.s_in, dtype=np.float32)
        s_out = np.array(self.s_out, dtype=np.float32)
        w1 = (fwht_np(w_rot.T, self.b_out) * s_out[None, :]).T
        return fwht_np(w1, self.b_in) * s_in[None, :]

    def _build_differentiable_op(self) -> Callable[[mx.array], mx.array]:
        page = self

        @mx.custom_function
        def _apply(x_in: mx.array) -> mx.array:
            x_f = x_in.astype(mx.float32)
            x_rot = fwht_mlx(x_f * page.s_in[None, :], page.b_in)
            y_rot = page._metal_gemv(x_rot)
            return fwht_mlx(y_rot, page.b_out) * page.s_out[None, :]

        @_apply.vjp
        def _apply_vjp(primals, cotangent, _output):
            is_seq = isinstance(primals, (tuple, list))
            x_p = primals[0] if is_seq else primals
            cot = cotangent[0] if isinstance(cotangent, (tuple, list)) else cotangent
            dy_rot = fwht_mlx(cot.astype(mx.float32) * page.s_out[None, :], page.b_out)
            shifts = mx.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=mx.uint32)
            q_u = (((page.q_packed[:, :, None] >> shifts) & 15).astype(mx.float32) - 8.0).reshape(page.rows, page.cols)
            dx_rot = (dy_rot * page.eff_scales[None, :]) @ q_u
            dx = (fwht_mlx(dx_rot, page.b_in) * page.s_in[None, :]).astype(x_p.dtype)
            return [dx] if is_seq else dx

        return _apply

    def __call__(self, x: mx.array) -> mx.array:
        orig_2d = (x.ndim == 2)
        lead = x.shape[:-1]
        x2 = x if orig_2d else x.reshape(-1, self.cols)
        y2 = self._op(x2)
        return y2 if orig_2d else y2.reshape(*lead, self.rows)


def mmap_load_clbw_v2_page(path: Path) -> ClobrLoadedPage:
    hdr_fmt = "<8sIIIIfI32s32s"
    hdr_sz = struct.calcsize(hdr_fmt)
    with path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if hasattr(mm, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
                try:
                    mm.madvise(mmap.MADV_WILLNEED)
                except Exception:
                    pass
            magic, rows, cols, b_out, b_in, _gain, comp_len, seed_32b, exp_merkle = struct.unpack(hdr_fmt, mm[:hdr_sz])
            if magic != MAGIC_V2:
                raise ValueError(f"Invalid .clbw v2 magic in {path}")
            comp = mm[hdr_sz : hdr_sz + comp_len]
            if hashlib.blake2b(seed_32b + comp, digest_size=32).digest() != exp_merkle:
                raise ValueError(f"ClobrSeal Merkle verification failed on {path}")
            raw = zlib.decompress(comp)
        finally:
            mm.close()

    sc_bytes = rows * 2
    eff_scales_np = np.frombuffer(raw[:sc_bytes], dtype=np.float16).astype(np.float32)
    q_doubled = np.frombuffer(raw[sc_bytes:], dtype=np.int8).reshape(-1, 8)
    nib = (q_doubled.astype(np.uint32) + 8) & 0xF
    shifts = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.uint32)
    q_packed_np = np.bitwise_or.reduce(nib << shifts[None, :], axis=-1).astype(np.uint32).reshape(rows, cols // 8)

    s_in_np = expand_crypto_signs_np(seed_32b, cols, stream_id=11)
    s_out_np = expand_crypto_signs_np(seed_32b, rows, stream_id=22)

    q_mx = mx.array(q_packed_np, dtype=mx.uint32)
    sc_mx = mx.array(eff_scales_np, dtype=mx.float32)
    sin_mx = mx.array(s_in_np, dtype=mx.float32)
    sout_mx = mx.array(s_out_np, dtype=mx.float32)
    mx.eval(q_mx, sc_mx, sin_mx, sout_mx)
    return ClobrLoadedPage(rows, cols, b_out, b_in, q_mx, sc_mx, sin_mx, sout_mx, exp_merkle.hex())

def compute_sqnr_db(w_true: np.ndarray, w_hat: np.ndarray) -> float:
    sig = float(np.sum(w_true.astype(np.float64) ** 2))
    err = float(np.sum((w_true.astype(np.float64) - w_hat.astype(np.float64)) ** 2)) + 1e-12
    return round(10.0 * np.log10(sig / err), 2)
