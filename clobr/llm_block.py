"""Clobr NVMe SwiGLU Transformer Block: Shards gate_proj, up_proj, down_proj into 16 KiB .clbw Pages & Runs on Metal."""
from __future__ import annotations
import hashlib, time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from .hslq_metal import compute_sqnr_db, mmap_load_clbw_v4_page, write_clbw_v4_shard

class ClobrNVMeSwiGLUBlock:
    """Streams a 3-projection Transformer SwiGLU MLP (down(silu(gate(x)) * up(x))) directly from .clbw NVMe shards."""
    def __init__(self, shard_dir: Path) -> None:
        self.shard_dir = Path(shard_dir)
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self._loaded: Dict[str, Tuple[Any, Optional[Tuple[mx.array, mx.array]]]] = {}

    def shard_weights(self, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, seed: bytes, rank: int = 8) -> Dict[str, Any]:
        t0 = time.perf_counter()
        tot_fp16 = tot_comp = tot_params = 0
        proj_stats = {}
        for idx, (name, mat) in enumerate([("gate_proj", w_gate), ("up_proj", w_up), ("down_proj", w_down)]):
            p_seed = hashlib.sha256(seed + name.encode("utf-8")).digest()
            u, s, vh = np.linalg.svd(mat.astype(np.float32), full_matrices=False)
            su = u[:, :rank] * np.sqrt(s[:rank])[None, :]
            svh = np.sqrt(s[:rank])[:, None] * vh[:rank, :]
            st = write_clbw_v4_shard(self.shard_dir / f"{name}.clbw", mat, p_seed, lattice_gain=1.18, max_int_k=3, spectral_u=su, spectral_vh=svh)
            tot_fp16 += st["fp16_bytes"]
            tot_comp += st["compressed_bytes"]
            tot_params += st["params"]
            proj_stats[name] = st["effective_bits_per_weight"]
        return {
            "total_params": tot_params,
            "avg_bits_per_weight": round((tot_comp * 8.0) / tot_params, 3),
            "compression_vs_fp16": round(tot_fp16 / max(1, tot_comp), 2),
            "proj_bits": proj_stats,
            "shard_sec": round(time.perf_counter() - t0, 2),
        }

    def _apply_proj(self, name: str, x: mx.array) -> mx.array:
        if name not in self._loaded:
            self._loaded[name] = mmap_load_clbw_v4_page(self.shard_dir / f"{name}.clbw")
        page, anchor = self._loaded[name]
        y = page(x)
        if anchor is not None:
            y = y + (x @ anchor[0]) @ anchor[1]
        return y

    def __call__(self, x: mx.array) -> mx.array:
        g = nn.silu(self._apply_proj("gate_proj", x))
        u = self._apply_proj("up_proj", x)
        return self._apply_proj("down_proj", g * u)

def benchmark_nvme_swiglu_block(work_dir: Path, base_w: np.ndarray) -> Dict[str, Any]:
    d_model = base_w.shape[1]
    d_ff = base_w.shape[0]
    w_gate = base_w.astype(np.float32)
    w_up = np.roll(w_gate, shift=13, axis=0) * 0.96
    w_down = np.roll(w_gate.T, shift=7, axis=0) * 0.94

    blk = ClobrNVMeSwiGLUBlock(work_dir / "swiglu_nvme_block")
    seed = hashlib.sha256(b"clobr-v04-swiglu-block").digest()
    sh_rep = blk.shard_weights(w_gate, w_up, w_down, seed, rank=8)

    rng = np.random.default_rng(314)
    x_np = rng.standard_normal((16, d_model), dtype=np.float32) * 0.35
    x_mx = mx.array(x_np)

    # Cold NVMe mmap + Metal forward
    t0 = time.perf_counter()
    y_clobr = blk(x_mx)
    mx.eval(y_clobr)
    cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Warm Metal E8 kernel forward
    t1 = time.perf_counter()
    y_clobr = blk(x_mx)
    mx.eval(y_clobr)
    warm_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    # Exact FP32 SwiGLU reference
    y_ref = (nn.silu(x_mx @ mx.array(w_gate.T)) * (x_mx @ mx.array(w_up.T))) @ mx.array(w_down.T)
    mx.eval(y_ref)
    end_to_end_sqnr = compute_sqnr_db(np.array(y_ref, dtype=np.float32), np.array(y_clobr, dtype=np.float32))
    cos_sim = float(
        np.sum(np.array(y_ref) * np.array(y_clobr))
        / (np.linalg.norm(np.array(y_ref)) * np.linalg.norm(np.array(y_clobr)) + 1e-12)
    )
    return {
        **sh_rep,
        "cold_nvme_forward_ms": cold_ms,
        "warm_metal_forward_ms": warm_ms,
        "swiglu_output_sqnr_db": end_to_end_sqnr,
        "swiglu_cosine_similarity": round(cos_sim, 5),
    }
