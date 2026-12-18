"""Clobr 4-Layer Causal Transformer: 28 .clbw NVMe Shards Streamed Through a 2-Layer Unified-Memory LRU Window."""
from __future__ import annotations
from collections import OrderedDict
import hashlib, time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from .hslq_metal import compute_sqnr_db, mmap_load_clbw_v4_page, write_clbw_v4_shard

PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

class ClobrNVMeLayerLRU:
    def __init__(self, model_dir: Path, max_resident_layers: int = 2) -> None:
        self.model_dir = Path(model_dir)
        self.max_resident = max_resident_layers
        self._layers: "OrderedDict[int, Dict[str, Tuple[Any, Any]]]" = OrderedDict()
        self.nvme_page_ins = 0
        self.lru_evictions = 0

    def get_layer(self, layer_idx: int) -> Dict[str, Tuple[Any, Any]]:
        if layer_idx in self._layers:
            self._layers.move_to_end(layer_idx)
            return self._layers[layer_idx]
        projs: Dict[str, Tuple[Any, Any]] = {}
        ldir = self.model_dir / f"layer_{layer_idx:02d}"
        for pn in PROJ_NAMES:
            projs[pn] = mmap_load_clbw_v4_page(ldir / f"{pn}.clbw")
        self.nvme_page_ins += 1
        self._layers[layer_idx] = projs
        self._layers.move_to_end(layer_idx)
        while len(self._layers) > self.max_resident:
            self._layers.popitem(last=False)
            self.lru_evictions += 1
        return projs

def _apply_clbw(pair: Tuple[Any, Any], x: mx.array) -> mx.array:
    page, anchor = pair
    y = page(x)
    if anchor is not None:
        y = y + (x @ anchor[0]) @ anchor[1]
    return y

def _rms_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)

def benchmark_4layer_nvme_causal_transformer(work_dir: Path, seed_w: np.ndarray) -> Dict[str, Any]:
    n_layers = 4
    d_model = seed_w.shape[1]
    n_heads = 8
    head_dim = d_model // n_heads
    tf_dir = Path(work_dir) / "nvme_4layer_transformer"
    tf_dir.mkdir(parents=True, exist_ok=True)

    fp32_layers: List[Dict[str, np.ndarray]] = []
    tot_params = tot_fp16 = tot_comp = 0
    t_sh = time.perf_counter()
    base_normed = (seed_w.astype(np.float32) / max(float(np.std(seed_w)), 1e-6)) * 0.042
    for l_idx in range(n_layers):
        ldir = tf_dir / f"layer_{l_idx:02d}"
        ldir.mkdir(parents=True, exist_ok=True)
        lw: Dict[str, np.ndarray] = {}
        for p_i, pn in enumerate(PROJ_NAMES):
            mat = np.roll(base_normed, shift=(l_idx * 17 + p_i * 7), axis=0)
            if pn in ("o_proj", "down_proj"):
                mat = mat.T.copy() * 0.85
            lw[pn] = mat
            p_seed = hashlib.sha256(f"clobr-v05-L{l_idx}-{pn}".encode("utf-8")).digest()
            u, s, vh = np.linalg.svd(mat, full_matrices=False)
            su = u[:, :8] * np.sqrt(s[:8])[None, :]
            svh = np.sqrt(s[:8])[:, None] * vh[:8, :]
            st = write_clbw_v4_shard(ldir / f"{pn}.clbw", mat, p_seed, lattice_gain=1.14, max_int_k=3, spectral_u=su, spectral_vh=svh)
            tot_params += st["params"]
            tot_fp16 += st["fp16_bytes"]
            tot_comp += st["compressed_bytes"]
        fp32_layers.append(lw)
    shard_sec = round(time.perf_counter() - t_sh, 2)

    pager = ClobrNVMeLayerLRU(tf_dir, max_resident_layers=2)
    rope = nn.RoPE(head_dim)
    rng = np.random.default_rng(2026)
    x_seq = mx.array(rng.standard_normal((1, 12, d_model), dtype=np.float32) * 0.25)

    def forward_clbw(h: mx.array) -> mx.array:
        B, T, D = h.shape
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(h.dtype)
        for l_idx in range(n_layers):
            lp = pager.get_layer(l_idx)
            hn = _rms_norm(h)
            q = rope(_apply_clbw(lp["q_proj"], hn).reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3))
            k = rope(_apply_clbw(lp["k_proj"], hn).reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3))
            v = _apply_clbw(lp["v_proj"], hn).reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
            scores = (q @ k.transpose(0, 1, 3, 2)) * (head_dim ** -0.5) + mask
            attn = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            h = h + _apply_clbw(lp["o_proj"], attn)
            hm = _rms_norm(h)
            mlp = _apply_clbw(lp["down_proj"], nn.silu(_apply_clbw(lp["gate_proj"], hm)) * _apply_clbw(lp["up_proj"], hm))
            h = h + mlp
        return _rms_norm(h)

    def forward_fp32_ref(h: mx.array) -> mx.array:
        B, T, D = h.shape
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(h.dtype)
        for l_idx in range(n_layers):
            lw = fp32_layers[l_idx]
            hn = _rms_norm(h)
            q = rope((hn @ mx.array(lw["q_proj"].T)).reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3))
            k = rope((hn @ mx.array(lw["k_proj"].T)).reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3))
            v = (hn @ mx.array(lw["v_proj"].T)).reshape(B, T, n_heads, head_dim).transpose(0, 2, 1, 3)
            scores = (q @ k.transpose(0, 1, 3, 2)) * (head_dim ** -0.5) + mask
            attn = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            h = h + (attn @ mx.array(lw["o_proj"].T))
            hm = _rms_norm(h)
            mlp = (nn.silu(hm @ mx.array(lw["gate_proj"].T)) * (hm @ mx.array(lw["up_proj"].T))) @ mx.array(lw["down_proj"].T)
            h = h + mlp
        return _rms_norm(h)

    t_fwd = time.perf_counter()
    out_clbw = forward_clbw(x_seq)
    mx.eval(out_clbw)
    stream_ms = round((time.perf_counter() - t_fwd) * 1000.0, 2)

    out_ref = forward_fp32_ref(x_seq)
    mx.eval(out_ref)

    a_ref = np.array(out_ref, dtype=np.float32)
    a_clb = np.array(out_clbw, dtype=np.float32)
    sqnr_4l = compute_sqnr_db(a_ref, a_clb)
    cos_4l = float(np.sum(a_ref * a_clb) / (np.linalg.norm(a_ref) * np.linalg.norm(a_clb) + 1e-12))
    active_ram_mb = round((2 * 7 * (d_model * d_model // 8) * 4) / 1048576.0, 2)
    return {
        "layers": n_layers,
        "clbw_shards_on_nvme": n_layers * 7,
        "total_params": tot_params,
        "avg_bits_per_weight": round((tot_comp * 8.0) / tot_params, 3),
        "compression_vs_fp16": round(tot_fp16 / max(1, tot_comp), 2),
        "max_resident_layers_in_ram": 2,
        "active_weight_ram_mb": active_ram_mb,
        "nvme_layer_page_ins": pager.nvme_page_ins,
        "lru_evictions": pager.lru_evictions,
        "streamed_forward_ms": stream_ms,
        "end_to_end_4layer_sqnr_db": sqnr_4l,
        "end_to_end_4layer_cosine_sim": round(cos_4l, 5),
        "shard_build_sec": shard_sec,
    }
