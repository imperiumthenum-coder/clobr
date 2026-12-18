"""Clobr Striped NVMe Expert Engine: Bounded Unified-Memory LRU + Lookahead Prefetcher + Subspace QAT."""
from __future__ import annotations
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib, threading, time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import mlx.core as mx
from .hslq_metal import ClobrLoadedPage, mmap_load_clbw_v2_page, write_clbw_v2_shard


class ClobrNVMeExpertBank:
    """Streams N large .clbw experts off NVMe through a small bounded Unified-Memory LRU cache."""
    def __init__(self, shard_dir: Path, num_experts: int, max_cached_experts: int = 6) -> None:
        self.shard_dir = Path(shard_dir)
        self.num_experts = num_experts
        self.max_cached = max_cached_experts
        self._cache: "OrderedDict[int, ClobrLoadedPage]" = OrderedDict()
        self._inflight: Dict[int, Future] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="clobr-nvme-dma")
        self.stats = {"cache_hits": 0, "nvme_loads": 0, "prefetch_hits": 0}

    def shard_path(self, expert_id: int) -> Path:
        return self.shard_dir / f"expert_{expert_id:03d}.clbw"

    def prefetch_async(self, expert_ids: List[int]) -> None:
        """Called at Layer L using Lookahead Router logits to DMA-page Layer L+1 experts off NVMe."""
        with self._lock:
            for eid in expert_ids:
                if eid in self._cache or eid in self._inflight:
                    continue
                p = self.shard_path(eid)
                if p.is_file():
                    self._inflight[eid] = self._pool.submit(mmap_load_clbw_v2_page, p)

    def get_expert(self, expert_id: int) -> ClobrLoadedPage:
        fut: Optional[Future] = None
        with self._lock:
            if expert_id in self._cache:
                self._cache.move_to_end(expert_id)
                self.stats["cache_hits"] += 1
                return self._cache[expert_id]
            fut = self._inflight.pop(expert_id, None)

        if fut is not None:
            page = fut.result()
            with self._lock:
                self.stats["prefetch_hits"] += 1
                self.stats["nvme_loads"] += 1
                self._insert_locked(expert_id, page)
            return page

        page = mmap_load_clbw_v2_page(self.shard_path(expert_id))
        with self._lock:
            self.stats["nvme_loads"] += 1
            self._insert_locked(expert_id, page)
        return page

    def _insert_locked(self, expert_id: int, page: ClobrLoadedPage) -> None:
        self._cache[expert_id] = page
        self._cache.move_to_end(expert_id)
        while len(self._cache) > self.max_cached:
            self._cache.popitem(last=False)

    def forward_routed(
        self, x: mx.array, active_experts: List[int], gate_weights: List[float],
        adapters: Optional[Dict[int, Tuple[mx.array, mx.array]]] = None,
    ) -> mx.array:
        out = None
        for eid, gw in zip(active_experts, gate_weights):
            page = self.get_expert(eid)
            y_e = page(x)
            if adapters and eid in adapters:
                la, lb = adapters[eid]
                y_e = y_e + (x @ la) @ lb
            scaled = y_e * float(gw)
            out = scaled if out is None else (out + scaled)
        return out

    def fold_adapter_into_nvme_shard(
        self, expert_id: int, lora_a: mx.array, lora_b: mx.array, seed_32b: bytes, lattice_gain: float = 1.45
    ) -> Dict[str, Any]:
        """Fold RAM Subspace Adapter (B^T A^T) permanently into the .clbw E8 NVMe shard and hot-swap cache."""
        page = self.get_expert(expert_id)
        w_base = page.reconstruct_full_weights_np()
        delta = np.array((lora_a @ lora_b).T, dtype=np.float32)
        w_merged = w_base + delta
        rep = write_clbw_v2_shard(self.shard_path(expert_id), w_merged, seed_32b, lattice_gain=lattice_gain)
        fresh_page = mmap_load_clbw_v2_shard_direct(self.shard_path(expert_id))
        with self._lock:
            self._insert_locked(expert_id, fresh_page)
        return rep

def mmap_load_clbw_v2_shard_direct(p: Path) -> ClobrLoadedPage:
    return mmap_load_clbw_v2_page(p)
