"""ClobrSeal Autonomous RSI Engine: Multi-Layer NVMe Backprop + Subspace Adapter Folding + Merkle Proofs."""
from __future__ import annotations
import datetime as dt, glob, hashlib, json, os, platform, shutil, sqlite3, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
from .clir import ClobrVM
from .hslq_metal import compute_sqnr_db, mmap_load_clbw_v2_page, write_clbw_v2_shard
from .nvme_moe import ClobrNVMeExpertBank

def sample_real_or_synthetic_weights(dim: int = 512, model_search_dir: str = "") -> Tuple[np.ndarray, str]:
    """Read a real trained weight slice lazily (read-only) if local safetensors exist; otherwise heavy-tailed synthetic."""
    candidates = []
    if model_search_dir and Path(model_search_dir).is_dir():
        candidates = sorted(glob.glob(f"{model_search_dir}/**/*.safetensors", recursive=True))
    for sf in candidates:
        try:
            tensors = mx.load(sf)
            for k, arr in tensors.items():
                if arr.ndim == 2 and arr.shape[0] >= dim and arr.shape[1] >= dim and arr.dtype in (mx.float16, mx.bfloat16, mx.float32):
                    sl = arr[:dim, :dim].astype(mx.float32)
                    mx.eval(sl)
                    out = np.array(sl, dtype=np.float32)
                    del tensors
                    if float(np.std(out)) > 1e-5:
                        return out, f"real_safetensors:{Path(sf).parent.name}/{k}[{dim}x{dim}]"
        except Exception:
            pass
    rng = np.random.default_rng(20261218)
    w = rng.standard_normal((dim, dim), dtype=np.float32) * 0.036
    w[:, rng.choice(dim, size=max(4, dim // 64), replace=False)] *= 16.0
    return w, f"synthetic_heavy_tail[{dim}x{dim}]"


class ClobrForgeState:
    def __init__(self, work_dir: Path, model_hint_dir: str = "") -> None:
        self.work_dir = Path(work_dir)
        self.shard_dir = self.work_dir / "nvme_shards"
        self.db_path = self.work_dir / "clobr_seal_ledger.sqlite3"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.model_hint_dir = model_hint_dir
        self.dim = 512
        self.num_experts = 16
        self.seed = hashlib.sha256(b"clobr-open-source-v0.2-genesis").digest()
        self.vm = ClobrVM()
        self._init_db()
        self.bench_summary = self._bootstrap_nvme_bank_and_benchmark()

    def _init_db(self) -> None:
        con = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("""
                CREATE TABLE IF NOT EXISTS rsi_ledger (
                    gen INTEGER PRIMARY KEY,
                    ts TEXT NOT NULL,
                    accepted INTEGER NOT NULL,
                    clir_prog TEXT NOT NULL,
                    lr REAL NOT NULL,
                    lattice_gain REAL NOT NULL,
                    train_mse REAL NOT NULL,
                    holdout_mse REAL NOT NULL,
                    sqnr_db REAL NOT NULL,
                    bits_per_w REAL NOT NULL,
                    step_ms REAL NOT NULL,
                    merkle_seal TEXT NOT NULL
                )
            """)
            con.commit()
        finally:
            con.close()

    def _bootstrap_nvme_bank_and_benchmark(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        w0, source_desc = sample_real_or_synthetic_weights(self.dim, self.model_hint_dir)
        self.teacher_w0 = w0
        self.teacher_w1 = np.roll(w0, shift=7, axis=0) * 0.92  # 2nd stacked layer target for multi-layer VJP test

        rng = np.random.default_rng(77)
        total_comp = total_fp16 = 0
        first_stats = {}
        for eid in range(self.num_experts):
            we = w0 if eid == 0 else (w0 * 0.85 + rng.standard_normal(w0.shape, dtype=np.float32) * 0.012)
            es = hashlib.sha256(self.seed + eid.to_bytes(2, "little")).digest()
            st = write_clbw_v2_shard(self.shard_dir / f"expert_{eid:03d}.clbw", we, es, lattice_gain=1.42)
            total_comp += st["compressed_bytes"]
            total_fp16 += st["fp16_bytes"]
            if eid == 0:
                first_stats = st

        self.bank = ClobrNVMeExpertBank(self.shard_dir, num_experts=self.num_experts, max_cached_experts=4)

        # Verify Custom Metal Kernel vs Reference Unpacked Matmul & Multi-Layer VJP Gradient Accuracy
        p0 = self.bank.get_expert(0)
        x_test = mx.random.normal((8, self.dim))
        y_metal = p0(x_test)
        x_rot_ref = mx.array(p0.reconstruct_full_weights_np(), dtype=mx.float32)
        y_ref = x_test @ x_rot_ref.T
        mx.eval(y_metal, y_ref)
        kernel_max_diff = float(mx.max(mx.abs(y_metal - y_ref)).item())

        # Verify 2-Layer Stacked NVMe Backprop (grad flows through frozen Expert 1 into Expert 0's RAM Adapter!)
        p1 = self.bank.get_expert(1)
        rank = 16
        la0 = mx.random.normal((self.dim, rank)) * 0.02
        lb0 = mx.zeros((rank, self.dim))
        target_y = mx.stop_gradient(p1(x_test @ mx.array(self.teacher_w0.T)))

        def two_layer_loss(a, b):
            h = mx.tanh(p0(x_test) + (x_test @ a) @ b)
            y_out = p1(h)  # frozen .clbw NVMe layer 1 — requires custom Metal VJP to pass gradients back to a, b!
            return mx.mean((y_out - target_y) ** 2)

        loss_val, (ga, gb) = mx.value_and_grad(two_layer_loss, argnums=(0, 1))(la0, lb0)
        mx.eval(loss_val, ga, gb)
        grad_norm = float(mx.sqrt(mx.sum(ga * ga) + mx.sum(gb * gb)).item())

        # Test Lookahead NVMe Router Prefetching across all 16 experts with 4-slot LRU cache
        t_pf = time.perf_counter()
        acc = mx.zeros((8, self.dim))
        for step_i in range(0, self.num_experts, 2):
            nxt = [(step_i + 2) % self.num_experts, (step_i + 3) % self.num_experts]
            self.bank.prefetch_async(nxt)
            acc = acc + self.bank.forward_routed(x_test, [step_i, step_i + 1], [0.6, 0.4])
        mx.eval(acc)
        moe_sweep_ms = round((time.perf_counter() - t_pf) * 1000.0, 2)

        w0_hat = p0.reconstruct_full_weights_np()
        sqnr0 = compute_sqnr_db(w0, w0_hat)
        self.best_holdout_mse = self._eval_expert0_mse(seed_offset=999)
        self.last_seal = first_stats["merkle"][:32]
        self.gen_counter = self._load_max_gen()

        return {
            "host": platform.node(),
            "chip_arch": platform.machine(),
            "metal_kernel_active": p0.q_packed is not None,
            "weight_source": source_desc,
            "experts_on_nvme": self.num_experts,
            "lru_ram_slots": 4,
            "effective_bits_per_weight": first_stats["effective_bits_per_weight"],
            "compression_vs_fp16": round(total_fp16 / max(1, total_comp), 2),
            "initial_sqnr_db": sqnr0,
            "metal_vs_fp32_max_err": round(kernel_max_diff, 6),
            "two_layer_nvme_vjp_grad_norm": round(grad_norm, 6),
            "lookahead_16_expert_sweep_ms": moe_sweep_ms,
            "prefetch_hits": self.bank.stats["prefetch_hits"],
            "bootstrap_sec": round(time.perf_counter() - t0, 2),
        }

    def _load_max_gen(self) -> int:
        con = sqlite3.connect(str(self.db_path), timeout=6.0)
        try:
            r = con.execute("SELECT COALESCE(MAX(gen), 0) FROM rsi_ledger").fetchone()
            return int(r[0] or 0)
        finally:
            con.close()

    def _eval_expert0_mse(self, seed_offset: int, adapter: Optional[Tuple[mx.array, mx.array]] = None) -> float:
        rng = np.random.default_rng(10_000 + seed_offset)
        x_np = rng.standard_normal((24, self.dim), dtype=np.float32) * 0.5
        x_mx = mx.array(x_np)
        y_true = mx.array(x_np @ self.teacher_w0.T)
        p0 = self.bank.get_expert(0)
        y_pred = p0(x_mx)
        if adapter is not None:
            y_pred = y_pred + (x_mx @ adapter[0]) @ adapter[1]
        mse = mx.mean((y_pred - y_true) ** 2)
        mx.eval(mse)
        return float(mse.item())

    def run_rsi_generation(self) -> Dict[str, Any]:
        """Execute 1 ClobrSeal RSI cycle: CLIR schedule synthesis -> Metal Subspace QAT -> Holdout Gate -> NVMe Fold."""
        t0 = time.perf_counter()
        self.gen_counter += 1
        g = self.gen_counter

        # Synthesize & verify hyperparameters via ClobrLang (CLIR) deterministic VM
        lr_mult = [1.0, 1.35, 0.85, 1.55, 1.15, 0.65][g % 6]
        gain_cand = [1.44, 1.48, 1.52, 1.38, 1.55, 1.46][g % 6]
        clir_prog = (
            f":fn sched {{ $base_lr {lr_mult} * dup 0.0005 > ?assert dup 0.25 < ?assert }} "
            f"0.045 ->base_lr sched ->lr {gain_cand} dup 1.0 > ?assert ->gain $lr !emit $gain !emit"
        )
        self.vm.reset()
        _, meta = self.vm.eval(clir_prog)
        lr = float(meta["env"]["lr"])
        gain = float(meta["env"]["gain"])

        # Train Rank-16 Seed-Subspace RAM Adapter for 14 gradient steps over frozen NVMe Expert 0
        rank = 16
        mx.random.seed(2026 + g)
        lora_a = mx.random.normal((self.dim, rank)) * 0.015
        lora_b = mx.zeros((rank, self.dim))
        p0 = self.bank.get_expert(0)
        teacher_mx = mx.array(self.teacher_w0.T)

        rng = np.random.default_rng(500 + g)
        x_train = mx.array(rng.standard_normal((32, self.dim), dtype=np.float32) * 0.5)
        y_target = mx.stop_gradient(x_train @ teacher_mx)
        base_out = mx.stop_gradient(p0(x_train))

        def adapter_loss(a, b):
            pred = base_out + (x_train @ a) @ b
            return mx.mean((pred - y_target) ** 2)

        grad_fn = mx.value_and_grad(adapter_loss, argnums=(0, 1))
        train_mse = 0.0
        for _ in range(14):
            l_val, (ga, gb) = grad_fn(lora_a, lora_b)
            lora_a = lora_a - lr * ga
            lora_b = lora_b - lr * gb
            mx.eval(lora_a, lora_b, l_val)
            train_mse = float(l_val.item())

        cand_holdout = self._eval_expert0_mse(seed_offset=999, adapter=(lora_a, lora_b))
        accepted = cand_holdout < (self.best_holdout_mse * 0.998)

        es0 = hashlib.sha256(self.seed + (0).to_bytes(2, "little")).digest()
        if accepted:
            fold_rep = self.bank.fold_adapter_into_nvme_shard(0, lora_a, lora_b, es0, lattice_gain=gain)
            post_holdout = self._eval_expert0_mse(seed_offset=999, adapter=None)
            self.best_holdout_mse = min(self.best_holdout_mse, post_holdout)
            bits_w = fold_rep["effective_bits_per_weight"]
        else:
            bits_w = self.bench_summary["effective_bits_per_weight"]

        w_now = self.bank.get_expert(0).reconstruct_full_weights_np()
        sqnr_now = compute_sqnr_db(self.teacher_w0, w_now)
        step_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        seal_payload = json.dumps({
            "parent": self.last_seal, "gen": g, "clir": clir_prog,
            "holdout_mse": round(cand_holdout, 8), "sqnr_db": sqnr_now, "accepted": accepted,
        }, sort_keys=True).encode("utf-8")
        seal = hashlib.blake2b(seal_payload, digest_size=20).hexdigest()
        if accepted:
            self.last_seal = seal

        now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        con = sqlite3.connect(str(self.db_path), timeout=8.0)
        try:
            con.execute(
                """INSERT OR REPLACE INTO rsi_ledger
                   (gen, ts, accepted, clir_prog, lr, lattice_gain, train_mse, holdout_mse, sqnr_db, bits_per_w, step_ms, merkle_seal)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (g, now_s, 1 if accepted else 0, clir_prog, round(lr, 5), gain, train_mse, cand_holdout, sqnr_now, bits_w, step_ms, seal),
            )
            con.commit()
        finally:
            con.close()

        return {
            "gen": g, "ts": now_s, "accepted": accepted, "lr": round(lr, 5), "lattice_gain": gain,
            "train_mse": round(train_mse, 7), "holdout_mse": round(cand_holdout, 7),
            "sqnr_db": sqnr_now, "bits_per_w": bits_w, "step_ms": step_ms, "seal": seal,
        }

    def status_snapshot(self) -> Dict[str, Any]:
        du = shutil.disk_usage(self.work_dir)
        con = sqlite3.connect(str(self.db_path), timeout=6.0)
        con.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in con.execute("SELECT * FROM rsi_ledger ORDER BY gen DESC LIMIT 25")]
        finally:
            con.close()
        return {
            "ok": True,
            "engine": "Clobr v0.2 · Seed-Lattice NVMe & Metal RSI Forge",
            "nvme_free_gib": round(du.free / (1024 ** 3), 1),
            "nvme_shard_dir": str(self.shard_dir),
            "benchmark": self.bench_summary,
            "bank_stats": dict(self.bank.stats),
            "best_holdout_mse": round(self.best_holdout_mse, 7),
            "head_merkle_seal": self.last_seal,
            "rsi_history": rows,
        }
