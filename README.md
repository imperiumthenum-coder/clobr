# Clobr

**Open-source frontier LLM engine combining Dual-Sided Cryptographic Seed-Hadamard + $E_8$ Gosset Lattice Quantization (`.clbw`), NVMe-striped Lookahead MoE streaming, `ClobrLang` (`CLIR`) latent reasoning bytecode, and `ClobrSeal` proof-carrying recursive self-improvement.**

## Core Architecture

1. **Dual-Sided Seed-Hadamard + Custom Metal $E_8$ Kernel (`clobr/hslq_metal.py`):** Expands a 256-bit `SHAKE-256` seed into orthogonal input/output Rademacher-Hadamard transforms ($W_{\text{rot}} = H_M D_{\text{out}} W D_{\text{in}} H_K$) so runtime inference and training rotate only 1D activations ($O((M+K)\log B)$) while a custom Apple Silicon Metal kernel (`mx.fast.metal_kernel`) decodes packed `uint32` 8D $E_8$ lattice vectors in GPU registers.
2. **Striped NVMe MoE + Multi-Layer VJP Backprop (`clobr/nvme_moe.py`):** Pages `16 KiB`-aligned `.clbw` expert shards off NVMe via asynchronous lookahead `mmap` prefetching into a bounded Unified Memory LRU cache, differentiates backward across stacked frozen `.clbw` layers (`@mx.custom_function` VJP), and folds trained RAM Subspace Adapters back into `.clbw` shards.
3. **`ClobrLang` (`CLIR`) Micro-VM (`clobr/clir.py`):** Compact stack/vector latent reasoning DSL with bounded fuel and formal `?assert` invariants.
4. **`ClobrSeal` RSI Forge (`clobr/rsi_forge.py`):** Proof-carrying recursive self-improvement gated by holdout invariants and chained `BLAKE2b` Merkle seals.

## Quick Start

```bash
python3 clobr_forge_server.py --bench-only
python3 clobr_forge_server.py --port 8099
```
