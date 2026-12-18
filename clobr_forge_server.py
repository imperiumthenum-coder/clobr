#!/usr/bin/env python3
"""Clobr Forge Server (:8099) — Standalone Open-Source Metal HSLQ, NVMe MoE, ClobrLang & ClobrSeal Lab."""
from __future__ import annotations
import argparse, asyncio, os, threading
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn
from clobr.clir import ClobrVM
from clobr.rsi_forge import ClobrForgeState

FORGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Clobr Forge · Seed-Lattice NVMe &amp; Proof-Carrying RSI</title>
  <style>
    :root {
      --bg: #0b0d12; --card: #131720; --in: #0e1118; --fg: #e7ecf3; --mut: #828d9f;
      --cyan: #38bdf8; --grn: #34d399; --amb: #f59e0b; --bdr: rgba(255,255,255,0.08);
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--fg); font-family: -apple-system, BlinkMacSystemFont, "Inter", system-ui, sans-serif; font-size: 13px; }
    .tnum, code, td, th { font-variant-numeric: tabular-nums lining-nums; }
    header { height: 48px; padding: 0 20px; border-bottom: 1px solid var(--bdr); display: flex; align-items: center; justify-content: space-between; background: #10131b; }
    .shell { max-width: 1220px; margin: 0 auto; padding: 18px 20px 48px; }
    .grid4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 11px; margin-bottom: 14px; }
    @media (max-width: 820px) { .grid4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .card { background: var(--card); border: 1px solid var(--bdr); border-radius: 10px; padding: 13px 15px; margin-bottom: 14px; }
    .kicker { font-size: 10px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--mut); }
    .big { font-size: 21px; font-weight: 720; margin: 4px 0 2px; }
    .sub { font-size: 11.3px; color: var(--mut); }
    .btn { height: 32px; padding: 0 12px; border-radius: 7px; border: 1px solid var(--bdr); background: #1c2230; color: var(--fg); font-weight: 650; font-size: 12px; cursor: pointer; }
    .btn.pri { background: var(--cyan); color: #061019; border-color: transparent; }
    .inp { height: 32px; padding: 0 10px; border-radius: 7px; border: 1px solid var(--bdr); background: var(--in); color: var(--fg); font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; flex: 1; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--bdr); }
    th { color: var(--mut); font-size: 10.3px; text-transform: uppercase; }
  </style>
</head>
<body>
  <header>
    <div style="display:flex;align-items:center;gap:9px;font-weight:700">
      <span style="width:8px;height:8px;border-radius:99px;background:var(--grn);box-shadow:0 0 9px var(--grn)"></span>
      <span>CLOBR FORGE v0.7</span>
      <span style="color:var(--mut);font-weight:500;font-size:11.5px">Open-Source E8 Seed-Lattice NVMe + Metal Kernel + ClobrSeal RSI</span>
    </div>
    <div style="display:flex;gap:8px">
      <button class="btn pri" onclick="stepRsi()">+ Run ClobrSeal RSI Generation</button>
    </div>
  </header>
  <main class="shell">
    <div class="grid4">
      <div class="card"><div class="kicker">Compression &amp; Bitrate</div><div class="big tnum" id="k-bits">--</div><div class="sub" id="k-comp">vs FP16</div></div>
      <div class="card"><div class="kicker">E8 Signal Fidelity (SQNR)</div><div class="big tnum" id="k-sqnr">-- dB</div><div class="sub" id="k-src">Weight slice</div></div>
      <div class="card"><div class="kicker">Metal Kernel &amp; 2-Layer VJP</div><div class="big tnum" id="k-err">--</div><div class="sub" id="k-grad">Backprop grad norm</div></div>
      <div class="card"><div class="kicker">NVMe Lookahead MoE</div><div class="big tnum" id="k-moe">-- ms</div><div class="sub" id="k-nvme">Free NVMe</div></div>
    </div>

    <div class="card">
      <div class="kicker" style="margin-bottom:7px">Interactive ClobrLang (CLIR) Deterministic Latent VM</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <input id="clir-in" class="inp" value=":fn cos { [3,4,12] ->a [1,2,2] ->b $a $b dot $a norm2 $b norm2 * / } cos dup 0.85 > ?assert !emit"/>
        <button class="btn" onclick="evalClir()">Execute CLIR</button>
      </div>
      <div id="clir-out" style="margin-top:8px;font-family:ui-monospace,monospace;font-size:11.6px;color:var(--grn)"></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <div><b>ClobrSeal Proof-Carrying RSI Ledger</b> <span class="sub" id="k-seal"></span></div>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Gen</th><th>Gate</th><th>Rank</th><th>Gain</th><th>Train MSE</th><th>Holdout MSE</th><th>SQNR</th><th>Bits/W</th><th>Time</th><th>BLAKE2b Seal</th></tr></thead>
          <tbody id="rsi-tb"></tbody>
        </table>
      </div>
    </div>
  </main>
  <script>
    function esc(s){ return String(s==null?"":s).replace(/[&<>"']/g,function(c){return ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c];}); }
    async function refresh(){
      var r = await fetch("/api/status", {cache:"no-store"});
      var d = await r.json(), b = d.benchmark || {}, st = d.bank_stats || {};
      document.getElementById("k-bits").textContent = (b.ultradense_bits_per_weight || b.effective_bits_per_weight) + " bits/w";
      document.getElementById("k-comp").textContent = (b.ultradense_compression_vs_fp16 || b.compression_vs_fp16) + "x vs FP16 (Active RSI: " + d.current_bits_per_w + " b/w)";
      document.getElementById("k-sqnr").textContent = ((d.rsi_history && d.rsi_history[0]) ? d.rsi_history[0].sqnr_db : b.initial_sqnr_db) + " dB";
      document.getElementById("k-src").textContent = b.weight_source || "";
      document.getElementById("k-err").textContent = "\u0394 " + b.metal_vs_fp32_max_err;
      document.getElementById("k-grad").textContent = "2-Layer NVMe VJP ||g|| = " + b.two_layer_nvme_vjp_grad_norm;
      document.getElementById("k-moe").textContent = b.lookahead_16_expert_sweep_ms + " ms";
      document.getElementById("k-nvme").textContent = d.nvme_free_gib + " GiB NVMe free \u00b7 Prefetch hits: " + (st.prefetch_hits||0);
      document.getElementById("k-seal").textContent = "Head Merkle: " + (d.head_merkle_seal||"").slice(0,16);
      document.getElementById("rsi-tb").innerHTML = (d.rsi_history||[]).map(function(x){
        var badge = x.accepted
          ? '<span style="color:#34d399;font-weight:700">PROMOTED &amp; FOLDED</span>'
          : '<span style="color:#828d9f">HOLDOUT REJECTED</span>';
        return '<tr><td>#'+x.gen+'</td><td>'+badge+'</td><td>r='+x.rank+'</td><td>'+x.lattice_gain+'</td><td>'+Number(x.train_mse).toExponential(3)+'</td><td>'+Number(x.holdout_mse).toExponential(3)+'</td><td><b>'+x.sqnr_db+' dB</b></td><td>'+x.bits_per_w+'</td><td>'+x.step_ms+' ms</td><td><code>'+esc((x.merkle_seal||"").slice(0,14))+'</code></td></tr>';
      }).join("");
    }
    async function stepRsi(){
      await fetch("/api/rsi/step", {method:"POST"});
      await refresh();
    }
    async function evalClir(){
      var code = document.getElementById("clir-in").value;
      var r = await fetch("/api/clir/eval", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({code:code})});
      var d = await r.json();
      document.getElementById("clir-out").textContent = d.ok
        ? ("\u22a8 Result: " + JSON.stringify(d.result) + "  (" + d.meta.tokens + " CLIR tokens \u00b7 " + d.meta.fuel + " deterministic VM steps)")
        : ("Error: " + d.error);
    }
    refresh();
    setInterval(function(){ if (!document.hidden) refresh(); }, 8000);
  </script>
</body>
</html>"""

def build_app(work_dir: Path, model_hint_dir: str = "", auto_rsi_sec: int = 45) -> FastAPI:
    state = ClobrForgeState(work_dir=work_dir, model_hint_dir=model_hint_dir)
    lock = threading.Lock()
    app = FastAPI(title="Clobr Open-Source Forge", version="0.2.0", docs_url=None, redoc_url=None)
    app.state.forge = state

    # Run initial 4 RSI generations on boot
    with lock:
        for _ in range(6):
            state.run_rsi_generation()

    if auto_rsi_sec > 0:
        @app.on_event("startup")
        async def _bg_rsi_loop():
            async def _worker():
                while True:
                    await asyncio.sleep(auto_rsi_sec)
                    if state.gen_counter < 60:
                        with lock:
                            state.run_rsi_generation()
            asyncio.create_task(_worker())

    @app.get("/", response_class=HTMLResponse)
    async def home():
        return HTMLResponse(FORGE_HTML)

    @app.get("/api/status")
    async def api_status():
        return JSONResponse(state.status_snapshot())

    @app.post("/api/rsi/sft-fold")
    async def api_sft_fold():
        with lock:
            return JSONResponse({"ok": True, "sft": state.run_sft_fold()})

    @app.post("/api/rsi/step")
    async def api_rsi_step():
        with lock:
            rep = state.run_rsi_generation()
        return JSONResponse({"ok": True, "generation": rep})

    @app.post("/api/chat/clir")
    async def api_chat_clir(request: Request):
        body = await request.json()
        return JSONResponse(state.run_clir_assisted_llm_query(str(body.get("prompt") or "")))

    @app.post("/api/clir/eval")
    async def api_clir_eval(request: Request):
        body = await request.json()
        vm = ClobrVM()
        try:
            res, meta = vm.eval(str(body.get("code") or ""))
            return JSONResponse({"ok": True, "result": res, "meta": meta})
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)})

    return app

def main() -> None:
    ap = argparse.ArgumentParser(description="Clobr Forge Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--workdir", default="/opt/clobr/runtime")
    ap.add_argument("--model-hint-dir", default="")
    ap.add_argument("--auto-rsi-sec", type=int, default=45)
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()

    if args.bench_only:
        st = ClobrForgeState(Path(args.workdir), model_hint_dir=args.model_hint_dir)
        for _ in range(5):
            st.run_rsi_generation()
        import json as _j
        print(_j.dumps(st.status_snapshot(), indent=2))
        return

    app = build_app(Path(args.workdir), model_hint_dir=args.model_hint_dir, auto_rsi_sec=args.auto_rsi_sec)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

if __name__ == "__main__":
    main()
