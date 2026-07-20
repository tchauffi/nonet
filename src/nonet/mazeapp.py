"""Tiny zero-dependency web UI to watch a maze GridDiT solve, mirroring
nonet.webapp for Sudoku.

Run::

    python -m nonet.mazeapp                      # discovers checkpoints/maze-*
    python -m nonet.mazeapp --ckpt-dir checkpoints/maze-linear-s42 --port 8001

Then open http://localhost:8001 . The page pulls a random validation maze,
posts it to ``/api/solve``, and animates the reveal trace
(``SudokuSolver.solve(..., return_trace=True)``): walls are given, the model
labels every open cell as path / off-path, most confident first. All
discovered checkpoints load at once (a dropdown switches between them), so
the same maze can be replayed under different schedule ablations.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from nonet.maze import MASK, OPEN, PATH, WALL, MazeJudge
from nonet.model import GridDiT
from nonet.pipeline import SudokuSolver
from nonet.schedueler import CosineHighScheduler, CosineScheduler, LinearScheduler

SCHEDULERS = {"linear": LinearScheduler, "cosine-low": CosineScheduler,
              "cosine-high": CosineHighScheduler}

STATE: dict = {}


def load_solvers(ckpt_dirs: list[str], device: str,
                 side: int) -> dict[str, SudokuSolver]:
    """Load every checkpoint at grid size ``side``. Checkpoints trained at a
    different side are re-instantiated zero-shot (the generated sin-cos
    pos_embed is rebuilt; every trained weight transfers) and marked so."""
    solvers = {}
    for d in ckpt_dirs:
        d = Path(d)
        cfg_path, pt_path = d / "config.json", d / "maze_dit_final.pt"
        if not (cfg_path.exists() and pt_path.exists()):
            continue
        cfg = json.loads(cfg_path.read_text())
        model = GridDiT(hidden_size=cfg["hidden_size"],
                        num_heads=cfg["num_heads"], mlp_ratio=4.0,
                        num_blocks=cfg["num_blocks"], grid_size=side,
                        num_classes=3).to(device)
        sd = torch.load(pt_path, map_location=device)
        name = d.name
        if cfg["side"] != side:
            sd.pop("pos_embed", None)
            model.load_state_dict(sd, strict=False)
            name += " (zero-shot)"
        else:
            model.load_state_dict(sd)
        model.eval()
        solvers[name] = SudokuSolver(model, SCHEDULERS[cfg["schedule"]]())
        print(f"loaded {name} (schedule {cfg['schedule']}, "
              f"{cfg['hidden_size']}/{cfg['num_heads']}/{cfg['num_blocks']})")
    return solvers


def build_pool(data_dir: str, side: int, n: int = 300):
    """Validation mazes spread evenly across path-length buckets, so the demo
    surfaces long-path boards (where models differ) as often as short ones."""
    d = np.load(Path(data_dir) / f"val_{side}x{side}.npz")
    q, a, lens = d["question"], d["answer"], d["path_len"]
    buckets: dict[int, list] = {}
    for i in random.sample(range(len(q)), min(8000, len(q))):
        buckets.setdefault(int(lens[i]) // 10, []).append(i)
    order = sorted(buckets)
    pool, i = [], 0
    while len(pool) < n and any(buckets[k] for k in order):
        k = order[i % len(order)]
        if buckets[k]:
            j = buckets[k].pop()
            pool.append({"question": q[j].tolist(), "answer": a[j].tolist(),
                         "path_len": int(lens[j])})
        i += 1
    random.shuffle(pool)
    print(f"maze pool: {len(pool)} boards, path lengths "
          f"{min(p['path_len'] for p in pool)}-{max(p['path_len'] for p in pool)}")
    return pool


def solve_trace(question: list[int], model: str, tau: float | None,
                steps: int):
    solver = STATE["solvers"][model]
    device = STATE["device"]
    x = torch.tensor(question, dtype=torch.long, device=device).unsqueeze(0)
    cap = int((x == MASK).sum().item())
    if tau is not None:
        _, trace, init_conf = solver.solve(x, num_steps=max(cap, 1),
                                           return_trace=True,
                                           conf_threshold=tau)
    else:
        _, trace, init_conf = solver.solve(x, num_steps=steps,
                                           return_trace=True)
    final = trace[-1].to(device)
    valid = bool(STATE["judge"].is_valid(final, x)[0].item())
    return {
        "given": [c != MASK for c in question],
        "trace": [t[0].tolist() for t in trace],
        "conf": [round(c, 4) for c in init_conf[0].tolist()],
        "valid": valid,
        "steps": len(trace) - 1,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = PAGE.replace("__SIDE__", str(STATE["side"])).replace(
                "__MODELS__", json.dumps(sorted(STATE["solvers"])))
            self._send(200, page, "text/html; charset=utf-8")
        elif self.path == "/api/puzzle":
            self._send(200, json.dumps(random.choice(STATE["pool"])))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/api/solve":
            return self._send(404, json.dumps({"error": "not found"}))
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        try:
            tau = req.get("tau")
            self._send(200, json.dumps(solve_trace(
                req["question"], req["model"],
                float(tau) if tau is not None else None,
                int(req.get("steps", 27)))))
        except Exception as exc:
            self._send(500, json.dumps({"error": str(exc)}))


def main():
    p = argparse.ArgumentParser(description="Web UI for the maze GridDiT solver.")
    p.add_argument("--benchmark", default="synthetic",
                   choices=["synthetic", "maze30"],
                   help="synthetic: 15x15 tree mazes; maze30: the "
                        "sapientinc/maze-30x30-hard-1k test split")
    p.add_argument("--ckpt-dir", action="append", default=None,
                   help="checkpoint dir(s); default: every checkpoints/maze*")
    p.add_argument("--data-dir", default="data/maze")
    p.add_argument("--cache-dir", default="data/maze30")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--pool-size", type=int, default=300)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    STATE["device"] = device
    STATE["side"] = 30 if args.benchmark == "maze30" else 15
    dirs = args.ckpt_dir or sorted(glob.glob("checkpoints/maze-*")
                                   + glob.glob("checkpoints/maze30-*"))
    STATE["solvers"] = load_solvers(dirs, device, STATE["side"])
    if not STATE["solvers"]:
        raise SystemExit("no maze checkpoints found; train with scripts/train_maze.py")
    STATE["judge"] = MazeJudge(side=STATE["side"])
    if args.benchmark == "maze30":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        from eval_maze30 import load_split
        q, a, rating = load_split("test", Path(args.cache_dir))
        STATE["pool"] = [{"question": q[i].tolist(), "answer": a[i].tolist(),
                          "path_len": int(rating[i])} for i in range(len(q))]
        print(f"maze pool: {len(q)} sapientinc 30x30-hard test mazes")
    else:
        STATE["pool"] = build_pool(args.data_dir, STATE["side"],
                                   n=args.pool_size)

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\n  ▸ open  http://{args.host}:{args.port}  (Ctrl-C to stop)\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MazeDiT · live solve</title>
<style>
  :root{
    --bg:#0d0f15; --panel:#181b24; --line:#333a4d; --line-bold:#77829c;
    --ink:#f2f4fa; --muted:#a6aec4; --wall:#03050b; --blank:#333b52;
    --openrv:#191e2c; --good:#5ee8a8; --bad:#ff8080; --accent:#a394ff;
  }
  *{box-sizing:border-box}
  body{margin:0;min-height:100vh;display:flex;flex-direction:column;align-items:center;
    gap:22px;padding:40px 16px;background:
      radial-gradient(900px 500px at 50% -10%, #1c2030 0%, var(--bg) 60%);
    color:var(--ink);font:15px/1.5 ui-sans-serif,system-ui,"Segoe UI",Roboto,sans-serif}
  h1{margin:0;font-size:22px;font-weight:650;letter-spacing:.2px}
  h1 span{color:var(--accent)}
  .sub{color:var(--muted);margin-top:-14px;font-size:13px}
  .board{display:grid;gap:1px;width:max-content;
    background:var(--line);
    border:3px solid var(--line-bold);border-radius:12px;overflow:hidden;
    box-shadow:0 18px 50px rgba(0,0,0,.45)}
  .cell{position:relative;display:flex;align-items:center;justify-content:center;
    background:var(--blank);font-size:clamp(7px,1.8vw,13px);font-weight:800;
    color:#fff;user-select:none;transition:background .25s}
  .cell.wall{background:var(--wall)}
  .cell.openrv{background:var(--openrv)}
  .cell.end{color:#0c0d14;background:var(--accent);z-index:1}
  .cell.pop{animation:pop .4s ease}
  .cell.bad{outline:2px solid var(--bad);outline-offset:-2px;border-radius:2px}
  @keyframes pop{0%{transform:scale(.3);opacity:0}60%{transform:scale(1.25)}100%{transform:scale(1)}}
  .controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:center}
  button{appearance:none;border:1px solid var(--line);background:#222636;color:var(--ink);
    padding:10px 18px;border-radius:10px;font-size:14px;font-weight:600;cursor:pointer;
    transition:transform .08s,background .2s,border-color .2s}
  button:hover{background:#2a2f44;border-color:var(--line-bold)}
  button:active{transform:translateY(1px)}
  button.primary{background:var(--accent);border-color:var(--accent);color:#0c0d14}
  button:disabled{opacity:.45;cursor:not-allowed}
  .speed{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px}
  select{background:#222636;color:var(--ink);border:1px solid var(--line);border-radius:8px;
    padding:5px 8px;font-size:13px;font-weight:600;cursor:pointer;max-width:220px}
  .status{min-height:24px;font-size:15px;color:var(--muted);display:flex;gap:14px;align-items:center}
  .status b{color:var(--ink);font-weight:600}
  .tag{padding:2px 10px;border-radius:999px;font-size:12px;font-weight:700}
  .tag.good{background:rgba(94,232,168,.22);color:var(--good)}
  .tag.bad{background:rgba(255,128,128,.22);color:var(--bad)}
  .legend{display:flex;gap:16px;flex-wrap:wrap;justify-content:center;color:var(--muted);font-size:13px}
  .legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px}
  .grad{display:inline-block;width:84px;height:11px;border-radius:3px;vertical-align:-1px;
    background:linear-gradient(90deg,hsl(222,62%,44%),hsl(186,72%,51%),hsl(150,82%,58%))}
</style>
</head>
<body>
  <h1>Maze<span>DiT</span> — watch it solve</h1>
  <p class="sub">masked-diffusion path finding: every open cell labeled path / off-path, most confident first</p>
  <div class="board" id="board"></div>
  <div class="controls">
    <button id="new">New maze</button>
    <button id="solve" class="primary">Solve ▸</button>
    <label class="speed">model <select id="model"></select></label>
    <label class="speed" title="confidence: fill every cell >= τ sure (adaptive steps). iterative: a fixed number of reveal steps.">
      mode
      <select id="mode">
        <option value="confidence">confidence (adaptive)</option>
        <option value="iterative">iterative (fixed)</option>
      </select>
    </label>
    <label class="speed" id="tauctl">
      τ <input id="tau" type="range" min="900" max="999" value="999" step="1">
      <b id="tauval">0.999</b>
    </label>
    <label class="speed" id="stepsctl" style="display:none">
      steps <input id="steps" type="range" min="1" max="95" value="27" step="1">
      <b id="stepsval">27</b>
    </label>
    <!-- steps max follows the current maze's blank count (set in newMaze) -->
    <label class="speed">speed
      <input id="speed" type="range" min="20" max="400" value="120" step="20">
    </label>
  </div>
  <div class="status" id="status"></div>
  <div class="legend">
    <span><i style="background:var(--wall)"></i>wall</span>
    <span><i style="background:var(--accent)"></i>start / goal</span>
    <span>path <i class="grad"></i> low&nbsp;→&nbsp;high confidence</span>
    <span><i style="background:var(--openrv)"></i>off-path</span>
    <span><i style="outline:2px solid var(--bad);outline-offset:-2px;background:transparent"></i>differs from reference path</span>
  </div>
<script>
const SIDE=__SIDE__, N=SIDE*SIDE, MODELS=__MODELS__;
const WALL=1, OPEN=2, PATH=3;
const boardEl=document.getElementById('board');
const statusEl=document.getElementById('status');
const speedEl=document.getElementById('speed');
const tauEl=document.getElementById('tau');
const stepsEl=document.getElementById('steps');
const modeEl=document.getElementById('mode');
const modelEl=document.getElementById('model');
for(const m of MODELS){const o=document.createElement('option');o.value=o.textContent=m;modelEl.appendChild(o);}
const fmtTau=()=>(tauEl.value/1000).toFixed(3);
tauEl.oninput=()=>{document.getElementById('tauval').textContent=fmtTau();};
stepsEl.oninput=()=>{document.getElementById('stepsval').textContent=stepsEl.value;};
function syncMode(){
  const adaptive=modeEl.value==='confidence';
  document.getElementById('tauctl').style.display=adaptive?'':'none';
  document.getElementById('stepsctl').style.display=adaptive?'none':'';
}
modeEl.onchange=syncMode; syncMode();
const cells=[];
for(let i=0;i<N;i++){
  const d=document.createElement('div');
  d.className='cell';
  boardEl.appendChild(d); cells.push(d);
}
function sizeBoard(){
  const avail=Math.min(window.innerWidth*0.92, 180+SIDE*24);
  const cell=Math.max(6, Math.floor((avail-(SIDE-1))/SIDE));
  boardEl.style.gridTemplateColumns=`repeat(${SIDE},${cell}px)`;
  boardEl.style.gridAutoRows=cell+'px';
}
sizeBoard();
window.addEventListener('resize',sizeBoard);
let cur=null, ends=[], animating=false;

function tint(p){
  const n=Math.max(0,Math.min(1,(p-0.6)/0.4));
  return `hsl(${Math.round(222-72*n)},${Math.round(62+20*n)}%,${Math.round(44+14*n)}%)`;
}
function setCell(i,val,{conf=null,wrong=false}={}){
  const cell=cells[i];
  cell.className='cell'; cell.style.background=''; cell.textContent=''; cell.title='';
  if(val===WALL){cell.classList.add('wall'); return;}
  if(ends.includes(i)){cell.classList.add('end'); cell.textContent=i===ends[0]?'S':'G'; return;}
  if(val===OPEN){cell.classList.add('openrv');}
  else if(val===PATH && conf!=null){cell.style.background=tint(conf);}
  else if(val===PATH){cell.style.background=tint(1);}
  if(conf!=null) cell.title='step-0 confidence '+conf.toFixed(3);
  if(wrong) cell.classList.add('bad');
}
function render(grid){
  for(let i=0;i<N;i++) setCell(i,grid[i]);
}
async function newMaze(){
  const r=await fetch('/api/puzzle'); cur=await r.json();
  ends=cur.question.map((v,i)=>v===PATH?i:-1).filter(i=>i>=0);
  render(cur.question);
  const blanks=cur.question.filter(v=>v===0).length;
  stepsEl.max=blanks;
  if(parseInt(stepsEl.value)>blanks){stepsEl.value=blanks;stepsEl.oninput();}
  statusEl.innerHTML=`<span>path length <b>${cur.path_len}</b> · <b>${blanks}</b> blanks</span>`;
}
function sleep(ms){return new Promise(r=>setTimeout(r,ms));}

async function solve(){
  if(animating||!cur) return;
  animating=true; toggle(true);
  statusEl.innerHTML='<span>thinking…</span>';
  const adaptive=modeEl.value==='confidence';
  const body={question:cur.question,model:modelEl.value};
  if(adaptive) body.tau=tauEl.value/1000; else body.steps=parseInt(stepsEl.value);
  const r=await fetch('/api/solve',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const res=await r.json();
  if(res.error){statusEl.innerHTML=`<span class="tag bad">error: ${res.error}</span>`;animating=false;toggle(false);return;}
  const {trace,conf}=res;
  let prev=trace[0].slice();
  render(prev);
  for(let s=1;s<trace.length;s++){
    const g=trace[s];
    for(let i=0;i<N;i++){
      if(g[i]!==prev[i]){
        const wrong=cur.answer && g[i]!==cur.answer[i];
        setCell(i,g[i],{conf:conf[i],wrong});
        const cell=cells[i];
        cell.classList.remove('pop'); void cell.offsetWidth; cell.classList.add('pop');
      }
    }
    prev=g.slice();
    statusEl.innerHTML=`<span>step <b>${s}</b>/${trace.length}</span>`;
    await sleep(parseInt(speedEl.value));
  }
  const tag=res.valid?'<span class="tag good">✓ valid path</span>'
                     :'<span class="tag bad">✗ not a valid path</span>';
  const how=adaptive?`τ=${fmtTau()}`:'fixed';
  statusEl.innerHTML=`<span>done in <b>${res.steps}</b> steps (${how}, ${modelEl.value})</span> ${tag}`;
  animating=false; toggle(false);
}
function toggle(on){document.getElementById('new').disabled=on;document.getElementById('solve').disabled=on;}
document.getElementById('new').onclick=()=>{if(!animating)newMaze();};
document.getElementById('solve').onclick=solve;
newMaze();
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()
