'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import {
  MASK,
  PATH,
  SIDE,
  WALL,
  bfsOptimal,
  loadMazeModel,
  solveMaze,
  type MazeFrame,
} from '@/lib/mazeSolver';

const BASE = process.env.NEXT_PUBLIC_BASE_PATH || '';

type Maze = { question: string; answer: string; optimal: number };

// blue (unsure) -> green (sure), matching the Sudoku demo's ramp
function tint(p: number): string {
  const n = Math.min(Math.max((p - 0.6) / 0.4, 0), 1);
  return `hsl(${222 - 72 * n} ${62 + 20 * n}% ${44 + 14 * n}%)`;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export default function MazePage() {
  const [mazes, setMazes] = useState<Maze[]>([]);
  const [maze, setMaze] = useState<Maze | null>(null);
  const [frame, setFrame] = useState<MazeFrame | null>(null);
  const [tau1000, setTau1000] = useState(999);
  const [delay, setDelay] = useState(120);
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState('loading model…');
  const [ready, setReady] = useState(false);
  const [showRef, setShowRef] = useState(false);

  const runId = useRef(0);
  const delayRef = useRef(delay);
  delayRef.current = delay;

  useEffect(() => {
    let alive = true;
    fetch(`${BASE}/mazes.json`)
      .then((r) => r.json())
      .then((m: Maze[]) => {
        if (!alive) return;
        setMazes(m);
        setMaze(m[Math.floor(Math.random() * m.length)]);
      });
    loadMazeModel()
      .then(() => alive && (setReady(true), setStatus('ready — press Solve')))
      .catch((e) => alive && setStatus(`failed to load model: ${e}`));
    return () => {
      alive = false;
    };
  }, []);

  const question = maze ? maze.question.split('').map(Number) : null;

  const newMaze = () => {
    if (!mazes.length) return;
    let m = mazes[Math.floor(Math.random() * mazes.length)];
    while (mazes.length > 1 && m.question === maze?.question) {
      m = mazes[Math.floor(Math.random() * mazes.length)];
    }
    runId.current++;
    setRunning(false);
    setFrame(null);
    setShowRef(false);
    setMaze(m);
    setStatus(ready ? 'ready — press Solve' : status);
  };

  const run = useCallback(async () => {
    if (!ready || running || !question || !maze) return;
    const id = ++runId.current;
    setRunning(true);
    setShowRef(false);
    setStatus('labelling cells…');
    const session = await loadMazeModel();
    // recomputed in the browser, so the verdict never trusts the bundled answer
    const optimal = bfsOptimal(question);
    let last: MazeFrame | null = null;
    for await (const f of solveMaze(session, question, { tau: tau1000 / 1000, optimal })) {
      if (runId.current !== id) return; // superseded
      last = f;
      setFrame(f);
      await sleep(delayRef.current);
    }
    if (runId.current !== id) return;
    setRunning(false);
    if (last) {
      const steps = `${last.step} step${last.step === 1 ? '' : 's'}`;
      setStatus(
        last.shortest
          ? `✓ valid and provably shortest — ${last.pathLen} cells in ${steps}`
          : last.valid
            ? `~ valid path but ${last.pathLen - optimal} cells too long (optimum ${optimal}) — ${steps}`
            : `✗ not a simple S→G path — ${steps}`,
      );
    }
  }, [ready, running, question, maze, tau1000]);

  const optimal = question ? bfsOptimal(question) : 0;

  return (
    <div className="wrap">
      <header>
        <h1>MazeDiT</h1>
        <p>
          The same recipe as the Sudoku solver — <strong>masked discrete diffusion</strong>,
          confidence-first decoding, a small DiT — pointed at 30×30 mazes. A{' '}
          <strong>1.38M-parameter</strong> model labels <em>every</em> open cell as on- or
          off-path, most confident first. It never traces a route. Running entirely in your
          browser via ONNX.
        </p>
        <div className="links">
          <a href={`${BASE}/`}>← Sudoku demo</a>
          <a href="https://github.com/tchauffi/nonet">GitHub</a>
          <a href="https://huggingface.co/tchauffi/maze-dit">Model on 🤗 Hub</a>
          <a href="https://huggingface.co/datasets/sapientinc/maze-30x30-hard-1k">Dataset</a>
        </div>
      </header>

      <section className="note">
        Shortest paths on these mazes are <strong>massively non-unique</strong> — a median of
        ~10<sup>7</sup> distinct optimal routes each. So matching the dataset&apos;s reference
        answer would grade <em>tie-break mimicry</em>, not solving. The verdict below instead
        checks that the path is a valid simple S→G route <em>and</em> that its length equals the
        BFS optimum — both computed in your browser from the maze alone, never from the answer.
      </section>

      <div className="layout mazelayout">
        <div className="boardcol">
          <MazeBoard frame={frame} question={question} answer={maze?.answer} showRef={showRef} />
        </div>

        <div className="panel">
          <div className="field">
            <label>
              confidence threshold τ = <span className="val">{(tau1000 / 1000).toFixed(3)}</span>
            </label>
            <input
              type="range"
              min={900}
              max={999}
              value={tau1000}
              onChange={(e) => setTau1000(+e.target.value)}
              disabled={running}
            />
          </div>

          <div className="field">
            <label>
              animation delay = <span className="val">{delay} ms</span>
            </label>
            <input
              type="range"
              min={0}
              max={400}
              step={20}
              value={delay}
              onChange={(e) => setDelay(+e.target.value)}
            />
          </div>

          <div className="row">
            <button className="btn primary" onClick={run} disabled={!ready || running}>
              {running ? 'solving…' : 'Solve'}
            </button>
          </div>
          <div className="row">
            <button className="btn" onClick={newMaze} disabled={running || !mazes.length}>
              New maze
            </button>
            <button
              className="btn"
              onClick={() => setShowRef((s) => !s)}
              disabled={running || !maze}
              title="outline the dataset's reference path"
            >
              {showRef ? 'Hide reference' : 'Reference'}
            </button>
          </div>

          <div className="status">
            {status}
            {optimal > 0 && <span> · optimum {optimal} cells</span>}
          </div>

          <div className="legend">
            model confidence (step 0)
            <div className="bar" />
            <div className="ends">
              <span>unsure</span>
              <span>sure</span>
            </div>
          </div>

          <div className="legend mazekey">
            <span>
              <i className="sw wall" /> wall
            </span>
            <span>
              <i className="sw todo" /> unlabeled
            </span>
            <span>
              <i className="sw off" /> off-path
            </span>
            <span>
              <i className="sw end" /> start / goal
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

function MazeBoard({
  frame,
  question,
  answer,
  showRef,
}: {
  frame: MazeFrame | null;
  question: number[] | null;
  answer?: string;
  showRef: boolean;
}) {
  if (!question) return <div className="maze loading">loading mazes…</div>;
  const grid = frame ? frame.grid : question;
  const conf = frame ? frame.conf : null;
  const ref = showRef && answer ? answer.split('').map(Number) : null;

  return (
    <div className="maze">
      {grid.map((v, i) => {
        const q = question[i];
        const cls = ['mcell'];
        const style: React.CSSProperties = {};

        if (q === WALL) cls.push('wall');
        else if (q === PATH) cls.push('end');
        else if (v === MASK) cls.push('todo');
        else if (v === PATH) style.background = tint(conf ? conf[i] : 1);
        else cls.push('off');

        if (ref && ref[i] === PATH && q === MASK) cls.push('ref');

        return (
          <div key={i} className={cls.join(' ')} style={style}>
            {q === PATH ? (i === question.indexOf(PATH) ? 'S' : 'G') : ''}
          </div>
        );
      })}
    </div>
  );
}
