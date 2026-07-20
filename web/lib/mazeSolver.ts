// In-browser maze GridDiT: ONNX forward pass + the confidence-first decode loop,
// ported from src/nonet/pipeline.py::SudokuSolver.solve (batch size 1, greedy),
// with the validity check ported from src/nonet/maze.py::MazeJudge.
//
// Same recipe as the Sudoku demo, different vocabulary: instead of 9 digits the
// model emits 3 classes per cell — wall / open / path — and labels *every* open
// cell as on- or off-path. It never traces a route.

import type { InferenceSession, Tensor } from 'onnxruntime-web';

const BASE = process.env.NEXT_PUBLIC_BASE_PATH || '';

export const SIDE = 30;
export const N = SIDE * SIDE;
const C = 3; // classes: wall / open / path

// token values, matching src/nonet/maze.py
export const MASK = 0;
export const WALL = 1;
export const OPEN = 2;
export const PATH = 3;

let sessionPromise: Promise<InferenceSession> | null = null;

/** Load (once) the onnxruntime-web session. Dynamic import keeps ORT out of SSR. */
export function loadMazeModel(): Promise<InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import('onnxruntime-web');
      // GitHub Pages isn't cross-origin isolated, so no SharedArrayBuffer/threads.
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths =
        'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
      return ort.InferenceSession.create(`${BASE}/maze_dit.onnx`, {
        executionProviders: ['wasm'],
      });
    })();
  }
  return sessionPromise;
}

/** One denoiser pass: board (900 tokens, 0=blank) + time t -> per-cell logits (900x3). */
async function forward(
  session: InferenceSession,
  board: number[],
  t: number,
): Promise<Float32Array> {
  const ort = await import('onnxruntime-web');
  const boardT: Tensor = new ort.Tensor(
    'int64',
    BigInt64Array.from(board, (v) => BigInt(v)),
    [1, N],
  );
  const tT: Tensor = new ort.Tensor('float32', Float32Array.from([t]), [1]);
  const out = await session.run({ board: boardT, t: tT });
  return out.logits.data as Float32Array;
}

/** Softmax over a cell's 3 logits -> {token 1..3 argmax, max probability}. */
function cellPred(logits: Float32Array, i: number): { token: number; conf: number } {
  let max = -Infinity;
  let arg = 0;
  for (let c = 0; c < C; c++) {
    const v = logits[i * C + c];
    if (v > max) {
      max = v;
      arg = c;
    }
  }
  let sum = 0;
  for (let c = 0; c < C; c++) sum += Math.exp(logits[i * C + c] - max);
  return { token: arg + 1, conf: 1 / sum }; // class 0..2 -> token 1..3
}

export type MazeFrame = {
  grid: number[]; // 900 tokens, 0 = still unlabeled
  conf: number[]; // step-0 confidence per cell, 0 for givens (drives tinting)
  given: boolean[]; // walls + endpoints, never overwritten
  step: number; // reveal steps taken so far
  done: boolean; // decode loop finished
  valid: boolean; // PATH cells form a simple path between the endpoints
  shortest: boolean; // ...and its length equals the BFS optimum
  pathLen: number; // number of PATH cells in the current grid
};

/**
 * Decode generator. Yields a frame after the initial board and after every
 * reveal step, labelling every still-masked cell the model is >= tau sure of
 * (adaptive count, always >= 1 so it makes progress).
 */
export async function* solveMaze(
  session: InferenceSession,
  question: number[],
  opts: { tau: number; optimal: number },
): AsyncGenerator<MazeFrame> {
  const { tau, optimal } = opts;
  const grid = [...question];
  const given = question.map((v) => v !== MASK);
  const nBlank = given.filter((g) => !g).length;
  let initConf = new Array(N).fill(0);

  const frameOf = (step: number, done: boolean): MazeFrame => {
    const valid = done && isValidPath(grid, question);
    const pathLen = grid.reduce((a, v) => a + (v === PATH ? 1 : 0), 0);
    return {
      grid: [...grid],
      conf: initConf,
      given,
      step,
      done,
      valid,
      shortest: valid && pathLen === optimal,
      pathLen,
    };
  };

  yield frameOf(0, false);
  if (nBlank === 0) {
    yield frameOf(0, true);
    return;
  }

  for (let step = 0; step < N; step++) {
    const isMask = grid.map((v) => v === MASK);
    const numMask = isMask.reduce((a, m) => a + (m ? 1 : 0), 0);
    if (numMask === 0) break;

    // linear-schedule conditioning: t = the board's actual masked fraction
    const t = Math.min(Math.max(numMask / nBlank, 0), 1);
    const logits = await forward(session, grid, t);

    const conf = new Array(N).fill(-1);
    const pred = new Array(N).fill(0);
    for (let i = 0; i < N; i++) {
      if (!isMask[i]) continue; // only rank/fill masked cells
      const { token, conf: c } = cellPred(logits, i);
      conf[i] = c;
      pred[i] = token;
    }
    if (step === 0) initConf = conf.map((c) => Math.max(c, 0)); // givens (-1) -> 0

    let k = 0;
    for (let i = 0; i < N; i++) if (isMask[i] && conf[i] >= tau) k++;
    k = Math.max(k, 1); // always make progress

    const order = grid
      .map((_, i) => i)
      .filter((i) => isMask[i])
      .sort((a, b) => conf[b] - conf[a]);
    for (let j = 0; j < k && j < order.length; j++) grid[order[j]] = pred[order[j]];

    const done = grid.every((v) => v !== MASK);
    yield frameOf(step + 1, done);
    if (done) return;
  }
}

/**
 * TS port of MazeJudge.is_valid: the prediction agrees with every given cell,
 * labels every blank OPEN or PATH, invents no walls, and its PATH cells form a
 * *simple* path between the two given endpoints — endpoints with exactly one
 * PATH neighbor, interior cells exactly two, and the whole set connected.
 */
export function isValidPath(grid: number[], question: number[]): boolean {
  for (let i = 0; i < N; i++) {
    const q = question[i];
    const v = grid[i];
    if (q !== MASK && v !== q) return false; // disagrees with a given
    if (v !== OPEN && v !== PATH && v !== WALL) return false; // still unlabeled
    if ((v === WALL) !== (q === WALL)) return false; // invented / erased a wall
  }

  const isPath = (i: number) => grid[i] === PATH;
  const neighbors = (i: number) => {
    const r = Math.floor(i / SIDE);
    const c = i % SIDE;
    const out: number[] = [];
    if (r > 0) out.push(i - SIDE);
    if (r < SIDE - 1) out.push(i + SIDE);
    if (c > 0) out.push(i - 1);
    if (c < SIDE - 1) out.push(i + 1);
    return out;
  };

  const ends: number[] = [];
  for (let i = 0; i < N; i++) if (question[i] === PATH) ends.push(i);
  if (ends.length !== 2) return false;

  // degree: 1 at the endpoints, 2 everywhere else on the path
  let nPath = 0;
  for (let i = 0; i < N; i++) {
    if (!isPath(i)) continue;
    nPath++;
    const deg = neighbors(i).filter(isPath).length;
    if (deg !== (question[i] === PATH ? 1 : 2)) return false;
  }

  // connectivity: flood-fill from one endpoint must reach every PATH cell
  const seen = new Uint8Array(N);
  const stack = [ends[0]];
  seen[ends[0]] = 1;
  let reached = 0;
  while (stack.length) {
    const i = stack.pop()!;
    reached++;
    for (const j of neighbors(i)) {
      if (!seen[j] && isPath(j)) {
        seen[j] = 1;
        stack.push(j);
      }
    }
  }
  return reached === nPath;
}

/**
 * Shortest S->G distance in cells, by BFS on the question grid alone — the
 * reference answer is never consulted, so "provably shortest" is checkable
 * client-side. Returns 0 if the goal is unreachable.
 */
export function bfsOptimal(question: number[]): number {
  const ends: number[] = [];
  for (let i = 0; i < N; i++) if (question[i] === PATH) ends.push(i);
  if (ends.length !== 2) return 0;
  const [start, goal] = ends;
  const dist = new Int32Array(N).fill(-1);
  dist[start] = 1;
  const queue = [start];
  for (let h = 0; h < queue.length; h++) {
    const i = queue[h];
    if (i === goal) return dist[i];
    const r = Math.floor(i / SIDE);
    const c = i % SIDE;
    const nb: number[] = [];
    if (r > 0) nb.push(i - SIDE);
    if (r < SIDE - 1) nb.push(i + SIDE);
    if (c > 0) nb.push(i - 1);
    if (c < SIDE - 1) nb.push(i + 1);
    for (const j of nb) {
      if (dist[j] === -1 && question[j] !== WALL) {
        dist[j] = dist[i] + 1;
        queue.push(j);
      }
    }
  }
  return 0;
}
