// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
//
// Idea (the lateral angle): branch on whole LINE PLACEMENTS, not single cells.
// A nonogram line's clue admits a set of placements; pick the line with the fewest
// placements and try each placement in turn, propagating after every step. One
// placement fixes a whole line at once, so propagation cascades far harder than
// single-cell guessing (the house baseline guesses one cell at a time, never
// nested). Placements are tried in an order scored by a cross-line likelihood:
// a placement earns credit for every filled cell its crossing line "wants"
// filled, so the planted grid's placements tend to come first -- and any grid
// satisfying every clue scores full points, so finding one fast is all that
// matters. A bounded probe (try both values of the branch line's unknown cells)
// is used only when placement branching stalls.
//
// Determinism: every budget is counted in line solves, never the wall clock.
// No Date, no Math.random, no environment reads: two runs write identical bytes.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt;
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories, as the kit's starter does.)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- parsing

function parsePuzzle(text: string) {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined) => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------- line solver
//
// solveLine(cells, clue, out, fwd, bwd): exact line solve. Writes into `out`
// every cell all consistent placements agree on (UNKNOWN where they disagree)
// and returns false when no placement fits. fwd/bwd are scratch arrays of
// (k+1)*(L+1) and (k+1)*(L+2) bytes, reused across calls.

function solveLine(
  cells: Int8Array,
  clue: number[],
  out: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
): boolean {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  // emptyBefore[i]: EMPTY cells in [0, i); filledBefore[i]: FILLED cells in [0, i).
  // Kept in scratch passed via fwd/bwd tails? Use local Int32Arrays allocated per call
  // is too slow; instead compute prefix counts into two reusable module-level arrays.
  return solveLineInner(cells, clue, out, fwd, bwd, L, k, W1, W2);
}

// Scratch prefix arrays, grown on demand (single-threaded, reused everywhere).
let prefE = new Int32Array(128);
let prefF = new Int32Array(128);
function ensurePref(n: number) {
  if (prefE.length < n + 1) {
    prefE = new Int32Array(n + 64);
    prefF = new Int32Array(n + 64);
  }
}

function solveLineInner(
  cells: Int8Array,
  clue: number[],
  out: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
  L: number,
  k: number,
  W1: number,
  W2: number,
): boolean {
  ensurePref(L);
  // Fresh zeroed tables every call (the arrays are reused across calls, and
  // the DP reads edge cells fwd[j][0] / bwd[j][L] that the loops never write:
  // stale values there would invent placements that do not exist).
  fwd.fill(0);
  bwd.fill(0);
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => prefE[b] - prefE[a] === 0;
  const noFilled = (a: number, b: number) => prefF[b] - prefF[a] === 0;

  // fwd[j*W1+i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j*W2+i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // canEmpty[c]: some placement leaves c empty.
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    out[c] = e ? UNKNOWN : FILLED;
  }
  // canFill via block placements: for each block j and start s, mark [s, s+len).
  // Use a difference array in the first L cells of bwd's scratch? bwd is (k+1)*(L+2);
  // reuse prefF as the diff array (it is rebuilt at the top of every call).
  const diff = prefF;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const f = run > 0;
    const e = out[c] !== FILLED; // UNKNOWN here means "can be empty" (FILLED cells already set)
    if (!f && !e) return false;
    if (cells[c] === FILLED) {
      out[c] = FILLED;
    } else {
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
  }
  return true;
}

// ---------------------------------------------------------------- puzzle state

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

class Solver {
  p: Puzzle;
  W: number;
  H: number;
  work = 0; // line solves spent
  budget: number;
  out = false; // budget exhausted
  // Scratch, allocated once per puzzle, reused by every line solve.
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  // Placement enumeration scratch.
  placeBuf: Int8Array; // current placement being built, length max(W,H)
  placeList: Int8Array[] = [];
  placeCap = 0;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.budget = budget;
    const L = Math.max(this.W, this.H);
    const k = Math.max(
      ...p.rows.map((r) => r.length),
      ...p.cols.map((r) => r.length),
    );
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.fwd = new Uint8Array((k + 1) * (L + 1));
    this.bwd = new Uint8Array((k + 1) * (L + 2));
    this.placeBuf = new Int8Array(L);
  }

  tick(n = 1): boolean {
    this.work += n;
    if (this.work > this.budget) {
      this.out = true;
      return false;
    }
    return true;
  }

  // Propagate to a fixed point. grid changed in place. Returns 'solved' | 'stuck' | 'contradiction'.
  // dirtyRows/dirtyCols restrict the first pass; null = all lines.
  propagate(grid: Int8Array, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null): string {
    const { W, H, p } = this;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          // A line that just became full must already match its clue, else prune now.
          if (!lineMatches(grid, y * W, 1, W, p.rows[y]!)) return 'contradiction';
          continue;
        }
        if (!this.tick()) return 'stuck';
        if (!solveLine(this.rowBuf, p.rows[y]!, this.rowOut, this.fwd, this.bwd)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) {
          if (!lineMatches(grid, x, W, H, p.cols[x]!)) return 'contradiction';
          continue;
        }
        if (!this.tick()) return 'stuck';
        if (!solveLine(this.colBuf, p.cols[x]!, this.colOut, this.fwd, this.bwd)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { W, H, p } = this;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(grid, y * W, 1, W, p.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatches(grid, x, W, H, p.cols[x]!)) return false;
    }
    return true;
  }

  // Enumerate placements of `cells` (length L) against `clue`, at most `cap`.
  // Returns the placement list (each a fresh Int8Array of FILLED/EMPTY), or null
  // when more than `cap` placements exist. `cells` holds the current partial line.
  enumerate(cells: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    this.placeList = [];
    this.placeCap = cap;
    const L = cells.length;
    const k = clue.length;
    // Quick feasibility: minimum span.
    let span = 0;
    for (const b of clue) span += b;
    if (k > 0) span += k - 1;
    if (span > L) return [];
    // Recursive placement of blocks; prefE/prefF give noEmpty/noFilled over `cells`.
    ensurePref(L);
    prefE[0] = 0;
    prefF[0] = 0;
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number) => prefE[b]! - prefE[a]! === 0;
    const noFilled = (a: number, b: number) => prefF[b]! - prefF[a]! === 0;
    const buf = this.placeBuf;
    for (let i = 0; i < L; i++) buf[i] = EMPTY;
    let over = false;
    const rec = (j: number, pos: number): void => {
      if (over) return;
      if (j === k) {
        // Tail must hold no FILLED. pos can be L+1 when the last block ends
        // exactly at the line's end: clamp, there is no cell past L.
        if (!noFilled(pos > L ? L : pos, L)) return;
        this.placeList.push(buf.slice(0, L));
        if (this.placeList.length > cap) over = true;
        return;
      }
      const len = clue[j]!;
      // Remaining blocks' minimum span after this one.
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
      for (let s = pos; s + len + rest <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        if (s > pos && cells[s - 1] === FILLED) continue; // separator would cover a FILLED cell
        if (s + len < L && cells[s + len] === FILLED) continue; // separator after the block
        if (!noFilled(pos, s)) continue; // gap before this block must hold no FILLED
        for (let i = 0; i < len; i++) buf[s + i] = FILLED;
        const save = buf[s + len]; // separator cell stays EMPTY (already is)
        void save;
        rec(j + 1, s + len + 1);
        for (let i = 0; i < len; i++) buf[s + i] = EMPTY;
        if (over) return;
      }
    };
    rec(0, 0);
    return over ? null : this.placeList;
  }

  // Count a line's placements, saturating at cap+1 (DP, O(k*L); far cheaper
  // than enumerating them). Returns a number in [0, cap+1].
  countPlacements(cells: Int8Array, clue: number[], cap: number): number {
    const L = cells.length;
    const k = clue.length;
    const W1 = L + 1;
    const F = new Float64Array((k + 1) * W1);
    const sat = cap + 1;
    // F[0][i]: 1 when [0, i) holds no FILLED cell.
    let seenFilled = false;
    for (let i = 0; i <= L; i++) {
      if (i > 0 && cells[i - 1] === FILLED) seenFilled = true;
      F[i] = seenFilled ? 0 : 1;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = F[base + i - 1]! * (cells[i - 1] === FILLED ? 0 : 1);
        const s = i - len;
        if (s >= 0) {
          let ok = true;
          for (let t = s; t < i; t++) if (cells[t] === EMPTY) ok = false;
          if (ok) {
            const left = s === 0 ? F[prev]! : F[prev + s - 1]! * (cells[s - 1] === FILLED ? 0 : 1);
            v += left;
          }
        }
        F[base + i] = v > sat ? sat : v;
      }
    }
    return F[k * W1 + L]!;
  }

  // Pick the branch line: the row or column with the fewest placements (> 1).
  // Placement counts come from the saturating DP; only the best line is
  // enumerated. Returns {isRow, index, placements} or null when no line has
  // few placements.
  chooseBranch(grid: Int8Array, cap: number): { isRow: boolean; index: number; placements: Int8Array[] } | null {
    const { W, H, p } = this;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      rowUnk[y] = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      colUnk[x] = n;
    }
    const order = (counts: Int32Array) => {
      const idx = [...counts.keys()].filter((i) => counts[i]! > 0);
      idx.sort((a, b) => counts[a]! - counts[b]!);
      return idx.slice(0, 10);
    };
    let best: { isRow: boolean; index: number; count: number } | null = null;
    const consider = (isRow: boolean, index: number, count: number) => {
      if (count === 0) {
        best = { isRow, index, count: 0 };
        return true; // contradiction marker: stop scanning
      }
      if (count > 1 && count <= cap && (best === null || count < best.count)) {
        best = { isRow, index, count };
        return best.count === 2;
      }
      return false;
    };
    for (const y of order(rowUnk)) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
      this.work += 1;
      const c = this.countPlacements(this.rowBuf.subarray(0, W), p.rows[y]!, cap);
      if (consider(true, y, c)) break;
    }
    if (best !== null && best.count === 0) {
      return { isRow: best.isRow, index: best.index, placements: [] };
    }
    if (best === null || best.count > 2) {
      for (const x of order(colUnk)) {
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
        this.work += 1;
        const c = this.countPlacements(this.colBuf.subarray(0, H), p.cols[x]!, cap);
        if (consider(false, x, c)) break;
      }
    }
    if (best === null) return null;
    if (best.count === 0) return { isRow: best.isRow, index: best.index, placements: [] };
    // Enumerate only the winning line.
    if (best.isRow) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[best.index * W + x]!;
      const pl = this.enumerate(this.rowBuf.subarray(0, W), p.rows[best.index]!, cap);
      this.work += pl === null ? cap : pl.length;
      if (pl === null || pl.length === 0) return { isRow: true, index: best.index, placements: [] };
      return { isRow: true, index: best.index, placements: pl };
    }
    for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + best.index]!;
    const pl = this.enumerate(this.colBuf.subarray(0, H), p.cols[best.index]!, cap);
    this.work += pl === null ? cap : pl.length;
    if (pl === null || pl.length === 0) return { isRow: false, index: best.index, placements: [] };
    return { isRow: false, index: best.index, placements: pl };
  }

  // Score a placement by its cross-line likelihood, using precomputed
  // per-crossing-line log weights (O(line length), not O(area)).
  placementScoreFast(placement: Int8Array, logF: Float64Array, logE: Float64Array): number {
    let s = 0;
    for (let i = 0; i < placement.length; i++) s += placement[i] === FILLED ? logF[i]! : logE[i]!;
    return s;
  }

  // Per-crossing-line log weights for a branch line: logF[i]/logE[i] are
  // log q / log (1-q) where q is the crossing line's unplaced fill over its
  // unknown cells (clamped). Cells already known in the branch line get 0
  // (they contribute nothing to the ordering).
  branchWeights(isRow: boolean, index: number, grid: Int8Array): { logF: Float64Array; logE: Float64Array } {
    const { W, H, p } = this;
    const n = isRow ? W : H;
    const logF = new Float64Array(n);
    const logE = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const clue = isRow ? p.cols[i]! : p.rows[i]!;
      let fill = 0;
      for (const b of clue) fill += b;
      let known = 0;
      let unk = 0;
      if (isRow) {
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + i]!;
          if (v === FILLED) known++;
          else if (v === UNKNOWN) unk++;
        }
      } else {
        // Crossing lines are the rows: row i's fill/known/unknown.
        for (let x = 0; x < W; x++) {
          const v = grid[i * W + x]!;
          if (v === FILLED) known++;
          else if (v === UNKNOWN) unk++;
        }
      }
      const q0 = unk > 0 ? (fill - known) / unk : 0.5;
      const q = q0 < 0.02 ? 0.02 : q0 > 0.98 ? 0.98 : q0;
      logF[i] = Math.log(q);
      logE[i] = Math.log(1 - q);
    }
    return { logF, logE };
  }

  // One trial: `grid` with `cell` set to `value`, propagated from just that
  // cell's row and column (the rest is at a fixed point). Returns the copy
  // and its status.
  trialPropagate(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: string } {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[(cell / this.W) | 0] = 1;
    dc[cell % this.W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Bounded probe of the branch line's unknown cells: try both values with
  // propagation on copies; a value that contradicts is ruled out, cells both
  // trials agree on are set. Returns 'solved' | 'stuck' | 'contradiction'.
  // Only runs when the budget allows; `cellBudget` caps the cells tried.
  probe(grid: Int8Array, isRow: boolean, index: number, cellBudget: number): string {
    const { W, H } = this;
    let tried = 0;
    const unkAtEntry = countUnknown(grid);
    for (let pass = 0; ; pass++) { // until a full pass moves nothing
      let moved = false;
      const cells: number[] = [];
      if (isRow) {
        for (let x = 0; x < W; x++) if (grid[index * W + x] === UNKNOWN) cells.push(index * W + x);
      } else {
        for (let y = 0; y < H; y++) if (grid[y * W + index] === UNKNOWN) cells.push(y * W + index);
      }
      for (const cell of cells) {
        if (tried >= cellBudget || this.out) return 'stuck';
        tried++;
        const { grid: gA, status: sA } = this.trialPropagate(grid, cell, FILLED);
        if (sA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        const { grid: gB, status: sB } = this.trialPropagate(grid, cell, EMPTY);
        if (sB === 'solved') {
          grid.set(gB);
          return 'solved';
        }
        if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
        if (sA === 'contradiction') {

          grid.set(gB);

          moved = true;
        } else if (sB === 'contradiction') {

          grid.set(gA);

          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
              grid[i] = gA[i]!;
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            const s = this.propagate(grid, null, null);
            if (s !== 'stuck') return s;
          }
        }
        // Early abort: probing is unproductive on this puzzle (no cell settled
        // after a fair number of trials) -- save the budget for other moves.
        if (tried >= 80 && countUnknown(grid) === unkAtEntry) return 'stuck';
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // The unknown cell to branch on (single-cell fallback): the first unknown
  // cell of the line with the fewest unknown cells.
  branchCell(grid: Int8Array): number {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Full probe: every unknown cell tried both ways with propagation; a value
  // that contradicts is ruled out, cells both trials agree on are set.
  // Bounded by `cellBudget` trials and the work budget. Cells are tried in
  // order of increasing (row unknowns + column unknowns), so the tightest
  // cells go first. Returns a status.
  probeAll(grid: Int8Array, cellBudget: number): string {
    const { W, H } = this;
    // Order unknown cells by tightness of their row+column.
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      rowUnk[y] = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      colUnk[x] = n;
    }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => rowUnk[(a / W) | 0]! + colUnk[a % W]! - (rowUnk[(b / W) | 0]! + colUnk[b % W]!));
    let tried = 0;
    const unkAtEntry = cells.length; // unknown cells when the probe started
    for (let pass = 0; ; pass++) { // until a full pass moves nothing
      let moved = false;
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (tried >= cellBudget || this.out) return 'stuck';
        tried++;
        const { grid: gA, status: sA } = this.trialPropagate(grid, cell, FILLED);
        if (sA === 'solved') {
          grid.set(gA);
          return 'solved';
        }
        const { grid: gB, status: sB } = this.trialPropagate(grid, cell, EMPTY);
        if (sB === 'solved') {
          grid.set(gB);
          return 'solved';
        }
        if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
        if (sA === 'contradiction') {

          grid.set(gB);

          moved = true;
        } else if (sB === 'contradiction') {

          grid.set(gA);

          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
              grid[i] = gA[i]!;
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            const s = this.propagate(grid, null, null);
            if (s !== 'stuck') return s;
          }
        }
        // Early abort: probing is unproductive on this puzzle (no cell settled
        // after a fair number of trials) -- save the budget for other moves.
        if (tried >= 80 && countUnknown(grid) === unkAtEntry) return 'stuck';
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Depth-first search. Returns a solved grid, or null (contradiction or budget out).
  // dr/dc seed the propagation with just the lines the parent changed (the
  // rest of the grid is already at a fixed point); null means all lines.
  dfs(grid: Int8Array, depth: number, dr: Uint8Array | null = null, dc: Uint8Array | null = null): Int8Array | null {
    const status = this.propagate(grid, dr, dc);
    if (this.out) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    // Stuck: branch on the line with the fewest placements.
    const branch = this.chooseBranch(grid, 48);
    if (branch === null) {
      // No line has few placements: probe the whole grid (bounded), then fall
      // back to single-cell branching (the regime where line solving and
      // probing settle almost nothing and only search moves).
      let unkBefore = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkBefore++;
      if (depth < 4 && unkBefore > 0) {
        const ps = this.probeAll(grid, 100000); // full pass; early abort guards unproductive puzzles
        if (ps === 'solved') return grid;
        if (ps === 'contradiction') return null;
        if (this.out) return null;
        let unkAfter = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkAfter++;
        if (unkAfter === 0) return this.verify(grid) ? grid : null;
        if (unkAfter < unkBefore) return this.dfs(grid, depth + 1); // probe moved: re-pick the branch
        // Probe settled nothing at the root: this puzzle is in the regime
        // where single-cell search cannot move either (every trial is
        // consistent both ways). Give up instead of burning the budget on
        // a cell-branching tree that cannot finish.
        if (depth === 0) return null;
      }
      const cell = this.branchCell(grid);
      if (cell < 0) return null;
      for (const v of [FILLED, EMPTY]) {
        if (this.out) return null;
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(this.H);
        const dc = new Uint8Array(this.W);
        dr[(cell / this.W) | 0] = 1;
        dc[cell % this.W] = 1;
        const r = this.dfs(g, depth + 1, dr, dc);
        if (r !== null) return r;
      }
      return null;
    }
    if (branch.placements.length === 0) return null; // contradiction
    if (branch.placements.length === 1) {
      // Should have been forced by propagation; apply and continue.
      const { dr, dc } = this.seedForPlacement(grid, branch.isRow, branch.index, branch.placements[0]!);
      this.applyPlacement(grid, branch.isRow, branch.index, branch.placements[0]!);
      return this.dfs(grid, depth + 1, dr, dc);
    }
    // If the branch line is wide open (many placements), probe it first to narrow down.
    if (branch.placements.length >= 12 && depth < 6) {
      let unkBefore = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkBefore++;
      const ps = this.probe(grid, branch.isRow, branch.index, 24);
      if (ps === 'solved') return grid;
      if (ps === 'contradiction') return null;
      if (this.out) return null;
      let unkAfter = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unkAfter++;
      if (unkAfter < unkBefore) return this.dfs(grid, depth + 1); // probe moved: re-pick the branch
    }
    // Order placements by cross-line likelihood, best first.
    const { logF, logE } = this.branchWeights(branch.isRow, branch.index, grid);
    const scored = branch.placements.map((pl) => ({ pl, s: this.placementScoreFast(pl, logF, logE) }));
    scored.sort((a, b) => b.s - a.s);
    for (const { pl } of scored) {
      if (this.out) return null;
      const g = grid.slice();
      const { dr, dc } = this.seedForPlacement(grid, branch.isRow, branch.index, pl);
      this.applyPlacement(g, branch.isRow, branch.index, pl);
      const r = this.dfs(g, depth + 1, dr, dc);
      if (r !== null) return r;
    }
    return null;
  }

  // Dirty seeds for a placement applied to `grid`: the placed line itself plus
  // the crossing lines of the cells the placement actually changes.
  seedForPlacement(grid: Int8Array, isRow: boolean, index: number, placement: Int8Array): { dr: Uint8Array; dc: Uint8Array } {
    const { W, H } = this;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    if (isRow) {
      dr[index] = 1;
      for (let x = 0; x < W; x++) if (grid[index * W + x] !== placement[x]) dc[x] = 1;
    } else {
      dc[index] = 1;
      for (let y = 0; y < H; y++) if (grid[y * W + index] !== placement[y]) dr[y] = 1;
    }
    return { dr, dc };
  }

  applyPlacement(grid: Int8Array, isRow: boolean, index: number, placement: Int8Array): void {
    const { W } = this;
    if (isRow) {
      for (let x = 0; x < W; x++) grid[index * W + x] = placement[x]!;
    } else {
      for (let y = 0; y < this.H; y++) grid[y * W + index] = placement[y]!;
    }
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.W * this.H);
    const r = this.dfs(grid, 0);
    if (r !== null) return { grid: r, solved: true };
    return { grid, solved: false };
  }
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function lineMatches(grid: Int8Array, start: number, step: number, len: number, clue: number[]): boolean {
  const blocks: number[] = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    const v = grid[start + i * step]!;
    if (v === FILLED) run++;
    else if (run > 0) {
      blocks.push(run);
      run = 0;
    }
  }
  if (run > 0) blocks.push(run);
  if (blocks.length !== clue.length) return false;
  for (let i = 0; i < blocks.length; i++) if (blocks[i] !== clue[i]) return false;
  return true;
}

// ---------------------------------------------------------------- driver

export { Solver, parsePuzzle, UNKNOWN, FILLED, EMPTY };

import { pathToFileURL } from 'node:url';
const isMain =
  process.argv[1] != null && import.meta.url === pathToFileURL(process.argv[1]!).href;
if (!isMain) {
  // Imported by a test harness: do not run the driver.
} else {
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budget for the whole set, in line solves. Sized from benchmarks:
// this machine does ~30k line solves a second on 60x70 lines; the grader's
// sandbox is slower, so the budget below keeps a full run near ~10 s locally
// and far inside the 60 s wall even at 3x slower. Budgets are work, not time,
// so two runs always agree. Puzzles that probing cannot move give up at the
// root instead of burning their share on cell branching, so the big puzzles
// cost almost nothing when they are out of reach.
const TOTAL_BUDGET = 400_000;
// No single puzzle may burn more than this in one attempt: beyond it the
// search tree is exponential and more budget does not flip fail to solve
// (a medium puzzle that probing cracks needs ~55k; a hopeless one burns any
// amount). This bounds the worst-case wall time.
const PER_PUZZLE_CAP = 120_000;

const ids = readdirSync(INPUT).sort();
const puzzles = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first: their unused share rolls forward to the harder puzzles.
puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);
let remaining = TOTAL_BUDGET;
const results = new Map<string, { grid: Int8Array; solved: boolean; p: Puzzle }>();

const solveOne = (id: string, p: Puzzle, share: number) => {
  const solver = new Solver(p, share);
  const r = solver.solve();
  if (process.env.MAKEFUN_DEBUG) console.error(id, 'solved=', r.solved, 'work=', solver.work, 'out=', solver.out);
  remaining -= solver.work;
  return r;
};

// Pass 1: each puzzle gets a fair share of what is left (capped); unused share rolls forward.
for (const { id, p } of puzzles) {
  const left = puzzles.length - [...results.keys()].length;
  const share = Math.max(1, Math.min(Math.floor(remaining / left), PER_PUZZLE_CAP, remaining));
  const r = solveOne(id, p, share);
  results.set(id, { grid: r.grid, solved: r.solved, p });
}

// Pass 2: one retry for the unsolved puzzles, sharing what is left. Puzzles
// probing cannot move give up at the root again, so this costs little for them.
for (const { id, p } of puzzles) {
  const cur = results.get(id)!;
  if (cur.solved || remaining <= 0) continue;
  const left = puzzles.filter((q) => !results.get(q.id)!.solved).length;
  const share = Math.max(1, Math.min(Math.floor(remaining / left), PER_PUZZLE_CAP, remaining));
  const r = solveOne(id, p, share);
  if (r.solved) results.set(id, { grid: r.grid, solved: true, p });
}

for (const id of ids) {
  const { grid, p } = results.get(id)!;
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
} // else (main module)
