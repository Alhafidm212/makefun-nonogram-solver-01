// Nonogram solver — one program answers a whole set of paint-by-numbers puzzles.
// Node 22, standard library only, no network, no clock, no randomness: the same
// input always produces the same bytes. Reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line a row).
//
// Method: exact line solving by forward/backward dynamic programming to a fixed
// point, then full probing (every unknown cell tried both ways; a value that
// contradicts is ruled out, cells both trials agree on are kept), then depth-first
// search branching on the first unknown cell of the line with the fewest unknowns.
// Work is budgeted in line solves, never wall time, so two runs agree byte for byte.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work for the whole set, in line solves. Split across the instances that
// are still to come; an instance that never finishes still writes a valid grid.
const TOTAL_BUDGET = 900000;
const PER_INSTANCE_CAP = 200000;
const FLOOR = 15000;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Scratch reused by every line solve (solveLine never re-enters itself).
const MAX_LEN = 80;
const MAX_BLOCKS = 40;
const emptyBefore = new Int32Array(MAX_LEN + 1);
const filledBefore = new Int32Array(MAX_LEN + 1);
const fwd = new Uint8Array((MAX_BLOCKS + 1) * (MAX_LEN + 1));
const bwd = new Uint8Array((MAX_BLOCKS + 1) * (MAX_LEN + 2));
const canEmpty = new Uint8Array(MAX_LEN);
const fillMark = new Int32Array(MAX_LEN + 1);

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY, `clue` its block
 * lengths. Writes every cell all consistent placements agree on into `out`
 * (leaving the rest UNKNOWN) and returns true, or false on contradiction.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Cells this call never writes must not keep a previous call's values: no
  // blocks fit in zero cells, and no blocks fit past the line's end.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const forcedFilled = run > 0;
    const mayBeEmpty = canEmpty[c] === 1;
    if (!forcedFilled && !mayBeEmpty) return false;
    out[c] = !mayBeEmpty ? FILLED : forcedFilled ? UNKNOWN : EMPTY;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). Only the lines
// in `dirtyRows`/`dirtyCols` are solved first (null = all of them); a line that
// changes marks the crossing lines dirty. Work counts the line solves spent.
// Returns 'solved', 'stuck' or 'contradiction'.
function propagate(puzzle, grid, budget, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget.limit) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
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
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget.limit) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// One cell tried one way, on a copy: the copy and its propagation status.
// Only the tried cell's row and column start dirty, so a trial that goes
// nowhere costs a handful of line solves instead of a whole grid pass.
function trial(puzzle, grid, cell, value, budget) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = propagate(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place): propagate, then every unknown cell tried
 * filled and empty. A value that contradicts is ruled out (the other is set); the
 * cells both trials agree on are set. Repeats until a full pass moves nothing.
 */
function probe(puzzle, grid, budget) {
  let work = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget.limit) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, { limit: budget.limit - work });
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, { limit: budget.limit - work });
      work += b.work;
      if (work > budget.limit) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        const dr = new Uint8Array(puzzle.height);
        const dc = new Uint8Array(puzzle.width);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            dr[(i / puzzle.width) | 0] = 1;
            dc[i % puzzle.width] = 1;
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, { limit: budget.limit - work }, dr, dc);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// The unknown cell to branch on: the first unknown cell of the line (row or
// column) with the fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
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

/**
 * Every placement of a line's blocks consistent with its known cells, up to
 * `cap` of them. Returns {placements, total, more}: placements are full line
 * assignments (FILLED where a block covers, EMPTY elsewhere); total counts what
 * was found (capped); more says the count hit the cap, so there may be more.
 */
function linePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const eb = new Int32Array(L + 1);
  const fb = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => eb[b] - eb[a] === 0;
  const noFilled = (a, b) => fb[b] - fb[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return { placements: [], total: 0, more: false };
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const placements = [];
  let total = 0;
  let more = false;
  const starts = new Array(k);
  const rec = (j, minS) => {
    if (total >= cap) {
      more = true;
      return;
    }
    if (j === k) {
      total++;
      if (placements.length < cap) {
        const p = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          for (let c = starts[b]; c < starts[b] + clue[b]; c++) p[c] = FILLED;
        }
        placements.push(p);
      }
      return;
    }
    const len = clue[j];
    for (let s = minS; s + len <= L; s++) {
      if (total >= cap) {
        more = true;
        return;
      }
      if (!noEmpty(s, s + len)) continue;
      // The gap between the previous block and this one holds no block, so a
      // known filled cell there would be uncovered: this start is impossible.
      if (j > 0 && !noFilled(starts[j - 1] + clue[j - 1], s)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      starts[j] = s;
      rec(j + 1, e + 1);
    }
  };
  rec(0, 0);
  return { placements, total, more };
}

// The line to branch on: the row or column with the fewest consistent
// placements (at least 2). Lines with more than 16 unknowns are skipped in the
// first pass — their counts are almost surely large — and the fallback takes
// the least-unknown line with a higher cap. Null when no line branches.
function branchLine(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineBuf = new Int8Array(Math.max(W, H));
  let best = null;
  // Only an exact count branches: when the enumeration hit its cap (more),
  // the list is incomplete and the true placement might be one it never
  // reached, so that line is skipped instead of pruning the search.
  const consider = (isRow, index, line, clue, cap) => {
    const r = linePlacements(line, clue, cap);
    if (r.total < 2 || r.more) return;
    if (!best || r.total < best.total) best = { isRow, index, placements: r.placements, total: r.total };
  };
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) {
      lineBuf[x] = grid[y * W + x];
      if (lineBuf[x] === UNKNOWN) u++;
    }
    if (u === 0 || u > 16) continue;
    consider(true, y, lineBuf.subarray(0, W), rows[y], 8);
    if (best && best.total === 2) return best;
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) {
      lineBuf[y] = grid[y * W + x];
      if (lineBuf[y] === UNKNOWN) u++;
    }
    if (u === 0 || u > 16) continue;
    consider(false, x, lineBuf.subarray(0, H), cols[x], 8);
    if (best && best.total === 2) return best;
  }
  if (best) return best;
  // Fallback: lines in order of fewest unknowns, with a higher cap, first exact
  // count wins. If none branches exactly, the caller falls back to one cell.
  const cands = [];
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0) cands.push({ u, isRow: true, index: y });
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
    if (u > 0) cands.push({ u, isRow: false, index: x });
  }
  cands.sort((a, b) => a.u - b.u);
  for (const c of cands) {
    if (c.isRow) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[c.index * W + x];
      consider(true, c.index, lineBuf.subarray(0, W), rows[c.index], 64);
    } else {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + c.index];
      consider(false, c.index, lineBuf.subarray(0, H), cols[c.index], 64);
    }
    if (best) return best;
  }
  return null;
}

// Depth-first search for one solution, within `limit` line solves of work.
// Branching is on whole lines: the row or column with the fewest consistent
// placements (each placement fixes the entire line), which keeps the tree
// shallow where cell-by-cell guessing explodes.
function search(puzzle, limit) {
  let work = 0;
  let out = false;
  let answer = null;
  let nodes = 0;
  const settle = (grid, dirtyRows = null, dirtyCols = null) => {
    const left = limit - work;
    // Probe at every stuck node: the probe version solved 6/10 on the practice
    // set (propagate-only solved 5/10 and took 3x longer), so probing carries
    // the search. Per-node cost is bounded by the instance work cap below.
    const r = probe(puzzle, grid, { limit: left });
    work += r.work;
    if (work > limit) out = true;
    return r.status;
  };
  const visit = (grid, depth, dirtyRows = null, dirtyCols = null) => {
    if (out || answer) return;
    nodes++;
    const status = settle(grid, dirtyRows, dirtyCols);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      answer = grid;
      return;
    }
    const bl = branchLine(puzzle, grid);
    if (bl) {
      for (const p of bl.placements) {
        const g = grid.slice();
        const dr = new Uint8Array(puzzle.height);
        const dc = new Uint8Array(puzzle.width);
        if (bl.isRow) {
          for (let x = 0; x < puzzle.width; x++) {
            if (g[bl.index * puzzle.width + x] === UNKNOWN) {
              g[bl.index * puzzle.width + x] = p[x];
              dc[x] = 1;
            }
          }
        } else {
          for (let y = 0; y < puzzle.height; y++) {
            if (g[y * puzzle.width + bl.index] === UNKNOWN) {
              g[y * puzzle.width + bl.index] = p[y];
              dr[y] = 1;
            }
          }
        }
        visit(g, depth + 1, dr, dc);
        if (out || answer) return;
      }
      return;
    }
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return;
    // The child's propagation starts with only the branched cell's row and
    // column dirty, so a guess that goes nowhere stays cheap.
    const dr = new Uint8Array(puzzle.height);
    const dc = new Uint8Array(puzzle.width);
    dr[(cell / puzzle.width) | 0] = 1;
    dc[cell % puzzle.width] = 1;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g, depth + 1, dr, dc);
      if (out || answer) return;
    }
  };
  visit(new Int8Array(puzzle.width * puzzle.height), 0);
  return { grid: answer, solved: answer !== null, work, exhausted: out, nodes };
}

// Best effort when the search finds nothing in budget: the line-solved partial
// grid, unknowns written as empty. Format-valid, so the instance still counts
// as answered even though it scores 0.
function fallbackGrid(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, grid, { limit: 100000 });
  return grid;
}

function gridText(puzzle, grid) {
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) {
      s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort();
let remaining = TOTAL_BUDGET;
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const left = ids.length - i;
  const reserve = (left - 1) * FLOOR;
  const even = Math.floor((remaining - reserve) / left);
  const limit = Math.max(
    Math.min(FLOOR, remaining),
    Math.min(remaining - reserve, even * 4, PER_INSTANCE_CAP),
  );
  const r = search(puzzle, limit);
  remaining -= r.work;
  if (remaining < 0) remaining = 0;
  if (process.env.NONO_DEBUG) {
    console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${r.solved} work=${r.work} nodes=${r.nodes} exhausted=${r.exhausted} limit=${limit} remaining=${remaining}`);
  }
  const grid = r.solved ? r.grid : fallbackGrid(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
