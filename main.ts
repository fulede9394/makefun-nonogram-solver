// Nonogram solver: constraint propagation over line placements plus
// deterministic probing/backtracking on the most constrained line.
// Reads every puzzle under the input root and writes one solution.txt
// per instance under the output root. No clock, no randomness: the same
// input bytes always produce the same output bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const SOLVER_CONFIG = {
  inputRoot: process.env.MAKEFUN_INPUT_DIR ?? "/input",
  outputRoot: process.env.MAKEFUN_OUTPUT_DIR ?? "/output",
  // Deterministic work budget: counted search nodes, never wall time.
  // 6,000 nodes keep the four largest puzzles inside the 60 s wall
  // budget; the search tree on those is far too large for any node
  // budget in reach, so extra nodes would only burn wall time.
  maxSearchNodes: 6000,
  // Trial budget for the root full-probe sweep (see fullProbe). A count
  // of propagation trials, so it is deterministic and independent of
  // machine speed.
  maxProbeTrials: 25000,
  filledGlyph: "#",
  emptyGlyph: ".",
};

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type ClueSet = number[][];
type Board = Uint8Array;

interface PuzzleSpec {
  width: number;
  height: number;
  rows: ClueSet;
  cols: ClueSet;
}

interface SearchBudget {
  used: number;
  limit: number;
}

// Parse one puzzle.txt: "W H", then H row-clue lines, then W column lines.
// A clue line holds the block lengths; "0" (or a blank line) means no blocks.
function parsePuzzle(text: string): PuzzleSpec {
  const textLines = text.split("\n");
  const dims = textLines[0]!.trim().split(/\s+/).map(Number);
  const width = dims[0]!;
  const height = dims[1]!;
  const readClue = (lineNo: number): number[] => {
    const raw = (textLines[lineNo] ?? "").trim();
    if (raw === "" || raw === "0") return [];
    return raw.split(/\s+/).map(Number);
  };
  const rows: ClueSet = [];
  for (let r = 0; r < height; r += 1) rows.push(readClue(1 + r));
  const cols: ClueSet = [];
  for (let c = 0; c < width; c += 1) cols.push(readClue(1 + height + c));
  return { width, height, rows, cols };
}

// Reusable scratch buffers for one line analysis, sized for a puzzle's
// longest line and most-blocked clue, so the hot path allocates nothing.
interface LineScratch {
  forward: Uint8Array;
  backward: Uint8Array;
  endAt: Uint8Array;
  noFill: Uint8Array;
  noEmpty: Uint8Array;
}

function makeScratch(maxLen: number, maxBlocks: number): LineScratch {
  const cells = (maxLen + 2) * (maxBlocks + 1);
  return {
    forward: new Uint8Array(cells),
    backward: new Uint8Array(cells),
    endAt: new Uint8Array(cells),
    noFill: new Uint8Array(maxLen + 2),
    noEmpty: new Uint8Array(maxLen + 2),
  };
}

// Analyse one line against its clue with a forward/backward placement DP.
// `known` holds UNKNOWN / FILLED / EMPTY per cell. Writes into `forced`
// the cells fixed by every consistent placement (others stay UNKNOWN).
// Returns false when no placement is consistent with the known cells.
function analyseLine(
  known: Uint8Array,
  blocks: number[],
  forced: Int8Array,
  scratch: LineScratch,
): boolean {
  const n = known.length;
  const k = blocks.length;
  const width = k + 1;
  const span = (n + 2) * width;
  const { forward, backward, endAt, noFill } = scratch;
  forward.fill(0, 0, span);
  backward.fill(0, 0, span);
  endAt.fill(0, 0, span);
  noFill.fill(0, 0, n + 2);
  // Prefix sums of cells that cannot be filled.
  for (let i = 0; i < n; i += 1) {
    noFill[i + 1] = noFill[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const cellFillable = (i: number): boolean => i >= n || known[i] !== EMPTY;
  const cellEmptyable = (i: number): boolean => i >= n || known[i] !== FILLED;
  const rangeFillable = (a: number, b: number): boolean =>
    noFill[b] - noFill[a] === 0;

  // forward[i * width + j]: first j blocks fit in cells [0, i) with a clean
  // boundary at i (cell i-1 empty, or i == 0). Cell n is a forced-empty sentinel.
  forward[0] = 1;
  // endAt[e * width + j]: first j blocks placed with the last one ending
  // exactly at e (exclusive) — the state a separator cell needs, since a
  // block may end right before the empty cell with no separator consumed.
  for (let i = 0; i <= n; i += 1) {
    for (let j = 0; j <= k; j += 1) {
      if (!forward[i * width + j]) continue;
      if (cellEmptyable(i)) forward[(i + 1) * width + j] = 1;
      if (j < k) {
        const len = blocks[j]!;
        if (i + len <= n && rangeFillable(i, i + len)) {
          endAt[(i + len) * width + (j + 1)] = 1;
          if (cellEmptyable(i + len)) {
            forward[(i + len + 1) * width + (j + 1)] = 1;
          }
        }
      }
    }
  }
  // backward[i * width + j]: blocks j..k-1 fit in cells [i, n+1) given a
  // clean boundary before i (cell i-1 empty, or i == 0).
  backward[(n + 1) * width + k] = 1;
  for (let i = n; i >= 0; i -= 1) {
    for (let j = k; j >= 0; j -= 1) {
      let ok = 0;
      if (cellEmptyable(i) && backward[(i + 1) * width + j]) ok = 1;
      if (j < k) {
        const len = blocks[j]!;
        if (
          i + len <= n &&
          rangeFillable(i, i + len) &&
          cellEmptyable(i + len) &&
          backward[(i + len + 1) * width + (j + 1)]
        ) {
          ok = 1;
        }
      }
      backward[i * width + j] = ok;
    }
  }
  if (!forward[(n + 1) * width + k]) return false;

  for (let p = 0; p < n; p += 1) {
    let canFill = false;
    let canEmpty = false;
    for (let j = 0; j < k; j += 1) {
      const len = blocks[j]!;
      for (let s = p - len + 1; s <= p; s += 1) {
        if (s < 0 || s + len > n) continue;
        if (
          forward[s * width + j] &&
          rangeFillable(s, s + len) &&
          cellEmptyable(s + len) &&
          backward[(s + len + 1) * width + (j + 1)]
        ) {
          canFill = true;
        }
      }
    }
    for (let j = 0; j <= k; j += 1) {
      if (
        (forward[p * width + j] || endAt[p * width + j]) &&
        cellEmptyable(p) &&
        backward[(p + 1) * width + j]
      ) {
        canEmpty = true;
      }
    }
    if (!canFill && !canEmpty) return false;
    forced[p] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return true;
}

// Apply analyseLine to lines until nothing changes, but only re-analyse
// lines that a newly fixed cell touches (dirty-line queue). Returns false
// on contradiction.
function propagate(
  board: Board,
  spec: PuzzleSpec,
  scratch: LineScratch,
  seeds: number[] | null,
): boolean {
  const { width, height } = spec;
  const rowKnown = new Uint8Array(width);
  const colKnown = new Uint8Array(height);
  const forcedRow = new Int8Array(width);
  const forcedCol = new Int8Array(height);
  const rowDirty = new Uint8Array(height);
  const colDirty = new Uint8Array(width);
  const queue: number[] = [];
  // null seeds = every line dirty (first pass on a fresh board); otherwise
  // only the seeded lines, since the rest are already at a fixpoint.
  if (seeds === null) {
    for (let y = 0; y < height; y += 1) {
      rowDirty[y] = 1;
      queue.push(y);
    }
    for (let x = 0; x < width; x += 1) {
      colDirty[x] = 1;
      queue.push(height + x);
    }
  } else {
    for (const id of seeds) {
      if (id < height) {
        if (!rowDirty[id]) {
          rowDirty[id] = 1;
          queue.push(id);
        }
      } else if (!colDirty[id - height]) {
        colDirty[id - height] = 1;
        queue.push(id);
      }
    }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head]!;
    head += 1;
    if (id < height) {
      const y = id;
      rowDirty[y] = 0;
      for (let x = 0; x < width; x += 1) rowKnown[x] = board[y * width + x]!;
      if (!analyseLine(rowKnown, spec.rows[y]!, forcedRow, scratch)) return false;
      for (let x = 0; x < width; x += 1) {
        if (forcedRow[x] !== UNKNOWN && board[y * width + x] === UNKNOWN) {
          board[y * width + x] = forcedRow[x]!;
          if (!colDirty[x]) {
            colDirty[x] = 1;
            queue.push(height + x);
          }
        }
      }
    } else {
      const x = id - height;
      colDirty[x] = 0;
      for (let y = 0; y < height; y += 1) colKnown[y] = board[y * width + x]!;
      if (!analyseLine(colKnown, spec.cols[x]!, forcedCol, scratch)) return false;
      for (let y = 0; y < height; y += 1) {
        if (forcedCol[y] !== UNKNOWN && board[y * width + x] === UNKNOWN) {
          board[y * width + x] = forcedCol[y]!;
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            queue.push(y);
          }
        }
      }
    }
  }
  return true;
}

function boardComplete(board: Board): boolean {
  for (let i = 0; i < board.length; i += 1) {
    if (board[i] === UNKNOWN) return false;
  }
  return true;
}

// Pick the undecided cells of the most constrained line (fewest unknowns;
// rows before columns, lowest index first). Empty when the board is done.
function pickTargetCells(board: Board, spec: PuzzleSpec): number[] {
  const { width, height } = spec;
  let bestCells: number[] = [];
  let bestUnknowns = Number.POSITIVE_INFINITY;
  for (let y = 0; y < height; y += 1) {
    const cells: number[] = [];
    for (let x = 0; x < width; x += 1) {
      if (board[y * width + x] === UNKNOWN) cells.push(y * width + x);
    }
    if (cells.length > 0 && cells.length < bestUnknowns) {
      bestUnknowns = cells.length;
      bestCells = cells;
    }
  }
  for (let x = 0; x < width; x += 1) {
    const cells: number[] = [];
    for (let y = 0; y < height; y += 1) {
      if (board[y * width + x] === UNKNOWN) cells.push(y * width + x);
    }
    if (cells.length > 0 && cells.length < bestUnknowns) {
      bestUnknowns = cells.length;
      bestCells = cells;
    }
  }
  return bestCells;
}

// Probe every undecided cell of the most constrained line: try each value
// with propagation; a contradiction fixes the cell to the opposite value.
// Returns 1 when at least one cell was fixed, 0 when nothing was fixed,
// and -1 when the board is contradictory: a fix that propagation rejects
// means this search node itself is dead (its board has no solution, e.g.
// a wrong guess above it), so the caller must backtrack, not keep fixing.
function probeMostConstrained(
  board: Board,
  spec: PuzzleSpec,
  scratch: LineScratch,
  budget: SearchBudget,
): number {
  const cells = pickTargetCells(board, spec);
  let fixedAny = false;
  for (const cell of cells) {
    if (board[cell] !== UNKNOWN) continue;
    const seeds = [
      Math.floor(cell / spec.width),
      spec.height + (cell % spec.width),
    ];
    for (const value of [FILLED, EMPTY]) {
      if (budget.used >= budget.limit) return fixedAny ? 1 : 0;
      budget.used += 1;
      const trial = board.slice();
      trial[cell] = value;
      if (!propagate(trial, spec, scratch, seeds)) {
        board[cell] = value === FILLED ? EMPTY : FILLED;
        if (!propagate(board, spec, scratch, seeds)) return -1;
        fixedAny = true;
        break;
      }
    }
  }
  return fixedAny ? 1 : 0;
}

// Enumerate every placement of a line's clue consistent with its known
// cells, up to `cap` placements (a full return means there may be more).
// Each placement is a full FILLED/EMPTY assignment of the line. Dead
// (block, position) states are memoised, so the walk stays linear in the
// state space instead of exponential in the placements.
function enumerateLinePlacements(
  known: Uint8Array,
  blocks: number[],
  scratch: LineScratch,
  cap: number,
): Uint8Array[] {
  const n = known.length;
  const k = blocks.length;
  const { noFill, noEmpty } = scratch;
  noFill.fill(0, 0, n + 2);
  noEmpty.fill(0, 0, n + 2);
  // Prefix sums, extended one past the line: the sentinel position n + 1
  // is a legal `pos` in the walk below, so it needs a defined prefix too.
  for (let i = 0; i < n + 1; i += 1) {
    noFill[i + 1] = noFill[i] + (i < n && known[i] === EMPTY ? 1 : 0);
    noEmpty[i + 1] = noEmpty[i] + (i < n && known[i] === FILLED ? 1 : 0);
  }
  const placements: Uint8Array[] = [];
  const current = new Uint8Array(n);
  const width = k + 1;
  const dead = new Uint8Array((n + 2) * width);
  const record = (): void => {
    const placement = new Uint8Array(n);
    for (let i = 0; i < n; i += 1) {
      placement[i] = current[i] ? FILLED : EMPTY;
    }
    placements.push(placement);
  };
  const rec = (blockNo: number, pos: number): boolean => {
    if (placements.length >= cap) return true;
    if (dead[pos * width + blockNo]) return false;
    if (blockNo === k) {
      if (noEmpty[n]! - noEmpty[pos]! === 0) {
        record();
        return true;
      }
      dead[pos * width + blockNo] = 1;
      return false;
    }
    const len = blocks[blockNo]!;
    let any = false;
    for (let s = pos; s + len <= n; s += 1) {
      if (noEmpty[s]! - noEmpty[pos]! > 0) break;
      if (noFill[s + len]! - noFill[s]! > 0) {
        if (known[s] === FILLED) break;
        continue;
      }
      if (s + len < n && known[s + len] === FILLED) {
        if (known[s] === FILLED) break;
        continue;
      }
      for (let t = s; t < s + len; t += 1) current[t] = 1;
      if (rec(blockNo + 1, s + len + 1)) any = true;
      for (let t = s; t < s + len; t += 1) current[t] = 0;
      if (placements.length >= cap) return true;
      if (known[s] === FILLED) break;
    }
    if (!any) dead[pos * width + blockNo] = 1;
    return any;
  };
  rec(0, 0);
  return placements;
}

interface PlacementBranch {
  isRow: boolean;
  index: number;
  placements: Uint8Array[];
}

// Pick a line to branch on whole placements: among the most constrained
// lines (fewest unknowns), take the one with the fewest consistent
// placements, as long as that count is small enough to branch over.
function fullProbe(board: Board, spec: PuzzleSpec, scratch: LineScratch): void {
  // Sweep every undecided cell, both values, and fix the value whose
  // opposite contradicts. Repeat while rounds keep paying off. The sweep
  // is capped by a trial count (deterministic, size-based, never wall
  // clock) and stops early when a round fixes almost nothing, so puzzles
  // where probing cannot help do not burn the whole run on it.
  const { width, height } = spec;
  let trials = 0;
  const trialCap = SOLVER_CONFIG.maxProbeTrials;
  while (trials < trialCap) {
    let fixed = 0;
    let remaining = 0;
    for (let cell = 0; cell < board.length; cell += 1) {
      if (board[cell] !== UNKNOWN) continue;
      remaining += 1;
      const seeds = [
        Math.floor(cell / width),
        height + (cell % width),
      ];
      for (const value of [FILLED, EMPTY]) {
        if (trials >= trialCap) return;
        trials += 1;
        const trial = board.slice();
        trial[cell] = value;
        if (!propagate(trial, spec, scratch, seeds)) {
          board[cell] = value === FILLED ? EMPTY : FILLED;
          if (!propagate(board, spec, scratch, seeds)) return;
          fixed += 1;
          break;
        }
      }
    }
    if (fixed === 0) return;
    if (fixed < Math.max(5, Math.floor(remaining / 200))) return;
  }
}

function pickPlacementBranch(
  board: Board,
  spec: PuzzleSpec,
  scratch: LineScratch,
): PlacementBranch | null {
  const { width, height } = spec;
  const candidates: { isRow: boolean; index: number; unknowns: number }[] = [];
  for (let y = 0; y < height; y += 1) {
    let unknowns = 0;
    for (let x = 0; x < width; x += 1) {
      if (board[y * width + x] === UNKNOWN) unknowns += 1;
    }
    if (unknowns > 0) candidates.push({ isRow: true, index: y, unknowns });
  }
  for (let x = 0; x < width; x += 1) {
    let unknowns = 0;
    for (let y = 0; y < height; y += 1) {
      if (board[y * width + x] === UNKNOWN) unknowns += 1;
    }
    if (unknowns > 0) candidates.push({ isRow: false, index: x, unknowns });
  }
  candidates.sort((a, b) => a.unknowns - b.unknowns);
  const lineKnown = new Uint8Array(Math.max(width, height));
  let best: PlacementBranch | null = null;
  const tried = Math.min(4, candidates.length);
  for (let c = 0; c < tried; c += 1) {
    const cand = candidates[c]!;
    if (cand.isRow) {
      for (let x = 0; x < width; x += 1) {
        lineKnown[x] = board[cand.index * width + x]!;
      }
    } else {
      for (let y = 0; y < height; y += 1) {
        lineKnown[y] = board[y * width + cand.index]!;
      }
    }
    const blocks = cand.isRow ? spec.rows[cand.index]! : spec.cols[cand.index]!;
    const lineLen = cand.isRow ? width : height;
    const placements = enumerateLinePlacements(
      lineKnown.subarray(0, lineLen),
      blocks,
      scratch,
      17,
    );
    if (placements.length <= 1 || placements.length > 16) continue;
    if (!best || placements.length < best.placements.length) {
      best = { isRow: cand.isRow, index: cand.index, placements };
      if (placements.length === 2) break;
    }
  }
  return best;
}

// Depth-first search: probe first (cheap contradictions fix cells), then
// branch on one cell of the most constrained line, propagating after every
// guess. Deterministic order (filled first, then empty) and a counted
// node budget — never the wall clock.
function search(
  board: Board,
  spec: PuzzleSpec,
  budget: SearchBudget,
  scratch: LineScratch,
): boolean {
  // One probe round per node: further rounds would re-probe the same line
  // at the child node anyway, and each round costs two propagations per
  // undecided cell. A probe contradiction means this node is dead:
  // backtrack at once.
  if (!boardComplete(board)) {
    if (budget.used >= budget.limit) return false;
    const probeResult = probeMostConstrained(board, spec, scratch, budget);
    if (probeResult < 0) return false;
  }
  // A complete board is only a success if it actually satisfies every
  // clue: validate() is the final self-check, so a complete-but-invalid
  // board backtracks here instead of being accepted.
  if (boardComplete(board)) return validate(board, spec);
  if (budget.used >= budget.limit) return false;
  const placementBranch = pickPlacementBranch(board, spec, scratch);
  if (placementBranch) {
    for (const placement of placementBranch.placements) {
      if (budget.used >= budget.limit) return false;
      budget.used += 1;
      const trial = board.slice();
      const seeds: number[] = [];
      if (placementBranch.isRow) {
        const y = placementBranch.index;
        for (let x = 0; x < spec.width; x += 1) {
          const cellIndex = y * spec.width + x;
          if (trial[cellIndex] === UNKNOWN) seeds.push(spec.height + x);
          trial[cellIndex] = placement[x]!;
        }
        seeds.push(y);
      } else {
        const x = placementBranch.index;
        for (let y = 0; y < spec.height; y += 1) {
          const cellIndex = y * spec.width + x;
          if (trial[cellIndex] === UNKNOWN) seeds.push(y);
          trial[cellIndex] = placement[y]!;
        }
        seeds.push(spec.height + x);
      }
      if (!propagate(trial, spec, scratch, seeds)) continue;
      if (search(trial, spec, budget, scratch)) {
        board.set(trial);
        return true;
      }
    }
    return false;
  }
  const cells = pickTargetCells(board, spec);
  const cell = cells[0]!;
  for (const value of [FILLED, EMPTY]) {
    if (budget.used >= budget.limit) return false;
    budget.used += 1;
    const trial = board.slice();
    trial[cell] = value;
    const seeds = [
      Math.floor(cell / spec.width),
      spec.height + (cell % spec.width),
    ];
    if (!propagate(trial, spec, scratch, seeds)) continue;
    if (search(trial, spec, budget, scratch)) {
      board.set(trial);
      return true;
    }
  }
  return false;
}

function solvePuzzle(spec: PuzzleSpec): Board {
  const board: Board = new Uint8Array(spec.width * spec.height);
  const budget: SearchBudget = { used: 0, limit: SOLVER_CONFIG.maxSearchNodes };
  let maxBlocks = 0;
  for (const clue of spec.rows) maxBlocks = Math.max(maxBlocks, clue.length);
  for (const clue of spec.cols) maxBlocks = Math.max(maxBlocks, clue.length);
  const scratch = makeScratch(Math.max(spec.width, spec.height), maxBlocks);
  if (!propagate(board, spec, scratch, null)) return board;
  fullProbe(board, spec, scratch);
  if (boardComplete(board)) return board;
  search(board, spec, budget, scratch);
  return board;
}

// Recompute every row's and column's block runs and compare with the clues.
function validate(board: Board, spec: PuzzleSpec): boolean {
  const { width, height } = spec;
  const runsMatch = (cells: number[], blocks: number[]): boolean => {
    const runs: number[] = [];
    let run = 0;
    for (const cell of cells) {
      if (cell === FILLED) {
        run += 1;
      } else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    if (runs.length !== blocks.length) return false;
    for (let i = 0; i < runs.length; i += 1) {
      if (runs[i] !== blocks[i]) return false;
    }
    return true;
  };
  for (let y = 0; y < height; y += 1) {
    const cells: number[] = [];
    for (let x = 0; x < width; x += 1) cells.push(board[y * width + x]!);
    if (!runsMatch(cells, spec.rows[y]!)) return false;
  }
  for (let x = 0; x < width; x += 1) {
    const cells: number[] = [];
    for (let y = 0; y < height; y += 1) cells.push(board[y * width + x]!);
    if (!runsMatch(cells, spec.cols[x]!)) return false;
  }
  return true;
}

function render(board: Board, spec: PuzzleSpec): string {
  const lines: string[] = [];
  for (let y = 0; y < spec.height; y += 1) {
    let line = "";
    for (let x = 0; x < spec.width; x += 1) {
      line += board[y * spec.width + x] === FILLED
        ? SOLVER_CONFIG.filledGlyph
        : SOLVER_CONFIG.emptyGlyph;
    }
    lines.push(line);
  }
  return lines.join("\n") + "\n";
}

function answerOne(instanceId: string): boolean {
  const puzzleText = readFileSync(
    join(SOLVER_CONFIG.inputRoot, instanceId, "puzzle.txt"),
    "utf8",
  );
  const spec = parsePuzzle(puzzleText);
  const board = solvePuzzle(spec);
  const solved = boardComplete(board) && validate(board, spec);
  mkdirSync(join(SOLVER_CONFIG.outputRoot, instanceId), { recursive: true });
  writeFileSync(
    join(SOLVER_CONFIG.outputRoot, instanceId, "solution.txt"),
    render(board, spec),
  );
  return solved;
}

function main(): void {
  const instanceIds = readdirSync(SOLVER_CONFIG.inputRoot).sort();
  instanceIds.forEach((instanceId) => {
    answerOne(instanceId);
  });
}

main();
