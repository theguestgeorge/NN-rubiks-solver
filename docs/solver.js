// Browser port of solver/cube.py (cubie model), model.encode and solve.solve.
// Keep in sync with the Python: the net was trained on exactly this encoding and move order.

const QUARTER = {
  U: [[2, 3, 0, 1], [2, 3, 0, 1]],
  D: [[4, 5, 6, 7], [8, 9, 10, 11]],
  R: [[2, 1, 6, 5], [6, 1, 7, 9]],
  L: [[0, 3, 4, 7], [3, 4, 11, 5]],
  F: [[3, 2, 5, 4], [2, 6, 8, 4]],
  B: [[1, 0, 7, 6], [0, 5, 10, 7]],
};
const range = (n) => [...Array(n).keys()];
export const SOLVED = { c: range(8), e: range(12), co: Array(8).fill(0), eo: Array(12).fill(0) };

function compose(s, t) {
  return {
    c: t.c.map((i) => s.c[i]),
    e: t.e.map((i) => s.e[i]),
    co: t.c.map((i, k) => (s.co[i] + t.co[k]) % 3),
    eo: t.e.map((i, k) => (s.eo[i] + t.eo[k]) % 2),
  };
}

function quarter(face) {
  const [cc, ec] = QUARTER[face];
  const t = { c: range(8), e: range(12), co: Array(8).fill(0), eo: Array(12).fill(0) };
  for (let k = 0; k < 4; k++) {
    t.c[cc[(k + 1) % 4]] = cc[k];
    if ("RLFB".includes(face)) t.co[cc[(k + 1) % 4]] = k % 2 === 0 ? 1 : 2;
    t.e[ec[(k + 1) % 4]] = ec[k];
    if ("FB".includes(face)) t.eo[ec[(k + 1) % 4]] = 1;
  }
  return t;
}

const MOVES = {};
for (const f of Object.keys(QUARTER)) {
  const q = quarter(f), h = compose(q, q);
  MOVES[f] = q; MOVES[f + "2"] = h; MOVES[f + "'"] = compose(h, q);
}

// Order of the net's 18 outputs (solver/scramble.py MOVE_NAMES).
export const MOVE_NAMES = ["R", "R'", "R2", "L", "L'", "L2", "U", "U'", "U2",
  "D", "D'", "D2", "F", "F'", "F2", "B", "B'", "B2"];

export const apply = (s, m) => compose(s, MOVES[m]);
export const applyAll = (s, ms) => ms.reduce(apply, s);
export const key = (s) => `${s.c}|${s.e}|${s.co}|${s.eo}`;
const SOLVED_KEY = key(SOLVED);
export const isSolved = (s) => key(s) === SOLVED_KEY;
export const invert = (m) => (m.endsWith("2") ? m : m.endsWith("'") ? m[0] : m + "'");

export function randomScramble(n) {
  const out = [];
  let last = null;
  while (out.length < n) {
    const m = MOVE_NAMES[Math.floor(Math.random() * 18)];
    if (m[0] !== last) { out.push(m); last = m[0]; }
  }
  return out;
}

// One-hot (20 slots x 24), identical to model.encode.
export function encode(s, out = new Float32Array(480), off = 0) {
  for (let i = 0; i < 8; i++) out[off + i * 24 + s.c[i] * 3 + s.co[i]] = 1;
  for (let i = 0; i < 12; i++) out[off + (8 + i) * 24 + s.e[i] * 2 + s.eo[i]] = 1;
  return out;
}

// The policy net with BatchNorm folded in (see solver/export.py).
export class Net {
  constructor(buffer, { hidden, blocks }) {
    const f = new Float32Array(buffer);
    const dims = [[480, hidden]];
    for (let i = 0; i < 2 * blocks; i++) dims.push([hidden, hidden]);
    dims.push([hidden, 18]);
    let p = 0;
    this.layers = dims.map(([n, m]) => {
      const W = f.subarray(p, (p += n * m)), b = f.subarray(p, (p += m));
      return { W, b, n, m };
    });
    if (p !== f.length) throw new Error(`model.bin size mismatch: ${p} vs ${f.length}`);
  }

  linear({ W, b, n, m }, x, B, relu) {
    const y = new Float32Array(B * m);
    for (let r = 0; r < B; r++) {
      const xo = r * n;
      for (let o = 0; o < m; o++) {
        let s = b[o];
        const wo = o * n;
        for (let i = 0; i < n; i++) s += W[wo + i] * x[xo + i];
        y[r * m + o] = relu && s < 0 ? 0 : s;
      }
    }
    return y;
  }

  // x: Float32Array of B*480 -> logits B*18
  forward(x, B) {
    const L = this.layers;
    let h = this.linear(L[0], x, B, true);
    for (let k = 1; k < L.length - 1; k += 2) {
      const t = this.linear(L[k + 1], this.linear(L[k], h, B, true), B, false);
      for (let i = 0; i < h.length; i++) h[i] = Math.max(0, h[i] + t[i]);
    }
    return this.linear(L[L.length - 1], h, B, false);
  }
}

// Same search as solve.solve: beam=1 is pure greedy.
export async function solve(net, state, { maxMoves = 30, beam = 1 } = {}) {
  if (isSolved(state)) return [];
  let frontier = [{ score: 0, s: state, moves: [] }];
  const seen = new Set([key(state)]);
  for (let d = 0; d < maxMoves; d++) {
    const x = new Float32Array(frontier.length * 480);
    frontier.forEach((f, i) => encode(f.s, x, i * 480));
    const logits = net.forward(x, frontier.length);
    const cands = [];
    frontier.forEach((f, i) => {
      const row = logits.subarray(i * 18, i * 18 + 18);
      const mx = Math.max(...row);
      const lse = mx + Math.log(row.reduce((a, v) => a + Math.exp(v - mx), 0));
      row.forEach((v, j) => cands.push({ score: f.score + v - lse, f, m: MOVE_NAMES[j] }));
    });
    cands.sort((a, b) => b.score - a.score);
    frontier = [];
    for (const c of cands) {
      const s = apply(c.f.s, c.m);
      if (isSolved(s)) return [...c.f.moves, c.m];
      const k = key(s);
      if (seen.has(k)) continue;
      seen.add(k);
      frontier.push({ score: c.score, s, moves: [...c.f.moves, c.m] });
      if (frontier.length === beam) break;
    }
    if (!frontier.length) return null;
    await new Promise((r) => setTimeout(r)); // keep the page responsive during wide searches
  }
  return null;
}
