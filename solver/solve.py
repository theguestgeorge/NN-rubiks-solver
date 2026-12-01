"""Solve cubes using only the trained policy net.

beam=1 is pure greedy: always play the net's top move.
beam>1 keeps the `beam` move sequences the net rates most likely (sum of log-probs).
Nothing else guides the search: no lookup tables, no hand-written heuristics.

    python -m solver.solve --eval            # solve rate per scramble depth
    python -m solver.solve "R U R' F2 D"     # solve one scramble
"""
import argparse

import torch

from solver.cube import SOLVED_CUBE
from solver.model import PolicyNet, encode
from solver.scramble import MOVE_NAMES, random_scramble


def load(path="models/policy.pt"):
    ckpt = torch.load(path)
    model = PolicyNet(ckpt["hidden"], ckpt["blocks"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def solve(model, state, max_moves=30, beam=1):
    """Return the move list the net finds, or None if it fails within max_moves."""
    if state.is_solved():
        return []
    frontier = [(0.0, state, [])]  # (log-prob, state, moves)
    seen = {state}
    for _ in range(max_moves):
        logp = torch.log_softmax(model(torch.stack([encode(s) for _, s, _ in frontier])), 1)
        candidates = []
        for (score, s, moves), row in zip(frontier, logp.tolist()):
            for i, lp in enumerate(row):
                candidates.append((score + lp, s, moves, MOVE_NAMES[i]))
        candidates.sort(key=lambda c: c[0], reverse=True)

        frontier = []
        for score, s, moves, m in candidates:
            nxt = s.apply_move(m)
            if nxt.is_solved():
                return moves + [m]
            if nxt in seen:
                continue
            seen.add(nxt)
            frontier.append((score, nxt, moves + [m]))
            if len(frontier) == beam:
                break
        if not frontier:
            return None
    return None


def evaluate(model, depths, n, beam):
    print(f"beam={beam}, {n} scrambles per depth")
    for d in depths:
        lengths = []
        for _ in range(n):
            sol = solve(model, SOLVED_CUBE.apply_moves(random_scramble(d)), beam=beam)
            if sol is not None:
                lengths.append(len(sol))
        avg = sum(lengths) / len(lengths) if lengths else float("nan")
        print(f"depth {d:2d}: solved {len(lengths) / n:6.1%}  avg length {avg:.1f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scramble", nargs="?")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--model", default="models/policy.pt")
    args = p.parse_args()
    torch.set_num_threads(1)

    model = load(args.model)
    if args.eval:
        evaluate(model, [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20], args.n, args.beam)
    else:
        sol = solve(model, SOLVED_CUBE.apply_moves(args.scramble), beam=args.beam)
        print(" ".join(sol) if sol is not None else "no solution found")


if __name__ == "__main__":
    main()
