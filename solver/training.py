"""Train the policy net on freshly generated scrambles.

Run from the repo root:  python -m solver.training --steps 20000
Writes a checkpoint to models/policy.pt every 500 steps, so it can be stopped any time.
"""
import argparse
import os
import time

import torch
from torch import nn

from solver.model import PolicyNet
from solver.scramble import make_samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=8_000)
    p.add_argument("--scrambles", type=int, default=50, help="scrambles per batch (x20 samples)")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--out", default="models/policy.pt")
    args = p.parse_args()
    torch.set_num_threads(1)  # multi-threaded torch was 10-20x slower on this CPU (thread contention)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model = PolicyNet(args.hidden, args.blocks)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # decay the learning rate so the end of training settles instead of bouncing around
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-5)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = make_samples(num_scrambles=args.scrambles)  # fresh data every step: no overfitting
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % 100 == 0:
            acc = (logits.argmax(1) == y).float().mean().item()
            print(f"step {step}  loss {loss.item():.4f}  acc {acc:.3f}  {time.time() - t0:.0f}s", flush=True)
        if step % 500 == 0 or step == args.steps:
            torch.save({"hidden": args.hidden, "blocks": args.blocks, "state_dict": model.state_dict()}, args.out)


if __name__ == "__main__":
    main()
