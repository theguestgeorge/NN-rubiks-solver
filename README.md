# NN Rubik's solver

An experiment: can a neural network on its own solve a deterministic puzzle with a huge
state space (4.3 × 10¹⁹ states)? No Kociemba, no lookup tables, no hand-written heuristics:
a policy net picks every move.

## How it works

- **Cube model** (`solver/cube.py`): cubie representation (which piece sits in each slot + its twist/flip).
- **Data** (`solver/scramble.py`): random scrambles from solved. Every state on the way is labelled
  with the move that undoes the last scramble move. Fresh data is generated every step, so the net
  never sees the same batch twice.
- **Net** (`solver/model.py`): one-hot encoding (20 pieces × 24) → residual MLP → 18 move logits.
- **Solving** (`solver/solve.py`): greedy (play the top move), or a beam search that keeps the
  move sequences the net itself rates most likely. The net's probabilities are the only guide.

## Usage

```
pip install -r requirements.txt
python -m solver.training               # trains, checkpoints to models/policy.pt every 500 steps
python -m solver.solve --eval           # solve rate per scramble depth (greedy)
python -m solver.solve --eval --beam 50
python -m solver.solve "R U R' F2 D"    # solve one scramble
python -m solver.export                 # writes docs/model.bin + docs/model.json for the web demo
python -m unittest                      # cube model tests
```

## Web demo (GitHub Pages)

`docs/` is a static site: a three.js cube plus the trained net running in plain JavaScript
(`docs/solver.js` is a port of the cube model, encoder and search). Nothing runs on a server.

To publish it: repo **Settings → Pages → Deploy from a branch → `master` / `/docs`**.
To try it locally: `python -m http.server -d docs` and open http://localhost:8000.

## Results

See [RESULTS.md](RESULTS.md).
