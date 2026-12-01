"""Export the trained net for the browser demo (docs/).

BatchNorm is folded into the preceding Linear layer (valid in eval mode), so the
web page only needs matmul + add + relu. Output: docs/model.bin, float32 weights
for each Linear in order (W row-major (out, in), then b), and docs/model.json.

    python -m solver.export
"""
import json

import numpy as np
import torch

from solver.solve import load


def fold(linear, bn=None):
    w, b = linear.weight.detach().clone(), linear.bias.detach().clone()
    if bn is not None:
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = w * scale[:, None]
        b = (b - bn.running_mean) * scale + bn.bias
    return w.detach(), b.detach()


def main(model_path="models/policy.pt", out="docs/model"):
    model = load(model_path)
    layers = [fold(model.inp[0], model.inp[1])]
    for block in model.blocks:
        layers += [fold(block.net[0], block.net[1]), fold(block.net[3], block.net[4])]
    layers.append(fold(model.out))

    with open(out + ".bin", "wb") as f:
        for w, b in layers:
            f.write(w.numpy().astype(np.float32).tobytes())
            f.write(b.numpy().astype(np.float32).tobytes())
    hidden = model.out.in_features
    with open(out + ".json", "w") as f:
        json.dump({"hidden": hidden, "blocks": len(model.blocks)}, f)
    print(f"wrote {out}.bin ({len(layers)} layers, hidden {hidden})")


if __name__ == "__main__":
    main()
