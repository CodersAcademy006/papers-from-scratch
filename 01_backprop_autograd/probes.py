"""Single-seed probes behind the family-tree discussion: what gets seed 0 off the plateau. Writes logs/family_tree_probes.log."""
import warnings
from pathlib import Path
import numpy as np
import family_tree as f

warnings.filterwarnings("ignore")
X, D, tr, _, _ = f.data(0)


def go(margin=True, decay=0.002, init=0.3, sweeps=1500, eps2=0.01):
    net = f.Net(0, init)
    for s in range(1, sweeps + 1):
        eps, alpha = (0.005, 0.5) if s <= 20 else (eps2, 0.9)
        net.step(net.backward(net.forward(X[tr]), D[tr], margin), eps, alpha, decay)
    y = net.forward(X[tr])[-1]
    return f"train cases right {f.score(y, D[tr])['all_units']}/{len(tr)} E {0.5 * ((y - D[tr]) ** 2).sum():.1f}"


with open(Path(__file__).parent / "logs" / "family_tree_probes.log", "w") as log:
    for kw in [dict(), dict(margin=False), dict(decay=0), dict(init=1.0), dict(sweeps=10000), dict(sweeps=50000), dict(sweeps=50000, decay=0),
               dict(sweeps=20000, eps2=0.02, decay=0), dict(sweeps=20000, init=1.0, decay=0), dict(sweeps=20000, init=1.0)]:
        line = f"seed 0 {kw or 'paper settings'}: {go(**kw)}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
