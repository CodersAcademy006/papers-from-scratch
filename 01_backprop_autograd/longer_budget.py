"""Symmetry task: same 100 seeds and settings as run_experiment.py, longer budgets. Writes logs/longer_budget.log."""
from pathlib import Path
from run_experiment import train_logged

lines = ["sweeps,seed,final_error,accuracy"]
for sweeps in (1425, 5000, 14250):
    rows = [train_logged(seed, epochs=sweeps)[2:] for seed in range(100)]
    lines += [f"{sweeps},{seed},{e:.6f},{a:.4f}" for seed, (e, a) in enumerate(rows)]
    n = sum(a >= 0.999 for _, a in rows)
    lines.append(f"# {sweeps} sweeps: {n}/100 seeds with accuracy>=0.999")
    print(lines[-1], flush=True)
    (Path(__file__).parent / "logs" / "longer_budget.log").write_text("\n".join(lines) + "\n")
