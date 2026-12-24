# Builds the 4-variant comparison figure and tables from logs_kaggle/*_results.json.
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
V = ["sg_ns", "sg_hs", "cbow_ns", "cbow_hs"]
R = {v: json.load(open(f"{H}/logs_kaggle/{v}_results.json")) for v in V}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for v in V:
    e = R[v]["evals"]
    ax[0].plot([x["progress"] for x in e], [x["all"] for x in e], marker="o", label=v)
    ax[1].plot([x["progress"] for x in e], [x["rho"] for x in e], marker="o", label=v)
ax[0].set(title="analogy acc (top-30000 restricted) vs progress", xlabel="progress")
ax[1].set(title="WordSim353 Spearman rho vs progress", xlabel="progress")
ax[0].legend(); ax[1].legend()
w = 0.2
secs = list(R["sg_ns"]["final_full"]["per_section"])
for i, v in enumerate(V):
    ax[2].bar([j + i * w for j in range(len(secs))], [R[v]["final_full"]["per_section"][s] for s in secs], w, label=v)
ax[2].set_xticks([j + 1.5 * w for j in range(len(secs))])
ax[2].set_xticklabels(secs, rotation=75, fontsize=7)
ax[2].set_title("per-section accuracy, full vocab"); ax[2].legend()
plt.tight_layout(); plt.savefig(f"{H}/figures_kaggle/comparison_variants.png", dpi=130)
rows = ["| variant | sem | syn | all (covered) | all (uncovered=wrong) | top-30k all | WordSim rho | examples | train s |", "|---|---|---|---|---|---|---|---|---|"]
for v in V:
    r = R[v]; f = r["final_full"]
    rows.append(f"| {v} | {f['sem']['acc_covered']:.3f} | {f['syn']['acc_covered']:.3f} | {f['all']['acc_covered']:.3f} | {f['all']['acc_all']:.3f} | {r['final_top']['all']['acc_covered']:.3f} | {f['wordsim_rho']:.3f} | {r['examples']:,} | {r['train_seconds']:.0f} |")
rows.append("")
for v in V:
    rows.append(f"### nearest neighbours, {v}")
    for k, nn in R[v]["neighbors"].items():
        rows.append(f"- {k}: {' '.join(nn)}")
open(f"{H}/logs_kaggle/results_table.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
