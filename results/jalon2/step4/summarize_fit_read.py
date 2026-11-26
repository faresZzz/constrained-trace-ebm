"""Step 4 fit read: optimal success mean over k = 2-5 (pooled over seeds) and success, per arm and solver/beta."""
import json, glob, collections
from pathlib import Path
H = Path(__file__).parent
cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))  # (arm, sv) -> k -> [n, opt, succ]
for f in glob.glob(str(H / "fit_read/*.json")):
    name = Path(f).stem; arm, seed, sv = name.split("_")
    for k, c in json.load(open(f))["by_k"].items():
        cell = cells[(arm, sv)][int(k)]; cell[0] += c["n"]; cell[1] += c["optimal"]; cell[2] += c["success"]
out = {}
for (arm, sv), byk in sorted(cells.items()):
    opt = sum(byk[k][1] / byk[k][0] for k in range(2, 6)) / 4
    succ = sum(c[2] for c in byk.values()) / sum(c[0] for c in byk.values())
    out[f"{arm}_{sv}"] = dict(opt_k2_5=round(opt, 3), opt_k1=round(byk[1][1] / byk[1][0], 3), success=round(succ, 3))
    print(f"{arm:4} {sv:3} opt k2-5 {opt:.3f}  opt k1 {byk[1][1]/byk[1][0]:.3f}  success {succ:.3f}")
choice = {}
for arm in ("a0", "a1", "a2", "a2l"):
    best = max((out[f"{arm}_b{b}"]["opt_k2_5"], b) for b in (1, 2, 4, 6))  # ties -> larger beta
    choice[arm] = best[1]
print("beta chosen", choice)
(H / "fit_read_summary.json").write_text(json.dumps(dict(table=out, beta=choice), indent=2) + "\n")
