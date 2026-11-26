"""Step 4 rule (journal 26/11): per arm, the step count (6 000 or 20 000) with the better solver D optimal success,
mean over k = 2-5, pooled over seeds 0-2, on the 200 FIT rows; a tie keeps 20 000."""
import json, collections
from pathlib import Path
H = Path(__file__).parent
def score(folder, arm):
    byk = collections.defaultdict(lambda: [0, 0]); per_seed = []
    for s in range(3):
        d = json.load(open(H / folder / f"{arm}_s{s}_d.json"))["by_k"]
        per_seed.append(round(sum(d[str(k)]["optimal"] / d[str(k)]["n"] for k in range(2, 6)) / 4, 3))
        for k, c in d.items(): byk[int(k)][0] += c["n"]; byk[int(k)][1] += c["optimal"]
    return round(sum(byk[k][1] / byk[k][0] for k in range(2, 6)) / 4, 3), round(byk[1][1] / byk[1][0], 3), per_seed
out = {}
for arm in ("a1", "a2", "a2l", "a3"):
    s20, s6 = score("fit_read", arm), score("fit_read6k", arm)
    keep = 6000 if s6[0] > s20[0] else 20000
    out[arm] = dict(steps_20000=s20, steps_6000=s6, kept=keep)
    print(arm, "20k", s20, "6k", s6, "->", keep)
print("a0", score("fit_read", "a0"))
(H / "steps_choice.json").write_text(json.dumps(out, indent=2) + "\n")
