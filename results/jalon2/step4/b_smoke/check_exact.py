"""Sanity of solver B on the 20 smoke rows: exact -log P at beta_S = log|Sat_S| + 1 must repair optimally (theorem 4.4)."""
import json, math, random
from pathlib import Path
from constrained_trace_ebm import jalon2_arms as J
from constrained_trace_ebm.dataset import FIT, load_corpus
from constrained_trace_ebm.exact import dp
ROOT = Path(__file__).resolve().parents[4]
corpus = load_corpus(ROOT / "data/corpus_j1")
reg = json.loads((ROOT / "results/jalon2/step1/registry_fit.json").read_text())
fit = {h for h, r in corpus.roots.items() if r.tuning_split == FIT}
machines = set(sorted(fit & {r["machine"] for r in reg})[32:64])
rows_e = [r for r in json.loads((ROOT / "data/corpus_j1/option_e.json").read_text())["traces"] if r["split"] == FIT and r["fsm_hash"] in machines]
_, rules = J.source_rules(corpus, rows_e)
reg = sorted((r for r in reg if r["machine"] in machines), key=lambda r: r["id"])
ok = 0
for row in random.Random(20261125).sample(reg, 20):
    A = J._automaton(row["rule_id"], rules[row["rule_id"]], row["length"])
    beta = dp.log_sat_size(A) + 1
    d = J.D.round_grad(J.D.neg_log_p_torch(A), A, tuple(row["events"]), beta)
    ok += d.optimal_success
print("exact B optimal", ok, "/ 20")
