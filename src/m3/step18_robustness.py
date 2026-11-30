"""Step 18 (Milestone 4). Two robustness checks on the RQ2 test, using the per-query results saved
by step 7. Nothing is refitted or retuned.

1. Incremental hits. An offline hit is not extra sales: a household that buys milk every week
   would have bought it without the recommendation. Each hit is therefore weighted by how
   unlikely the household was to buy the hidden category in a basket anyway,
       credit = hit x (1 - p0(h, i)),
       p0(h, i) = (household baskets with i + A * pop_i) / (household baskets + A),
   estimated on January to September only (the same refit window as the test), with A = 5
   pseudo-baskets of shrinkage toward the category's overall basket share pop_i. Incremental
   Recall@10 is the mean credit per query. It is an upper bound on persuasion, not a causal
   estimate, but it stops a model from scoring by predicting the inevitable.
2. Month by month. The test quarter includes the holidays, so cross-sell Recall@10 is reported
   separately for October, November and December with 95% household-bootstrap intervals.

Writes reports/tables/m4_incremental.csv, m4_monthly.csv, m4_incremental_pairwise.csv, figure 19.
"""
import pickle
import numpy as np, pandas as pd
from m3lib import OUT, TAB, FIG, M3, SEED, m3_numbers, holm, household_bootstrap, plt, BLUE, ORANGE, GREEN, GREY, INK
from features import window_features
from harness import crosssell_queries

A = 5.0
K = M3["k"]
F = window_features("fit2")
Q = pickle.load(open(OUT / "queries_test.pkl", "rb"))
Z = np.load(OUT / "rq2_test_results.npz", allow_pickle=True)
names = [str(n) for n in Z["names"]]; ranks = Z["ranks"]; cs_ranks = Z["cs_ranks"]
short = {n: n.split(" ")[0] for n in names}

# ---- baseline propensity p0 per query ---------------------------------------------------------
trips = F["trips"].astype(float)
basket_rate = np.clip(F["hh_freq"], 0, 1)
pop = F["pop"]
p0 = np.empty(Q["n"])
w = Q["mrow"] >= 0
m, i = Q["mrow"][w], Q["hidden"][w]
p0[w] = (basket_rate[m, i] * trips[m] + A * pop[i]) / (trips[m] + A)
p0[~w] = pop[Q["hidden"][~w]]
weight = 1 - p0

qi = crosssell_queries(Q)
rows, credit_all, credit_cs = [], {}, {}
for k, n in enumerate(names):
    hit = (ranks[k] <= K).astype(float); hcs = (cs_ranks[k] <= K).astype(float)
    credit_all[n] = hit * weight; credit_cs[n] = hcs * weight[qi]
    d = pd.DataFrame({"member": Q["member"], "hit": hit, "inc": hit * weight})[Q["warm"]]
    est, _ = household_bootstrap(d, ["hit", "inc"])
    dc = pd.DataFrame({"member": Q["member"][qi], "hit": hcs, "inc": hcs * weight[qi]})
    estc, _ = household_bootstrap(dc, ["hit", "inc"])
    rows.append({"model": n,
                 "open | Recall@10": est.loc["hit", "mean"],
                 "open | incremental Recall@10": est.loc["inc", "mean"],
                 "open | incremental lo": est.loc["inc", "lo"], "open | incremental hi": est.loc["inc", "hi"],
                 "open | incremental share of hits": est.loc["inc", "mean"] / est.loc["hit", "mean"],
                 "cross-sell | Recall@10": estc.loc["hit", "mean"],
                 "cross-sell | incremental Recall@10": estc.loc["inc", "mean"],
                 "cross-sell | incremental lo": estc.loc["inc", "lo"], "cross-sell | incremental hi": estc.loc["inc", "hi"]})
R = pd.DataFrame(rows); R.to_csv(TAB / "m4_incremental.csv", index=False)
print(R.round(4).to_string())
print("mean p0, repeat targets:", round(float(p0[Q["repeat"]].mean()), 4), " explore targets:", round(float(p0[Q["explore"]].mean()), 4))

# ---- paired differences on incremental recall (household bootstrap, Holm) ------------------------
mem_all = pd.factorize(Q["member"])[0]; H = mem_all.max() + 1
rng = np.random.default_rng(SEED); idx = rng.integers(H, size=(M3["bootstrap"], H))
pairs = [("C3 learning-to-rank hybrid", "B1 household frequency"), ("C3 learning-to-rank hybrid", "B0 popularity"),
         ("B1 household frequency", "B0 popularity"), ("C2 null-calibrated naive Bayes", "C1 association rules"),
         ("C1 association rules", "B0 popularity")]
comp = []
for seg, cred, mask, mem in [("open", credit_all, Q["warm"], mem_all), ("cross-sell", credit_cs, np.ones(len(qi), bool), mem_all[qi])]:
    for a, b in pairs:
        diff = (cred[a] - cred[b])[mask]; mm = mem[mask]
        sums = np.bincount(mm, diff, H); cnt = np.bincount(mm, minlength=H)
        boot = sums[idx].sum(1) / np.maximum(cnt[idx].sum(1), 1)
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        comp.append(dict(segment=seg, model=a, versus=b, diff=diff.mean(), lo=np.percentile(boot, 2.5),
                         hi=np.percentile(boot, 97.5), p=max(p, 1 / M3["bootstrap"])))
C = pd.DataFrame(comp); C["p_holm"] = holm(C.p.values); C.to_csv(TAB / "m4_incremental_pairwise.csv", index=False)
print(C.round(4).to_string())

# ---- month by month, cross-sell protocol ---------------------------------------------------------
month = pd.to_datetime(Q["date"][qi]).month
mrows = []
for mo, lab in [(10, "October"), (11, "November"), (12, "December")]:
    sel = month == mo
    for k, n in enumerate(names):
        d = pd.DataFrame({"member": Q["member"][qi][sel], "hit": (cs_ranks[k][sel] <= K).astype(float)})
        est, _ = household_bootstrap(d, ["hit"])
        mrows.append(dict(month=lab, model=n, queries=int(sel.sum()), recall=est.loc["hit", "mean"],
                          lo=est.loc["hit", "lo"], hi=est.loc["hit", "hi"]))
M = pd.DataFrame(mrows); M.to_csv(TAB / "m4_monthly.csv", index=False)
print(M.round(4).to_string())

# ---- Figure 19 ---------------------------------------------------------------------------------
cols = [GREY, "#8c8b85", GREEN, BLUE, ORANGE]
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
y = np.arange(len(R))[::-1]
ax = axs[0]
ax.barh(y + 0.18, R["open | Recall@10"], height=0.34, color=cols, alpha=0.35, label="all hits")
ax.barh(y - 0.18, R["open | incremental Recall@10"], height=0.34, color=cols, label="incremental hits")
for yi, a, b in zip(y, R["open | Recall@10"], R["open | incremental Recall@10"]):
    ax.text(a, yi + 0.18, f"  {a:.1%}", va="center", fontsize=10); ax.text(b, yi - 0.18, f"  {b:.1%}", va="center", fontsize=10, color=INK)
ax.set_yticks(y); ax.set_yticklabels(R.model)
ax.set(xlim=(0, R["open | Recall@10"].max() * 1.3), xlabel="Recall@10, open protocol (faded: all hits; solid: incremental)",
       title="Discounting what the household would buy anyway")
ax = axs[1]
for k, n in enumerate(names):
    s = M[M.model == n]; x = np.arange(3) + (k - 2) * 0.08
    ax.errorbar(x, s.recall, yerr=[s.recall - s.lo, s.hi - s.recall], fmt="o-", color=cols[k], label=short[n], lw=1.5, ms=6, capsize=3)
ax.set_xticks(range(3)); ax.set_xticklabels(["October", "November", "December"])
ax.set(ylabel="Cross-sell Recall@10 (95% household bootstrap)", title="Cross-sell by test month: the order holds every month")
ax.set_ylim(0.17, 0.35); ax.legend(frameon=False, ncol=5, loc="lower center", fontsize=10)
fig.suptitle("Figure 19. Robustness of RQ2: incremental hits and month-by-month test windows", x=0.01, ha="left", fontsize=14.5, y=1.03)
fig.tight_layout(); fig.savefig(FIG / "fig19_robustness.png"); plt.close(fig)

m3_numbers("m4_robustness", dict(shrinkage_baskets=A, mean_p0_repeat=float(p0[Q["repeat"]].mean()),
                                  mean_p0_explore=float(p0[Q["explore"]].mean()),
                                  incremental=R.set_index("model").to_dict("index"), pairwise=C.to_dict("records"),
                                  monthly=M.to_dict("records")))
