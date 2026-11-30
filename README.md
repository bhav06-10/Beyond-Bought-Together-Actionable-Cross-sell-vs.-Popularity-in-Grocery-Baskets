# Beyond Bought-Together

Actionable cross-sell versus popularity in grocery baskets. Final project for CSCI 5502 Data Mining, University of Colorado Boulder.

- **Website:** https://bhav06-10.github.io/Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets/
- **Final report (ACM format):** [`reports/final_report.pdf`](reports/final_report.pdf), LaTeX source in [`reports/latex/`](reports/latex/)
- **Team:** Bhaveeasheshwar Eswaran, Raghavendra Kumaran

## What the project does

"Frequently bought together" lists rank pairs by co-occurrence, which mostly rediscovers staples and mixes up scheduled replenishment with genuine cross-sell. We route every frequent pair to a **bundle**, a **timed reminder**, or **no action**, and test each route on data the models never saw.

| RQ | Question | Answer |
| --- | --- | --- |
| RQ1 | Which measure ranks pairs honestly? | Lift gets the sign wrong for 60% of positive pairs half a year later; EBGM 17%, swap-null strength 19% |
| RQ2 (primary) | Does a chance-aware ranking find real cross-sell? | Cross-sell Recall@10: popularity 20.8%, FP-Growth 27.7%, null-calibrated naive Bayes 29.9%, LambdaMART hybrid 31.5%; replicates on Instacart (29.0% vs 35.3%); holds every test month and after discounting predictable purchases |
| RQ3 | Which associations will last? | Fragile rules are predictable: PR-AUC 0.61 vs 0.24 baseline |
| RQ4 | Bundle or reminder? | Timing ranks who is due (C-index 0.66 vs 0.48) but not the exact day; trip order adds nothing beyond taste |
| Deliverable | Routed table | 1,835 bundle pairs, 81% still above chance next quarter vs 56% for top co-occurrence pairs; 73 reminder categories |

## Reproduce everything

```bash
git clone https://github.com/bhav06-10/Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets.git
cd Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets
python -m venv .venv && source .venv/bin/activate      # Python 3.13 (or: conda env create -f environment.yml)
pip install -r requirements.txt
# put Groceries_dataset.csv in data/raw/ (see data/README.md); everything else downloads itself
make all        # = make m2 (about 5 min) + make m3 (about 40 min)
```

`make all` downloads and hash-checks the data, then runs every step below in order. Seeds, split dates and hyperparameter grids are in `config.yaml`; every headline number is written to `reports/numbers.json`, every table to `reports/tables/`, every figure to `figures/`. The Instacart and Carbo-Loading checks need a manual download (see `data/README.md`) and skip cleanly without it. `make tidy` removes generated outputs.

**The final analysis pipeline is `src/` plus `src/m3/step01` to `step18`, run by the `Makefile`.** There are no notebooks.

### Which script produces which result

| Result (report / website) | Make target | Script | Output |
| --- | --- | --- | --- |
| Data download and hash check | `make data` | `src/acquire.py` | `data/raw/`, `data/manifest.yaml` |
| Cleaning, line tables | `make clean_data` | `src/clean.py` | `reports/tables/cleaning_log.csv` |
| Provenance audit of the Kaggle file | `make audit` | `src/audit.py` | fig 1, 2 |
| Chance baseline, popularity vs strength (EDA) | `make pairs` | `src/pairs.py` | fig 3, 4, 5 |
| Repurchase, next visit, stability (EDA) | `make temporal` | `src/temporal.py` | fig 6, 7, 8 |
| Companion tables, features, query sets | `make m3_data` | `step01` to `step03` | `data/processed/m3/` |
| RQ2 baselines, tuning, LambdaMART, final test | `make m3_rq2` | `step04` to `step07` | fig 9, `m3_rq2_test.csv`, `m3_rq2_pairwise.csv` |
| RQ2 placebo and arules cross-check | `make m3_rq2` | `step08_crosscheck.py` | fig 10 |
| Rule redundancy and obviousness | `make m3_rq2` | `step17_rule_redundancy.py` | `m3_rq2_rule_redundancy.csv` |
| RQ1 pair measures (+ Carbo-Loading) | `make m3_rq1` | `step09_rq1_measures.py` | fig 11, `m3_rq1_measures.csv` |
| RQ3 fragile rules | `make m3_rq5` | `step10_rq5_reliability.py` | fig 12 |
| Promotions check | `make m3_promo` | `step11_promotions.py` | fig 13 |
| RQ4 repurchase timing | `make m3_rq3` | `step12_rq3_survival.py` | fig 14 |
| RQ4 sequence vs taste | `make m3_rq4` | `step13_rq4_sequence.py` | fig 15 |
| Errors, subgroups, SHAP | `make m3_errors` | `step14_errors.py` | fig 16, `m3_err_*.csv` |
| Instacart and Carbo-Loading validation | `make m3_external` | `step15_external.py` | fig 18 |
| Routed table | `make m3_routing` | `step16_routing.py` | fig 17, `m3_routed_*.csv` |
| Incremental hits, month-by-month test | `make m4_robustness` | `step18_robustness.py` | fig 19, `m4_*.csv` |

Note on naming: the scripts keep their Milestone 3 file names. In the final report, "RQ3 which associations will last" is `step10_rq5_reliability.py`, and "RQ4 bundle or reminder" combines `step12_rq3_survival.py` and `step13_rq4_sequence.py`.

## Data

| Source | Size | Used for | Redistributed here? |
| --- | --- | --- | --- |
| The Complete Journey (84.51°, R package `completejourney`, CC0) | 1.47M lines, 2,469 households, 2017 | All RQs | No, downloaded by `make data` |
| arules Groceries (Hahsler et al., 2006) | 9,835 receipts, 30 days | RQ1, RQ2 cross-check | No, downloaded by `make data` |
| Kaggle Groceries (Heeral Dedhia) | 38,765 rows | Provenance audit, placebo | No, manual download |
| Instacart 2017 | 20,000 sampled users | RQ2, RQ4 replication | No, manual download |
| dunnhumby Carbo-Loading | 4 categories | RQ1 known complements | No, manual download |

Full provenance, terms and expected file paths: [`data/README.md`](data/README.md). The repository contains no raw data, credentials, or household-level rows; tables under `reports/tables/` are aggregates at category or pair level.

## Repository structure

```
README.md, requirements.txt, environment.yml, config.yaml, Makefile
data/               README.md (provenance, download steps, paths), label_map.csv, manifest.yaml
src/                Milestone 2 pipeline: acquire, clean, audit, pairs, temporal (+ shared helpers)
src/m3/             modeling and evaluation, one script per step (step01 to step18)
figures/            figures 1 to 19, generated by make all
reports/            final_report.pdf, latex/ (report source), numbers.json, tables/
reports/archive/    earlier milestone reports and the Milestone 3 rubric checklist
docs/               the project website (GitHub Pages)
```

## Data use and privacy

Do not commit credentials, raw data, or anything that could re-identify a household. Household IDs appear only in processed files on your own machine, and results are reported only at the aggregate category or pair level.
