---
---

# Beyond Bought-Together
#### Actionable cross-sell versus popularity in grocery baskets

CSCI 5502 Data Mining, University of Colorado Boulder. Bhaveeasheshwar Eswaran and Raghavendra Kumaran.

**[Final report (PDF, ACM format)](https://github.com/bhav06-10/Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets/blob/main/reports/final_report.pdf)** · **[Code and data instructions](https://github.com/bhav06-10/Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets)**

**In one paragraph.** "Frequently bought together" lists mostly rediscover staples. We show that once popularity is removed, grocery associations do find categories a household will add for the first time, that this replicates at a second retailer, and that the weak associations can be filtered out in advance. The result is a routed table: 1,835 pairs that earn a bundle slot (81% still beat chance in a held-out quarter, against 56% for the usual co-occurrence ranking), 73 categories that need a timed reminder instead, and about 21,500 pairs best left alone.

## Introduction

A grocery retailer gets only a few chances to influence a shopper: an endcap, a "frequently bought together" slot, one email. Most systems fill those slots by ranking pairs on how often they appear together. That ranking is dominated by staples. Bread and milk share thousands of baskets because almost everyone buys both, so suggesting milk to someone buying bread changes nothing.

Frequency also blurs two behaviours that need opposite responses. Some categories are bought on a schedule, like detergent every five weeks, and need a **timed reminder**. Others genuinely go together, like pasta and sauce, and need a **bundle**. The decision this project serves is: given a fixed budget of slots and nudges, which associations deserve one, and which kind?

![Routing an association to its intervention](figures/routing-diagram.svg)

*An association earns a nudge only if it beats chance, and the kind of nudge depends on its timing. Leaving popularity co-occurrence alone is an explicit output.*

**Stakeholders.** Category managers (which pairs to place together), CRM teams (reminders and bundle offers are two different campaigns), shoppers (helped by relevant suggestions, put off by obvious ones), and store operations (bundles change shelf layout and demand).

### Research questions

The questions form one argument. RQ2 is the primary question.

| | Question | Why it matters |
| --- | --- | --- |
| **RQ1** | Which measure ranks pairs honestly? How often does lift call a pair associated when later data says it is not? | If the ranking is wrong, everything built on it is wrong |
| **RQ2** | Does a chance-aware ranking find real cross-sell, beating popularity and the household's own history on categories new to the household? | The core claim: association adds something popularity cannot |
| **RQ3** | Which associations will last? Can we predict which above-chance rules fail next quarter? | A bundle slot should go to a pair that will still hold |
| **RQ4** | Bundle or reminder? Which categories follow a household's own cycle, can we predict when, and does trip order add anything beyond taste? | Decides which associations get a reminder instead of a bundle |

## Data

### Provenance: the Kaggle file is not what it seems

We started with the popular [Kaggle Groceries dataset](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) (38,765 rows, member number, date, item). An audit showed it is the 30-day [arules Groceries](https://search.r-project.org/CRAN/refmans/arules/html/Groceries.html) receipts with member numbers and dates that behave like random labels.

![Item counts in the Kaggle file against the arules receipts](figures/fig01_provenance_fingerprint.png)

*All 167 Kaggle items appear in the arules receipts with almost identical popularity (log r = 0.994), and even share the same two stray trailing spaces. Members re-buy items exactly as often as random shuffling predicts (2,919 against 2,930 ± 44), with no weekday pattern. So the customer and time questions cannot be answered from this file; we keep it as a placebo.*

### Sources used

| Source | One row is | Size | Used for |
| --- | --- | --- | --- |
| [The Complete Journey](https://cran.r-project.org/web/packages/completejourney/vignettes/completejourney.html) (84.51°, CC0) | A product line in a household's trip | 1.47M lines, 2,469 households, 433 stores, all of 2017 | All RQs, main test |
| [arules Groceries](https://search.r-project.org/CRAN/refmans/arules/html/Groceries.html) | One till receipt | 9,835 receipts, 30 days | RQ1, RQ2 cross-check |
| [Kaggle Groceries](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) | An item on a member-date | 38,765 rows | Audit and placebo |
| [Instacart 2017](https://www.kaggle.com/c/instacart-market-basket-analysis) | An item in an online order | 20,000 sampled users, 134 aisles | RQ2 and RQ4 replication |
| [dunnhumby Carbo-Loading](https://www.dunnhumby.com/source-files/) | A product line | Pasta, sauce, pancake mix, syrup | RQ1 known complements |

### Data dictionary (Complete Journey)

| Field | Meaning | Type |
| --- | --- | --- |
| household_id, basket_id, store_id | Household, receipt and store identifiers | ID |
| product_id → product_category, department | Product mapped to one of 295 categories in 15 departments | Categorical |
| transaction_timestamp, week | When the trip happened | Datetime, int |
| quantity, sales_value, discounts | Units, dollars, retailer and coupon discounts | Number |
| promotions (display, mailer) | Whether a product was on display or in the mailer that store-week | Flag |
| demographics | Age, income, household size, kids (801 households) | Categorical, evaluation only |

### Preparation and quality

- Items are **categories**, so a basket is a binary vector. 295 categories, 140,757 baskets, 2,467 households after cleaning.
- Dropped 14 service departments (fuel lines carry quantities up to 89,638 gallons) and 4,836 lines without a product match.
- **Staples** are the top 5% of categories by basket share (15 categories, such as soft drinks and milk).
- Kaggle file: day-first date parsing (39% of dates are ambiguous), 440 trailing-space labels and 759 duplicate rows fixed.
- Every download is MD5-checked; no data is stored in the repository.

**Bias and ethics.** Complete Journey households are frequent shoppers at one retailer, not a random sample. Grocery histories can reveal health, religion or income, so we publish only aggregate category- and pair-level results. Demographics cover only a third of households, so subgroup checks can show large gaps but cannot prove fairness.

### Key exploration: popularity dominates co-occurrence

![Lift against strength above chance for the most frequent pairs](figures/fig05_popularity_vs_strength.png)

*Against a swap-randomized baseline that keeps every basket's size and every category's popularity fixed, only 19% of frequent Complete Journey pairs beat chance. 58% of pairs with lift above 1 do not, and none of the 20 most frequent pairs is among the 20 strongest. Milk with soft drinks has lift 1.29 but appears less often than chance predicts.*

## Models and Evaluation

### Validation strategy

- **Time split.** Fit on January to June 2017, tune on July to September, test **once** on October to December after refitting with frozen settings. Every feature uses only the fit window.
- **Basket completion.** Each test basket with 2+ categories gives one query per category: hide it, rank everything else. 263,004 test queries from 2,294 households.
- **Repeat vs cross-sell.** 87% of hidden categories are ones the household already buys. Only the rest are a cross-sell opportunity.
- **The cross-sell protocol.** For the 32,070 queries where the hidden category is new to the household and not a staple, *every* model may only recommend new, non-staple categories. Popularity then becomes the signal-free reference. We added this after the Kaggle placebo showed that the naive comparison rewards any model that merely avoids staples.
- **Uncertainty.** 95% intervals from a paired household bootstrap (1,000 resamples), Holm-corrected.

### Methods

| RQ | Task | Baseline | Candidates | Metric |
| --- | --- | --- | --- | --- |
| RQ1 | Predict next-half pair strength | Lift | Swap-null strength; EBGM (empirical Bayes) | MAE, sign errors |
| RQ2 | Basket completion ranking | B0 popularity; B1 household frequency | C1 FP-Growth rules; C2 null-calibrated naive Bayes; C3 LightGBM LambdaMART hybrid | Recall@10 |
| RQ3 | Classify rules that fail next quarter | "All survive" | Logistic regression; LightGBM | PR-AUC |
| RQ4 | Time to rebuy; next-trip ranking | Household median gap; household taste | Discrete-time hazard; Markov chain; NMF missions | C-index, Brier, Recall@10 gain |

All tuning used July to September only: small grids for C1 and C2, 10 random-search trials for C3. Code for every step is in [`src/m3/`](https://github.com/bhav06-10/Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets/tree/main/src/m3).

```python
# The cross-sell protocol (simplified from src/m3/harness.py):
# every model may rank only categories that are new to the household and not staples
if crosssell:
    S[:, staples] = -np.inf                       # no staples for anyone
    S[household_freq[members] > 0] = -np.inf      # nothing the household already buys
ranks = rank_of(S, hidden)                        # where the hidden category landed
```

### RQ1: lift misleads

![RQ1 measures](figures/fig11_rq1_measures.png)

| Measure | MAE on next-half log ratio | Positive now, below chance later |
| --- | --- | --- |
| Lift | 0.89 | 60% |
| Swap-null strength | 0.21 | 19% |
| EBGM | **0.21** | **17%** |

*21,354 pairs. Shrunk measures cut the error by three quarters. On Carbo-Loading, where pairs are strong and well supported, all three measures recognise known complements (AUC 0.85 to 0.87): lift's problem is thin counts in the long tail.*

### RQ2: association finds real cross-sell

![RQ2 comparison](figures/fig09_rq2_comparison.png)

| Model | All queries | Repeat | **Cross-sell** |
| --- | --- | --- | --- |
| B0 popularity | 28.9% | 32.2% | 20.8% |
| B1 household frequency | 38.9% | 44.8% | 20.8% |
| C1 FP-Growth rules | 33.5% | 37.0% | 27.7% |
| C2 null-calibrated naive Bayes | 28.1% | 30.3% | 29.9% |
| C3 LambdaMART hybrid | **43.0%** | **48.6%** | **31.5%** |

*Recall@10 on the test quarter; every difference is significant after Holm correction. C3 beats the household's own history on reminders (+4.1 points) and popularity on cross-sell (+10.7). The transparent C2 gets most of the cross-sell gain. Household history cannot help with categories the household has never bought.*

**Controls and replication.** On the Kaggle placebo nothing beats popularity (C2 19.4% vs 24.1%), as a leak-free harness should show. On Instacart, with settings tuned on Complete Journey and untouched, association again beats popularity on new aisles (35.3% vs 29.0%).

![Outside validation](figures/fig18_external_validation.png)

**Is it real gain, or the holidays?** Two final robustness checks on the saved test results:

![Robustness](figures/fig19_robustness.png)

*Left: weighting each hit by how unlikely the household was to buy that category anyway. Household history keeps only 71% of its hits (many are near-certain repeats); C3 still leads it by 4.1 points (31.8% vs 27.7%). Cross-sell hits are almost unchanged, because new categories are rarely "inevitable". Right: the model order and a 10 to 11 point gain over popularity hold in October, November and December alike.*

### RQ3: fragile rules are predictable

![RQ3 reliability](figures/fig12_rq5_reliability.png)

*24% of above-chance rules fail the next quarter. Logistic regression flags them with PR-AUC 0.61 against 0.24 for "all survive", and beats LightGBM (0.54), so we keep the simpler model. Rules resting on few baskets are the fragile ones. Rules mined in half the stores hold in the other half 77% of the time.*

### RQ4: bundle or reminder

![RQ4 timing](figures/fig14_rq3_survival.png)

| Model | C-index | Reminder within 7 days |
| --- | --- | --- |
| Household median gap | 0.48 | 32% |
| Discrete-time hazard (logistic) | **0.66** | 28% |
| Discrete-time hazard (LightGBM) | **0.66** | 30% |

*Hazard models rank who will rebuy first far better than the median-gap rule, but no model picks the exact day better. Only 12% of long-enough histories are regular (8% by chance), mostly detergents, deodorants and cat litter. Adding trip-to-trip sequence to household taste changes next-trip Recall@10 by −0.3 points: cross-visit co-purchase is taste, not sequence.*

### Errors and subgroups

- Cross-sell is hardest in small baskets (C3: 20.8% with two categories, 33.8% with ten or more).
- Misses are seasonal and impulse items: Christmas goods, liquor, foil trays.
- Across income, household size and kids, C3's cross-sell recall stays within 28.6% to 31.3%.
- SHAP: C3 relies on household frequency, then EBGM, days since last purchase and rule confidence.

## Results and Conclusion

### The routed table

![Routing](figures/fig17_routing.png)

*1,835 pairs earn a bundle slot (762 across departments): above chance in January to September and in the latest quarter, partner not a staple, under 50% predicted chance of failing. 81% still beat chance in October to December, against 56% for the same number of top co-occurrence pairs. 73 categories get timed reminders. The other 21,551 frequent pairs are left alone; only 6% of them beat chance in the held-out quarter.*

### Direct answers

| RQ | Answer |
| --- | --- |
| **RQ1** | Lift is the wrong default: 60% of its positive calls are below chance half a year later. Shrunk measures (EBGM, swap-null strength) cut this to 17 to 19%. |
| **RQ2** | Yes. On categories new to a household, association beats popularity by 7 to 11 points of Recall@10, replicates on Instacart (+6), holds every test month and survives discounting predictable purchases. |
| **RQ3** | Yes. Rules built on thin evidence fail; a logistic model flags them (PR-AUC 0.61 vs 0.24). |
| **RQ4** | Timing tells you *who* is due for a reminder, not *which day*. Trip order adds nothing beyond household taste, so there is no "next-trip" route. |

### Why it matters

Spend bundle slots on the routed table, send replenishment reminders to households a hazard model ranks as due, and leave popularity co-occurrence alone. A transparent model (C2) gets most of the benefit, which matters for teams that must explain recommendations to category managers.

### Limitations

- **Offline hits are not sales.** No dataset records what happens after a recommendation. Our incremental-hit check discounts predictable purchases but is not a causal estimate.
- **The promotions test was inconclusive.** Promoting a lead category did not measurably lift its partner (−0.08, interval −0.23 to 0.06), but even own-promotion lift was only about 3%, so the test has little power.
- **One retailer, one year, categories not products.** Instacart replicates the main findings but is also one retailer.
- **Holiday test quarter.** The month-by-month check shows the ranking holds, but seasonal items dominate the misses.

### Future work

An A/B test of routed bundles against co-occurrence bundles; rolling-origin evaluation over several years; the hybrid on Instacart without retailer-specific features; product-level routing; and a recipe-ingredient prior for cold-start complements.

## Team

<img src="figures/bhaveeash.svg" alt="Bhaveeasheshwar Eswaran" width="140" /> <img src="figures/raghavendra.svg" alt="Raghavendra Kumaran" width="140" />

| Member | Contribution |
| --- | --- |
| **Bhaveeasheshwar Eswaran** (MS Data Science, CU Boulder) | Problem framing and research questions; the chance-baseline and EBGM association-strength methods; replenishment timing and sequence-versus-taste analysis; the evaluation harness and recommenders; reproducibility setup, report and website |
| **Raghavendra Kumaran** (Graduate student, CU Boulder) | Data ingestion and basket construction; cleaning and data quality checks; visualization of the exploration and results; coordination, documentation and website support |

## References

1. R. Agrawal, T. Imieliński, A. Swami. Mining association rules between sets of items in large databases. SIGMOD 1993.
2. R. Agrawal, R. Srikant. Fast algorithms for mining association rules. VLDB 1994.
3. J. Han, J. Pei, Y. Yin. Mining frequent patterns without candidate generation. SIGMOD 2000.
4. S. Brin, R. Motwani, J. Ullman, S. Tsur. Dynamic itemset counting and implication rules for market basket data. SIGMOD 1997.
5. P.-N. Tan, V. Kumar, J. Srivastava. Selecting the right objective measure for association analysis. Information Systems, 2004.
6. A. Gionis, H. Mannila, T. Mielikäinen, P. Tsaparas. Assessing data mining results via swap randomization. ACM TKDD, 2007.
7. W. DuMouchel. Bayesian data mining in large frequency tables. The American Statistician, 1999.
8. M. Hahsler, K. Hornik, T. Reutterer. Implications of probabilistic data modeling for mining association rules. 2006.
9. C. Burges. From RankNet to LambdaRank to LambdaMART: an overview. Microsoft Research, 2010.
10. G. Ke et al. LightGBM: a highly efficient gradient boosting decision tree. NeurIPS 2017.
11. S. Rendle, C. Freudenthaler, L. Schmidt-Thieme. Factorizing personalized Markov chains for next-basket recommendation. WWW 2010.
12. M. Li, S. Jullien, M. Ariannezhad, M. de Rijke. A next basket recommendation reality check. ACM TOIS, 2023.
13. D. Jannach, M. Jugovac. Measuring the business value of recommender systems. ACM TMIS, 2019.
14. P. Allison. Discrete-time methods for the analysis of event histories. Sociological Methodology, 1982.
15. Data: 84.51° The Complete Journey (R package completejourney); Instacart 2017; dunnhumby Carbo-Loading; Kaggle Groceries (H. Dedhia).

The full reference list is in the [report](https://github.com/bhav06-10/Beyond-Bought-Together-Actionable-Cross-sell-vs.-Popularity-in-Grocery-Baskets/blob/main/reports/final_report.pdf). We thank the CSCI 5502 instructor and course assistants for feedback across the milestones, and the data providers for making their data public.
