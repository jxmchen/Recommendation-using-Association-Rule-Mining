# Recommendation using association rule mining

Would "customers who bought this also bought" suggestions, mined as association rules, have worked for an online retailer? This project mines rules from two years of orders of a UK online giftware retailer ([UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)) and tests them on the orders that came after.

## The answer

**Yes, against best-sellers: the rules found the right product about eight times as often.** In each order of the test period (September to December 2011), each product was hidden in turn, and a method was given the rest of the order to suggest five products. Association rules, topped up with best-sellers, put the hidden product among their five suggestions 16.1% of the time. Best-sellers alone managed 1.9%. The difference, +14.2 percentage points (95% interval +13.6 to +14.8), was the one pre-registered test, and it holds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hit-rates-dark.png">
  <img alt="Test hit rate at 5 suggestions by method: a co-occurrence table 17.7%, one-item rules 17.5%, rules then best-sellers 16.1%, the 2020 settings 9.0%, summed bought-with 8.9%, recent best-sellers 2.1%, best-sellers 1.9%." src="docs/figures/hit-rates.png">
</picture>

**But mining the rules isn't what made it work.** A check added after the test ranked products with a plain co-occurrence table: for each product in the order, the share of past orders with it that also had the candidate. It used no support or confidence thresholds and no significance test, and it scored 17.7%, 1.5 points above the rules. Keeping only rules with a one-product left-hand side also beat the full rule set. The signal is "bought together"; the rule-mining machinery mostly decides what to throw away.

Other findings:

- **The 2020 settings were too strict.** The thresholds the 2020 version used (support 1%, confidence 40%) score 9.0%. Validation picked support 0.2% and confidence 20%, and hit rate kept rising as support fell, all the way to the lowest support tried.
- **Few rules carry over.** Only 24% of rules mined on one nine-month window were found again in the same months a year later. Part of that is noise near the thresholds, but it suggests rules need regular re-mining.
- **Revenue can't be measured here.** A hit in a held-out order isn't a sale the suggestion caused. Sizing an A/B test from this retailer's orders shows its 5,224 identified customers are too few to detect even a 5% lift in revenue per order.

Every number above, and many more, is in [docs/results.md](docs/results.md), generated from the saved results. The [notebook](notebooks/arm_report.ipynb) walks through the same results with the code.

## How it was tested

The [analysis plan](docs/analysis_plan.md) fixed the question, the methods, the thresholds to search and the test before the data was downloaded. Changes made later are listed in its *Deviations* section with dates. The co-occurrence check above is deviation 4.

- **Time order.** Rules were mined on December 2009 to May 2011. Thresholds were chosen on June to August 2011 from a grid of 20 settings. Rules were then mined again on everything up to August 2011, and scored once on September to December 2011.
- **Significance.** Every rule passes Fisher's exact test against independence, with the false discovery rate controlled at 5% over all rules of a mining run.
- **Baselines.** Best-sellers, recent best-sellers, a bought-with score, and the 2020 settings, all built from the same training orders.
- **Uncertainty.** Intervals come from a bootstrap that resamples whole customers, since one customer's orders are alike.
- **Checks.** The scoring, which works out every hidden product's position arithmetically rather than building each list, is checked against lists built one by one. Mining is checked against brute force and mlxtend, and every stage runs end to end on a synthetic copy of the raw workbook.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/differences-dark.png">
  <img alt="Every comparison on the test with its 95% interval, in percentage points. H1, rules then best-sellers minus best-sellers: +14.2; the same at k of 1, 3 and 10: +6.5, +11.2, +18.0; without bulk orders: +14.2. Rules then best-sellers minus summed bought-with: +7.2; minus recent best-sellers: +14.1; minus the 2020 settings: +7.1. Post hoc: minus the co-occurrence table −1.5; one-item rules minus all rules +1.3." src="docs/figures/differences.png">
</picture>

## What next

[Beyond association rules](docs/beyond_association_rules.md) covers methods that use the bought-together signal better: item-to-item models such as EASE, personalised and next-basket models for customers who reorder, and cold start from product descriptions. It also sets out a plan for a more ambitious version of this project.

## The 2020 version

The 2020 version, a course assignment, mined department-level rules from an in-store register and never tested them. It is kept unchanged in [`original-2020/`](original-2020/), with a review of what this rebuild fixes.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run arm all      # downloads the data (45 MB) on first run, then every stage and the report
uv run pytest       # offline, on synthetic data
uv run python scripts/run_notebook.py
```

`uv run arm --help` lists the stages. Every stage saves its results with a fingerprint of the settings, the code, the library versions and the input files, and refuses to load results made from other inputs. Settings are in [configs/default.toml](configs/default.toml).

| Path | What it holds |
| :--- | :--- |
| `src/arm/data/` | Download (pinned by checksum), cleaning, data checks |
| `src/arm/mine.py` | Frequent itemsets, rules, Fisher tests with false discovery rate control |
| `src/arm/recommend.py` | Leave-one-out positions for every method |
| `src/arm/evaluate.py` | Threshold choice, the test, bootstrap comparisons, stability |
| `src/arm/value.py` | A/B test sizing |
| `src/arm/report/` | `docs/results.md` and the figures, light and dark |

## Data and license

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. CC BY 4.0. The data isn't included here: `arm all` downloads it and checks its checksum.

Code: MIT.
