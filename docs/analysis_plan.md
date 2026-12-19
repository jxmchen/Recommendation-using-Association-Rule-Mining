# Analysis plan

*Written on 2026-12-18, before the data was downloaded. What's known about the data comes from its UCI page (the columns, the dates, the row count, and that many of the retailer's customers are wholesalers) and from general familiarity with this widely used dataset, such as the non-product stock codes listed in the config. No results from it had been computed. Any later change is listed under [Deviations](#deviations) with its reason; nothing above that section changes once results exist.*

## 1. Question

An online retailer wants a "customers also bought" list: when a customer has some items in their basket, which other items should it suggest? The 2020 project answered with association rules mined from all the data at once and never checked them. This rebuild asks:

- **Q1.** Which products are bought together more often than chance, once testing thousands of pairs is accounted for?
- **Q2.** Would rules mined from past orders have suggested the items that customers went on to buy in later orders?
- **Q3.** Do the rules do better than simple alternatives that need no mining, above all "suggest the best-sellers"? **This is the pre-registered test (section 7).**
- **Q4.** How much do the rules depend on the thresholds chosen, and do they last from one year to the next?
- **Q5.** What would it take to measure their real value? Section 8 sizes an experiment; it doesn't claim a revenue figure.

The 2020 data was in-store sales by department. This rebuild uses item-level online orders, because that's what the 2020 business case describes.

## 2. Data

**UCI Online Retail II** (Chen, 2012, as UCI asks it to be cited; added to UCI in 2019; CC BY 4.0; doi:10.24432/C5CG6D). Every line of every invoice of a UK-based online retailer of giftware from 2009-12-01 to 2011-12-09: 1,067,371 lines. Columns: invoice number, stock code, description, quantity, invoice date and time, unit price, customer ID, country.

`arm download` fetches the file from a pinned URL and records its SHA-256; later stages refuse results made from a different file. Nothing from the data is committed.

## 3. Definitions

**Lines kept.** A line is kept if all of these hold:
- the date of its invoice date-time is from `first_day` to `last_day`, inclusive (the whole dataset);
- its invoice doesn't start with "C" (a cancellation);
- its quantity and unit price are positive;
- its stock code, upper-cased and trimmed, fully matches `product_code_pattern`: five digits, then up to two letters. This drops postage, fees, discounts, samples and manual adjustments, and also a few real products with other codes (such as the `DCGS…` range). The data stage lists the non-matching codes with the most lines and revenue. If one of them is clearly a product sold in quantity, it may be added to the pattern before mining, recorded as a deviation.

Lines with more than `bulk_quantity` (1,000) units are kept and flagged; section 7 uses the flag for a sensitivity analysis. The data stage reports how many lines and baskets each rule removes or flags.

**Revenue** of a basket is the sum of quantity × unit price over its kept lines. Cancellations are not subtracted.

**Basket.** One invoice: the set of distinct stock codes on its kept lines, dated by the invoice's date. Quantities don't matter; a basket either contains an item or doesn't. A cancelled invoice doesn't remove the original order, because the customer chose those items together.

**Item.** A stock code. Its name in tables and figures is its most common description in the training period.

**Customer.** The customer ID. Baskets without one are kept: they count for support and are scored. In the bootstrap, each of them is its own cluster.

## 4. Periods

Periods are compared on the date of each invoice. In `configs/default.toml` they are half-open, `[start, end)`; the table shows first and last days, inclusive:

| Period | First day – last day | Role |
|---|---|---|
| Development train | 2009-12-01 to 2011-05-31 | Mine rules for threshold choice |
| Validation | 2011-06-01 to 2011-08-31 | Choose thresholds |
| Final train | 2009-12-01 to 2011-08-31 | Mine the rules that are tested |
| **Test** | **2011-09-01 to 2011-12-09** | **Scored once. The verdict is decided here.** |

Every method uses only baskets dated before the period it is scored on: best-seller lists, bought-with counts, rules and item names all come from the training period in use. The test period includes the run-up to Christmas, the busiest time of the year; this is stated as a limit, not corrected for.

## 5. Mining (Q1, Q4)

- **Itemsets and rules.** Frequent itemsets of up to `max_len` (3) items on the training baskets. Rules have one item as consequent, `X → y`, because a recommendation is one item. Each rule gets support, confidence, lift, leverage and conviction. The implementation is checked against mlxtend on small examples.
- **Significance.** The family is every rule `X → y` from every frequent itemset of 2 to `max_len` items at the given minimum support, on the baskets being mined (development train for threshold choice, final train for the test), before any confidence filter. Each gets a one-sided Fisher exact test of whether baskets containing `X` contain `y` more often than other baskets do. P-values are adjusted with Benjamini–Hochberg across the family. A rule is kept if its adjusted p-value is at most `fdr` (0.05) and its confidence is at least the minimum.
  - For a pair, `a → b` and `b → a` are the same 2 × 2 table, so that test is counted twice. This is conservative.
  - With tens of thousands of baskets, almost any rule with lift above 1 at these supports may pass. The filter is expected to remove few rules; how many it removes is reported.
- **Threshold choice.** The grid is `min_supports` × `min_confidences`. For each pair, rules are mined on development train and scored on validation (section 6). The pair with the best validation hit rate at `primary_k` for "rules, then best-sellers" is used for the test. Hit rates within `tie_tolerance` (0.001) of the best count as tied; ties go to the higher support, then the higher confidence: fewer rules.
- **The 2020 settings.** Support 1% and confidence 40%, without the significance filter, are mined and scored too, for comparison only.
- **Stability.**
  - Rule count, coverage and validation hit rate across the whole grid.
  - Rules mined from December 2009 to August 2010 against rules mined from December 2010 to August 2011 (`[stability]`), at the chosen thresholds: how many survive. The windows cover the same months, so neither has an autumn run-up.
  - Test hit rate by month.

## 6. Scoring recommendations (Q2)

**Protocol.** Each basket in the scored period with at least two distinct items is used once for each of its items: that item is hidden, and the method gets the rest as the query. The method returns up to `k` items not in the query. It's a hit if the hidden item is among them. A basket's score is its share of hits; **hit rate@k** is the mean over baskets, so a large wholesale basket counts as one basket, not as hundreds of queries.

Items first seen in the scored period can't be suggested by any method. They stay in. The report gives the share of hidden items that are new, and the share of queries whose items are all new.

**Methods:**

| Method | Suggests |
|---|---|
| Best-sellers | The `k` items in the most training baskets |
| Recent best-sellers | The same, counting only the `recent_days` (90) before the scored period |
| Bought-with counts | Items scored by `Σ_q count(q, j) / count(q)` over query items `q`: every pair, no threshold, no test. Query items not seen in training add nothing. Ties go to the best-seller. |
| Rules | A rule fires if its `X` is inside the query and its `y` isn't. Each `y` is ranked by the highest confidence among the rules that fire for it, then by the highest lift among them, then by best-seller order. A rule with a two-item `X` counts only through its confidence. May return fewer than `k`. |
| **Rules, then best-sellers** | The rules' list, filled up to `k` with best-sellers. **The method under test.** |
| 2020 rules, then best-sellers | The same with the 2020 thresholds and no significance filter |

Also reported for each method: coverage (the share of queries that get at least one suggestion from the method itself, not the fill), and hit rate@k for every `k` in `ks` (1, 3, 5, 10).

## 7. The pre-registered test (Q3)

**H1: on the test period, "rules, then best-sellers" has a higher hit rate@5 than best-sellers.**

- The difference is computed on the same baskets, so it is paired.
- Its interval comes from a bootstrap over customers: customers are resampled with replacement, each with all of their test baskets, `bootstrap` (2,000) times, using `run.seed`. Each basket without a customer ID is a cluster of its own and is resampled the same way. The 95% interval is the percentile interval.
- **H1 holds only if the whole interval is above 0.** Otherwise the answer is "not shown", whichever way the estimate points. This is a one-sided test at the 2.5% level.
- **Sensitivity, no verdict:** the same difference on test baskets with no line flagged as bulk.
- No other comparison carries a verdict. "Rules, then best-sellers" against bought-with counts and against recent best-sellers, the 2020 rules, and other `k`, are reported with intervals as description.

**What would count against the rules:** if the interval includes 0, best-sellers are as good as mined rules for this retailer and a store could skip the mining. If the rules win but bought-with counts do as well, the thresholds and the significance filter add nothing over simple counting.

## 8. Value (Q5)

"Bought together" doesn't mean a suggestion would have caused a purchase: many customers would have added the item anyway. Revenue can only be measured with an experiment. The report sizes one: an A/B test of "no suggestions" against "rules, then best-sellers". No revenue gain is claimed.

- **Unit.** Customers are randomised, not orders, because the same customers order again and again. Basket revenue is analysed per order, with the variance inflated by the design effect of orders clustered within customers.
- **Inputs.** Mean `μ` and standard deviation `σ` of revenue per order, and the design effect, are taken from final-train orders with a customer ID, so the test period stays untouched.
- **Size.** Orders per arm `n = 2 (z₁₋α/2 + z_power)² σ² × design effect / (δ μ)²`, for each rise `δ` in `[value] effects` (1%, 2%, 5%), with `power` 0.8 and two-sided `alpha` 0.05. Revenue per order is heavy-tailed, so the same calculation is also shown for revenue winsorised at its 99th percentile.

## 9. Limits stated in advance

- **Leave-one-out isn't the shopping order.** The real sequence in which items went into the basket isn't recorded, so a hidden item may have been added before the others.
- **Wholesale customers.** Many customers buy in bulk for their own shops, which may make baskets larger and more regular than for retail shoppers.
- **One retailer, one product range.** Results apply to this retailer's gift catalogue.
- **Christmas in the test period.** Seasonal items sell in autumn, which may favour recent best-sellers over rules mined across two years.
- **Observational.** Section 8 explains why no revenue claim is made.

## Deviations

**1. Invoices in both sheets; baskets dated by their first line (2026-12-18, step 2, before any mining).** The workbook has one sheet per year, and both sheets hold 1 to 9 December 2010: 1,088 invoices (22,523 lines) appear in both, with identical lines. Each is kept once, so its items and revenue count once; the data stage refuses the file if any copy differs. Also, 82 invoices have lines stamped 1 to 9 minutes apart, none across midnight, so each basket is dated by its first line; no basket changes period because of it. The list of non-product codes that may inform the product pattern uses only lines dated before the test period. Neither was foreseen in section 3; neither depends on what sells together.

**2. The 2020 settings use the same rule shape as the rest (2026-12-18, step 3, before any rule was scored).** The 2020 notebook mined itemsets of any size and kept rules with several items on the right. Here the 2020 thresholds (support 1%, confidence 40%, no test) are applied to the same rules as everything else: up to 3 items, one item on the right, because a suggestion is one item. At 1% support this leaves out 2 frequent 4-item sets in development training and 8 in final training, out of 1,377 and 1,372 frequent itemsets of 1 to 3 items.

**3. A/B sizing over a realistic window (2026-12-18, step 4, post hoc: after the test was scored).** As pre-registered, section 8's inputs span all of final train, so its cluster sizes (orders per customer, design effect) are those of a 21-month experiment, which overstates what a test of a few months needs. Both are reported: the pre-registered figures, and the same calculation from the last 91 days of final train only (`[value] window_days`), labelled post hoc.

**4. Three descriptive checks after the test (2026-12-18, step 5, post hoc: suggested by a review of the test results).** None carries a verdict, and none changes H1 or the chosen thresholds. (a) *Bought-with, highest share*: score(j) = the highest count(q, j)/count(q) over query items, a one-item rule list with no thresholds and no significance test; it asks whether mining adds anything over a co-occurrence table. (b) *One-item rules*: the chosen rule set with two-item antecedents removed, on validation and test. (c) *Variants*: how much of the hit rate comes from hidden items with another variant of the same product (same 5-digit stem, e.g. 22423A and 22423B) in the query.
