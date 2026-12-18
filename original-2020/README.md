# The 2020 project

*Kept unchanged as the starting point of this rebuild. This was a course assignment from 2020: one notebook, `AssociationRuleMining.ipynb`, run with Python 3.7.7 (from the notebook's metadata).*

## What it does

1. Reads `transactions_by_dept.xlsx`: in-store point-of-sale lines, each with a transaction ID and a store department such as `0982:SPIRITS`.
2. Drops the department number and turns each transaction into a list of departments.
3. One-hot encodes the lists and runs mlxtend's apriori with minimum support 1%, which gives 81 frequent itemsets.
4. Keeps rules with confidence of at least 0.4: five rules, such as WINE → SPIRITS and MASS COSMETICS → BEAUTY CARE.
5. Ends with business recommendations (store layout, "people who bought this also bought") and a table of three other uses of association rules.

The business case and two other markdown cells read as the assignment's own text and are left as they were.

## What the rebuild fixes

A review in 2026 found the problems below. The rebuild's [analysis plan](../docs/analysis_plan.md) says how each one is handled.

**It can't be rerun.** `transactions_by_dept.xlsx` was a course file. It isn't in the repository, and we couldn't find it published anywhere in 2026.

**The data doesn't fit the question.** The business case is an online retailer recommending related *items*. The data is an in-store register at *department* level (hosiery, spirits, barber services), so its rules can't drive a "customers also bought" list.

**The rules were never tested.**
- Nothing checks whether recommending a rule's consequent would have been right on transactions the rules weren't mined from.
- There's no baseline. Recommending best-sellers is the obvious alternative, and the notebook never compares against it.

**Thresholds are arbitrary.** Support 1% and confidence 40% are picked by hand, and nothing shows how the rules change with them, over time, or under resampling.

**No statistics.** Among many candidate pairs, some show high lift by chance. There is no test against independence and no control for testing many pairs.

**The recommendations aren't tied to the numbers.** The store-layout and other-use-case sections don't refer to any result in the analysis.
