# Recommendation using association rule mining

*Being rebuilt. This page will be rewritten around the results once they exist.*

Would "customers who bought this also bought" suggestions mined as association rules have worked for an online retailer? This project mines rules from two years of orders of a UK online giftware retailer ([UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)) and tests them on the orders that came after, against simply suggesting the best-sellers.

The test was fixed in the [analysis plan](docs/analysis_plan.md) before the data was downloaded. The 2020 version of this project, a course assignment, is kept unchanged in [`original-2020/`](original-2020/), with a review of what the rebuild fixes.

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run arm all      # downloads the data (45 MB) on first run, then every stage
uv run pytest
```

## License

MIT. The data is © its creator under CC BY 4.0 and isn't included here.
