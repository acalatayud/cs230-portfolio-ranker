# Running v2 on the GPU machine (RTX 3070)

Step-by-step commands for the certified ranker v2 on the 500/1000-stock panel: news (FinBERT), earnings (EDGAR),
deep forecasters, rolling-origin evaluation, then the test set once. Run every command from the **main repo
root** (`cs230-portfolio-ranker/`) with its uv environment. On Windows, use WSL2 (Ubuntu): the scripts use Linux
paths and `fork` for parallel backtests.

The runtimes below are estimates (3070, about 8 CPU cores), not measured end to end.

## 0. Setup (once)

```bash
git clone <your repo> && cd cs230-portfolio-ranker
curl -LsSf https://astral.sh/uv/install.sh | sh          # if uv is missing
uv sync                                                    # Python 3.12, torch with CUDA, transformers, cvxpy, pyarrow
uv run python -c "import torch; print(torch.cuda.is_available())"     # must print True
export PYTHONPATH=cs230-dv/src                             # the panel code lives in cs230-dv
```

Copy the data from the Mac (`data/` is not in git): `data/raw/edgar/submissions.zip`,
`data/raw/fnspid/full_history.zip`, `data/raw/fred/DFF.csv` and the whole `data/processed/` folder (panel.npz,
panel_1000.npz, edgar/ticker_map.parquet, prices/). If you can't copy them, rebuild with step 1 of `run_all.sh`
(`build_prices.py`, `build_edgar_map.py`, `build_panel.py`), then
`uv run python cs230-dv/scripts/main_panel/build_panel_n.py 1000 data/processed/panel/panel_1000.npz`
(run with `PYTHONPATH=src`).

## 1. Downloads (start first: hours)

The SEC requires a contact in the User-Agent: put your own email there. Skip `All_external.csv`: it is never used.

```bash
mkdir -p data/raw/{fnspid,edgar,finbert,fred}
curl -fL -C - -o data/raw/fnspid/nasdaq_exteral_data.csv \
  https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv     # ~22 GB
curl -fL -A "CS230 research <your-email>" -o data/raw/edgar/companyfacts.zip \
  https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip                                # ~1.2 GB
for f in config.json vocab.txt tokenizer_config.json special_tokens_map.json model.safetensors; do
  curl -fL -o data/raw/finbert/$f https://huggingface.co/ProsusAI/finbert/resolve/main/$f; done
```

`curl -C -` resumes an interrupted download: rerun the same command.

## 2. FinBERT news features (GPU, ~1-2 h)

Main repo code, unchanged: headlines dated D count from the first trading day after D.

```bash
uv run python src/build_news.py          # streams the 22 GB file -> data/processed/news/headlines.parquet
uv run python src/finbert_news.py        # FinBERT fp16 on CUDA -> data/processed/panel/news.npz
```

`news.npz` is aligned to the panel's tickers, which are the same in `panel.npz` and `panel_1000.npz`.

## 3. Earnings events (CPU, ~10-30 min)

```bash
uv run python -m portfolio_ranker.panel.earnings --root . --panel data/processed/panel/panel_1000.npz
```

This writes `data/processed/earnings/announcements.csv` (8-K item 2.02 dates; releases after 16:00 New York time
count from the next day) and `sue.csv` (standardized unexpected earnings, usable after the 10-Q / 10-K filing date).
Check the log: most of the ~1800 tickers should have announcements.

## 4. Deep forecasters (GPU, overnight)

Two runs: price only, and price + news + earnings. Comparing them shows whether news and earnings improve the
forecasts. Each refits every year from 2012 (3 seeds × risk + return models). The first run also writes the HAR
reference.

```bash
uv run python -m portfolio_ranker.panel.forecast --panel data/processed/panel/panel_1000.npz \
    --out data/processed/forecasts --device cuda
uv run python -m portfolio_ranker.panel.forecast --panel data/processed/panel/panel_1000.npz \
    --news data/processed/panel/news.npz --earnings data/processed/earnings \
    --out data/processed/forecasts --device cuda
```

Outputs in `data/processed/forecasts/`: `har.npz`, `deep_price.npz`, `deep_price_news_earn.npz`, and for each
deep run `<tag>_training.csv` (epochs, dev loss) and `<tag>_scores.csv`. The scores cover each year up to 2020:
QLIKE (lower is better) and volatility rank IC of deep vs HAR vs trailing volatility, plus the return rank IC
with its t-statistic. The test years are not scored here.

Sanity checks before going on:
- deep QLIKE below trailing volatility's in most years;
- volatility IC around 0.5-0.6;
- return IC small (0.00-0.04). That is normal for weekly returns, and the evaluation scales it down by its
  previous-year IC.

## 5. Development evaluation, 2015-2020 (CPU + GPU, a few hours each)

The same command for 500 and 1000 stocks, plus a cost check for 1000. Results go to `cs230-dv/experiments/`.

```bash
COMMON="--panel data/processed/panel/panel_1000.npz --news data/processed/panel/news.npz \
  --earnings data/processed/earnings --forecasts data/processed/forecasts/deep_price_news_earn.npz \
  --har data/processed/forecasts/har.npz --device cuda --workers 8"

uv run python -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_500  $COMMON --top-n 500 --ablations
uv run python -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_1000 $COMMON --ablations
uv run python -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_1000_cost25 $COMMON --illiquid-cost 0.0025
```

If `--device cuda` gives trouble, use `--device cpu`: the policy network is small.

Each directory gets:
- `summary.md`: start here;
- `ce_by_goal.csv`, `ce_by_year.csv`;
- `deltas.csv`: every strategy minus the strongest baseline, "Markowitz + deep risk + deep returns";
- `vs_ours.csv`: ours minus every strategy, with 95% block-bootstrap intervals and Holm-adjusted p-values;
- `consistency.csv`, `per_goal.csv` (turnover, breaches, drawdown), `ranker_choices.csv`, `ranker_selection.csv`;
- `weekly.csv.gz`, `run.json`.

`git add cs230-dv/experiments/v2_dev_*` and push. The tables are small; logs stay local.

## 6. Freeze, then the test set once

1. Read the development results and decide what you will report. Fill in `cs230-dv/experiments/PREREGISTERED.md`
   and commit it, **before** the test run.
2. Run the same commands with `--test` (2021-01 to 2023-11, models retrained every January on all earlier data):

```bash
uv run python -m portfolio_ranker.panel.run cs230-dv/experiments/v2_test_500  $COMMON --top-n 500 --ablations --test
uv run python -m portfolio_ranker.panel.run cs230-dv/experiments/v2_test_1000 $COMMON --ablations --test
```

The script refuses to overwrite a finished test run. Report the result whatever it is.

## Troubleshooting

- **Out of GPU memory in step 4:** add `--device cpu` (slow), or close other GPU programs. Batches are 4 weeks of
  1000 stocks.
- **`news.npz has a different number of days`:** rebuild the news after the panel (step 2 uses
  `data/processed/panel/panel.npz`).
- **`ImportError: pyarrow`** in step 3: you are not in the main repo's uv environment (`uv run ...`), or run
  `pip install pyarrow`.
- **Quick check that the code runs, without data:**
  `uv run python -m portfolio_ranker.panel.run /tmp/syn --synthetic --seeds 1 --wf-epochs 1`.
