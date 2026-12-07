"""Fixed project settings: data, universe, splits and market frictions.

Tunable hyperparameters live in experiments/<name>/params.json (see params.py), not here.
"""
from pathlib import Path

DATA_DIR = Path("data")                # downloaded and cached data
EXPERIMENTS_DIR = Path("experiments")  # one directory per experiment (params.json, weights, results)

# Starter universe: large US stocks listed since before 2005, with their sector.
# Start small so everything runs quickly; expand later (e.g. to all FNSPID companies).
UNIVERSE = {
    "AAPL": "Technology", "MSFT": "Technology", "INTC": "Technology", "CSCO": "Technology",
    "ORCL": "Technology", "IBM": "Technology",
    "JPM": "Financials", "BAC": "Financials", "WFC": "Financials", "GS": "Financials",
    "JNJ": "Health Care", "PFE": "Health Care", "MRK": "Health Care", "UNH": "Health Care",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "PG": "Consumer Staples", "KO": "Consumer Staples", "PEP": "Consumer Staples",
    "WMT": "Consumer Staples", "MO": "Consumer Staples",
    "HD": "Consumer Discretionary", "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary", "AMZN": "Consumer Discretionary",
    "CAT": "Industrials", "GE": "Industrials", "MMM": "Industrials", "HON": "Industrials",
    "BA": "Industrials",
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities",
    "T": "Communication Services", "VZ": "Communication Services", "DIS": "Communication Services",
}
# Extra labels used by goals that exclude things ("no tobacco", "no oil").
TAGS = {"MO": ["tobacco"], "XOM": ["oil"], "CVX": ["oil"], "COP": ["oil"]}
MARKET = "SPY"  # used for market-wide features only

# Dates. Prices start a year early so the first 60-day windows are complete.
START, END = "2004-01-01", "2024-01-01"  # END is exclusive for yfinance
# Same splits as the milestone (ranker repo, src/common.py), so results line up with its tables.
# Jul-Dec 2020 is in no split, as in the milestone.
SPLITS = {
    "pretrain": ("2005-01-01", "2009-12-31"),   # extra history (incl. 2008) for the risk model and the ranker only
    "train": ("2010-01-01", "2017-12-31"),
    "dev": ("2018-01-01", "2018-12-31"),     # chronological: early stopping and model selection
    "val": ("2019-01-01", "2020-06-30"),     # reported
    "test": ("2021-01-01", "2023-12-31"),    # untouched until the final report
}
# CS230 train-dev set: a random 10% of training weeks, held out of training. Used ONLY to diagnose
# variance (train vs train-dev) and data mismatch / regime change (train-dev vs dev), never to choose
# models: neighbouring weeks share market conditions, so it is optimistic.
TRAIN_DEV_FRACTION = 0.10
MAX_IC = 0.10  # cap on the dev-year IC used to scale return forecasts into expected returns

HORIZON = 5    # trading days per decision (one week)
WINDOW = 60    # trading days of history fed to the sequence model (LSTM)
COST = 0.001   # trading cost per unit of turnover (10 basis points)
MAX_W = 0.10   # largest share of the portfolio in one stock (milestone setting)
TOP_K = 10     # stocks held by top-k dropout (10% each, within MAX_W)
N_DROP = 1     # top-k dropout: at most this many holdings replaced per week

# FRED series (no API key needed): id -> column name
FRED_SERIES = {"VIXCLS": "vix", "DGS10": "t10y", "DFF": "fedfunds"}   # cash earns the federal funds rate

SEED = 0

# Report labels: the main baseline every strategy is compared with, and our method.
MAIN_BASELINE = "Markowitz + HAR risk (main baseline)"
OURS = "Certified ranker (ours)"
