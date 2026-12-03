"""The certified ranker on the main repo's FNSPID panel (500 or 1000 stocks, universe changing weekly), with
point-in-time news, earnings and deep risk/return forecasts, a corrected backtest and rolling-origin evaluation.

Self-contained: reads the main repo's panel.npz (and optional news.npz, earnings events, forecast files) but does
not import its code. Entry points: `python -m portfolio_ranker.panel.earnings`, `... .forecast`, `... .run`.
"""
