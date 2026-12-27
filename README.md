# MZTradingBot

A trading bot project for experimenting with stock data and prediction models.

## Data and target

- `main.py` requests roughly three years of daily bars from Alpaca's IEX feed. IEX covers one exchange, so prices and particularly volume differ from consolidated market data; SIP is not available to this project.
- Requests use split-adjusted prices and volume, avoiding artificial returns around stock splits. They do not adjust for dividends or other corporate actions, so these can still affect returns.
- Daily requests conservatively exclude the entire current New York calendar date, even after market close, to avoid incomplete daily bars. The latest available completed bar can therefore be from the previous trading day.
- Features use the current and earlier bars only. The model inputs include each selected feature, its square and cube, and pairwise products of distinct features. Logistic regression predicts whether the next available trading day's close-to-close return is positive; linear regression predicts its numerical value. The last bar has no known next-day label and is excluded.
- Added indicators include the percentage price oscillator (12- and 26-bar EMAs) and Bollinger %B (20-bar mean and two population standard deviations). Both are trailing; %B is undefined when the bands have zero width. These indicators can correlate with other features, and the expanded polynomial inputs increase overfitting risk.
- A forecast using a completed daily bar is available only after that bar is complete. Its close-to-close target is an analytical forecast, not an achievable trading return: a trade placed after observing the close cannot assume a fill at that close. A trading backtest needs explicit entry and exit times, prices, and costs.

## Evaluation

Choose the model with `SELECTED_STRATEGY` in `main.py`. Data is sorted chronologically and split into 60% training, 20% validation, and 20% final holdout. Rows immediately before a split are excluded from the earlier partition because their labels use the next bar. Feature normalization uses training statistics only.

`EVALUATION_SET` defaults to `validation` for model and feature experiments. Set it to `holdout` for a final evaluation after choices are made; repeated tuning against the holdout makes it less independent. The current split is a single time period, so use multiple chronological validation windows before relying on a result. Earlier experiments used the latest test period for model selection; the new holdout is not necessarily independent of those experiments.

Logistic regression reports accuracy and an always-down baseline, plus evaluation BCE and a constant-probability BCE baseline using the training positive-class proportion. Lower BCE is better; these evaluation losses do not include regularization. Linear regression reports mean squared error against a training-mean baseline and also compares direction accuracy with an always-down baseline. Neither metric alone establishes trading profitability.

For logistic regression, `L1_STRENGTH` and `L2_STRENGTH` in `main.py` independently control elastic net regularization; set either to zero to disable that penalty. The optimized objective is mean BCE plus `L1_STRENGTH * sum(abs(weights))` plus `L2_STRENGTH / 2 * sum(weights ** 2)`. The bias is not penalized. Logs show unpenalized training BCE and the penalized objective separately. These settings do not apply to linear regression. Choose strengths using validation data, not the final holdout.

## Strategies tried

- Logistic regression: previous minute-bar experiments produced training and test accuracy near 50%, with little improvement over an always-down baseline.
- Linear regression: previous minute-bar experiments did not improve meaningfully on a constant-return baseline.
- Both regressions with regularization: Regularization only made the accuracies worse
