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

Choose `multitask`, `neural`, `logistic`, or `linear` with `SELECTED_STRATEGY` in `main.py`. The `neural` option is the original single-output classifier. The `multitask` network has a shared 16-unit tanh hidden layer and two outputs: next-day up probability and absolute close-to-close return (a proxy for movement size, not a full volatility estimate). It combines direction BCE with a weighted mean squared error for magnitude, scaled by the training mean magnitude; `magnitude_loss_weight` controls the auxiliary loss. The magnitude output uses softplus so it is non-negative. The networks use NumPy and pandas, and are trained from scratch for each symbol. Data is sorted chronologically and split into 60% training, 20% validation, and 20% final holdout. Rows immediately before a split are excluded from the earlier partition because their labels use the next bar. Feature normalization uses training statistics only.

`EVALUATION_SET` defaults to `validation` for model and feature experiments. Set it to `holdout` for a final evaluation after choices are made; repeated tuning against the holdout makes it less independent. The current split is a single time period, so use multiple chronological validation windows before relying on a result. Earlier experiments used the latest test period for model selection; the new holdout is not necessarily independent of those experiments.

Both neural networks and logistic regression report training and evaluation accuracy and BCE, an always-down accuracy baseline, and a constant-probability BCE baseline using the training positive-class proportion. Lower BCE is better; these evaluation losses do not include regularization. The multi-output network also prints both outputs and reports training and evaluation magnitude MAE and MSE against constant training-mean magnitude baselines. Magnitudes and MAE are fractions of price (for example, 0.01 means 1%); MSE is in squared fractional-return units. Linear regression reports mean squared error against a training-mean baseline and also compares direction accuracy with an always-down baseline. Neither metric alone establishes trading profitability.

For logistic regression, `L1_STRENGTH` and `L2_STRENGTH` in `main.py` independently control elastic net regularization; set either to zero to disable that penalty. The optimized objective is mean BCE plus `L1_STRENGTH * sum(abs(weights))` plus `L2_STRENGTH / 2 * sum(weights ** 2)`. The bias is not penalized. Logs show unpenalized training BCE and the penalized objective separately. These settings do not apply to linear regression. Choose strengths using validation data, not the final holdout.

## Strategies tried

- Logistic regression: previous minute-bar experiments produced training and test accuracy near 50%, with little improvement over an always-down baseline.
- Linear regression: previous minute-bar experiments did not improve meaningfully on a constant-return baseline.
- Both regressions with regularization: Regularization only made the accuracies worse
- Plain single-output neural network: on the reported MSFT run, training accuracy was 59.68%, validation accuracy was 48.61%, and validation BCE was 0.734683. The always-down validation accuracy was 54.86%, and the constant training-mean probability baseline had validation BCE of 0.704682. This single validation period did not show an improvement over the baselines.
- Multi-output neural network: on the reported NVDA run, training direction accuracy was 58.53% and validation direction accuracy was 49.31%; always predicting up would have achieved 51.39% on that validation set. Validation BCE was 0.706946 versus 0.694557 for the constant training-mean probability baseline. Magnitude validation MAE was 0.012077 versus 0.013035 for the training-mean magnitude baseline, and magnitude validation MSE was 0.00021868 versus 0.00023183. Direction underperformed its baselines, while magnitude modestly improved on its baseline in this one validation period; the result needs comparison across other chronological periods.
