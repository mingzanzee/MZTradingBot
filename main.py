# main.py
import time
from itertools import combinations
import matplotlib.pyplot as plt
import pandas as pd

from LogisticRegression import LogisticRegression
from LinearRegression import LinearRegression
from NeuralNetwork import NeuralNetwork
from MultiTaskNeuralNetwork import MultiTaskNeuralNetwork
from data import DataCollector
from trader import PaperTrader

# Select "multitask", "neural", "logistic", or "linear".
SELECTED_STRATEGY = "multitask"
STRATEGIES = {"logistic": LogisticRegression, "linear": LinearRegression,
              "neural": NeuralNetwork, "multitask": MultiTaskNeuralNetwork}
# Use validation while choosing models; inspect the holdout only for a final evaluation.
EVALUATION_SET = "validation"  # "validation" or "holdout"
# Elastic net strengths for logistic regression; zero disables each penalty.
L1_STRENGTH = 0
L2_STRENGTH = 0

def main():
    if EVALUATION_SET not in {"validation", "holdout"}:
        raise ValueError("EVALUATION_SET must be 'validation' or 'holdout'")
    # 1. Initialize your classes (connections happen inside them)
    data_collector = DataCollector()
    trader = PaperTrader()
    strategy_options = {"learning_rate": 0.1, "num_iterations": 10000}
    if SELECTED_STRATEGY in {"neural", "multitask"}:
        strategy_options = {"learning_rate": 0.01, "num_iterations": 2000,
                            "hidden_units": 16, "random_state": 42}
    if SELECTED_STRATEGY == "multitask":
        strategy_options['magnitude_loss_weight'] = 0.25
    if SELECTED_STRATEGY == "logistic":
        strategy_options.update(l1_strength=L1_STRENGTH, l2_strength=L2_STRENGTH)
    strategy = STRATEGIES[SELECTED_STRATEGY](**strategy_options)

    plt.ion()  # Turn on interactive mode for live plotting

    WATCHLIST = ["AAPL", "MSFT", "GOOGL", "TSLA", "NVDA"]  # Add your desired stock symbols here

    print(f"Fetching and plotting data for: {WATCHLIST}")
    
    while True:
        for symbol in WATCHLIST:
            try:
                # Use several years of daily bars for next-trading-day predictions.
                lookback_days = 3 * 365
                df = data_collector.get_bars_with_features(symbol, lookback_days=lookback_days, timeframe="day")
                
                if df.empty:
                    print(f"[{symbol}] No data returned (market might be closed).")
                    continue

                # Extract just the close price for a simple line chart
                # (If fetching multiple symbols at once, df might have a multi-index)
                if isinstance(df.index, pd.MultiIndex):
                    df_symbol = df.xs(symbol, level='symbol')
                else:
                    df_symbol = df

                
                # Plotting
                plt.figure(figsize=(10, 4))
                plt.plot(df_symbol.index, df_symbol['close'], label=f"{symbol} Close", color='blue')
                plt.title(f"{symbol} - Past {lookback_days} Day(s) (daily bars)")
                plt.xlabel("Time (UTC)")
                plt.ylabel("Price ($)")
                plt.legend()
                plt.grid(True)
                
                # Draw the plot and pause briefly so you can look at it
                plt.draw()
                plt.pause(2)  # Pauses for 2 seconds before showing the next stock
                plt.close()   # Closes the window so it doesn't clutter your screen
                

                # Train the selected strategy on the next available trading day.
                if 'return' in df_symbol.columns:
                    df_symbol = df_symbol.sort_index().copy()
                    next_return = df_symbol['return'].shift(-1)
                    if strategy.target_kind in {'direction', 'multi'}:
                        df_symbol['target'] = (next_return > 0).astype(int)
                    else:
                        df_symbol['target'] = next_return
                    feature_columns = ['momentum_10', 'rsi_14',
                                       'volatility_20', 'price_range', 'relative_volume_20',
                                       'ppo_12_26', 'bollinger_percent_b_20']
                    X = df_symbol.loc[next_return.notna(), feature_columns].dropna().copy()
                    # Add powers and pairwise interactions before scaling all
                    # columns using training-set statistics below.
                    for column in feature_columns:
                        X[f'{column}_squared'] = X[column] ** 2
                        X[f'{column}_cubed'] = X[column] ** 3
                    for left, right in combinations(feature_columns, 2):
                        X[f'{left}_x_{right}'] = X[left] * X[right]
                    y = df_symbol['target'].loc[X.index]
                    magnitude = next_return.abs().loc[X.index]

                    train_end = int(len(X) * 0.6)
                    validation_end = int(len(X) * 0.8)
                    # The last row before a boundary uses a later bar as its label.
                    X_train, y_train = X.iloc[:max(0, train_end - 1)], y.iloc[:max(0, train_end - 1)]
                    if EVALUATION_SET == "validation":
                        X_test, y_test = X.iloc[train_end:max(train_end, validation_end - 1)], y.iloc[train_end:max(train_end, validation_end - 1)]
                    else:
                        X_test, y_test = X.iloc[validation_end:], y.iloc[validation_end:]
                    if len(X_train) < 2 or X_test.empty:
                        raise ValueError("Not enough complete bars for training and evaluation")
                    print(f"[{symbol}] Evaluating on {EVALUATION_SET} ({len(X_test)} rows)")

                    if strategy.target_kind in {'direction', 'multi'}:
                        print(y_train.value_counts(normalize=True))

                    # Do normalization on training data and apply the same transformation to test data
                    X_train_mean = X_train.mean()
                    X_train_std = X_train.std().replace(0, 1)
                    
                    X_train = (X_train - X_train_mean) / X_train_std
                    X_test = (X_test - X_train_mean) / X_train_std


                    # Fit the selected model.
                    if strategy.target_kind == 'multi':
                        train_targets = pd.DataFrame({'direction': y_train,
                                                      'magnitude': magnitude.loc[y_train.index]})
                        strategy.fit(X_train, train_targets)
                    else:
                        strategy.fit(X_train, y_train)

                    # Make predictions
                    predictions = strategy.predict(X_test)
                    print(f"[{symbol}] Predictions: {predictions.tail()}")

                    if strategy.target_kind in {'direction', 'multi'}:
                        train_accuracy = (strategy.predict(X_train) == y_train).mean()
                        print(f"[{symbol}] Training accuracy: {train_accuracy:.2%}")
                        print(f"[{symbol}] Model accuracy: {(predictions == y_test).mean():.2%}")
                        train_probabilities = strategy.predict_proba(X_train)
                        train_bce = strategy.binary_cross_entropy(y_train, train_probabilities)
                        print(f"[{symbol}] Training direction BCE: {train_bce:.6f}")
                        probabilities = strategy.predict_proba(X_test)
                        baseline = pd.Series(y_train.mean(), index=y_test.index)
                        model_bce = strategy.binary_cross_entropy(y_test, probabilities)
                        baseline_bce = strategy.binary_cross_entropy(y_test, baseline)
                        print(f"[{symbol}] {EVALUATION_SET.capitalize()} BCE: {model_bce:.6f}")
                        print(f"[{symbol}] Training-mean baseline {EVALUATION_SET} BCE: {baseline_bce:.6f}")
                        print("Test class proportions:")
                        print(y_test.value_counts(normalize=True))
                        print("Model prediction proportions:")
                        print(predictions.value_counts(normalize=True))
                        print(f"Always-down test accuracy: {(y_test == 0).mean():.2%}")
                        if strategy.target_kind == 'multi':
                            output_predictions = strategy.predict_outputs(X_test)
                            print(f"[{symbol}] {EVALUATION_SET.capitalize()} output predictions:\n"
                                  f"{output_predictions.tail()}")
                            magnitude_predictions = output_predictions['magnitude']
                            magnitude_train_predictions = strategy.predict_outputs(X_train)['magnitude']
                            magnitude_train = magnitude.loc[y_train.index]
                            magnitude_test = magnitude.loc[y_test.index]
                            magnitude_baseline = magnitude_train.mean()
                            train_error = magnitude_train_predictions - magnitude_train
                            test_error = magnitude_predictions - magnitude_test
                            baseline_error = magnitude_baseline - magnitude_test
                            print(f"[{symbol}] Training magnitude MAE: {train_error.abs().mean():.6f}")
                            print(f"[{symbol}] {EVALUATION_SET.capitalize()} magnitude MAE: "
                                  f"{test_error.abs().mean():.6f}")
                            print(f"[{symbol}] Training-mean magnitude baseline {EVALUATION_SET} MAE: "
                                  f"{baseline_error.abs().mean():.6f}")
                            print(f"[{symbol}] Training magnitude MSE: {(train_error ** 2).mean():.8f}")
                            print(f"[{symbol}] {EVALUATION_SET.capitalize()} magnitude MSE: "
                                  f"{(test_error ** 2).mean():.8f}")
                            print(f"[{symbol}] Training-mean magnitude baseline {EVALUATION_SET} MSE: "
                                  f"{(baseline_error ** 2).mean():.8f}")
                    else:
                        train_mse = ((strategy.predict(X_train) - y_train) ** 2).mean()
                        test_mse = ((predictions - y_test) ** 2).mean()
                        baseline_mse = ((y_train.mean() - y_test) ** 2).mean()
                        print(f"[{symbol}] Training MSE: {train_mse:.8f}")
                        print(f"[{symbol}] Test MSE: {test_mse:.8f}")
                        print(f"[{symbol}] Training-mean baseline test MSE: {baseline_mse:.8f}")
                        predicted_direction = (predictions > 0).astype(int)
                        actual_direction = (y_test > 0).astype(int)

                        print(f"Direction accuracy: {(predicted_direction == actual_direction).mean():.2%}")
                        print(f"Always-down baseline: {(actual_direction == 0).mean():.2%}")
            except Exception as e:
                print(f"Error processing {symbol}: {e}")

        break  # Exit the while loop after one full iteration through the watchlist, for now

    


if __name__ == "__main__":
    main()
