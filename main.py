# main.py
import time
import matplotlib.pyplot as plt
import pandas as pd

from LogisticRegression import LogisticRegression
from data import DataCollector
from trader import PaperTrader
from strategy import Strategy  # your neural network class

def main():
    # 1. Initialize your classes (connections happen inside them)
    data_collector = DataCollector()
    trader = PaperTrader()
    strategy = LogisticRegression(learning_rate = 0.01, num_iterations=10000)  # Initialize your strategy (Logistic Regression)

    plt.ion()  # Turn on interactive mode for live plotting

    WATCHLIST = ["AAPL", "MSFT", "GOOGL", "TSLA", "NVDA"]  # Add your desired stock symbols here

    print(f"Fetching and plotting data for: {WATCHLIST}")
    
    while True:
        for symbol in WATCHLIST:
            try:
                # Fetch 1 day of 1-minute data with features for the current symbol
                lookback_days = 20
                df = data_collector.get_bars_with_features(symbol, lookback_days=lookback_days, timeframe="minute")
                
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
                plt.title(f"{symbol} - Past {lookback_days} Day(s) (1-min bars)")
                plt.xlabel("Time (UTC)")
                plt.ylabel("Price ($)")
                plt.legend()
                plt.grid(True)
                
                # Draw the plot and pause briefly so you can look at it
                plt.draw()
                plt.pause(2)  # Pauses for 2 seconds before showing the next stock
                plt.close()   # Closes the window so it doesn't clutter your screen

                # train the LogReg
                # Assuming you have a target variable 'y' in your DataFrame for training
                if 'return' in df_symbol.columns:
                    # Predict whether the next bar's return will be positive.
                    df_symbol = df_symbol.sort_index().copy()
                    next_return = df_symbol['return'].shift(-1)
                    df_symbol['target'] = (next_return > 0).astype(int)
                    feature_columns = ['momentum_10', 'rsi_14',
                                       'volatility_20', 'price_range', 'relative_volume_20']
                    X = df_symbol.loc[next_return.notna(), feature_columns].dropna()
                    y = df_symbol['target'].loc[X.index]

                    train_percentage = 0.8
                    train_size = int(len(X) * train_percentage)
                    # Exclude the boundary row: its target uses the first test bar.
                    X_train, X_test = X.iloc[:max(0, train_size - 1)], X.iloc[train_size:]
                    y_train, y_test = y.iloc[:max(0, train_size - 1)], y.iloc[train_size:]

                    # show ratio of data
                    print(df_symbol.groupby(y_train).size() / len(y_train))

                    # Do normalization on training data and apply the same transformation to test data
                    X_train_mean = X_train.mean()
                    X_train_std = X_train.std().replace(0, 1)
                    print(f"[{symbol}] Training feature correlations:\n{X_train.corr()}")
                    X_train = (X_train - X_train_mean) / X_train_std
                    X_test = (X_test - X_train_mean) / X_train_std

                    print(X_train.tail())

                    # Fit the logistic regression model
                    strategy.fit(X_train, y_train)

                    # Make predictions
                    predictions = strategy.predict(X_test)
                    print(f"[{symbol}] Predictions: {predictions.tail()}")

                    # evaluate training accuracy
                    train_accuracy = (strategy.predict(X_train) == y_train).mean()
                    print(f"[{symbol}] Training accuracy: {train_accuracy:.2%}")

                    # evaluate test accuracy
                    accuracy = (predictions == y_test).mean()
                    print(f"[{symbol}] Model accuracy: {accuracy:.2%}")

                    # compare with always-predict-down baseline
                    print("Test class proportions:")
                    print(y_test.value_counts(normalize=True))

                    print("Model prediction proportions:")
                    print(predictions.value_counts(normalize=True))

                    print(f"Always-down test accuracy: {(y_test == 0).mean():.2%}")
            except Exception as e:
                print(f"Error processing {symbol}: {e}")

        break  # Exit the while loop after one full iteration through the watchlist, for now

    


if __name__ == "__main__":
    main()
