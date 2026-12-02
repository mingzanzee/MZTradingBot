# main.py
import time
import matplotlib.pyplot as plt
import pandas as pd

from data import DataCollector
from trader import PaperTrader
from strategy import Strategy  # your neural network class

def main():
    # 1. Initialize your classes (connections happen inside them)
    data_collector = DataCollector()
    trader = PaperTrader()
    strategy = Strategy()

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

                print(df_symbol.tail())  # Print the last few rows of the DataFrame for debugging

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
                
            except Exception as e:
                print(f"Error processing {symbol}: {e}")

        # Wait 5 minutes before fetching again (adjust as needed)
        print("Waiting 5 minutes before the next update...")
        time.sleep(300)

if __name__ == "__main__":
    main()
