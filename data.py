from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import pandas as pd

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

import env

class DataCollector:
    def __init__(self):
        self.client = StockHistoricalDataClient(env.API_KEY, env.SECRET_KEY)

    def get_bars(self, symbol, timeframe="minute", lookback_days=5):
        # Map the string to the actual TimeFrame enum
        tf_map = {
            "minute": TimeFrame.Minute,
            "hour": TimeFrame.Hour,
            "day": TimeFrame.Day
        }
        # If the user passes an actual TimeFrame object, keep it. Otherwise, map the string.
        if isinstance(timeframe, str):
            tf = tf_map.get(timeframe.lower(), TimeFrame.Minute)
        else:
            tf = timeframe

        end = datetime.now(timezone.utc) # Use timezone-aware datetimes
        if tf.unit == TimeFrameUnit.Day:
            # Exclude the entire current New York date, even after the close.
            # Daily bar timestamps are the start of the day in New York.
            local_now = end.astimezone(ZoneInfo('America/New_York'))
            local_midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
            end = local_midnight.astimezone(timezone.utc) - timedelta(microseconds=1)
        start = end - timedelta(days=lookback_days)
        
        # Debug print to ensure the import and object creation works
        print(f"Fetching {symbol} from {start} to {end} with {tf}")
        
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            feed=DataFeed.IEX,
            adjustment=Adjustment.SPLIT
        )
        
        bars = self.client.get_stock_bars(request)
        return bars.df

    def add_features(self, df):
        """Add trailing price and volume indicators to the historical bars.

        Rolling windows are measured in bars, and require a full window of
        history. Bars are processed chronologically within each symbol.
        """
        result = df.copy()
        if result.empty:
            return result

        def transform(bars):
            bars = bars.sort_index().copy()
            close = bars['close']
            returns = close.pct_change(fill_method=None)
            bars['return'] = returns
            bars['volatility_20'] = returns.rolling(20).std()
            bars['sma_50'] = close.rolling(50).mean()
            bars['ema_20'] = close.ewm(span=20, adjust=False, min_periods=20).mean()
            bars['price_range'] = (bars['high'] - bars['low']) / close.replace(0, float('nan'))
            bars['volume_sma_20'] = bars['volume'].rolling(20).mean()
            # Use relative measures so features describe different aspects of
            # the market without depending on the stock's price or volume scale.
            bars['momentum_10'] = close.pct_change(periods=10, fill_method=None)
            bars['relative_volume_20'] = bars['volume'] / bars['volume_sma_20'].replace(0, float('nan'))
            ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
            ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
            bars['ppo_12_26'] = 100 * (ema_12 - ema_26) / ema_26.replace(0, float('nan'))
            middle_band = close.rolling(20).mean()
            band_std = close.rolling(20).std(ddof=0)
            lower_band = middle_band - 2 * band_std
            band_width = 4 * band_std
            bars['bollinger_percent_b_20'] = (close - lower_band) / band_width.replace(0, float('nan'))
            changes = close.diff()
            avg_gain = changes.clip(lower=0).rolling(14).mean()
            avg_loss = -changes.clip(upper=0).rolling(14).mean()
            total_change = avg_gain + avg_loss
            bars['rsi_14'] = 100 * avg_gain / total_change.replace(0, float('nan'))
            bars.loc[total_change == 0, 'rsi_14'] = 50
            return bars

        if 'symbol' in result.index.names:
            # Transform each symbol independently without changing the index shape.
            parts = [transform(group) for _, group in result.groupby(level='symbol', sort=False)]
            return pd.concat(parts).reindex(result.index)
        return transform(result).reindex(result.index)

    def get_bars_with_features(self, symbol, timeframe="minute", lookback_days=5):
        """Fetch historical bars and add trailing indicators."""
        return self.add_features(self.get_bars(symbol, timeframe, lookback_days))
