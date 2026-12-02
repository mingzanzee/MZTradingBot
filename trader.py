# trader.py
from alpaca.trading.client import TradingClient
import env

class PaperTrader:
    def __init__(self):
        # Only this class needs the trading client
        self.client = TradingClient(env.API_KEY, env.SECRET_KEY, paper=True)
    
    def place_order(self, symbol, qty, side):
        # ... use self.client here
        pass