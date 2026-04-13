"""
market_data.py
==============
Thin wrapper around yfinance for fetching live market data needed by the
options pricer: current stock prices, options chains, and historical
realized volatility.

Note on the Risk-Free Rate
--------------------------
In production, the risk-free rate would be fetched from the Federal Reserve's
FRED database (the 3-month or 1-year T-bill rate).  For simplicity, this
module returns a fixed 5% placeholder.  The FRED API is available via the
`fredapi` Python library if you want to extend this.

Realized vs. Implied Volatility
--------------------------------
- **Realized volatility** (also called historical vol or RV): the actual
  standard deviation of log-returns over a past window, annualized.
  It measures how much the stock *has* moved.

- **Implied volatility** (IV): the vol that makes Black-Scholes match today's
  option price.  It measures how much the market *expects* the stock to move.

- **Vol premium**: IV - RV.  Options markets typically trade at a premium
  (IV > RV), meaning option sellers are compensated for bearing uncertainty.
  This premium is the foundation of many volatility-selling strategies.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import warnings


class MarketData:
    """
    Fetches live prices and options data for a given stock ticker.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.  Default 'SPY' (S&P 500 ETF).

    Examples
    --------
    >>> md = MarketData('SPY')
    >>> price = md.get_current_price()
    >>> expiries = md.get_available_expiries()
    >>> calls, puts = md.get_options_chain(expiries[0])
    """

    def __init__(self, ticker: str = 'SPY'):
        self.ticker  = ticker.upper().strip()
        self._stock  = yf.Ticker(self.ticker)

    # ------------------------------------------------------------------
    # Price and rate data
    # ------------------------------------------------------------------

    def get_current_price(self) -> float:
        """
        Fetches the most recent closing price from Yahoo Finance.

        Returns
        -------
        float
            Latest closing price.

        Raises
        ------
        ValueError
            If the ticker is invalid or data cannot be fetched.
        """
        hist = self._stock.history(period='5d')

        if hist.empty:
            raise ValueError(
                f"Could not fetch price data for '{self.ticker}'. "
                "Check that the ticker symbol is correct."
            )

        # Use the most recent closing price
        return float(hist['Close'].iloc[-1])

    def get_risk_free_rate(self) -> float:
        """
        Returns the assumed risk-free rate.

        In production: fetch the current 3-month US Treasury bill yield from
        the FRED API (Federal Reserve Economic Data).  For this educational
        implementation, a fixed 5% rate is returned as a reasonable
        approximation for the 2023–2024 period.

        Returns
        -------
        float
            Risk-free rate as a decimal (e.g., 0.05 = 5%).
        """
        # In production, fetch from FRED:
        # from fredapi import Fred
        # fred = Fred(api_key='YOUR_KEY')
        # rate = fred.get_series('DTB3').dropna().iloc[-1] / 100
        return 0.05

    # ------------------------------------------------------------------
    # Options chain data
    # ------------------------------------------------------------------

    def get_available_expiries(self) -> list:
        """
        Returns the list of option expiry dates available on Yahoo Finance.

        Returns
        -------
        list of str
            Expiry dates as 'YYYY-MM-DD' strings, sorted ascending.
            Typically covers weekly and monthly expirations.

        Returns empty list if no options data is available.
        """
        try:
            return list(self._stock.options)
        except Exception as e:
            warnings.warn(f"Could not fetch expiry dates for {self.ticker}: {e}")
            return []

    def get_options_chain(self, expiry_date: str):
        """
        Downloads the full options chain for a specific expiry date.

        Parameters
        ----------
        expiry_date : str
            Expiry date in 'YYYY-MM-DD' format (must match one of the
            dates returned by get_available_expiries()).

        Returns
        -------
        tuple of (pd.DataFrame, pd.DataFrame)
            (calls_df, puts_df) — each with columns including:
            strike, lastPrice, bid, ask, volume, openInterest, impliedVolatility.

        Raises
        ------
        ValueError
            If the expiry date is not available or data cannot be fetched.
        """
        try:
            chain = self._stock.option_chain(expiry_date)
            return chain.calls, chain.puts
        except Exception as e:
            raise ValueError(
                f"Could not fetch options chain for {self.ticker} "
                f"expiry {expiry_date}: {e}"
            )

    # ------------------------------------------------------------------
    # Historical volatility
    # ------------------------------------------------------------------

    def get_historical_vol(self, window: int = 30) -> float:
        """
        Computes the rolling realized volatility from daily price history.

        Method:
        1. Download ~1 year of daily adjusted closing prices.
        2. Compute daily log returns: r_t = ln(P_t / P_{t-1})
        3. Compute rolling standard deviation over `window` trading days.
        4. Annualize by multiplying by sqrt(252) — the standard convention
           for equity markets (252 trading days per year).
        5. Return the most recent value.

        Realized vol = actual historical price movement.
        IV = market's forward-looking expectation of future vol.
        The spread between them is the "vol premium" — the excess return
        that option sellers earn for bearing variance risk.

        Parameters
        ----------
        window : int
            Rolling window in trading days.  Default 30.

        Returns
        -------
        float
            Most recent annualized realized volatility as a decimal.
            E.g., 0.18 means 18% annualized vol over the past 30 days.
        """
        # Download 1 year of daily data (need extra days to fill the rolling window)
        hist = self._stock.history(period='1y')

        if hist.empty or len(hist) < window + 5:
            warnings.warn(f"Insufficient data for historical vol calculation.")
            return np.nan

        # Log returns: ln(P_t / P_{t-1})
        # Log returns are preferred over simple returns for vol calculations
        # because they are additive over time and more symmetric
        log_returns = np.log(hist['Close'] / hist['Close'].shift(1)).dropna()

        # Rolling std over `window` trading days, then annualize
        rolling_std = log_returns.rolling(window=window).std()

        # Annualize: multiply by sqrt(252) trading days per year
        annualized_vol = rolling_std.iloc[-1] * np.sqrt(252)

        return float(annualized_vol)

    def get_summary(self) -> dict:
        """
        Returns a summary dict with current price, IV, and realized vol.

        Returns
        -------
        dict
            Keys: 'ticker', 'current_price', 'risk_free_rate', 'historical_vol_30d'.
        """
        try:
            price = self.get_current_price()
        except Exception:
            price = np.nan

        return {
            'ticker'           : self.ticker,
            'current_price'    : price,
            'risk_free_rate'   : self.get_risk_free_rate(),
            'historical_vol_30d': self.get_historical_vol(window=30),
        }
