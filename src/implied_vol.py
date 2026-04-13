"""
implied_vol.py
==============
Computes implied volatility (IV) by numerically inverting the Black-Scholes
pricing formula, and builds an empirical IV surface from real market data.

What is Implied Volatility?
----------------------------
Implied volatility is the volatility value (sigma) that, when plugged into
the Black-Scholes formula, produces a price equal to the option's observed
market price.

Black-Scholes can be written as:
    Market Price = BS(S, K, T, r, σ)

We know S, K, T, r, and the market price — but we want to find σ.
Unfortunately, there is no closed-form algebraic inverse for σ.  So we use
a numerical root-finding algorithm (Brent's method) to search for the σ
that makes the equation hold.

Why is IV Useful?
-----------------
Traders quote options in IV rather than dollar prices because:
1. IV is comparable across different strikes, expiries, and underlyings.
2. IV encodes the market's consensus expectation of future volatility.
3. A "cheap" or "expensive" option is easier to identify in IV space.

The Vol Smile
-------------
If Black-Scholes were perfectly correct, IV would be flat across all strikes
for a given expiry.  In reality, it is not — this is the "volatility smile"
or "volatility skew."  For equity index options:
- OTM puts (crash insurance) trade at higher IV than ATM options.
- This skew reflects the market's fear of sharp downside moves.
- It is a direct empirical contradiction of Black-Scholes's constant-vol
  assumption.

References
----------
Brent, R.P. (1973). Algorithms for Minimization without Derivatives.
Prentice-Hall, Englewood Cliffs, NJ.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
import yfinance as yf
import warnings

from src.black_scholes import black_scholes_price, BlackScholes


class ImpliedVolatility:
    """
    Numerically inverts the Black-Scholes formula to find implied volatility.

    Parameters
    ----------
    S : float
        Current stock price.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Risk-free rate (decimal).
    option_type : str
        'call' or 'put'.
    """

    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str = 'call',
    ):
        self.S           = float(S)
        self.K           = float(K)
        self.T           = float(T)
        self.r           = float(r)
        self.option_type = option_type.lower().strip()

    def calculate(self, market_price: float) -> float:
        """
        Finds the implied volatility that makes Black-Scholes match the
        observed market price.

        Method: Brent's method (brentq from scipy.optimize).
        Brent's method is a robust numerical root-finding algorithm that
        combines bisection, secant method, and inverse quadratic interpolation.
        It is guaranteed to find a root if one exists in the search interval,
        unlike Newton-Raphson which can fail to converge.

        We search for sigma in [0.001, 5.0] (0.1% to 500% annualised vol).
        Any real option should have IV within this range.

        Parameters
        ----------
        market_price : float
            The observed market price (usually the mid-point of bid/ask).

        Returns
        -------
        float
            Implied volatility as a decimal (e.g., 0.25 for 25%), or
            np.nan if the price is impossible or the solver fails.
        """
        if self.T <= 0:
            return np.nan

        # ------------------------------------------------------------------
        # No-arbitrage check: market price must be above intrinsic value.
        # If it is not, the price is stale, invalid, or a data error.
        # ------------------------------------------------------------------
        intrinsic = BlackScholes(self.S, self.K, self.T, self.r, 0.001,
                                  self.option_type).intrinsic_value()

        # Use a small tolerance to handle floating-point imprecision
        if market_price < intrinsic - 0.01:
            return np.nan

        # Clamp market price to be slightly above intrinsic
        market_price = max(market_price, intrinsic + 1e-6)

        # ------------------------------------------------------------------
        # Define the objective function: f(sigma) = BS_price(sigma) - market_price
        # We want to find sigma such that f(sigma) = 0.
        # brentq searches the interval [low, high] for a zero crossing.
        # ------------------------------------------------------------------
        def objective(sigma):
            return black_scholes_price(
                self.S, self.K, self.T, self.r, sigma, self.option_type
            ) - market_price

        # Bounds: sigma in [0.1%, 500%]
        sigma_low  = 0.001
        sigma_high = 5.0

        # Check that the bracket actually straddles zero (a necessary condition
        # for brentq to work).  If not, the market price is outside the range
        # that Black-Scholes can explain with any reasonable vol.
        try:
            f_low  = objective(sigma_low)
            f_high = objective(sigma_high)

            if f_low * f_high > 0:
                # No sign change → no root in interval → price is out of range
                return np.nan

            # brentq finds the root to within default tolerance (1.48e-8)
            iv = brentq(objective, sigma_low, sigma_high, maxiter=200)
            return iv

        except (ValueError, RuntimeError):
            # brentq failed to converge — data issue, skip this strike
            return np.nan


# ---------------------------------------------------------------------------
# IV Surface Builder
# ---------------------------------------------------------------------------

def compute_iv_surface(
    ticker: str,
    expiry_dates: list,
    risk_free_rate: float = 0.05,
) -> pd.DataFrame:
    """
    Builds an empirical implied volatility surface from live options data.

    For each (expiry, strike) pair, computes the implied volatility by
    numerically inverting the Black-Scholes formula against the observed
    market mid-price.

    Moneyness = K / S
        < 1.0 → in-the-money call (or out-of-the-money put)
        = 1.0 → at-the-money
        > 1.0 → out-of-the-money call (or in-the-money put)

    Parameters
    ----------
    ticker : str
        Stock ticker symbol (e.g., 'SPY', 'AAPL').
    expiry_dates : list of str
        List of expiry dates in 'YYYY-MM-DD' format.
    risk_free_rate : float
        Assumed risk-free rate.  Default 0.05 (5%).

    Returns
    -------
    pd.DataFrame
        Columns: expiry, strike, option_type, market_price, implied_vol, moneyness.
        Rows with failed IV calculations are dropped.
    """
    stock = yf.Ticker(ticker)

    # Get current stock price
    hist = stock.history(period='1d')
    if hist.empty:
        print(f"[IV Surface] Could not fetch price for {ticker}.")
        return pd.DataFrame()

    S = hist['Close'].iloc[-1]
    print(f"[IV Surface] {ticker} current price: ${S:.2f}")

    rows = []

    for expiry in expiry_dates:
        print(f"[IV Surface] Processing expiry {expiry} ...", end=' ')

        try:
            chain = stock.option_chain(expiry)
        except Exception as e:
            print(f"FAILED ({e})")
            continue

        # Time to expiry in years
        T = (pd.Timestamp(expiry) - pd.Timestamp.today()).days / 365.0

        if T <= 0:
            print("SKIPPED (expired)")
            continue

        count = 0

        # Process calls and puts separately
        for opt_type, df in [('call', chain.calls), ('put', chain.puts)]:
            for _, row in df.iterrows():
                K            = row['strike']
                bid          = row.get('bid', np.nan)
                ask          = row.get('ask', np.nan)

                # Use mid-price; if bid/ask missing, fall back to lastPrice
                if pd.notna(bid) and pd.notna(ask) and (bid + ask) > 0:
                    market_price = (bid + ask) / 2.0
                else:
                    market_price = row.get('lastPrice', np.nan)

                if pd.isna(market_price) or market_price <= 0:
                    continue

                # Moneyness: K relative to current stock price
                # < 1 = ITM call / OTM put; > 1 = OTM call / ITM put
                moneyness = K / S

                # Only use strikes near ATM (0.7 to 1.3) for a cleaner surface
                if not (0.7 <= moneyness <= 1.3):
                    continue

                iv_solver = ImpliedVolatility(S, K, T, risk_free_rate, opt_type)
                iv        = iv_solver.calculate(market_price)

                if np.isnan(iv) or iv <= 0:
                    continue

                rows.append({
                    'expiry'      : expiry,
                    'strike'      : K,
                    'option_type' : opt_type,
                    'market_price': market_price,
                    'implied_vol' : iv,
                    'moneyness'   : moneyness,
                    'T_years'     : T,
                    'days_to_exp' : T * 365,
                })
                count += 1

        print(f"{count} strikes processed.")

    if not rows:
        print("[IV Surface] No valid data points collected.")
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    print(f"[IV Surface] Surface complete: {len(result)} data points across "
          f"{result['expiry'].nunique()} expiries.")
    return result
