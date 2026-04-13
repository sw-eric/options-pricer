"""
greeks.py
=========
Computes all five option Greeks analytically (closed-form) from the
Black-Scholes model.

What are the Greeks?
--------------------
The Greeks are partial derivatives of the option price with respect to
different inputs.  They answer the question: "If this one thing changes by a
small amount, how much does my option's value change?"

Traders use Greeks for risk management:

- **Delta hedging**: Hold -delta shares of stock for each option to create a
  portfolio whose value is (temporarily) immune to small stock moves.

- **Gamma scalping**: A positive-gamma position profits from large moves in
  either direction.  Market makers who buy options are long gamma; they
  profit from volatility.

- **Vega trading**: If you think implied vol is too low (options are cheap),
  buy options to gain positive vega — you profit when IV rises.

- **Theta management**: Options decay every day.  Sellers (short gamma/vega)
  collect theta; buyers pay it.

The five Greeks
---------------
Delta  (Δ) — d(Price)/d(S)      sensitivity to stock price
Gamma  (Γ) — d²(Price)/d(S²)   sensitivity of delta to stock price
Vega   (ν) — d(Price)/d(σ)     sensitivity to implied volatility
Theta  (Θ) — d(Price)/d(T)     sensitivity to time (usually negative)
Rho    (ρ) — d(Price)/d(r)     sensitivity to interest rates

References
----------
Hull, J. (2022). Options, Futures, and Other Derivatives (11th ed.), Chapters 19–20.
"""

import numpy as np
from scipy.stats import norm

from src.black_scholes import BlackScholes


class Greeks:
    """
    Computes analytical Black-Scholes Greeks for a European option.

    Parameters
    ----------
    S : float
        Current stock price.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Continuously compounded risk-free rate (decimal).
    sigma : float
        Implied volatility (decimal).
    option_type : str
        'call' or 'put'.

    Notes
    -----
    All Greeks are computed using closed-form analytical derivatives of the
    Black-Scholes formula — no numerical approximation.  This is both faster
    and more accurate than finite-difference estimates.
    """

    def __init__(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str = 'call',
    ):
        self.S           = float(S)
        self.K           = float(K)
        self.T           = float(max(T, 1e-10))   # prevent division by zero at expiry
        self.r           = float(r)
        self.sigma       = float(sigma)
        self.option_type = option_type.lower().strip()

        # Precompute the d1 and d2 terms shared across all Greeks
        self._bs    = BlackScholes(S, K, T, r, sigma, option_type)
        self._d1    = self._bs._compute_d1()
        self._d2    = self._bs._compute_d2()

        # Frequently reused building blocks
        self._sqrt_T    = np.sqrt(self.T)
        self._discount  = np.exp(-self.r * self.T)   # e^(-rT)
        self._norm_pdf_d1 = norm.pdf(self._d1)       # N'(d1) = standard normal PDF at d1

    # ------------------------------------------------------------------
    # The Five Greeks
    # ------------------------------------------------------------------

    def delta(self) -> float:
        """
        Computes the option's Delta (Δ).

        Delta measures the rate of change of the option price with respect
        to a $1 change in the underlying stock price.

        - Call delta: N(d1)         → always in (0, 1)
        - Put  delta: N(d1) - 1     → always in (-1, 0)

        A call delta of 0.60 means: if the stock moves up $1, the call
        option gains approximately $0.60.  This is also the hedge ratio —
        to delta-hedge one call, you short 0.60 shares of stock.

        An ATM option has delta ≈ 0.50; deep ITM options have delta ≈ 1.0
        (moves like owning the stock); deep OTM options have delta ≈ 0.0.

        Returns
        -------
        float
            Delta in the range (-1, 1).
        """
        # Delta = rate of change of option price w.r.t. underlying price.
        # Call delta of 0.6 → option gains $0.60 for every $1 rise in stock.
        if self.option_type == 'call':
            return norm.cdf(self._d1)
        else:
            return norm.cdf(self._d1) - 1.0

    def gamma(self) -> float:
        """
        Computes the option's Gamma (Γ).

        Gamma measures how much delta changes for a $1 move in the stock.
        It is the second derivative of the option price w.r.t. stock price.

        Formula (same for calls and puts):
            Γ = N'(d1) / (S * σ * √T)

        where N'(·) is the standard normal probability density function.

        Gamma = rate of change of delta. High gamma near expiry means delta
        changes rapidly — a $1 move in the stock can shift the delta by a
        large amount.  This makes near-expiry short-option positions
        particularly dangerous ("gamma risk").

        Gamma is always positive for both calls and puts (long options).

        Returns
        -------
        float
            Gamma (change in delta per $1 move in stock).
        """
        # Gamma = N'(d1) / (S * sigma * sqrt(T))
        # N'(d1) is the standard normal PDF — use scipy.stats.norm.pdf
        return self._norm_pdf_d1 / (self.S * self.sigma * self._sqrt_T)

    def vega(self) -> float:
        """
        Computes the option's Vega (ν).

        Vega measures the sensitivity of the option price to a 1% change
        in implied volatility.

        Formula (same for calls and puts):
            raw vega = S * N'(d1) * √T
            reported vega = raw vega / 100

        We divide by 100 so that vega is expressed per 1 percentage-point
        change in vol (the market convention).

        Vega = sensitivity to implied volatility. A vega of 0.15 means the
        option gains $0.15 for every 1% increase in implied volatility.

        Vega is always positive for long options (calls and puts).  It is
        highest for ATM options and for options with longer time to expiry.

        Returns
        -------
        float
            Vega per 1% change in implied volatility.
        """
        # raw vega = S * N'(d1) * sqrt(T)
        # Divide by 100 so the result is "per 1 percentage point" of IV
        raw_vega = self.S * self._norm_pdf_d1 * self._sqrt_T
        return raw_vega / 100.0

    def theta(self) -> float:
        """
        Computes the option's Theta (Θ) — the daily time decay.

        Theta is the rate of change of the option price with respect to
        the passage of time.  It is almost always negative (options lose
        value as time passes, all else equal).

        Call theta:
            Θ_call = [-S*N'(d1)*σ / (2*√T) - r*K*e^(-rT)*N(d2)] / 365

        Put theta:
            Θ_put = [-S*N'(d1)*σ / (2*√T) + r*K*e^(-rT)*N(-d2)] / 365

        Both are divided by 365 to express the decay *per calendar day*.

        Theta = daily time decay. A theta of -0.05 means the option loses
        $0.05 in value per day, all else equal.  Theta accelerates as
        expiry approaches (the curve is not linear — it's convex).

        Returns
        -------
        float
            Theta in dollars per day (negative means value loss).
        """
        # Term 1: volatility-related decay (same for calls and puts)
        term1 = -(self.S * self._norm_pdf_d1 * self.sigma) / (2.0 * self._sqrt_T)

        if self.option_type == 'call':
            # Term 2 for calls: interest component reduces call value
            term2 = -self.r * self.K * self._discount * norm.cdf(self._d2)
        else:
            # Term 2 for puts: interest component increases put value
            term2 = self.r * self.K * self._discount * norm.cdf(-self._d2)

        # Divide by 365 to convert from "per year" to "per calendar day"
        return (term1 + term2) / 365.0

    def rho(self) -> float:
        """
        Computes the option's Rho (ρ).

        Rho measures the sensitivity of the option price to a 1% change
        in the risk-free interest rate.

        Call rho = K * T * e^(-rT) * N(d2) / 100
        Put rho  = -K * T * e^(-rT) * N(-d2) / 100

        Divided by 100 so rho is expressed per 1 percentage-point change
        in rates.

        Rho = sensitivity to interest rates. Generally the smallest Greek
        in practice for short-dated equity options.  More important for
        long-dated options and interest-rate derivatives.

        Call rho is positive (higher rates → higher call value; think
        about it: the forward price S*e^(rT) rises, making calls more
        valuable).  Put rho is negative.

        Returns
        -------
        float
            Rho per 1% change in interest rates.
        """
        # Rho convention: divide by 100 so it represents "per 1% rate change"
        base = self.K * self.T * self._discount

        if self.option_type == 'call':
            return base * norm.cdf(self._d2) / 100.0
        else:
            return -base * norm.cdf(-self._d2) / 100.0

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def all_greeks(self) -> dict:
        """
        Returns all five Greeks plus the option price in a single dictionary.

        Returns
        -------
        dict
            Keys: 'price', 'delta', 'gamma', 'vega', 'theta', 'rho'.
            Values are floats rounded to 6 decimal places.
        """
        return {
            'price' : round(self._bs.price(),   6),
            'delta' : round(self.delta(),        6),
            'gamma' : round(self.gamma(),        6),
            'vega'  : round(self.vega(),         6),
            'theta' : round(self.theta(),        6),
            'rho'   : round(self.rho(),          6),
        }
