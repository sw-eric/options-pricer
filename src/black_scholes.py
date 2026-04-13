"""
black_scholes.py
================
Implements the Black-Scholes (1973) closed-form pricing model for European
options from first principles.

What is Black-Scholes?
----------------------
Black-Scholes is a mathematical model for pricing European options (options
that can only be exercised at expiry, not before).  Published by Fischer Black
and Myron Scholes in 1973, it earned Scholes (and Robert Merton) the Nobel
Prize in Economics in 1997.

The core insight: if you continuously adjust a portfolio of the underlying
stock and a risk-free bond to stay perfectly "delta-hedged," you eliminate
all risk — the portfolio's growth rate must therefore equal the risk-free
rate.  This no-arbitrage argument produces a partial differential equation
(the Black-Scholes PDE) whose solution is the famous pricing formula.

The Formula
-----------
For a European call option:
    C = S * N(d1) - K * e^(-rT) * N(d2)

For a European put option (via put-call parity):
    P = K * e^(-rT) * N(-d2) - S * N(-d1)

Where:
    d1 = [ln(S/K) + (r + σ²/2) * T] / (σ * √T)
    d2 = d1 - σ * √T
    N(·) = cumulative standard normal distribution function

Key Assumptions (and why they are unrealistic)
-----------------------------------------------
1. Constant volatility — real vol changes over time (the "vol smile" shows this).
2. Log-normal returns — real stock returns have fat tails (crashes are more
   frequent than the model predicts).
3. No dividends — easily extended but not included here.
4. Continuous trading — transactions happen instantaneously at no cost.
5. No jumps — stocks can teleport in price (e.g., earnings gaps).
6. Constant risk-free rate — rates change over time.

Despite these limitations, Black-Scholes remains the universal language of
options markets: traders quote and communicate prices in terms of "implied
volatility" — the sigma that makes Black-Scholes match the observed market price.

References
----------
Black, F. & Scholes, M. (1973). The Pricing of Options and Corporate
Liabilities. Journal of Political Economy, 81(3), 637–654.
"""

import numpy as np
from scipy.stats import norm


class BlackScholes:
    """
    Prices a European call or put option using the Black-Scholes formula.

    Parameters
    ----------
    S : float
        Current stock price (e.g., 450.0 for $450).
    K : float
        Strike price of the option (e.g., 455.0).
    T : float
        Time to expiry in years (e.g., 30/365 ≈ 0.0822 for 30 days).
    r : float
        Continuously compounded risk-free rate as a decimal (e.g., 0.05 = 5%).
    sigma : float
        Implied volatility as a decimal (e.g., 0.20 = 20% annual vol).
    option_type : str
        'call' or 'put'.  Case-insensitive.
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
        self.T           = float(T)
        self.r           = float(r)
        self.sigma       = float(sigma)
        self.option_type = option_type.lower().strip()

        if self.option_type not in ('call', 'put'):
            raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # ------------------------------------------------------------------
    # Private helpers: d1 and d2
    # ------------------------------------------------------------------

    def _compute_d1(self) -> float:
        """
        Computes the d1 term used in the Black-Scholes formula.

        Formula: d1 = [ln(S/K) + (r + σ²/2) * T] / (σ * √T)

        Intuition: d1 is a standardised measure of how far "in the money"
        the option is.  It combines moneyness (ln(S/K)), the drift of the
        stock (r + σ²/2), and the uncertainty over the remaining life (σ√T).
        N(d1) is the option's delta for a call — the hedge ratio.

        Returns
        -------
        float
        """
        # Guard: if T ≤ 0 the option has expired; return a large value so
        # the price equals intrinsic value
        if self.T <= 0:
            return np.inf if self.S > self.K else -np.inf

        numerator   = np.log(self.S / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T
        denominator = self.sigma * np.sqrt(self.T)

        return numerator / denominator

    def _compute_d2(self) -> float:
        """
        Computes the d2 term used in the Black-Scholes formula.

        Formula: d2 = d1 - σ * √T

        Intuition: N(d2) is the risk-neutral probability that the option
        expires in the money.  For a call, this is the probability that
        S_T > K under the risk-neutral measure.  Note d2 < d1 always
        (since σ√T > 0), meaning the probability of expiring ITM is always
        somewhat less than the delta.

        Returns
        -------
        float
        """
        return self._compute_d1() - self.sigma * np.sqrt(max(self.T, 0))

    # ------------------------------------------------------------------
    # Pricing
    # ------------------------------------------------------------------

    def price(self) -> float:
        """
        Computes the theoretical Black-Scholes option price.

        Call formula:
            C = S * N(d1) - K * e^(-rT) * N(d2)

        Put formula (derived from put-call parity C - P = S - K*e^(-rT)):
            P = K * e^(-rT) * N(-d2) - S * N(-d1)

        N(·) is the cumulative standard normal distribution function —
        it gives the probability that a standard normal random variable
        is less than or equal to the argument.  We use scipy.stats.norm.cdf
        which computes this efficiently and accurately.

        Returns
        -------
        float
            Theoretical option price in dollars.
        """
        if self.T <= 0:
            # At or past expiry — option is worth its intrinsic value only
            return self.intrinsic_value()

        d1 = self._compute_d1()
        d2 = self._compute_d2()

        # Discount factor: present value of $1 received at time T
        discount = np.exp(-self.r * self.T)

        if self.option_type == 'call':
            # Call = (probability-weighted) expected payoff under risk-neutral measure
            price = self.S * norm.cdf(d1) - self.K * discount * norm.cdf(d2)
        else:
            # Put via put-call parity (equivalent to direct integration)
            price = self.K * discount * norm.cdf(-d2) - self.S * norm.cdf(-d1)

        return max(price, 0.0)   # price can never be negative

    def intrinsic_value(self) -> float:
        """
        Computes the intrinsic value of the option.

        Intrinsic value is the payoff if the option were exercised RIGHT NOW.
        It represents the lower bound of an option's price (by no-arbitrage).

        Returns
        -------
        float
            Non-negative intrinsic value.
        """
        if self.option_type == 'call':
            return max(self.S - self.K, 0.0)
        else:
            return max(self.K - self.S, 0.0)

    def time_value(self) -> float:
        """
        Computes the time value (extrinsic value) of the option.

        Time value = Total Price - Intrinsic Value

        Time value represents the premium the market pays for the *possibility*
        that the option will become more valuable before expiry.  It is always
        non-negative and decays to zero at expiry (this decay is "theta").

        Returns
        -------
        float
        """
        return self.price() - self.intrinsic_value()


# ---------------------------------------------------------------------------
# Standalone pricing function — used by the implied vol solver and anywhere
# a quick price is needed without instantiating the class.
# ---------------------------------------------------------------------------

def black_scholes_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = 'call',
) -> float:
    """
    Convenience wrapper: prices a European option via Black-Scholes.

    Parameters
    ----------
    S, K, T, r, sigma, option_type : see BlackScholes class.

    Returns
    -------
    float
        Theoretical option price.
    """
    return BlackScholes(S, K, T, r, sigma, option_type).price()
