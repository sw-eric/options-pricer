"""
visualizer.py
=============
Static matplotlib/seaborn charts for options analysis.

Charts produced
---------------
1. Greeks vs Spot Price  — how all five Greeks behave as stock price moves.
2. Greeks vs Time to Expiry — how Greeks evolve as expiry approaches.
3. IV Smile  — implied volatility plotted across strikes for one expiry.
4. IV Surface (3D) — the full IV surface across strikes and expiries.
5. Payoff Diagram — P&L at expiry for common options strategies.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 — needed for 3D projection
import seaborn as sns
import warnings

from src.black_scholes import BlackScholes
from src.greeks        import Greeks


# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'figure.facecolor' : 'white',
    'axes.facecolor'   : '#f7f7f7',
    'axes.grid'        : True,
    'grid.color'       : 'white',
    'grid.linewidth'   : 0.8,
    'font.family'      : 'sans-serif',
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})

# Colour palette: calls = blue, puts = red, neutral = grey
CALL_COLOR = '#1f77b4'
PUT_COLOR  = '#d62728'
NEUTRAL    = '#2ca02c'


class Visualizer:
    """
    Collection of static methods for options visualisation.

    All methods can be called as Visualizer.method_name(...) without
    instantiating the class.
    """

    # ------------------------------------------------------------------
    # 1. Greeks vs Spot Price
    # ------------------------------------------------------------------

    @staticmethod
    def plot_greeks_vs_spot(
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type: str = 'call',
        save_path: str   = None,
    ):
        """
        Plots how option price and the four main Greeks (delta, gamma, vega,
        theta) change as the underlying stock price moves from 0.5*K to 1.5*K.

        This is the most fundamental options chart: it shows graphically what
        the Greeks mean.

        Parameters
        ----------
        K : float
            Strike price (centre of the chart).
        T, r, sigma : float
            Time to expiry (years), risk-free rate, implied volatility.
        option_type : str
            'call' or 'put'.
        save_path : str, optional
            Path to save PNG.  Shows interactively if None.
        """
        # Create a range of stock prices from 50% to 150% of the strike
        spot_prices = np.linspace(0.5 * K, 1.5 * K, 200)

        # Pre-compute all values across the spot range (vectorized via list comp)
        prices  = [BlackScholes(S, K, T, r, sigma, option_type).price()          for S in spot_prices]
        intrins = [BlackScholes(S, K, T, r, sigma, option_type).intrinsic_value() for S in spot_prices]
        deltas  = [Greeks(S, K, T, r, sigma, option_type).delta()                 for S in spot_prices]
        gammas  = [Greeks(S, K, T, r, sigma, option_type).gamma()                 for S in spot_prices]
        vegas   = [Greeks(S, K, T, r, sigma, option_type).vega()                  for S in spot_prices]
        thetas  = [Greeks(S, K, T, r, sigma, option_type).theta()                 for S in spot_prices]

        color = CALL_COLOR if option_type == 'call' else PUT_COLOR

        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        fig.suptitle(
            f'Black-Scholes Greeks vs Spot Price\n'
            f'{option_type.capitalize()} | K={K} | T={T*365:.0f}d | σ={sigma*100:.0f}% | r={r*100:.1f}%',
            fontsize=13, fontweight='bold', y=1.01,
        )

        plots = [
            (axes[0, 0], prices,  intrins, 'Option Price ($)', 'Price & Intrinsic Value', True),
            (axes[0, 1], deltas,  None,    'Delta',            'Delta',                   False),
            (axes[0, 2], gammas,  None,    'Gamma',            'Gamma',                   False),
            (axes[1, 0], vegas,   None,    'Vega (per 1% IV)', 'Vega',                    False),
            (axes[1, 1], thetas,  None,    'Theta ($/day)',    'Theta',                   False),
        ]

        for ax, y_data, y_data2, ylabel, title, show_intrinsic in plots:
            ax.plot(spot_prices, y_data, color=color, linewidth=2, label=option_type.capitalize())
            if show_intrinsic and y_data2 is not None:
                ax.plot(spot_prices, y_data2, color='grey', linewidth=1.5,
                        linestyle='--', label='Intrinsic Value')
                ax.legend(fontsize=8)
            # Dashed vertical line at the strike (ATM point)
            ax.axvline(x=K, color='black', linewidth=0.8, linestyle=':', alpha=0.7)
            ax.text(K, ax.get_ylim()[0], 'ATM', ha='center', fontsize=7, color='black')
            ax.set_xlabel('Stock Price ($)')
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight='bold')

        # Hide the unused 6th subplot
        axes[1, 2].axis('off')
        axes[1, 2].text(0.5, 0.5,
            'Delta: hedge ratio\nGamma: delta curvature\nVega: vol sensitivity\nTheta: daily decay',
            transform=axes[1, 2].transAxes, ha='center', va='center',
            fontsize=10, color='#444444',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#eeeeee', edgecolor='grey'))

        plt.tight_layout()
        Visualizer._save_or_show(fig, save_path)

    # ------------------------------------------------------------------
    # 2. Greeks vs Time to Expiry
    # ------------------------------------------------------------------

    @staticmethod
    def plot_greeks_vs_expiry(
        S: float,
        K: float,
        r: float,
        sigma: float,
        option_type: str = 'call',
        save_path: str   = None,
    ):
        """
        Shows how Greeks evolve as time to expiry runs from 1 year down to
        1 day.  Particularly illuminating for theta (accelerating decay)
        and gamma (exploding near expiry for ATM options).

        Parameters
        ----------
        S : float
            Current stock price.
        K, r, sigma : float
            Strike, risk-free rate, implied volatility.
        option_type : str
            'call' or 'put'.
        save_path : str, optional
            Path to save PNG.
        """
        # T ranges from 1 year to 1 day (expressed in years)
        T_values = np.linspace(1.0, 1/365, 250)

        prices = [BlackScholes(S, K, T, r, sigma, option_type).price()  for T in T_values]
        deltas = [Greeks(S, K, T, r, sigma, option_type).delta()         for T in T_values]
        gammas = [Greeks(S, K, T, r, sigma, option_type).gamma()         for T in T_values]
        vegas  = [Greeks(S, K, T, r, sigma, option_type).vega()          for T in T_values]
        thetas = [Greeks(S, K, T, r, sigma, option_type).theta()         for T in T_values]

        # X-axis in days remaining for readability
        days = T_values * 365
        color = CALL_COLOR if option_type == 'call' else PUT_COLOR

        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        fig.suptitle(
            f'Greeks vs Time to Expiry  |  S={S} K={K} σ={sigma*100:.0f}% r={r*100:.1f}%\n'
            f'{option_type.capitalize()} Option  (right side = approaching expiry)',
            fontsize=12, fontweight='bold',
        )

        panels = [
            (axes[0, 0], prices, 'Price ($)',          'Option Price Decay'),
            (axes[0, 1], deltas, 'Delta',              'Delta vs Time'),
            (axes[1, 0], gammas, 'Gamma',              'Gamma vs Time (notice spike near expiry)'),
            (axes[1, 1], thetas, 'Theta ($/day)',      'Theta vs Time (accelerating decay)'),
        ]

        for ax, y, ylabel, title in panels:
            ax.plot(days, y, color=color, linewidth=2)
            ax.invert_xaxis()   # time flows left to right (expiry at right)
            ax.set_xlabel('Days to Expiry')
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight='bold', fontsize=10)

        plt.tight_layout()
        Visualizer._save_or_show(fig, save_path)

    # ------------------------------------------------------------------
    # 3. IV Smile
    # ------------------------------------------------------------------

    @staticmethod
    def plot_iv_smile(
        iv_surface_df: pd.DataFrame,
        expiry: str,
        save_path: str = None,
    ):
        """
        Plots the implied volatility smile for a single expiry date.

        X-axis: moneyness (K/S); Y-axis: implied volatility.
        Shows calls and puts overlaid on the same chart.

        A flat line would imply constant vol (consistent with Black-Scholes).
        The typical downward-sloping "skew" for equities shows that OTM puts
        (K/S < 1) trade at higher IV than ATM or OTM calls — reflecting
        crash protection demand.

        Parameters
        ----------
        iv_surface_df : pd.DataFrame
            Output of compute_iv_surface(), with columns:
            expiry, strike, option_type, implied_vol, moneyness.
        expiry : str
            Expiry date to plot.
        save_path : str, optional
        """
        df = iv_surface_df[iv_surface_df['expiry'] == expiry].copy()

        if df.empty:
            print(f"[Visualizer] No IV data for expiry {expiry}.")
            return

        calls = df[df['option_type'] == 'call'].sort_values('moneyness')
        puts  = df[df['option_type'] == 'put' ].sort_values('moneyness')

        fig, ax = plt.subplots(figsize=(10, 5))

        if not calls.empty:
            ax.plot(calls['moneyness'], calls['implied_vol'] * 100,
                    'o-', color=CALL_COLOR, linewidth=2, markersize=5, label='Calls')
        if not puts.empty:
            ax.plot(puts['moneyness'], puts['implied_vol'] * 100,
                    's--', color=PUT_COLOR, linewidth=2, markersize=5, label='Puts')

        # ATM level reference line
        atm_iv = df[df['moneyness'].between(0.98, 1.02)]['implied_vol'].mean()
        if not np.isnan(atm_iv):
            ax.axhline(atm_iv * 100, color='grey', linewidth=1,
                       linestyle=':', label=f'ATM IV ≈ {atm_iv*100:.1f}%')

        # ATM vertical line
        ax.axvline(1.0, color='black', linewidth=0.8, linestyle=':', alpha=0.6)
        ax.text(1.0, ax.get_ylim()[0], 'ATM', ha='center', fontsize=8)

        ax.set_title(f'Implied Volatility Smile — {expiry}', fontsize=13, fontweight='bold')
        ax.set_xlabel('Moneyness (K / S)    ←OTM puts | ATM | OTM calls→')
        ax.set_ylabel('Implied Volatility (%)')
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x:.0f}%'))
        ax.legend()

        plt.tight_layout()
        Visualizer._save_or_show(fig, save_path)

    # ------------------------------------------------------------------
    # 4. IV Surface (3D)
    # ------------------------------------------------------------------

    @staticmethod
    def plot_iv_surface_3d(
        iv_surface_df: pd.DataFrame,
        save_path: str = None,
    ):
        """
        Plots the full implied volatility surface as a 3D mesh.

        X-axis: moneyness (K/S)
        Y-axis: days to expiry
        Z-axis: implied volatility (%)

        The shape of this surface encodes the market's beliefs about the
        distribution of future stock returns — how fat the tails are at
        different horizons.

        Parameters
        ----------
        iv_surface_df : pd.DataFrame
            Output of compute_iv_surface().
        save_path : str, optional
        """
        if iv_surface_df.empty:
            print("[Visualizer] No data for 3D IV surface.")
            return

        df = iv_surface_df.dropna(subset=['implied_vol', 'moneyness', 'days_to_exp'])

        fig = plt.figure(figsize=(12, 7))
        ax  = fig.add_subplot(111, projection='3d')

        # Scatter plot coloured by IV level
        sc = ax.scatter(
            df['moneyness'],
            df['days_to_exp'],
            df['implied_vol'] * 100,
            c     = df['implied_vol'] * 100,
            cmap  = 'RdYlGn_r',   # red = high IV, green = low IV
            s     = 20,
            alpha = 0.8,
        )

        plt.colorbar(sc, ax=ax, shrink=0.5, label='Implied Volatility (%)')

        ax.set_xlabel('Moneyness (K/S)')
        ax.set_ylabel('Days to Expiry')
        ax.set_zlabel('Implied Vol (%)')
        ax.set_title('Implied Volatility Surface', fontsize=13, fontweight='bold')

        plt.tight_layout()
        Visualizer._save_or_show(fig, save_path)

    # ------------------------------------------------------------------
    # 5. Payoff Diagrams
    # ------------------------------------------------------------------

    @staticmethod
    def plot_pnl_diagram(
        K_list: list,
        premium_list: list,
        option_types: list,
        long_short: list = None,
        strategy_name: str = 'Options Strategy',
        save_path: str = None,
    ):
        """
        Classic options payoff diagram showing P&L at expiry.

        Can overlay multiple legs (for spreads, straddles, etc.).

        Parameters
        ----------
        K_list : list of float
            Strike prices for each leg.
        premium_list : list of float
            Premium paid (positive) or received (negative) for each leg.
        option_types : list of str
            'call' or 'put' for each leg.
        long_short : list of int
            +1 = long (bought), -1 = short (sold), for each leg.
            Defaults to all +1 (long) if not provided.
        strategy_name : str
            Title for the chart.
        save_path : str, optional
        """
        if long_short is None:
            long_short = [1] * len(K_list)

        # Stock price range: from 50% below the lowest strike to 50% above the highest
        min_K = min(K_list)
        max_K = max(K_list)
        center = (min_K + max_K) / 2
        S_range = np.linspace(center * 0.5, center * 1.5, 500)

        # Net P&L at expiry for each stock price
        pnl = np.zeros(len(S_range))

        for K, prem, opt_type, ls in zip(K_list, premium_list, option_types, long_short):
            if opt_type.lower() == 'call':
                # Call payoff at expiry: max(S - K, 0) minus premium paid
                payoff = np.maximum(S_range - K, 0) - prem
            else:
                # Put payoff at expiry: max(K - S, 0) minus premium paid
                payoff = np.maximum(K - S_range, 0) - prem

            # Long position: +payoff; short position: -payoff
            pnl += ls * payoff

        fig, ax = plt.subplots(figsize=(10, 5))

        # Fill profit zone green, loss zone red
        ax.fill_between(S_range, pnl, 0, where=(pnl >= 0),
                        alpha=0.2, color='green', label='Profit zone')
        ax.fill_between(S_range, pnl, 0, where=(pnl < 0),
                        alpha=0.2, color='red', label='Loss zone')

        ax.plot(S_range, pnl, color='black', linewidth=2, label='P&L at Expiry')
        ax.axhline(0, color='grey', linewidth=1)

        # Mark strike prices
        for K in set(K_list):
            ax.axvline(K, color='navy', linewidth=0.8, linestyle='--', alpha=0.5)
            ax.text(K, ax.get_ylim()[1] * 0.95, f'K={K}', ha='center',
                    fontsize=8, color='navy')

        ax.set_title(f'Payoff Diagram at Expiry — {strategy_name}',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Stock Price at Expiry ($)')
        ax.set_ylabel('Profit / Loss ($)')
        ax.legend(fontsize=9)

        plt.tight_layout()
        Visualizer._save_or_show(fig, save_path)

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _save_or_show(fig, save_path):
        """Saves to disk or shows interactively, then closes the figure."""
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        plt.close(fig)
