"""
run.py
======
Static demonstration of the options pricing engine.

This script runs the full pipeline without a browser or Streamlit:
  1. Prices a call and put with sample parameters.
  2. Prints all five Greeks in a formatted table.
  3. Saves all charts to outputs/.
  4. Prints instructions for launching the interactive dashboard.

How to run
----------
    python run.py

Then, to launch the interactive Streamlit dashboard:
    streamlit run app/dashboard.py
"""

import sys
import os

# Ensure Python finds the src/ package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from src.black_scholes import BlackScholes
from src.greeks        import Greeks
from src.market_data   import MarketData
from src.visualizer    import Visualizer

# ===========================================================================
# SAMPLE PARAMETERS
# These represent a realistic SPY option scenario.
# ===========================================================================
S     = 450.0    # current stock price ($450 — approximate SPY level)
K     = 450.0    # strike price (at-the-money)
T     = 30/365   # time to expiry: 30 days
r     = 0.05     # risk-free rate: 5% (approximate 2023 T-bill rate)
sigma = 0.18     # implied vol: 18% (approximate SPY ATM vol)


def print_separator(char='=', width=60):
    print(char * width)


def main():
    print_separator()
    print("  OPTIONS PRICER — STATIC DEMONSTRATION")
    print("  Black-Scholes Pricing + All Five Greeks")
    print_separator()

    # -----------------------------------------------------------------------
    # Step 1: Price a call and put
    # -----------------------------------------------------------------------
    print(f"\n[1/4] Parameters:")
    print(f"      Underlying price S  = ${S:.2f}")
    print(f"      Strike price K      = ${K:.2f}  (at-the-money)")
    print(f"      Time to expiry T    = {T*365:.0f} days ({T:.4f} years)")
    print(f"      Risk-free rate r    = {r*100:.1f}%")
    print(f"      Implied volatility  = {sigma*100:.0f}%")

    print(f"\n[2/4] Black-Scholes Pricing:")

    call = BlackScholes(S, K, T, r, sigma, 'call')
    put  = BlackScholes(S, K, T, r, sigma, 'put')

    call_price    = call.price()
    put_price     = put.price()
    call_intrins  = call.intrinsic_value()
    put_intrins   = put.intrinsic_value()
    call_time_val = call.time_value()
    put_time_val  = put.time_value()

    print(f"\n  {'Metric':<30} {'Call':>12} {'Put':>12}")
    print(f"  {'-'*54}")
    print(f"  {'Option Price ($)':<30} {call_price:>12.4f} {put_price:>12.4f}")
    print(f"  {'Intrinsic Value ($)':<30} {call_intrins:>12.4f} {put_intrins:>12.4f}")
    print(f"  {'Time Value ($)':<30} {call_time_val:>12.4f} {put_time_val:>12.4f}")

    # Verify put-call parity
    lhs = call_price - put_price
    rhs = S - K * np.exp(-r * T)
    print(f"\n  Put-Call Parity:  C - P = {lhs:.6f}  |  S - Ke^(-rT) = {rhs:.6f}")
    print(f"  Parity error: {abs(lhs - rhs):.2e}  ✓" if abs(lhs-rhs) < 1e-8
          else f"  ⚠ Parity error: {abs(lhs-rhs):.2e}")

    # -----------------------------------------------------------------------
    # Step 2: All five Greeks
    # -----------------------------------------------------------------------
    print(f"\n[3/4] Option Greeks:")

    greek_descriptions = {
        'delta': "Hedge ratio / ~prob. of expiring ITM",
        'gamma': "Rate of change of delta per $1",
        'vega' : "Price change per +1% in IV",
        'theta': "Daily time decay ($)",
        'rho'  : "Price change per +1% in rates",
    }

    for opt_type in ('call', 'put'):
        g = Greeks(S, K, T, r, sigma, opt_type)
        d = g.all_greeks()
        print(f"\n  {opt_type.upper()} Greeks:")
        print(f"  {'Greek':<10} {'Value':>12}  {'What it means'}")
        print(f"  {'-'*65}")
        for key in ['delta','gamma','vega','theta','rho']:
            print(f"  {key.capitalize():<10} {d[key]:>12.6f}  {greek_descriptions[key]}")

    # -----------------------------------------------------------------------
    # Step 3: Save charts
    # -----------------------------------------------------------------------
    print(f"\n[4/4] Saving charts to outputs/ ...")

    os.makedirs('outputs', exist_ok=True)

    # Greeks vs spot price (call)
    Visualizer.plot_greeks_vs_spot(
        K=K, T=T, r=r, sigma=sigma, option_type='call',
        save_path='outputs/greeks_vs_spot_call.png',
    )
    print("  ✓ outputs/greeks_vs_spot_call.png")

    # Greeks vs spot price (put)
    Visualizer.plot_greeks_vs_spot(
        K=K, T=T, r=r, sigma=sigma, option_type='put',
        save_path='outputs/greeks_vs_spot_put.png',
    )
    print("  ✓ outputs/greeks_vs_spot_put.png")

    # Greeks vs time to expiry
    Visualizer.plot_greeks_vs_expiry(
        S=S, K=K, r=r, sigma=sigma, option_type='call',
        save_path='outputs/greeks_vs_expiry.png',
    )
    print("  ✓ outputs/greeks_vs_expiry.png")

    # Payoff diagrams for six strategies
    strategies = [
        ("Long Call",    [K],     [call_price],              ['call'],        [1]),
        ("Long Put",     [K],     [put_price],               ['put'],         [1]),
        ("Straddle",     [K, K],  [call_price, put_price],   ['call','put'],  [1, 1]),
        ("Bull Call Spread",
            [K, K*1.05],
            [call_price, BlackScholes(S, K*1.05, T, r, sigma, 'call').price()],
            ['call','call'], [1, -1]),
    ]

    for name, K_l, prem_l, types_l, ls_l in strategies:
        fname = 'outputs/payoff_' + name.lower().replace(' ', '_') + '.png'
        Visualizer.plot_pnl_diagram(
            K_list=K_l, premium_list=prem_l,
            option_types=types_l, long_short=ls_l,
            strategy_name=name, save_path=fname,
        )
        print(f"  ✓ {fname}")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print_separator()
    print("  RESULTS SUMMARY")
    print_separator()

    print(f"""
  ATM Call Price   : ${call_price:.4f}  (for a ${K:.0f} strike, 30-day option on a ${S:.0f} stock)
  ATM Put Price    : ${put_price:.4f}

  Key Greeks (Call):
    Delta = {Greeks(S,K,T,r,sigma,'call').delta():.4f}  → option moves ~${Greeks(S,K,T,r,sigma,'call').delta():.2f} per $1 stock move
    Gamma = {Greeks(S,K,T,r,sigma,'call').gamma():.4f}  → delta shifts by this amount per $1 stock move
    Vega  = {Greeks(S,K,T,r,sigma,'call').vega():.4f}  → option gains ${Greeks(S,K,T,r,sigma,'call').vega():.4f} per 1% rise in IV
    Theta = {Greeks(S,K,T,r,sigma,'call').theta():.4f}  → option loses ${abs(Greeks(S,K,T,r,sigma,'call').theta()):.4f} per day

  All charts saved to outputs/
""")

    print_separator()
    print("  NEXT STEPS")
    print_separator()
    print("""
  To launch the interactive Streamlit dashboard (recommended!):

      streamlit run app/dashboard.py

  The dashboard lets you:
    • Adjust any parameter with live sliders
    • Fetch live stock prices and options data
    • View the IV smile and 3D IV surface
    • Explore payoff diagrams for 8 common strategies
""")
    print_separator()


if __name__ == '__main__':
    main()
