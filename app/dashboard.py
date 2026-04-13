"""
dashboard.py
============
Interactive Streamlit dashboard for Black-Scholes options pricing and analysis.

To launch:
    streamlit run app/dashboard.py

The dashboard provides five tabs:
    1. Pricing        — Call/put prices, intrinsic value, time value, put-call parity check.
    2. Greeks         — All five Greeks with plain-English explanations.
    3. Greeks vs Time — How Greeks evolve as expiry approaches.
    4. IV Surface     — Live implied volatility smile and 3D surface from real market data.
    5. Payoff Diagrams— Standard strategy payoff charts at expiry.
"""

import sys
import os

# Add parent directory to path so we can import src/ modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import warnings
warnings.filterwarnings('ignore')

from src.black_scholes import BlackScholes
from src.greeks        import Greeks
from src.implied_vol   import ImpliedVolatility, compute_iv_surface
from src.market_data   import MarketData
from src.visualizer    import Visualizer

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title  = "Options Pricer & Greeks Dashboard",
    page_icon   = "📈",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — minor styling tweaks
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .metric-card {
        background: #f0f2f6;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .greek-explanation {
        font-size: 0.82em;
        color: #555;
        margin-top: 4px;
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# SIDEBAR — Input Controls
# ===========================================================================

st.sidebar.title("⚙️ Option Parameters")

# --- Ticker ---
ticker = st.sidebar.text_input("Ticker Symbol", value="SPY").upper().strip()

# --- Option type ---
option_type = st.sidebar.radio("Option Type", ["Call", "Put"]).lower()

st.sidebar.markdown("---")

# --- Fetch live price button ---
if st.sidebar.button("🔄 Fetch Live Price"):
    try:
        md    = MarketData(ticker)
        price = md.get_current_price()
        st.session_state['live_price'] = price
        st.sidebar.success(f"Fetched: ${price:.2f}")
    except Exception as e:
        st.sidebar.error(f"Could not fetch price: {e}")

# Use live price from session state if available, otherwise default
default_S = st.session_state.get('live_price', 450.0)

# --- Parameter sliders ---
S = st.sidebar.number_input(
    "Stock Price S ($)", min_value=1.0, max_value=10000.0,
    value=float(round(default_S, 2)), step=0.5,
    help="Current market price of the underlying stock.",
)

K = st.sidebar.number_input(
    "Strike Price K ($)", min_value=1.0, max_value=10000.0,
    value=float(round(default_S, 2)),   # default ATM
    step=0.5,
    help="The price at which the option can be exercised.",
)

T_days = st.sidebar.slider(
    "Days to Expiry", min_value=1, max_value=730, value=30,
    help="Number of calendar days until the option expires.",
)
T = T_days / 365.0   # convert to years internally

r = st.sidebar.slider(
    "Risk-Free Rate (%)", min_value=0.0, max_value=10.0,
    value=5.0, step=0.25,
    help="Annual risk-free interest rate (e.g., T-bill yield).",
) / 100.0

sigma = st.sidebar.slider(
    "Implied Volatility (%)", min_value=1, max_value=100,
    value=20, step=1,
    help="The market's expectation of future price volatility.",
) / 100.0

transaction_cost = st.sidebar.number_input(
    "Transaction Cost per Contract ($)", min_value=0.0,
    value=0.0, step=0.1,
    help="Brokerage fee per contract (100 shares). Set 0 to ignore.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Current Parameters**")
st.sidebar.markdown(
    f"S=${S:.2f}  K=${K:.2f}  T={T_days}d  \n"
    f"r={r*100:.2f}%  σ={sigma*100:.0f}%"
)


# ===========================================================================
# Pre-compute pricing and Greeks for the selected option
# ===========================================================================

call_bs  = BlackScholes(S, K, T, r, sigma, 'call')
put_bs   = BlackScholes(S, K, T, r, sigma, 'put')
greeks   = Greeks(S, K, T, r, sigma, option_type)

call_price       = call_bs.price()
put_price        = put_bs.price()
call_intrinsic   = call_bs.intrinsic_value()
put_intrinsic    = put_bs.intrinsic_value()
call_time_val    = call_bs.time_value()
put_time_val     = put_bs.time_value()
all_greeks_dict  = greeks.all_greeks()


# ===========================================================================
# MAIN AREA — Tabs
# ===========================================================================

st.title("📈 Options Pricer & Greeks Dashboard")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💰 Pricing",
    "🔢 Greeks",
    "⏱️ Greeks vs Time",
    "🌊 IV Surface (Live)",
    "📊 Payoff Diagrams",
])


# ---------------------------------------------------------------------------
# TAB 1: Pricing
# ---------------------------------------------------------------------------

with tab1:
    st.subheader("Black-Scholes Option Prices")
    st.caption(
        f"European {'Call' if option_type=='call' else 'Put'} on {ticker}  |  "
        f"S=${S:.2f}  K=${K:.2f}  T={T_days}d  r={r*100:.2f}%  σ={sigma*100:.0f}%"
    )

    # --- Metric cards ---
    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)

    col1.metric("📞 Call Price",         f"${call_price:.4f}")
    col2.metric("📞 Call Intrinsic",     f"${call_intrinsic:.4f}")
    col3.metric("📞 Call Time Value",    f"${call_time_val:.4f}")
    col4.metric("🔴 Put Price",          f"${put_price:.4f}")
    col5.metric("🔴 Put Intrinsic",      f"${put_intrinsic:.4f}")
    col6.metric("🔴 Put Time Value",     f"${put_time_val:.4f}")

    if transaction_cost > 0:
        net_cost = (call_price if option_type == 'call' else put_price) * 100 + transaction_cost
        st.info(f"💡 Cost per contract (100 shares + ${transaction_cost:.2f} fee): **${net_cost:.2f}**")

    # --- Put-Call Parity Check ---
    st.markdown("---")
    st.subheader("Put-Call Parity Verification")
    st.markdown(
        r"""
        Put-call parity states that for European options with the same strike and expiry:

        $$C - P = S - K \cdot e^{-rT}$$

        This is a no-arbitrage relationship — if it doesn't hold, you could make a
        risk-free profit.  Let's verify it holds for our parameters:
        """
    )

    lhs   = call_price - put_price
    rhs   = S - K * np.exp(-r * T)
    error = abs(lhs - rhs)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("C − P  (left side)",       f"${lhs:.6f}")
    col_b.metric("S − K·e⁻ʳᵀ (right side)", f"${rhs:.6f}")
    col_c.metric("Absolute Error",            f"${error:.2e}")

    if error < 1e-6:
        st.success("✅ Put-call parity holds perfectly (as expected from closed-form BS).")
    else:
        st.warning(f"⚠️ Parity error: ${error:.6f} — this should be near zero.")


# ---------------------------------------------------------------------------
# TAB 2: Greeks
# ---------------------------------------------------------------------------

with tab2:
    st.subheader(f"Option Greeks — {option_type.capitalize()} | K={K}")

    GREEK_EXPLANATIONS = {
        'delta': ("Δ Delta",
                  f"{'Call delta is in (0,1). ' if option_type=='call' else 'Put delta is in (-1,0). '}"
                  "Measures how much the option price moves per $1 move in the stock. "
                  "Also the probability of expiring ITM (approximately)."),
        'gamma': ("Γ Gamma",
                  "Measures how fast delta changes per $1 move in the stock. "
                  "High gamma near expiry = rapidly changing hedge ratio. "
                  "Long gamma profits from large moves."),
        'vega':  ("ν Vega",
                  "Sensitivity to a 1% change in implied volatility. "
                  "A vega of 0.15 means the option gains $0.15 if IV rises 1%. "
                  "Vega is highest for ATM options and longer-dated options."),
        'theta': ("Θ Theta",
                  "Daily time decay in dollars. A theta of -0.05 means the option "
                  "loses $0.05 per day. Theta accelerates near expiry. "
                  "Option sellers (short options) collect theta."),
        'rho':   ("ρ Rho",
                  "Sensitivity to a 1% change in the risk-free rate. "
                  "Calls have positive rho; puts have negative rho. "
                  "Usually the smallest Greek for short-dated equity options."),
    }

    cols = st.columns(5)
    for i, (key, (label, explanation)) in enumerate(GREEK_EXPLANATIONS.items()):
        value = all_greeks_dict[key]
        cols[i].metric(label, f"{value:.4f}")
        cols[i].markdown(f"<div class='greek-explanation'>{explanation}</div>",
                         unsafe_allow_html=True)

    st.metric("Option Price", f"${all_greeks_dict['price']:.4f}")

    st.markdown("---")
    st.subheader("Greeks vs Stock Price")
    st.caption("How each Greek changes as the stock price moves from 50% to 150% of the strike.")

    fig_greeks, _ = plt.subplots()  # placeholder — will be replaced
    plt.close()

    with st.spinner("Generating chart ..."):
        fig_g = plt.figure(figsize=(16, 8))
        plt.close(fig_g)

        import io, matplotlib
        matplotlib.use('Agg')

        spot_prices = np.linspace(0.5 * K, 1.5 * K, 200)
        prices_  = [BlackScholes(s, K, T, r, sigma, option_type).price()           for s in spot_prices]
        intrins_ = [BlackScholes(s, K, T, r, sigma, option_type).intrinsic_value() for s in spot_prices]
        deltas_  = [Greeks(s, K, T, r, sigma, option_type).delta()                 for s in spot_prices]
        gammas_  = [Greeks(s, K, T, r, sigma, option_type).gamma()                 for s in spot_prices]
        vegas_   = [Greeks(s, K, T, r, sigma, option_type).vega()                  for s in spot_prices]
        thetas_  = [Greeks(s, K, T, r, sigma, option_type).theta()                 for s in spot_prices]

        color = '#1f77b4' if option_type == 'call' else '#d62728'

        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        fig.patch.set_facecolor('white')

        panels = [
            (axes[0,0], prices_,  intrins_, 'Price ($)',     'Option Price',  True),
            (axes[0,1], deltas_,  None,     'Delta',         'Delta',         False),
            (axes[0,2], gammas_,  None,     'Gamma',         'Gamma',         False),
            (axes[1,0], vegas_,   None,     'Vega (per 1%)', 'Vega',          False),
            (axes[1,1], thetas_,  None,     'Theta ($/day)', 'Theta',         False),
        ]

        for ax, y, y2, ylabel, title, show2 in panels:
            ax.plot(spot_prices, y, color=color, linewidth=2)
            if show2 and y2:
                ax.plot(spot_prices, y2, color='grey', linestyle='--', linewidth=1.5, label='Intrinsic')
                ax.legend(fontsize=8)
            ax.axvline(K, color='black', linewidth=0.8, linestyle=':', alpha=0.6)
            ax.set_xlabel('Stock Price ($)')
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight='bold')
            ax.grid(True, color='white')
            ax.set_facecolor('#f7f7f7')

        axes[1,2].axis('off')
        axes[1,2].text(0.5, 0.5, 'Δ = hedge ratio\nΓ = delta convexity\nν = vol sensitivity\nΘ = time decay',
                       transform=axes[1,2].transAxes, ha='center', va='center',
                       fontsize=11, bbox=dict(boxstyle='round', facecolor='#eee'))

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
# TAB 3: Greeks vs Time
# ---------------------------------------------------------------------------

with tab3:
    st.subheader("Greeks vs Time to Expiry")
    st.caption(
        "Shows how each Greek evolves as the option approaches expiry. "
        "Right side of each chart = near expiry. Notice theta accelerating and "
        "gamma exploding for ATM options."
    )

    with st.spinner("Computing ..."):
        T_vals = np.linspace(1.0, 1/365, 250)
        days_  = T_vals * 365
        color_ = '#1f77b4' if option_type == 'call' else '#d62728'

        p_ = [BlackScholes(S, K, t, r, sigma, option_type).price()  for t in T_vals]
        d_ = [Greeks(S, K, t, r, sigma, option_type).delta()         for t in T_vals]
        g_ = [Greeks(S, K, t, r, sigma, option_type).gamma()         for t in T_vals]
        v_ = [Greeks(S, K, t, r, sigma, option_type).vega()          for t in T_vals]
        th_= [Greeks(S, K, t, r, sigma, option_type).theta()         for t in T_vals]

        fig2, axs2 = plt.subplots(2, 2, figsize=(13, 8))
        fig2.patch.set_facecolor('white')

        panels2 = [
            (axs2[0,0], p_,  'Price ($)',     'Option Price Over Time'),
            (axs2[0,1], d_,  'Delta',         'Delta Over Time'),
            (axs2[1,0], g_,  'Gamma',         'Gamma (spikes near expiry for ATM)'),
            (axs2[1,1], th_, 'Theta ($/day)', 'Theta (accelerating decay)'),
        ]

        for ax, y, ylabel, title in panels2:
            ax.plot(days_, y, color=color_, linewidth=2)
            ax.invert_xaxis()
            ax.set_xlabel('Days to Expiry')
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight='bold', fontsize=10)
            ax.grid(True, color='white')
            ax.set_facecolor('#f7f7f7')

        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


# ---------------------------------------------------------------------------
# TAB 4: IV Surface
# ---------------------------------------------------------------------------

with tab4:
    st.subheader(f"Live Implied Volatility Surface — {ticker}")

    st.info(
        "**The Vol Smile** — In a world where Black-Scholes held perfectly, implied volatility "
        "would be flat across all strikes (a horizontal line).  In reality, it is not.  "
        "Out-of-the-money puts consistently trade at *higher* IV than ATM options — this is the "
        "\"volatility skew.\" It reflects the market's demand for crash protection: investors pay "
        "a premium for downside insurance, driving up IV on OTM puts.  This skew is a direct "
        "contradiction of Black-Scholes's constant-vol assumption and is the reason more "
        "sophisticated models (Heston, SABR) exist."
    )

    if st.button("📥 Load Live IV Data (may take 30–60 seconds)"):
        with st.spinner(f"Fetching options chain for {ticker} ..."):
            try:
                md      = MarketData(ticker)
                expiries = md.get_available_expiries()

                if not expiries:
                    st.error(f"No options data available for {ticker}.")
                else:
                    # Use the nearest 3 expiry dates for the surface
                    near_expiries = expiries[:3]
                    st.write(f"Computing IV for expiries: {near_expiries}")

                    iv_df = compute_iv_surface(ticker, near_expiries)
                    st.session_state['iv_df']      = iv_df
                    st.session_state['iv_expiries'] = near_expiries

                    if iv_df.empty:
                        st.error("IV computation returned no data. Try a different ticker.")
                    else:
                        st.success(f"✅ Loaded {len(iv_df)} IV data points.")

            except Exception as e:
                st.error(f"Failed to load IV data: {e}")

    # Display if we have cached IV data
    if 'iv_df' in st.session_state and not st.session_state['iv_df'].empty:
        iv_df      = st.session_state['iv_df']
        iv_expiries = st.session_state.get('iv_expiries', [])

        st.dataframe(
            iv_df[['expiry','strike','option_type','market_price','implied_vol','moneyness']]
            .assign(implied_vol=lambda x: (x['implied_vol']*100).round(2))
            .rename(columns={'implied_vol':'IV (%)'})
            .head(20),
            use_container_width=True,
        )

        # IV Smile charts for each expiry
        st.markdown("#### Implied Volatility Smile")
        for exp in iv_expiries:
            sub = iv_df[iv_df['expiry'] == exp]
            if sub.empty:
                continue

            fig_smile, ax_sm = plt.subplots(figsize=(9, 4))
            fig_smile.patch.set_facecolor('white')

            for opt, color, marker in [('call', '#1f77b4', 'o'), ('put', '#d62728', 's')]:
                d = sub[sub['option_type'] == opt].sort_values('moneyness')
                if not d.empty:
                    ax_sm.plot(d['moneyness'], d['implied_vol']*100,
                               f'{marker}-', color=color, linewidth=2,
                               markersize=5, label=opt.capitalize())

            ax_sm.axvline(1.0, color='black', linewidth=0.8, linestyle=':', alpha=0.6)
            ax_sm.set_title(f'IV Smile — {exp}', fontweight='bold')
            ax_sm.set_xlabel('Moneyness (K/S)')
            ax_sm.set_ylabel('Implied Volatility (%)')
            ax_sm.legend()
            ax_sm.set_facecolor('#f7f7f7')
            plt.tight_layout()
            st.pyplot(fig_smile)
            plt.close(fig_smile)

        # 3D surface
        st.markdown("#### 3D Implied Volatility Surface")
        try:
            from mpl_toolkits.mplot3d import Axes3D
            fig3d = plt.figure(figsize=(11, 6))
            fig3d.patch.set_facecolor('white')
            ax3d  = fig3d.add_subplot(111, projection='3d')

            sc = ax3d.scatter(
                iv_df['moneyness'],
                iv_df['days_to_exp'],
                iv_df['implied_vol'] * 100,
                c=iv_df['implied_vol'] * 100,
                cmap='RdYlGn_r', s=20, alpha=0.8,
            )
            plt.colorbar(sc, ax=ax3d, shrink=0.5, label='IV (%)')
            ax3d.set_xlabel('Moneyness')
            ax3d.set_ylabel('Days to Expiry')
            ax3d.set_zlabel('IV (%)')
            ax3d.set_title('Implied Volatility Surface (3D)', fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig3d)
            plt.close(fig3d)
        except Exception as e:
            st.warning(f"3D plot unavailable: {e}")

    else:
        st.markdown("*Click the button above to load live IV data.*")


# ---------------------------------------------------------------------------
# TAB 5: Payoff Diagrams
# ---------------------------------------------------------------------------

with tab5:
    st.subheader("Options Strategy Payoff Diagrams")

    strategy = st.selectbox("Select Strategy", [
        "Long Call",
        "Long Put",
        "Covered Call",
        "Protective Put",
        "Straddle",
        "Bull Call Spread",
        "Bear Put Spread",
        "Iron Condor",
    ])

    # Pre-set structure for each strategy
    # Format: (K_list, premium_list, option_types, long_short)
    call_prem = call_price
    put_prem  = put_price
    K2 = K * 1.05   # 5% OTM for spreads
    K3 = K * 0.95   # 5% ITM for spreads

    STRATEGIES = {
        "Long Call":       ([K],     [call_prem],              ['call'], [1]),
        "Long Put":        ([K],     [put_prem],               ['put'],  [1]),
        "Covered Call":    ([K],     [call_prem],              ['call'], [-1]),  # short call
        "Protective Put":  ([K],     [put_prem],               ['put'],  [1]),
        "Straddle":        ([K, K],  [call_prem, put_prem],    ['call','put'], [1, 1]),
        "Bull Call Spread": ([K, K2],[call_prem,
                              BlackScholes(S, K2, T, r, sigma, 'call').price()],
                              ['call','call'], [1,-1]),
        "Bear Put Spread":  ([K, K3],[put_prem,
                              BlackScholes(S, K3, T, r, sigma, 'put').price()],
                              ['put','put'], [1,-1]),
        "Iron Condor":      ([K3, K, K, K2],
                             [BlackScholes(S,K3,T,r,sigma,'put').price(),
                              put_prem, call_prem,
                              BlackScholes(S,K2,T,r,sigma,'call').price()],
                             ['put','put','call','call'], [-1,1,1,-1]),
    }

    strategy_descriptions = {
        "Long Call":        "Profit if stock rises above K + premium paid.  Max loss = premium.",
        "Long Put":         "Profit if stock falls below K - premium paid.  Max loss = premium.",
        "Covered Call":     "Own the stock, sell a call. Caps upside but earns premium income.",
        "Protective Put":   "Own the stock, buy a put. Limits downside like insurance.",
        "Straddle":         "Buy a call and put at the same strike. Profit from a big move in either direction.",
        "Bull Call Spread":  "Buy a call at K, sell a call at K2 (higher). Cheaper than a naked call; caps upside.",
        "Bear Put Spread":   "Buy a put at K, sell a put at K3 (lower). Cheaper than a naked put; caps downside profit.",
        "Iron Condor":       "Sell an OTM call spread and an OTM put spread. Profit if stock stays in a range.",
    }

    st.info(f"📖 **{strategy}**: {strategy_descriptions[strategy]}")

    K_l, prem_l, types_l, ls_l = STRATEGIES[strategy]

    # --- Draw payoff diagram inline ---
    S_range = np.linspace(K * 0.5, K * 1.5, 500)
    pnl_arr = np.zeros(len(S_range))

    for kk, pp, tt, ll in zip(K_l, prem_l, types_l, ls_l):
        if tt == 'call':
            payoff = np.maximum(S_range - kk, 0) - pp
        else:
            payoff = np.maximum(kk - S_range, 0) - pp
        pnl_arr += ll * payoff

    fig_pd, ax_pd = plt.subplots(figsize=(10, 5))
    fig_pd.patch.set_facecolor('white')

    ax_pd.fill_between(S_range, pnl_arr, 0, where=(pnl_arr >= 0), alpha=0.2, color='green')
    ax_pd.fill_between(S_range, pnl_arr, 0, where=(pnl_arr < 0),  alpha=0.2, color='red')
    ax_pd.plot(S_range, pnl_arr, color='black', linewidth=2.5, label='P&L at Expiry')
    ax_pd.axhline(0, color='grey', linewidth=1)

    for kk in set(K_l):
        ax_pd.axvline(kk, color='navy', linewidth=0.8, linestyle='--', alpha=0.5)
        ax_pd.text(kk, ax_pd.get_ylim()[1] * 0.9, f'K={kk:.0f}',
                   ha='center', fontsize=9, color='navy')

    ax_pd.set_title(f'{strategy} — Payoff at Expiry', fontweight='bold', fontsize=13)
    ax_pd.set_xlabel('Stock Price at Expiry ($)')
    ax_pd.set_ylabel('Profit / Loss ($)')
    ax_pd.set_facecolor('#f7f7f7')
    ax_pd.grid(True, color='white')
    plt.tight_layout()
    st.pyplot(fig_pd)
    plt.close(fig_pd)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.85em;'>"
    "Built by Eric Lee | Columbia University ORFE | "
    "Demonstrates Black-Scholes pricing, Greeks computation, "
    "and empirical IV surface construction."
    "</div>",
    unsafe_allow_html=True,
)
