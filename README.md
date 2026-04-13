# Options Pricer & Greeks Dashboard

A professional-grade Python implementation of Black-Scholes options pricing, analytical Greeks computation, and an empirical implied volatility surface — with a live interactive Streamlit dashboard.  Built for a finance/quant portfolio; all mathematics implemented from first principles with no third-party options pricing libraries.

---

## What This Project Demonstrates

This project implements the complete options pricing workflow used by quantitative analysts on equity derivatives desks: pricing European options via the Black-Scholes closed-form solution, computing all five Greeks analytically, numerically inverting the pricing formula to extract implied volatility, and visualizing the empirical IV surface that reveals where the Black-Scholes model breaks down.  The interactive Streamlit dashboard makes every parameter adjustable in real time and fetches live market data via yfinance.

---

## The Mathematics

### The Black-Scholes Formula

For a European **call** option:

$$C = S \cdot N(d_1) - K \cdot e^{-rT} \cdot N(d_2)$$

For a European **put** option (derived via put-call parity):

$$P = K \cdot e^{-rT} \cdot N(-d_2) - S \cdot N(-d_1)$$

Where:

$$d_1 = \frac{\ln(S/K) + \left(r + \frac{\sigma^2}{2}\right) T}{\sigma \sqrt{T}}$$

$$d_2 = d_1 - \sigma\sqrt{T}$$

**What do N(d₁) and N(d₂) mean economically?**

- $N(d_2)$: The **risk-neutral probability** that the call expires in the money (stock price ends above strike).
- $N(d_1)$: The **delta** of the call — the number of shares of stock needed to replicate the option payoff.  The call price is therefore "expected intrinsic value, risk-neutral discounted" which equals "delta × stock − present value of strike × probability of exercise."

---

## The Five Greeks — Quick Reference

| Greek | Formula | What It Measures | Typical Range | Why Traders Care |
|-------|---------|-----------------|---------------|-----------------|
| **Delta (Δ)** | $N(d_1)$ for calls | $\partial C / \partial S$ — option price change per $1 stock move | Call: 0 to 1; Put: −1 to 0 | Primary hedge ratio; delta-neutral = immune to small moves |
| **Gamma (Γ)** | $N'(d_1) / (S\sigma\sqrt{T})$ | Rate of change of delta per $1 stock move | 0 to ∞ (peaks at ATM near expiry) | Convexity exposure; long gamma profits from large moves |
| **Vega (ν)** | $S \cdot N'(d_1) \cdot \sqrt{T} / 100$ | Price change per 1% move in implied vol | 0 to ~0.5 | Options are leveraged bets on volatility; vega is the IV risk |
| **Theta (Θ)** | $-[S N'(d_1) \sigma / (2\sqrt{T}) + rKe^{-rT}N(d_2)] / 365$ | Daily time decay in dollars | Typically −0.01 to −0.50 | Option sellers collect theta; buyers pay it every day |
| **Rho (ρ)** | $KTe^{-rT}N(d_2)/100$ for calls | Price change per 1% move in interest rates | Small for short-dated equity options | Important for long-dated options and interest-rate products |

---

## The Vol Smile

If the Black-Scholes model were a perfect description of reality, implied volatility would be identical for all strikes and expiries — a completely flat surface.  In practice, the IV surface for equity indices like SPY is strongly skewed: out-of-the-money puts (low moneyness, K/S < 1) trade at substantially higher IV than at-the-money options.  This "volatility skew" reflects the market's pricing of crash risk — investors pay a premium for downside protection that the normal-distribution assumption in Black-Scholes cannot justify.  The persistence of the skew is evidence that equity returns have fat tails (more frequent large drawdowns than a log-normal distribution predicts), and it is the primary reason more sophisticated stochastic volatility models (Heston, SABR, rough vol) exist.  Despite this, traders continue to use Black-Scholes as a *quoting convention* — prices are expressed as implied vols precisely because the skew makes the limitations visible.

---

## Academic Foundation

**Black, F. & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities."**  
*Journal of Political Economy*, 81(3), 637–654.

Black and Scholes showed that a continuously rebalanced delta-hedged portfolio of an option and the underlying stock earns exactly the risk-free rate, regardless of the stock's expected return.  This insight — that expected return drops out of the pricing equation — was revolutionary.  It allowed options to be priced purely from observable quantities: the stock price, strike, expiry, interest rate, and volatility.  Merton extended the framework the same year, and the three shared the Nobel Prize in Economics in 1997.

---

## Project Structure

```
options-pricer/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── .gitignore
├── run.py                      # Static demo: prices, Greeks, and saves all charts
│
├── src/
│   ├── __init__.py
│   ├── black_scholes.py        # Black-Scholes pricing class + standalone function
│   ├── greeks.py               # All 5 analytical Greeks
│   ├── implied_vol.py          # Numerical IV solver + IV surface builder
│   ├── market_data.py          # yfinance wrapper for live prices and options chains
│   └── visualizer.py          # Greeks charts, IV smile, 3D surface, payoff diagrams
│
├── app/
│   └── dashboard.py            # Streamlit interactive dashboard (5 tabs)
│
├── notebooks/
│   └── options_deep_dive.ipynb # Step-by-step walkthrough + delta hedging simulation
│
└── outputs/
    └── .gitkeep                # Charts are saved here when run.py executes
```

---

## How to Install and Run

### Prerequisites
- Python 3.9+ ([python.org](https://www.python.org/downloads/))
- Git ([git-scm.com](https://git-scm.com/))

---

### Step 1 — Clone the Repo

```bash
git clone https://github.com/YOUR_USERNAME/options-pricer.git
cd options-pricer
```

---

### Step 2 — Create & Activate a Virtual Environment

**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

You'll see `(venv)` in your prompt.

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 — Run the Static Demo

```bash
python run.py
```

This prices a 30-day ATM call/put, prints all five Greeks with explanations, and saves charts to `outputs/`.

---

### Step 5 — Launch the Interactive Dashboard

```bash
streamlit run app/dashboard.py
```

A browser window opens automatically at `http://localhost:8501`.  Use the sidebar sliders to adjust any parameter and watch everything update live.

---

### Step 6 — Explore the Notebook

```bash
jupyter notebook
```

Navigate to `notebooks/options_deep_dive.ipynb`.  Run with **Shift+Enter**.

---

## Skills Demonstrated

- **Black-Scholes from first principles**: no options pricing library — all math written explicitly
- **Analytical Greeks**: closed-form derivatives of the BS formula, not numerical finite differences
- **Numerical root finding**: Brent's method (`scipy.optimize.brentq`) to invert BS for implied vol
- **Live market data**: yfinance options chain download and IV surface construction
- **Streamlit dashboard**: interactive parameter controls, live charts, tabbed layout
- **Matplotlib 3D visualization**: implied volatility surface plot
- **Put-call parity verification**: numerical check of a fundamental no-arbitrage relationship
- **Delta hedging simulation**: geometric Brownian motion path simulation and daily hedge rebalancing

---

## Limitations and Honest Caveats

**Black-Scholes assumptions violated in practice:**

1. **Constant volatility** — the vol smile proves this wrong.  Real IV varies by strike and expiry.
2. **Log-normal returns** — equity returns have fat tails; crashes happen more often than the model predicts.
3. **No dividends** — SPY pays quarterly dividends; this model ignores them (would require the Merton (1973) extension).
4. **Continuous hedging** — daily rebalancing incurs transaction costs and introduces discrete-rebalancing error.
5. **No jumps** — stocks can gap on earnings, M&A announcements, or macro events.
6. **Constant risk-free rate** — rates change; this matters for longer-dated options.

**Implementation limitations:**

- This is an **educational implementation** — not suitable for production trading.
- The risk-free rate is hardcoded at 5%; production systems fetch live T-bill rates from FRED.
- The IV solver uses a simple bracket — production solvers use Newton-Raphson with Vega as the derivative for faster convergence.
- The universe is limited to whatever yfinance returns; real trading systems use professional data vendors.
