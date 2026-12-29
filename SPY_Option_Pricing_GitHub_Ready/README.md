# SPY Option Pricing | From Stochastic Calculus to Market Data

**Historical option data · Model calibration · Girsanov · Feynman–Kac · Black–Scholes PDE · Numerical validation**

> **Research finding:** In a same-day, 50-contract SPY call holdout, historical-volatility pricing showed a lower RMSE than a single option-calibrated volatility benchmark (**1.2960 vs 1.5585 USD/share**). The historical-volatility model had smaller absolute errors on **43 of 50** contracts. **This is not a trading signal or evidence of predictive superiority.**

📄 **[Read the full illustrated research report (PDF)](report/SPY_Option_Pricing_Research_Report.pdf)**

## Results at a glance

| Experiment | Key finding | Interpretation |
| --- | --- | --- |
| Constant-volatility BS vs. 5-parameter IV smile/term fit (Aug 3–5, 2022) | **55.2–61.6% lower holdout RMSE** | Smile/term structure improved *same-day strike holdout pricing*. |
| Cubic extension of the smile (Aug 5) | **0.29% lower RMSE**, slightly worse spread-tolerance hit rate | Extra polynomial complexity added negligible benefit. |
| GBM estimated from historical SPY returns | **20.5116% annualized historical volatility** | Estimated using 251 log returns ending Aug 4, 2022. |
| Girsanov / Feynman–Kac | **$15.50250** for reference call using historical volatility | Analytic risk-neutral expectation matches Black–Scholes by construction. |
| Numerical PDE solver | **$0.00485 mean absolute error vs. analytical pricing** across 50 calls | Independent numerical implementation is consistent with the analytic benchmark. |
| 50 held-out SPY calls (Aug 5, 2022) | **43/50** closer to mid-market using historical vs pooled implied volatility | Narrow, single-day cross-sectional finding, not a forward test. |

## Research framework

1. **Real quotes and quality control.** Investigate SPY bid/ask mid-prices, strike, expiry and moneyness, filtering abnormal quotes.
2. **Estimate volatility.** Fit a constant Black–Scholes volatility and a polynomial implied-volatility smile/term structure by nonlinear least squares; test on held-out strikes.
3. **Construct physical-measure dynamics.** Use historical adjusted-close log returns to estimate GBM drift and volatility under $\mathbb{P}$.
4. **Change measure.** Apply Girsanov to obtain the risk-neutral drift \(r-q\), holding the GBM diffusion coefficient fixed.
5. **Price and verify.** Evaluate the European-call risk-neutral expectation (Feynman–Kac / Black–Scholes) and solve the corresponding PDE using implicit finite differences.
6. **Compare to market.** Evaluate 50 held-out calls using historical and pooled option-calibrated volatility, including bid/ask and pricing errors.

## Illustrative figures from the experiments

![Observed SPY IV smile versus fitted curves](figures/volatility_smile.png)

![Same-day out-of-sample market prices versus model prices](figures/out_of_sample_pricing.png)

## Repository structure

```text
src/
  run_research_fixed.py   # initial IV calibration and holdout comparison
  run_research_cubic.py   # added cubic coefficient experiment
  phase2_pde_fixed.py     # rate/dividend proxies and implicit PDE solver
  phase3_girsanov.py      # historical GBM estimates, P -> Q, FK pricing
  phase4_compare_50.py   # held-out sample of 50 calls
figures/                 # observed experimental plots
report/                  # full research report (PDF + LaTeX source)
data/                    # data added locally, ignored by Git
```

## Reproduction (macOS, Python 3.13 or similar)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data
curl -L --fail -o data/spy_options_data.csv \
  https://raw.githubusercontent.com/sean-qin-usa/spy-options-analysis/main/spy_options_data.csv
python src/run_research_fixed.py --date 2022-08-05
python src/run_research_cubic.py --date 2022-08-05
python src/phase2_pde_fixed.py --date 2022-08-05
python src/phase3_girsanov.py
python src/phase4_compare_50.py
```

**Important:** Run all commands from the repository root. The scripts use `data/` and `outputs*/` at the project root; the later phases import adjacent modules in `src/`. `phase3_girsanov.py` downloads historical SPY prices via Yahoo/yfinance on first use and saves them as `data/spy_price_history_2021_2022.csv`; future reruns use that local file. Public-data provider behavior and adjusted-price revisions can affect exact reproduction.

### Data provenance

- SPY options snapshot (Aug 1–5, 2022): [sean-qin-usa/spy-options-analysis](https://github.com/sean-qin-usa/spy-options-analysis), external historical dataset.
- SPY adjusted-close history: Yahoo Finance, accessed programmatically using `yfinance`.
- US 3-month Treasury yield: historical short-tenor proxy (not a matching zero-coupon curve).

**Raw third-party datasets are not included in this repository.** Review the original sources' terms and provenance before redistribution.

## Scientific limitations

- **SPY options are American and distributions are discrete**; the implemented Black–Scholes PDE and Feynman–Kac pricing are *European approximations* with a continuous dividend yield.
- The 3-month Treasury yield and inferred dividend yield are approximations, not an internally consistent maturity-specific curve.
- `out-of-sample` means contracts **excluded from same-day calibration**. It does **not** mean predicting future market prices.
- Quotes may contain stale prices and microstructure effects; the result depends on the cleaning, weighting and selection rules.
- Even the better 50-contract model was within quoted bid/ask for just **2%** of contracts; economic pricing accuracy remains limited.
- The equality between analytical Black–Scholes and the Feynman–Kac expectation is a theoretical identity under the chosen model, **not an independent empirical validation**.
- **No arbitrage opportunity, trading strategy, or investment performance is claimed.**

## Development and AI disclosure

**AI-assisted research and software development.** The project was developed collaboratively with **OpenAI ChatGPT**, which provided substantial assistance with Python coding, numerical implementation, debugging, and drafting the research report. The author specified the research objectives, ran the experiments on local historical data, inspected numerical outputs and interpreted the results. The code and research findings should not be presented as independently coded or professionally audited.

**Author:** Pietro Andrea Maria Panattoni — Mathematical Engineering (Quantitative Finance), Politecnico di Milano.
