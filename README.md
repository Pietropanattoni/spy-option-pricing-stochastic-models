# Market-Calibrated Option Pricing — Phase 1

**Goal:** Validate real historical SPY option quotes; invert option prices to implied volatility; fit two models directly to market mid-prices using SciPy nonlinear least squares; test on held-out strikes and visualize price errors/smiles.

## Data (not artificial)
Source: [sean-qin-usa/spy-options-analysis](https://github.com/sean-qin-usa/spy-options-analysis). Public 6.3 MB CSV, Aug 1–5, 2022, about 22,962 rows pairing calls and puts. Check the original source's provenance and reuse terms before redistribution. The script downloads the original CSV on first run; it does not fabricate quotes. Data are **not bundled** with the starter due to download restrictions in the preparation environment.

## Run (Mac / VS Code Terminal)
```bash
cd volatility-research-starter
python3 -m pip install -r requirements.txt
python3 run_research.py
```
If automatic download fails: manually download [CSV](https://github.com/sean-qin-usa/spy-options-analysis/blob/main/spy_options_data.csv) with `Download raw file`, save as `data/spy_options_data.csv`, rerun.

## Real outputs generated on your laptop
- `outputs/cleaned_option_quotes.csv` — audited OTM contracts, implied vol calculated from mid-market option prices.
- `outputs/volatility_smile.png` — observed implied volatility vs calibrated parametric smile at several expirations.
- `outputs/holdout_metrics.csv` — out-of-sample MAE, RMSE, % predictions inside quoted bid/ask for two models.
- `outputs/out_of_sample_pricing.png` — observed vs predicted prices of unseen strikes.
- `outputs/results.txt` — fitted parameters, sample counts, critical caveats.

## Method
1. Keep options with a positive bid and non-crossed ask, limit huge spreads, limit abs(log(K/S)) to 0.20, use OTM calls/puts.
2. Invert Black–Scholes (with *illustrative* annual r=2.5% and q=1.5%) to obtain option-specific IVs. These must be replaced with historical rate/dividend term structures for publication-grade results.
3. Train on four of every five ordered strikes per expiry/type, hold out every fifth. This is cross-sectional interpolation, **not future prediction**.
4. Minimize `sum(((model_mid-market_mid)/max(spread,0.10))**2)` for (a) one sigma and (b) polynomial sigma = b0 + b1*m + b2*m^2 + b3*sqrt(T) + b4*m*sqrt(T). Calibrate prices, **not** vendors' IV values. Nonlinear-least-squares model can overfit and violate static arbitrage; this is a research baseline, **not a production vol surface**.
5. Report held-out option mid-price errors and spread-normalized diagnostic.

## Important limitations
SPY options are American and pay dividends: European Black–Scholes is an approximation, especially for puts. Historical dates + r,q are not aligned in this first cut. Changing historical funding and dividend assumptions can shift calibration. Out-of-sample refers to excluded strikes *within one date*, not forecasting new days. We will address with SPX European-style data, implied forward estimation, arbitrage-aware interpolation and time-forward tests later.
