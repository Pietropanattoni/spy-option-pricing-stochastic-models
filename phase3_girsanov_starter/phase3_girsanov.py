#!/usr/bin/env python3
"""Phase 3: historical SPY returns -> GBM under P -> Girsanov -> Q -> Feynman-Kac.

Uses only prices available by 2022-08-05, never prices from the future.
SPY's dividend-adjusted closes approximate total returns; the drift of the ex-dividend
share price is approximated by subtracting an assumed continuous dividend yield.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm

END_DATE = '2022-08-05'
LOOKBACK_START = '2021-08-05'
# Existing phase-2 example: observed option & estimated inputs
S0, K, T = 413.44, 414.0, 0.2110
R, Q = 0.0258, 0.018693  # r Treasury proxy; q approximation from US-style option parity
SIGMA_OPTION = 0.210158
MARKET_MID = 15.39
OUT = Path('outputs_pde')
DATA = Path('data/spy_price_history_2021_2022.csv')


def obtain_history(csv_path: Path):
    if csv_path.exists():
        print(f'Reading historical daily prices: {csv_path}')
        data = pd.read_csv(csv_path)
        data.columns = data.columns.astype(str).str.strip()
        if 'Date' not in data.columns or 'Adj Close' not in data.columns:
            raise ValueError('Saved CSV lacks Date or Adj Close. Delete it and rerun to re-download.')
        data['Date'] = pd.to_datetime(data['Date'], utc=True).dt.tz_localize(None)
        return data

    try:
        import yfinance as yf
    except ImportError as e:
        raise SystemExit('Install yfinance first: python3 -m pip install yfinance') from e
    print('Downloading SPY historical daily prices with yfinance (Yahoo Finance)...')
    hist = yf.Ticker('SPY').history(start=LOOKBACK_START, end='2022-08-06',
                                    interval='1d', auto_adjust=False,
                                    actions=True, raise_errors=True)
    if hist is None or hist.empty:
        raise RuntimeError('No prices downloaded. Check network and try again.')
    data = hist.reset_index()
    data.columns = [str(x).strip() for x in data.columns]
    first = data.columns[0]
    if first != 'Date':
        data = data.rename(columns={first: 'Date'})
    data['Date'] = pd.to_datetime(data['Date'], utc=True).dt.tz_localize(None)
    if 'Adj Close' not in data.columns:
        raise RuntimeError('Missing adjusted close from data provider; cannot estimate total returns safely.')
    DATA.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATA, index=False)
    print(f'Saved data to {DATA}')
    return data


def estimate_parameters(data):
    d = data.copy()
    d['Date'] = pd.to_datetime(d['Date'])
    d = d[(d['Date'] >= LOOKBACK_START) & (d['Date'] <= END_DATE)].sort_values('Date')
    d = d.dropna(subset=['Adj Close']).drop_duplicates('Date')
    adj = pd.to_numeric(d['Adj Close'], errors='coerce')
    d = d[adj.gt(0)].copy()
    d['Adjusted'] = pd.to_numeric(d['Adj Close'])
    x = np.log(d['Adjusted'] / d['Adjusted'].shift(1)).dropna().to_numpy(dtype=float)
    if len(x) < 150:
        raise ValueError(f'Only {len(x)} valid daily returns; expected >= 150.')
    if d['Date'].max() < pd.Timestamp(END_DATE):
        print('WARNING: 2022-08-05 missing from downloaded prices; no forward data used.')
    # GBM log returns: N((mu - .5*sigma^2)*dt, sigma^2*dt); dt=1/252
    mu_log = float(np.mean(x)) * 252
    sigma = float(np.std(x, ddof=0) * np.sqrt(252))  # Gaussian maximum likelihood
    mu_total = mu_log + 0.5 * sigma**2
    mu_price = mu_total - Q  # Approximation: mu_total = mu_price + continuous dividend yield
    se_mu_log = sigma * np.sqrt(252 / len(x))  # annualized rough SE (ignores serial dependence)
    return d, x, mu_log, sigma, mu_total, mu_price, se_mu_log


def bs_call(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5*sigma*sigma)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return float(S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2))


def expectation_under_measure(S, K, T, drift, sigma, r):
    # Analytical truncated lognormal expectation, NOT Monte Carlo.
    # S_T = S*exp((drift - 0.5*sigma²)*T + sigma*sqrt(T)*Z).
    m = np.log(S) + (drift - 0.5*sigma*sigma)*T
    v = sigma * np.sqrt(T)
    a = (m - np.log(K)) / v
    expected_payoff = np.exp(m + 0.5*v*v) * norm.cdf(a + v) - K * norm.cdf(a)
    return float(np.exp(-r*T)*expected_payoff)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, default=DATA, help='Local CSV with Date and Adj Close')
    args = parser.parse_args()
    d = obtain_history(args.csv)
    d, x, mu_log, sigma, mu_total, mu_price, se_mu = estimate_parameters(d)
    market_price = MARKET_MID
    lam = (mu_price - (R - Q)) / sigma
    q_drift = mu_price - sigma*lam
    hist_price = bs_call(S0, K, T, R, Q, sigma)
    q_expectation = expectation_under_measure(S0, K, T, q_drift, sigma, R)
    p_expectation = expectation_under_measure(S0, K, T, mu_price, sigma, R)
    calibrated_price = bs_call(S0, K, T, R, Q, SIGMA_OPTION)

    report = f'''PHASE 3: SPY HISTORICAL GBM -> GIRSANOV -> FEYNMAN-KAC
Data: {d['Date'].min().date()} to {d['Date'].max().date()} (no later data)
Historical SPY adjusted-close log returns: {len(x)}
Estimated annualized mean log return: {mu_log:.4%}
Estimated annualized GBM total-return drift mu_total: {mu_total:.4%}
Estimated annualized GBM ex-dividend price drift mu_price=mu_total-q: {mu_price:.4%}
Historical GBM volatility sigma_P: {sigma:.4%}
Approx. SE of annualized mean log return: {se_mu:.4%} (VERY uncertain)
Proxies from Phase 2: r={R:.4%}; q={Q:.4%} (q approximate, not known dividend curve)
Girsanov lambda = [mu_price - (r-q)]/sigma = {lam:.6f}
P: dS = mu_price * S dt + sigma_P * S dW_P
Q: dS = (r-q) * S dt + sigma_P * S dW_Q
Q drift numerically = {q_drift:.4%}; r-q = {R-Q:.4%}
Option (2022-08-05): S={S0}, K={K}, T={T} years; market midpoint={market_price:.5f}
PDE/BS using HISTORICAL sigma (P -> Q): {hist_price:.5f}
Feynman-Kac lognormal expectation under Q, same HISTORICAL sigma: {q_expectation:.5f}
Difference expectation vs BS: {q_expectation-hist_price:+.8f}
Discounted payoff expectation under P (NOT an arbitrage-free price): {p_expectation:.5f}
BS using OPTION-IMPLIED pooled sigma={SIGMA_OPTION:.4%}: {calibrated_price:.5f}
Market option midpoint: {market_price:.5f}
Error historical-sigma BS vs market: {hist_price-market_price:+.5f}
Error implied-sigma BS vs market: {calibrated_price-market_price:+.5f}

IMPORTANT:
- Estimating mu_total from 1y of daily returns is VERY noisy; not a reliable forecast.
- Adj Close is adjusted for distributions; mu_price = mu_total - q is a simplified approximation.
- Girsanov changes drift, NOT sigma in this GBM model: sigma_Q=sigma_P.
- Switching historical sigma for implied sigma changes the model's sigma; Girsanov alone does not do that.
- The Q expectation and BS agree BY MATHEMATICAL CONSTRUCTION, not as evidence of market accuracy.
- SPY options are American and dividends discrete; European call benchmark is approximate.
- r is a 3-month Treasury yield proxy, q parity proxy; neither is an exact term-matched curve.
- A quote date's adjusted-close series may be retrospectively adjusted; avoid using future adjustments in a trading backtest.
'''
    print(report)
    OUT.mkdir(exist_ok=True)
    (OUT / 'phase3_girsanov_results.txt').write_text(report)
    pd.DataFrame({'date': d['Date'], 'adjusted_close': d['Adjusted']}).to_csv(OUT/'phase3_spy_daily.csv', index=False)
    print(f'Saved results in {OUT}/')

if __name__ == '__main__':
    main()
