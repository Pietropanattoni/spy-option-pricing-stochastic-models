#!/usr/bin/env python3
"""Phase 4: compare 50 held-out SPY calls using P->Q historical volatility
and market-calibrated volatility. Uses existing local CSVs, no downloads.

Run from the root of volatility-research-starter:
    python3 phase4_compare_50.py

The 50 evaluation contracts are NEVER used to estimate q or market sigma.
Historical sigma uses only price returns strictly before the option snapshot.
Models are EUROPEAN approximations to AMERICAN SPY calls.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from phase2_pde_fixed import load_pairs, bs_price, implied_q_proxy, pde_implicit_call

HERE = Path(__file__).resolve().parent.parent
DAY = '2022-08-05'
END_HISTORY = pd.Timestamp(DAY)
HISTORY = HERE / 'data' / 'spy_price_history_2021_2022.csv'
OUT = HERE / 'outputs_pde'
R = 0.0258                         # Aug 5 2022 3M Treasury proxy, not fitted
N_TEST = 50
SEED = 42


def history_estimates():
    if not HISTORY.exists():
        raise FileNotFoundError(
            f'Missing {HISTORY}. First run phase3_girsanov.py to create the daily-price CSV.')
    df = pd.read_csv(HISTORY)
    if not {'Date', 'Adj Close'}.issubset(df.columns):
        raise ValueError('Historical CSV needs columns Date and Adj Close.')
    df['date'] = pd.to_datetime(df['Date'], utc=True, errors='coerce').dt.tz_localize(None)
    df['adjusted'] = pd.to_numeric(df['Adj Close'], errors='coerce')
    df = df[(df.date >= pd.Timestamp('2021-08-05')) &
            (df.date < END_HISTORY) & (df.adjusted > 0)].copy()
    df = df.sort_values('date').drop_duplicates('date')
    log_returns = np.log(df.adjusted / df.adjusted.shift()).dropna().to_numpy()
    if len(log_returns) < 150:
        raise ValueError(f'Only {len(log_returns)} historic returns. Expected >= 150.')
    sigma = float(np.std(log_returns, ddof=0) * np.sqrt(252))
    mu_log = float(np.mean(log_returns) * 252)
    mu_total = mu_log + sigma ** 2 / 2
    return sigma, mu_total, len(log_returns), df.date.min().date(), df.date.max().date()


def select_50_calls(a):
    # OTM / ATM calls: helps avoid deep-ITM early-exercise complications.
    candidates = a[(a.K >= a.S) &
                   (a.cs / a.C < 0.30) &
                   (a['T'] >= 0.10) & (a['T'] <= 0.65)].copy()
    candidates = candidates[candidates.C > 0.10]
    candidates = candidates.drop_duplicates(['exp', 'K'], keep='first')
    if len(candidates) < N_TEST:
        raise ValueError(f'Only {len(candidates)} eligible OTM calls; need 50. Relax filters carefully.')
    # Five maturity strata, ten random contracts from each, with reproducible seed.
    candidates['maturity_group'] = pd.qcut(
        candidates['T'].rank(method='first'), q=5, labels=False)
    selected = candidates.groupby('maturity_group', group_keys=False).sample(
        n=N_TEST // 5, random_state=SEED)
    return selected.sort_values(['T', 'K']).copy()


def fit_sigma_only_from_train(train, r, q):
    s, k, t = [train[col].to_numpy(dtype=float) for col in ('S','K','T')]
    is_call = k >= s
    mid = np.where(is_call, train.C.to_numpy(), train.P.to_numpy())
    spread = np.where(is_call, train.cs.to_numpy(), train.ps.to_numpy())
    valid = (spread > 0) & (mid > .05) & (spread / np.maximum(mid, .10) < .5)
    s,k,t,mid,spread,is_call = [x[valid] for x in (s,k,t,mid,spread,is_call)]
    if len(mid) < 30:
        raise ValueError(f'Only {len(mid)} training OTM option prices.')
    def residual(z):
        call = bs_price(s,k,t,r,q,float(z[0]),True)
        put = bs_price(s,k,t,r,q,float(z[0]),False)
        return (np.where(is_call,call,put)-mid) / np.maximum(spread,.10)
    fit = least_squares(residual, x0=[.20], bounds=([.03],[1.0]))
    if not fit.success:
        raise RuntimeError(f'Sigma calibration failed: {fit.message}')
    return float(fit.x[0]),len(mid)


def summary(df, price_col):
    err = df[price_col].to_numpy()-df.market_mid.to_numpy()
    return dict(MAE=float(np.mean(abs(err))),
                RMSE=float(np.sqrt(np.mean(err**2))),
                within_spread_pct=float(100*np.mean(np.abs(err)<=df.spread.to_numpy()/2)),
                bias=float(np.mean(err)))


def main():
    a = load_pairs(DAY)
    sigma_hist, mu_total, nreturns, first,last = history_estimates()
    test = select_50_calls(a)
    # Exclude EVERY held-out (expiry, strike) pair from estimates of q and sigma.
    excluded = pd.MultiIndex.from_frame(test[['exp','K']])
    all_keys = pd.MultiIndex.from_frame(a[['exp','K']])
    train = a.loc[~all_keys.isin(excluded)].copy()
    q, n_q, ok = implied_q_proxy(train, R)
    if not ok:
        raise RuntimeError('q calibration failed')
    sigma_opt, n_cal = fit_sigma_only_from_train(train,R,q)
    mu_price = mu_total - q
    lam = (mu_price - (R - q))/sigma_hist

    result = pd.DataFrame({
        'date':DAY,
        'expiry':test.exp.dt.strftime('%Y-%m-%d').to_numpy(),
        'spot':test.S.to_numpy(),
        'strike':test.K.to_numpy(),
        'T_years':test['T'].to_numpy(),
        'call_bid':test.c_bid.to_numpy(),
        'call_ask':test.c_ask.to_numpy(),
        'market_mid':test.C.to_numpy(),
        'spread':test.cs.to_numpy(),
    })
    # Feynman-Kac lognormal expectation under Q, expressed in the BS closed form.
    result['Q_FK_historical_sigma'] = bs_price(result.spot,result.strike,result.T_years,
                                               R,q,sigma_hist,True)
    result['Q_FK_option_sigma'] = bs_price(result.spot,result.strike,result.T_years,
                                           R,q,sigma_opt,True)
    # Independently solve the same pricing PDE for all 50 calls.
    for tag,sigma in [('historical_sigma',sigma_hist),('option_sigma',sigma_opt)]:
        result['PDE_'+tag] = [pde_implicit_call(float(s),float(k),float(t),R,q,sigma,
                                               n_s=600,n_t=500)
                                 for s,k,t in zip(result.spot,result.strike,result.T_years)]
    for name in ['Q_FK_historical_sigma','Q_FK_option_sigma',
                 'PDE_historical_sigma','PDE_option_sigma']:
        result['error_'+name] = result[name]-result.market_mid

    print('\nPHASE 4: 50 SPY CALLS — FAIR HOLD-OUT COMPARISON')
    print(f'Option date: {DAY}; raw pairs after quality filters: {len(a)}')
    print(f'Options for TEST: {len(test)}; pairs kept for TRAIN: {len(train)}')
    print(f'Selection: OTM/ATM calls, 5 maturity groups x 10, fixed seed={SEED}')
    print(f'Historical price returns: {nreturns}, {first} to {last}')
    print(f'Historical sigma (P, also used under Q): {sigma_hist:.4%}')
    print(f'Option-calibrated pooled sigma (train only): {sigma_opt:.4%} ({n_cal} OTM training prices)')
    print(f'Treasury proxy r={R:.4%}; q parity proxy (train only)={q:.4%} ({n_q} pairs)')
    print(f'Historical price drift mu={mu_price:.4%}; Girsanov lambda={lam:+.5f}; Q drift r-q={R-q:.4%}')
    print('\nPricing results on 50 UNSEEN calls (USD per ETF share):')
    for col in ['Q_FK_historical_sigma','Q_FK_option_sigma',
                'PDE_historical_sigma','PDE_option_sigma']:
        metrics=summary(result,col)
        print(f'  {col:24s}  MAE={metrics["MAE"]:.4f}  RMSE={metrics["RMSE"]:.4f}  '
              f'within bid/ask={metrics["within_spread_pct"]:.1f}%  bias={metrics["bias"]:+.4f}')
    for tag in ['historical_sigma','option_sigma']:
        dif = result['PDE_'+tag] - result['Q_FK_'+tag]
        print(f'  PDE vs analytical FK [{tag}]: mean abs numerical error={abs(dif).mean():.5f}; max={abs(dif).max():.5f}')
    better_hist = (abs(result.error_Q_FK_historical_sigma) < abs(result.error_Q_FK_option_sigma)).sum()
    ties = np.isclose(abs(result.error_Q_FK_historical_sigma),abs(result.error_Q_FK_option_sigma)).sum()
    print(f'Historical-sigma price closer to market on {better_hist}/50 contracts (ties ~ {ties}).')
    OUT.mkdir(exist_ok=True)
    path=OUT/'phase4_50_calls_2022-08-05.csv'
    result.to_csv(path,index=False)
    print(f'\nSaved full results: {path}')
    print('CAUTION: same-day cross-sectional holdout, NOT future prediction; SPY options are')
    print('American with discrete dividends; r and q are imperfect proxies. No trading signal.')


if __name__ == '__main__':
    main()
