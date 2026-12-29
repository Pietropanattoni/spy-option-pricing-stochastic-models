"""Phase 2: market inputs -> argmin -> Black-Scholes PDE -> real option quote.
Run in the existing volatility-research-starter folder. No Monte Carlo.
NOTE: SPY options are American and discrete-dividend; European model is a proxy.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm
from scipy.sparse import diags
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
CSV = HERE / 'data' / 'spy_options_data.csv'
OUT = HERE / 'outputs_pde'
OUT.mkdir(exist_ok=True)
# Observed 3-month U.S. Treasury CMT yields, percent; FRED DGS3MO, Aug 2022.
# A short-tenor benchmark, not a full risk-free zero-coupon curve.
R_HIST = {'2022-08-03': 0.0252, '2022-08-04': 0.0250, '2022-08-05': 0.0258}


def as_num(values):
    return pd.to_numeric(values.astype(str).str.replace(',', '', regex=False), errors='coerce')


def load_pairs(day):
    if not CSV.exists():
        raise FileNotFoundError(f'Missing {CSV}. Keep your downloaded CSV in data/.')
    d = pd.read_csv(CSV, low_memory=False)
    d.columns = [str(x).strip().lower().strip('[]_') for x in d.columns]
    needed = ['quote_readtime', 'expire_date', 'underlying_last', 'strike',
              'c_bid', 'c_ask', 'p_bid', 'p_ask']
    missing = [k for k in needed if k not in d.columns]
    if missing:
        raise ValueError(f'Unsupported CSV headers: missing {missing}')
    d['day'] = pd.to_datetime(d.quote_readtime, errors='coerce').dt.strftime('%Y-%m-%d')
    d = d[d.day == day].copy()
    if d.empty:
        raise ValueError(f'No rows for {day}.')
    for k in ['underlying_last', 'strike', 'c_bid', 'c_ask', 'p_bid', 'p_ask']:
        d[k] = as_num(d[k])
    d['exp'] = pd.to_datetime(d.expire_date, errors='coerce')
    d['T'] = (d.exp - pd.Timestamp(day)).dt.days / 365
    d['S'] = d.underlying_last
    d['K'] = d.strike
    d['C'] = (d.c_bid + d.c_ask) / 2
    d['P'] = (d.p_bid + d.p_ask) / 2
    d['cs'] = d.c_ask - d.c_bid
    d['ps'] = d.p_ask - d.p_bid
    d = d[(d.S > 0) & (d.K > 0) & (d['T'] > 30/365) & (d['T'] < .75)].copy()
    d = d[(d.c_bid >= 0) & (d.p_bid >= 0) & (d.cs > 0) & (d.ps > 0)]
    d = d[(d.C > .05) & (d.P > .05) & ((d.K/d.S - 1).abs() < .09)]
    return d


def bs_price(S, K, T, r, q, sig, call=True):
    S, K, T = np.broadcast_arrays(np.asarray(S,float), np.asarray(K,float), np.asarray(T,float))
    T = np.maximum(T, 1e-10)
    sig = max(float(sig), 1e-8)
    d1 = (np.log(S/K) + (r-q+.5*sig**2)*T)/(sig*np.sqrt(T))
    d2 = d1 - sig*np.sqrt(T)
    C = S*np.exp(-q*T)*norm.cdf(d1)-K*np.exp(-r*T)*norm.cdf(d2)
    P = K*np.exp(-r*T)*norm.cdf(-d2)-S*np.exp(-q*T)*norm.cdf(-d1)
    return C if call else P


def implied_q_proxy(pairs, r):
    # European parity proxy C-P = S exp(-q T) - K exp(-r T).
    # SPY violates exact equality (American exercise, discrete dividends).
    near = pairs[((pairs.K/pairs.S-1).abs() < .04)].copy()
    if len(near) < 15:
        raise ValueError('Not enough near-ATM call-put pairs to fit q proxy.')
    S, K, T, C, P = [near[c].to_numpy() for c in ('S','K','T','C','P')]
    spread = np.maximum((near.cs + near.ps).to_numpy(), .15)
    def residual(z):
        q=float(z[0])
        return ((S*np.exp(-q*T)-K*np.exp(-r*T))-(C-P))/spread
    fit = least_squares(residual, x0=[.015], bounds=([0.0],[.08]), loss='soft_l1')
    return float(fit.x[0]), len(near), bool(fit.success)


def fit_sigma(pairs, r, q, target_index):
    # Keep one contract outside sigma calibration.
    a = pairs.drop(index=target_index).copy()
    S, K, T = [a[c].to_numpy() for c in ('S','K','T')]
    is_call = (K >= S)
    mid = np.where(is_call, a.C.to_numpy(), a.P.to_numpy())
    spread = np.where(is_call, a.cs.to_numpy(), a.ps.to_numpy())
    valid = (spread > 0) & (mid > .05) & (spread/np.maximum(mid,.10) < .5)
    S,K,T,mid,spread,is_call = [x[valid] for x in (S,K,T,mid,spread,is_call)]
    if len(mid) < 20:
        raise ValueError('Insufficient liquid OTM options to fit sigma.')
    def residual(z):
        c=bs_price(S,K,T,r,q,float(z[0]),True)
        p=bs_price(S,K,T,r,q,float(z[0]),False)
        return (np.where(is_call,c,p)-mid)/np.maximum(spread,.10)
    fit=least_squares(residual,[.20],bounds=([.03],[1.0]),loss='linear')
    return float(fit.x[0]),len(mid)


def pde_implicit_call(S0, K, T, r, q, sigma, n_s=600, n_t=500):
    """Solve European BS call PDE using backward Euler in time-to-maturity.

    Original PDE: V_t + 0.5 sigma^2 S^2 V_SS + (r-q) S V_S -r V=0.
    With tau=T-t: V_tau = L V, initial V(S,0)=(S-K)^+.
    """
    s_max = max(3*S0,2.7*K)
    grid = np.linspace(0,s_max,n_s+1)
    ds=grid[1]-grid[0]
    dt=T/n_t
    s=grid[1:-1]  # interior
    alpha=.5*sigma**2*s*s/ds**2
    beta=(r-q)*s/(2*ds)
    lo=alpha-beta
    mid=-2*alpha-r
    hi=alpha+beta
    # (I - dt L) V_new = V_old; lower and upper boundary terms to RHS.
    A=diags([-dt*lo[1:], 1-dt*mid, -dt*hi[:-1]],[-1,0,1],shape=(n_s-1,n_s-1),format='csc')
    solve=splu(A).solve
    v=np.maximum(s-K,0.)
    for i in range(1,n_t+1):
        tau=i*dt
        b=v.copy()
        upper=max(s_max*np.exp(-q*tau)-K*np.exp(-r*tau),0.)
        b[-1] += dt*hi[-1]*upper
        v=solve(b)
    full=np.r_[0.,v,max(s_max*np.exp(-q*T)-K*np.exp(-r*T),0.)]
    return float(np.interp(S0,grid,full))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--date',choices=sorted(R_HIST),default='2022-08-05')
    args=parser.parse_args()
    day=args.date
    a=load_pairs(day)
    r=R_HIST[day]
    # Pick a near-ATM, ~2-4 month maturity call with liquid quote.
    calls=a[(a.K>=a.S) & (a['T']>=.15) & (a['T']<=.35) & (a.cs/a.C<.3)].copy()
    if calls.empty:
        calls=a[(a.K>=a.S) & (a.cs/a.C<.4)].copy()
    if calls.empty:
        raise ValueError('No suitable quoted call.')
    calls['pick_score']=(calls.K/calls.S-1).abs()+1.5*(calls['T']-.24).abs()+.1*(calls.cs/calls.C)
    target=calls.sort_values('pick_score').iloc[0]
    # Exclude selected strike/expiry pair from q proxy to avoid direct leakage.
    for_q=a[~((a.exp==target.exp) & (a.K==target.K))]
    q,nq,ok=implied_q_proxy(for_q,r)
    sigma,ns=fit_sigma(a,r,q,target.name)
    S,K,T=float(target.S),float(target.K),float(target['T'])
    print("\nPDE CONVERGENCE TEST")
    print("Grid          PDE Price       |PDE - BS|")

    for n_s, n_t in [(150,125), (300,250), (600,500), (1200,1000)]:
        p = pde_implicit_call(S,K,T,r,q,sigma,n_s=n_s,n_t=n_t)
        bs = float(bs_price(S,K,T,r,q,sigma,True))
        print(f"{n_s}x{n_t:<7} {p:12.6f}    {abs(p-bs):.6f}")

    price_pde=pde_implicit_call(S,K,T,r,q,sigma)
    price_bs=float(bs_price(S,K,T,r,q,sigma,True))
    mkt=float(target.C)
    print(f'Historical SPY option snapshot: {day} | rows after quality filters: {len(a):,}')
    print(f'3-month US Treasury historical proxy r: {r:.4%} (not fitted)')
    print(f'Implied dividend-yield parity proxy q: {q:.4%} ({nq} pairs; approximate for American options)')
    print(f'Sigma via price-error argmin: {sigma:.4%} ({ns} OTM prices, selected option excluded)')
    print(f'Option: SPY CALL | S={S:.2f} | K={K:.2f} | expiry={target.exp.date()} | T={T:.4f}y')
    print(f'Market call midpoint: {mkt:.5f} | bid={target.c_bid:.5f} ask={target.c_ask:.5f}')
    print(f'Black-Scholes analytic: {price_bs:.5f}')
    print(f'PDE implicit finite differences: {price_pde:.5f}')
    print(f'PDE - analytic: {price_pde-price_bs:+.5f} (numerical error)')
    print(f'PDE - market: {price_pde-mkt:+.5f} (model/quote error)')
    print('\nCAUTION: American SPY calls/puts + discrete dividends; parity and European PDE are approximations.')
    print('Treasury 3M par yield is a short-maturity proxy, not a maturity-matched zero rate.')
    results=pd.DataFrame([{'date':day,'S':S,'K':K,'expiry':str(target.exp.date()),'T':T,
        'r_3m_treasury':r,'q_parity_proxy':q,'sigma_argmin':sigma,'call_bid':target.c_bid,
        'call_ask':target.c_ask,'call_mid':mkt,'BS_analytic':price_bs,'PDE_implicit':price_pde,
        'PDE_vs_BS':price_pde-price_bs,'PDE_vs_market':price_pde-mkt}])
    results.to_csv(OUT/f'phase2_{day}.csv',index=False)
    print('Saved:',OUT/f'phase2_{day}.csv')

if __name__=='__main__':
    main()
