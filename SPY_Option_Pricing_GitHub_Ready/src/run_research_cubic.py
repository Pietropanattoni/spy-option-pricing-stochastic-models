"""Six-parameter cubic smile comparison using real SPY option quotes.
Source: sean-qin-usa/spy-options-analysis (Aug 1–5 2022).
No synthetic observations are used in live mode.
"""
from pathlib import Path
import argparse
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import least_squares, brentq

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data'/'spy_options_data.csv'
OUT=ROOT/'outputs_cubic'; OUT.mkdir(exist_ok=True)
URL='https://raw.githubusercontent.com/sean-qin-usa/spy-options-analysis/main/spy_options_data.csv'

def get_data():
    if not DATA.exists():
        print('Downloading the real SPY option dataset (about 6 MB) ...')
        try: urllib.request.urlretrieve(URL,DATA)
        except Exception as e:
            raise RuntimeError(f'Download failed: {e}\nManual download: {URL}\nPlace CSV in {DATA}') from e
    return pd.read_csv(DATA,low_memory=False)

def col(df,*candidates):
    for c in candidates:
        if c in df.columns:return c
    return None

def as_num(s): return pd.to_numeric(s.astype(str).str.replace(',','',regex=False).str.replace('%','',regex=False),errors='coerce')

def standardize(raw):
    d=raw.copy()
    d.columns=[str(x).strip().lower().replace(' ','_').replace('-','_').replace('.','_').strip('[]_') for x in d.columns]
    print('Input columns:',', '.join(d.columns))
    date=col(d,'date','quote_date','quotedate','trade_date','data_date','data_date_','underlying_date','quote_readtime')
    expiry=col(d,'expiration','expiration_date','expiry','expire_date','expirationdate','exp_date')
    strike=col(d,'strike','strike_price','strikeprice')
    spot=col(d,'underlying_price','underlyingprice','underlying','stock_price','spot','underlying_last','underlying_last_price')
    days=col(d,'dte','days_to_expiration','days_to_expiry','days_to_exp')
    if strike is None or spot is None: raise ValueError(f'Could not identify strike/underlying-price fields. Columns: {list(d.columns)}')
    if date is None: raise ValueError(f'Could not identify quote-date field. Columns: {list(d.columns)}')
    d['quote_date']=pd.to_datetime(d[date],errors='coerce')
    if expiry: d['expiration']=pd.to_datetime(d[expiry],errors='coerce')
    elif days: d['expiration']=d['quote_date']+pd.to_timedelta(as_num(d[days]),unit='D')
    else: raise ValueError('Missing expiry/DTE')
    d['strike_std']=as_num(d[strike]);d['spot_std']=as_num(d[spot]);
    d['T']=(d.expiration-d.quote_date).dt.days/365.0
    rows=[]
    # Dataset has paired call/put fields. Also accept already-long format.
    typ=col(d,'type','option_type','right','put_call')
    if typ is not None and col(d,'bid','bid_price') is not None:
        df=d.copy(); df['type_std']=df[typ].astype(str).str.upper().str[0]
        df['bid_std']=as_num(df[col(d,'bid','bid_price')]);df['ask_std']=as_num(df[col(d,'ask','ask_price')]);
        rows.append(df)
    else:
        for prefix,kind in [('c','C'),('p','P'),('call','C'),('put','P')]:
            b=col(d,f'{prefix}_bid',f'{prefix}_bid_price',f'{prefix}bid',f'{prefix}_bidprice',f'{prefix}_best_bid')
            a=col(d,f'{prefix}_ask',f'{prefix}_ask_price',f'{prefix}ask',f'{prefix}_askprice',f'{prefix}_best_ask')
            if b and a:
                df=d.copy();df['type_std']=kind;df['bid_std']=as_num(df[b]);df['ask_std']=as_num(df[a]);rows.append(df)
    if not rows: raise ValueError('Missing bid/ask fields; inspect printed headers and adapt aliases')
    all_=pd.concat(rows,ignore_index=True)
    all_['mid']=(all_.bid_std+all_.ask_std)/2
    all_['spread']=all_.ask_std-all_.bid_std
    all_=all_.loc[(all_['T']>10/365)&(all_['T']<1.6)&(all_.spot_std>0)&(all_.strike_std>0)&(all_.bid_std>0)&(all_.ask_std>all_.bid_std)&(all_.spread/all_.mid<0.6)].copy()
    all_['m']=np.log(all_.strike_std/all_.spot_std)
    all_=all_[all_.m.abs()<.20]
    # OTM: calls K>=S and puts K<S (avoid deeply ITM American optionality)
    all_=all_[((all_.type_std=='C')&(all_.strike_std>=all_.spot_std))|((all_.type_std=='P')&(all_.strike_std<all_.spot_std))]
    return all_

def bs_price(S,K,T,r,q,sigma,is_call):
    T=np.maximum(np.asarray(T,dtype=float),1e-10)
    sigma=np.maximum(np.asarray(sigma,dtype=float),1e-6)
    d1=(np.log(S/K)+(r-q+sigma*sigma/2)*T)/(sigma*np.sqrt(T));d2=d1-sigma*np.sqrt(T)
    call=S*np.exp(-q*T)*norm.cdf(d1)-K*np.exp(-r*T)*norm.cdf(d2)
    put=K*np.exp(-r*T)*norm.cdf(-d2)-S*np.exp(-q*T)*norm.cdf(-d1)
    return np.where(is_call,call,put)

def iv_from_prices(df,r,q):
    res=[]
    for x in df.itertuples(index=False):
        S,K,T,price,call=x.spot_std,x.strike_std,x.T,x.mid,x.type_std=='C'
        try:
            low=bs_price(S,K,T,r,q,.01,call);high=bs_price(S,K,T,r,q,3.0,call)
            if not (low<price<high): res.append(np.nan);continue
            v=brentq(lambda s:bs_price(S,K,T,r,q,s,call)-price,.01,3.0,xtol=1e-8)
            res.append(v)
        except Exception:res.append(np.nan)
    return np.asarray(res)

def score(pred,real,spread):
    err=pred-real
    return {'MAE':float(np.mean(np.abs(err))),'RMSE':float(np.sqrt(np.mean(err**2))),
            'within_half_spread_pct':float(100*np.mean(np.abs(err)<=spread/2)),
            'n':int(len(err))}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--date',default=None,help='Optional trading date YYYY-MM-DD')
    parser.add_argument('--risk-free',type=float,default=.025,help='ILLUSTRATIVE annual rate; replace with historical risk-free curve')
    parser.add_argument('--dividend',type=float,default=.015,help='ILLUSTRATIVE dividend yield; replace with actual dividends/forwards')
    args=parser.parse_args()
    raw=get_data(); d=standardize(raw)
    dates=sorted(d.quote_date.dt.strftime('%Y-%m-%d').dropna().unique())
    chosen=args.date or dates[-1]
    a=d[d.quote_date.dt.strftime('%Y-%m-%d')==chosen].copy()
    if len(a)<30:raise ValueError(f'Only {len(a)} valid contracts on {chosen}. Available dates: {dates}')
    print(f'Loaded {len(raw):,} source rows; {len(a):,} filtered OTM contracts on {chosen}')
    a['iv']=iv_from_prices(a,args.risk_free,args.dividend)
    a=a[a.iv.between(.03,1.5)].copy()
    if len(a)<30:raise ValueError(f'Not enough valid IV observations: {len(a)}')
    # Deterministic out-of-sample across strikes within each expiration.
    a=a.sort_values(['expiration','strike_std','type_std']).copy()
    a['rank']=a.groupby(['expiration','type_std']).cumcount()
    train=a[a['rank']%5 != 0].copy();test=a[a['rank']%5 == 0].copy()
    if len(test)<10:raise ValueError('Insufficient test contracts')
    print('Strike hold-out:',len(train),'train and',len(test),'test options')
    r,q=args.risk_free,args.dividend
    def features(df):
        x=df.m.to_numpy(); t=df['T'].to_numpy()
        return np.column_stack([np.ones(len(x)),x,x*x,np.sqrt(t),x*np.sqrt(t)])
    Xtr=features(train);Xte=features(test)
    # Add exactly one cubic coefficient to the original five-coefficient volatility function.
    # For conditioning, express the cubic basis as (k / 0.1)^3. This is just a rescaling
    # of k^3, not an additional parameter or a new type of model.
    def cubic_features(df):
        x=df.m.to_numpy()
        return np.column_stack([features(df), (x/.1)**3])
    Xtr6=cubic_features(train);Xte6=cubic_features(test)
    def prices(df,iv): return bs_price(df.spot_std.to_numpy(),df.strike_std.to_numpy(),df['T'].to_numpy(),r,q,iv,(df.type_std=='C').to_numpy())
    def residual(sig,model,df,X):
        return (prices(df,np.clip(model(sig,X),.03,1.5))-df.mid.to_numpy())/np.maximum(df.spread.to_numpy(),.10)
    constant=lambda theta,X:np.full(X.shape[0],theta[0])
    smile=lambda theta,X:X@theta
    c=least_squares(residual,[.2],args=(constant,train,Xtr),bounds=([.03],[1.5]),max_nfev=150)
    h=least_squares(residual,[.2,-.12,.6,.015,0],args=(smile,train,Xtr),bounds=([.03,-3,-5,-1,-5],[1.5,3,5,1,5]),max_nfev=800)
    cubic=least_squares(residual,[*h.x,0.0],args=(smile,train,Xtr6),
                        bounds=([.03,-3,-5,-1,-5,-1.0],[1.5,3,5,1,5,1.0]),
                        max_nfev=1000)
    predictions={'BS constant volatility': prices(test,constant(c.x,Xte)),
                 'BS fitted smile/term': prices(test,np.clip(smile(h.x,Xte),.03,1.5)),
                 'BS smile + cubic': prices(test,np.clip(smile(cubic.x,Xte6),.03,1.5))}
    metrics=pd.DataFrame([{'model':k,**score(v,test.mid.to_numpy(),test.spread.to_numpy())} for k,v in predictions.items()])
    metrics.to_csv(OUT/'holdout_metrics.csv',index=False)
    test[['quote_date','expiration','strike_std','spot_std','type_std','mid','spread','iv','T','m']].assign(**{'BS_constant':predictions['BS constant volatility'],'BS_smile':predictions['BS fitted smile/term'],'BS_cubic':predictions['BS smile + cubic']}).to_csv(OUT/'holdout_predictions.csv',index=False)
    a[['quote_date','expiration','strike_std','spot_std','type_std','mid','spread','iv','T','m']].to_csv(OUT/'cleaned_option_quotes.csv',index=False)
    # Plot observations and fitted smile for a few expiries.
    expiries=a.expiration.value_counts(); expiries=expiries[expiries>=15].index.sort_values()[:5]
    fig,ax=plt.subplots(figsize=(9,5))
    colors=plt.cm.viridis(np.linspace(.1,.9,len(expiries)))
    xx=np.linspace(-.19,.19,100)
    for exp,color in zip(expiries,colors):
        sub=a[a.expiration==exp];T=float(sub['T'].median())
        ax.scatter(sub.m,100*sub.iv,s=9,alpha=.45,color=color)
        yy=np.clip(smile(h.x,np.column_stack([np.ones(len(xx)),xx,xx*xx,np.sqrt(T)*np.ones(len(xx)),xx*np.sqrt(T)])),.03,1.5)
        ax.plot(xx,100*yy,color=color,linestyle='--',linewidth=1.2,alpha=.7)
        Xgrid6=np.column_stack([np.ones(len(xx)),xx,xx*xx,
                         np.sqrt(T)*np.ones(len(xx)),xx*np.sqrt(T),(xx/.1)**3])
        yc=np.clip(smile(cubic.x,Xgrid6),.03,1.5)
        ax.plot(xx,100*yc,color=color,label=str(exp.date()))
    ax.set(xlabel='Log-moneyness log(K/S)',ylabel='Implied volatility (%)',title=f'SPY implied volatility: cubic (solid) vs quadratic (dashed) — {chosen}')
    ax.legend(title='Expiration',fontsize=8);fig.tight_layout();fig.savefig(OUT/'volatility_smile.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,p in predictions.items():ax.scatter(test.mid,p,s=10,alpha=.5,label=name)
    end=np.percentile(test.mid,98)
    ax.plot([0,end],[0,end],'k--',linewidth=1,label='Perfect fit')
    ax.set(xlabel='Observed option mid-price ($/share)',ylabel='Predicted price ($/share)',title='Out-of-sample option pricing');ax.legend();fig.tight_layout();fig.savefig(OUT/'out_of_sample_pricing.png',dpi=180);plt.close(fig)
    with (OUT/'results.txt').open('w') as f:
        f.write('REAL SPY OPTIONS RESEARCH — preliminary only\n')
        f.write(f'Data date: {chosen} | raw records: {len(raw)} | valid: {len(a)}\n')
        f.write(f'Assumed r={r:.3%}; q={q:.3%} (NOT historical calibrated inputs)\n')
        f.write(f'BS sigma: {c.x[0]:.5f}\nSmile coefficients (5): {h.x}\n')
        f.write(f'Cubic smile coefficients (6): {cubic.x}\n')
        f.write('Cubic coefficient multiplies (k/0.1)^3, where k=log(K/S);\n')
        f.write('same fixed strike hold-out for all three models.\n')
        f.write(metrics.to_string(index=False)+'\n')
        f.write('CAVEATS: SPY American exercise and dividends, illustrative constant rates, historical snapshot, quote quality, price-weighted objectives; not a trading signal.\n')
    print('\n',metrics.to_string(index=False))
    prior=metrics.loc[metrics.model=='BS fitted smile/term','RMSE'].iloc[0]
    newer=metrics.loc[metrics.model=='BS smile + cubic','RMSE'].iloc[0]
    improvement=100*(prior-newer)/prior
    print(f'\nCubic vs previous smile: RMSE change {improvement:+.2f}% (positive means improvement)')
    print('Cubic coefficients:',np.array2string(cubic.x,precision=6))
    print('\nCreated files in:',OUT)
if __name__=='__main__':main()
