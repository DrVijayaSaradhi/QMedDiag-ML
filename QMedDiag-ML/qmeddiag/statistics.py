"""Patient-level paired inference, conditional on the fitted predictions."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata,norm
from sklearn.metrics import roc_auc_score,average_precision_score

FUN={'auroc':roc_auc_score,'auprc':average_precision_score}

def holm(p):
    p=np.asarray(p,float);out=np.full_like(p,np.nan);valid=np.flatnonzero(np.isfinite(p));order=valid[np.argsort(p[valid])]
    out[order]=np.minimum(1,np.maximum.accumulate((len(order)-np.arange(len(order)))*p[order]))
    return out

def patient_average(df):
    # One subject per model, average OOF predictions over repeats/seeds; no pseudo-replication.
    keys=['dataset','variant','patient'];
    if (df.groupby(keys).y.nunique()>1).any():raise ValueError('Inconsistent patient labels')
    return df.groupby(keys,as_index=False).agg(y=('y','first'),p=('p','mean'),pred=('pred','mean'))

def _placements(p,y):
    a=p[y==1];b=p[y==0];m=len(a);n=len(b)
    # DeLong placements via midranks (no quadratic pairwise matrix).
    v10=(rankdata(np.r_[a,b])[:m]-rankdata(a))/n
    v01=1-(rankdata(np.r_[a,b])[m:]-rankdata(b))/m
    return v10,v01

def delong(y,p,q):
    y=np.asarray(y);p=np.asarray(p);q=np.asarray(q);m=int(y.sum());n=len(y)-m
    if min(m,n)<2:return np.nan
    a,b=_placements(p,y);c,d=_placements(q,y);delta=roc_auc_score(y,p)-roc_auc_score(y,q)
    var=np.var(a-c,ddof=1)/m+np.var(b-d,ddof=1)/n
    return float(2*norm.sf(abs(delta)/np.sqrt(var))) if var>0 else (1. if abs(delta)<1e-12 else 0.)

def bootstrap(y,p,q=None,metric='auprc',B=2000,seed=7):
    y=np.asarray(y);p=np.asarray(p);q=None if q is None else np.asarray(q);f=FUN[metric]
    rng=np.random.default_rng(seed);a=np.flatnonzero(y==0);b=np.flatnonzero(y==1)
    if not len(a) or not len(b):raise ValueError('Bootstrap requires both classes')
    obs=f(y,p)-(f(y,q) if q is not None else 0);vals=[]
    for _ in range(B):
        ix=np.r_[rng.choice(a,len(a),replace=True),rng.choice(b,len(b),replace=True)]
        vals.append(f(y[ix],p[ix])-(f(y[ix],q[ix]) if q is not None else 0))
    vals=np.asarray(vals);lo,hi=np.quantile(vals,[.025,.975]);pv=np.nan
    if q is not None:
        # Centered bootstrap null distribution, finite Monte Carlo correction.
        pv=(1+np.sum(np.abs(vals-obs)>=abs(obs)))/(B+1)
    return dict(estimate=float(obs),ci_low=float(lo),ci_high=float(hi),p_bootstrap=float(pv),n=len(y),resamples=B)

def compare(df,B=2000,seed=7):
    df=patient_average(df);cis=[];pairs=[]
    for ds,data in df.groupby('dataset'):
        reference=data[data.variant=='qmed']
        for model,sub in data.groupby('variant'):
            if len(np.unique(sub.y))!=2:continue
            for metric in FUN:
                cis.append(dict(dataset=ds,variant=model,metric=metric,**bootstrap(sub.y.to_numpy(),sub.p.to_numpy(),metric=metric,B=B,seed=seed)))
            if model=='qmed' or reference.empty:continue
            both=reference.merge(sub,on=['dataset','patient'],suffixes=('_qmed','_other'),validate='one_to_one')
            if len(both)!=len(reference) or len(both)!=len(sub):raise ValueError('Paired model predictions do not cover identical patients')
            if not np.array_equal(both.y_qmed,both.y_other):raise ValueError('Label mismatch')
            y=both.y_qmed.to_numpy();p=both.p_qmed.to_numpy();q=both.p_other.to_numpy()
            for metric in FUN:
                row=bootstrap(y,p,q,metric,B,seed);row.update(dataset=ds,comparator=model,metric=metric,
                     p_delong=delong(y,p,q) if metric=='auroc' else np.nan);pairs.append(row)
    ci=pd.DataFrame(cis);pa=pd.DataFrame(pairs)
    if len(pa):
        pa['p_bootstrap_holm']=holm(pa.p_bootstrap);pa['p_delong_holm']=holm(pa.p_delong)
    return ci,pa
