import numpy as np
import pandas as pd
from .metrics import evaluate,risk_coverage


def perturb(X,train,kind,level,rng):
    out=X.copy();columns=[c for c in X if not c.startswith('missing__')]
    if kind=='noise':
        for c in columns:
            if not pd.api.types.is_numeric_dtype(train[c]) or set(train[c].dropna().unique()).issubset({0,1}):continue
            v=train[c].dropna();scale=float(v.quantile(.75)-v.quantile(.25)) if len(v) else 0.
            if not np.isfinite(scale) or scale<=0:scale=float(v.std(ddof=0)) if len(v) else 0.
            if np.isfinite(scale) and scale>0:out[c]=out[c].astype(float)+rng.normal(0,level*scale,len(X))
    elif kind=='mask':
        for c in columns:out.loc[rng.random(len(out))<level,c]=np.nan
    elif kind=='group_mask':
        chosen=[c for c in columns if c.startswith(str(level)+'__') or c==level]
        if not chosen:raise ValueError(f'Unknown feature group {level}')
        out[chosen]=np.nan
    else:raise ValueError(kind)
    if kind!='noise':
        for c in out:
            if c.startswith('missing__'):
                block=[v for v in columns if v.startswith(c.removeprefix('missing__')+'__')]
                if block:out[c]=out[block].isna().all(axis=1).astype(int)
    return out

def robustness(bundle,train,test,y,g,cfg,seed):
    rows=[];rng=np.random.default_rng(seed)
    def save(kind,level,ids,gy,p):
        m=evaluate(gy,p,bundle.threshold,cfg['ece_bins']);rows.append(dict(kind=kind,level=str(level),**m))
    ids,gy,p=bundle.predict(test,y,g)
    for kind,levels in [('noise',[0.,.05,.10,.15,.20]),('mask',[0.,.10,.20,.30,.40])]:
        for v in levels:
            t=perturb(test,train,kind,v,rng);save(kind,v,*bundle.predict(t,y,g))
    groups=list(dict.fromkeys(c.split('__')[0] for c in test if not c.startswith('missing__')))
    for name in groups[:5]:save('group_mask',name,*bundle.predict(perturb(test,train,'group_mask',name,rng),y,g))
    for prev in [.10,.25,.50,.75]:
        pos=np.flatnonzero(gy==1);neg=np.flatnonzero(gy==0);n=len(gy);n1=max(1,min(n-1,round(n*prev)))
        ix=np.r_[rng.choice(pos,n1,replace=True),rng.choice(neg,n-n1,replace=True)]
        save('prevalence',prev,ids[ix],gy[ix],p[ix])
    return rows
