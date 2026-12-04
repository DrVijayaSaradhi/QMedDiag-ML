import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

def unique_labels(y,groups):
    groups=np.asarray(groups); unique,first=np.unique(groups,return_index=True)
    return unique,np.asarray(y)[first]

def rows(groups,selected): return np.flatnonzero(np.isin(groups,selected))

def disjoint(groups,*partitions):
    sets=[set(np.asarray(groups)[p]) for p in partitions]
    assert all(not (a&b) for i,a in enumerate(sets) for b in sets[i+1:]),'Patient leakage'

def holdout(y,groups,seed=2024):
    g,gy=unique_labels(y,groups)
    train,rest,_,ry=train_test_split(g,gy,test_size=.30,random_state=seed,stratify=gy)
    val,test=train_test_split(rest,test_size=.50,random_state=seed,stratify=ry)
    out=tuple(rows(groups,v) for v in [train,val,test]); disjoint(groups,*out); return out

def folds(y,groups,n_splits,seed):
    g,gy=unique_labels(y,groups)
    n_splits=min(int(n_splits),int(np.bincount(gy).min()))
    if n_splits<2: raise ValueError('Too few patients of a class for grouped CV')
    for a,b in StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed).split(g,gy):
        tr,te=rows(groups,g[a]),rows(groups,g[b]); disjoint(groups,tr,te); yield tr,te

def aggregate(y,groups,p):
    """Patient mean, including arrays whose first dimension is records (e.g. MC draws)."""
    g,gy=unique_labels(y,groups); p=np.asarray(p)
    idx=np.searchsorted(g,groups); counts=np.bincount(idx)
    out=np.zeros((len(g),)+p.shape[1:],dtype=float); np.add.at(out,idx,p)
    return g,gy,out/counts.reshape((-1,)+(1,)*(p.ndim-1))
