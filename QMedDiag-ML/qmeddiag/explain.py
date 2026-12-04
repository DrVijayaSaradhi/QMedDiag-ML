"""Kernel SHAP over original variables; no latent-feature attribution shortcut."""
import numpy as np
import pandas as pd
from pathlib import Path
from .splitting import aggregate

class RawCodec:
    """Numerical transport for mixed-type raw records; round-trip preserves NaNs."""
    def fit(self,X):
        self.columns=list(X.columns);self.cat={};self.sentinel={}
        for c in X:
            if pd.api.types.is_numeric_dtype(X[c]):
                v=X[c].replace([np.inf,-np.inf],np.nan).dropna().astype(float);low=float(v.min()) if len(v) else 0.;scale=max(1.,abs(low)*.1)
                self.sentinel[c]=-1e20
                if (v==self.sentinel[c]).any():raise ValueError('SHAP sentinel collision')
            else:self.cat[c]=sorted(X[c].dropna().astype(str).unique())
        return self
    def encode(self,X):
        cols=[]
        for c in self.columns:
            if c in self.cat:cols.append(X[c].map(lambda v:-1 if pd.isna(v) else (self.cat[c].index(str(v)) if str(v) in self.cat[c] else -2)).to_numpy(float))
            else:cols.append(pd.to_numeric(X[c],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(self.sentinel[c]).to_numpy(float))
        return np.column_stack(cols)
    def decode(self,a):
        a=np.asarray(a);out={}
        for j,c in enumerate(self.columns):
            v=a[:,j]
            if c in self.cat:
                levels=self.cat[c];out[c]=[levels[int(x)] if np.isfinite(x) and 0<=int(x)<len(levels) else ('__qmed_unseen_category__' if x==-2 else np.nan) for x in v]
            else:out[c]=np.where(v==self.sentinel[c],np.nan,v)
        return pd.DataFrame(out)

def explain(bundle,train,test,y,g,out,cfg,seed=42):
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if bundle.calibrator.method=='isotonic':raise ValueError('SHAP for grouped isotonic predictions is not implemented; use temperature calibration')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed);np.random.seed(seed)
    ids=np.unique(g);chosen=rng.choice(ids,min(len(ids),cfg['shap_samples']),replace=False);ix=np.flatnonzero(np.isin(g,chosen));x=test.iloc[ix]
    codec=RawCodec().fit(train);back=codec.encode(train.iloc[rng.choice(len(train),min(len(train),cfg['shap_background']),replace=False)]);a=codec.encode(x)
    def f(a):return bundle.calibrator.records(bundle.predictor.logits(bundle.rep.transform(codec.decode(a))))
    ex=shap.KernelExplainer(f,back);values=ex.shap_values(a,nsamples=cfg['shap_budget'],l1_reg='num_features(10)',silent=True)
    values=np.asarray(values).reshape(len(a),len(codec.columns));base=float(np.asarray(ex.expected_value).reshape(-1)[0]);p=f(a)
    ids,gy,sv=aggregate(y[ix],g[ix],values);_,_,pr=aggregate(y[ix],g[ix],p)
    local=pd.DataFrame(sv,columns=codec.columns);local.insert(0,'patient',ids);local['base_probability']=base;local['prediction']=pr;local['additivity_residual']=pr-base-sv.sum(1);local.to_csv(out/'patient_shap.csv',index=False)
    importance=pd.DataFrame({'feature':codec.columns,'mean_abs_shap':np.abs(sv).mean(0)}).sort_values('mean_abs_shap',ascending=False);importance.to_csv(out/'global_shap.csv',index=False)
    groups={}
    for j,c in enumerate(codec.columns):
        k=c.removeprefix('missing__').split('__')[0];groups.setdefault(k,[]).append(j)
    pd.DataFrame([{'group':k,'mean_abs_group_shap':np.abs(sv[:,v].sum(1)).mean()} for k,v in groups.items()]).sort_values('mean_abs_group_shap',ascending=False).to_csv(out/'grouped_shap.csv',index=False)
    top=importance.head(15).iloc[::-1];fig,ax=plt.subplots(figsize=(8,5));ax.barh(top.feature,top.mean_abs_shap);ax.set_xlabel('Mean absolute patient SHAP (probability)');ax.set_title('Original-feature importance');fig.tight_layout();_save(fig,out/'shap_global');plt.close(fig)
    # SHAP beeswarm on recording-level features, patients are aggregated in CSV above.
    shap.summary_plot(values,a,feature_names=codec.columns,max_display=12,show=False);fig=plt.gcf();fig.tight_layout();_save(fig,out/'shap_beeswarm');plt.close(fig)
    # Additive patient-level waterfall: average recording attributions, same baseline.
    order=np.argsort(-np.abs(sv[0]))[:10];other=sv[0].sum()-sv[0,order].sum();labels=[codec.columns[i] for i in order]+['Other features'];effects=np.r_[sv[0,order],other]
    fig,ax=plt.subplots(figsize=(8,5));current=base
    for j,effect in enumerate(effects):ax.barh(j,abs(effect),left=min(current,current+effect),color='tab:red' if effect>0 else 'tab:blue');current+=effect
    ax.axvline(base,color='gray',linestyle='--',label=f'Base {base:.3f}');ax.axvline(pr[0],color='black',label=f'Risk {pr[0]:.3f}');ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_xlabel('Predicted probability');ax.legend();fig.tight_layout();_save(fig,out/'shap_waterfall');plt.close(fig)
    return {'patients':len(ids),'max_additivity_residual':float(abs(local.additivity_residual).max())}

def _save(fig,path):
    for suffix in ['png','pdf','svg']:fig.savefig(str(path)+'.'+suffix,dpi=600,bbox_inches='tight')
