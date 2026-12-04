import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.decomposition import SparsePCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OneHotEncoder
from scipy.linalg import solve

class ClinicalPreprocessor(BaseEstimator,TransformerMixin):
    """All statistics learned on training only. Binary indicators never robust-scaled."""
    def __init__(self,missing_masks=True,epsilon=1e-8):
        self.missing_masks=missing_masks; self.epsilon=epsilon
    def fit(self,X,y=None):
        X=X.copy(); self.columns_=[c for c in X if self.missing_masks or not c.startswith("missing__")]; X=X[self.columns_]
        self.numeric_=[c for c in X if pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_=[c for c in X if c not in self.numeric_]
        raw=self._numeric(X)
        self.binary_=np.array([c.startswith('missing__') or set(raw[c].dropna().unique()).issubset({0,1}) for c in self.numeric_],dtype=bool)
        self.medians_=raw.median().fillna(0).to_numpy(float)
        iqr=(raw.quantile(.75)-raw.quantile(.25)).fillna(0).to_numpy(float)
        # A zero IQR for nonconstant continuous variables is possible; fallback to MAD/std.
        std=raw.std(ddof=0).fillna(0).to_numpy(float)
        self.scales_=np.where(iqr>self.epsilon,iqr+self.epsilon,np.where(std>self.epsilon,std,1.))
        self.scales_[self.binary_]=1.
        self.cat_modes_={}
        for c in self.categorical_:
            mode=X[c].dropna().astype(str).mode(); self.cat_modes_[c]=mode.iloc[0] if len(mode) else '__missing__'
        self.encoder_=None
        if self.categorical_:
            self.encoder_=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32)
            self.encoder_.fit(self._cats(X))
        self.names_=self.numeric_.copy(); self.discrete_=list(self.binary_); self.origins_=self.numeric_.copy()
        if self.encoder_:
            self.names_+=list(self.encoder_.get_feature_names_out(self.categorical_)); self.discrete_ += [True]*sum(map(len,self.encoder_.categories_))
            self.origins_ += [c for c,v in zip(self.categorical_,self.encoder_.categories_) for _ in v]
        # Keep masks for variables with missingness in the fit partition. MIMIC
        # supplies variable-level masks; avoid duplicating those.
        self.mask_cols_=[c for c in self.columns_ if X[c].replace([np.inf,-np.inf],np.nan).isna().any() and not c.startswith('missing__') and not any(c.startswith(m.removeprefix('missing__')+'__') for m in self.columns_ if m.startswith('missing__'))] if self.missing_masks else []
        self.names_ += ['observed__'+c for c in self.mask_cols_]; self.discrete_ += [True]*len(self.mask_cols_); self.origins_+=self.mask_cols_
        self.discrete_=np.asarray(self.discrete_,bool)
        return self
    def _numeric(self,X):
        return X[self.numeric_].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    def _cats(self,X):
        return pd.DataFrame({c:X[c].map(lambda v:str(v) if pd.notna(v) else self.cat_modes_[c]) for c in self.categorical_},index=X.index)
    def transform(self,X):
        X=X[self.columns_]; raw=self._numeric(X); a=raw.to_numpy(float)
        filled=np.where(np.isfinite(a),a,self.medians_)
        scaled=(filled-self.medians_)/self.scales_; scaled[:,self.binary_]=filled[:,self.binary_]
        parts=[scaled]
        if self.encoder_ is not None: parts.append(self.encoder_.transform(self._cats(X)))
        if self.mask_cols_:
            mask=X[self.mask_cols_].replace([np.inf,-np.inf],np.nan).notna().to_numpy(float)
            parts.append(mask)
        return np.nan_to_num(np.concatenate(parts,axis=1),nan=0.,posinf=0.,neginf=0.).astype(np.float32)
    def get_feature_names_out(self): return np.array(self.names_)

class FeatureScreen(BaseEstimator,TransformerMixin):
    def __init__(self,variance=.01,correlation=.90,r=180,neighbors=3,seed=42):
        self.variance=variance;self.correlation=correlation;self.r=r;self.neighbors=neighbors;self.seed=seed
    def fit(self,X,y,discrete=None,names=None):
        X=np.asarray(X); discrete=np.zeros(X.shape[1],bool) if discrete is None else np.asarray(discrete,bool)
        names=np.array([str(i) for i in range(X.shape[1])] if names is None else names)
        var=X.var(0); keep=var>=self.variance
        mask=np.array([n.startswith(('missing__','observed__')) for n in names]); mean=X.mean(0)
        keep[mask]=(mean[mask]>=.01)&(mean[mask]<=.99)
        self.variance_indices_=np.flatnonzero(keep)
        if not len(self.variance_indices_): raise ValueError('All predictors removed by variance screening')
        A=X[:,self.variance_indices_]; D=discrete[self.variance_indices_]
        mi=mutual_info_classif(A,y,discrete_features=D,n_neighbors=self.neighbors,random_state=self.seed)
        ranked=np.argsort(-mi,kind='stable'); corr=np.abs(np.nan_to_num(np.corrcoef(A,rowvar=False),nan=0.))
        corr=np.atleast_2d(corr); chosen=[]
        for j in ranked:
            if not chosen or np.all(corr[j,chosen]<=self.correlation): chosen.append(j)
        self.correlation_indices_=self.variance_indices_[chosen]; self.indices_=self.correlation_indices_[:self.r]
        self.mi_=dict(zip(names[self.variance_indices_],mi.tolist()))
        self.counts_=[X.shape[1],len(self.variance_indices_),len(self.correlation_indices_),len(self.indices_)]
        return self
    def transform(self,X): return np.asarray(X)[:,self.indices_]

class SparseCompression(BaseEstimator,TransformerMixin):
    def __init__(self,k=24,alpha=1.,max_iter=1000,tol=1e-8,ridge=.01,seed=42):
        self.k=k;self.alpha=alpha;self.max_iter=max_iter;self.tol=tol;self.ridge=ridge;self.seed=seed
    def fit(self,X,y=None):
        X=np.asarray(X,dtype=np.float64); self.k_=min(self.k,X.shape[1],X.shape[0]-1)
        if self.k_<1: raise ValueError('Not enough rows/features for Sparse PCA')
        self.model_=SparsePCA(n_components=self.k_,alpha=self.alpha,ridge_alpha=self.ridge,max_iter=self.max_iter,tol=self.tol,method='cd',random_state=self.seed,n_jobs=1)
        self.model_.fit(X); self.mean_=self.model_.mean_; self.W_=self.model_.components_.T
        self.project_=solve(self.W_.T@self.W_+self.ridge*np.eye(self.k_),self.W_.T,assume_a='pos').T
        return self
    def transform(self,X): return ((np.asarray(X)-self.mean_)@self.project_).astype(np.float32)
