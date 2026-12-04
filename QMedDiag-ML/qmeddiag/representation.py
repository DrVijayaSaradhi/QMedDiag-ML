import numpy as np
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.kernel_approximation import RBFSampler
from .preprocessing import ClinicalPreprocessor,FeatureScreen,SparseCompression


def qfe(z,alpha=.75,normalize=True,epsilon=1e-8):
    z=np.asarray(z,dtype=np.float32); a=np.concatenate([np.sin(alpha*z),np.cos(alpha*z)],axis=1)
    return a/(np.linalg.norm(a,axis=1,keepdims=True)+epsilon) if normalize else a

def prototype_indices(a,y,count,seed):
    if count<=0 or count>=len(a): return np.arange(len(a))
    classes,ns=np.unique(y,return_counts=True)
    if count<len(classes): raise ValueError('Prototype count must cover each class')
    allocation=np.minimum(ns,np.maximum(1,np.floor(count*ns/len(y)).astype(int)))
    while allocation.sum()<count:
        j=np.argmax(np.where(allocation<ns,count*ns/len(y)-allocation,-np.inf)); allocation[j]+=1
    while allocation.sum()>count:
        j=np.argmax(np.where(allocation>1,allocation-count*ns/len(y),-np.inf)); allocation[j]-=1
    inds=[]
    for c,n in zip(classes,allocation):
        ix=np.flatnonzero(y==c); _,i=kmeans_plusplus(a[ix],n_clusters=int(n),random_state=seed); inds.extend(ix[i])
    return np.asarray(inds,dtype=int)

class Representation:
    def __init__(self,cfg,mode='qmed'):
        self.c=cfg.copy();self.mode=mode
    def fit(self,X,y):
        c=self.c;self.pre=ClinicalPreprocessor(c['missing_masks'],c['epsilon']).fit(X)
        a=self.pre.transform(X); self.screen=None; self.compress=None; self.counts_=[X.shape[1],a.shape[1]]
        if self.mode=='baseline' and not c['baseline_screened']:
            self.dimension_=a.shape[1];self.counts_ += [a.shape[1]];return self
        if c['screening']:
            self.screen=FeatureScreen(c['variance'],c['correlation'],c['r'],c['mi_neighbors'],c['fixed_seed']).fit(a,y,self.pre.discrete_,self.pre.names_)
            self.counts_+=self.screen.counts_[1:];a=self.screen.transform(a)
        if self.mode=='baseline': self.dimension_=a.shape[1];return self
        if c['compression']:
            self.compress=SparseCompression(c['k'],c['sparse_alpha'],c['sparse_iter'],c['sparse_tol'],c['ridge'],c['fixed_seed']).fit(a)
            a=self.compress.transform(a)
        self.k_=a.shape[1];self.counts_+=[self.k_]
        # Use the same QFE-selected support indices for all matched kernel variants.
        self.reference_indices_=prototype_indices(qfe(a,c['alpha'],True,c['epsilon']),np.asarray(y),c['prototypes'],c['fixed_seed'])
        self.rff=None
        if self.mode=='rff':
            self.rff=RBFSampler(gamma=c['gamma']/max(self.k_,1),n_components=2*self.k_,random_state=c['fixed_seed']).fit(a)
        if self.mode=='trig':
            # Two frequencies across a deterministic subset of components, with an
            # extra single-frequency pair for odd k; exactly 2k columns.
            self.trig_indices_=np.repeat(np.arange((self.k_+1)//2),2)[:self.k_]
            self.trig_freq_=np.resize(np.array([1.,2.]),self.k_)*c['alpha']
        self.centers_=self.encode(a[self.reference_indices_]); self.encoded_dimension_=self.centers_.shape[1]
        self.dimension_=self.encoded_dimension_ if self.mode=='direct' else len(self.centers_)
        self.counts_+=[self.encoded_dimension_,self.dimension_]
        return self
    def reduced(self,X):
        a=self.pre.transform(X)
        if self.screen is not None:a=self.screen.transform(a)
        if self.compress is not None:a=self.compress.transform(a)
        return a
    def encode(self,z):
        c=self.c
        if self.mode in ('qmed','direct'): return qfe(z,c['alpha'],c['normalize'],c['epsilon'])
        if self.mode=='rff': return self.rff.transform(z).astype(np.float32)
        if self.mode=='trig':
            a=z[:,self.trig_indices_]*self.trig_freq_;return (np.concatenate([np.sin(a),np.cos(a)],axis=1)/np.sqrt(self.k_)).astype(np.float32)
        if self.mode=='cosine':return z/(np.linalg.norm(z,axis=1,keepdims=True)+c['epsilon'])
        return z
    def transform(self,X):
        z=self.reduced(X)
        if self.mode=='baseline':return z
        a=self.encode(z)
        if self.mode=='direct':return a
        if self.mode=='rbf':return rbf_kernel(a,self.centers_,gamma=self.c['gamma']/max(self.k_,1)).astype(np.float32)
        dot=a@self.centers_.T
        if self.mode in ('linear','polynomial'):
            dot=dot/max(self.k_,1)
            if self.mode=='polynomial':dot=(self.c['gamma']*dot+1.)**2
        return np.asarray(dot,np.float32)
    def fit_transform(self,X,y):return self.fit(X,y).transform(X)
