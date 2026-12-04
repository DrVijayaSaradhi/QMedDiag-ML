import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score,log_loss
from .splitting import aggregate

EPS=1e-7

def entropy(p):
    p=np.clip(p,EPS,1-EPS);return -p*np.log(p)-(1-p)*np.log(1-p)

class Calibrator:
    """Temperature scaling fitted at patient level, before averaging recording risks.
    Isotonic is an optional patient-level mapping of mean raw risk.
    """
    def __init__(self,method='temperature'):self.method=method;self.temperature=1.;self.isotonic=None
    def fit(self,logits,y,g):
        logits=np.asarray(logits,float)
        if self.method=='temperature':
            def objective(t):
                _,gy,p=aggregate(y,g,expit(logits/np.exp(t[0])))
                return log_loss(gy,np.clip(p,EPS,1-EPS),labels=[0,1])
            result=minimize(objective,[0.],method='L-BFGS-B',bounds=[(-4.6,4.6)])
            if not np.isfinite(result.fun):raise RuntimeError('Temperature optimization failed')
            self.temperature=float(np.exp(result.x[0]));self.fit_success=bool(result.success)
        elif self.method=='isotonic':
            _,gy,p=aggregate(y,g,expit(logits));self.isotonic=IsotonicRegression(out_of_bounds='clip').fit(p,gy)
        elif self.method!='none':raise ValueError(self.method)
        return self
    def records(self,logits):
        if self.method=='isotonic':raise ValueError('Isotonic calibration is patient-level; use grouped()')
        return expit(np.asarray(logits)/self.temperature)
    def grouped(self,logits,y,g):
        if self.method=='isotonic':
            ids,gy,p=aggregate(y,g,expit(logits));return ids,gy,self.isotonic.predict(p)
        return aggregate(y,g,self.records(logits))

def threshold_for(y,p,mode='macro_f1'):
    if mode=='fixed':return .5
    if mode!='macro_f1':raise ValueError(mode)
    candidates=np.unique(np.r_[.5,np.quantile(p,np.linspace(0,1,201)),0.,1.])
    scores=np.array([f1_score(y,p>=t,average='macro',zero_division=0) for t in candidates])
    best=np.flatnonzero(scores==scores.max());return float(candidates[best[np.argmin(abs(candidates[best]-.5))]])

def mc_uncertainty(model,z,y,g,passes=30):
    raw=np.stack([expit(model.logits(z,stochastic=True)) for _ in range(passes)],axis=1)
    ids,gy,p=aggregate(y,g,raw);mean=p.mean(1);var=p.var(1);h=entropy(mean);expected=entropy(p).mean(1)
    return {'mc_mean':mean,'uncertainty':var,'entropy':h,'expected_entropy':expected,'mutual_information':np.maximum(0,h-expected)}
