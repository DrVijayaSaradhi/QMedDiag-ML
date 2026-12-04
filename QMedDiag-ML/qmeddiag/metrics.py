import numpy as np
from scipy.special import logit
from scipy.optimize import minimize
from sklearn.metrics import (roc_auc_score,average_precision_score,precision_recall_curve,auc,
    accuracy_score,balanced_accuracy_score,f1_score,precision_score,recall_score,confusion_matrix,brier_score_loss,log_loss)

def reliability_bins(y,p,n_bins=15,equal_mass=True):
    y=np.asarray(y);p=np.asarray(p)
    if equal_mass: bins=np.array_split(np.argsort(p,kind='stable'),min(n_bins,len(p)))
    else:bins=[np.flatnonzero(np.minimum((p*n_bins).astype(int),n_bins-1)==i) for i in range(n_bins)]
    return [{'n':len(i),'mean_probability':float(p[i].mean()),'observed_rate':float(y[i].mean())} for i in bins if len(i)]

def calibration_slope(y,p):
    x=logit(np.clip(p,1e-6,1-1e-6));y=np.asarray(y)
    if x.std()<1e-10 or len(np.unique(y))<2:return float('nan'),float('nan')
    def loss(b):
        z=b[0]+b[1]*x;return float(np.mean(np.logaddexp(0,z)-y*z))
    res=minimize(loss,[0.,1.],method='BFGS')
    return float(res.x[0]),float(res.x[1])

def evaluate(y,p,threshold=.5,n_bins=15,uncertainty=None,predicted=None):
    y=np.asarray(y,int);p=np.clip(np.asarray(p,float),0,1);pred=np.asarray(p>=threshold if predicted is None else predicted,int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();div=lambda a,b:float(a/b) if b else float('nan')
    bins=reliability_bins(y,p,n_bins);errors=np.array([abs(b['observed_rate']-b['mean_probability']) for b in bins]);ns=np.array([b['n'] for b in bins])
    intercept,slope=calibration_slope(y,p)
    has_both=len(np.unique(y))==2
    pr,rc,_=precision_recall_curve(y,p) if has_both else (None,None,None)
    m=dict(n=len(y),prevalence=float(y.mean()),auroc=float(roc_auc_score(y,p)) if has_both else np.nan,
           auprc=float(average_precision_score(y,p)) if has_both else np.nan,pr_auc=float(auc(rc,pr)) if has_both else np.nan,
           accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)),
           macro_f1=float(f1_score(y,pred,average='macro',labels=[0,1],zero_division=0)),
           precision=div(tp,tp+fp),sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),npv=div(tn,tn+fn),
           brier=float(brier_score_loss(y,p)),ece=float(np.sum(ns*errors)/len(y)),mce=float(errors.max()),
           nll=float(log_loss(y,p,labels=[0,1])),calibration_intercept=intercept,calibration_slope=slope,
           tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    bins10=reliability_bins(y,p,10,False);m['ece_equal_width_10']=sum(b['n']*abs(b['observed_rate']-b['mean_probability']) for b in bins10)/len(y)
    if uncertainty is not None and np.isfinite(uncertainty).all():
        order=np.argsort(uncertainty,kind='stable');errs=(pred[order]!=y[order]).astype(float);m['aurc']=float(np.mean(np.cumsum(errs)/np.arange(1,len(y)+1)))
    return m

def risk_coverage(y,p,u,threshold=.5,predicted=None):
    order=np.argsort(u,kind='stable');pred=np.asarray(p>=threshold if predicted is None else predicted);err=(pred[order]!=np.asarray(y)[order]).astype(float)
    return np.arange(1,len(y)+1)/len(y),np.cumsum(err)/np.arange(1,len(y)+1)

def decision_curve(y,p,thresholds=None):
    y=np.asarray(y);p=np.asarray(p);ts=np.linspace(.01,.9,90) if thresholds is None else thresholds
    return [(float(t),float(((p>=t)&(y==1)).mean()-((p>=t)&(y==0)).mean()*t/(1-t)),float(y.mean()-(1-y.mean())*t/(1-t))) for t in ts]
