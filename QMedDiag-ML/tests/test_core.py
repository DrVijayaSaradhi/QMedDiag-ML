import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from qmeddiag.datasets import synthetic,load_parkinsons,load_thyroid,load_mimic
from qmeddiag.config import settings
from qmeddiag.splitting import holdout,folds,aggregate,disjoint
from qmeddiag.preprocessing import ClinicalPreprocessor,FeatureScreen,SparseCompression
from qmeddiag.representation import qfe,Representation,prototype_indices
from qmeddiag.models import BASELINES
from qmeddiag.experiment import fit_bundle,run,KERNELS,ABLATIONS
from qmeddiag.reliability import Calibrator,mc_uncertainty
from qmeddiag.statistics import bootstrap,delong,holm
from qmeddiag.mimic import feature_names,render_sql

@pytest.fixture(scope='module')
def fixture_data():
    data=synthetic(n=60,d=12,recordings=2)
    cfg=settings('synthetic','smoke',epochs=2,r=8,k=4,sparse_iter=6,prototypes=12,estimators=8,depth=3,token_width=16,blocks=1,mc_passes=3)
    return data,cfg,holdout(data.y,data.groups)

def test_split(fixture_data):
    data,cfg,(tr,va,te)=fixture_data;disjoint(data.groups,tr,va,te)
    seen=[]
    for a,b in folds(data.y,data.groups,3,42):disjoint(data.groups,a,b);seen.extend(b)
    assert sorted(seen)==list(range(len(data.y)))

def test_train_only_preprocessor():
    X=pd.DataFrame({'x':[1.,2.,3.,np.nan],'b':[0,1,0,1],'cat':['a','b',None,'a']})
    pre=ClinicalPreprocessor().fit(X);med=pre.medians_.copy();z=pre.transform(pd.DataFrame({'x':[999.],'b':[1],'cat':['c']}));assert np.isfinite(z).all();np.testing.assert_array_equal(med,pre.medians_)
    assert any(n.startswith('observed__') for n in pre.names_)

def test_qfe_kernel_identity():
    z=np.random.default_rng(1).normal(size=(9,5));phi=qfe(z,.75);np.testing.assert_allclose(np.linalg.norm(phi,axis=1),1,atol=1e-6)
    expected=np.cos(.75*(z[:,None,:]-z[None,:,:])).mean(-1);np.testing.assert_allclose(phi@phi.T,expected,atol=1e-6);assert np.linalg.eigvalsh(phi@phi.T).min()>-1e-6

def test_prototypes():
    x=np.random.default_rng(1).normal(size=(50,5));y=np.r_[np.zeros(43,int),np.ones(7,int)];ix=prototype_indices(x,y,12,42);assert len(np.unique(ix))==12 and set(y[ix])=={0,1}

@pytest.mark.parametrize('variant',['qmed',*BASELINES,*['kernel_'+x for x in KERNELS],*ABLATIONS])
def test_fit_variant(variant,fixture_data):
    data,c,(tr,va,te)=fixture_data;cfg={**c,**ABLATIONS.get(variant,{})};model=fit_bundle(data.X,data.y,data.groups,tr,cfg,variant,42,'cpu',va)
    p=model.predictor.logits(model.rep.transform(data.X.iloc[te]));assert p.shape==(len(te),) and np.isfinite(p).all()
    if variant=='qmed':
        u=mc_uncertainty(model.predictor,model.rep.transform(data.X.iloc[te]),data.y[te],data.groups[te],3);assert (u['uncertainty']>=0).all()

def test_calibration_and_stats():
    y=np.array([0,0,1,1,0,1]);g=np.arange(len(y)).astype(str);l=np.array([-3,-1,.1,2,1,4.]);c=Calibrator().fit(l,y,g);assert c.temperature>0
    _,yy,p=c.grouped(l,y,g);assert np.all((p>=0)&(p<=1))
    assert delong(y,p,p)==1.;assert bootstrap(y,p,p,B=20)['estimate']==0.;np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])

def test_loaders(tmp_path):
    df=pd.DataFrame({'id':np.repeat([10,20],3),'gender':[0,0,0,1,1,1],'f':np.arange(6),'class':[0,0,0,1,1,1]});p=tmp_path/'pd.csv';p.write_text('group,group,group,group\n'+df.to_csv(index=False));d=load_parkinsons(p);assert d.X.shape==(6,2) and len(np.unique(d.groups))==2
    p=tmp_path/'thyroid.csv';pd.DataFrame({'Age':[30,50],'Response':['Excellent','Poor'],'Recurred':['No','Yes']}).to_csv(p,index=False);assert list(load_thyroid(p,'pretreatment').X)==['Age']
    p=tmp_path/'mimic.csv';pd.DataFrame({'subject_id':[1,2],'label':[0,1],**{k:[0,1] for k in feature_names()}}).to_csv(p,index=False);assert load_mimic(p).X.shape[1]==405
    a,b=render_sql();assert len(feature_names())==405 and 'storetime<=e.landmark' in a and 'prior.dischtime<=e.admittime' in b

def test_end_to_end(tmp_path,fixture_data):
    data,c,_=fixture_data;c.update(outer=2,inner=2,bootstrap=15,epochs=1)
    out=run(data,c,tmp_path/'experiment',['qmed','logistic','no_calibration','no_uncertainty'],device='cpu',do_robust=True,save_models=True)
    p=pd.read_csv(out/'predictions.csv');assert len(p)==len(np.unique(data.groups))*4;assert not p.duplicated(['variant','repeat','patient']).any()
    a=p[p.variant=='qmed'].sort_values('patient');b=p[p.variant=='no_uncertainty'].sort_values('patient');np.testing.assert_allclose(a.p,b.p)
    import joblib
    model=joblib.load(out/'models'/'qmed_r0_f0.joblib');assert np.isfinite(model.predictor.logits(model.rep.transform(data.X.iloc[:3]))).all()
    from qmeddiag.report import report
    assert report(out,bootstrap_count=15,dpi=60).exists()
