from dataclasses import dataclass
from pathlib import Path
import json,time,traceback, warnings, threading
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch,joblib
from .representation import Representation
from .models import BASELINES,NEURAL,TorchPredictor,ClassicalPredictor,seed_all,device_for
from .splitting import holdout,folds,aggregate,disjoint,unique_labels,rows
from .reliability import Calibrator,threshold_for,mc_uncertainty
from .metrics import evaluate
from .robustness import robustness

KERNELS=['linear','polynomial','rbf','rff','cosine','trig']
ABLATIONS={'no_missingness':{'missing_masks':False},'no_screening':{'screening':False},'no_compression':{'compression':False},
 'no_encoding':{'kernel':'linear'},'no_normalization':{'normalize':False},'no_kernel':{'kernel':'direct'},'no_class_weight':{'class_weight':False},'no_calibration':{'calibration':'none'},'no_uncertainty':{}}
class RSSMonitor:
    def __init__(self):
        import psutil
        self.proc=psutil.Process();self.peak=self.proc.memory_info().rss;self.event=threading.Event()
        self.thread=threading.Thread(target=self._poll,daemon=True);self.thread.start()
    def _poll(self):
        while not self.event.wait(.05):
            self.peak=max(self.peak,self.proc.memory_info().rss)
    def stop(self):
        self.peak=max(self.peak,self.proc.memory_info().rss);self.event.set();self.thread.join();return self.peak/2**20

ALL_VARIANTS=['qmed',*BASELINES,*['kernel_'+x for x in KERNELS],*ABLATIONS]

def _mode(variant,c):
    if variant in BASELINES:return 'baseline',variant
    return (variant.removeprefix('kernel_') if variant.startswith('kernel_') else c['kernel']),'qmed'

@dataclass
class Bundle:
    rep:object
    predictor:object
    calibrator:object=None
    threshold:float=.5
    risk_limits:tuple=(.33,.67)
    uncertainty_limit:float=float('inf')
    def predict(self,X,y,g):return self.calibrator.grouped(self.predictor.logits(self.rep.transform(X)),y,g)
    def cpu(self):self.predictor.cpu();return self

def fit_bundle(X,y,g,tr,c,variant,seed,device,va=None,epochs=None):
    mode,kind=_mode(variant,c);seed_all(seed,c['threads']);rep=Representation(c,mode)
    z=rep.fit_transform(X.iloc[tr],y[tr]);validation=None
    if va is not None:validation=(rep.transform(X.iloc[va]),y[va],g[va])
    cat_groups=[]
    if kind=='tabtransformer':
        ix=rep.screen.indices_ if rep.screen is not None else np.arange(len(rep.pre.names_));orig=np.asarray(rep.pre.origins_)[ix];names=np.asarray(rep.pre.names_)[ix]
        for cat in rep.pre.categorical_:
            inds=np.flatnonzero((orig==cat)&~np.char.startswith(names.astype(str),'observed__')).tolist()
            if inds:cat_groups.append(inds)
    model=TorchPredictor(kind,c,seed,device,cat_groups) if kind in NEURAL else ClassicalPredictor(kind,c,seed)
    model.fit(z,y[tr],validation,epochs);return Bundle(rep,model)

def _raw(bundle,X,ix):return bundle.predictor.logits(bundle.rep.transform(X.iloc[ix]))

def suggest(trial,c,variant):
    p={};mode,kind=_mode(variant,c)
    if variant=='qmed':
        p.update(variance=trial.suggest_categorical('variance',[.001,.005,.01,.02]),correlation=trial.suggest_categorical('correlation',[.85,.90,.95]),
                 r=trial.suggest_categorical('r',sorted(set([c['r'],40,80,120,150,180,240]))),
                 k=trial.suggest_categorical('k',sorted(set([c['k'],16,24,32,64,128]))),sparse_alpha=trial.suggest_categorical('sparse_alpha',[.1,.5,1.,2.]),
                 alpha=trial.suggest_categorical('alpha',[.25,.5,.75,1.,1.25]))
        # Respect nominal compression: choices clipped at runtime when screening leaves fewer features.
        p['k']=min(p['k'],p['r']-1)
    if mode in ('polynomial','rbf','rff'):p['gamma']=trial.suggest_float('gamma',1e-3,10.,log=True)
    if kind in NEURAL:
        p.update(lr=trial.suggest_float('lr',1e-4,1e-2,log=True),weight_decay=trial.suggest_float('weight_decay',1e-6,1e-3,log=True),dropout=trial.suggest_float('dropout',.1,.5))
        if kind=='qmed':p['width']=[128,64] # manuscript final head, same for matched variants
        elif kind=='mlp':p['width']=[int(x) for x in trial.suggest_categorical('mlp_width',['64','128,64','256,128','128,128,64']).split(',')]
        else:p.update(token_width=trial.suggest_categorical('token_width',[64,128,192,256]),blocks=trial.suggest_int('blocks',1,4))
    elif kind in ('logistic','svm'):
        p['C']=trial.suggest_float('C',1e-2,1e3,log=True)
        if kind=='svm':p['svm_gamma']=trial.suggest_float('svm_gamma',1e-4,10.,log=True)
    else:
        p.update(estimators=trial.suggest_int('estimators',200,1000 if kind=='rf' else 2000,step=100),depth=trial.suggest_int('depth',4 if kind=='rf' else 3,20 if kind=='rf' else 10),leaf=trial.suggest_int('leaf',1,20))
        if kind!='rf':p.update(boost_lr=trial.suggest_float('boost_lr',.01,.3,log=True),subsample=trial.suggest_float('subsample',.6,1.))
    return p

def tune(X,y,g,inner,c,variant,seed,device):
    if not c['trials']:return c.copy(),[]
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=c['fixed_seed']))
    def objective(trial):
        changes=suggest(trial,c,variant);cfg={**c,**changes};scores=[]
        trial.set_user_attr('effective_parameters',changes)
        for tr,va in inner:
            fit=fit_bundle(X,y,g,tr,cfg,variant,seed,device,va)
            _,gy,p=aggregate(y[va],g[va],expit(_raw(fit,X,va)));scores.append(average_precision_score(gy,p));del fit
        return float(np.mean(scores))
    study.optimize(objective,n_trials=c['trials'],gc_after_trial=True)
    best={**c,**study.best_trial.user_attrs['effective_parameters']}
    return best,[{'trial':t.number,'value':t.value,'params':t.user_attrs.get('effective_parameters',{}),'state':str(t.state)} for t in study.trials]

def _calibrate(bundle,logits,y,g,c,valid_uncertainty=None):
    bundle.calibrator=Calibrator(c['calibration']).fit(logits,y,g);_,gy,p=bundle.calibrator.grouped(logits,y,g)
    bundle.threshold=threshold_for(gy,p,c['threshold']);bundle.risk_limits=tuple(np.quantile(p,c['risk_quantiles']))
    if valid_uncertainty is not None:bundle.uncertainty_limit=float(np.quantile(valid_uncertainty,.90))
    return bundle

def fit_nested(X,y,g,outer_train,inner,c,variant,seed,device):
    # Inner held-out predictions for calibration, with all transforms refitted in each fold.
    logits=np.full(len(y),np.nan);epochs=[];u=[]
    for tr,va in inner:
        model=fit_bundle(X,y,g,tr,c,variant,seed,device,va)
        logits[va]=_raw(model,X,va)
        if model.predictor.best_epoch:epochs.append(model.predictor.best_epoch)
        if _mode(variant,c)[1]=='qmed' and variant!='no_uncertainty':
            z=model.rep.transform(X.iloc[va]);u.extend(mc_uncertainty(model.predictor,z,y[va],g[va],c['mc_passes'])['uncertainty'])
        del model
    if not np.isfinite(logits[outer_train]).all():raise RuntimeError('Incomplete inner OOF predictions')
    final=fit_bundle(X,y,g,outer_train,c,variant,seed,device,epochs=max(1,int(np.median(epochs))) if epochs else None)
    return _calibrate(final,logits[outer_train],y[outer_train],g[outer_train],c,u if len(u) else None)

def fit_fixed(X,y,g,tr,va,c,variant,seed,device):
    model=fit_bundle(X,y,g,tr,c,variant,seed,device,va);u=None
    if _mode(variant,c)[1]=='qmed' and variant!='no_uncertainty':u=mc_uncertainty(model.predictor,model.rep.transform(X.iloc[va]),y[va],g[va],c['mc_passes'])['uncertainty']
    return _calibrate(model,_raw(model,X,va),y[va],g[va],c,u)

def _splits(data,c):
    y,g=data.y,data.groups
    if data.name=='mimic':
        tr,va,te=holdout(y,g,c['split_seed'])
        for i,seed in enumerate(c['seeds']):yield i,0,seed,tr,te,[(tr,va)],va
    else:
        for repeat in range(c['repeats']):
            seed=c['seeds'][repeat%len(c['seeds'])]
            for f,(tr,te) in enumerate(folds(y,g,c['outer'],c['split_seed']+repeat)):
                inner=[(tr[a],tr[b]) for a,b in folds(y[tr],g[tr],c['inner'],c['split_seed']+1000+repeat*100+f)]
                yield repeat,f,seed,tr,te,inner,None

def _write_rows(path,items):
    if items:pd.DataFrame(items).to_csv(path,index=False)

def _append(path,items):
    if items:
        # Different metric fields across variants: align columns before rewriting.
        df=pd.DataFrame(items)
        if Path(path).exists():
            header=list(pd.read_csv(path,nrows=0).columns)
            if set(df.columns).issubset(header):
                df.reindex(columns=header).to_csv(path,mode='a',header=False,index=False);return
            df=pd.concat([pd.read_csv(path,dtype={'patient':str}),df],ignore_index=True)
        df.to_csv(path,index=False)

def _projection(bundle,X,y,tr,te,out,meta):
    rng=np.random.default_rng(42);sample=rng.choice(te,min(1000,len(te)),replace=False);rep=bundle.rep
    transforms=[('Preprocessed',rep.pre.transform),('Sparse PCA',rep.reduced),('Overlap kernel',rep.transform)]
    values=[]
    for name,func in transforms:
        a=func(X.iloc[tr]);b=func(X.iloc[sample]);dim=min(2,a.shape[0],a.shape[1]);coords=PCA(n_components=dim,random_state=42).fit(a).transform(b)
        if dim==1:coords=np.column_stack([coords[:,0],np.zeros(len(coords))])
        values.extend(dict(**meta,space=name,x=float(x),y_coord=float(z),label=int(yy)) for (x,z),yy in zip(coords,y[sample]))
    _append(out/'projection.csv',values)

def run(data,c,output,variants=None,device='auto',do_robust=False,do_explain=False,save_models=False,learning_curve=False,explain_all=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise FileExistsError(f'Run directory {out} already exists; choose a new output directory')
    variants=list(dict.fromkeys(variants or ['qmed']))
    if any(v not in ALL_VARIANTS for v in variants):raise ValueError(f'Unknown variant(s): {set(variants)-set(ALL_VARIANTS)}')
    if ('qmed' not in variants) and any(v in ABLATIONS or v.startswith('kernel_') for v in variants):variants.insert(0,'qmed')
    if 'qmed' in variants:variants.remove('qmed');variants.insert(0,'qmed')
    X,y,g=data.X,data.y,data.groups;device=device_for(device)
    if device=='cuda':torch.cuda.empty_cache()
    manifest={'dataset':data.audit(),'config':c,'variants':variants,'device':device,'status':'running','synthetic':data.name=='synthetic',
              'notes':'All metrics computed from model outputs. Clinical data and local outputs must not be redistributed.'}
    import platform,importlib.metadata
    manifest['python']=platform.python_version();manifest['software']={name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','scikit-learn','torch','optuna']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str));(out/'models').mkdir(exist_ok=True)
    try:
        with threadpool_limits(limits=c['threads']):
            for repeat,fold,seed,tr,te,inner,va in _splits(data,c):
                disjoint(g,tr,te);meta=dict(dataset=data.name,repeat=repeat,fold=fold,seed=seed)
                split_rows=[]
                for part,ix in [('train',tr),('test',te)]+([('validation',va)] if va is not None else []):
                    for group in np.unique(g[ix]):split_rows.append(dict(**meta,patient=group,partition=part))
                _append(out/'splits.csv',split_rows)
                # Record inner fold membership for reproducibility and leakage audits.
                _append(out/'inner_splits.csv',[dict(**meta,inner=j,patient=group,partition=part) for j,(a,b) in enumerate(inner) for part,ix in [('train',a),('validation',b)] for group in np.unique(g[ix])])
                selected=c.copy();reference=None
                for variant in variants:
                    meta_v={**meta,'variant':variant};start=time.perf_counter();monitor=RSSMonitor();
                    if device=='cuda':torch.cuda.reset_peak_memory_stats()
                    if variant in ABLATIONS:
                        cfg={**selected,**ABLATIONS[variant]};trials=[]
                    else:
                        base=selected if variant.startswith('kernel_') else c
                        cfg,trials=tune(X,y,g,inner,base,variant,seed,device)
                    tuning_seconds=time.perf_counter()-start
                    if variant=='qmed':selected=cfg.copy()
                    if trials:_append(out/'tuning.csv',[{**meta_v,**t,'params':json.dumps(t['params'])} for t in trials])
                    _append(out/'effective_configs.csv',[{**meta_v,'parameters':json.dumps(cfg)}])
                    if variant in ('no_calibration','no_uncertainty') and reference is not None:
                        # Exact same trained model, point probabilities or uncertainty output toggled.
                        # Use independently calibrated validation threshold for the raw ablation.
                        import copy
                        bundle=copy.copy(reference)
                        if variant=='no_calibration':
                            # Recompute raw validation/OOF scores without using any test labels.
                            if va is not None:bundle=_calibrate(bundle,_raw(bundle,X,va),y[va],g[va],cfg)
                            else:
                                raw=np.full(len(y),np.nan)
                                for a,b in inner:
                                    m=fit_bundle(X,y,g,a,cfg,variant,seed,device,b);raw[b]=_raw(m,X,b);del m
                                bundle=_calibrate(bundle,raw[tr],y[tr],g[tr],cfg)
                    else:bundle=fit_fixed(X,y,g,tr,va,cfg,variant,seed,device) if va is not None else fit_nested(X,y,g,tr,inner,cfg,variant,seed,device)
                    train_seconds=time.perf_counter()-start
                    t0=time.perf_counter();z=bundle.rep.transform(X.iloc[te]);raw=bundle.predictor.logits(z);ids,gy,p=bundle.calibrator.grouped(raw,y[te],g[te]);_,_,raw_p=aggregate(y[te],g[te],expit(raw));infer=time.perf_counter()-t0
                    u={};mc_time=0.
                    if _mode(variant,cfg)[1]=='qmed' and variant!='no_uncertainty':
                        t0=time.perf_counter();u=mc_uncertainty(bundle.predictor,z,y[te],g[te],cfg['mc_passes']);mc_time=time.perf_counter()-t0
                    pred=(p>=bundle.threshold).astype(int);risk=np.where(p<bundle.risk_limits[0],'low',np.where(p<bundle.risk_limits[1],'medium','high'))
                    df=pd.DataFrame({**meta_v,'patient':ids,'y':gy,'p':p,'raw_p':raw_p,'pred':pred,'threshold':bundle.threshold,'risk_category':risk,'temperature':bundle.calibrator.temperature,**u})
                    if u:df['review_flag']=u['uncertainty']>bundle.uncertainty_limit
                    _append(out/'predictions.csv',df.to_dict('records'))
                    m=evaluate(gy,p,bundle.threshold,cfg['ece_bins'],u.get('uncertainty'));m.update({**meta_v,'temperature':bundle.calibrator.temperature,'train_seconds_including_tuning':train_seconds,'tuning_seconds':tuning_seconds,'train_seconds_excluding_tuning':train_seconds-tuning_seconds,'peak_process_rss_mib':monitor.stop(),
                         'inference_ms_per_1000_records':infer*1e6/len(te),'mc_inference_ms_per_1000_records':mc_time*1e6/len(te),'peak_cuda_mib':torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan,
                         'threshold':bundle.threshold,'risk_lower':float(bundle.risk_limits[0]),'risk_upper':float(bundle.risk_limits[1]),'uncertainty_limit':bundle.uncertainty_limit})
                    _append(out/'fold_metrics.csv',[m]);_append(out/'dimensions.csv',[{**meta_v,'raw':X.shape[1],'stages':json.dumps(bundle.rep.counts_),'classifier_input':bundle.rep.dimension_}])
                    if bundle.predictor.history:_append(out/'history.csv',[{**meta_v,**h} for h in bundle.predictor.history])
                    if variant=='qmed':
                        reference=bundle
                        if do_robust:_append(out/'robustness.csv',[{**meta_v,**r} for r in robustness(bundle,X.iloc[tr],X.iloc[te],y[te],g[te],cfg,seed)])
                        if repeat==0 and fold==0:
                            _projection(bundle,X,y,tr,te,out,meta_v)
                        if explain_all or (do_explain and repeat==0 and fold==0):
                            from .explain import explain
                            expout=out/'explanations'/f'r{repeat}_f{fold}'
                            detail=explain(bundle,X.iloc[tr],X.iloc[te],y[te],g[te],expout,cfg,seed)
                            (expout/'audit.json').write_text(json.dumps(detail,indent=2))
                        if learning_curve:
                            gtr,gytr=unique_labels(y[tr],g[tr])
                            for frac in [.2,.4,.6,.8,1.]:
                                if frac==1.:fm=m
                                else:
                                    gs,_=train_test_split(gtr,train_size=frac,stratify=gytr,random_state=seed);small=tr[np.isin(g[tr],gs)]
                                    if va is not None:sub=fit_fixed(X,y,g,small,va,cfg,'qmed',seed,device)
                                    else:
                                        si=[(small[a],small[b]) for a,b in folds(y[small],g[small],c['inner'],seed)]
                                        sub=fit_nested(X,y,g,small,si,cfg,'qmed',seed,device)
                                    _,yy,pp=sub.predict(X.iloc[te],y[te],g[te]);fm=evaluate(yy,pp,sub.threshold,cfg['ece_bins']);del sub
                                _append(out/'learning_curve.csv',[{**meta_v,'fraction':frac,'auroc':fm['auroc'],'auprc':fm['auprc']}])
                    if save_models:
                        # CPU copy; retain original CUDA reference for following ablations.
                        import copy
                        joblib.dump(copy.deepcopy(bundle).cpu(),out/'models'/f'{variant}_r{repeat}_f{fold}.joblib',compress=3)
                    print(f'{data.name} r{repeat} f{fold} {variant}: AUROC={m["auroc"]:.3f} AP={m["auprc"]:.3f}',flush=True)
                del reference
        manifest['status']='complete'
    except BaseException as e:
        if 'monitor' in locals():monitor.stop()
        manifest['status']='failed';manifest['error']=str(e);(out/'error.log').write_text(traceback.format_exc());raise
    finally:(out/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    return out
