"""Generate tables and figures from completed experiment outputs, never reference scores."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,confusion_matrix
from .metrics import evaluate,reliability_bins,risk_coverage,decision_curve
from .statistics import compare,patient_average

METRICS=['auroc','auprc','macro_f1','balanced_accuracy','accuracy','sensitivity','specificity','precision','npv','brier','ece','nll','calibration_slope','calibration_intercept','aurc']

def save(fig,root,name,dpi=600):
    fig.tight_layout()
    for s in ['png','pdf','svg']:fig.savefig(root/(name+'.'+s),dpi=dpi,bbox_inches='tight')
    plt.close(fig)

def report(run_dir,bootstrap_count=None,dpi=600):
    root=Path(run_dir);manifest=json.loads((root/'manifest.json').read_text());cfg=manifest['config'];out=root/'figures';out.mkdir(exist_ok=True);tables=root/'tables';tables.mkdir(exist_ok=True)
    if manifest.get('status')!='complete':raise ValueError('Run must finish before report generation')
    p=pd.read_csv(root/'predictions.csv',dtype={'patient':str});f=pd.read_csv(root/'fold_metrics.csv');b=bootstrap_count or cfg['bootstrap'];label=' [SYNTHETIC TEST ONLY]' if manifest['synthetic'] else ''
    repeated=[]
    for (ds,var,repeat),g in p.groupby(['dataset','variant','repeat']):
        if g.patient.duplicated().any():raise ValueError('Repeated patient in one outer repetition')
        u=g.uncertainty.to_numpy() if 'uncertainty' in g and g.uncertainty.notna().all() else None
        repeated.append(dict(dataset=ds,variant=var,repeat=repeat,**evaluate(g.y,g.p,n_bins=cfg['ece_bins'],uncertainty=u,predicted=g.pred)))
    rep=pd.DataFrame(repeated);rep.to_csv(tables/'repeat_metrics.csv',index=False)
    cols=[c for c in METRICS if c in rep];summary=rep.groupby(['dataset','variant'])[cols].agg(['mean','std']);summary.columns=['_'.join(x) for x in summary.columns];summary.reset_index().to_csv(tables/'summary_mean_sd.csv',index=False)
    ci,pairs=compare(p,B=b,seed=cfg['bootstrap_seed']);ci.to_csv(tables/'patient_bootstrap_ci.csv',index=False);pairs.to_csv(tables/'paired_significance.csv',index=False)
    av=patient_average(p);av.to_csv(tables/'patient_mean_predictions.csv',index=False)
    display=av.variant.unique();primary='qmed' if 'qmed' in display else display[0];q=av[av.variant==primary]
    fig,ax=plt.subplots(figsize=(5,4));ax.bar(['Negative','Positive'],[(q.y==0).sum(),(q.y==1).sum()]);ax.set_ylabel('Patients evaluated');ax.set_title('Evaluation class distribution'+label);save(fig,out,'01_class_distribution',dpi)
    d=pd.read_csv(root/'dimensions.csv');d=d[d.variant==primary]
    if len(d):
        vals=json.loads(d.stages.iloc[0]);fig,ax=plt.subplots(figsize=(7,4));ax.bar(range(len(vals)),vals);names=['Raw','Prepared','Variance','Correlation','MI','Sparse PCA','Encoded','Kernel'] if len(vals)==8 else [f'Stage {i+1}' for i in range(len(vals))];ax.set_xticks(range(len(vals)),names,rotation=30,ha='right');ax.set_ylabel('Feature dimension');ax.set_title('First evaluation fold'+label);save(fig,out,'02_dimensions',dpi)
    if (root/'projection.csv').exists():
        pr=pd.read_csv(root/'projection.csv');fig,axs=plt.subplots(1,3,figsize=(12,4))
        for ax,(name,grp) in zip(axs,pr.groupby('space',sort=False)):
            for cls in (0,1):
                t=grp[grp.label==cls];ax.scatter(t.x,t.y_coord,s=9,alpha=.65,label=str(cls))
            ax.set_title(name);ax.set_xlabel('PC 1');ax.set_ylabel('PC 2');ax.legend(title='Class')
        fig.suptitle('Held-out representation projections'+label);save(fig,out,'03_separability',dpi)
    if (root/'history.csv').exists():
        h=pd.read_csv(root/'history.csv');h=h[(h.variant==primary)&(h.repeat==0)&(h.fold==0)]
        if len(h):
            fig,ax=plt.subplots(figsize=(6,4));ax.plot(h.epoch,h.loss,label='Train loss')
            if 'val_loss' in h and h.val_loss.notna().any():ax.plot(h.epoch,h.val_loss,label='Validation NLL')
            ax.set_xlabel('Epoch');ax.set_ylabel('Loss');ax.set_title('Final-model training'+label);ax.legend();save(fig,out,'04_convergence',dpi)
    for kind in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(8,5))
        for var,g in av.groupby('variant'):
            if var.startswith(('kernel_','no_')):continue
            if kind=='roc':x,y,_=roc_curve(g.y,g.p)
            else:y,x,_=precision_recall_curve(g.y,g.p)
            ax.plot(x,y,label=var,linewidth=2 if var==primary else 1)
        if kind=='roc':ax.plot([0,1],[0,1],'k--',alpha=.5);ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate')
        else:ax.axhline(q.y.mean(),color='gray',linestyle='--');ax.set_xlabel('Recall');ax.set_ylabel('Precision')
        ax.set_title(('ROC' if kind=='roc' else 'Precision-recall')+label);ax.legend(fontsize=7,loc='best',ncol=2);save(fig,out,'05_roc' if kind=='roc' else '06_pr',dpi)
    def bars(variants,fields,name,title):
        z=rep[rep.variant.isin(variants)]
        if z.empty:return
        order=list(dict.fromkeys(z.variant));fig,ax=plt.subplots(figsize=(max(6,len(order)*.7),4.6));x=np.arange(len(order));w=.8/len(fields)
        for j,k in enumerate(fields):
            agg=z.groupby('variant')[k].agg(['mean','std']).reindex(order);ax.bar(x+(j-(len(fields)-1)/2)*w,agg['mean'],w,yerr=agg['std'].fillna(0),capsize=2,label=k)
        ax.set_xticks(x,order,rotation=35,ha='right');ax.set_ylabel('Metric value');ax.set_title(title+label);ax.legend();save(fig,out,name,dpi)
    bars([x for x in display if not x.startswith(('kernel_','no_'))],['auroc','auprc','macro_f1'],'07_comparison','Predictive comparison (mean ± SD)')
    fig,ax=plt.subplots(figsize=(4,4));cm=confusion_matrix(q.y,q.pred>=.5,labels=[0,1]);ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='True',title='Patient confusion matrix'+label);save(fig,out,'08_confusion',dpi)
    fig,ax=plt.subplots(figsize=(6,5));ax.plot([0,1],[0,1],'k--',label='Ideal')
    for var in [primary,'no_calibration']:
        a=av[av.variant==var]
        if len(a):bins=reliability_bins(a.y,a.p,cfg['ece_bins']);ax.plot([z['mean_probability'] for z in bins],[z['observed_rate'] for z in bins],'o-',label=var)
    if 'no_calibration' not in display:
        raw=p[p.variant==primary].groupby('patient',as_index=False).agg(y=('y','first'),raw_p=('raw_p','mean'));bins=reliability_bins(raw.y,raw.raw_p,cfg['ece_bins']);ax.plot([z['mean_probability'] for z in bins],[z['observed_rate'] for z in bins],'s-',label='raw')
    ax.set(xlabel='Mean probability',ylabel='Observed positive fraction',title='Reliability diagram'+label);ax.legend();save(fig,out,'09_calibration',dpi)
    if 'uncertainty' in p and p[p.variant==primary].uncertainty.notna().all():
        u=p[p.variant==primary].groupby('patient',as_index=False).agg(y=('y','first'),p=('p','mean'),pred=('pred','mean'),uncertainty=('uncertainty','mean'))
        fig,ax=plt.subplots(figsize=(6,4))
        for cls in (0,1):ax.hist(u[u.y==cls].uncertainty,bins=20,alpha=.55,label=f'Class {cls}')
        ax.set(xlabel='MC-dropout variance',ylabel='Patients',title='Predictive uncertainty'+label);ax.legend();save(fig,out,'10_uncertainty',dpi)
        coverage,risk=risk_coverage(u.y,u.p,u.uncertainty,predicted=u.pred>=.5);pd.DataFrame({'coverage':coverage,'risk':risk}).to_csv(tables/'risk_coverage.csv',index=False);fig,ax=plt.subplots(figsize=(6,4));ax.plot(coverage,risk);ax.set(xlabel='Coverage',ylabel='Misclassification risk',title='Uncertainty-based selective prediction'+label);save(fig,out,'11_risk_coverage',dpi)
    if any(x.startswith('kernel_') for x in display):bars([primary,*[x for x in display if x.startswith('kernel_')]],['auroc','auprc'],'12_kernel_comparison','Kernel comparison')
    if any(x.startswith('no_') for x in display):bars([primary,*[x for x in display if x.startswith('no_')]],['auroc','auprc','ece'],'13_ablation','Component ablation')
    if (root/'robustness.csv').exists():
        r=pd.read_csv(root/'robustness.csv')
        for kind,num in [('noise','14'),('mask','15'),('prevalence','16')]:
            a=r[r.kind==kind].copy();a['level']=pd.to_numeric(a.level);agg=a.groupby('level')[['auroc','auprc','ece']].agg(['mean','std']);fig,ax=plt.subplots(figsize=(6,4))
            for k in ['auroc','auprc','ece']:ax.errorbar(agg.index,agg[k]['mean'],yerr=agg[k]['std'].fillna(0),marker='o',capsize=2,label=k)
            ax.set(xlabel={'noise':'Noise (fraction of training IQR)','mask':'Masked-cell fraction','prevalence':'Positive class prevalence'}[kind],ylabel='Metric value',title=kind.title()+' robustness'+label);ax.legend();save(fig,out,num+'_'+kind,dpi)
        r.to_csv(tables/'robustness_metrics.csv',index=False)
    runtime=['train_seconds_excluding_tuning','train_seconds_including_tuning','inference_ms_per_1000_records','peak_process_rss_mib','peak_cuda_mib'];f.groupby('variant')[[k for k in runtime if k in f]].agg(['mean','std']).to_csv(tables/'computational_profile.csv')
    t=f.groupby('variant')['train_seconds_excluding_tuning' if 'train_seconds_excluding_tuning' in f else 'train_seconds_including_tuning'].mean().sort_values();fig,ax=plt.subplots(figsize=(7,max(4,len(t)*.28)));ax.barh(t.index,t.values);ax.set(xlabel='Seconds (excludes search)',title='Training time'+label);save(fig,out,'19_runtime',dpi)
    if len(pairs):
        a=pairs[pairs.metric=='auprc'].sort_values('estimate');fig,ax=plt.subplots(figsize=(8,max(4,len(a)*.29)));y=np.arange(len(a));ax.errorbar(a.estimate,y,xerr=[np.maximum(0,a.estimate-a.ci_low),np.maximum(0,a.ci_high-a.estimate)],fmt='o',capsize=3);ax.axvline(0,color='gray',ls='--');ax.set_yticks(y,a.comparator);ax.set(xlabel='AP difference (QMedDiag-ML − comparator)',title='Paired patient bootstrap 95% CI'+label);save(fig,out,'20_significance',dpi)
    dc=np.array(decision_curve(q.y,q.p));pd.DataFrame(dc,columns=['threshold','model_net_benefit','treat_all']).to_csv(tables/'decision_curve.csv',index=False);fig,ax=plt.subplots(figsize=(6,4));ax.plot(dc[:,0],dc[:,1],label=primary);ax.plot(dc[:,0],dc[:,2],label='Treat all');ax.axhline(0,label='Treat none',color='gray');ax.set(xlabel='Threshold probability',ylabel='Net benefit',title='Exploratory decision curve'+label);ax.set_ylim(-.2,max(.05,dc[:,1].max()+.05));ax.legend();save(fig,out,'21_decision_curve',dpi)
    if (root/'learning_curve.csv').exists():
        l=pd.read_csv(root/'learning_curve.csv').groupby('fraction')[['auroc','auprc']].agg(['mean','std']);fig,ax=plt.subplots(figsize=(6,4))
        for k in ['auroc','auprc']:ax.errorbar(l.index,l[k]['mean'],yerr=l[k]['std'].fillna(0),marker='o',capsize=3,label=k)
        ax.set(xlabel='Training patient fraction',ylabel='Metric',title='Sample efficiency'+label);ax.legend();save(fig,out,'22_learning_curve',dpi)
    exp=list((root/'explanations').glob('*/global_shap.csv'))
    if exp:
        imp=pd.concat([pd.read_csv(path).set_index('feature').mean_abs_shap.rename(path.parent.name) for path in exp],axis=1)
        pd.DataFrame({'mean_abs_shap_across_folds':imp.mean(axis=1),'sd_across_folds':imp.std(axis=1)}).sort_values('mean_abs_shap_across_folds',ascending=False).to_csv(tables/'shap_across_folds.csv')
        if len(exp)>1:imp.corr(method='spearman').to_csv(tables/'shap_rank_stability.csv')
    return tables/'summary_mean_sd.csv'
