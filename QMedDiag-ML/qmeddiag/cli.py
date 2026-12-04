import argparse,json
from .config import settings
from .datasets import download,load_dataset
from .experiment import run,ALL_VARIANTS,BASELINES,KERNELS,ABLATIONS

def main(argv=None):
    ap=argparse.ArgumentParser(prog='qmeddiag',description='QMedDiag-ML reproducible clinical risk research')
    sub=ap.add_subparsers(dest='command',required=True)
    d=sub.add_parser('download');d.add_argument('--dataset',choices=['parkinsons','thyroid','all'],default='all');d.add_argument('--data-dir',default='data')
    m=sub.add_parser('prepare-mimic');m.add_argument('--out',required=True);m.add_argument('--dsn',help='Prefer MIMIC_DSN environment variable');m.add_argument('--hosp',default='mimiciv_hosp');m.add_argument('--icu',default='mimiciv_icu');m.add_argument('--derived',default='mimiciv_derived');m.add_argument('--strict-first-admission',action='store_true');m.add_argument('--sql-only',action='store_true')
    r=sub.add_parser('run');r.add_argument('--dataset',choices=['synthetic','parkinsons','thyroid','mimic'],required=True);r.add_argument('--profile',choices=['smoke','standard','publication'],default='standard');r.add_argument('--csv');r.add_argument('--data-dir',default='data');r.add_argument('--output',required=True);r.add_argument('--config');r.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');r.add_argument('--suite',choices=['core','baselines','kernels','ablation','full'],default='core');r.add_argument('--variants',help='Comma separated model IDs; overrides suite');r.add_argument('--trials',type=int);r.add_argument('--repeats',type=int);r.add_argument('--epochs',type=int);r.add_argument('--folds',type=int);r.add_argument('--seed',type=int);r.add_argument('--thyroid-mode',choices=['full','pretreatment']);r.add_argument('--robust',action='store_true');r.add_argument('--explain',action='store_true');r.add_argument('--explain-all',action='store_true');r.add_argument('--learning-curve',action='store_true');r.add_argument('--save-models',action='store_true');r.add_argument('--report',action='store_true')
    p=sub.add_parser('report');p.add_argument('--run-dir',required=True);p.add_argument('--bootstrap',type=int);p.add_argument('--dpi',type=int,default=600)
    a=sub.add_parser('audit');a.add_argument('--dataset',choices=['synthetic','parkinsons','thyroid','mimic'],required=True);a.add_argument('--csv');a.add_argument('--data-dir',default='data');a.add_argument('--thyroid-mode',choices=['full','pretreatment'],default='full')
    args=ap.parse_args(argv)
    if args.command=='download':
        for name in ['parkinsons','thyroid'] if args.dataset=='all' else [args.dataset]:print(download(name,args.data_dir))
    elif args.command=='prepare-mimic':
        from .mimic import prepare
        print(prepare(args.out,args.dsn,args.hosp,args.icu,args.derived,args.strict_first_admission,args.sql_only))
    elif args.command=='audit':print(json.dumps(load_dataset(args.dataset,args.csv,args.data_dir,args.thyroid_mode).audit(),indent=2))
    elif args.command=='report':
        from .report import report
        print(report(args.run_dir,args.bootstrap,args.dpi))
    else:
        c=settings(args.dataset,args.profile,args.config,trials=args.trials,repeats=args.repeats,epochs=args.epochs,outer=args.folds,thyroid_mode=args.thyroid_mode,seeds=[args.seed] if args.seed is not None else None)
        if min(c['outer'],c['inner'])<2 or c['repeats']<1 or c['trials']<0:ap.error('Invalid fold/repeat/trial count')
        variants={'core':['qmed'],'baselines':['qmed',*BASELINES],'kernels':['qmed',*['kernel_'+k for k in KERNELS]],'ablation':['qmed',*ABLATIONS],'full':ALL_VARIANTS}[args.suite]
        if args.variants:variants=[v.strip() for v in args.variants.split(',') if v.strip()]
        data=load_dataset(args.dataset,args.csv,args.data_dir,c['thyroid_mode']);print(json.dumps(data.audit(),indent=2),flush=True)
        path=run(data,c,args.output,variants,args.device,args.robust or args.suite=='full',args.explain,args.save_models,args.learning_curve,args.explain_all)
        if args.report:
            from .report import report
            print(report(path,dpi=150 if args.profile=='smoke' else 600))
        print(f'Completed: {path}')

if __name__=='__main__':main()
