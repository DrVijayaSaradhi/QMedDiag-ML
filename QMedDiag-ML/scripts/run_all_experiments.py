"""Convenience orchestration; skips no requested dataset silently."""
import argparse,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',default='standard',choices=['smoke','standard','publication']);p.add_argument('--output',default='outputs');p.add_argument('--mimic-csv');p.add_argument('--device',default='auto');p.add_argument('--suite',default='full');p.add_argument('--explain',action='store_true');a=p.parse_args()
    datasets=['parkinsons','thyroid']+(['mimic'] if a.mimic_csv else [])
    for ds in datasets:
        cmd=[sys.executable,'-m','qmeddiag','run','--dataset',ds,'--profile',a.profile,'--suite',a.suite,'--device',a.device,'--output',str(Path(a.output)/ds),'--report']
        if ds=='mimic':cmd+=['--csv',a.mimic_csv]
        if a.explain:cmd+=['--explain']
        subprocess.run(cmd,check=True)
    if not a.mimic_csv:print('MIMIC-IV was not requested: provide --mimic-csv for authorized data.')
if __name__=='__main__':main()
