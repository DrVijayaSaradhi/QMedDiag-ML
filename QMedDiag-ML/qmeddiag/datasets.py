from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import hashlib, json, shutil, subprocess, tempfile, urllib.request, zipfile
import numpy as np
import pandas as pd

UCI = {
 'parkinsons':('https://archive.ics.uci.edu/static/public/470/parkinson+s+disease+classification.zip','pd_speech_features.csv'),
 'thyroid':('https://archive.ics.uci.edu/static/public/915/differentiated+thyroid+cancer+recurrence.zip','Thyroid_Diff.csv')}

@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    source: str
    def __post_init__(self):
        self.X=self.X.reset_index(drop=True).copy()
        self.X.columns=self.X.columns.astype(str)
        if self.X.columns.duplicated().any(): raise ValueError('Duplicate feature names')
        self.y=np.asarray(self.y,dtype=int).reshape(-1)
        self.groups=np.asarray(self.groups,dtype=str).reshape(-1)
        if len(self.X)!=len(self.y) or len(self.y)!=len(self.groups): raise ValueError('Mismatched rows')
        if set(np.unique(self.y))!={0,1}: raise ValueError('Expected both binary classes')
        g=pd.DataFrame({'group':self.groups,'y':self.y})
        if (g.groupby('group').y.nunique()!=1).any(): raise ValueError('Conflicting group labels')
        if not self.X.shape[1]: raise ValueError('Empty predictor matrix')
    def audit(self):
        g=pd.DataFrame({'g':self.groups,'y':self.y}).drop_duplicates('g')
        return dict(dataset=self.name,source=self.source,rows=len(self.X),features=self.X.shape[1],
                    patients=len(g),positives=int(g.y.sum()),negatives=int((1-g.y).sum()),
                    missing_cells=int(self.X.isna().sum().sum()))

def download(name, root='data'):
    """Use official archive; extract only the intended CSV, not arbitrary archive paths."""
    url, filename=UCI[name]; root=Path(root); root.mkdir(parents=True,exist_ok=True)
    out=root/filename
    if out.is_file(): return out
    try:
        with urllib.request.urlopen(url,timeout=90) as response:
            blob=response.read()
        with zipfile.ZipFile(BytesIO(blob)) as z:
            candidates=[n for n in z.namelist() if Path(n).name.lower()==filename.lower()]
            if candidates: out.write_bytes(z.read(candidates[0]))
            else:
                rars=[n for n in z.namelist() if n.lower().endswith('.rar')]
                if not rars: raise RuntimeError('No CSV or RAR in official archive')
                with tempfile.TemporaryDirectory() as d:
                    p=Path(d)/'archive.rar'; p.write_bytes(z.read(rars[0]))
                    # libarchive/7zip/unrar are optional system tools. Read only one file.
                    try:
                        import rarfile
                        with rarfile.RarFile(p) as r:
                            member=next(n for n in r.namelist() if Path(n).name.lower()==filename.lower())
                            content=r.read(member)
                    except Exception as e:
                        raise RuntimeError('RAR extraction requires rarfile and unrar/unar/bsdtar/7zip. '
                                           'Alternatively extract pd_speech_features.csv manually into data/.') from e
                    out.write_bytes(content)
        (root/(filename+'.source.json')).write_text(json.dumps({'url':url,'sha256':hashlib.sha256(out.read_bytes()).hexdigest()},indent=2))
        return out
    except Exception as e:
        if out.exists(): out.unlink()
        raise RuntimeError(f'Could not download/extract {name}; obtain the official CSV from {url} and use --csv PATH. {e}') from e

def _col(df,name):
    matches=[c for c in df if c.strip().casefold()==name.casefold()]
    if len(matches)!=1: raise ValueError(f'Expected exactly one {name!r} column')
    return matches[0]

def load_parkinsons(path):
    df=pd.read_csv(path,header=0)
    if not {'id','class'}.issubset({str(c).strip().lower() for c in df}): df=pd.read_csv(path,header=1)
    idc,yc=_col(df,'id'),_col(df,'class')
    if df[idc].isna().any(): raise ValueError('Missing subject ID')
    g=df[idc].astype(str).to_numpy(); y=pd.to_numeric(df[yc],errors='raise').to_numpy()
    X=df.drop(columns=[idc,yc]).apply(pd.to_numeric,errors='raise')
    # Preserve all legitimate repeated recordings, even identical rows within subject.
    if not (pd.Series(g).value_counts()==3).all(): raise ValueError('Expected three recordings per subject; verify dataset 470')
    return Dataset('parkinsons',X,y,g,str(path))

def load_thyroid(path,mode='full'):
    df=pd.read_csv(path); df.columns=df.columns.str.strip(); target=_col(df,'Recurred')
    y=df[target].astype(str).str.strip().str.lower().map({'yes':1,'no':0,'1':1,'0':0})
    if y.isna().any(): raise ValueError('Unknown recurrence label')
    X=df.drop(columns=target)
    if mode=='pretreatment':
        # Response is post-treatment. Stage/risk/pathology must be known at the chosen index.
        X=X.drop(columns=[c for c in X if c.lower()=='response'])
    elif mode!='full': raise ValueError('Use full or pretreatment')
    # No patient ID in public file; each row is documented as a patient. Do not remove
    # identical clinical profiles of different individuals. Group exact duplicate rows conservatively.
    g=pd.util.hash_pandas_object(df,index=False).astype(str).to_numpy()
    return Dataset('thyroid',X,y.to_numpy(),g,str(path)+f' [{mode}]')

def load_mimic(path):
    from .mimic import feature_names
    df=pd.read_csv(path,low_memory=False)
    required=['subject_id','label',*feature_names()]
    missing=set(required)-set(df.columns)
    if missing: raise ValueError(f'MIMIC feature schema incomplete ({len(missing)} missing): {sorted(missing)[:12]}')
    if df.subject_id.isna().any() or df.subject_id.duplicated().any(): raise ValueError('Expected one unique patient per row')
    y=pd.to_numeric(df.label,errors='raise')
    return Dataset('mimic',df[feature_names()],y,df.subject_id.astype(str).to_numpy(),str(path))

def synthetic(seed=2024,n=150,d=36,recordings=3):
    """A deliberately artificial grouped benchmark; never substitutes for clinical data."""
    rng=np.random.default_rng(seed); latent=rng.normal(size=(n,6)); logits=1.1*latent[:,0]-.8*latent[:,1]+.6*latent[:,2]*latent[:,3]-.5
    y=rng.binomial(1,1/(1+np.exp(-logits)))
    x=np.repeat(latent@rng.normal(size=(6,d)),recordings,axis=0)+rng.normal(0,.45,size=(n*recordings,d))
    x[rng.random(x.shape)<.08]=np.nan
    df=pd.DataFrame(x,columns=[f'x_{i:03d}' for i in range(d)]); df['category']=rng.choice(['a','b','c'],len(df))
    return Dataset('synthetic',df,np.repeat(y,recordings),np.repeat([f'SYN{i:04d}' for i in range(n)],recordings),'SIMULATED ONLY')

def load_dataset(name,csv=None,root='data',thyroid_mode='full'):
    if name=='synthetic': return synthetic()
    if name=='mimic':
        if csv is None: raise ValueError('MIMIC requires authorized --csv output from prepare-mimic')
        return load_mimic(csv)
    if name not in UCI: raise ValueError(name)
    p=Path(csv) if csv else download(name,root)
    return load_parkinsons(p) if name=='parkinsons' else load_thyroid(p,thyroid_mode)
