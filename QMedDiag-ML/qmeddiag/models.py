"""Predictors. Deep baselines are independently implemented reference-style models."""
import random, time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from scipy.special import expit,logit
from .splitting import aggregate

BASELINES=['logistic','svm','rf','gb','xgboost','lightgbm','catboost','mlp','tabnet','saint','fttransformer','tabtransformer']
NEURAL={'qmed','mlp','tabnet','saint','fttransformer','tabtransformer'}

def seed_all(seed,threads=2):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def device_for(name):
    if name=='auto':return 'cuda' if torch.cuda.is_available() else 'cpu'
    if name=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    return name

def weights(y,enabled=True):
    counts=np.bincount(y,minlength=2);return len(y)/(2*counts) if enabled else np.ones(2)

class MLP(nn.Module):
    def __init__(self,d,width,dropout):
        super().__init__(); layers=[]
        for w in width:layers.extend([nn.Linear(d,w),nn.ReLU(),nn.Dropout(dropout)]);d=w
        self.net=nn.Sequential(*layers,nn.Linear(d,1))
    def forward(self,x):return self.net(x).squeeze(-1)

class FTTransformer(nn.Module):
    """Feature-specific numerical tokenization, CLS token, pre-norm Transformer."""
    def __init__(self,d,width,blocks,dropout):
        super().__init__();self.weight=nn.Parameter(torch.randn(d,width)*.02);self.bias=nn.Parameter(torch.zeros(d,width));self.cls=nn.Parameter(torch.zeros(1,1,width))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout,activation='gelu',batch_first=True,norm_first=True),blocks,enable_nested_tensor=False)
        self.out=nn.Sequential(nn.LayerNorm(width),nn.ReLU(),nn.Linear(width,1))
    def tokens(self,x):return torch.cat([self.cls.expand(len(x),-1,-1),x.unsqueeze(-1)*self.weight+self.bias],dim=1)
    def forward(self,x):return self.out(self.encoder(self.tokens(x))[:,0]).squeeze(-1)

class SAINT(nn.Module):
    """Column attention followed by row attention over per-example summaries.
    In eval, rows attend only to fixed training anchors, not other test patients.
    This is a documented reference-style variant, not the official implementation.
    """
    def __init__(self,d,width,blocks,dropout):
        super().__init__();self.column=FTTransformer(d,width,blocks,dropout)
        self.row=nn.MultiheadAttention(width,4,dropout=dropout,batch_first=True)
        self.norm=nn.LayerNorm(width);self.out=nn.Linear(width,1);self.register_buffer('anchors',torch.zeros(0,d))
    def encode(self,x):return self.column.encoder(self.column.tokens(x))[:,0]
    def forward(self,x):
        h=self.encode(x)
        if self.training or not len(self.anchors):
            v,_=self.row(h[None],h[None],h[None],need_weights=False);h=h+v[0]
        else:
            a=self.encode(self.anchors);v,_=self.row(h[None],a[None],a[None],need_weights=False);h=h+v[0]
        return self.out(self.norm(h)).squeeze(-1)

class TabTransformer(nn.Module):
    """Contextualize categorical feature groups (one-hot inputs); concatenate numerical inputs."""
    def __init__(self,d,width,blocks,dropout,cat_groups=None):
        super().__init__(); self.groups=cat_groups or []
        used={i for group in self.groups for i in group};self.numeric=[i for i in range(d) if i not in used]
        self.emb=nn.ModuleList([nn.Linear(len(g),width) for g in self.groups]);self.cls=nn.Parameter(torch.zeros(1,1,width))
        self.transformer=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout,batch_first=True,norm_first=True),blocks,enable_nested_tensor=False)
        self.head=MLP(len(self.numeric)+width*max(1,len(self.groups)),[width,width//2],dropout)
    def forward(self,x):
        if self.groups:
            tokens=torch.stack([emb(x[:,g]) for emb,g in zip(self.emb,self.groups)],dim=1);h=self.transformer(tokens).flatten(1)
        else:h=self.cls[:,0,:].expand(len(x),-1)
        return self.head(torch.cat([x[:,self.numeric],h],dim=1))

def sparsemax(x):
    z=x-x.max(dim=-1,keepdim=True).values;v,_=torch.sort(z,descending=True,dim=-1)
    r=torch.arange(1,z.shape[-1]+1,device=x.device,dtype=x.dtype);s=v.cumsum(-1)-1
    k=(r*v>s).sum(-1,keepdim=True).clamp(min=1);tau=s.gather(-1,k-1)/k
    return (z-tau).clamp(min=0)

class GLU(nn.Module):
    def __init__(self,inp,out):
        super().__init__();self.lin=nn.Linear(inp,2*out);self.norm=nn.LayerNorm(2*out)
    def forward(self,x):a,b=self.norm(self.lin(x)).chunk(2,dim=-1);return a*torch.sigmoid(b)

class TabNet(nn.Module):
    """Sequential attentive sparse masks, shared and step-specific GLU transforms.
    Uses layer norm rather than official ghost batch norm for robust small batches.
    """
    def __init__(self,d,width,steps,dropout):
        super().__init__();self.steps=steps;self.width=width;self.initial=GLU(d,2*width);self.shared=GLU(d,2*width)
        self.attn=nn.ModuleList([nn.Linear(width,d) for _ in range(steps)]);self.private=nn.ModuleList([GLU(2*width,2*width) for _ in range(steps)])
        self.drop=nn.Dropout(dropout);self.head=nn.Linear(width,1);self.sparse_loss=None
    def forward(self,x):
        a=self.initial(x)[:,self.width:];prior=torch.ones_like(x);h=0;entropy=0
        for attention,private in zip(self.attn,self.private):
            mask=sparsemax(attention(a)*prior);prior=prior*(1.5-mask)
            d,a=private(self.shared(x*mask)).chunk(2,-1);h=h+torch.relu(d);entropy=entropy-(mask*torch.log(mask+1e-10)).sum(-1).mean()
        self.sparse_loss=entropy/self.steps
        return self.head(self.drop(h)).squeeze(-1)

def batches(y,size,rng):
    """Stratified natural-prevalence minibatches; each row used exactly once."""
    n=max(1,int(np.ceil(len(y)/size)));chunks=[np.array_split(rng.permutation(np.flatnonzero(y==c)),n) for c in (0,1)]
    for i in rng.permutation(n):
        b=rng.permutation(np.concatenate([chunks[0][i],chunks[1][i]]));
        if len(b):yield b

class TorchPredictor:
    def __init__(self,kind,cfg,seed=42,device='auto',cat_groups=None):self.kind=kind;self.c=cfg.copy();self.seed=seed;self.device=device_for(device);self.cat_groups=cat_groups
    def _build(self,d):
        c=self.c;w=int(c.get('token_width',64));steps=int(c.get('blocks',2));drop=c['dropout']
        if self.kind in ('qmed','mlp'):m=MLP(d,c['width'],drop)
        elif self.kind=='fttransformer':m=FTTransformer(d,w,steps,drop)
        elif self.kind=='saint':m=SAINT(d,w,steps,drop)
        elif self.kind=='tabtransformer':m=TabTransformer(d,w,steps,drop,self.cat_groups)
        elif self.kind=='tabnet':m=TabNet(d,w,steps,drop)
        else:raise ValueError(self.kind)
        for layer in m.modules():
            if isinstance(layer,nn.Linear):nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias) if layer.bias is not None else None
        return m.to(self.device)
    def fit(self,X,y,val=None,epochs=None):
        c=self.c;seed_all(self.seed,c['threads']);rng=np.random.default_rng(self.seed);self.model=self._build(X.shape[1]); self.input_dim=X.shape[1]
        if self.kind=='saint':self.model.anchors=torch.as_tensor(X[rng.choice(len(X),min(32,len(X)),replace=False)],device=self.device,dtype=torch.float32)
        x=torch.as_tensor(X,device=self.device,dtype=torch.float32);t=torch.as_tensor(y,device=self.device,dtype=torch.float32);w=torch.tensor(weights(y,c['class_weight']),device=self.device,dtype=torch.float32)
        optimizer=torch.optim.Adam(self.model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'],betas=(.9,.999),eps=1e-8)
        best=float('inf');best_state=None;bad=0;self.history=[];self.best_epoch=0
        for ep in range(1,(epochs or c['epochs'])+1):
            self.model.train();total=0
            for ix in batches(y,c['batch_size'],rng):
                optimizer.zero_grad();pred=self.model(x[ix]);loss=(nn.functional.binary_cross_entropy_with_logits(pred,t[ix],reduction='none')*w[t[ix].long()]).mean()
                if self.kind=='tabnet':loss=loss+1e-3*self.model.sparse_loss
                loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(ix)
            rec={'epoch':ep,'loss':total/len(y)}
            if val is not None:
                vx,vy,vg=val;_,gy,p=aggregate(vy,vg,expit(self.logits(vx)));p=np.clip(p,1e-7,1-1e-7)
                nll=float(-np.mean(gy*np.log(p)+(1-gy)*np.log(1-p)));rec.update(val_loss=nll,val_auprc=float(average_precision_score(gy,p)))
                if nll<best-1e-6:
                    best=nll;best_state={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()};self.best_epoch=ep;bad=0
                else:bad+=1
            else:self.best_epoch=ep
            self.history.append(rec)
            if val is not None and bad>=c['patience']:break
        if best_state is not None:self.model.load_state_dict(best_state)
        self.model.eval();return self
    @torch.no_grad()
    def logits(self,X,stochastic=False):
        self.model.eval()
        if stochastic:
            for m in self.model.modules():
                if isinstance(m,nn.Dropout):m.train()
        vals=[]
        for i in range(0,len(X),self.c['batch_size']):vals.append(self.model(torch.as_tensor(X[i:i+self.c['batch_size']],device=self.device,dtype=torch.float32)).detach().cpu().numpy())
        self.model.eval();return np.concatenate(vals)
    def cpu(self):self.model.to('cpu');self.device='cpu';return self

class ClassicalPredictor:
    def __init__(self,kind,cfg,seed):self.kind=kind;self.c=cfg.copy();self.seed=seed;self.history=[];self.best_epoch=0
    def fit(self,X,y,val=None,epochs=None):
        c=self.c;seed=self.seed;kind=self.kind;w=weights(y,c['class_weight'])[y]
        n=int(c.get('estimators',200));depth=int(c.get('depth',6));lr=c.get('boost_lr',.05);leaf=int(c.get('leaf',2));sub=c.get('subsample',.8);threads=c['threads']
        if kind=='logistic':m=LogisticRegression(C=c.get('C',1.),max_iter=1500,random_state=seed)
        elif kind=='svm':m=SVC(C=c.get('C',1.),gamma=c.get('svm_gamma','scale'),probability=False,random_state=seed,cache_size=512)
        elif kind=='rf':m=RandomForestClassifier(n_estimators=n,max_depth=depth,min_samples_leaf=leaf,random_state=seed,n_jobs=threads)
        elif kind=='gb':m=GradientBoostingClassifier(n_estimators=n,max_depth=depth,min_samples_leaf=leaf,learning_rate=lr,subsample=sub,random_state=seed)
        elif kind=='xgboost':
            from xgboost import XGBClassifier
            m=XGBClassifier(n_estimators=n,max_depth=depth,learning_rate=lr,subsample=sub,tree_method='hist',eval_metric='logloss',random_state=seed,n_jobs=threads)
        elif kind=='lightgbm':
            from lightgbm import LGBMClassifier
            m=LGBMClassifier(n_estimators=n,max_depth=depth,learning_rate=lr,subsample=sub,subsample_freq=1,random_state=seed,n_jobs=threads,verbosity=-1,min_child_samples=leaf)
        elif kind=='catboost':
            from catboost import CatBoostClassifier
            m=CatBoostClassifier(iterations=n,depth=min(depth,10),learning_rate=lr,subsample=sub,bootstrap_type='Bernoulli',random_seed=seed,thread_count=threads,verbose=False,allow_writing_files=False)
        else:raise ValueError(kind)
        self.model=m.fit(X,y,sample_weight=w);return self
    def logits(self,X,stochastic=False):
        if hasattr(self.model,'decision_function'):return np.asarray(self.model.decision_function(X)).reshape(-1)
        return logit(np.clip(self.model.predict_proba(X)[:,1],1e-7,1-1e-7))
    def cpu(self):return self
