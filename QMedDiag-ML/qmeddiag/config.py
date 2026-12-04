from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT = dict(variance=.01, correlation=.90, mi_neighbors=3, r=40, k=24,
               sparse_alpha=1., sparse_iter=1000, sparse_tol=1e-8, ridge=.01,
               alpha=.75, epsilon=1e-8, prototypes=0, width=[128,64], dropout=.30,
               lr=.001, weight_decay=.0001, batch_size=64, epochs=100, patience=10,
               mc_passes=30, calibration='temperature', ece_bins=15, trials=60,
               inner=3, outer=5, repeats=5, seeds=[11,21,42,84,100], split_seed=2024,
               fixed_seed=42, bootstrap_seed=7, bootstrap=2000, gamma=1.,
               missing_masks=True, screening=True, compression=True, normalize=True,
               class_weight=True, kernel='qmed', baseline_screened=False, threshold='macro_f1',
               thyroid_mode='full', threads=2, shap_background=32, shap_samples=40,
               shap_budget=512, risk_quantiles=[.33,.67], token_width=64, blocks=2, estimators=200, depth=6, boost_lr=.05, leaf=2, subsample=.8, C=1., svm_gamma='scale')
DATASETS = {'mimic':dict(r=180,k=64,prototypes=512,batch_size=256),
            'parkinsons':dict(r=150,k=32), 'thyroid':dict(r=40,k=24),
            'synthetic':dict(r=18,k=8,prototypes=24)}
PROFILES = {'publication':{}, 'standard':dict(trials=3,repeats=1,epochs=50,patience=7,
            sparse_iter=200,seeds=[42],bootstrap=500),
            'smoke':dict(trials=0,outer=3,inner=2,repeats=1,epochs=4,patience=2,
            sparse_iter=12,mc_passes=5,seeds=[42],bootstrap=100,shap_background=8,
            shap_samples=3,shap_budget=64,width=[32,16])}

def settings(dataset, profile='standard', path=None, **overrides):
    if dataset not in DATASETS or profile not in PROFILES:
        raise ValueError('Unknown dataset or execution profile')
    c = {**DEFAULT, **DATASETS[dataset], **PROFILES[profile]}
    if path:
        custom = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(custom)-set(DEFAULT)
        if unknown: raise ValueError(f'Unknown config fields: {unknown}')
        c.update(custom)
    c.update({k:v for k,v in overrides.items() if v is not None})
    if c['k'] < 1 or c['r'] < 2 or c['epochs'] < 1 or c['mc_passes'] < 2:
        raise ValueError('Invalid dimensions/epochs/MC passes')
    return c
