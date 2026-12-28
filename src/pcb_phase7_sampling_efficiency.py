from input_loader import WORK
import csv,numpy as np
from itertools import combinations
from pathlib import Path
from scipy.stats import spearmanr
r=list(csv.DictReader(open(WORK/'PCB_paired_zone_results.csv')))
x=np.log10(np.array([float(a['TotalPCB_0_20_mgkg']) for a in r]));y=np.log10(np.array([float(a['TotalPCB_20_40_mgkg']) for a in r]));d=np.array([float(a['Congener_JensenShannon_distance']) for a in r]);n=len(x)
seed=20261023;rng=np.random.default_rng(seed)
rows=[]
for k in [5,6,8,10,12,14,15]:
    subsets=list(combinations(range(n),k));total=len(subsets)
    if total>2500: subsets=[tuple(sorted(rng.choice(n,k,replace=False))) for _ in range(2500)]
    errors=[];baseline=[];sq=[]
    for tr in subsets:
        tr=np.array(tr);te=np.setdiff1d(np.arange(n),tr);A=np.column_stack((np.ones(k),x[tr]));b=np.linalg.lstsq(A,y[tr],rcond=None)[0];p=b[0]+b[1]*x[te]
        errors.extend(abs(y[te]-p));sq.extend((y[te]-p)**2);baseline.extend(abs(y[te]-x[te]))
    rows.append((k,len(subsets),float(np.mean(errors)),float(np.sqrt(np.mean(sq))),float(np.mean(baseline))))
lines=['Exploratory subsampling learning curve: 16 paired zones; random subset training, complementary held-out testing.','All zones are reused across many splits. Results are NOT independent external validation or a guarantee for other sites.','seed=20261023; 2500 random subsets where combinatorial count exceeds 2500.','Training zones | evaluated subsets | held-out MAE log10 | held-out RMSE log10 | naive surface-as-depth MAE log10']
for a in rows:lines.append('%d | %d | %.4f | %.4f | %.4f'%a)
rho,p=spearmanr(abs(y-x),d);lines.append(f'Congener JS distance vs absolute log depth contrast: Spearman rho={rho:.3f}, p={p:.3f} (exploratory).')
Path(WORK/'PCB_phase7_sampling_efficiency.txt').write_text('\n'.join(lines));print('\n'.join(lines))
