from input_loader import WORK
import numpy as np
from scipy.stats import spearmanr, wilcoxon, binomtest
from pathlib import Path
import csv
records=list(csv.DictReader(open(WORK/'PCB_paired_zone_results.csv')))
z=np.array([int(row['Zone']) for row in records])
a=np.array([float(row['TotalPCB_0_20_mgkg']) for row in records])
b=np.array([float(row['TotalPCB_20_40_mgkg']) for row in records])
r=b/a
rng=np.random.default_rng(20261023)
B=100000
idx=rng.integers(0,16,size=(B,16))
boot=np.median(r[idx],axis=1)
# Assuming normal independent errors, u=U/2, nominal relative U ~10%: sensitivity 8,10,12%
lines=['PHASE 1 - reproducible analysis of 16 paired zones','Source: previously extracted paired Total PCB values from authorised_workbook.xlsx; zone 18 corrected to 1238 mg/kg.','Units: mg/kg dry mass','Note: expanded uncertainties are laboratory measurement uncertainties, NOT sampling variability.','']
lines+= [f'Geometric mean depth ratio {np.exp(np.mean(np.log(r))):.6f}',f'Median ratio {np.median(r):.6f}',f'Bootstrap percentile 95% CI median ratio [{np.quantile(boot,.025):.6f}, {np.quantile(boot,.975):.6f}]',f'Number lower depth greater: {sum(r>1)}/16',f'Wilcoxon two-sided p {wilcoxon(np.log(r)).pvalue:.9f}',f'Spearman rho {spearmanr(a,b).statistic:.6f}, p {spearmanr(a,b).pvalue:.9g}','']
for U in [.08,.10,.12]:
  # relative std u=U/2; positive lognormal errors with same CV, centered at nominal expectation
  sigma=np.sqrt(np.log(1+(U/2)**2))
  sima=a[None,:]*np.exp(rng.normal(-sigma*sigma/2,sigma,(B,16)))
  simb=b[None,:]*np.exp(rng.normal(-sigma*sigma/2,sigma,(B,16)))
  probs=np.mean(simb>sima,axis=0)
  lines.append(f'ASSUMED relative expanded uncertainty U={U:.0%} both layers, independent, lognormal errors:')
  lines.append('  P(deeper>surface) per zone: '+', '.join(f'{zz}:{p:.4f}' for zz,p in zip(z,probs)))
  lines.append(f'  Mean simulated count deeper>surface: {np.mean(np.sum(simb>sima,axis=1)):.4f}; 95% simulation interval {np.quantile(np.sum(simb>sima,axis=1),[.025,.975]).tolist()}')
  lines.append('')
lines+=['LIMITATIONS: U relative fractions 8/10/12% are scenario assumptions, not measured per-row uncertainty; independence and lognormality are assumptions; source values must be reconciled with workbook before publication; spatial representativeness not established.']
Path(WORK/'PCB_phase1_sensitivity.txt').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines[:9]));print('created')
