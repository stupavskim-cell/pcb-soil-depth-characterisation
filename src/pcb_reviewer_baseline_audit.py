"""Prospective reviewer sensitivity analysis. Run with private paired-zone CSV.
Unchanged study dataset; all benchmarks predict each held-out zone from other 15.
Usage: python PCB_reviewer_baseline_audit.py /path/to/PCB_paired_zone_results.csv
"""
import argparse
import numpy as np
import csv
from scipy.stats import linregress,t
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
p=argparse.ArgumentParser(); p.add_argument('data'); args=p.parse_args()
d=list(csv.DictReader(open(args.data)))
x=np.log10(np.array([float(r['TotalPCB_0_20_mgkg']) for r in d]))
y=np.log10(np.array([float(r['TotalPCB_20_40_mgkg']) for r in d]))
n=len(x); assert n==16
out={k:[] for k in ['OLS','fixed_slope_geomean','fixed_slope_median_log_ratio','intercept_only','surface_equals_depth']}
thrs=[2.1,33,100,500,1000]
prob={T:[] for T in thrs}; ratio_prob={T:[] for T in thrs}; prevalence={T:[] for T in thrs}
for i in range(n):
    tr=np.arange(n)!=i; xx=x[tr]; yy=y[tr]; f=linregress(xx,yy)
    m=f.intercept+f.slope*x[i]
    s=np.sqrt(np.sum((yy-f.intercept-f.slope*xx)**2)/(n-3))*np.sqrt(1+1/(n-1)+(x[i]-xx.mean())**2/np.sum((xx-xx.mean())**2))
    r=yy-xx; mr=r.mean(); sr=r.std(ddof=1)*np.sqrt(1+1/len(r))
    out['OLS'].append(m); out['fixed_slope_geomean'].append(x[i]+mr)
    out['fixed_slope_median_log_ratio'].append(x[i]+np.median(r))
    out['intercept_only'].append(yy.mean()); out['surface_equals_depth'].append(x[i])
    for T in thrs:
        prob[T].append(t.sf((np.log10(T)-m)/s,n-3))
        ratio_prob[T].append(t.sf((np.log10(T)-x[i]-mr)/sr,n-2))
        prevalence[T].append(np.mean(yy>np.log10(T)))
print('All metrics log10 scale, n=16, LOOCV.')
for k,v in out.items():
    print(k, 'R2',r2_score(y,v),'MAE',mean_absolute_error(y,v),'RMSE',np.sqrt(mean_squared_error(y,v)))
print('OLS versus median log-ratio absolute loss wins:',np.sum(np.abs(y-out['fixed_slope_median_log_ratio'])<np.abs(y-out['OLS'])))
for T,pr in prob.items():
    o=y>np.log10(T); pr=np.array(pr)
    print('T',T,'Brier OLS',np.mean((pr-o)**2),'fixed_slope_geomean',np.mean((np.array(ratio_prob[T])-o)**2),'prevalence',np.mean((np.array(prevalence[T])-o)**2))
    for c in [.1,.2,.3,.5]:
        a=pr>=c; print('cutoff',c,'TP FP FN TN',sum(a&o),sum(a&~o),sum(~a&o),sum(~a&~o))
