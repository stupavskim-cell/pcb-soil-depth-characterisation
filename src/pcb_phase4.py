from input_loader import WORK, load_input, load_book
import numpy as np,re,json
from scipy.stats import binomtest,spearmanr
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score,mean_absolute_error
from pathlib import Path
a=load_input()

def parse(v):
 if isinstance(v,(int,float)):return float(v),None,False
 if not isinstance(v,str):return np.nan,None,False
 v=v.strip().replace(',','.')
 if v.startswith('<'):
  try:return 0.,float(v[1:]),True
  except:return np.nan,None,True
 try:
  s=v.split('±');return float(s[0]),float(s[1]) if len(s)>1 else None,False
 except:return np.nan,None,False
surf={int(r[2]):parse(r[3]) for r in a[9:37] if isinstance(r[2],(int,float))}
deep={int(r[2]):parse(r[3]) for r in a[83:100] if isinstance(r[2],(int,float))}
cs={int(r[2]):[parse(v) for v in r[3:14]] for r in a[45:73] if isinstance(r[2],(int,float))}
cd={int(r[2]):[parse(v) for v in r[3:14]] for r in a[108:125] if isinstance(r[2],(int,float))}
z=sorted(set(surf)&set(deep)&set(cs)&set(cd));x=np.array([surf[i][0] for i in z]);y=np.array([deep[i][0] for i in z]);X=np.log10(x);Y=np.log10(y);n=len(z)
lines=['PCB PHASE 4 — DECISION, MODEL CALIBRATION, CENSORING AND DEEP-PROFILE ROBUSTNESS','Source: authorised_workbook.xlsx, historical samples 2019. Zone 18 corrected to 1238 mg/kg.','Important: thresholds 2.1 and 33 mg/kg appear in workbook, but are NOT treated as verified current legal limits.','Composite samples; selected boreholes are hotspots. No spatial representativeness or current-state inference.','']
# threshold classifications including false reassurance
for t in [2.1,33,100,500,1000]:
 upper=x>t;lower=y>t;fn=np.where((~upper)&lower)[0];fp=np.where(upper&(~lower))[0];
 lines.append(f'THRESHOLD {t:g} mg/kg: paired n={n}; upper above={sum(upper)}, lower above={sum(lower)}; surface false-negative zones={[z[i] for i in fn]}; surface false-positive zones={[z[i] for i in fp]}; discordance={(len(fn)+len(fp))}/{n}.')
lines.append('')
# LOOCV predictive calibration and conformal-style leave-one-out absolute residual interval; not independent external validation
loo=LeaveOneOut();pred=np.empty(n); slopes=[]
for tr,te in loo.split(X):
 model=LinearRegression().fit(X[tr,None],Y[tr]);pred[te]=model.predict(X[te,None]);slopes.append(model.coef_[0])
err=Y-pred
lines.extend([f'LOO regression log10 lower vs log10 upper: R2={r2_score(Y,pred):.6f}, MAE={mean_absolute_error(Y,pred):.6f}, RMSE={np.sqrt(np.mean(err**2)):.6f}',f'LOO absolute residual median={np.median(abs(err)):.5f}, 90th percentile={np.quantile(abs(err),.9):.5f}, max={max(abs(err)):.5f}, MAE multiplicative factor={10**mean_absolute_error(Y,pred):.3f}',f'LOO zones absolute errors log10: '+', '.join(f'{zi}:{abs(e):.3f}' for zi,e in zip(z,err)),''])
# Cross validation sensitivity to high leverage
for exclude in [8,16,18,20]:
 ix=np.array([i for i,k in enumerate(z) if k!=exclude]);XX=X[ix];YY=Y[ix];pp=[]
 for tr,te in LeaveOneOut().split(XX):
  m=LinearRegression().fit(XX[tr,None],YY[tr]);pp.append(m.predict(XX[te,None])[0])
 lines.append(f'EXCLUDE zone {exclude}: n={len(ix)}, LOO R2={r2_score(YY,pp):.4f}, MAE={mean_absolute_error(YY,pp):.4f}')
lines.append('')
# Difference vs analytical U for classification 33
from scipy.stats import norm
for t in [33,100]:
 uncertain=[]
 for zi in z:
  a0,U,_=surf[zi]; b0,V,_=deep[zi];
  for layer,c,u in [('upper',a0,U),('lower',b0,V)]:
   if u is None:continue
   s=u/2; p=norm.cdf((c-t)/s) if s>0 else float(c>t)
   if .025<p<.975:uncertain.append((zi,layer,round(p,3)))
 lines.append(f'Threshold {t} mg/kg ambiguous classification under independent normal measurement model (0.025<P(above)<0.975): {uncertain}')
lines.append('')
# Congener censoring lower/half/full LOQ and permutation JSD
rng=np.random.default_rng(20261023); nullidx=np.array([rng.permutation(n) for _ in range(5000)])
for frac in [0,.5,1]:
 A=np.array([[v[1]*frac if v[2] else v[0] for v in cs[zi]] for zi in z],float)
 B=np.array([[v[1]*frac if v[2] else v[0] for v in cd[zi]] for zi in z],float)
 P=A/A.sum(1,keepdims=True);Q=B/B.sum(1,keepdims=True)
 within=np.array([jensenshannon(P[i],Q[i]) for i in range(n)])
 nul=np.array([np.mean([jensenshannon(P[i],Q[per[i]]) for i in range(n)]) for per in nullidx]);p=(1+sum(nul<=within.mean()))/(len(nul)+1)
 lines.append(f'CONGENER censor substitution {frac:g}*reported limit: paired mean JSD={within.mean():.6f}, permutation mean JSD={nul.mean():.6f}, p={p:.6f}; censored entries surface={sum(v[2] for zi in z for v in cs[zi])}, lower={sum(v[2] for zi in z for v in cd[zi])}')
lines.append('')
# borehole data per 1m interval; all 1m, integrate proxy mg/kg*m, not actual mass inventory
for j in [1,2,3]:
 s=load_book().worksheets[j];v=list(s.iter_rows(min_row=1,max_row=68,min_col=1,max_col=5,values_only=True));pts=[]
 for row in v:
  if isinstance(row[0],(int,float)) and isinstance(row[2],str):
   mm=re.match(r'^\s*(\d+)\s*-\s*(\d+)\s*m\s*$',row[2]);
   if mm:
    c=parse(row[3])[0];pts.append((int(mm.group(1)),int(mm.group(2)),c))
 pts=pts[:(23 if j in [1,2] else 21)];pts.sort(); depths=np.array([p[1]-p[0] for p in pts]);csum=np.array([p[2] for p in pts]);proxy=csum*depths;tot=proxy.sum();
 lines.append(f'BOREHOLE {s.title}: n={len(pts)}; depth spans {pts[0][0]}–{pts[-1][1]} m; interval width set={sorted(set(depths))}; min={csum.min():.4g}, max={csum.max():.4g}, median={np.median(csum):.4g} mg/kg')
 for lim in [1,2,5,10]:
  mask=np.array([p[1]<=lim for p in pts]);lines.append(f'  First {lim} m concentration-depth proxy fraction={proxy[mask].sum()/tot:.5f}; (not a soil mass or inventory fraction)')
 for t in [2.1,33,100]:
  mask=csum>t;lines.append(f'  >{t:g} mg/kg: {sum(mask)} of {len(pts)} intervals, deepest interval end={max([p[1] for p,m in zip(pts,mask) if m],default=None)} m')
 lines.append(f'  upward changes={sum(np.diff(csum)>0)}; local increase intervals='+', '.join(f'{pts[i][0]}-{pts[i][1]}m' for i in range(1,len(pts)) if csum[i]>csum[i-1]))
lines.append('')
lines+=['KEY INTERPRETATION: Depth-weighted concentration sum is not mass inventory without dry bulk density and sampled-area weights.','Data are observational and hotspot-selected. The 16 paired shallow zones exclude zones 21–28, so validation does not apply to highest surface-contamination zones.','JSD permutation checks whether within-zone pairings are more similar than random re-pairings of these same samples; it does not establish source identity or transport.','Classification thresholds are sensitivity scenarios, not regulatory compliance assessments.','Any method choice and external journal fit must be assessed without guaranteed outcomes.']
Path(WORK/'PCB_phase4_results.txt').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
