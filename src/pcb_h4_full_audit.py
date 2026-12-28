from input_loader import WORK, load_input
import numpy as np,csv
from scipy.stats import t,binomtest
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from pathlib import Path
O=WORK; a=load_input()

def val(v):
 if isinstance(v,(int,float)):return float(v)
 if isinstance(v,str):
  s=v.replace(',','.').strip();return 0. if s.startswith('<') else float(s.split('±')[0])
 return np.nan
u={int(r[2]):val(r[3]) for r in a[9:37] if isinstance(r[2],(int,float))};d={int(r[2]):val(r[3]) for r in a[83:100] if isinstance(r[2],(int,float))}
cu={int(r[2]):np.array([val(v) for v in r[3:14]]) for r in a[45:73] if isinstance(r[2],(int,float))}
cd={int(r[2]):np.array([val(v) for v in r[3:14]]) for r in a[108:125] if isinstance(r[2],(int,float))}
z=np.array(sorted(set(u)&set(d)&set(cu)&set(cd))); n=len(z); x=np.log10([u[i] for i in z]);y=np.log10([d[i] for i in z]); C=np.array([cu[i] for i in z]);D=np.array([cd[i] for i in z]); P=C/C.sum(axis=1,keepdims=True);Q=D/D.sum(axis=1,keepdims=True)
# Surface-only available predictors. CLR coordinates of congener intensities with small pseudocount for censored entries.
clr=np.log(C+0.001)-np.log(C+0.001).mean(axis=1,keepdims=True)
# Leave-one-zone-out; hyperparameter selection nested in training only; baseline linear vs full composition ridge.
def ols_prob(F,te,thr):
 tr=np.arange(n)!=te; A=np.column_stack([np.ones(tr.sum()),F[tr]]); q=np.r_[1,F[te]]; beta=np.linalg.lstsq(A,y[tr],rcond=None)[0]; dof=tr.sum()-A.shape[1]; s2=np.sum((y[tr]-A@beta)**2)/dof; mu=q@beta; sd=np.sqrt(s2*(1+q@np.linalg.pinv(A.T@A)@q));return mu,t.sf((np.log10(thr)-mu)/sd,dof),dof,sd

def nested_ridge(te):
 tr=np.where(np.arange(n)!=te)[0];F=np.column_stack([x,clr]);
 # penalize all standardised predictors; standardisation uses training-fold data only
 def fit(train,test,alpha):
  sc=StandardScaler().fit(F[train]);A=sc.transform(F[train]); B=sc.transform(F[test]); model=Ridge(alpha=alpha).fit(A,y[train]);return model.predict(B)
 alphas=[1,10,100,1000];errors=[]
 for alpha in alphas:
  err=[]
  for j in tr:
   tt=tr[tr!=j];err.append((y[j]-fit(tt,np.array([j]),alpha)[0])**2)
  errors.append(np.mean(err))
 best=alphas[int(np.argmin(errors))]; mu=fit(tr,np.array([te]),best)[0]
 # conservative, cross-fitted residual sd within training with chosen alpha (not probabilistic calibration)
 errs=[]
 for j in tr:
  tt=tr[tr!=j];errs.append(y[j]-fit(tt,np.array([j]),best)[0])
 return mu,np.std(errs,ddof=1),best
thrs=[33,100,500,1000];records=[]
for i in range(n):
 mu0,_,df,sd=ols_prob(x[:,None],i,33)
 mu1,_,_,_=ols_prob(np.column_stack([x,clr[:,0]]),i,33) # one extra surface congener log ratio
 mur,sdr,alpha=nested_ridge(i)
 records.append((int(z[i]),y[i],mu0,mu1,mur,sdr,alpha,sd,df))
arr=np.array(records,dtype=float)
lines=['H4 FULL AUDIT | 16 paired zones | source workbook authorised_workbook.xlsx','All predictors available from 0–20 cm; no lower-depth leakage.','Models: A log-total OLS; B log-total + one surface congener CLR coordinate; C log-total + full 11-signal CLR ridge, alpha nested-LOO selected.','Model C predictive SD is heuristic and NOT used for calibrated probabilities.','']
for j,name in [(2,'A: total-only'),(3,'B: total + one CLR coordinate'),(4,'C: total + 11 CLR ridge')]:
 pred=arr[:,j];lines.append(f'{name}: LOOCV R2={r2_score(y,pred):.4f}; MAE={np.mean(abs(y-pred)):.4f}; RMSE={np.sqrt(np.mean((y-pred)**2)):.4f}')
lines.append('')
for T in thrs:
 truth=(10**y>T).astype(float);pa=[];pb=[]
 for i in range(n):
  pa.append(ols_prob(x[:,None],i,T)[1]);pb.append(ols_prob(np.column_stack([x,clr[:,0]]),i,T)[1])
 pa=np.array(pa);pb=np.array(pb)
 lines.append(f'T={T}: Brier A={np.mean((pa-truth)**2):.4f}, B={np.mean((pb-truth)**2):.4f}; FN at p>=0.5 A={sum((pa<.5)&(truth==1))}, B={sum((pb<.5)&(truth==1))}; mean B-A squared loss={np.mean((pb-truth)**2-(pa-truth)**2):+.4f}')
lines.append('')
# Realistic surface-only prioritization of unexpected upward anomalies (lower > upper) with LOOCV residual-based risk: can not claim safety.
ratio=10**(y-x);anomaly=ratio>1
lines.append('Observed lower > upper: '+str([int(z[i]) for i in np.where(anomaly)[0]]))
lines.append('Model C nested alpha selections: '+str([int(v) for v in arr[:,6]]))
lines.append('Critical distinction: compositional fingerprint stability requires both depths; it is NOT a surface-only predictive input.')
lines.append('H4 must be supported by out-of-sample gains over baseline; complexity or posterior simulation cannot establish this.')
lines.append('Small n and selected-zone bias prevent site-wide claims and proof of fewer required samples.')
with open(O/'PCB_H4_complete_audit.txt','w') as f:f.write('\n'.join(lines)+'\n')
with open(O/'PCB_H4_zone_predictions.csv','w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['Zone','Observed_log10_lower','LOO_total_only','LOO_total_plus_single_CLR','LOO_total_plus_full_CLR_ridge','Nested_ridge_alpha']);wr.writerows([[int(r[0]),*r[1:5],int(r[6])] for r in records])
print('\n'.join(lines))
