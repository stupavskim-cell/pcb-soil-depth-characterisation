"""Reviewer sensitivity: alternate concentration endpoints and concentration-stratified pairing.
Input: authorized original workbook. No confidential row data written to aggregate output.
"""
import sys,itertools,json
from pathlib import Path
import openpyxl,numpy as np
from scipy.stats import wilcoxon,spearmanr,t
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression
w=openpyxl.load_workbook(sys.argv[1],data_only=True,read_only=True)
a=list(w.worksheets[0].values)
def val(v):
 if isinstance(v,(int,float)): return float(v)
 s=str(v).strip().replace(',','.')
 return 0. if s.startswith('<') else float(s.split('±')[0])
def rows(start,end,cols):
 return {int(r[2]):np.array([val(r[c]) for c in cols]) for r in a[start:end] if isinstance(r[2],(int,float))}
u=rows(9,37,[3,4]);d=rows(83,100,[3,4]);cu=rows(45,73,range(3,14));cd=rows(108,125,range(3,14))
z=np.array(sorted(set(u)&set(d)&set(cu)&set(cd))); assert list(z)==list(range(5,21));U=np.array([u[i] for i in z]);D=np.array([d[i] for i in z]);C=np.array([cu[i] for i in z]);E=np.array([cd[i] for i in z])
assert np.all(U>0) and np.all(D>0);assert D[z==18,0][0]==1238
P=C/C.sum(axis=1,keepdims=True);Q=E/E.sum(axis=1,keepdims=True)
M=np.array([[jensenshannon(p,q) for q in Q] for p in P]);js=np.diag(M)
summary=[]
for label,x,y in [('Total PCB',U[:,0],D[:,0]),('reported Sigma7',U[:,1],D[:,1]),('sum 11 analytical signals (zero for censored)',C.sum(axis=1),E.sum(axis=1))]:
 r=y/x; X=np.log10(x);Y=np.log10(y);pred=np.zeros(len(z)); lo=np.zeros(len(z));hi=lo.copy()
 for i in range(len(z)):
  mask=np.arange(len(z))!=i;xx=X[mask];yy=Y[mask]
  fit=LinearRegression().fit(xx[:,None],yy); mu=fit.predict([[X[i]]])[0];pred[i]=mu
  se=np.sqrt(np.sum((yy-fit.predict(xx[:,None]))**2)/(len(xx)-2))*np.sqrt(1+1/len(xx)+(X[i]-xx.mean())**2/np.sum((xx-xx.mean())**2))
  q=t.ppf(.95,len(xx)-2);lo[i]=10**(mu-q*se);hi[i]=10**(mu+q*se)
 print(label, 'median',np.median(r),'deeper',z[r>1].tolist(),'equal',z[r==1].tolist(),'Wilcoxon raw and log',wilcoxon(x,y).pvalue,wilcoxon(X,Y).pvalue,'Spearman depth',spearmanr(x,y).statistic,'LOO R2',r2_score(Y,pred),'MAE',np.mean(abs(Y-pred)),'90% interval coverage',sum((y>=lo)&(y<=hi)),'median factor',np.median(hi/lo),'abs log ratio vs JSD',spearmanr(abs(np.log10(r)),js).statistic)
 summary.append(dict(endpoint=label,median_ratio=float(np.median(r)),deeper_zones=z[r>1].tolist(),tied_zones=z[r==1].tolist(),wilcoxon_raw=float(wilcoxon(x,y).pvalue),wilcoxon_log=float(wilcoxon(X,Y).pvalue),spearman_depth=float(spearmanr(x,y).statistic),LOOCV_R2=float(r2_score(Y,pred)),LOOCV_MAE=float(np.mean(abs(Y-pred))),coverage=int(sum((y>=lo)&(y<=hi))),median_interval_ratio=float(np.median(hi/lo)),spearman_contrast_JSD=float(spearmanr(abs(np.log10(r)),js).statistic)))
# paired labels vs random lower IDs *within blocks of surface Total PCB rank*.
# Group independently of fingerprint, define from upper layer only.
order=np.argsort(U[:,0],kind='stable')
blocks=np.array_split(order,4)
sums=[]
for b in blocks:
 sums.append(np.array([np.sum(M[b,np.array(p)]) for p in itertools.permutations(b)]))
acc=np.array([0.])
for s in sums:acc=(acc[:,None]+s[None,:]).ravel()
dist=acc/len(z)
obs=js.mean()
print('Exact rank-block permutation, four blocks of 4:',len(dist),'matched mean',obs,'null mean',dist.mean(), 'exact one-sided p',np.mean(dist<=obs+1e-12))
print('blocks',[[int(z[j]) for j in b] for b in blocks])
# stratified 2 blocks (median split), Monte Carlo, 20k
rng=np.random.default_rng(20261227);blocks2=np.array_split(order,2);b=np.arange(len(z));dist2=[]
for k in range(20000):
 p=b.copy()
 for group in blocks2:p[group]=rng.permutation(group)
 dist2.append(M[b,p].mean())
print('2 blocks of 8 MC',np.mean(dist2),'p',(1+np.sum(np.array(dist2)<=obs+1e-12))/20001)

record=dict(endpoints=summary,exact_pairing=dict(n_assignments=len(dist),matched_mean=float(obs),null_mean=float(dist.mean()),p=float(np.mean(dist<=obs+1e-12)),n_at_least_as_similar=int(np.count_nonzero(dist<=obs+1e-12)),blocks=[[int(z[j]) for j in b] for b in blocks]))
if len(sys.argv)>2:
 Path(sys.argv[2]).write_text(json.dumps(record,indent=2)+'\n')
