from input_loader import WORK
import csv,numpy as np
from scipy.stats import t,binomtest
from sklearn.metrics import brier_score_loss
from pathlib import Path
p=WORK;r=list(csv.DictReader(open(p/'PCB_paired_zone_results.csv')))
z=np.array([int(a['Zone']) for a in r]);x=np.array([float(a['TotalPCB_0_20_mgkg']) for a in r]);y=np.array([float(a['TotalPCB_20_40_mgkg']) for a in r]);X=np.log10(x);Y=np.log10(y);n=len(x)
# independent held-out t predictive distribution, proper small sample parameter uncertainty
mu=[];sc=[];df=[]
for i in range(n):
 m=np.arange(n)!=i; A=np.column_stack([np.ones(n-1),X[m]]); b=np.linalg.lstsq(A,Y[m],rcond=None)[0];s2=np.sum((Y[m]-A@b)**2)/(n-3);xi=np.array([1,X[i]]);se=np.sqrt(s2*(1+xi@np.linalg.inv(A.T@A)@xi));mu.append(xi@b);sc.append(se);df.append(n-3)
mu=np.array(mu);sc=np.array(sc);df=np.array(df);actual=np.array([float(a['LOO_predicted_lower_mgkg']) for a in r]);assert np.allclose(10**mu,actual)
ths=[2.1,33,100,500,1000];lines=['# Independent decision-oriented audit of PCB surface screening','Input: 16 zone-level paired composites; thresholds are illustrative, NOT statutory limits.','LOO predictive probabilities calculated from Student-t regression, each zone excluded from its own fit. No test-set tuning.','']
lines.append('## Threshold screening performance')
lines.append('Threshold | positives lower | surface TP FP FN TN | LOO model Brier | surface deterministic Brier | LOO model positive classifications at p>=0.5 (TP FP FN TN)')
for T in ths:
 target=(y>T).astype(int);surface=(x>T).astype(int);probs=t.sf((np.log10(T)-mu)/sc,df=n-3);pred=(probs>=.5).astype(int)
 def conf(q):return tuple(int(np.sum((q==u)&(target==v))) for u,v in [(1,1),(1,0),(0,1),(0,0)])
 lines.append(f'{T:g} | {target.sum()} | {conf(surface)} | {brier_score_loss(target,probs):.4f} | {brier_score_loss(target,surface):.4f} | {conf(pred)}')
lines.append('\n## Predictive interval calibration (fully held out)')
for level in [.5,.8,.9,.95]:
 q=t.ppf((1+level)/2,n-3);low=10**(mu-q*sc);high=10**(mu+q*sc);inside=(y>=low)&(y<=high);width=np.median(high/low)
 lines.append(f'{level:.0%} nominal: {inside.sum()}/{n} observed coverage, median upper/lower width ratio {width:.1f}x; misses {z[~inside].tolist()}')
lines.append('\n## Uncertainty and generalization')
for T in [33,100,1000]:
 target=(y>T).astype(int);surface=(x>T).astype(int);errors=np.sum(surface!=target); ci=binomtest(errors,n).proportion_ci(confidence_level=.95,method='exact');lines.append(f'T={T}: observed surface discordance {errors}/{n}; exact binomial 95% CI [{ci.low:.3f},{ci.high:.3f}] (assumes sampled zones are exchangeable; NOT a site-wide prevalence interval).')
lines.append('\n## Interpretation')
lines.append('LOO Student-t intervals account for regression parameter and residual uncertainty, but not laboratory measurement error or zone selection. Probability thresholds and any decision utility require explicit costs. Comparing Brier scores on 16 observations is exploratory, and a single threshold can be unstable. Bayesian posterior is not necessary to demonstrate the critical accuracy-vs-decision gap. Do not treat 16 leave-one-out fits as 16 independent external validation studies.')
(p/'PCB_new_decision_audit.txt').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
