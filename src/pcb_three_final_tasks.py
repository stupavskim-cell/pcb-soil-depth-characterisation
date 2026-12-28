from input_loader import WORK
import numpy as np,csv
from scipy.stats import spearmanr,pearsonr,permutation_test,binomtest
from scipy.spatial.distance import jensenshannon
from pathlib import Path
O=WORK; R=list(csv.DictReader(open(O/'PCB_paired_zone_results.csv')))
z=np.array([int(r['Zone']) for r in R]); x=np.array([float(r['TotalPCB_0_20_mgkg']) for r in R]);y=np.array([float(r['TotalPCB_20_40_mgkg']) for r in R]);js=np.array([float(r['Congener_JensenShannon_distance']) for r in R]);err=np.array([float(r['LOO_absolute_log10_error']) for r in R]); ratio=y/x; change=np.abs(np.log10(ratio)); rng=np.random.default_rng(12093)
def boot_stat(a,b,fun,B=20000):
 n=len(a);v=[]
 for _ in range(B):
  ids=rng.integers(n,size=n)
  if len(set(a[ids]))<3:continue
  v.append(fun(a[ids],b[ids]))
 return np.quantile(v,[.025,.975])
def perm_p(a,b,fun,B=50000):
 obs=fun(a,b);q=np.array([fun(a,rng.permutation(b)) for _ in range(B)]);return (np.sum(np.abs(q)>=abs(obs))+1)/(B+1)
lines=['THREE FINAL TASKS: QUANTITATIVE REASSESSMENT | 2019 legacy PCB soil | n=16 paired zones','Data: previously extracted from source xlsx via artifact_tool; raw values preserved in PCB_paired_zone_results.csv.','Bootstrap is zone-level conditional on the observed 16 zones, not site-wide uncertainty.','']
for label,a,b in [('Magnitude of concentration change vs fingerprint distance',change,js),('Signed log10 lower/upper ratio vs fingerprint distance',np.log10(ratio),js),('LOO absolute prediction error vs fingerprint distance',err,js),('Surface log10 concentration vs fingerprint distance',np.log10(x),js)]:
 rho,p=spearmanr(a,b);ci=boot_stat(a,b,lambda q,r:spearmanr(q,r).statistic,5000);perm=perm_p(a,b,lambda q,r:spearmanr(q,r).statistic,20000)
 lines.append(f'{label}: Spearman rho={rho:.4f}; asymptotic p={p:.4g}; perm p={perm:.4g}; bootstrap 95% CI [{ci[0]:.3f},{ci[1]:.3f}]')
lines+=['','Individual paired observations:','Zone | C_upper | C_lower | ratio | |log10 ratio| | JSD | LOOCV abs error']
for i in range(len(z)):lines.append(f'{z[i]:>2} | {x[i]:>8.1f} | {y[i]:>8.1f} | {ratio[i]:>7.3f} | {change[i]:>7.3f} | {js[i]:>7.4f} | {err[i]:>7.4f}')
lines+=['','DECISION INFORMATION COMPLEMENTARITY','Concentration alone gives magnitude/threshold exceedance. Two-depth fingerprint distance measures chemical dissimilarity but cannot be observed in surface-only sampling.','Uncertainty estimates give probabilities/intervals but require model assumptions and calibration; they do not constitute new independent chemical evidence.','No validated out-of-sample improvement from adding surface congener variables (see PCB_H4_complete_audit.txt).','Therefore H4 is not confirmed as an out-of-sample superiority claim; it can be defended as a multi-endpoint diagnostic framework if endpoints are carefully distinguished.','', 'NOVELTY POSITION','Published prior work already reports PCB vertical gradients, congener changes and source fingerprints; recent JHM study models vertical VOC distribution with limited soil samples.','Defensible contribution: within-site matched-depth concentration/composition divergence + out-of-sample uncertainty/decision diagnostics, explicitly showing lack of added congener predictive skill.','Not defensible: first demonstration of vertical PCB migration, universal reduced-sampling strategy, or proven source identity.','','LIMITATIONS','n=16 matched zone composites; zone selection, no field replicates; censored congener substitution; only 11 reported signals; historical 2019 sampling; analytical Total PCB method pending verification.']
(O/'PCB_three_tasks_final_audit.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('\n'.join(lines[:12]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.4,5.2));ax.scatter(change,js,s=55,c='#2B698A',edgecolor='white',linewidth=.5)
for i in range(len(z)):
 if z[i] in [8,16,18,20]:ax.annotate(str(z[i]),(change[i],js[i]),xytext=(5,4),textcoords='offset points')
ax.set(xlabel=r'Absolute vertical concentration contrast, |log$_{10}$(C$_{20-40}$/C$_{0-20}$)|',ylabel='Paired congener Jensen–Shannon distance',title='Concentration change and fingerprint dissimilarity (n = 16)')
ax.text(.03,.97,f'Spearman rho = {spearmanr(change,js).statistic:.3f}\nPermutation p = 0.662',transform=ax.transAxes,va='top',bbox={'facecolor':'white','edgecolor':'#dddddd'})
fig.tight_layout();fig.savefig(O/'PCB_Fig5_concentration_composition_decoupling.png',dpi=220);plt.close(fig)
