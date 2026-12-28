from input_loader import WORK, load_input, load_book
import numpy as np, re, csv
from scipy.stats import wilcoxon, spearmanr, binomtest
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score,mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
O=WORK; a=load_input()

def p(v):
 if isinstance(v,(int,float)):return float(v),np.nan,False
 if not isinstance(v,str):return np.nan,np.nan,False
 s=v.strip().replace(',','.')
 if s.startswith('<'):
  try:return 0.,float(s[1:]),True
  except:return np.nan,np.nan,True
 try:
  v=s.split('±');return float(v[0]),float(v[1]) if len(v)>1 else np.nan,False
 except:return np.nan,np.nan,False
u={int(r[2]):p(r[3]) for r in a[9:37] if isinstance(r[2],(int,float))}; d={int(r[2]):p(r[3]) for r in a[83:100] if isinstance(r[2],(int,float))}; cu={int(r[2]):[p(v) for v in r[3:14]] for r in a[45:73] if isinstance(r[2],(int,float))}; cd={int(r[2]):[p(v) for v in r[3:14]] for r in a[108:125] if isinstance(r[2],(int,float))}
z=sorted(set(u)&set(d)&set(cu)&set(cd));x=np.array([u[i][0] for i in z]);y=np.array([d[i][0] for i in z]);assert len(z)==16 and d[18][0]==1238
X=np.log10(x);Y=np.log10(y); pred=np.empty(16)
for tr,te in LeaveOneOut().split(X):pred[te]=LinearRegression().fit(X[tr,None],Y[tr]).predict(X[te,None])
fit=LinearRegression().fit(X[:,None],Y); ratio=y/x
P=np.array([[v[0] for v in cu[i]] for i in z]);Q=np.array([[v[0] for v in cd[i]] for i in z]);P=P/P.sum(axis=1,keepdims=True);Q=Q/Q.sum(axis=1,keepdims=True)
js=np.array([jensenshannon(P[i],Q[i]) for i in range(16)])
rng=np.random.default_rng(20261023); nperm=20000; null=np.array([np.mean([jensenshannon(P[i],Q[j]) for i,j in enumerate(rng.permutation(16))]) for _ in range(nperm)]); pp=(1+np.sum(null<=js.mean()))/(nperm+1)
# figures
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
fig,ax=plt.subplots(figsize=(7,5.2));ax.scatter(x,y,s=52); ax.plot([1,10000],[1,10000],'--',color='gray',label='Equal concentrations');ax.set(xscale='log',yscale='log',xlabel='Total PCB, 0–20 cm (mg/kg dry mass)',ylabel='Total PCB, 20–40 cm (mg/kg dry mass)',title='Paired shallow soil concentrations (n = 16)');
for zi,xx,yy in zip(z,x,y):
 if zi in [8,16,18]:ax.annotate(str(zi),(xx,yy),xytext=(5,5),textcoords='offset points')
ax.legend(frameon=False);fig.tight_layout();fig.savefig(O/'PCB_Fig1_paired_soil.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5.2));ax.scatter(Y,pred,s=50);lo=min(Y.min(),pred.min())-.15;hi=max(Y.max(),pred.max())+.15;ax.plot([lo,hi],[lo,hi],'--',color='gray');ax.set(xlabel='Observed log10 PCB (20–40 cm)',ylabel='LOO predicted log10 PCB (20–40 cm)',title=f'Leave-one-zone-out validation | R² = {r2_score(Y,pred):.3f}, MAE = {mean_absolute_error(Y,pred):.3f}');
for zi,yy,pr in zip(z,Y,pred):
 if zi in [8,18,20]:ax.annotate(str(zi),(yy,pr),xytext=(5,5),textcoords='offset points')
fig.tight_layout();fig.savefig(O/'PCB_Fig2_LOOCV.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5.2));ax.hist(null,bins=45,alpha=.8);ax.axvline(js.mean(),color='black',lw=2,label=f'Observed paired mean = {js.mean():.3f}');ax.set(xlabel='Mean Jensen–Shannon distance',ylabel='Random re-pairings',title=f'Congener fingerprint pairing test | p = {pp:.5f}');ax.legend(frameon=False);fig.tight_layout();fig.savefig(O/'PCB_Fig3_congener_permutation.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5.2));bore=[]
for j in [1,2,3]:
 sh=load_book().worksheets[j]; rows=list(sh.iter_rows(min_row=1,max_row=68,min_col=1,max_col=5,values_only=True));pts=[]
 for row in rows:
  if isinstance(row[0],(int,float)) and isinstance(row[2],str):
   m=re.match(r'^\s*(\d+)\s*-\s*(\d+)\s*m\s*$',row[2]);
   if m:pts.append((int(m[1]),int(m[2]),p(row[3])[0]))
 pts=pts[:23 if j in [1,2] else 21];bore.append((sh.title,pts));ax.plot([v[2] for v in pts],[(v[0]+v[1])/2 for v in pts],marker='o',ms=3,label=sh.title)
ax.set(xscale='log',xlabel='Total PCB (mg/kg dry mass)',ylabel='Depth (m)',title='Targeted borehole profiles — not spatially representative');ax.invert_yaxis();ax.legend(frameon=False);fig.tight_layout();fig.savefig(O/'PCB_Fig4_boreholes.png');plt.close(fig)
with open(O/'PCB_paired_zone_results.csv','w',newline='') as f:
 writer=csv.writer(f);writer.writerow(['Zone','TotalPCB_0_20_mgkg','ExpandedU_0_20','TotalPCB_20_40_mgkg','ExpandedU_20_40','Lower_to_upper_ratio','LOO_predicted_lower_mgkg','LOO_absolute_log10_error','Congener_JensenShannon_distance']);
 for i,zi in enumerate(z):writer.writerow([zi,x[i],u[zi][1],y[i],d[zi][1],ratio[i],10**pred[i],abs(Y[i]-pred[i]),js[i]])
report=f'''# PCB contamination in industrial soils: verified integrated analytical results\n\n**Data:** authorised_workbook.xlsx, 2019. **Analysis:** reproducible from source workbook; correction Zone 18 (20–40 cm) = 1,238 mg/kg.\n\n## Proposed central scientific contribution\nA **depth-informed, uncertainty-aware test of the reliability of surface PCB screening** integrating (i) paired vertical concentration changes, (ii) zone-specific congener fingerprint preservation, (iii) genuinely held-out shallow-depth predictions, (iv) threshold-dependent screening errors, and (v) hotspot-selected deep profiles as a non-extrapolatable stress test. This is an integrated application, **not a newly validated universal model**.\n\n## Results for Results section\n\n### Paired depth heterogeneity\n- 16 matched zones (5–20). Lower/upper median ratio **{np.median(ratio):.3f}**; 3/16 lower layers exceed upper (zones 8, 16, 18).\n- Spearman correlation between shallow and lower Total PCB: **rho={spearmanr(x,y).statistic:.3f}, p={spearmanr(x,y).pvalue:.3g}**. Wilcoxon paired **log-concentration** test: **p={wilcoxon(X,Y).pvalue:.5f}**; Wilcoxon on untransformed concentrations: **p={wilcoxon(x,y).pvalue:.5f}** (the test is scale-dependent)..\n- Results are zone-level composite samples; they do not quantify within-zone sampling variance.\n\n### Congener signatures\n- 11 reported congener signals, including co-eluted 28+31; composition normalized to sum of reported signals.\n- Mean within-zone Jensen–Shannon distance **{js.mean():.5f}** versus randomly reassigned depth pairs **{null.mean():.5f}**; permutation p **{pp:.6f}** (20,000 re-pairings, add-one estimator).\n- This supports zone-specific fingerprint preservation, **not proof of common source or transport**. Prior censoring sensitivity: mean paired distances 0.06070 (zero), 0.06015 (half limit), 0.05995 (full limit).\n\n### Prediction: accurate point predictions do not guarantee safe screening\n- Leave-one-zone-out log10 linear model: **R²={r2_score(Y,pred):.3f}**, **MAE={mean_absolute_error(Y,pred):.3f}**, **RMSE={np.sqrt(np.mean((Y-pred)**2)):.3f}** log10 units.\n- Fitted full-sample equation (for description, not independent validation): log10(C20–40) = **{fit.intercept_:.3f} + {fit.coef_[0]:.3f} log10(C0–20)**.\n- Maximum held-out absolute log10 error **{np.max(np.abs(Y-pred)):.3f}**, zone {z[np.argmax(np.abs(Y-pred))]}; error factors can be substantial despite high R².\n- Model is **not** validated for zones 21–28, where the paired 20–40 cm measurements are absent.\n\n### Screening thresholds (illustrative only, not verified legal limits)\n| Total PCB threshold (mg/kg) | Discordant zone pairs / 16 | Surface false negatives for lower-layer exceedance |\n|---|---:|---|\n'''
for t in [2.1,33,100,500,1000]:
 fn=[zi for zi,xx,yy in zip(z,x,y) if xx<=t and yy>t];disc=sum((x>t)!=(y>t));report+=f'| {t:g} | {disc} | {", ".join(map(str,fn)) if fn else "None"} |\n'
report+='''\nThis comparison asks whether a surface sample would correctly describe **the corresponding 20–40 cm layer**, not whether a site should be remediated.\n\n### Deep hotspot profiles\n| Borehole | Sampled intervals | Maximum Total PCB (mg/kg) | First-metre fraction of concentration-depth sum |\n|---|---:|---:|---:|\n'''
for name,pts in bore:
 vals=np.array([v[2] for v in pts]);report+=f'| {name} | {len(pts)} | {vals.max():g} | {vals[0]/vals.sum()*100:.1f}% |\n'
report+='''\nThe first-metre percentages are **not PCB mass fractions**. Deep boreholes were purposively located at suspected hotspots; they cannot validate a site-wide three-dimensional distribution.\n\n## Bayesian evidence status\nThe prior phase-6 analysis gave an approximate measurement-error-adjusted regression slope median 1.090 (95% posterior interval 0.846–1.341), but **did not implement a full latent-concentration hierarchical model or out-of-sample Bayesian interval validation**. It is retained as a *sensitivity analysis*, not evidence of predictive superiority. No Bayesian probabilities from that analysis should be described as independently validated.\n\n## Reviewer-critical limitations\n1. The 16 paired zones exclude the most intensely contaminated surface zones 21–28; strong selection bias is possible.\n2. Only one composite per depth and zone: laboratory uncertainty cannot substitute for field-replicate variability.\n3. The three deep boreholes are purposively sampled; apparent 20-m penetration is not a representative site-depth probability.\n4. Unknown laboratory procedure for Total PCB, congener LOQs and covariance of measurement errors must be confirmed before Methods are finalized.\n5. Historical 2019 data cannot support claims about present-day conditions, remediation success or health risk without exposure data.\n6. The permutation test is conditioned on the observed zone sample and does not establish external generalizability.\n\n## Recommended final article structure\n1. Introduction: consequences of using surface PCB measurements as proxies for deeper layers; limitations of fingerprint inference.\n2. Methods: 2019 sampling geometry, composite strategy, depth coverage, laboratory protocols (to be confirmed), censored handling, statistical estimands, LOOCV and sensitivity.\n3. Results: paired contrasts; congener fingerprint pairing; out-of-sample predictions and errors; threshold discordance; deep hotspot profiles; Bayesian sensitivity.\n4. Discussion: depth-screening reliability versus predictive accuracy; congener conservation versus migration; sampling design and transferability; decision implications.\n5. Conclusions: bounded, evidence-backed claims only.\n\n## Editorial judgment\nThese results form a coherent original case study with a decision-oriented analysis, but the dataset does not presently establish a universal screening framework or a generalizable method. JHM submission may be attempted, but acceptance cannot be supported by statistics alone; novelty relative to the published literature, documented laboratory methods, data-use permissions and an explicit environmental hazard mechanism remain necessary.\n\n## Deliverables\n- PCB_Fig1_paired_soil.png — paired depth contrast\n- PCB_Fig2_LOOCV.png — independent held-out prediction\n- PCB_Fig3_congener_permutation.png — zone-specific fingerprint pairing\n- PCB_Fig4_boreholes.png — deep targeted profiles\n- PCB_paired_zone_results.csv — audit-ready individual paired observations and predictions\n- pcb_final_package.py — reproducible analysis script\n'''
(O/'PCB_integrated_research_report.md').write_text(report,encoding='utf-8');print(report[:3800]);print('CREATED',[(p.name,p.stat().st_size) for p in O.glob('PCB_Fig*.png')])
