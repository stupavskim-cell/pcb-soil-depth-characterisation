from input_loader import WORK, load_input
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from pathlib import Path
a=load_input()
def parse(v):
 if isinstance(v,(float,int)):return float(v),np.nan
 if not isinstance(v,str):return np.nan,np.nan
 s=v.replace(',','.').split('±')
 try:return float(s[0]),float(s[1]) if len(s)>1 else np.nan
 except:return np.nan,np.nan
surf={int(r[2]):parse(r[3]) for r in a[9:37] if isinstance(r[2],(float,int))}
deep={int(r[2]):parse(r[3]) for r in a[83:100] if isinstance(r[2],(float,int))}
z=sorted(set(surf)&set(deep)); x=np.array([surf[i][0] for i in z]);y=np.array([deep[i][0] for i in z]); ux=np.array([surf[i][1] for i in z]);uy=np.array([deep[i][1] for i in z]);
assert len(z)==16 and y[z.index(18)]==1238
lx=np.log10(x);ly=np.log10(y);center=lx.mean();sx=ux/(2*x*np.log(10));sy=uy/(2*y*np.log(10));
assert np.isfinite(sx).all() and np.isfinite(sy).all()
# Approximate errors-in-variables likelihood after integrating true x under locally flat latent log-x distribution.
# This is not a full hierarchical latent-X model. Priors fixed before data fitting.
def lp(p,xx=lx,yy=ly,sxx=sx,syy=sy,scale=1.):
 alpha,beta,lsig=p;sig=np.exp(lsig)
 if not -4<alpha<7 or not -4<beta<5 or not -8<lsig<2:return -np.inf
 var=sig**2+(scale*syy)**2+(beta*scale*sxx)**2
 mu=alpha+beta*(xx-center)
 # fixed normal priors alpha~N(2,3), beta~N(0,2), half-normal sigma scale 1.0 with Jacobian
 return np.sum(norm.logpdf(yy,mu,np.sqrt(var)))+norm.logpdf(alpha,2,3)+norm.logpdf(beta,0,2)-sig**2/2+lsig

def sample(seed,scale=1.,iters=16000,burn=4000):
 rng=np.random.default_rng(seed); p=np.array([np.mean(ly),1.,np.log(.35)]);cur=lp(p,scale=scale);out=[];accept=0
 steps=np.array([.12,.12,.12])
 for j in range(iters):
  q=p+rng.normal(size=3)*steps;v=lp(q,scale=scale)
  if np.log(rng.random())<v-cur:p=q;cur=v;accept+=1
  if j>=burn and j%4==0:out.append(p.copy())
 return np.array(out),accept/iters
chains=[];rates=[]
for seed in [110,220,330,440]:
 a,r=sample(seed);chains.append(a);rates.append(r)
post=np.concatenate(chains);rng=np.random.default_rng(1207)
# split-chain convergence: basic Gelman Rubin Rhat and ESS lag-sum heuristic
C=np.stack(chains); m,n,d=C.shape
within=C.var(axis=1,ddof=1).mean(axis=0);between=n*C.mean(axis=1).var(axis=0,ddof=1);rhat=np.sqrt(((n-1)/n*within+between/n)/within)
qs=np.quantile(post,[.025,.5,.975],axis=0)
# Posterior predictive check: probability new lower layer > measured upper at each site; residual variability included.
ix=rng.choice(len(post),size=20000,replace=True);draw=post[ix];mu=draw[:,0,None]+draw[:,1,None]*(lx[None,:]-center)
sig=np.exp(draw[:,2,None]);prob=np.mean(norm.sf((lx[None,:]-mu)/np.sqrt(sig**2+sy[None,:]**2+(draw[:,1,None]*sx[None,:])**2)),axis=0)
# Actual sampled response posterior predictive intervals (in-sample, not CV).
pp=mu+rng.normal(size=mu.shape)*np.sqrt(sig**2+sy[None,:]**2+(draw[:,1,None]*sx[None,:])**2)
lo,hi=np.quantile(pp,[.05,.95],axis=0);cover=((ly>=lo)&(ly<=hi)).sum()
# prior measurement-error sensitivity: fit separate posterior with U=0, and U doubled (k=2 fixed).
variants={}
for sc in [0.,2.]:
 cc=[]
 for seed in [555,666]:
  ar,_=sample(seed,scale=sc,iters=10000,burn=3000);cc.append(ar)
 v=np.concatenate(cc);variants[sc]=np.quantile(v[:,1],[.025,.5,.975])
lines=['PHASE 6: Bayesian measurement-error-aware sensitivity, historical 2019 PCB soil','Input: original authorised_workbook.xlsx; 16 paired zones 5–20; zone 18 lower=1238 mg/kg.','Model: log10(lower) ~ Normal(alpha+beta*(log10(upper)-center), sqrt(sigma_resid^2+sigma_y^2+beta^2*sigma_x^2)).','This is an approximate marginal errors-in-variables model under locally flat latent log10 upper prior; NOT a fully joint latent concentration hierarchical model.','Reported expanded U divided by 2, converted to log10 by delta method; independent normal measurement errors ASSUMED, not verified.','Fixed priors: alpha Normal(2,3), beta Normal(0,2), residual sigma HalfNormal(1).','Four random-walk Metropolis chains, 16000 iterations each, first 4000 burn, thinning 4; basic Rhat only, no formal full diagnostic suite.','',f'Chain acceptance rates: {rates}; Rhat(alpha,beta,log_sigma)={rhat.tolist()}',f'Posterior alpha 2.5/50/97.5%={qs[:,0].tolist()}',f'Posterior beta 2.5/50/97.5%={qs[:,1].tolist()}',f'Posterior residual sigma log10 2.5/50/97.5%={np.exp(qs[:,2]).tolist()}',f'In-sample 90% posterior predictive coverage {cover}/{len(z)}; NOT leave-one-out validated.',f'Posterior predictive probabilities lower>upper for each zone (new conditional response, not probability that observed true pair has lower>upper): '+', '.join(f'{k}:{p:.3f}' for k,p in zip(z,prob)),'','Measurement error sensitivity slope posterior 2.5/50/97.5%:']
for sc,v in variants.items():lines.append(f'U scale={sc:g}: {v.tolist()}')
lines+=['','CRITICAL: No claim of improved prediction until independently compared using fully refit LOO and proper interval scores.','The 16 zones exclude hotspot zones 21–28; targeted boreholes cannot be pooled as random zones.','Posterior draws do not add independent observations.','Next: full latent-variable model with appropriate prior for x and rigorous predictive LOO; consider common-mode laboratory error and site selection.']
p=Path(WORK/'PCB_phase6_bayesian_EIV_results.txt');p.write_text('\n'.join(lines),encoding='utf8');print('\n'.join(lines[:15]))
