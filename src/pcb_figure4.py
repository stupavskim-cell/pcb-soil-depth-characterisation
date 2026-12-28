"""Regenerate Figure 4 from the authorized paired-zone output, including the exact permutation stream."""
import argparse,csv,os
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata, gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
r=list(csv.DictReader(open(a.data))); z=np.array([int(q['Zone']) for q in r]); x=np.array([float(q['TotalPCB_0_20_mgkg']) for q in r]);y=np.array([float(q['TotalPCB_20_40_mgkg']) for q in r]); js=np.array([float(q['Congener_JensenShannon_distance']) for q in r]); signed=np.log10(y/x); delta=np.abs(signed); n=len(z); assert n==16
rng=np.random.default_rng(12093)
for _ in range(5000): rng.integers(n,size=n)
# Match scipy.spearmanr's statistic and floating-point comparison in the archived primary audit.
obs=spearmanr(delta,js).statistic
null=np.array([spearmanr(delta,rng.permutation(js)).statistic for _ in range(20000)])
pv=(1+np.count_nonzero(np.abs(null)>=abs(obs)))/(len(null)+1)
assert round(pv,4)==.6617,(obs,pv)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#acb9c3','axes.labelcolor':'#243b51','xtick.color':'#243b51','ytick.color':'#243b51','svg.fonttype':'path','svg.hashsalt':'pcb-soil-release-v1','pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(12.445,7.585)); fig.subplots_adjust(left=.085,right=.965,top=.79,bottom=.18,wspace=.25)
fig.text(.065,.92,'Do stronger concentration contrasts imply fingerprint divergence?',fontsize=19,weight='bold',color='#142d43')
fig.text(.065,.855,'A  Cross-layer chemical contrast map',color='#516c81',fontsize=12,weight='bold')
fig.text(.555,.855,'B  Two-sided permutation test',color='#516c81',fontsize=12,weight='bold')
ax=axs[0]; ax.set_axisbelow(True); ax.grid(alpha=.16); ax.axvline(0,c='#65798a',ls='--',lw=1.2);ax.axhline(np.median(js),c='#7593a8',ls=':',lw=1.2)
ax.scatter(signed,js,s=45+235*delta,c=np.where(signed>0,'#e47c50','#269c9a'),edgecolors='white',linewidths=.8,alpha=.95)
for i in range(n):
 if z[i] in [8,13,16,18,19,20]:ax.annotate(str(z[i]),(signed[i],js[i]),xytext=(6,5),textcoords='offset points',fontsize=10,weight='bold',color='#142d43')
ax.set(xlim=(-.92,.42),ylim=(0,.215),xlabel=r'Signed log$_{10}$ depth/surface concentration ratio',ylabel='Congener-profile Jensen–Shannon distance')
ax.text(-.88,.203,'LOWER CONCENTRATION AT DEPTH',color='#168b88',fontsize=9,weight='bold');ax.text(.015,.203,'DEEPER ENRICHMENT',color='#d46538',fontsize=9,weight='bold')
ax=axs[1];g=np.linspace(-.88,.88,700);dens=gaussian_kde(null)(g)
ax.set_axisbelow(True);ax.grid(alpha=.16);ax.fill_between(g,0,dens,color='#c5d7e4',alpha=.8);ax.fill_between(g,0,dens,where=abs(g)>=abs(obs),color='#759cba',alpha=.85);ax.plot(g,dens,color='#28618b',lw=2)
for v in [-abs(obs),abs(obs)]:ax.axvline(v,color='#df733d',lw=1.7,ls='--' if v<0 else '-')
ax.set(xlim=(-.88,.88),ylim=(0,max(dens)*1.18),xlabel=r'Spearman $\rho$ under permutation of JSD',ylabel='Permutation density')
ax.text(.97,.96,f'Observed $\\rho$ = {obs:.3f}\nPermutation p = {pv:.4f}\nn = {n}; 20,000 permutations',ha='right',va='top',transform=ax.transAxes,fontsize=11,bbox=dict(boxstyle='round,pad=.45',fc='white',ec='#c9d4de'))
fig.text(.065,.085,'A: point size denotes absolute concentration contrast; dotted horizontal line = median JSD.',color='#516c81',fontsize=10)
fig.text(.065,.052,'B: test uses absolute log-ratio; shaded tails show the two-sided reference region. No inference of statistical independence.',color='#516c81',fontsize=10)
os.environ.setdefault('SOURCE_DATE_EPOCH','1798329600')
for ext in ['png','pdf','svg','tif']:
 kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tif' else {}
 if ext=='pdf':kw['metadata']={'Creator':'PCB soil analysis','CreationDate':None,'ModDate':None}
 if ext=='svg':kw['metadata']={'Date':None,'Creator':'PCB soil analysis'}
 fig.savefig(a.output/f'Figure_4.{ext}',dpi=500 if ext=='tif' else 200,**kw)
print(f'Figure 4: rho={obs:.12f}; p={pv:.12f}; extreme={np.count_nonzero(np.abs(null)>=abs(obs))}')
