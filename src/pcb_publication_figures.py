"""Publication graphics, derived directly from the authorised workbook.
Run with PCB_INPUT set to the source workbook, or use run_all.py.
Figures 1,2,3,5,6 reproduce all plotted values; Figure 4 has its own script.
No coordinates or site identifiers are exported. Only figures intended for publication.
"""
from pathlib import Path
import os, re, argparse, json, itertools, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.stats import t
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import r2_score
from input_loader import load_input, load_book

parser=argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
a=parser.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
N="#142d43"; M="#516c81"; BLUE="#2175a5"; TEAL="#159890"; ORANGE="#e47742"; LIGHT="#bfd5e3"; RED="#b44954"; PALE="#dce7ed"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#acb9c3","axes.labelcolor":"#243b51","xtick.color":"#243b51","ytick.color":"#243b51","axes.titlecolor":N,"svg.fonttype":"none","svg.hashsalt":"pcb-soil-release-v1","pdf.fonttype":42,"savefig.facecolor":"white","figure.facecolor":"white"})
os.environ.setdefault("SOURCE_DATE_EPOCH","1798329600")

def value(v):
    if isinstance(v,(int,float)):return float(v),0.
    s=str(v).strip().replace(",",".")
    if s.startswith("<"):return 0.,0.
    sp=s.split("±")
    return float(sp[0]),float(sp[1]) if len(sp)>1 else 0.

rows=load_input()
u={int(r[2]):value(r[3]) for r in rows[9:37] if isinstance(r[2],(int,float))}
d={int(r[2]):value(r[3]) for r in rows[83:100] if isinstance(r[2],(int,float))}
cu={int(r[2]):np.array([value(k)[0] for k in r[3:14]]) for r in rows[45:73] if isinstance(r[2],(int,float))}
cd={int(r[2]):np.array([value(k)[0] for k in r[3:14]]) for r in rows[108:125] if isinstance(r[2],(int,float))}
z=np.array(sorted(set(u)&set(d)&set(cu)&set(cd)))
assert z.tolist()==list(range(5,21)) and d[18][0]==1238
x,ux=np.array([u[i] for i in z]).T; y,uy=np.array([d[i] for i in z]).T
ratio=y/x; logratio=np.log10(ratio); enrich=ratio>1
assert z[enrich].tolist()==[8,16,18]
P=np.array([cu[i] for i in z]);Q=np.array([cd[i] for i in z])
P/=P.sum(axis=1,keepdims=True);Q/=Q.sum(axis=1,keepdims=True)
D=np.array([[jensenshannon(p,q) for q in Q] for p in P]); js=np.diag(D)
rng=np.random.default_rng(20261023)
null=np.array([D[np.arange(16),rng.permutation(16)].mean() for _ in range(20000)])
p_perm=(1+sum(null<=js.mean()))/(len(null)+1)
blocks=np.array_split(np.argsort(x,kind="stable"),4)
block_sums=[np.array([D[b,np.array(p)].sum() for p in itertools.permutations(b)]) for b in blocks]
all_sums=np.array([0.])
for s in block_sums:all_sums=(all_sums[:,None]+s[None,:]).ravel()
dnull=all_sums/16
p_exact=(dnull<=js.mean()+1e-12).mean()
assert len(dnull)==331776 and round(p_exact,6)==.000778 and round(js.mean(),5)==.06070
X=np.log10(x);Y=np.log10(y); mu=[]; sc=[]
for i in range(16):
    train=np.arange(16)!=i; A=np.column_stack((np.ones(15),X[train])); q=np.array([1,X[i]])
    b=np.linalg.lstsq(A,Y[train],rcond=None)[0]; var=((Y[train]-A@b)**2).sum()/13
    mu.append(q@b);sc.append(np.sqrt(var*(1+q@np.linalg.inv(A.T@A)@q)))
mu=np.array(mu);sc=np.array(sc);pred=10**mu
q=t.ppf(.95,13); lo=10**(mu-q*sc);hi=10**(mu+q*sc)
coverage=(y>=lo)&(y<=hi);r2=r2_score(Y,mu);mae=np.mean(abs(Y-mu));width=np.median(hi/lo)
assert z[~coverage].tolist()==[8,18] and round(r2,3)==.819 and round(width,1)==16.1
threshold=np.array([2.1,33,100,500,1000])
S=x[:,None]>threshold; L=y[:,None]>threshold
probs=t.sf((np.log10(threshold)[None,:]-mu[:,None])/sc[:,None],13)
brier_surface=np.mean((S.astype(float)-L)**2,axis=0)
brier_prob=np.mean((probs-L)**2,axis=0)
FN=((~S)&L).sum(axis=0); MFN=((probs<.5)&L).sum(axis=0)
assert (MFN==[0,1,0,1,2]).all() and (FN==[0,0,0,0,1]).all()

def header(fig,title,subtitle):
    fig.text(.065,.936,title,fontsize=19.5,color=N,weight="bold",va="top")
    fig.text(.065,.878,subtitle,fontsize=10.3,color=M,va="top")

def foot(fig,txt,y=.035):
    fig.text(.065,y,txt,fontsize=9.2,color=M,va="bottom")

def grid(ax,axis="both"):
    ax.set_axisbelow(True);ax.grid(axis=axis,color="#c9d4db",alpha=.34,lw=.7)

def save(fig,i):
    for ext in ["png","pdf","svg","tif"]:
        kw={}
        if ext=="tif":kw={"dpi":500,"pil_kwargs":{"compression":"tiff_lzw"}}
        elif ext=="png":kw={"dpi":200}
        elif ext=="pdf":kw={"metadata":{"Creator":"PCB soil analysis","CreationDate":None,"ModDate":None}}
        elif ext=="svg":kw={"metadata":{"Date":None,"Creator":"PCB soil analysis"}}
        fig.savefig(a.output/f"Figure_{i}.{ext}",**kw)
    plt.close(fig)

# Figure 1: exact paired ratios and concentration dumbbells; independent uncertainty whiskers.
fig,axs=plt.subplots(1,2,figsize=(12.6,7.4),gridspec_kw={"width_ratios":[1.12,1]})
fig.subplots_adjust(left=.125,right=.96,bottom=.15,top=.79,wspace=.20)
header(fig,"A concentration-gradient atlas across paired soil layers",f"16 matched zones   |   {enrich.sum()}/16 deeper enrichments   |   median depth/surface ratio = {np.median(ratio):.2f}")
k=np.argsort(-logratio); yy=np.arange(16); ax=axs[0]
ax.barh(yy,logratio[k],color=np.where(enrich[k],ORANGE,TEAL),height=.64)
ax.axvline(0,color=N,lw=.8);grid(ax,"x")
ax.set(yticks=yy,yticklabels=[f"Zone {i:02d}" for i in z[k]],xlabel="Log₁₀ concentration ratio (20–40 / 0–20 cm)",xlim=(-1.02,.42),ylim=(15.65,-.65))
for j,i in enumerate(k):
    if enrich[i] or ratio[i]<.20:
        ax.text(logratio[i]+(.024 if enrich[i] else -.022),j,f"{ratio[i]:.2f}×",ha="left" if enrich[i] else "right",va="center",color=ORANGE if enrich[i] else TEAL,weight="bold",fontsize=9)
ax=axs[1];grid(ax,"x")
ax.hlines(yy,np.minimum(x[k],y[k]),np.maximum(x[k],y[k]),color="#9fb9ca",lw=1.4)
ax.errorbar(x[k],yy,xerr=ux[k],fmt="o",color=BLUE,ms=5,capsize=1.8,lw=1,label="0–20 cm")
ax.errorbar(y[k],yy,xerr=uy[k],fmt="none",ecolor=TEAL,capsize=1.8,lw=1)
ax.scatter(y[k],yy,marker="D",s=29,c=np.where(enrich[k],ORANGE,TEAL),label="20–40 cm",zorder=4)
ax.set(xscale="log",xlim=(.65,2200),ylim=(15.65,-.65),yticks=[],xlabel="Total PCB (mg kg⁻¹ dry mass; log scale)")
ax.legend(handles=[Line2D([],[],marker="o",color=BLUE,ls="",label="0–20 cm"),Line2D([],[],marker="D",color=TEAL,ls="",label="20–40 cm"),Line2D([],[],marker="D",color=ORANGE,ls="",label="Deeper enrichment")],loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,frameon=False,fontsize=8.6)
foot(fig,"Horizontal whiskers are the laboratory-reported ± analytical terms. A nominal k = 2 was used only for uncertainty propagation.",.027)
save(fig,1)

# Figure 2: common log concentration and depth axes; interval midpoints retained.
fig,axs=plt.subplots(1,3,figsize=(12.6,7.2),sharex=True,sharey=True)
fig.subplots_adjust(left=.088,right=.968,bottom=.15,top=.79,wspace=.18)
header(fig,"Targeted boreholes reveal deeper hotspot complexity","Three purposively selected boreholes   |   identical concentration and depth scales")
book=load_book()
bore={}
for i,(j,bh,n,c) in enumerate([(1,21,23,BLUE),(2,27,23,TEAL),(3,16,21,ORANGE)]):
    out=[]
    for row in book.worksheets[j].iter_rows(min_row=1,max_row=68,min_col=1,max_col=5,values_only=True):
        if isinstance(row[0],(int,float)) and isinstance(row[2],str):
            m=re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*m\s*$",row[2])
            if m:out.append((int(m[1]),int(m[2]),value(row[3])[0]))
    pts=np.array(out[:n]);assert len(pts)==n and np.array_equal(pts[:,0],np.arange(n))
    v=pts[:,2]; depth=pts[:,:2].mean(axis=1);bore[bh]=v.tolist()
    ax=axs[i];grid(ax)
    ax.plot(v,depth,color=c,marker="o",ms=4,lw=1.8)
    ax.set(xscale="log",xlim=(.5,2e4),ylim=(23,0),yticks=[0,5,10,15,20,23],xlabel="Total PCB (mg kg⁻¹)")
    ax.set_title(f"{chr(65+i)}   Borehole {bh}",loc="left",fontsize=12.3,weight="bold",pad=10)
    ax.text(.96,.11 if i==2 else .05,f"Max = {v.max():,.0f} mg kg⁻¹",ha="right",transform=ax.transAxes,fontsize=9.6,weight="bold",color=N,bbox=dict(fc="white",ec="none",alpha=.9,pad=2))
    if i==2: ax.axhspan(21,23,color="#eeeeee",alpha=.55,zorder=-2);ax.text(.96,.04,"Not sampled",ha="right",va="center",transform=ax.transAxes,fontsize=8.5,color=M)
axs[0].set_ylabel("Depth (m)")
assert [max(bore[k]) for k in [21,27,16]]==[2643,10868,716]
foot(fig,"Profiles are plotted at 1-m interval midpoints. Purposive hotspot selection does not support estimation of site-wide contamination mass.",.028)
save(fig,2)

# Figure 3: pairwise compositions in vector cells; exact count and stratified re-pairing result in the footer.
fig,axs=plt.subplots(1,3,figsize=(12.6,7.4),gridspec_kw={"width_ratios":[1,1,.75]})
fig.subplots_adjust(left=.08,right=.97,bottom=.25,top=.79,wspace=.23)
header(fig,"Matched-depth congener fingerprint similarity","Compositional heatmaps and depth-pair distance   |   11 reported congener signals")
congeners=["18","28+31","52","44","101","149","118","153","138","180","194"]
vmax=max(P.max(),Q.max()); vmax=np.ceil(vmax/.05)*.05
for i,dat in enumerate([P,Q]):
    ax=axs[i]; im=ax.pcolormesh(np.arange(12),np.arange(17),dat,cmap="YlGnBu",vmin=0,vmax=vmax,edgecolors="face",shading="flat")
    ax.set(xlim=(0,11),ylim=(16,0),xticks=np.arange(11)+.5,xticklabels=congeners,yticks=np.arange(16)+.5,yticklabels=z)
    ax.tick_params(axis="x",rotation=55,labelsize=8.5,length=0);ax.tick_params(axis="y",length=0,labelsize=9)
    ax.set_title(f"{chr(65+i)}   {'0–20 cm' if i==0 else '20–40 cm'}",loc="left",fontsize=12,weight="bold",pad=9)
    for s in ax.spines.values():s.set_visible(False)
axs[0].set_ylabel("Sampling zone")
cax=fig.add_axes([.17,.125,.40,.022]);cbar=fig.colorbar(im,cax=cax,orientation="horizontal");cbar.ax.tick_params(labelsize=9);cbar.set_label("Relative share of measured congener signals",fontsize=9.2)
ax=axs[2];k=np.argsort(js);yp=np.arange(16);ax.barh(yp,js[k],height=.65,color=np.where(enrich[k],ORANGE,BLUE));ax.set(ylim=(15.65,-.65),yticks=yp,yticklabels=z[k],xlim=(0,.20),xlabel="Jensen–Shannon distance")
ax.set_title("C   Paired fingerprint distance",loc="left",fontsize=12,weight="bold",pad=9);grid(ax,"x");ax.legend(handles=[Line2D([],[],marker="s",ls="",color=ORANGE,label="Deeper enrichment")],frameon=False,loc="upper center",bbox_to_anchor=(.50,-.10),fontsize=8.7)
foot(fig,f"Observed mean JSD = {js.mean():.4f}; unrestricted re-pairing mean = {null.mean():.4f} (20,000 permutations, p = {p_perm:.5f}).",.049)
foot(fig,f"Concentration-stratified re-pairing mean = {dnull.mean():.4f} (331,776 assignments, exact p = {p_exact:.6f}).",.024)
save(fig,3)

# Figure 5: individual held-out intervals, without a polygon implying continuous spatial support.
fig,axs=plt.subplots(1,2,figsize=(12.6,7.3),gridspec_kw={"width_ratios":[1.28,1]})
fig.subplots_adjust(left=.09,right=.962,bottom=.15,top=.79,wspace=.24)
header(fig,"Cross-validated prediction and local uncertainty","Leave-one-zone-out prediction   |   Student-t 90% predictive intervals")
k=np.argsort(y);yp=np.arange(16);ax=axs[0];grid(ax,"x")
ax.hlines(yp,lo[k],hi[k],color=BLUE,alpha=.76,lw=1.6)
ax.scatter(pred[k],yp,marker="D",c=BLUE,s=32,label="LOO predicted",zorder=3)
ax.scatter(y[k],yp,marker="o",c=np.where(coverage[k],ORANGE,RED),s=33,label="Observed",zorder=4)
ax.set(xscale="log",ylim=(15.7,-.7),yticks=yp,yticklabels=z[k],xlabel="Total PCB, 20–40 cm (mg kg⁻¹)",ylabel="Sampling zone")
ax.set_title("A   Out-of-sample predictions and intervals",loc="left",fontsize=12,weight="bold",pad=10)
ax.legend(handles=[Line2D([],[],marker="D",ls="",color=BLUE,label="LOO predicted"),Line2D([],[],marker="o",ls="",color=ORANGE,label="Observed"),Line2D([],[],marker="o",ls="",color=RED,label="Outside interval")],frameon=False,loc="upper center",bbox_to_anchor=(.5,-.085),fontsize=8.6,ncol=3)
ax=axs[1];grid(ax);mn=min(y.min(),pred.min())*.63;mx=max(y.max(),pred.max())*1.5
ax.plot([mn,mx],[mn,mx],ls="--",color="#8295a5",lw=1.1)
ax.scatter(y,pred,c=np.where(coverage,BLUE,RED),s=42,zorder=4)
for j in np.where(~coverage | (z==20))[0]:ax.annotate(str(z[j]),(y[j],pred[j]),xytext=(6,5),textcoords="offset points",fontsize=9,color=N)
ax.set(xscale="log",yscale="log",xlim=(mn,mx),ylim=(mn,mx),xlabel="Observed lower-layer PCB (mg kg⁻¹)",ylabel="LOO predicted lower-layer PCB (mg kg⁻¹)")
ax.set_title("B   Observed vs predicted",loc="left",fontsize=12,weight="bold",pad=10)
foot(fig,f"LOOCV R² = {r2:.3f}  |  MAE = {mae:.3f} log₁₀ units  |  90% intervals cover {coverage.sum()}/16 zones  |  median bound ratio = {width:.1f}×.",.028)
save(fig,5)

# Figure 6: surface versus observed deeper state; Brier scores from the exact withheld model.
fig,axs=plt.subplots(1,2,figsize=(12.6,7.2),gridspec_kw={"width_ratios":[1.35,1]})
fig.subplots_adjust(left=.09,right=.968,bottom=.17,top=.79,wspace=.23)
header(fig,"Surface-based screening: where decisions disagree","Illustrative thresholds, not regulatory limits   |   n = 16 matched zones")
ax=axs[0]
states=np.where(S&L,1,np.where(S&~L,2,np.where(~S&L,3,0)))
ax.pcolormesh(np.arange(6),np.arange(17),states,cmap=ListedColormap([PALE,TEAL,ORANGE,RED]),vmin=-.5,vmax=3.5,edgecolors="white",linewidth=.35,shading="flat")
for i,j in np.argwhere(states>=2):ax.text(j+.5,i+.5,"×" if states[i,j]==2 else "!",ha="center",va="center",color="white",weight="bold",fontsize=11)
ax.set(xlim=(0,5),ylim=(16,0),xticks=np.arange(5)+.5,xticklabels=["2.1","33","100","500","1000"],yticks=np.arange(16)+.5,yticklabels=z,xlabel="Illustrative threshold (mg kg⁻¹)",ylabel="Sampling zone")
ax.set_title("A   Paired-depth classification outcomes",loc="left",weight="bold",fontsize=12,pad=10)
ax.tick_params(length=0);[s.set_visible(False) for s in ax.spines.values()]
ax=axs[1];k=np.arange(5);grid(ax)
ax.plot(k,brier_surface,c=ORANGE,marker="o",lw=1.7,label="Surface classification")
ax.plot(k,brier_prob,c=BLUE,marker="D",lw=1.7,label="LOO probabilistic model")
ax.set(xticks=k,xticklabels=["2.1","33","100","500","1000"],xlabel="Illustrative threshold (mg kg⁻¹)",ylabel="Brier score (lower is better)",ylim=(0,.28))
ax.set_title("B   Probabilistic vs deterministic Brier scores",loc="left",weight="bold",fontsize=12,pad=10);ax.legend(frameon=False,fontsize=9,loc="upper right")
foot(fig,"Matrix: pale = both below; teal = both above; orange × = surface-only exceedance; red ! = deeper-layer-only exceedance.",.060)
foot(fig,"Brier scores compare the same 16 held-out outcomes; threshold-dependent false negatives are reported in Table 1.",.030)
save(fig,6)

# Compact numerical integrity record; no raw workbook or individual congener values stored in the public repo.
record={"n":16,"deeper_enrichment_zones":z[enrich].tolist(),"median_ratio":float(np.median(ratio)),
        "mean_JSD":float(js.mean()),"unrestricted_null_mean":float(null.mean()),"unrestricted_p":float(p_perm),
        "stratified_null_mean":float(dnull.mean()),"stratified_p":float(p_exact),"stratified_assignments":len(dnull),
        "borehole_maxima":[max(bore[b]) for b in [21,27,16]],"LOOCV_R2":float(r2),"LOOCV_MAE":float(mae),
        "coverage":int(coverage.sum()),"interval_ratio":float(width),"surface_FN":FN.tolist(),"model_FN":MFN.tolist(),
        "surface_Brier":brier_surface.tolist(),"model_Brier":brier_prob.tolist()}
(a.output/"figure_integrity.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record,indent=2))
