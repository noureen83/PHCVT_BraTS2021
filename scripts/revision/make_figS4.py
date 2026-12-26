# Redraws Supplementary Fig. S4 from the seeded MC-dropout run (values = Supplementary Table S3).
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, sys
rows=[ # label, AUROC, lo, hi, AURC, lo, hi, oracle, group
("PH-CVT\nMC MI",0.899,0.826,0.957,0.0783,0.0712,0.0872,0.0631,0),
("PH-CVT\nMC entropy",0.852,0.776,0.917,0.0793,0.0719,0.0886,0.0631,0),
("PH-CVT\ndet. entropy",0.839,0.762,0.909,0.0798,0.0723,0.0893,0.0631,0),
("PH-CVT\nensemble MI",0.850,0.755,0.933,0.0757,0.0686,0.0843,0.0608,0),
("PH-CVT\nensemble entropy",0.838,0.746,0.916,0.0766,0.0693,0.0857,0.0608,0),
("U-Net\nensemble MI",0.907,0.838,0.962,0.0733,0.0668,0.0807,0.0595,1),
("ResU-Net\nensemble MI",0.861,0.785,0.928,0.0737,0.0671,0.0813,0.0600,1),
("Attn U-Net\nensemble MI",0.890,0.804,0.961,0.0751,0.0682,0.0834,0.0598,1),
("Small predicted\ntumor volume",0.664,0.514,0.811,0.0998,0.0847,0.1178,0.0608,2)]
col=["#2c6a9a","#7a9ec2","#a9a9a9"]
fig,ax=plt.subplots(1,2,figsize=(20,7.33),dpi=180)
x=range(len(rows))
for a,(i,lo,hi,yl,ylab,title) in zip(ax,[(1,2,3,(0.4,1.0),"AUROC (failure = mean Dice < 0.75)","(a) Failure detection"),(4,5,6,(0.05,0.125),"AURC (risk = 1 − Dice; lower is better)","(b) Risk–coverage")]):
    v=[r[i] for r in rows]; err=[[r[i]-r[lo] for r in rows],[r[hi]-r[i] for r in rows]]
    a.bar(x,[val-yl[0] for val in v],bottom=yl[0],color=[col[r[8]] for r in rows],edgecolor="black",linewidth=0.6)
    a.errorbar(x,v,yerr=err,fmt="none",ecolor="black",capsize=6,lw=2)
    a.set_ylim(*yl); a.set_ylabel(ylab,fontsize=13); a.set_title(title,loc="left",fontsize=15)
    a.set_xticks(list(x)); a.set_xticklabels([r[0] for r in rows],rotation=35,ha="right",fontsize=11)
    a.spines[["top","right"]].set_visible(False)
ax[0].axhline(0.5,ls="--",color="grey",lw=1)
for k,r in enumerate(rows): ax[0].text(k,0.405,f"{r[1]:.3f}",ha="center",va="bottom",color="white",fontsize=11,fontweight="bold")
for k,r in enumerate(rows): ax[1].plot([k-0.15,k+0.15],[r[7]]*2,color="black",lw=3,label="Oracle AURC" if k==0 else None)
ax[1].legend(frameon=False,fontsize=12)
plt.tight_layout(); plt.savefig(sys.argv[1])
