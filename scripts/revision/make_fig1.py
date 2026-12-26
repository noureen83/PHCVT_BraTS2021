# Redraws main-text Fig. 1 (PH-CVT U-Net) to match the model code (2D_01_main_study.ipynb, cell 8) and the Methods.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import sys
ENC="#9ec5e8"; DEC="#f6c28b"; ASPPc="#c8e6c9"; TRF="#f4b6c2"; FUS="#f28e8e"; HEAD="#d9cdf0"; GRY="#eeeeee"
fig=plt.figure(figsize=(15,9.6)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,64); ax.axis("off")
def box(x,y,w,h,t,fc,fs=9.5,bold=False,ec="#333333",ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.6",fc=fc,ec=ec,lw=1.1,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",linespacing=1.25)
def arr(x1,y1,x2,y2,ls="-",c="#222222",lw=1.4):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=13))
def line(xs,ys,ls="-",c="#222222",lw=1.4): ax.plot(xs,ys,ls=ls,color=c,lw=lw)
def circ(x,y,t,r=1.0):
    ax.add_patch(Circle((x,y),r,fc="white",ec="#222222",lw=1.2)); ax.text(x,y,t,ha="center",va="center",fontsize=11)
def title(x,y,t,fs=12): ax.text(x,y,t,fontsize=fs,fontweight="bold",va="top")
# ---------------- (a) main network ----------------
title(0.8,63.6,"(a) PH-CVT U-Net")
ty,by,h,w=52,38.5,7,7.5
box(0.8,ty,8,h,"Input MRI\nT1, T1ce, T2, FLAIR\n4 × 160 × 160",GRY,9)
X=[12,24,36,48]
for i,(x,c,s) in enumerate(zip(X,[32,64,128,256],[160,80,40,20])):
    box(x,ty,w,h,f"E{i+1}\nresidual block\n{c} ch, {s} × {s}",ENC,9)
for i,(x,c,s) in enumerate(zip(X,[32,64,128,256],[160,80,40,20])):
    box(x,by,w,h,f"D{i+1}\nup-conv + concat\n+ residual block\n{c} ch, {s} × {s}",DEC,8.6)
box(60,ty,7.5,h,"Bottleneck\nresidual block\n384 ch, 10 × 10",ENC,9)
box(71,ty,8.5,h,"ASPP\n(d = 1, 2, 4)\n→ C",ASPPc,9.5)
box(83.5,ty,10,h,"Transformer encoder\n4 layers, 8 heads\n100 tokens × 384\n→ T",TRF,9)
box(70,by,11,h,"Gated fusion\nα ⊙ T + (1 − α) ⊙ C\nthen block R\n→ F (384 ch, 10 × 10)",FUS,8.8,bold=False)
# encoder flow
arr(8.8,ty+h/2,12,ty+h/2)
for a,b in zip([12,24,36],[24,36,48]): arr(a+w,ty+h/2,b,ty+h/2)
arr(48+w,ty+h/2,60,ty+h/2); ax.text(57.75,ty+h/2+0.6,"pool",fontsize=8,ha="center")
for a in [12,24,36]: ax.text(a+w+2.25,ty+h/2+0.6,"pool",fontsize=8,ha="center")
arr(67.5,ty+h/2,71,ty+h/2); arr(79.5,ty+h/2,83.5,ty+h/2)
# C and T into fusion
line([75.25,75.25],[ty,48.5]); arr(75.25,48.5,75.25,by+h); ax.text(75.7,47.2,"C",fontsize=11,fontweight="bold")
line([88.5,88.5],[ty,42]); arr(88.5,42,81,42); ax.text(89,46.5,"T",fontsize=11,fontweight="bold")
# decoder flow (right to left)
arr(70,by+h/2,48+w,by+h/2); ax.text(62.6,by+h/2+0.6,"F",fontsize=11,fontweight="bold")
for a,b in zip([48,36,24],[36,24,12]): arr(a,by+h/2,b+w,by+h/2)
# skip connections
for x in X:
    arr(x+w/2,ty,x+w/2,by+h,ls="--",c="#555555",lw=1.2)
ax.text(X[0]+w/2+0.5,48.4,"skip",fontsize=8,color="#555555")
# heads
box(0.8,by,8,h,"Segmentation head\n1 × 1 conv →\n3 sigmoid maps\n(WT, TC, ET)",HEAD,8.6)
arr(12,by+h/2,8.8,by+h/2)
box(30.5,27,18.5,6.5,"Auxiliary head (training only)\n1 × 1 conv on D3 features (40 × 40),\nupsampled to 160 × 160; deep supervision",HEAD,8.6)
line([39.75,39.75],[by,33.5]); arr(39.75,35,39.75,33.5)
box(59,27,22.5,6.5,"Detection head\nglobal average pooling of F → FC 128, GELU,\ndropout 0.35 → 1 unit (tumor present)",HEAD,8.6)
arr(75.5,by,75.5,33.5)
box(84,27,15.2,10.5,"MC dropout (inference only)\nDropout layers kept active,\nbatch norm in inference mode;\nK = 12 passes of the same network\n→ mean prediction and voxel-wise\nmutual information",GRY,8.6,ls="--")
# legend
ly=22.2
items=[(ENC,"Encoder residual block (3 × 3 conv, BN, GELU)"),(DEC,"Decoder block (2 × 2 transposed conv, concat, residual block)"),(ASPPc,"ASPP"),(TRF,"Transformer"),(FUS,"Gated fusion"),(HEAD,"Output heads")]
xx=0.8
for c,t in items:
    ax.add_patch(FancyBboxPatch((xx,ly),1.6,1.2,boxstyle="round,pad=0.02,rounding_size=0.2",fc=c,ec="#333333",lw=0.9)); ax.text(xx+2.1,ly+0.6,t,va="center",fontsize=8.6)
    xx+=2.9+len(t)*0.56
arr(xx,ly+0.6,xx+3,ly+0.6); ax.text(xx+3.5,ly+0.6,"feature flow",va="center",fontsize=8.6); xx+=11.5
arr(xx,ly+0.6,xx+3,ly+0.6,ls="--",c="#555555"); ax.text(xx+3.5,ly+0.6,"skip connection (concatenation)",va="center",fontsize=8.6)
line([0.5,99.5],[20.6,20.6],c="#bbbbbb",lw=0.8)
# ---------------- (b) residual block ----------------
title(0.8,20,"(b) Residual convolutional block",11)
by2=10
box(1,by2,4.5,3.4,"input",GRY,8.5)
box(7,by2,6.5,3.4,"3 × 3 conv\nBN, GELU",ENC,8.5)
box(15,by2,5.5,3.4,"Dropout2d\n(if p > 0)",GRY,8)
box(22,by2,5.5,3.4,"3 × 3 conv\nBN",ENC,8.5)
circ(29.8,by2+1.7,"+")
box(31.8,by2,3.6,3.4,"GELU",ENC,8.5)
arr(5.5,by2+1.7,7,by2+1.7); arr(13.5,by2+1.7,15,by2+1.7); arr(20.5,by2+1.7,22,by2+1.7); arr(27.5,by2+1.7,28.8,by2+1.7); arr(30.8,by2+1.7,31.8,by2+1.7)
line([3.25,3.25,29.8],[by2,5.8,5.8]); arr(29.8,5.8,29.8,by2+0.7)
ax.text(16.5,4.6,"identity, or 1 × 1 conv when the channel number changes",fontsize=8,ha="center")
# ---------------- (c) ASPP ----------------
title(37,20,"(c) ASPP module",11)
box(37.5,15.2,7,2.4,"input 384 × 10 × 10",GRY,8)
bx=[37.2,41.4,45.6,49.8]; bt=["1 × 1\nconv","3 × 3\nd = 1","3 × 3\nd = 2","3 × 3\nd = 4"]
for x,t in zip(bx,bt):
    box(x,10.2,3.7,3.3,t,ASPPc,8)
    arr(41,15.2,x+1.85,13.5,lw=1)
ax.text(45.2,16.4,"4 parallel branches,\n96 ch each, BN, GELU",fontsize=7.6,va="center")
box(38.5,5.6,12,2.6,"concatenate (384 ch)",ASPPc,8)
for x in bx: arr(x+1.85,10.2,44.5,8.2,lw=1)
box(38.5,1.2,12,3.2,"1 × 1 conv → 384 ch\nBN, GELU, dropout → C",ASPPc,8)
arr(44.5,5.6,44.5,4.4)
# ---------------- (d) transformer layer ----------------
title(57.5,20,"(d) Transformer layer (× 4)",11)
box(58,15.6,12.5,2.2,"C as 100 tokens × 384 + pos. emb.",GRY,7.8)
box(58,12.2,8,2.2,"layer norm",TRF,8); box(58,8.9,8,2.5,"multi-head self-\nattention (8 heads)",TRF,7.8)
circ(69.2,10.15,"+",0.8)
box(58,5.5,8,2.2,"layer norm",TRF,8); box(58,2.1,8,2.6,"feed-forward\n1,536, GELU",TRF,7.8)
circ(69.2,3.4,"+",0.8)
arr(62,15.6,62,14.4); arr(62,12.2,62,11.4); arr(66,10.15,68.4,10.15)
line([69.2,69.2],[15.6,11.0]); arr(69.2,11.5,69.2,10.95)   # residual 1
line([69.2,69.2],[9.35,8.2]); line([69.2,62],[8.2,8.2]); arr(62,8.2,62,7.7)   # to LN2
line([69.2,71.2,71.2],[8.2,8.2,3.4]); arr(71.2,3.4,70.0,3.4)   # residual 2
arr(62,5.5,62,4.7); arr(66,3.4,68.4,3.4)
ax.text(69.2,1.2,"→ final layer norm → T",fontsize=7.8,ha="center")
# ---------------- (e) gated fusion ----------------
title(78.5,20,"(e) Gated fusion (equation 1)",11)
box(79,14.8,4.2,2.4,"C",ASPPc,10,bold=True); box(79,9.0,4.2,2.4,"T",TRF,10,bold=True)
box(85,11.4,5.6,3.2,"concat [C; T]\n768 ch",GRY,7.8)
box(92,11.4,7.4,3.2,"1 × 1 conv 768→384\nBN, sigmoid → α",FUS,7.8)
arr(83.2,16.0,85,13.8); arr(83.2,10.2,85,12.2); arr(90.6,13.0,92,13.0)
box(84,4.4,10.4,3.0,"α ⊙ T + (1 − α) ⊙ C",FUS,9)
arr(95.7,11.4,92.5,7.4)
line([81.1,81.1],[9.0,5.9]); arr(81.1,5.9,84,5.9)
line([79,78.2,78.2],[16.0,16.0,5.2]); arr(78.2,5.2,84,5.2)
box(95.6,4.4,3.8,3.0,"block\nR",ENC,8.5); arr(94.4,5.9,95.6,5.9)
arr(97.5,4.4,97.5,2.4); ax.text(97.5,1.5,"F",fontsize=10,ha="center",va="center",fontweight="bold")
plt.savefig(sys.argv[1],dpi=300)
