import sys, copy, torch, csv
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1]+'/src')
from models import *
from torch.utils.flop_counter import FlopCounterMode
torch.backends.mha.set_fastpath_enabled(False)
def make(name):
    if name in ['UNet','ResUNet','AttentionUNet']: return CNNBaseline(name)
    if name=='PHCVT_proposed': return ProbabilisticHybridCNNViTUNet(4,3,160)
    if name=='PHCVT_lite': return ProbabilisticHybridCNNViTUNetLite(4,3,160)
    if name.startswith('PHCVT_'): return PHCVTAblation(name)
    if name=='SwinUnet':
        from swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys
        return SwinTransformerSys(img_size=160,patch_size=4,in_chans=4,num_classes=3,embed_dim=96,depths=[2,2,2,2],depths_decoder=[1,2,2,2],num_heads=[3,6,12,24],window_size=5,mlp_ratio=4.,qkv_bias=True,drop_rate=0.,drop_path_rate=.1,ape=False,patch_norm=True,use_checkpoint=False,final_upsample='expand_first')
    if name=='TransUNet':
        from tu.vit_seg_modeling import VisionTransformer, CONFIGS
        cfg=copy.deepcopy(CONFIGS['R50-ViT-B_16']); cfg.n_classes=3; cfg.n_skip=3; cfg.patches.grid=(10,10)
        core=VisionTransformer(cfg,img_size=160,num_classes=3)
        old=core.transformer.embeddings.hybrid_model.root.conv
        core.transformer.embeddings.hybrid_model.root.conv=type(old)(4,old.out_channels,kernel_size=old.kernel_size,stride=old.stride,padding=old.padding,bias=False)
        return core
ref={r['model']:r for r in csv.DictReader(open(sys.argv[2]))}
out=[]
for name in ref:
    m=make(name).eval(); p=sum(x.numel() for x in m.parameters())
    x=torch.randn(1,4,160,160)
    with torch.no_grad(), FlopCounterMode(display=False) as fc: m(x)
    g=fc.get_total_flops()/2/1e9
    out.append((name,p,int(ref[name]['parameters']),g)); print(f'{name:28s} params {p:>10d} (csv {ref[name]["parameters"]:>10s})  GMACs {g:.2f}  GFLOPs {2*g:.2f}', flush=True)
with open(sys.argv[1]+'/flops.csv','w') as f:
    f.write('model,parameters,gmacs_per_slice,gflops_per_slice\n')
    for n,p,_,g in out: f.write(f'{n},{p},{g:.3f},{2*g:.3f}\n')
