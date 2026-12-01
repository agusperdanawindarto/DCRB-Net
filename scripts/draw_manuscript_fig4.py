from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
Q=Path(__file__).resolve().parents[1]/"figures/manuscript"
Q.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(8.8,10.2));fig.subplots_adjust(.01,.015,.99,.985)
ax.set_xlim(0,100);ax.set_ylim(0,118);ax.axis('off')
ink='#23364C';red='#A74924';blue='#E8F2FA';green='#E4F3E9';purple='#EEE7F5';orange='#FBECD9';gray='#F2F4F6'
def box(x,y,w,h,t,c=gray,fs=8.5,edge=ink):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.18,rounding_size=.65',fc=c,ec=edge,lw=1.0,zorder=2))
 ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=ink,linespacing=1.2,zorder=3)
def arr(pts,c=ink,ls='-',lw=1.45):
 for a,b in zip(pts[:-2],pts[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color=c,ls=ls,lw=lw,solid_capstyle='round',zorder=1)
 ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=11,lw=lw,color=c,linestyle=ls,shrinkA=0,shrinkB=0,zorder=4))
def lab(x,y,t,fs=7.5,align='center'):ax.text(x,y,t,ha=align,va='center',fontsize=fs,color=ink,zorder=5)
ax.text(2,116,'(A) Overall encoder–decoder',fontsize=12,weight='bold',color=ink)
box(3,106,19,7,'RGB input X\n3 × 256 × 256',gray)
for i,(y,c,n) in enumerate([(95,24,256),(84,48,128),(73,96,64)],1):
 box(3,y,19,7,f'Encoder E{i}\n{c} × {n} × {n}',blue)
 box(34,y,21,7,f'RBS {i} (panel B)\nF{i}: {c} channels',orange,edge=red)
 box(68,y,20,7,f'Decoder D{i}\n{c} × {n} × {n}',green)
 arr([(22,y+3.5),(34,y+3.5)],red);arr([(55,y+3.5),(68,y+3.5)],red);lab(61.5,y+5.6,'concat')
arr([(12.5,106),(12.5,102)])
for y in [95,84,73]:arr([(12.5,y),(12.5,y-4)]);lab(23,y-2,'pool 2×2')
box(3,62,19,7,'Bottleneck E4\n192 × 32 × 32',purple)
arr([(22,65.5),(78,65.5),(78,73)]);lab(50,67.7,'bilinear upsample ×2')
for y in [73,84]:arr([(78,y+7),(78,y+11)]);lab(91.5,y+9,'up ×2')
box(62,106,16,7,'Mask head\n1×1 conv',green);box(82,106,16,7,'Edge head\n1×1 conv',purple)
arr([(73,102),(73,106)]);arr([(83,102),(83,104),(90,104),(90,106)])
lab(70,114.5,'Z → sigmoid > 0.5');lab(90,114.5,'Zₑ: auxiliary')
lab(50,59.4,'Each E/D/bridge block: 2 × (3×3 convolution + BN + ReLU)',8.1)
ax.plot([2,98],[57.5,57.5],color='#9BA9B7',lw=.8)
ax.text(2,55.4,'(B) ReliabilityBoundarySkip (RBS): same computation at three scales',fontsize=11,weight='bold',color=ink)
# Four distinct upstream tensors, labeled ports instead of crossing wires.
box(3,46,18,6,'Encoder skip Sₗ',blue)
box(28,46,22,6,'C = IN(Sₗ)',blue)
arr([(21,49),(28,49)])
box(3,35,21,7,'Source-statistics buffer\nGAP(Sₗ) → EMA (0.05)',purple,8)
arr([(12,46),(12,42)],ls='--');lab(21,44,'train only',7.0)
box(3,24,21,7,'V̂ = clip[v / (mean(v)+ε),\n0, 5]; v = Var(source means)',purple,7.6)
arr([(13.5,35),(13.5,31)])
box(28,35,22,7,'Q = |C − AP₃(C)|\nlocal disagreement',blue,8.3)
arr([(39,46),(39,42)])
box(28,24,22,7,'A = |Sₗ − C|\nappearance deviation',blue,8.3)
# Labeled input port ensures S and C are both explicit for A, without crossing Q.
lab(31.5,32.8,'Sₗ',7.6);lab(46,32.8,'C',7.6);arr([(31.5,32.1),(31.5,31)]);arr([(46,32.1),(46,31)])
box(58,42,25,10,'Concat [C, Q, A, V̂]\n1×1 conv → ReLU → 1×1\nP = sigmoid(·)',orange,8.3,red)
# Independent named input ports on reliability estimator.
for y,name in [(50,'C'),(48,'Q'),(46,'A'),(44,'V̂')]:
 lab(54.4,y,name,7.8);arr([(56,y),(58,y)])
box(58,31,25,7,'R = P / (1 + V̂)\nchannel-calibrated reliability',orange,8.2,red)
arr([(70.5,42),(70.5,38)],red);lab(90,35,'V̂',8);arr([(87,35),(83,35)],red)
box(29,13,21,7,'G = sigmoid(Conv₃×₃(Q))',orange,8,red)
lab(39.5,21.5,'Q',8);arr([(39.5,20.9),(39.5,20)],red)
box(58,20,25,7,'Tᵣ = Sₗ ⊙ (0.5 + 0.5R)',orange,8.5,red)
arr([(70.5,31),(70.5,27)],red);lab(90,23.5,'Sₗ',8);arr([(87,23.5),(83,23.5)],red)
box(29,3.5,21,6,'Tᵦ = 0.5 C ⊙ G',orange,8.5,red)
arr([(39.5,13),(39.5,9.5)],red);lab(23.8,6.5,'C',8);arr([(25.5,6.5),(29,6.5)],red)
box(58,9,25,6,'Weighted addition: Tᵣ + Tᵦ',orange,8.3,red)
arr([(70.5,20),(70.5,15)],red);arr([(50,6.5),(54,6.5),(54,12),(58,12)],red)
box(58,0.8,25,5,'1×1 conv → Fₗ (decoder concat)',green,8.3)
arr([(70.5,9),(70.5,5.8)],red)
lab(13.5,20,'EMA frozen at validation/test;',7.2);lab(13.5,18.2,'V̂=0 until ≥2 sources observed.',7.2)
lab(13.5,13.6,'Repeated signal labels',7.1);lab(13.5,11.8,'identify identical tensors.',7.1)
for ext in ['png','svg','pdf']:
 fig.savefig(Q/f'Fig4.{ext}',dpi=600,facecolor='white')
plt.close(fig)
from PIL import Image

print('Generated deterministic diagram from Eqs. (5)–(17).')
