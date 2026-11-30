from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'results/supplementary_20261130/ablation_per_seed.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
names=['Full DCRB-Net','No Source Dispersion','No Spatial Reliability','No Boundary Gate','No Boundary Loss','No Photometric Consistency']
seeds=[42,123,2025]
lookup={(r['configuration'],int(r['seed'])):float(r['external_mean_dice']) for r in rows}
assert len(lookup)==18
D=np.array([[lookup[n,s] for s in seeds] for n in names])*100
delta=D[1:]-D[0]
rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(6.4,2.85),layout='constrained'); y=np.arange(5)
ax.axvline(0,color='#666666',lw=.9,ls='--')
for i,(m,c,seed) in enumerate(zip(['o','s','^'],['#4477AA','#CC6677','#228833'],seeds)):
    ax.scatter(delta[:,i],y+(i-1)*.13,s=33,marker=m,color=c,label=f'Seed {seed}',zorder=3)
ax.scatter(delta.mean(1),y,s=66,marker='D',facecolors='white',edgecolors='#222222',linewidths=1.3,label='Mean',zorder=4)
ax.set_yticks(y,labels=names[1:]);ax.invert_yaxis();ax.set_xlim(-4.5,5.2)
ax.set_xlabel('ETIS Dice difference: ablation − full model (pp)')
ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=4,frameon=False,fontsize=8)
out=ROOT/'figures';out.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(out/f'DCRB_ablation_delta.{ext}',dpi=600)
plt.close(fig)
print('PASS', delta.mean(1).tolist())
