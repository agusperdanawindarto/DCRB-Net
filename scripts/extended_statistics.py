from pathlib import Path
import csv,json,hashlib,numpy as np,itertools
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--research-root',type=Path,required=True,help='Authorized local research archive, not the public repository')
R=parser.parse_args().research_root.resolve()
S=R/'outputs/kaggle/supplement_20261125'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=R/'outputs/DATASET_FILE_MANIFEST_SHA256.csv'
assert sha(manifest)=='bf30b3e1e63b7c2c22e8d0270cebda5839eb309be5e7542d8b28ba7df09804ee'
ids={r['sample_id']:r['image_sha256'] for r in read(manifest) if r['dataset']=='ETIS-Larib'}
assert len(ids)==196 and len(set(ids.values()))==193
groups=sorted(set(ids.values()))
members=[[i for i in sorted(ids) if ids[i]==g] for g in groups]
seeds=[42,123,2025]
f=S/'verified_frozen_evaluation/prediction_boundary_per_image.csv'
frozen=read(f)
def keyed(rows):
    d={r['sample_id']:r for r in rows};assert len(d)==len(rows)==196 and set(d)==set(ids);return d
full=[keyed([r for r in frozen if r['run']==f'DCRBNet_combined_seed{s}' and r['split']=='external_test']) for s in seeds]
pooled=[keyed([r for r in frozen if r['run']==f'UNet_combined_seed{s}' and r['split']=='external_test']) for s in seeds]
ledger=json.loads((S/'SUPPLEMENTARY_GPU_LEDGER.json').read_text(encoding='utf-8-sig'))
assert ledger['verified_count']==15
rng=np.random.default_rng(20261130)
B=100000
def infer(a):
    # 193 hash groups, fixed observed seeds; same group indices for all seeds
    v=a.mean(axis=0)
    boots=[]; count=0
    for start in range(0,B,1000):
        idx=rng.integers(0,len(v),size=(min(1000,B-start),len(v)))
        boots.extend(v[idx].mean(1))
        signs=rng.choice([-1,1],size=idx.shape)
        count+=int((np.abs((signs*v).mean(1))>=abs(v.mean())-1e-12).sum())
    seed=a.mean(1)
    p=sum(abs(np.mean(seed*np.array(sign)))>=abs(seed.mean())-1e-12 for sign in itertools.product([-1,1],repeat=3))/8
    return dict(group_mean=float(v.mean()),ci95=[float(x) for x in np.quantile(boots,[.025,.975])],group_p=(count+1)/(B+1),seed_p=p,seed_means=seed.tolist(),leave_one_seed_out=[float(np.delete(seed,k).mean()) for k in range(3)],positive_groups=int((v>1e-10).sum()),negative_groups=int((v< -1e-10).sum()),ties=int((abs(v)<=1e-10).sum()))
def contrast(a,b,metric):
    return np.array([[np.mean([float(a[k][i][metric])-float(b[k][i][metric]) for i in g])*100 for g in members] for k in range(3)])
out=[]
for v in ['no_source_dispersion','no_spatial_reliability','no_boundary_gate','no_boundary_loss','no_photometric_consistency']:
    a=[]
    for s in seeds:
        run=f'DCRBNet_{v}_seed{s}'
        p=S/'ablations'/run/'DCRB_NET/outputs'/run
        report=json.loads((p/'LOCAL_VERIFICATION_REPORT.json').read_text(encoding='utf-8-sig'))
        assert report['status']=='PASS'
        hashes=json.loads((p/'ARTIFACT_SHA256.json').read_text(encoding='utf-8-sig'))
        q=p/'external_test_per_image.csv';assert sha(q)==hashes[q.name]
        a.append(keyed(read(q)))
    x=infer(contrast(a,full,'dice'));x['variant']=v;out.append(x)
for field in ['group_p','seed_p']:
    maximum=0
    for k,x in enumerate(sorted(out,key=lambda x:x[field])):
        maximum=max(maximum,min(1,x[field]*(len(out)-k)));x[field+'_holm5']=maximum
# Boundary-distance comparison restricted to common defined pairs; report counts, not unconditional claims.
hd=[]
for k,s in enumerate(seeds):
    common=[i for i in ids if full[k][i]['boundary_status']!='one_empty' and pooled[k][i]['boundary_status']!='one_empty']
    # verify exact finite distances rather than relying on status spelling
    common=[i for i in common if full[k][i]['hd95_px'] not in ('','nan','NaN') and pooled[k][i]['hd95_px'] not in ('','nan','NaN') and np.isfinite(float(full[k][i]['hd95_px'])) and np.isfinite(float(pooled[k][i]['hd95_px']))]
    hd.append(dict(seed=s,n=len(common),delta_px=float(np.mean([float(full[k][i]['hd95_px'])-float(pooled[k][i]['hd95_px']) for i in common]))))
result=dict(status='COMPLETE',n_records=196,n_hash_groups=193,seeds=seeds,bootstrap_replicates=B,signflip_replicates=B,rng_seed=20261130,scope='Retrospective conditional exploratory inference over exact image hash groups; not independent patients or new seeds; five Dice endpoints Holm-adjusted separately for image groups and seeds.',manifest_sha256=sha(manifest),frozen_input_sha256=sha(f),ablation=out,main_dice_leave_one_seed_out=infer(contrast(full,pooled,'dice'))['leave_one_seed_out'],common_defined_hd95=hd)
dest=S/'statistics'/'extended_ablation_statistics.json';dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
