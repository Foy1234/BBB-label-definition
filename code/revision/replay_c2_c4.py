#!/usr/bin/env python3
"""Reviewer 2 C2/C4: replay channel ablation and shrinkage tables from frozen inputs."""
import argparse, importlib.util, itertools, json, hashlib, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

def main(root,out):
 out.mkdir(parents=True,exist_ok=True)
 spec=importlib.util.spec_from_file_location('fit',root/'code/stage2/fit_corrected_targets.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 _,tr,lab,mask,meta=m.load_frozen(root/'data/frozen/consensus_dataset.csv',root/'data/frozen/labels_abc.csv');train=tr.loc[mask].reset_index(drop=True);ev=m.collect(train);ids=train.parent_ik.to_numpy();vec=pd.read_csv(root/'data/derived/stage2/stage2_target_vectors_common1157.csv');assert np.array_equal(ids,vec.parent_ik);ev['qb']=vec.label_B.to_numpy(float)
 hp,hz=ev['has_p'],ev['has_z'];targets={};params=[];trace=[]
 for name,p,z in [('B3DB',False,False),('B3DB_BBBP',True,False),('B3DB_logBB',False,True),('full',True,True)]:
  e=dict(ev);e['has_p']=hp.copy() if p else np.zeros(len(ids),bool);e['has_z']=hz.copy() if z else np.zeros(len(ids),bool);f=m.MultiChannel(e,.1).fit();assert f['converged'];targets[name]=f['target'];params.append(dict(configuration=name,delta=f['params'][0],a=f['params'][1],b=f['params'][2],converged=f['converged'],projected_gradient_max=f['projected_gradient_max'],objective=f['final_objective']));trace.extend(dict(configuration=name,**h) for h in f['history'])
 err=np.max(np.abs(targets['full']-vec.label_C_integrated));assert err<1e-6,err
 pd.DataFrame({'parent_ik':ids,'has_BBBP':hp,'has_logBB':hz,**targets}).to_csv(out/'c2_ablation_vectors.csv',index=False);pd.DataFrame(params).to_csv(out/'c2_ablation_parameters.csv',index=False);pd.DataFrame(trace).to_csv(out/'c2_ablation_trace.csv',index=False)
 rows=[]
 for a,b,c in [('B3DB','B3DB_BBBP',hp),('B3DB','B3DB_logBB',hz),('B3DB_logBB','full',hp),('B3DB_BBBP','full',hz),('B3DB','full',hp|hz)]:
  d=np.abs(targets[b]-targets[a]);rows.append(dict(reference=a,expanded=b,covered_n=c.sum(),mean_abs_covered=d[c].mean(),max_abs_covered=d[c].max(),mean_abs_all=d.mean(),max_abs_outside_coverage=d[~c].max()))
 pd.DataFrame(rows).to_csv(out/'c2_table_S5a.csv',index=False);print('C2 full target error',err);print(pd.DataFrame(rows));pd.DataFrame([dict(has_BBBP=p,has_logBB=z,n=int(((hp==p)&(hz==z)).sum())) for p,z in itertools.product([False,True],repeat=2)]).to_csv(out/'c2_coverage.csv',index=False)
 lam={.01:'integrated_lambda_0.01',.1:'integrated_lambda_0.1',1.:'integrated_lambda_1'};pairs=[]
 for a,b in [(.01,.1),(.1,1.),(.01,1.)]:
  x,y=vec[lam[a]],vec[lam[b]];pairs.append(dict(lambda_a=a,lambda_b=b,mean_absolute_target_difference=np.abs(x-y).mean(),max_absolute_target_difference=np.abs(x-y).max(),spearman_target=spearmanr(x,y).statistic))
 pd.DataFrame(pairs).to_csv(out/'c4_table_S6a.csv',index=False)
 tab=[];pair=[];tri=[];mol=[];inp=[];ts={.01:'I_lambda_0.01',.1:'I',1.:'I_lambda_1.0'}
 for enc,seeds in [('xgb',range(42,62)),('gine',range(42,133,10))]:
  means={};order=None
  for target in ['H','V',*ts.values()]:
   frames=[]
   for seed in seeds:
    p=root/f'results/stage3/predictions/{enc}/main/{target}__seed{seed}.csv';df=pd.read_csv(p).set_index(['evaluation','parent_ik']);assert len(df)==3035 and df.index.is_unique;frames.append(df);inp.append(dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
   if order is None:order=frames[0].index;gold=frames[0].gold.reindex(order)
   for f in frames:assert f.gold.reindex(order).equals(gold)
   means[target]=pd.concat([f.prediction.reindex(order) for f in frames],axis=1).mean(axis=1)
  for l,t in ts.items():
   for e in ['BBBP_test','scaffold_test','reference_out']:
    p,y=means[t].loc[e],gold.loc[e];tab.append(dict(encoder=enc,evaluation=e,shrinkage=l,n=len(y),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p)))
  pred={k:v.loc['BBBP_test'].to_numpy() for k,v in means.items()};rank={k:rankdata(-v,method='average') for k,v in pred.items()};n=len(gold.loc['BBBP_test']);ks=[int(np.ceil(n*x)) for x in [.1,.2]];top={k:[set(np.argsort(-p,kind='stable')[:j]) for j in ks] for k,p in pred.items()}
  for a,b in [(.01,.1),(.1,1.),(.01,1.)]:
   x,y=ts[a],ts[b];pair.append(dict(encoder=enc,lambda_a=a,lambda_b=b,mean_absolute_score_difference=np.abs(pred[x]-pred[y]).mean(),rank_spearman=spearmanr(rank[x],rank[y]).statistic,mean_absolute_rank_shift=np.abs(rank[x]-rank[y]).mean(),top10_changes=len(top[x][0]^top[y][0]),top20_changes=len(top[x][1]^top[y][1])))
  for l,t in ts.items():
   keys=['H','V',t];sr=np.ptp([pred[k] for k in keys],axis=0);rr=np.ptp([rank[k] for k in keys],axis=0);ch=[set.union(*(top[k][j] for k in keys))-set.intersection(*(top[k][j] for k in keys)) for j in range(2)];tri.append(dict(encoder=enc,shrinkage=l,n=n,mean_score_range=sr.mean(),mean_rank_range=rr.mean(),top10_changes=len(ch[0]),top20_changes=len(ch[1])));mol.extend(dict(encoder=enc,shrinkage=l,parent_ik=k,score_range=s,rank_range=r,top10_switch=i in ch[0],top20_switch=i in ch[1]) for i,(k,s,r) in enumerate(zip(gold.loc['BBBP_test'].index,sr,rr)))
 for name,rows in [('S6b',tab),('S6c',pair),('S6d',tri)]:pd.DataFrame(rows).to_csv(out/f'c4_table_{name}.csv',index=False)
 pd.DataFrame(mol).to_csv(out/'c4_molecule_sensitivity.csv',index=False);pd.DataFrame(inp).to_csv(out/'c4_input_hashes.csv',index=False);print(pd.DataFrame(tri).to_string(index=False))
 ref=pd.read_csv(root/'results/stage3/analysis/metrics_from_seed_mean.csv')
 for r in tab:
  row=ref[(ref.encoder==r['encoder'])&(ref.evaluation==r['evaluation'])&(ref.target==ts[r['shrinkage']])].iloc[0];assert abs(row.auroc-r['auroc'])<1e-10 and abs(row.auprc-r['auprc'])<1e-10
 (out/'c2_c4_manifest.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,full_integrated_max_abs_difference=float(err),**meta),indent=2));print('PASS')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
