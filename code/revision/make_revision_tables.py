#!/usr/bin/env python3
"""Produce table-specific full-precision CSV views from reviewer-revision analysis outputs."""
from pathlib import Path
import argparse
import pandas as pd

def main(root):
 p=root/'results/revision/c14_c17';out=root/'results/revision/tables';out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(p/'c14_models.csv');d[d.model.isin(['unadjusted','adjusted'])].to_csv(out/'Table_S12a.csv',index=False)
 b=pd.read_csv(p/'c14_bootstrap.csv');c=pd.read_csv(p/'c14_scaffold_cluster_sensitivity.csv');rows=[]
 for enc in ['xgb','gine']:
  q=d[(d.encoder==enc)&(d.model=='adjusted_quadratic')].iloc[0];a=d[(d.encoder==enc)&(d.model=='adjusted')].iloc[0];bb=b[b.encoder==enc].iloc[0];cc=c[c.encoder==enc].iloc[0]
  for name,v,lo,hi in [('parent_bootstrap',a.fragment_beta,bb.ci_low,bb.ci_high),('quadratic_descriptors',q.fragment_beta,q.ci_low,q.ci_high),('scaffold_cluster_robust',cc.cluster_beta,cc.cluster_ci_low,cc.cluster_ci_high)]:rows.append(dict(encoder=enc,analysis=name,fragment_beta=v,ci_low=lo,ci_high=hi))
 pd.DataFrame(rows).to_csv(out/'Table_S12b.csv',index=False)
 s=pd.read_csv(p/'c17_metric_summary.csv');s[s.n_repeats.eq(50)].to_csv(out/'Table_S14a.csv',index=False)
 b=pd.read_csv(p/'c17_brier_differences_by_split.csv');b[b.split_seed.isin([42,43,44])].to_csv(out/'Table_S14b.csv',index=False)
 pd.read_csv(p/'c17_brier_difference_summary.csv').to_csv(out/'Table_S14c.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
