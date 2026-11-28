#!/usr/bin/env python3
"""Reviewer 2 comments 14 and 17. Uses immutable archived predictions; no base-model training.
Usage: python run_analysis.py --root /path/to/BBB_Label_Evidence_Reproducibility_v1.0 --out results
"""
import argparse, json, hashlib, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn, statsmodels, statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
from rdkit import Chem, rdBase
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(y,p):
    b=np.digitize(p,np.linspace(0,1,11)[1:-1]);return dict(auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=brier_score_loss(y,p),ece=sum(abs((p[b==i]-y[b==i]).sum()) for i in range(10))/len(y),log_loss=log_loss(y,p,labels=[0,1]))
def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    p1=root/'results/stage5/bbbp_molecule_chemical_annotation.csv';p2=root/'code/stage5/reference/frozen_v1_significant_rules.csv';p3=root/'results/stage5/frozen_smarts_target_sensitivity_overlay_unique_hitgroups.csv';p4=root/'results/stage4/pampa/pampa_predictions_by_seed.csv';p5=root/'results/stage4/pampa/pampa_mean_seed_metrics.csv';p6=root/'results/stage4/analysis/molecule_target_sensitivity.csv'
    d=pd.read_csv(p1);assert len(d)==582 and not d.duplicated(['encoder','parent_ik']).any(); assert set(d.encoder)=={'xgb','gine'}
    # Independently verify frozen sensitivity values against Stage IV molecular predictions.
    src=pd.read_csv(p6);src=src[src.evaluation.eq('BBBP_test')]; j=d.merge(src,on=['encoder','evaluation','parent_ik'],suffixes=('','_stage4'),validate='one_to_one');assert len(j)==582
    assert np.allclose(j.score_range_HVI,j.score_range_HVI_stage4,rtol=0,atol=1e-12)
    assert np.allclose(d.score_range_HVI,d[['prediction_H','prediction_V','prediction_I']].max(axis=1)-d[['prediction_H','prediction_V','prediction_I']].min(axis=1),atol=1e-12)
    rule=pd.read_csv(p2);pattern=rule.loc[rule.bit.eq(456),'smarts'].item();assert pattern=='[#6]-[#6](=[#8])-[#8]';pat=Chem.MolFromSmarts(pattern)
    chem=d[d.encoder.eq('xgb')][['parent_ik','canon_smiles','MolWt','MolLogP','TPSA']].sort_values('parent_ik').reset_index(drop=True)
    mols=[Chem.MolFromSmiles(s) for s in chem.canon_smiles];assert all(m is not None for m in mols)
    chem['fragment']=np.array([m.HasSubstructMatch(pat) for m in mols],int);assert chem.fragment.sum()==62
    assert len(chem)==291; assert np.isfinite(chem[['MolWt','MolLogP','TPSA']]).all().all()
    for c in ['MolWt','MolLogP','TPSA']:chem[c+'_z']=(chem[c]-chem[c].mean())/chem[c].std(ddof=0)
    cov=['MolWt_z','MolLogP_z','TPSA_z']; cols=['fragment']+cov
    X=sm.add_constant(chem[cols]); vif=pd.DataFrame({'term':cols,'VIF':[variance_inflation_factor(X.to_numpy(),i+1) for i in range(len(cols))]});vif.to_csv(out/'c14_vif.csv',index=False)
    desc=chem.groupby('fragment')[['MolWt','MolLogP','TPSA']].agg(['mean','std','median']);desc.to_csv(out/'c14_descriptor_by_fragment.csv')
    archived=pd.read_csv(p3); fits=[]; coef=[]; diagnostics=[]; boot_rows=[]; input_rows=[]
    rng=np.random.default_rng(20261126);boots=rng.integers(0,len(chem),size=(5000,len(chem)))
    for enc in ['xgb','gine']:
        g=chem.merge(d[d.encoder.eq(enc)][['parent_ik','canon_smiles','MolWt','MolLogP','TPSA','score_range_HVI','scaffold_smiles']],on=['parent_ik','canon_smiles'],suffixes=('','_check'),validate='one_to_one');assert len(g)==291
        for c in ['MolWt','MolLogP','TPSA']:assert np.allclose(g[c],g[c+'_check'])
        y=g.score_range_HVI.to_numpy();hit=g.fragment.eq(1);orig=archived[(archived.encoder==enc)&(archived.bits.astype(str)=='456')&(archived.metric=='score_range_HVI')].iloc[0];assert abs(y[hit].mean()-y[~hit].mean()-orig.mean_difference)<1e-12
        input_rows.append(g[['parent_ik','fragment','MolWt','MolLogP','TPSA','score_range_HVI']].assign(encoder=enc))
        for name,terms in [('unadjusted',['fragment']),('adjusted',cols),('adjusted_quadratic',cols+[c+'_sq' for c in cov])]:
            for c in cov:g[c+'_sq']=g[c]**2
            A=sm.add_constant(g[terms]); model=sm.OLS(y,A).fit(cov_type='HC3',use_t=True); ci=model.conf_int(); fits.append(dict(encoder=enc,model=name,n=len(y),n_hit=int(hit.sum()),n_nonhit=int((~hit).sum()),mean_hit=y[hit].mean(),mean_nonhit=y[~hit].mean(),fragment_beta=model.params['fragment'],se_HC3=model.bse['fragment'],ci_low=ci.loc['fragment',0],ci_high=ci.loc['fragment',1],p_HC3=model.pvalues['fragment'],r2=model.rsquared,adjusted_r2=model.rsquared_adj))
            for c in A.columns:coef.append(dict(encoder=enc,model=name,term=c,beta=model.params[c],se_HC3=model.bse[c],ci_low=ci.loc[c,0],ci_high=ci.loc[c,1],p_HC3=model.pvalues[c]))
            if name=='adjusted':
                av=A.to_numpy(); bs=np.array([np.linalg.lstsq(av[b],y[b],rcond=None)[0][1] for b in boots]);boot_rows.append(dict(encoder=enc,bootstrap_reps=len(bs),mean=bs.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
                # Treat molecules with the same nonempty Murcko scaffold as clusters; acyclic molecules as separate units.
                groups=np.array([f'scaffold:{v}' if pd.notna(v) and v else f'acyclic:{k}' for v,k in zip(g.scaffold_smiles,g.parent_ik)])
                cl=sm.OLS(y,A).fit(cov_type='cluster',cov_kwds={'groups':groups},use_t=True); cc=cl.conf_int().loc['fragment']; diagnostics.append(dict(encoder=enc,n_scaffold_clusters=len(set(groups)),cluster_beta=cl.params['fragment'],cluster_se=cl.bse['fragment'],cluster_ci_low=cc.iloc[0],cluster_ci_high=cc.iloc[1],cluster_p=cl.pvalues['fragment']))
    fr=pd.DataFrame(fits);fr['p_holm_two_encoders']=fr.groupby('model')['p_HC3'].transform(lambda x:multipletests(x,method='holm')[1]);fr.to_csv(out/'c14_models.csv',index=False);pd.DataFrame(coef).to_csv(out/'c14_coefficients.csv',index=False);pd.DataFrame(boot_rows).to_csv(out/'c14_bootstrap.csv',index=False);pd.DataFrame(diagnostics).to_csv(out/'c14_scaffold_cluster_sensitivity.csv',index=False);pd.concat(input_rows).to_csv(out/'c14_inputs.csv',index=False)
    # PAMPA: match historical parent_ik-sorted fold construction and raw score calibration.
    p=pd.read_csv(p4); assert len(p)==19020 and not p.duplicated(['target','seed','parent_ik']).any();assert set(p.target)==set('HVI');assert set(p.seed)==set(range(42,62));assert p.groupby(['target','parent_ik']).size().eq(20).all();assert p.groupby('parent_ik').gold.nunique().eq(1).all();assert p.groupby('parent_ik').PUBCHEM_CID.nunique().eq(1).all()
    av=p.groupby(['parent_ik','target']).prediction.mean().unstack().sort_index();y=p.drop_duplicates('parent_ik').set_index('parent_ik').loc[av.index].gold.to_numpy(int);assert len(y)==317 and y.sum()==213
    raw=[]
    for t in 'HVI':raw.append(dict(target=t,**metrics(y,av[t].to_numpy().clip(0,1))))
    raw=pd.DataFrame(raw);expected=pd.read_csv(p5);check=raw.merge(expected,on='target',suffixes=('','_archived'))
    for c in ['auroc','auprc','brier','ece']:assert np.allclose(check[c],check[c+'_archived'],atol=1e-12,rtol=0)
    raw.to_csv(out/'c17_raw_metrics.csv',index=False); raw_diff=raw.set_index('target').brier['I']-raw.set_index('target').brier['H']
    records=[]; oof=[]; assignments=[]; fold_fits=[]; base=[]
    for seed in range(42,92):
        folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(av,y));fold_id=np.empty(len(y),int);q0=np.empty(len(y))
        for k,(tr,te) in enumerate(folds):fold_id[te]=k+1;q0[te]=y[tr].mean()
        assignments.append(pd.DataFrame(dict(split_seed=seed,parent_ik=av.index,fold=fold_id,gold=y)))
        base.append(dict(split_seed=seed,**metrics(y,q0)))
        for t in 'HVI':
            x=av[t].to_numpy();q=np.full(len(y),np.nan)
            for k,(tr,te) in enumerate(folds):
                lr=LogisticRegression(C=1e6,solver='lbfgs').fit(x[tr,None],y[tr]);q[te]=lr.predict_proba(x[te,None])[:,1];fold_fits.append(dict(split_seed=seed,target=t,fold=k+1,n_train=len(tr),n_test=len(te),n_pos_train=int(y[tr].sum()),n_pos_test=int(y[te].sum()),slope=lr.coef_[0,0],intercept=lr.intercept_[0],n_iter=lr.n_iter_[0]))
            assert np.isfinite(q).all();records.append(dict(split_seed=seed,target=t,**metrics(y,q)));oof.append(pd.DataFrame(dict(split_seed=seed,target=t,parent_ik=av.index,gold=y,fold=fold_id,raw_score=x,calibrated_probability=q)))
    met=pd.DataFrame(records);met.to_csv(out/'c17_per_split_metrics.csv',index=False);pd.concat(oof).to_csv(out/'c17_oof_predictions.csv',index=False);pd.concat(assignments).to_csv(out/'c17_fold_assignments.csv',index=False);pd.DataFrame(fold_fits).to_csv(out/'c17_fold_calibrator_parameters.csv',index=False);pd.DataFrame(base).to_csv(out/'c17_prevalence_baseline_per_split.csv',index=False)
    s=[]
    for n in [3,20,50]:
        sub=met[met.split_seed<42+n]
        for t,grp in sub.groupby('target'):
            for metric in ['auroc','auprc','brier','ece','log_loss']:
                z=grp[metric];s.append(dict(n_repeats=n,target=t,metric=metric,mean=z.mean(),sd=z.std(ddof=1),min=z.min(),max=z.max()))
    pd.DataFrame(s).to_csv(out/'c17_metric_summary.csv',index=False)
    old=met[met.split_seed<=44].groupby('target')[['brier','ece']].mean(); assert np.allclose(old.loc[list('HVI')].brier,[.2006,.2010,.1990],atol=.00005);assert np.allclose(old.loc[list('HVI')].ece,[.0491,.0510,.0409],atol=.00005)
    wide=met.pivot(index='split_seed',columns='target',values='brier');diff=pd.DataFrame({'split_seed':wide.index,'brier_H':wide.H,'brier_V':wide.V,'brier_I':wide.I,'I_minus_H':wide.I-wide.H}).reset_index(drop=True);diff['raw_I_minus_H']=raw_diff;diff['absolute_gap_reduced']=diff.I_minus_H.abs()<abs(raw_diff);diff['I_lower_brier']=diff.I_minus_H<0;diff['absolute_gap_reduction_fraction']=1-diff.I_minus_H.abs()/abs(raw_diff);diff.to_csv(out/'c17_brier_differences_by_split.csv',index=False)
    ew=met.pivot(index='split_seed',columns='target',values='ece'); ed=pd.DataFrame({'split_seed':ew.index,'ece_H':ew.H,'ece_V':ew.V,'ece_I':ew.I,'I_minus_H':ew.I-ew.H}).reset_index(drop=True); ed['raw_I_minus_H']=raw.set_index('target').ece['I']-raw.set_index('target').ece['H']; ed['absolute_gap_reduced']=ed.I_minus_H.abs()<ed.raw_I_minus_H.abs(); ed.to_csv(out/'c17_ece_differences_by_split.csv',index=False)
    diff_summary=[]
    for n in [3,20,50]:
        g=diff.iloc[:n];z=g.I_minus_H;diff_summary.append(dict(n_repeats=n,raw_I_minus_H=raw_diff,mean_I_minus_H=z.mean(),sd=z.std(ddof=1),min=z.min(),max=z.max(),n_absolute_gap_reduced=int(g.absolute_gap_reduced.sum()),n_I_lower_brier=int(g.I_lower_brier.sum()),relative_reduction_of_absolute_mean_gap=1-abs(z.mean())/abs(raw_diff)))
    pd.DataFrame(diff_summary).to_csv(out/'c17_brier_difference_summary.csv',index=False)
    meta={'input_sha256':{str(x.relative_to(root)):sha(x) for x in [p1,p2,p3,p4,p5,p6]},'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'statsmodels':statsmodels.__version__,'rdkit':rdBase.rdkitVersion},'fragment':pattern,'comment14':'OLS with HC3 t-based pointwise intervals; two-encoder Holm p correction; quadratic descriptor and scaffold-cluster sensitivity; paired molecule bootstrap (5000, seed 20261126); all conditional on frozen predictions, exploratory','comment17':'50 stratified five-fold splits seeds 42–91 inclusive; parent_ik sorted; 20 seed-averaged raw score per molecule (unclipped for calibrator); raw evaluation clipped; LogisticRegression C=1e6 lbfgs defaults; identical folds across H/V/I; sample SD over splits; no independent replication or training-seed resampling','validation':'Stage IV score ranges, original SMARTS hit counts/group differences, original PAMPA metrics, and original three-split calibrated Brier/ECE reproduced'}
    (out/'analysis_manifest.json').write_text(json.dumps(meta,indent=2))
    print('C14 models\n',fr.to_string(index=False));print('VIF\n',vif.to_string(index=False));print('C14 bootstrap\n',pd.DataFrame(boot_rows).to_string(index=False));print('C14 clusters\n',pd.DataFrame(diagnostics).to_string(index=False));print('C17 original splits\n',met[met.split_seed<=44].to_string(index=False));print('C17 summary\n',pd.DataFrame(s).query('n_repeats==50').to_string(index=False));print('C17 paired delta\n',pd.DataFrame(diff_summary).to_string(index=False));print('C17 baseline mean\n',pd.DataFrame(base).mean(numeric_only=True).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();main(args.root,args.out)
