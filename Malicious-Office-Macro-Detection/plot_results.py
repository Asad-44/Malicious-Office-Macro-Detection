"""Generate result figures and a measured-results report from completed CSVs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_experiments import PAPER,MODELS,FEATURES,METRICS

def load(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--results',type=Path,default=Path('results')); a=ap.parse_args(); p=a.results
    rows=load(p/'summary.csv'); folds=load(p/'fold_and_external_metrics.csv'); extras=load(p/'rf_robustness.csv'); cfg=json.loads((p/'run_config.json').read_text(encoding='utf-8'))
    assert len(rows)==12 and all(r['ds2_detection_rate'] for r in rows)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#22334a','xtick.color':'#22334a','ytick.color':'#22334a'})
    fig,axs=plt.subplots(1,2,figsize=(13,8),sharey=True,layout='constrained')
    y=np.arange(len(rows)); labels=[r['model']+' | '+r['features'] for r in rows]
    for ax,key,ref,title,xlim,labelx in [(axs[0],'f1_mean',4,'DS1: F1-score (5-fold mean)',(94.5,101.6),101.45),(axs[1],'ds2_detection_rate',5,'DS2: detection rate (all malicious)',(63,103),102.7)]:
        actual=np.array([100*float(r[key]) for r in rows]); paper=np.array([100*PAPER[r['model'],r['features']][ref] for r in rows])
        for i in range(len(actual)): ax.plot([paper[i],actual[i]],[i-.14,i+.14],c='#c6ced8',lw=1.4,zorder=1)
        ax.scatter(paper,y-.14,s=34,c='#8a98a9',marker='o',label='Published',zorder=3)
        err=[100*float(r['f1_sd']) for r in rows] if key=='f1_mean' else None
        ax.errorbar(actual,y+.14,xerr=err,fmt='D',ms=5,color='#147f8e',ecolor='#147f8e',capsize=3,lw=1.3,label='Reproduced',zorder=4)
        for i,v in enumerate(actual):ax.text(labelx,i+.14,f'{v:.2f}%',va='center',ha='right',fontsize=9,color='#22334a')
        ax.set_title(title,loc='left',fontweight='bold'); ax.set_xlim(*xlim); ax.set_xlabel('Percent'); ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True)
        ax.set_xticks([95,96,97,98,99,100] if key=='f1_mean' else [65,70,75,80,85,90,95,100]); ax.axvline(100,color='#d4dae0',lw=.9)
    axs[0].set_yticks(y,labels); axs[0].invert_yaxis(); axs[1].legend(loc='lower left',bbox_to_anchor=(0,-.10),ncol=2,frameon=False)
    fig.suptitle('Published vs. reproduced classifier performance',fontsize=18,fontweight='bold',color='#172d45'); fig.savefig(p/'paper_vs_reproduced.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    if extras:
        config_labels=[('Grouped CV' if r['protocol']=='grouped_cv' else 'Stratified CV')+' / seed '+r['seed'] for r in extras]
        fig,axs=plt.subplots(1,2,figsize=(11,4.7),sharey=True,layout='constrained'); yy=np.arange(len(extras))
        for ax,metric,title,ref,xlim in [(axs[0],'f1','F1-score',99.7,(99.25,100.02)),(axs[1],'far','False alarm rate',1.5,(0,5.5))]:
            vals=[100*float(r[metric+'_mean']) for r in extras]; err=[100*float(r[metric+'_sd']) for r in extras]
            ax.axvline(ref,color='#7c8798',linestyle='--',label=f'Paper: {ref:.1f}%')
            for i,r in enumerate(extras):
                col='#c16c3c' if r['protocol']=='grouped_cv' else '#147f8e'; ax.errorbar(vals[i],i,xerr=err[i],fmt='D',color=col,capsize=4,lw=1.5,ms=6)
                ax.text(xlim[1]-.025*(xlim[1]-xlim[0]),i-.22,f'{vals[i]:.3f}%',ha='right',va='center',fontsize=9)
            ax.set_xlim(*xlim); ax.set_title(title,loc='left',fontweight='bold'); ax.set_xlabel('Percent (mean ± fold sample SD)'); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True); ax.legend(loc='lower left',bbox_to_anchor=(0,-.19),frameon=False)
        axs[0].set_yticks(yy,config_labels); axs[0].invert_yaxis(); axs[0].set_ylim(3.5,-.5)
        fig.suptitle('Random Forest — Combined feature repeatability',fontsize=16,fontweight='bold',color='#172d45'); fig.savefig(p/'rf_robustness.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    fmt=lambda v:f'{100*float(v):.3f}%'
    best=max(rows,key=lambda r:float(r['f1_mean'])); external=max(rows,key=lambda r:float(r['ds2_detection_rate']))
    text=['# Member B — Executed results','',f'Completed {len(folds)} actual model fits, including 60 primary CV folds and 12 external DS2 tests. Inputs: supplied numerical features (DS1: 16,673 × 123; DS2: 2,885 × 123). Runtime used Python {cfg["python"].split()[0]}, scikit-learn {cfg["sklearn"]}, NumPy {cfg["numpy"]}.','', '## Primary results','', '| Model | Features | FAR mean | Precision mean | Recall mean | Accuracy mean | F1 mean ± SD | DS2 detection rate | DS2 detected / total |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:text.append('| '+' | '.join([r['model'],r['features'],*(fmt(r[k+'_mean']) for k in ['far','precision','recall','accuracy']),fmt(r['f1_mean'])+' ± '+fmt(r['f1_sd']),fmt(r['ds2_detection_rate']),r['ds2_tp']+' / 2885'])+' |')
    text+=['','## Comparison to paper','', '| Model | Features | Paper F1 | Reproduced F1 | Δ F1 (pp) | Paper DS2 | Reproduced DS2 | Δ DS2 (pp) |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        ref=PAPER[r['model'],r['features']]; f1=float(r['f1_mean']); ext=float(r['ds2_detection_rate']); text.append(f'| {r["model"]} | {r["features"]} | {fmt(ref[4])} | {fmt(f1)} | {100*(f1-ref[4]):+.3f} | {fmt(ref[5])} | {fmt(ext)} | {100*(ext-ref[5]):+.3f} |')
    text+=['',f'Best observed primary F1: **{best["model"]} / {best["features"]}**, {fmt(best["f1_mean"])}. Best observed external detection rate: **{external["model"]} / {external["features"]}**, {fmt(external["ds2_detection_rate"])}. This describes measured results, not selection or tuning using DS2.','', '## RF Combined supplementary validation','', '| Protocol | Seed | F1 mean ± SD | FAR mean | Accuracy mean |','|---|---:|---:|---:|---:|']
    for r in extras:text.append(f'| {r["protocol"]} | {r["seed"]} | {fmt(r["f1_mean"])} ± {fmt(r["f1_sd"])} | {fmt(r["far_mean"])} | {fmt(r["accuracy_mean"])} |')
    reps=[float(r['f1_mean']) for r in extras if r['protocol'] in ('primary_cv','repeat_cv')]
    if len(reps)>1:text+=['',f'Across {len(reps)} stratified CV seed means: F1 {fmt(np.mean(reps))} ± {fmt(np.std(reps,ddof=1))} (SD across seed means). This is separate from the SD within a five-fold run.']
    group_rows=[r for r in folds if r['protocol']=='grouped_cv' and r['model']=='RF' and r['features']=='Combined']
    if group_rows:
        total={k:sum(int(r[k]) for r in group_rows) for k in ('tn','fp','fn','tp')}
        pooled_far=total['fp']/(total['fp']+total['tn']); pooled_f1=2*total['tp']/(2*total['tp']+total['fp']+total['fn'])
        text+=['',f'Grouped folds have unequal total/benign counts because identical vectors must stay together. The unweighted mean FAR is therefore not the same as pooled out-of-fold FAR: **{fmt(pooled_far)}**. Pooled F1 is **{fmt(pooled_f1)}**. The standard row-level RF Combined pooled FAR is {fmt(float(next(r for r in rows if r["model"]=="RF" and r["features"]=="Combined")["cv_total_fp"])/2939)}.']
    warnings=[r for r in folds if r['warnings']]; text+=['', '## Execution and limitations','',f'- Fits with recorded warnings: {len(warnings)}. See `training_log.jsonl` for their exact text and MLP iteration counts.', '- Paper Table 7 uses five-fold cross-validation; seed, shuffling and unspecified settings were independently chosen or defaults. SVM/KNN standardisation was fitted inside each fold. MLP was not standardised; paper described SVM/KNN scaling only.', '- DS2 is entirely malicious; the Table 8 metric described as precision is interpreted here as detection rate / recall. It does not estimate specificity or real-world precision.', '- DS1 has 6,387 distinct combined feature vectors among 16,673 rows. Standard row-level CV is retained for fidelity, while grouped CV separates identical vectors. Identical features do not prove identical documents; no document identifiers/family labels were provided.', '- The authors’ notebook source cells could not be inspected; the code is independently reconstructed from the paper. The results are an approximate experimental reproduction; not a claim of exact agreement.', '- Input matrices were structurally validated against each other, but original Excel-to-CSV conversion provenance was not independently verified.', '- Original citation: Chen, X., Wang, W., and Han, W. (2023), *Malicious Office Macro Detection: Combined Features with Obfuscation and Suspicious Keywords*, Applied Sciences 13(22), 12101, DOI https://doi.org/10.3390/app132212101.', '- Disclose AI assistance and verify the methodology yourself before submitting.']
    (p/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('Wrote paper comparison and RF robustness charts and measured RESULTS.md')

if __name__=='__main__':main()
