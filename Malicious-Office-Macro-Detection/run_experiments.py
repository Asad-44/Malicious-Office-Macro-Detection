"""Member B: paper-aligned reproduction, using pre-extracted numeric feature CSVs.
No Office files or macros are opened/executed. No original data redistributed.
"""
from __future__ import annotations
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name] = '1'
import argparse, csv, hashlib, json, platform, sys, time, warnings
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import sklearn, scipy
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from threadpoolctl import threadpool_limits

SEED=42
FEATURES={'Obfuscation':slice(0,77),'Keywords':slice(77,123),'Combined':slice(0,123)}
MODELS=['RF','SVM','KNN','MLP']
# Published Table 7: FAR, precision, recall, accuracy, F1; Table 8: detection rate (called precision).
PAPER={
 ('RF','Obfuscation'):(.083,.982,.994,.981,.988,.923),('RF','Keywords'):(.012,.997,.995,.993,.996,.856),('RF','Combined'):(.015,.997,.997,.994,.997,.953),
 ('MLP','Obfuscation'):(.138,.971,.979,.958,.975,.739),('MLP','Keywords'):(.013,.997,.995,.994,.996,.793),('MLP','Combined'):(.035,.993,.994,.989,.993,.907),
 ('SVM','Obfuscation'):(.203,.957,.961,.932,.959,.799),('SVM','Keywords'):(.022,.995,.987,.986,.991,.788),('SVM','Combined'):(.028,.994,.992,.988,.993,.817),
 ('KNN','Obfuscation'):(.092,.980,.984,.971,.982,.792),('KNN','Keywords'):(.020,.996,.992,.990,.994,.757),('KNN','Combined'):(.028,.994,.992,.988,.993,.735),
}
METRICS=['far','precision','recall','accuracy','f1']

def read_csv(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f); header=next(r); rows=list(r)
    if len(set(header))!=len(header) or any(len(row)!=len(header) for row in rows):
        raise ValueError(f'Malformed or duplicate header: {path}')
    a=np.asarray(rows,dtype=np.float64)
    if not np.all(np.isfinite(a)) or np.any(a<0) or np.any(a!=np.floor(a)):
        raise ValueError(f'Unexpected values: {path}')
    return header,a

def load_data(dataset):
    names=['ds1_prepared','combined_features','obfuscation_features','suspicious_features','ds2_combined','ds2_obfuscation','ds2_suspicious']
    d={}; manifest={}
    for name in names:
        p=dataset/(name+'.csv'); h,a=read_csv(p); d[name]=(h,a)
        manifest[name+'.csv']={'shape':list(a.shape),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    h,a=d['ds1_prepared']; h2,b=d['ds2_combined']; y=a[:,-1].astype(np.int64); x=a[:,:-1]
    assert h[-1]=='label' and h[:-1]==h2 and x.shape==(16673,123) and b.shape==(2885,123)
    assert Counter(y.tolist())=={0:2939,1:13734}, 'Unexpected label values/counts'
    for ob,kw,co in [('obfuscation_features','suspicious_features','combined_features'),('ds2_obfuscation','ds2_suspicious','ds2_combined')]:
        assert len(d[ob][0])==77 and len(d[kw][0])==46
        assert d[ob][0]+d[kw][0]==d[co][0]
        assert np.array_equal(np.column_stack([d[ob][1],d[kw][1]]),d[co][1])
    assert d['combined_features'][0]==h[:-1] and np.array_equal(d['combined_features'][1],x)
    y2=np.ones(len(b),dtype=np.int64)  # Dataset 2 class documented by paper; CSV has no label column.
    return x,y,b,y2,manifest

def build_model(name,seed):
    if name=='RF': return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    if name=='SVM': return Pipeline([('scale',StandardScaler()),('model',SVC(kernel='rbf',C=1.0,gamma='scale',cache_size=128))])
    if name=='KNN': return Pipeline([('scale',StandardScaler()),('model',KNeighborsClassifier(n_neighbors=3, n_jobs=1))])
    if name=='MLP': return MLPClassifier(hidden_layer_sizes=(150,),max_iter=500,random_state=seed)
    raise ValueError(name)

def binary_metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),far=float(fp/(fp+tn)) if fp+tn else None,
                precision=float(precision_score(y,p,zero_division=0)),recall=float(recall_score(y,p,zero_division=0)),
                accuracy=float(accuracy_score(y,p)),f1=float(f1_score(y,p,zero_division=0)))

_DATA=None
def init_worker(x,y,b,y2):
    global _DATA; _DATA=(x,y,b,y2)

def run_task(task):
    protocol,model,features,seed,fold,train,test=task
    x,y,b,y2=_DATA; s=FEATURES[features]; tr=x[train,s]; ty=y[train]
    if protocol=='external': te=b[:,s]; yy=y2
    else: te=x[test,s]; yy=y[test]
    classifier=build_model(model,seed)
    with threadpool_limits(limits=1),warnings.catch_warnings(record=True) as found:
        warnings.simplefilter('always'); t=time.perf_counter(); classifier.fit(tr,ty); fit_sec=time.perf_counter()-t
        t=time.perf_counter(); pred=classifier.predict(te); pred_sec=time.perf_counter()-t
    obj=classifier.named_steps['model'] if isinstance(classifier,Pipeline) else classifier
    result=dict(protocol=protocol,model=model,features=features,seed=seed,fold=fold,train_n=len(ty),test_n=len(yy),
                train_benign=int(sum(ty==0)),test_benign=int(sum(yy==0)),fit_seconds=fit_sec,predict_seconds=pred_sec,
                n_iter=int(obj.n_iter_) if model=='MLP' else None,warnings=' | '.join(str(w.message) for w in found))
    if protocol=='external':
        tp=int(sum(pred==1)); result.update(tp=tp,fn=int(len(yy)-tp),detection_rate=tp/len(yy));
        # Do not publish precision or FAR on a positive-only dataset.
    else: result.update(binary_metrics(yy,pred))
    return result

def write_rows(path,rows):
    if not rows: return
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)

def summarize(rows,out):
    base=[]; comparisons=[]
    ex={(r['model'],r['features']):r for r in rows if r['protocol']=='external'}
    for model in MODELS:
        for features in FEATURES:
            fold=[r for r in rows if r['protocol']=='primary_cv' and (r['model'],r['features'])==(model,features)]
            if len(fold)!=5: continue
            target=PAPER[model,features]; e=ex.get((model,features)); row={'model':model,'features':features,'n_features':FEATURES[features].stop-FEATURES[features].start,'n_folds':5}
            for k,ref in zip(METRICS,target):
                vals=np.array([r[k] for r in fold]); mean=float(vals.mean()); std=float(vals.std(ddof=1))
                row[k+'_mean']=mean; row[k+'_sd']=std
                comparisons.append(dict(model=model,features=features,dataset='DS1',metric=k,paper=ref,reproduced=mean,signed_difference=mean-ref,absolute_difference=abs(mean-ref),sd=std))
            for k in ['tn','fp','fn','tp']: row['cv_total_'+k]=sum(r[k] for r in fold)
            row['mean_fit_seconds']=float(np.mean([r['fit_seconds'] for r in fold])); row['warnings_count']=sum(bool(r['warnings']) for r in fold)
            if e:
                row['ds2_detection_rate']=e['detection_rate']; row['ds2_tp']=e['tp']; row['ds2_fn']=e['fn']; row['ds2_fit_seconds']=e['fit_seconds']
                comparisons.append(dict(model=model,features=features,dataset='DS2',metric='detection_rate',paper=target[-1],reproduced=e['detection_rate'],signed_difference=e['detection_rate']-target[-1],absolute_difference=abs(e['detection_rate']-target[-1]),sd=''))
            base.append(row)
    write_rows(out/'summary.csv',base); write_rows(out/'paper_comparison.csv',comparisons)
    extras=[]
    for protocol in ['primary_cv','repeat_cv','grouped_cv']:
        for seed in sorted({r['seed'] for r in rows if r['protocol']==protocol}):
            fold=[r for r in rows if r['protocol']==protocol and r['seed']==seed and (r['model'],r['features'])==('RF','Combined')]
            if len(fold)!=5: continue
            row=dict(protocol=protocol,seed=seed,n_folds=5)
            for k in METRICS:
                vals=[r[k] for r in fold]; row[k+'_mean']=float(np.mean(vals)); row[k+'_sd']=float(np.std(vals,ddof=1))
            extras.append(row)
    write_rows(out/'rf_robustness.csv',extras)
    return base

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',type=Path,required=True); ap.add_argument('--output',type=Path,default=Path('results')); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--primary-only',action='store_true',help='Skip RF additional seed and grouped tests.'); args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    print('Auditing all 7 CSVs...',flush=True); x,y,b,y2,manifest=load_data(args.dataset)
    groups=np.unique(x,axis=0,return_inverse=True)[1]; idx=np.arange(len(y));
    print('Verified dataset: DS1',x.shape,Counter(y.tolist()),'DS2',b.shape,'feature groups',len(np.unique(groups)),flush=True)
    config={'paper_doi':'10.3390/app132212101','python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'dataset_manifest':manifest,'primary_seed':SEED,'folds':5,'splitter':'StratifiedKFold(shuffle=True, random_state=42)','model_params':{m:str(build_model(m,SEED)) for m in MODELS},'feature_slices':{'Obfuscation':[0,77],'Keywords':[77,123],'Combined':[0,123]},'dataset2_labels':'All 1 per paper; no label in CSV','scaling':'StandardScaler fitted in each SVM/KNN training fold only; MLP raw features per paper description','original_notebook_status':'Repository listing verified; source cells unavailable; implementation independently reconstructed from published settings.','assumptions':'Unspecified parameters scikit-learn 1.7.1 defaults; stratified shuffled 5-fold and seed 42 chosen for reproducibility. No relabeling/deduplication.','extra_validation':not args.primary_only}
    (args.output/'run_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y))
    coverage=np.zeros(len(y),dtype=int)
    for tr,te in splits:
        assert not set(tr)&set(te) and len(tr)+len(te)==len(y); coverage[te]+=1
    assert np.all(coverage==1)
    tasks=[]
    for model in MODELS:
        for features in FEATURES:
            for fold,(tr,te) in enumerate(splits,1): tasks.append(('primary_cv',model,features,SEED,fold,tr,te))
            tasks.append(('external',model,features,SEED,0,idx,None))
    if not args.primary_only:
        for seed in [43,44]:
            for fold,(tr,te) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=seed).split(x,y),1): tasks.append(('repeat_cv','RF','Combined',seed,fold,tr,te))
        for fold,(tr,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,groups),1):
            assert not set(groups[tr])&set(groups[te]), 'Group leakage'
            tasks.append(('grouped_cv','RF','Combined',SEED,fold,tr,te))
    # Prioritize RF, SVM, KNN; schedule MLP fits concurrently, then supplementary tests.
    print(f'Starting {len(tasks)} model fits using {args.workers} process workers...',flush=True)
    rows=[]; start=time.perf_counter()
    log=args.output/'training_log.jsonl'
    with log.open('w',encoding='utf-8') as f:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(x,y,b,y2)) as pool:
            future_to_task={pool.submit(run_task,t):t for t in tasks}
            for future in as_completed(future_to_task):
                result=future.result(); rows.append(result); f.write(json.dumps(result)+'\n'); f.flush()
                key='detection_rate' if result['protocol']=='external' else 'f1'
                print(f"{len(rows):02}/{len(tasks)} {result['protocol']:11} {result['model']:3} {result['features']:11} seed {result['seed']} fold {result['fold']} {key}={result[key]:.5f} fit={result['fit_seconds']:.2f}s",flush=True)
                write_rows(args.output/'fold_and_external_metrics.csv',rows)
    rows.sort(key=lambda r:(r['protocol'],r['model'],r['features'],r['seed'],r['fold'])); write_rows(args.output/'fold_and_external_metrics.csv',rows)
    base=summarize(rows,args.output)
    assert len(base)==12 and all('ds2_detection_rate' in r for r in base)
    assert sum(r['protocol']=='primary_cv' for r in rows)==60 and sum(r['protocol']=='external' for r in rows)==12
    for r in base:
        assert sum(r['cv_total_'+k] for k in ['tn','fp','fn','tp'])==16673 and r['ds2_tp']+r['ds2_fn']==2885
    print(f'COMPLETE: {len(rows)} model fits, {time.perf_counter()-start:.1f}s. Metrics saved to {args.output}.',flush=True)

if __name__=='__main__': main()
