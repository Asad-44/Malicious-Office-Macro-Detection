"""Verify saved execution evidence and aggregate results without modifying data."""
from pathlib import Path
import argparse,csv,json,collections,math,statistics

def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--results',type=Path,default=Path('results')); a=ap.parse_args(); d=a.results
    logs=[json.loads(line) for line in (d/'training_log.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=read(d/'fold_and_external_metrics.csv'); summary=read(d/'summary.csv'); comparison=read(d/'paper_comparison.csv'); cfg=json.loads((d/'run_config.json').read_text(encoding='utf-8'))
    def key(r):return (r['protocol'],r['model'],r['features'],int(r['seed']),int(r['fold']))
    expected=87 if cfg['extra_validation'] else 72
    assert len(logs)==len(rows)==len(set(map(key,logs)))==expected
    assert {key(r) for r in logs}=={key(r) for r in rows}
    assert collections.Counter(r['protocol'] for r in logs)==({'primary_cv':60,'external':12,'repeat_cv':10,'grouped_cv':5} if cfg['extra_validation'] else {'primary_cv':60,'external':12})
    assert len(summary)==12 and len(comparison)==72
    for r in logs:
        if r['protocol']=='external':
            assert r['tp']+r['fn']==r['test_n']==2885 and r['test_benign']==0
            assert math.isclose(r['detection_rate'],r['tp']/2885)
        else:
            tn,fp,fn,tp=[r[k] for k in ['tn','fp','fn','tp']]
            assert tn+fp+fn+tp==r['test_n'] and tn+fp==r['test_benign']
            assert math.isclose(r['accuracy'],(tp+tn)/r['test_n'])
            assert math.isclose(r['f1'],2*tp/(2*tp+fp+fn))
            assert math.isclose(r['far'],fp/(fp+tn))
    for r in summary:
        subset=[v for v in logs if (v['model'],v['features'])==(r['model'],r['features']) and v['protocol']=='primary_cv']
        assert len(subset)==5 and sum(v['test_n'] for v in subset)==16673
        for name in ['f1','accuracy','precision','recall','far']:
            assert math.isclose(float(r[name+'_mean']),statistics.mean(v[name] for v in subset))
            assert math.isclose(float(r[name+'_sd']),statistics.stdev(v[name] for v in subset))
        assert int(r['ds2_tp'])+int(r['ds2_fn'])==2885
        ext=next(v for v in logs if (v['model'],v['features'])==(r['model'],r['features']) and v['protocol']=='external')
        assert math.isclose(float(r['ds2_detection_rate']),ext['detection_rate'])
    for r in comparison:
        assert math.isclose(float(r['signed_difference']),float(r['reproduced'])-float(r['paper']),abs_tol=1e-12)
        assert math.isclose(float(r['absolute_difference']),abs(float(r['signed_difference'])),abs_tol=1e-12)
    print(f'PASS: {expected} unique execution records; correct CV/external counts and all 12 configurations.')
    print('PASS: confusion counts, F1, FAR, accuracy and DS2 rates verified from recorded counts.')
    print('PASS: all five-fold means/SDs, all comparison differences and 72 paper-comparison entries verified.')
    for r in sorted([r for r in logs if r['protocol']=='grouped_cv'],key=lambda r:r['fold']): print(f"Group fold {r['fold']}: n={r['test_n']}; benign={r['test_benign']}; malicious={r['test_n']-r['test_benign']}")
if __name__=='__main__':main()
