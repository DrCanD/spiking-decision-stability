"""Check aggregate records and reconstruct all intervals without raw inputs."""
import csv
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent
def read(name):
    with (BASE/name).open(newline='') as f:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]

def check():
    d=read('detector.csv')
    p=read('policies.csv')
    assert [x['participant'] for x in d]==list(range(1,10))
    seeds={r['seed'] for r in p}
    assert len(p)==90 and len(seeds)==10
    for row in d:
        rr=[r for r in p if r['participant']==row['participant']]
        assert len(rr)==10 and {r['seed'] for r in rr}==seeds
        assert row['class_match']<=row['matched']<=min(row['detected'],row['onsets'])
        assert row['total_delay_samples']<=127*row['matched']
        assert row['initialized']==row['sessions']
        for r in rr:
            assert r['windows']==row['detected'] and r['stable']==row['stable']
            assert r['initial']==row['initialized']
            assert r['last_cert_changes']==0
            assert r['last_changes']<=r['windows']-r['certified']
            for k in ['first','both','last']:
                assert r[k+'_correct']-r['reset_correct']==r[k+'_gains']-r[k+'_losses']
                assert r[k+'_gains']+r[k+'_losses']<=r[k+'_stable_changes']
                assert r[k+'_stable_changes']<=r[k+'_changes']<=r['windows']-r['initial']
                assert r[k+'_correct']<=r['stable']
    def aggregate(rows):
        return {k:np.array([sum(r[k] for r in rows if r['participant']==j)
                        for j in range(1,10)]) for k in rows[0] if k not in ('participant','seed')}
    D=aggregate(d)
    P=aggregate(p)
    assert D['sessions'].sum()==19 and D['detected'].sum()==592
    assert P['windows'].sum()==5920 and P['certified'].sum()==2748
    ix=np.random.default_rng(4040).integers(0,9,size=(20000,9))
    out=[]
    def calc(name,num,denom,scale=100.):
        assert (denom>0).all()
        point=num.sum()*scale/denom.sum()
        boot=num[ix].sum(1)*scale/denom[ix].sum(1)
        lo,hi=np.percentile(boot,[2.5,97.5])
        out.append([name,str(num.sum()),str(denom.sum()),*(f'{x:.6f}' for x in (point,lo,hi))])
    calc('temporal_precision_pct',D['matched'],D['detected'])
    calc('temporal_recall_pct',D['matched'],D['onsets'])
    calc('match_class_agreement_pct',D['class_match'],D['matched'])
    calc('mean_delay_seconds',D['total_delay_samples'],D['matched']*50,1.)
    calc('stable_window_pct',D['stable'],D['detected'])
    calc('detector_category_sample_purity_pct',D['category_samples'],128*D['detected'])
    calc('certified_pct',P['certified'],P['windows'])
    calc('certified_stable_pct',P['certified_stable'],P['stable'])
    calc('reset_accuracy_pct',P['reset_correct'],P['stable'])
    for key in ['first','last','both']:
        n=P[key+'_changes']
        calc(key+'_change_pct',n,P['windows'])
        calc(key+'_change_after_initial_pct',n,P['windows']-P['initial'])
        calc(key+'_change_stable_pct',P[key+'_stable_changes'],P['stable'])
        calc(key+'_change_certified_pct',P[key+'_cert_changes'],P['certified'])
        calc(key+'_accuracy_pct',P[key+'_correct'],P['stable'])
        calc(key+'_accuracy_difference_pp',P[key+'_correct']-P['reset_correct'],P['stable'])
    table=[['metric','numerator','denominator','estimate','lower95','upper95']]+out
    if '--write' in sys.argv:
        with (BASE/'summary.csv').open('w',newline='') as f:
            csv.writer(f).writerows(table)
    with (BASE/'summary.csv').open(newline='') as f:
        assert list(csv.reader(f))==table
    print('Verified',len(out),'estimates and participant-cluster intervals.')
if __name__=='__main__':
    check()
