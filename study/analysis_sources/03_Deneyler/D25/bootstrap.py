"""Fixed-model speaker-cluster percentiles from phase_records.csv.
Rows from all three SSC networks for a given speaker are resampled together.
"""
import sys,csv,numpy as np
from pathlib import Path

def interval(a):
    assert len(a)==498
    # Columns are summed counts; the same speaker indices select every metric.
    rng=np.random.default_rng(72602); samples=[]
    for batch in range(100):
        take=rng.integers(0,len(a),size=(100,len(a)))
        totals=a[take].sum(axis=1)
        samples.append(100*totals[:,1:]/totals[:,:1])
    estimate=100*a.sum(0)[1:]/a[:,0].sum()
    lo,hi=np.percentile(np.concatenate(samples),[2.5,97.5],axis=0,method='linear')
    return np.column_stack((estimate,lo,hi))

def run(d):
    by={};pairs=set()
    with (d/'phase_records.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['model']!='SSC_large':continue
            key=(r['seed'],r['record'])
            assert key not in pairs
            pairs.add(key)
            n=by.setdefault(r['speaker'],np.zeros(4,dtype=np.int64))
            x,y,t=r['archive_mf'],r['archive_center'],r['label']
            n+=np.array([1,x!=y,(y==t)-(x==t),int(r['robust'])])
    assert len(pairs)==61146
    a=np.stack([by[s] for s in sorted(by,key=int)])
    assert (a[:,0]%3==0).all()
    names=['archive_changes_pct','archive_center_minus_mf_pp','robust_pct']
    result=interval(a)
    with (d/'phase_speaker_intervals.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('metric speakers models network_recordings numerator estimate lower_95 upper_95'.split())
        for name,num,triple in zip(names,a.sum(0)[1:],result):
            w.writerow([name,len(by),3,len(pairs),num,*triple])
            print(name,num,*triple)
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'source_data')
