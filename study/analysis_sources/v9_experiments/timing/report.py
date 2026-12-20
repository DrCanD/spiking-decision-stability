"""Summaries for all independent runs. Repeat after timing.py --subset all."""
import numpy as np
from pathlib import Path
import json,csv,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'03_Deneyler/D25'
NAMES=['SHD_71001','SHD_42','SHD_123','SHD_999','SSC_42_full','SSC_123_full','SSC_999_full']
subset=sys.argv[1] if len(sys.argv)>1 else 'all'
target=HERE/subset
def save(name,rows):
    with (target/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)

def data(name):
    x=dict(np.load(target/(name+'.npz')))
    s=np.load(ROOT/name/'phase.npz')
    a=np.load(ROOT/name/'readout.npz')
    if subset=='all':
        trial=dict(np.load(HERE/'adverse'/(name+'.npz')))
        for key in x:
            if key not in ['Q','radius']:
                assert np.array_equal(trial[key],x[key][trial['row']])
    c=a['rounded'].argmax(1);w=a['mf'].argmax(1);y=a['labels'];adverse=s['adverse'];sample=x['row'];sp=a['speaker']
    count=len(c); rep=c.copy();rep[sample]=x['replay'].argmax(1)
    v=x['val'];e=x['endpoint'];l=x['relaxed'];r=int(x['radius']);Q=int(x['Q'])
    yes=np.zeros(count,bool);yes[sample]=v.min(1)< -r
    assert np.all(abs(v)>r) and np.array_equal(yes,rep!=c)
    assert not np.any(yes&~adverse)
    same=c==w
    assert not np.any(~same&~adverse)
    solved=np.zeros(count,bool);solved[sample]=True
    end=np.zeros(count,bool);end[sample]=e.min(1)< -r
    loose=np.zeros(count,bool);loose[sample]=l.min(1)>3*r
    index=np.arange(len(sample));rival=v.argmin(1)
    same_rival=np.zeros(count,bool);same_rival[sample]=e[index,rival]< -r
    assert np.all(~end|yes) and np.all(~loose|~yes)
    results=dict(n=np.ones(count,bool),solved=solved,unrestricted_adverse=adverse,same=same,same_adverse=same&adverse,
                 flips=yes,same_flips=yes&same,diff=~same,diff_flips=yes&~same,mf_not_guaranteed=~same|yes,
                 initially_correct=c==y,correct_to_wrong=(c==y)&yes,
                 correct_and_same=(c==y)&same,correct_and_same_flips=(c==y)&same&yes,
                 wrong_to_correct=(c!=y)&yes&(rep==y),wrong_to_other_wrong=(c!=y)&yes&(rep!=y),
                 endpoint_flips=end,endpoint_chosen_rival=same_rival,loose_certified=loose,
                 unresolved_simple=solved&~(end|loose))
    q=a['q']; tv=np.abs(np.diff(q,axis=0)).sum(0); q0=np.abs(q[0]);rel=tv/q0
    gap=(x['original'][index,x['center']]-x['original'][index,rival])/Q
    drop=gap-v.min(1)/Q
    assert np.all(drop>=0)
    moves=x['movement'][:,0];nonnull=moves>0
    margin0=np.diff(np.partition(x['original'],-2,axis=1)[:,-2:],axis=1)[:,0]/Q
    mech=dict(name=name,n=len(sample),q_tv_relative_median_pct=100*np.median(rel),
        q_tv_relative_min_pct=100*rel.min(),q_tv_relative_max_pct=100*rel.max(),
        q_tv_median=np.median(tv),q_tv_max=tv.max(),median_center_top_gap=np.median(margin0),
        median_initial_margin_to_target=np.median(gap),median_margin_drop=np.median(drop),
        median_drop_pct_of_margin=100*np.median(drop/gap),
        mean_drop_per_moved_spike=drop.sum()/moves.sum(),
        median_drop_per_moved_spike=np.median(drop[nonnull]/moves[nonnull]),
        endpoint_margin_diff_pairs=int((e>v).sum()),relaxation_margin_diff_pairs=int((l<v).sum()),
        endpoint_margin_gap_max=(e-v).max()/Q,relaxation_margin_gap_max=(v-l).max()/Q,
        pairs=len(sample)*(v.shape[1]-1),max_margin_radius=r/Q,min_pair_abs=np.min(abs(v))/Q)
    return results,mech,sp

def stats(name,x):
    n={k:int(a.sum()) for k,a in x.items()}
    return dict(name=name,**n,pct_flips=100*n['flips']/n['n'],pct_same_flips=100*n['same_flips']/n['same'],
                pct_same_adverse_flips=100*n['same_flips']/n['same_adverse'],
                pct_diff_flips=100*n['diff_flips']/n['diff'],
                pct_clean_flips=100*n['correct_and_same_flips']/n['correct_and_same'])
def intervals(name,x,sp):
    keys,inv=np.unique(sp,return_inverse=True)
    assert len(keys)==498
    cols=['n','flips','same','same_adverse','same_flips','diff','diff_flips','correct_and_same','correct_and_same_flips']
    by=np.stack([np.bincount(inv,weights=x[k]).astype(np.int64) for k in cols],1)
    rng=np.random.default_rng(72602)
    totals=np.concatenate([by[rng.integers(0,len(by),size=(100,len(by)))].sum(1) for _ in range(100)])
    rows=[]
    for num,den in [('flips','n'),('same_flips','same'),('same_flips','same_adverse'),('diff_flips','diff'),('correct_and_same_flips','correct_and_same')]:
        l,h=np.percentile(100*totals[:,cols.index(num)]/totals[:,cols.index(den)],[2.5,97.5],method='linear')
        rows.append(dict(name=name,numerator=num,denominator=den,hits=int(x[num].sum()),n=int(x[den].sum()),
                   contributing_speakers=int((by[:,cols.index(num)]>0).sum()),
                   pct=100*x[num].sum()/x[den].sum(),lower_pct=l,upper_pct=h))
    return rows
def main():
    summary=[];mechanism=[];bootstrap=[];all_data=[];all_sp=[]
    for name in NAMES:
        x,m,sp=data(name)
        summary.append(stats(name,x));mechanism.append(m)
        if name.startswith('SSC'):bootstrap+=intervals(name,x,sp)
        all_data.append(x);all_sp.append(sp)
    for group,first,last in [('SHD_large',1,4),('SSC_large',4,7),('all_models',0,7)]:
        merged={k:np.concatenate([a[k] for a in all_data[first:last]]) for k in all_data[0]}
        summary.append(stats(group,merged))
        if group=='SSC_large':
            assert np.array_equal(all_sp[4],all_sp[5]) and np.array_equal(all_sp[4],all_sp[6])
            bootstrap+=intervals(group,merged,np.concatenate(all_sp[4:7]))
            assert merged['same'].sum()==58316 and merged['same_adverse'].sum()==12080
    save('summary',summary);save('mechanism',mechanism);save('ssc_intervals',bootstrap)
    print('PASS',subset,*summary[-3:],sep='\n')
if __name__=='__main__':main()
