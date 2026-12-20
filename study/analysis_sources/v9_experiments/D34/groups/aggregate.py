"""Report partition accounting and paired elapsed ratios. Data only, no inference."""
from partition import *
import csv
def read(p):return json.loads((here/p).read_text(encoding='utf8'))
def items(p):
    with (here/p).open('r') as f:return list(csv.DictReader(f))
def emit(name,rows):
    with (here/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    r=read('ranks.json');test=read('local/start.json');check=read('checks.json')
    assert test['protocol']==r['protocol']==sha(here/'PROTOCOL.md')
    assert sha(here/'run.py')==test['code'] and check['code']==sha(here/'audit.py')
    stats=items('local/summary.csv')
    q=np.load(here/'local/targets.npz')
    finite=q['finite_changes'];stable=finite==0
    rows=[]
    for t in stats:
        k=t['tree']+'_'+t['depth']
        c=q[k+'_safe_pairs'];w=q[k+'_worst']>8192
        assert np.array_equal(c==5000,w)
        assert int(t['certified_pairs'])==c.sum()
        assert int(t['certified'])==w.sum()
        assert int(t['unknown'])==int(t['uncertain_blocks'])==int(t['false_safe_pairs'])==0
        assert (c+finite<=n).all()
        assert int(t['mixed_loss_pairs'])+int(t['uniform_loss_pairs'])+c.sum()+finite.sum()==n*n
        rows.append(dict(tree=t['tree'],groups=t['groups'],proven_targets=int(w.sum()),proven_pairs=int(c.sum()),
                from_fully_proven_targets=int(c[w].sum()),from_other_targets=int(c[~w].sum()),
                partial_pct_of_saved=100*float(c[~w].sum()/c.sum()),from_stable_targets=int(c[stable].sum()),
                from_nonconstant_targets=int(c[~stable].sum()),nonconstant_with_some=int((c[~stable]>0).sum()),
                nonconstant_total=int((~stable).sum()),stable_total=int(stable.sum()),
                pct_stable_targets_covered=100*float(w.sum()/stable.sum())))
    emit('breakdown.csv',rows)
    setup=read('timed/setup.json')
    assert setup['code']==sha(here/'time_check.py') and setup['timing_plan']==sha(here/'TIMING.md')
    t=items('timed/records.csv')
    assert len(t)==12 and all(int(v['table_differences'])==int(v['near'])==0 for v in t)
    base=np.array([float(v['total_s']) for v in t if v['rep']!='0' and v['mode']=='full'])
    phase=setup['rank_s']
    timing=[]
    for m in ['full','one','pca']:
        subset=[v for v in t if v['rep']!='0' and v['mode']==m]
        assert {v['position'] for v in subset}=={'0','1','2'}
        assert all(int(a['compared'])==n*n and int(a['omitted'])+int(a['evaluated'])==n*n for a in subset)
        if m!='full':
            partial=[a for a in stats if a['tree']=='pca' and a['groups']==('1' if m=='one' else '256')][0]
            assert all(int(v['omitted'])==int(partial['certified_pairs']) and int(v['box_tests'])==int(partial['tests']) for v in subset)
        z=np.array([float(v['total_s']) for v in subset])
        h=np.array([float(v['total_with_setup_s']) for v in subset])
        for key,raw,ref in [('resident',z,base),('plus_tree_boxes',h,base),('plus_common_rank',h+phase,base+phase)]:
            ratios=ref/raw
            timing.append(dict(mode=m,scope=key,s1=raw[0],s2=raw[1],s3=raw[2],median_s=float(np.median(raw)),
                   speed1=ratios[0],speed2=ratios[1],speed3=ratios[2],median_paired_speed=float(np.median(ratios)),
                   ratio_of_medians=float(np.median(ref)/np.median(raw)),
                   elapsed_reduction_vs_full_medians_pct=float(100*(1-np.median(raw)/np.median(ref)))))
    emit('paired_times.csv',timing)
    write(here/'verified.json',dict(end=stamp(),code=sha(here/'aggregate.py'),stable_targets=int(stable.sum()),unchanged_pairs=n*n-int(finite.sum()),
        stable_correct=int(q['correct'][stable].sum()),stable_wrong=int((~q['correct'][stable]).sum()),
        conditions=len(rows),groups_evaluated=sum(int(t['tests']) for t in stats),violations=0,paired_table_entries=9*n*n,different=0))
if __name__=='__main__':main()
