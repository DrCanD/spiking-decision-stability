"""Speaker-paired D32 reports. Rows are never treated as independent contexts."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,csv,numpy as np
R=Path(__file__).resolve().parent
seeds=(42,123,999)
def sha(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def save(name,rows):
    with (R/name).open('w',newline='',encoding='utf8') as f:
        cw=csv.DictWriter(f,fieldnames=list(rows[0]))
        cw.writeheader();cw.writerows(rows)
def load(seed):
    p=R/'main'/f'SSC_{seed}'
    m=json.loads((p/'run.json').read_bytes())
    assert m['raw_sha']==sha(p/'raw.npz') and m['starts_sha']==sha(p/'starts.npy')
    assert all(sha(R/k)==v for k,v in m['source'].items())
    a=dict(np.load(R/f'SSC_{seed}.npz'))
    d=dict(np.load(p/'raw.npz'))
    assert np.array_equal(d['direct'],d['scores'].argmax(-1))
    assert np.array_equal(d['center'],d['direct'][0])
    assert np.array_equal((d['center']==d['mf'])&(d['verdict'][0]==1),a['sharp'])
    solved=d['path']==2
    assert np.all((d['minimum'][solved]>m['rad'])==(d['verdict'][solved]==1))
    assert np.all((d['integer_replay'][solved] < -m['rad'])==(d['verdict'][solved]<0))
    assert np.all((d['path']==0)==((d['direct']!=d['center'])&(d['direct']!=d['mf'])))
    assert not (d['path'][0]==0).any() and (d['path'][1:]==2).sum()==m['full_tests']
    assert np.all(d['witness'][d['verdict']<0]!=d['direct'][d['verdict']<0])
    return d,m
def pct(k,n):return float(100*k/n)
def combine(v):
    a=np.stack(v)
    if a.ndim==3:return np.concatenate(v,axis=1)
    return np.concatenate(v)
def group(models):
    return {k:combine([d[k] for d in models]) for k in ['sp','truth','id','center','mf','direct','verdict','path']}
def main():
    panel=dict(np.load(R/'panel.npz'))
    a=[load(s) for s in seeds]
    data=[d for d,m in a];meta=[m for d,m in a]
    for d in data:
        assert np.array_equal(d['truth'],data[0]['truth']) and np.array_equal(d['id'],panel['test_id'])
        assert np.array_equal(d['sp'],panel['test_sp']) and len(np.unique(d['sp']))==498
    # Resample paired columns. Each sampled column is one speaker across all three networks.
    rng=np.random.default_rng(32032027)
    counts=rng.multinomial(498,np.full(498,1/498),size=10000).astype('f8')
    def ci(x):
        v=x.reshape(3,498).mean(0)
        return np.percentile((counts@v)/498,[2.5,97.5])*100
    stats=[];responses=[];tim=[];cases=[];clus=[]
    for label,models in [*( (s,[d]) for s,d in zip(seeds,data)),('pooled',data)]:
        g=group(models)
        n=len(g['center']);truth=g['truth']
        for ref in ['center','mf']:
            w=g[ref]
            # Raw direct disagreement is a witness for the enclosing family.
            same=g['direct']==w
            verdict=np.where(same,g['verdict'],-1)
            original=verdict[0]==1
            for k in [0,1,4,16,64]:
                rows=slice(1,k+1) if k else slice(0,1)
                c=verdict[rows]
                keeps=same[rows].all(0);cert=(c==1).all(0);adverse=(c==-1).any(0)
                unk=~(cert|adverse)
                assert not np.any(cert&~keeps) and not np.any(~keeps&~adverse)
                group_cert=original&cert
                stat=dict(seed=label,reference=ref,K=k,n=n,matched_preserved=int(keeps.sum()),
                          matched_pct=pct(keeps.sum(),n),matched_any_flip=int((~keeps).sum()),
                          certified=int(cert.sum()),certified_pct=pct(cert.sum(),n),
                          witness=int(adverse.sum()),unresolved=int(unk.sum()),
                          witness_without_raw_flip=int((keeps&adverse).sum()),
                          center_union_certified=int(group_cert.sum()),center_union_pct=pct(group_cert.sum(),n),
                          old_certified=int(original.sum()),old_certified_now_raw_flip=int((original&~keeps).sum()),
                          old_certified_now_witness=int((original&adverse).sum()),
                          certified_correct=int((cert&(w==truth)).sum()),
                          certified_wrong=int((cert&(w!=truth)).sum()),
                          not_old_certified_now_certified=int((~original&cert).sum()))
                stats.append(stat)
                if label=='pooled':
                    for key,value in [('certified',cert),('witness',adverse),('matched_preserved',keeps),
                                     ('matched_change',~keeps),('unseen_by_matched',keeps&adverse),
                                     ('with_center',group_cert),('center_minus_adapted',original.astype(int)-cert.astype(int)),
                                     ('per_exposure_raw_change',(~same[rows]).mean(0)),
                                     ('accuracy_delta',(g['direct'][rows]==truth).mean(0)-(w==truth).astype('f8'))]:
                        lo,hi=ci(value)
                        clus.append(dict(reference=ref,K=k,measure=key,percent=100*value.mean(),low=lo,high=hi))
                if k==0:continue
                initial=w==truth;direct=g['direct'][rows];hit=direct==truth
                ch=~same[rows]
                responses.append(dict(seed=label,reference=ref,K=k,presentations=k*n,changed=int(ch.sum()),
                                    percent=pct(ch.sum(),k*n),right_wrong=int((~hit&initial).sum()),
                                    wrong_right=int((hit&~initial).sum()),wrong_other=int((ch&~initial&~hit).sum()),
                                    correct=int(hit.sum()),accuracy=pct(hit.sum(),k*n),ref_accuracy=pct(initial.sum(),n),
                                    family_adverse_presentations=int((c<0).sum()),family_positive_presentations=int((c>0).sum())))
                seen=np.vstack([np.ones(n,bool),~np.logical_or.accumulate(c<0,0)[:-1]])
                exact=(g['path'][rows]==2)&same[rows]
                tim.append(dict(seed=label,reference=ref,K=k,contexts=k*n,direct_counterexample=int(ch.sum()),
                         variation_success=int(((g['path'][rows]==1)&same[rows]).sum()),exact_needed=int(exact.sum()),
                         exact_reduction_pct=pct(k*n-exact.sum(),k*n),early_states=int(seen.sum()),
                         saved_early_pct=pct(k*n-seen.sum(),k*n),early_exact=int((seen&exact).sum()),
                         total_sweeps_saved_pct=pct(k*n-(seen&exact).sum(),k*n)))
                if k==64 and label!='pooled':
                    for j in range(n):
                        bad=np.flatnonzero(c[:,j]<0)+1
                        flips=np.flatnonzero(ch[:,j])+1
                        cases.append(dict(seed=label,reference=ref,row=j,id=int(g['id'][j]),speaker_rank=int(g['sp'][j]),
                                 label=int(truth[j]),reference_class=int(w[j]),center_prefix_certified=int(original[j]),
                                 matched_flips=len(flips),family_adverse=int((c[:,j]<0).sum()),family_certified=int(cert[j]),
                                 matched_first=int(flips[0]) if len(flips) else -1,adverse_first=int(bad[0]) if len(bad) else -1))
    save('nested.csv',stats);save('matched.csv',responses);save('work.csv',tim);save('by_case.csv',cases)
    save('speaker_intervals.csv',clus)
    pooled=[r for r in stats if r['seed']=='pooled']
    for r in pooled:print(r['reference'],r['K'],r['matched_preserved'],r['certified'],r['witness'],r['unresolved'])
    summary=dict(rows=pooled,matched=[r for r in responses if r['seed']=='pooled' and r['K']==64],
             work=[r for r in tim if r['seed']=='pooled' and r['K']==64],
             experiment={k:sum(m[k] for m in meta) for k in ['elapsed','forward_s','screen_s','exact_s','all_control',
                         'transfer_s','direct_replay_s','full_tests','control_tests','direct_replays','near']},
             largest_error={k:max(m[k] for m in meta) for k in ['center_error','direct_error','exact_error']},
             min_gap=min(m['min_gap'] for m in meta),trial_sha=[m['raw_sha'] for m in meta])
    (R/'results.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=='__main__':main()

