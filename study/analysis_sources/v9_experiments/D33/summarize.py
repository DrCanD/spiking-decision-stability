"""Validate the D33 output arrays and emit denominators for reporting."""
import csv,sys,time,json,hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
def write(file,rows):
    with open(file,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(ref,truth,cand):
    if cand.ndim==1:cand=cand[:,None]
    same=ref[:,None]==cand
    oldcorrect=ref[:,None]==truth[:,None]
    newcorrect=cand==truth[:,None]
    n=cand.size
    diff=int((~same).sum());wrong=int((~same&~oldcorrect&~newcorrect).sum())
    lost=int((oldcorrect&~newcorrect).sum())
    gained=int((~oldcorrect&newcorrect).sum())
    assert wrong+lost+gained==diff
    changed=(~same).any(1)
    return dict(n=n,changed=diff,changed_percent=100*diff/n,targets=len(ref),vulnerable=int(changed.sum()),
        vulnerable_percent=100*changed.mean(),correct=int(newcorrect.sum()),accuracy=100*newcorrect.mean(),
        lost=lost,gained=gained,wrong_to_other_wrong=wrong,
        changed_if_correct=int((changed&oldcorrect[:,0]).sum()),
        changed_if_incorrect=int((changed&~oldcorrect[:,0]).sum()))
def scoretable(directory):
    pc=(directory=='grid_pc')
    tag='pc' if pc else 'a100'
    allrows=[];summaries=[];overlap=[];stability=[];by_case=[]
    table={}
    for prefix in ('tf','fp'):
        true_y=np.load(prefix+'/reset.npz')['label']
        if pc:
            z=np.load(prefix+'/ideal.npz')
            safe=z['guaranteed']
            r=z['ref']
            qr=np.load(prefix+'/rounding.npz')['safe']
            assert (~qr|safe).all()
        else:
            z=np.load('replica/'+prefix+'.npz')
            safe=z['margins'].min(1)>8192
            r=z['r']
            assert np.all(abs(z['margins'].min(1))>8192)
        table[prefix]=(r,safe,true_y)
        summaries.append(dict(device=tag,prefix=prefix,n=len(r),certified=int(safe.sum()),
               certified_percent=100*safe.mean(),correct=int((r==true_y).sum()),
               correct_certified=int((safe&(r==true_y)).sum()),
               wrong_certified=int((safe&(r!=true_y)).sum()),
               conditional_coverage_on_correct=100*safe[r==true_y].mean(),
               conditional_coverage_on_wrong=100*safe[r!=true_y].mean()))
        d=Path(directory)
        record=json.loads((d/(prefix+'.json')).read_text())
        order=np.random.default_rng(97000).permutation(10000)
        targets=order[5000:];pred=order[:5000];m=np.arange(5000)
        reference=r[targets];labels=true_y[targets];guarantee=safe[targets]
        grid_masks={}
        allrows.append(dict(device=tag,prefix=prefix,policy='reset',analysis='simple',**metrics(reference,labels,reference)))
        sample_caught={}
        for mode in ('raw','fraction','clip','half'):
            g=np.load(d/(prefix+'_'+mode+'.npz'))
            assert np.array_equal(targets,g['targets']) and np.array_equal(pred,g['predecessors'])
            assert np.array_equal(reference,g['ref']) and np.array_equal(labels,g['labels'])
            assert np.array_equal(guarantee,g['certified'])
            assign=g['assign']
            assert all(np.array_equal(pred[assign[:,i]],np.random.default_rng(97001+i).permutation(pred)) for i in range(3))
            cls=g['classes']
            assert cls.shape==(5000,5000) and cls.max()<10
            assert not g['ambiguous'].size, 'Run exact tie check before reporting.'
            mask=(cls!=reference[:,None]).any(1)
            grid_masks[mode]=mask
            adversary=g['most_adverse']
            assert np.array_equal(mask,cls[m,adversary]!=reference)
            assert np.array_equal(mask,g['margin']<0)
            paired=cls[m[:,None],assign]
            replays=g['replays'].argmax(2)
            assert replays.shape==(len(cls),4)
            yhat=replays[:,:3]
            select=replays[:,3]
            stats=metrics(reference,labels,cls)
            saved=record['modes'][mode]
            assert saved['changed']==stats['changed'] and saved['targets_changed']==stats['vulnerable']
            assert saved['correct']==stats['correct'] and saved['near']==0
            if mode in ('clip','fraction'):
                assert saved['outside']==0
                assert not (mask&guarantee).any()
            caught=(paired!=reference[:,None]).any(1)
            sample_caught[mode]=caught
            assert np.all(~caught|mask)
            for desc,ar in [('full_ideal',cls),('sample_ideal',paired),('sample_real',yhat),
                            ('seed_97001',yhat[:,0]),('seed_97002',yhat[:,1]),('seed_97003',yhat[:,2]),
                            ('selected_minimum_ideal',cls[m,adversary]),('selected_minimum_real',select)]:
                allrows.append(dict(device=tag,prefix=prefix,policy=mode,analysis=desc,**metrics(reference,labels,ar)))
            stability.append(dict(device=tag,prefix=prefix,policy=mode,targets=len(reference),guaranteed=int(guarantee.sum()),
               n_full=cls.size,n_predecessors=len(pred),outside_units=int(saved['outside']),outside_percent=100*saved['outside']/(len(pred)*2048),
               n_changed=stats['changed'],n_vulnerable=int(mask.sum()),sample_ideal_detected=int(caught.sum()),
               recovery_percent=100*caught.sum()/mask.sum() if mask.any() else None,
               n_vulnerable_and_certified=int((mask&guarantee).sum()),
               n_vulnerable_and_correct=int((mask&(reference==labels)).sum()),
               fp_replay_changed=int((mask&(select!=reference)).sum()),fp_replay_same_class=int((mask&(select==cls[m,adversary])).sum()),
               fp_replay_additional=int((~mask&(select!=reference)).sum()),
               fp_sample_diff=int((paired!=yhat).sum()),fp_sample_detected=int((reference[:,None]!=yhat).any(1).sum()),
               fp_sample_guaranteed_changed=int(((reference[:,None]!=yhat).any(1)&guarantee).sum()),
               fp_sample_order_sensitive=int((yhat!=yhat[:,0:1]).any(1).sum())))
            print(tag,prefix,mode,stats['changed'],int(mask.sum()),int(caught.sum()),int((mask&(select!=reference)).sum()),'fp diff',int((paired!=yhat).sum()),flush=True)
            if pc and (Path(prefix)/('grid_full_'+mode+'.npz')).exists():
                f=np.load(Path(prefix)/('grid_full_'+mode+'.npz'))
                assert np.array_equal(f['id'],targets[mask])
                assert np.array_equal(f['scores'],g['replays'][mask,3])
        for a,b in combinations(grid_masks,2):
            A=grid_masks[a];B=grid_masks[b]
            overlap.append(dict(device=tag,prefix=prefix,mode_a=a,mode_b=b,n_a=int(A.sum()),n_b=int(B.sum()),
                both=int((A&B).sum()),a_only=int((A&~B).sum()),b_only=int((B&~A).sum()),neither=int((~A&~B).sum())))
        for i,index in enumerate(targets):
            by_case.append(dict(device=tag,prefix=prefix,id=int(index),class_id=int(labels[i]),reset=int(reference[i]),
                 guaranteed=int(guarantee[i]),**{k:int(a[i]) for k,a in grid_masks.items()},
                 **{k+'_three':int(a[i]) for k,a in sample_caught.items()}))
    v=table['tf'][0]!=table['fp'][0]
    q=table['tf'][1]!=table['fp'][1]
    precision=dict(device=tag,reset_changed=int(v.sum()),status_changed=int(q.sum()),both=int((v&q).sum()),
                   reset_only=int((v&~q).sum()),status_only=int((~v&q).sum()),neither=int((~v&~q).sum()))
    for key,rows in [('metrics',allrows),('coverage',summaries),('stability',stability),('overlap',overlap),
                     ('cases',by_case),('precision',[precision])]:
        write(tag+'_'+key+'.csv',rows)
if __name__=='__main__':
    for d in sys.argv[1:] or ['grid_a100','grid_pc']:scoretable(d)
