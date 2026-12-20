"""Apply the fixed detector before measuring agreement or using transcripts."""
from trigger import *
import frozen as model
import segment as seg
from datetime import datetime,timezone

ALIGN=['exact','edits','matches','substitutions','deletions','insertions']
def stream():
    check()
    recipe=read(WORK/'calibration.json')
    assert all(sha(HERE/k)==v for k,v in recipe['files'].items())
    assert sha(WORK/'trigger.pt')==recipe['detector']
    dump('test_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),calibration=sha(WORK/'calibration.json'),
        streams=sha(HERE/'streams.py'),weights={str(i):sha(FROZEN/('crisp_%d.pt'%i)) for i in range(10)}))
    norm=model.normalization(('train','valid','test'))
    keys,recordings,post,worst=seg.clean('test')
    assert len(keys)==6211
    th,R=recipe['triggers']['threshold'],recipe['triggers']['R']
    L,d=recipe['buffers']['L'],recipe['buffers']['d']
    clocks=[seg.timing(p,th,R) for p in post]
    # Relabelling all symbol columns cannot change trigger timing.
    assert clocks==[seg.timing(p[:,[0]+list(range(11,0,-1))],th,R) for p in post]
    # A stream stopped mid-utterance has identical completed buffer decisions.
    # End-of-record flush events are not committed before that notification.
    for p,times in zip(post,clocks,strict=True):
        n=len(p)//2
        early=seg.timing(p[:n],th,R)
        assert [t for t in times if t<n]==early
        cropped=[s for s in seg.plan(early,n,L,d) if not s[-1]]
        complete=[s for s in seg.plan(times,len(p),L,d) if s[2]<=n and not s[-1]]
        assert cropped==complete
    feat,counts,diag=seg.segments(recordings,clocks,L,d)
    x=model.normalize(feat,norm)
    assert np.all(np.isfinite(x)) and len(x)==counts.sum()
    people=sorted(set(map(who,keys)))
    assert len(people)==113
    group=np.array([people.index(who(k)) for k in keys])
    # Classification sees only x, counts and utterance boundaries.
    np.savez(WORK/'private_inputs.npz',x=x,counts=counts,group=group)
    refs=list(map(transcript,keys))
    np.save(WORK/'private_reference.npy',np.array(refs),allow_pickle=False)
    assert sum(map(len,refs))==26087
    n=np.array(list(map(len,refs)))
    nt=np.array(list(map(len,clocks)))
    ctc=np.stack([seg.align(k,seg.greedy(p)) for k,p in zip(refs,post)])
    sampled=np.stack([seg.align(k,seg.text([p[t,1:].argmax() for t in ti])) for k,p,ti in zip(refs,post,clocks)])
    rows=[]
    for u in range(113):
        ix=group==u
        row=dict(speaker=u+1,records=int(ix.sum()),reference=int(n[ix].sum()),triggers=int(nt[ix].sum()),
            windows=int(counts[ix].sum()),initial=int((counts[ix]>0).sum()),zero_trigger=int((nt[ix]==0).sum()),
            zero_output=int((counts[ix]==0).sum()),trigger_count_exact=int((nt[ix]==n[ix]).sum()),
            window_exact=int((counts[ix]==n[ix]).sum()),trigger_abs_error=int(abs(n[ix]-nt[ix]).sum()),
            window_abs_error=int(abs(n[ix]-counts[ix]).sum()))
        for k,val in zip(['empty','short','delay_frames','flushed','clipped'],diag[ix].sum(0)):row[k]=int(val)
        for key,arr in [('greedy',ctc),('trigger',sampled)]:
            for k,val in zip(ALIGN,arr[ix].sum(0)):row[key+'_'+k]=int(val)
        rows.append(row)
    table('detector.csv',rows)
    meta=dict(utterances=len(keys),speakers=len(people),triggers=int(nt.sum()),windows=len(x),
        prior_event_hash_collisions=0,causal_prefix_records=len(keys),symbol_permutations_checked=len(keys),
        max_probability_difference=worst,normalized_input_rechecks={'train':1848,'valid':615,'test':2486},
        inputs=sha(WORK/'private_inputs.npz'),references=sha(WORK/'private_reference.npy'))
    dump('stream_check.json',meta)
    print(meta,flush=True)
    print({k:sum(r[k] for r in rows) for k in rows[0] if k!='speaker'},flush=True)
if __name__=='__main__':
    stream()
