"""Calibration only. Reads connected training recordings and archived single symbols."""
from trigger import *
import frozen as model

def align(ref,hyp):
    # Dynamic programming with deterministic diagonal > deletion > insertion priority.
    prev=[(j,0,0,0,j) for j in range(len(hyp)+1)]
    for i,a in enumerate(ref,1):
        row=[(i,0,0,i,0)]
        for j,b in enumerate(hyp,1):
            d,m,s,r,t=prev[j-1]
            best=(d+(a!=b),m+(a==b),s+(a!=b),r,t)
            d,m,s,r,t=prev[j]
            if d+1<best[0]:best=(d+1,m,s,r+1,t)
            d,m,s,r,t=row[-1]
            if d+1<best[0]:best=(d+1,m,s,r,t+1)
            row.append(best)
        prev=row
    edits,m,s,r,t=prev[-1]
    assert edits==s+r+t and len(ref)==m+s+r and len(hyp)==m+s+t
    return np.array([int(edits==0),edits,m,s,r,t],dtype='int64')
def text(pred):
    return ''.join(SYMBOL[q] for q in pred)
def greedy(p):
    q=p.argmax(1)
    return text(q[(q>0)&np.r_[True,q[1:]!=q[:-1]]]-1)
def ticks(nonblank,threshold,R):
    out=[]
    for k in np.flatnonzero(nonblank>=threshold):
        if not out or k>=out[-1]+R:out.append(int(k))
    return out
def timing(p,threshold,R):
    # Only one scalar per frame passes the timing interface.
    return ticks(p[:,1:].astype('float64').sum(1),threshold,R)
def plan(triggers,n,L,d):
    prev=0
    for t in triggers:
        end=t+1+d
        left=max(0,end-L,prev)
        right=min(n,max(0,end))
        ready=max(t+1,right)
        assert 0<=left<=right<=ready<=n
        yield (left,right,ready,t+1,int(end>n))
        prev=right
def segments(eventlist,clocks,L,d):
    features=[]; counts=[]; diagnostics=[]
    for (t,a),triggers in zip(eventlist,clocks,strict=True):
        frames=np.floor(t*50).astype('int64')
        n=int(frames[-1]+1)
        begin=len(features)
        empty=short=delay=flush=partial=0
        for start,stop,ready,at,tail in plan(triggers,n,L,d):
            i,j=np.searchsorted(frames,[start,stop])
            flush+=tail
            partial+=int(stop-start<L)
            if j==i:
                empty+=1
                continue
            assert t[j-1]<ready/50+1.e-12
            if stop-start<5:short+=1
            features.append(model.coded(t[i:j],a[i:j]))
            delay+=ready-at
        counts.append(len(features)-begin)
        assert counts[-1]+empty==len(triggers)
        diagnostics.append([empty,short,delay,flush,partial])
    return np.asarray(features),np.array(counts),np.array(diagnostics)
def clean(part):
    with h5py.File(RAW,'r') as h:
        keys,frames,signatures=data(h,part)
        src='test' if part=='test' else 'train'
        eventlist=[events(h,src,k) for k in keys]
    assert not set(read(WORK/'fitting_ids.json'))&signatures
    if part=='valid':dump('calibration_ids.json',sorted(signatures))
    else:assert not set(read(WORK/'calibration_ids.json'))&signatures
    posterior,worst=apply(frames)
    print('truncated-stream maximum probability discrepancy',worst,flush=True)
    return keys,eventlist,posterior,worst
def calibration():
    check()
    norm=model.normalization()
    w=model.weights(0)
    valid_error=model.validate(0,w)
    keys,events0,post,worst=clean('valid')
    assert len(keys)==1540
    refs=list(map(transcript,keys))
    n=np.array(list(map(len,refs)))
    rows=[]
    for th in [.2,.35,.5,.65,.8]:
        for r in [5,7,9,11]:
            j=np.array([len(timing(p,th,r)) for p in post])
            rows.append(dict(threshold=th,R=r,tokens=int(j.sum()),count_error=int(abs(n-j).sum()),equal=int((n==j).sum())))
    table('trigger_selection.csv',rows)
    b=min(rows,key=lambda u:(u['count_error'],-u['equal'],abs(u['threshold']-.5),u['R'],u['threshold']))
    clocks=[timing(p,b['threshold'],b['R']) for p in post]
    ctc=sum(align(k,greedy(p)) for k,p in zip(refs,post))
    print('calibration',len(n),'tokens',n.sum(),'selected',b,'greedy',ctc,flush=True)
    rows=[]
    for L in [12,16,20,24,28]:
        for d in [-4,0,4,8]:
            x,counts,diag=segments(events0,clocks,L,d)
            pred=model.reset(w,model.normalize(x,norm))
            hyp=np.split(pred,counts.cumsum()[:-1])
            combined=sum(align(k,text(h)) for k,h in zip(refs,hyp,strict=True))
            row=dict(L=L,d=d,tokens=len(pred),exact=int(combined[0]),edits=int(combined[1]),matches=int(combined[2]))
            rows.append(row)
        print('calibration buffers',rows[-4:],flush=True)
    table('buffer_selection.csv',rows)
    c=min(rows,key=lambda u:(u['edits'],-u['exact'],abs(u['d']),u['L'],u['d']))
    selection=dict(triggers=b,buffers=c,reference_symbols=int(n.sum()),records=len(n),ctc=ctc.tolist(),
        validation_max_discrepancy=valid_error,causal_max_discrepancy=worst,detector=sha(WORK/'trigger.pt'),
        files={f:sha(HERE/f) for f in ['protocol.md','trigger.py','frozen.py','segment.py']})
    dump('calibration.json',selection)
    print('selected',c,flush=True)
if __name__=='__main__':
    calibration()
