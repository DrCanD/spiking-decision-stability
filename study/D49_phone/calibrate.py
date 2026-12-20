"""Rank counters on unlabeled validation data before reading test inputs."""
from design import SEEDS, save, require, np, Path
import argparse, json, re, zipfile, time
import frozen as m

def split(path):
    require(path,'split')
    meta=json.loads(path.read_text(encoding='utf8'))['partitions']
    train,valid,test=(set(meta[k]['subjects']) for k in ('train','valid','test'))
    assert (len(train),len(valid),len(test),len(train|valid|test))==(17,4,9,30)
    return valid,test

def data(raw,subjects):
    require(raw,'raw')
    windows,age=[],[]
    with zipfile.ZipFile(raw) as z:
        ids=sorted((int(match[2]),int(match[1])) for name in z.namelist()
            if (match:=re.fullmatch('RawData/acc_exp([0-9]+)_user([0-9]+).txt',name))
            and int(match[2]) in subjects)
        assert {u for u,s in ids}==subjects
        for u,s in ids:
            stream=m.causal(m.rd341(z,s,u))
            idx=np.arange(0,len(stream)-127,128)[:,None]+np.arange(128)
            windows.append(m.prep(stream[idx],*m.constants()))
            age.append(np.arange(len(idx)))
    return np.concatenate(windows).astype('d').repeat(2,axis=1),np.concatenate(age)

def rank(w,x,age):
    p=m.layer(w,x,0)
    tracker=[]
    r=m.bits(p,'reset',age,tracker)
    c=m.bits(p,'carry',age,tracker)
    p2=m.layer(w,r,1)
    rr=m.bits(p2,'reset',age,tracker)
    rc=m.bits(p2,'carry',age,tracker)
    reference=m.read(w,rr)
    scores=[]
    for index in range(64):
        if index<32:
            alt=r.copy()
            alt[:,:,index]=c[:,:,index]
            spikes=m.bits(m.layer(w,alt,1),'reset',age,tracker)
        else:
            spikes=rr.copy()
            spikes[:,:,index-32]=rc[:,:,index-32]
        diff=m.read(w,spikes)-reference
        assert np.isfinite(diff).all() and (diff[age==0]==0).all()
        diff-=diff.mean(axis=1,keepdims=True)
        scores.append(np.abs(diff).mean())
    return scores

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','split','raw','out'):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    valid,_=split(args.split)
    x,age=data(args.raw,valid)
    print('validation sessions, windows',sum(age==0),len(x),flush=True)
    assert SEEDS==tuple(m.SEEDS)
    rows=[]
    for seed in SEEDS:
        w,_=m.weights(seed,args.weights)
        scores=rank(w,x,age)
        order=np.argsort(-np.asarray(scores),kind='stable')
        for j,i in enumerate(order,1):
            rows.append(dict(seed=seed,rank=j,index=i,score=scores[i],participants=len(valid),
                             sessions=sum(age==0),windows=len(x)))
        print(seed,'elapsed',round(time.monotonic()-t,2),flush=True)
    save(args.out/'calibration.csv',rows)
    print('frozen calibration',m.sha(args.out/'calibration.csv'),flush=True)

if __name__=='__main__':
    main()
