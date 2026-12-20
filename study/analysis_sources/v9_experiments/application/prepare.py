from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from probe import original,rd341,ROOT,RAW
import numpy as np,hashlib,time,json,io,zipfile,re
from scipy import signal
H=Path(__file__).resolve().parent
def sha(file):
    with open(file,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(data,p):
    p.write_text(json.dumps(data,default=lambda x:x.item(),indent=2))
def prep(x,mu,sd):
    v=((x-mu)/sd).reshape(len(x),8,8,2,9).mean(3).reshape(len(x),8,72)
    return np.pad(v.astype('float32'),((0,0),(0,0),(0,56)))
def lp(x,order,fc):
    b,a=signal.butter(order,fc,fs=50.)
    v,_=signal.lfilter(b,a,x,axis=0,zi=signal.lfilter_zi(b,a)[:,None]*x[0])
    return v
def causal(x):
    v=np.pad(x,((2,0),(0,0)),mode='edge')
    v=np.median(np.lib.stride_tricks.sliding_window_view(v,3,axis=0),axis=-1)
    raw=lp(v,3,20.)
    acc=raw[:,:3];body=acc-lp(acc,1,.3)
    return np.column_stack([body,raw[:,3:],acc]).astype('float32')
def blocks(u,x,y):
    # link only adjacent original windows with exactly matching 64-sample payload
    link=(u[1:]==u[:-1])&(x[:-1,64:]==x[1:,:64]).all((1,2))
    ix=np.flatnonzero(np.r_[True,~link]);parts=[];seq=[]
    for j,(start,end) in enumerate(zip(ix,np.r_[ix[1:],len(u)])):
        for lane in range(2):
            sub=np.arange(start+lane,end,2)
            if len(sub):parts.append(sub);seq.append(np.full(len(sub),2*j+lane))
    idx=np.concatenate(parts);assert np.array_equal(np.sort(idx),np.arange(len(u)))
    return idx,np.concatenate(seq),link
def prepare():
    meta=json.loads((ROOT/'outputs/extension/har_data.json').read_text())
    raw=H/'HAPT_UCI341.zip'
    assert sha(raw)=='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
    assert sha(RAW/'har.zip')==meta['raw']['har.zip']
    x,u,y=original()
    train=np.isin(u,meta['partitions']['train']['subjects'])
    mus=x[train].mean((0,1),dtype=np.float64)
    sd=x[train].std((0,1),dtype=np.float64)
    for k in ['train','valid','test']:
        src=RAW/f'har_{k}.npz'
        assert sha(src)==meta['partitions'][k]['sha256']
        a=np.load(src)
        if k=='test':x,u,y=original('test')
        mask=np.isin(u,meta['partitions'][k]['subjects'])
        assert np.array_equal(prep(x[mask],mus,sd),a['x'])
        assert np.array_equal(y[mask]-1,a['y']) and np.array_equal(u[mask],a['u'])
    assert set(meta['partitions']['test']['subjects'])==set(u)
    idx,sess,link=blocks(u,x,y)
    raw240=prep(x,mus,sd)
    np.savez(H/'reference.npz',ids=idx,x=raw240[idx],user=u[idx],label=y[idx]-1,session=sess,links=link,mean=mus,sd=sd)
    ledger=[];res=[]
    with zipfile.ZipFile(raw) as z:
        assert z.testzip() is None
        segments=np.loadtxt(io.BytesIO(z.read('RawData/labels.txt')),dtype=int)
        for member in sorted(z.namelist()):
            m=re.fullmatch('RawData/acc_exp([0-9]+)_user([0-9]+).txt',member)
            if not m:continue
            exp,user=map(int,m.groups())
            if user not in set(u):continue
            a=rd341(z,exp,user)
            xy=causal(a)
            assert np.isfinite(xy).all()
            pos=len(a)//2
            assert np.array_equal(xy[:pos],causal(a[:pos]))
            lbl=np.zeros(len(a),int)
            rows=segments[segments[:,0]==exp]
            for _,sub,t,begin,stop in rows:
                assert sub==user and begin>=1 and stop<=len(a) and begin<=stop
                assert (lbl[begin-1:stop]==0).all()
                lbl[begin-1:stop]=t
            for lane in range(2):
                starts=np.arange(64*lane,len(a)-127,128)
                w=starts[:,None]+np.arange(128)
                zlab=lbl[w]
                stable=(zlab[:,0]>0)&(zlab[:,0]<=6)&(zlab==zlab[:,:1]).all(1)
                labels=np.where(stable,zlab[:,0]-1,-1)
                v=prep(xy[w],mus,sd)
                res.append(dict(x=v,user=np.full(len(v),user),exp=np.full(len(v),exp),lane=np.full(len(v),lane),session=np.full(len(v),exp*2+lane),start=starts,label=labels,end_label=lbl[starts+127],history=np.arange(len(v)),has_transition=(zlab>6).any(1),unlabelled=(zlab==0).any(1)))
                ledger.append(dict(exp=exp,user=user,lane=lane,samples=len(a),duration_s=len(a)/50,windows=len(v),stable=stable.sum()))
    assert len(ledger)==38
    v={k:np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez(H/'stream.npz',**v)
    info=dict(archive=sha(raw),ref=sha(RAW/'har.zip'),ref_inputs=sha(H/'reference.npz'),inputs=sha(H/'stream.npz'),har_links=link.sum(),har_input_mismatches=0,proc={k:sha(H/k) for k in ('prepare.py','protocol.md','probe.py')},
              subjects=np.unique(v['user']).tolist(),sessions=len(ledger)//2,seconds=sum(f['duration_s'] for f in ledger[::2]),
              nonoverlap=sum(f['windows'] for f in ledger[::2]),labelled=sum(f['stable'] for f in ledger[::2]),
              overlap=len(v['x']),labelled_overlap=(v['label']>=0).sum(),session_ledger=ledger)
    dump(info,H/'inputs.json')
    print(json.dumps({k:i for k,i in info.items() if k!='session_ledger'},default=lambda a:a.item()),flush=True)
if __name__=='__main__':prepare()

