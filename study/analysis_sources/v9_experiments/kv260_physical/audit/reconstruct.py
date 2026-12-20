"""Offline mathematical replay from event words and coefficients. No driver imports."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from hashlib import sha256
import json, time
import numpy as np

HERE=Path(__file__).resolve().parent
REF=HERE.parents[1]/'kv260_pc'/'replay'
PIN='9694c650f627ba9f36c965cf281bddb204dbe4516329599b1e92454f32c337ba'
def check(ok,message):
    if not ok: raise ValueError(message)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
def values(a):
    return sha256(a.tobytes(order='C')).hexdigest()
def equal(tag,a,b):
    check(a.shape==b.shape, (tag,a.shape,b.shape))
    if not np.array_equal(a,b):
        p=tuple(np.argwhere(a!=b)[0])
        raise ValueError((tag,p,a[p],b[p]))
def reference():
    check(digest(REF/'manifest.json')==PIN, 'reference manifest')
    m=json.loads((REF/'manifest.json').read_bytes())
    for name,code in m.items():
        if name=='index.json' or name.startswith('data/'):
            check(digest(REF/name)==code, name)
    return json.loads((REF/'index.json').read_bytes())
def read(path):
    with np.load(path,allow_pickle=False) as f:
        check(len(f.files)==len(set(f.files)),'duplicate array')
        return {k:f[k] for k in f.files}
def block(n,step=48):
    for i in range(0,n,step):
        yield slice(i,min(i+step,n))
def decode(events,n):
    sep=events==65535
    check(sep[-1] and sep.sum()==n*100, 'time axis')
    t=sep.cumsum(dtype='i4')[~sep]
    packed=events[~sep]
    col=packed&1023
    mag=packed>>10
    check((col<700).all() and (mag>0).all(),'event encoding')
    bins=np.zeros((n*100,700),'f4')
    np.add.at(bins,(t,col),mag)
    # Bounding the entire absolute row ensures exact integer dot products in FP32.
    check(bins.sum(1).max()*128 < 2**24,'dot width')
    return bins.reshape(n,100,700)
def spikes(p,u):
    c=p.cumsum(axis=1,dtype='u2')
    c+=u[:,None,:]
    tail=(c[:,-1]&255).astype('u1')
    c>>=8
    z=np.empty_like(p)
    z[:,0]=c[:,0]
    np.subtract(c[:,1:],c[:,:-1],out=z[:,1:],casting='unsafe')
    check(z.max()<=1, 'binary outputs')
    return z,tail,c[:,-1].copy()
class Net:
    def __init__(self,d):
        self.x=d
        self.weights=[d[f'region_{r}'].view('i1').reshape(-1,w).astype('f4') for r,w in ((0,256),(2,256),(4,32))]
        self.tab=d['region_15'].view('u1')
        self.params={i:d[f'region_{i}'].view('<i4').astype('i8') for i in [1,3,5,6,7,8,9,10,11,12,13]}
        self.p=np.empty((2,len(d['ids']),100,256),'u1')
        offsets=d['offset']
        for sl in block(len(d['ids'])):
            e=d['events'][offsets[sl.start]:offsets[sl.stop]]
            self.p[0,sl]=self.hidden(decode(e,sl.stop-sl.start),0)
            vals=self.p[0,sl]
            first,_,_=spikes(vals,np.full((len(vals),256),128,'u1'))
            self.p[1,sl]=self.hidden(first,1)
        self.center_counts=(self.p[1].sum(1,dtype='u2')+128)>>8
        self.sum1=self.p[0].sum(1,dtype='u2')
    def hidden(self,x,l):
        n=len(x)
        val=(x.astype('f4',copy=False).reshape(n*100,-1)@self.weights[l]).astype('i8').reshape(n,100,256)
        val+=self.params[1+2*l]
        base=6+l*3
        a=self.params[base].reshape(256,8)
        b=self.params[base+1].reshape(256,8)
        offset=self.params[base+2]
        state=np.zeros((n,256,8),'i8')
        out=np.empty_like(val,'u1')
        for t in range(100):
            state*=a
            state>>=16
            state+=(val[:,t,:,None]*b)>>(10-l)
            v=(state.sum(2)>>4)+offset
            # Both saturations agree after the final 11-bit lookup index is clipped.
            out[:,t]=self.tab[np.clip((v>>3)+1024,0,2047)]
        return out
    def scores(self,z):
        n=len(z)
        pre=(z.astype('f4').reshape(n*100,256)@self.weights[2])[:,:20].astype('i8').reshape(n,100,20)
        inp=((pre+self.params[5])*self.params[13])>>12
        state=np.zeros((n,20),'i8')
        score=np.zeros_like(state)
        for t in range(100):
            state=((state*self.params[12])>>16)+inp[:,t]
            score+=state
        return score
    def group(self,name,g):
        ids=g['id'];n=len(ids)
        accum=np.empty((n,2,256),'u1')
        cnt=np.empty((n,2),'u4')
        score=np.empty((n,20),'i8')
        events=(np.diff(self.x['offset'])[ids]-100).astype('u4')
        mode=-1
        # L1 is independent of L2. Compute every L1 start before replaying the L2 currents.
        init=np.empty((n,256),'u1')
        for j,cmd in enumerate(g['command']):
            if cmd!=99:
                mode=int(cmd)
                v=g['phase'][j,0].copy() if mode else np.full(256,128,'u1')
            check(0<=mode<=4 and g['mode'][j]==mode,'mode')
            init[j]=v
            if mode in (3,4):
                v=(v+self.sum1[ids[j]]).astype('u1')
            accum[j,0]=v
        for sl in block(n):
            idx=ids[sl]
            p1=self.p[0,idx]
            z1,_,counts=spikes(p1,init[sl])
            cnt[sl,0]=counts.sum(1)
            p2=self.p[1,idx]
            changed=np.any(init[sl]!=128,axis=1)
            if np.any(changed):p2[changed]=self.hidden(z1[changed],1)
            s2=p2.sum(1,dtype='u2')
            u2=np.empty_like(init[sl])
            for t,j in enumerate(range(sl.start,sl.stop)):
                if g['command'][j]!=99:
                    w=g['phase'][j,1].copy() if g['mode'][j] else np.full(256,128,'u1')
                u2[t]=w
                if g['mode'][j] in (2,3):
                    w=(w+s2[t]).astype('u1')
                accum[j,1]=w
            z2,_,counts2=spikes(p2,u2)
            if name=='fixed_count':
                equal('fixed per-neuron counts',counts2,self.center_counts[idx])
                check(not np.any(changed),'fixed first state')
            cnt[sl,1]=counts2.sum(1)
            score[sl]=self.scores(z2)
        return dict(id=ids,scores=score,decision=score.argmax(1).astype('u1'),totals=cnt,next_state=accum,n_events=events)
def main():
    start=time.perf_counter()
    index=reference()
    model=Net(read(REF/'data/inputs.npz'))
    print('Central probabilities', round(time.perf_counter()-start,1),flush=True)
    hashes={}
    for d in index['datasets']:
        name=d['name']
        data=read(REF/'data'/(name+'.npz'))
        result=model.group(name,data)
        for k,v in result.items():
            if k!='n_events':
                equal(name+' '+k,v,data[k])
        hashes[name]={k:values(v) for k,v in result.items()}
        print(name,round(time.perf_counter()-start,1),flush=True)
    report=dict(manifest=PIN,code=digest(Path(__file__)),groups=hashes,
                fixed_layer2_equal_per_neuron=int(model.center_counts.size),
                elapsed_s=time.perf_counter()-start)
    (HERE/'reconstruction.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__': main()
