"""D40. Run with Python -B and point to the application module and inputs."""
import os
import sys
import re
import io
import zipfile
import csv
import hashlib
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier

HOME=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve()
OUT.mkdir(exist_ok=True, parents=True)
from portable import rd341, causal, prep, sha

TRAIN=[1,3,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26]
TEST=[2,4,9,10,12,13,18,20,24]
assert not set(TRAIN)&set(TEST)

def write(name,rows):
    with open(OUT/name,'w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)

def features(a):
    t=np.arange(63,len(a),16)
    v=a[t[:,None]+np.arange(-63,1)].astype(float)
    x=np.hstack([v.mean(1),v.std(1),v.min(1),v.max(1),np.sqrt(np.square(np.diff(v,axis=1)).mean(1))])
    return t,x

def detect(a,detector):
    t,x=features(a)
    pred=detector.predict(x)
    state=0
    prev=-1
    accepted=[]
    suppressed=0
    for i,p in zip(t,pred):
        if prev==p and p!=state:
            state=p
            if p:
                if accepted and i-accepted[-1][0]<128:
                    suppressed+=1
                else:
                    accepted.append((i,p))
        prev=p
    return np.asarray(accepted,dtype=int).reshape(-1,2), suppressed

def annotate(segments,s,u,N):
    y=np.zeros(N,int)
    onsets=[]
    for _,usr,k,a,b in segments[segments[:,0]==s]:
        assert usr==u and 1<=a<=b<=N and not y[a-1:b].any(),(s,u,k,a,b,N)
        y[a-1:b]=k
        if 1<=k<=6:
            onsets.append((a-1,k))
    y[y>6]=0
    return y,sorted(onsets)

def build():
    archive=HOME/'HAPT_UCI341.zip'
    assert sha(archive)=='4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
    # Frozen UCI HAR training-set statistics from the original application.
    r={'mean':np.array([-0.0007941407128844833,-0.0002519475821828831,-0.00030594373988669605,0.0047664819428883875,-0.002092036722618734,-0.0008822890760157504,0.8058247175452649,0.029005340778209793,0.08012145667555876]),
       'sd':np.array([0.1970566786641477,0.12652482342822816,0.10837171681051705,0.40885607395562923,0.38304269777665256,0.2583926339112173,0.4103212075801934,0.39971353113330815,0.35406689685019704])}
    print('versions',np.__version__,sklearn.__version__,flush=True)
    features_train=[]
    labels_train=[]
    with zipfile.ZipFile(archive) as z:
        seg=np.loadtxt(io.BytesIO(z.read('RawData/labels.txt')),dtype=int)
        sessions=sorted((int(q[2]),int(q[1])) for name in z.namelist()
                        if (q:=re.fullmatch('RawData/acc_exp([0-9]+)_user([0-9]+).txt',name)))
        for u,s in sessions:
            if u in TRAIN:
                a=causal(rd341(z,s,u))
                y,_=annotate(seg,s,u,len(a))
                t,x=features(a)
                features_train.append(x)
                labels_train.append(y[t])
        det=RandomForestClassifier(n_estimators=160,random_state=4040,n_jobs=2,min_samples_leaf=10,
                                   max_features='sqrt',bootstrap=True,class_weight='balanced_subsample')
        det.fit(np.concatenate(features_train),np.concatenate(labels_train))
        print('trained on',len(features_train),'sessions and',sum(map(len,labels_train)),'hops',flush=True)
        frozen=[]
        for u,s in sessions:
            if u not in TEST:
                continue
            raw=rd341(z,s,u)
            a=causal(raw)
            triggers,supp=detect(a,det)
            # Verify that stopping the signal at its midpoint gives the same prefix.
            h=len(raw)//2
            prefix=causal(raw[:h])
            assert np.array_equal(a[:h],prefix)
            assert np.array_equal(triggers[triggers[:,0]<h],detect(prefix,det)[0])
            assert (np.diff(triggers[:,0])>=128).all()
            frozen.append((u,s,a,triggers,supp))
        assert len(frozen)==19
        rows=[]
        inputs=[]
        for u,s,a,triggers,supp in frozen:
            # Only this scoring phase looks at the test annotations.
            valid=triggers[:,0]+128<len(a)
            t,p=triggers[valid].T
            y,onsets=annotate(seg,s,u,len(a))
            unused=onsets.copy()
            delays=[]
            same=0
            for i,v in zip(t,p):
                for j,(o,k) in enumerate(unused):
                    if 0<=i-o<=127:
                        delays.append(i-o)
                        same+=int(v==k)
                        unused.pop(j)
                        break
            idx=t[:,None]+np.arange(1,129)
            truth=y[idx]
            stable=(truth[:,0]>0)&(truth==truth[:,0,None]).all(1)
            label=np.where(stable,truth[:,0]-1,-1)
            x=prep(a[idx],r['mean'],r['sd'])
            inputs.append(dict(user=np.full(len(x),u),session=np.full(len(x),s),label=label,x=x,
                               start=t+1,age=np.arange(len(t))))
            rows.append(dict(participant=TEST.index(u)+1,sessions=1,samples=len(a),onsets=len(onsets),
                    detected=len(t),matched=len(delays),class_match=same,total_delay_samples=sum(delays),
                    stable=int(stable.sum()),tail=int((~valid).sum()),suppressed=supp,
                    initialized=int(len(t)>0),category_samples=int((truth==p[:,None]).sum())))
        data={k:np.concatenate([a[k] for a in inputs]) for k in inputs[0]}
        np.savez_compressed(OUT/'detected_private.npz',**data)
        totals=[{k:(j if k=='participant' else sum(x[k] for x in rows if x['participant']==j))
                 for k in rows[0]} for j in range(1,10)]
        write('detector.csv',totals)
        print('totals',{k:sum(r[k] for r in totals) for k in totals[0] if k!='participant'},flush=True)

if __name__=='__main__':
    build()
