"""Shared D49 inputs, mask schedule and aggregate file format. No model dependencies."""
import os
for k in ('MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import csv, hashlib
from pathlib import Path
import numpy as np

SEEDS=(42,123,999,2027,31415,17,73,211,1013,4093)
POLICIES=('early','late','uniform','random','sensitivity')
BUDGETS=(16,32,48)
REPS=12
HERE=Path(__file__).resolve().parent
HASH={
    'split':'1b5e61d1cedee54d02b5d3d8024c2be3d315b188bb7511fe1f6682810705eb77',
    'raw':'4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09',
    'fixed':'fc2a821816eb96c07305e65d3dd51b6dec963cc245e13c5943239b38f67fb80c',
    'detected':'dffcd2cee28e8f37117c0ea168a15797666346369f28d3ce0d7577e44047925b',
    'detected_counts.csv':'07789920eb552aa43efd001f140772776f252f4dc37a0cac7499698eeea019f7',
    'fixed_counts.csv':'75aec989d0753e37f966ae0483712cdbc080fef3a78074772b04007d91010082',
    'detected_decisions.csv':'3255aa61a89f9c7534090dbfb0bdfe17314230a6cbfcba1632d45a24a74124ee',
    'fixed_decisions.csv':'307b05eb2c8dd86189e4c31fd621cdf0ce0138c4cf0d8b54eee5abd385ebe45e',
}

def require(path,key):
    with path.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    assert h==HASH[key],(key,h)

def save(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def load(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def orders(seed,sensitivity):
    for rep in range(1,REPS+1):
        random=np.random.default_rng([4901,seed,rep]).permutation(64)
        a,b=random[random<32],random[random>=32]
        yield 'early',rep,np.r_[a,b]
        yield 'late',rep,np.r_[b,a]
        yield 'uniform',rep,np.column_stack([a,b]).ravel()
        yield 'random',rep,random
    yield 'sensitivity',1,np.argsort(-np.asarray(sensitivity),kind='stable')

def masks(seed,sensitivity):
    yield ('shared',0,1),np.zeros(64,bool)
    for policy,rep,order in orders(seed,sensitivity):
        assert np.array_equal(np.sort(order),np.arange(64))
        previous=np.zeros(64,bool)
        for k in BUDGETS:
            mask=np.zeros(64,bool)
            mask[order[:k]]=True
            assert mask.sum()==k and not (previous & ~mask).any()
            if policy in ('early','late','uniform'):
                assert mask[:32].sum()==dict(early=min(k,32),late=max(k-32,0),uniform=k//2)[policy]
            previous=mask
            yield (policy,k,rep),mask
    yield ('shared',64,1),np.ones(64,bool)

