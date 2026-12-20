"""D28. Evaluate three label-independent initial phases of the final hidden layer."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
from fractions import Fraction
import csv, hashlib, json, time
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'D25'/'SHD_71001'
N,T,H=1840,100,256
MODES={'center':np.full(H,128),'staggered':np.arange(H),'zero':np.zeros(H,dtype=int)}
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def writer(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def exact_events(p,num):
    """Nonnegative T<=100 FP64 additions have absolute error <2e-12.
    Re-evaluate every prefix within 1e-10 of a possible jump with exact fractions.
    Input phases are num/256 and are exactly representable in binary64.
    """
    assert p.shape[1]<=100 and p.dtype==np.float64 and np.all((p>=0)&(p<=1))
    values=p.cumsum(1)+num[None,None,:]/256.
    counts=np.floor(values).astype('int16')
    close=np.argwhere(np.abs(values-np.rint(values))<=1e-10)
    for n,t,i in close:
        prefix=sum((Fraction.from_float(float(x)) for x in p[n,:t+1,i]), Fraction(int(num[i]),256))
        counts[n,t,i]=prefix.numerator//prefix.denominator
    z=np.diff(counts,axis=1,prepend=np.zeros_like(counts[:,:1]))
    assert np.all((z==0)|(z==1))
    assert np.array_equal(z.cumsum(1),counts)
    return z.astype('uint8'),len(close)

def run():
    tic=time.perf_counter()
    meta=json.loads((SRC/'forward.json').read_text())
    assert sha(SRC/'p_last.npy')==meta['p_sha']
    assert sha(SRC/'readout.npz')==meta['readout_sha']
    data=np.load(SRC/'readout.npz',allow_pickle=False)
    cert=np.load(SRC/'phase.npz',allow_pickle=False)
    p=np.load(SRC/'p_last.npy',mmap_mode='r',allow_pickle=False)
    ids=data['ids']
    assert np.unique(ids).size==N and p.shape==(N,T,H)
    assert np.array_equal(ids,cert['ids'])
    with (SRC/'records.csv').open() as f:
        records={int(r['id']):r for r in csv.DictReader(f)}
    assert len(records)==N and set(records)==set(ids)
    def col(k):
        return np.array([int(records[i][k]) for i in ids])
    mf=data['mf'].argmax(1)
    labels,sp,sharp=data['labels'],data['speaker'],cert['sharp']
    for key,arr in [('winner',mf),('sharp',sharp),('label',labels),('speaker',sp),('center',data['rounded'].argmax(1))]:
        assert np.array_equal(col(key),arr)
    assert np.array_equal(cert['adverse'],~sharp) and not np.any(cert['uncertain'])
    W,q,b=data['W'],data['q'],data['bias']
    event_counts={}; scores={}; peaks={}; bits={}; changes={}; near={}
    z_center=None
    for mode,nums in MODES.items():
        z=np.empty_like(p,dtype='uint8')
        near[mode]=0
        for start in range(0,N,32):
            s=slice(start,start+32)
            z[s],amb=exact_events(p[s],nums)
            near[mode]+=amb
        if mode=='center':
            z_center=z
        event_counts[mode]=z.sum((1,2)).astype(int)
        peaks[mode]=z.sum(2).max(1).astype(int)
        bits[mode]=(z!=z_center).sum((1,2)).astype(int)
        vals=np.empty((N,20))
        for start in range(0,N,32):
            s=slice(start,start+32)
            vals[s]=np.sum(((z[s]@W.T)+b)*q,axis=1)
        scores[mode]=vals
        changes[mode]=vals.argmax(1)
        np.save(ROOT/(mode+'_events.npy'),np.packbits(z,axis=2,bitorder='little'))
        assert np.all(changes[mode][sharp]==mf[sharp])
        print(mode,peaks[mode].mean(),(changes[mode]!=mf).sum(),(changes[mode]==labels).sum(),flush=True)
    center=changes['center']
    assert np.array_equal(center,col('center'))
    maxerr=float(np.max(np.abs(scores['center']-data['rounded'])))
    assert maxerr<1e-10
    np.savez(ROOT/'scores.npz',ids=ids,**scores)
    details=[]
    for i,idx in enumerate(ids):
        r=dict(id=idx,speaker=sp[i],label=labels[i],mf=mf[i],sharp=int(sharp[i]),adverse=int(~sharp[i]))
        for mode in MODES:
            for key,series in [('choice',changes),('events',event_counts),('peak',peaks),('bits_changed',bits)]:
                r[mode+'_'+key]=series[mode][i]
        details.append(r)
    writer('records.csv',details)
    rows=[]
    for name,group in [('all',np.ones(N,bool)),('4',sp==4),('5',sp==5)]:
        for part,sub in [('all',np.ones(N,bool)),('certified',sharp),('adverse',~sharp)]:
            m=group&sub
            n=int(m.sum())
            ref_peak=peaks['center'][m].mean()
            for mode in MODES:
                pred=changes[mode][m]
                mean=peaks[mode][m].mean()
                row=dict(speaker=name,subset=part,phase=mode,n=n,n_bits=T*H*n,
                         mean_peak=mean,peak_delta_mean=mean-ref_peak,peak_delta_pct=100*(mean/ref_peak-1),
                         peak_lower=(peaks[mode][m]<peaks['center'][m]).sum(),
                         peak_unchanged=(peaks[mode][m]==peaks['center'][m]).sum(),
                         peak_higher=(peaks[mode][m]>peaks['center'][m]).sum(),
                         total_events=event_counts[mode][m].sum(),mean_events=event_counts[mode][m].mean(),
                         bits_changed=bits[mode][m].sum(),bits_changed_pct=100*bits[mode][m].sum()/(T*H*n),
                         any_bit_changed=(bits[mode][m]>0).sum(),mf_changed=(pred!=mf[m]).sum(),
                         center_changed=(pred!=center[m]).sum(),correct=(pred==labels[m]).sum(),
                         mf_correct=(mf[m]==labels[m]).sum())
                for key in ['any_bit_changed','mf_changed','center_changed','correct','mf_correct']:
                    row[key+'_pct']=100*row[key]/n
                row['agree_mf_pct']=100-row['mf_changed_pct']
                row['agree_center_pct']=100-row['center_changed_pct']
                rows.append(row)
    writer('summary.csv',rows)
    summary={'n':N,'T':T,'H':H,'exact_fallbacks':near,'center_max_abs_score_difference':maxerr,
             'center_choice_mismatches':int((center!=col('center')).sum()),
             'certified_n':int(sharp.sum()),'certificate_violations':{k:int((changes[k][sharp]!=mf[sharp]).sum()) for k in MODES},
             'source_sha256':{name:sha(SRC/name) for name in ['p_last.npy','readout.npz','phase.npz','records.csv']},
             'protocol_sha256':sha(ROOT/'README.md'),'code_sha256':sha(Path(__file__)),
             'seconds':time.perf_counter()-tic}
    (ROOT/'checks.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    run()
