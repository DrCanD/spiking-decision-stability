"""Recreate the compact extracts from the local study archive, without training or board access."""
from pathlib import Path
from hashlib import sha256
import csv,sys,subprocess,re
import numpy as np

out = Path(__file__).resolve().parent
study = Path(sys.argv[1])
ssc_h5 = Path(sys.argv[2])
V = study/'v9_experiments'
S = V/'stream_calibration'
pc = V/'kv260_pc'
physical = V/'kv260_physical'/'verified'/'evidence'/'full'
def read(f):
    with np.load(f,allow_pickle=False) as item:
        return dict(item)
def dump(name,rows):
    with (out/name).open('w',encoding='ascii',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)
def key_names():
    t = subprocess.check_output(['h5dump','-d','/extra/keys',str(ssc_h5)]).decode('utf8')
    keys = re.findall(r'"([a-z]+)"', t.split('DATA {',1)[1].split('}',1)[0])
    assert len(keys)==35
    return keys

# Counts summed over all auditory channels per time bin. No audio or speaker IDs.
words = key_names()
test = study/'03_Deneyler'/'D11B_Yuksek_Dogruluk'/'ssc100_test.npy'
x = np.load(test,mmap_mode='r')
assert x.shape==(20382,100,700) and x.dtype==np.uint8
net = S/'allcarry_SSC_42_full'
src = read(net/'source.npz')
pred = src['rounded'].argmax(1)
labels = src['labels']
h = sha256(b'(20382, 100, 700)|torch.uint8')
for start in range(0,len(x),128):h.update(x[start:start+128].tobytes())
h.update(labels.astype('int64').tobytes())
assert h.hexdigest().startswith('969723102b02')
rows = [['order_seed','position','record_id','input_word','reset_prediction','carry_prediction']+['t'+str(t) for t in range(1,101)]]
for seed in (93532,93533):
    run = read(net/f'all_mixed_{seed}.npz')
    order=run['order']
    if seed==93532:
        target=order[np.flatnonzero(run['pred'][order]!=pred[order])[0]]
        assert target==1966
    pos=int(np.flatnonzero(order==target)[0])
    assert run['restart'].sum()==1 and run['restart'][0] and pos>=3
    for i in range(pos-3,pos+1):
        ident=int(order[i])
        rows.append([seed,i+1,ident,words[labels[ident]],words[pred[ident]],words[run['pred'][ident]],*x[ident].sum(1).tolist()])
assert rows[4][3:6]==['two','two','six'] and rows[8][3:6]==['two','two','two']
dump('ssc_example.csv',rows)

# Independently verify the paired classification counts against all nine order/network pairs.
summary = list(csv.DictReader((S/'summary_SSC_42_123_999'/'pooled.csv').open(encoding='utf8')))
keep = ['mode','n','correct_center','correct','vs_center','center_loss','center_gain','center_wrong_other',
        'flip_rate_lo','flip_rate_hi','accuracy_pp_lo','accuracy_pp_hi']
stats=[keep]
for mode in ('last_mixed','all_mixed'):
    t = next(s for s in summary if s['mode']==mode and s['scope']=='all')
    full=np.zeros(7,np.int64)
    for nseed in (42,123,999):
        source=read(S/f'allcarry_SSC_{nseed}_full'/'source.npz')
        a=source['rounded'].argmax(1)
        assert np.array_equal(labels,source['labels'])
        for seed in (93532,93533,93534):
            tag='last' if mode.startswith('last') else 'allcarry'
            b=read(S/f'{tag}_SSC_{nseed}_full'/f'{mode}_{seed}.npz')['pred']
            ok=a==labels
            better=b==labels
            full+=[len(a),ok.sum(),better.sum(),(a!=b).sum(),(ok&~better).sum(),(~ok&better).sum(),((a!=b)&~ok&~better).sum()]
    assert full.tolist()==[int(t[k]) for k in keep[1:8]]
    stats.append([t[k] for k in keep])
dump('ssc_summary.csv',stats)

# Software reconstruction from the saved final-layer integer probability bytes.
p=np.load(pc/'results'/'probability_bytes.npy',mmap_mode='r')[5,1].copy()
w=read(pc/'replay'/'data'/'fixed_count.npz')
assert w['id'][5]==5 and np.all(w['phase'][5,0]==128)
u=w['phase'][5,1]
assert np.array_equal(u,read(pc/'results'/'fixed_count.npz')['phase'][5])
reset=read(physical/'center.npz')
fixed=read(physical/'fixed_count.npz')
free=read(physical/'free_count.npz')
inputs=read(pc/'replay'/'data'/'inputs.npz')
assert inputs['labels'][5]==5
scores=[]
for r0,case in [(128,reset),(u,fixed)]:
    assert case['id'][5]==5 and case['totals'][5,1]==12277
    z=np.diff((p.cumsum(0,dtype=np.int64)+r0)//256,axis=0,prepend=0)
    W=inputs['region_4'].view('i1').reshape(256,32)[:,:20]
    bias,decay,gain=(inputs['region_'+str(i)].view('<i4').astype('i8') for i in [5,12,13])
    y=(((z@W)+bias)*gain)>>12
    state=np.zeros(20,'i8')
    accum=np.zeros(20,'i8')
    for vals in y:
        state=((state*decay)>>16)+vals
        accum+=state
    assert np.array_equal(accum,case['scores'][5])
    scores.append(accum)
np.savez_compressed(out/'shd_record5.npz',probability=p,selected=u,board_scores=np.stack(scores))
summary=[['condition','presentations','changed','predicted']]
for name,case in [('free_count',free),('fixed_count',fixed)]:
    assert np.array_equal(case['id'],reset['id'])
    changed=case['decision']!=reset['decision']
    assert np.array_equal(changed,~read(pc/'results'/(name+'.npz'))['cert'])
    summary.append([name,len(changed),changed.sum(),changed.sum()])
for tag in ('first','last','both'):
    n=k=0
    for order in ('random','speaker'):
        for seed in (93532,93533,93534):
            data=read(physical/f'{tag}_{order}_{seed}.npz')
            ids=data['id']
            assert len(np.unique(ids))==1840
            n+=len(ids)
            k+=(data['decision']!=reset['decision'][ids]).sum()
    summary.append([tag,n,k,''])
dump('shd_summary.csv',summary)
print('Passed paired checks and exact score reconstruction from integer bytes.')
