"""Regenerate figure CSV tables from compact inputs. Use Python and NumPy only."""
from pathlib import Path
import numpy as np
import csv,sys,shutil
src=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else src.parent
out.mkdir(exist_ok=True,parents=True)
def table(name):
    with (src/name).open() as f:
        return list(csv.DictReader(f))
def write(name,rows):
    with (out/name).open('w',encoding='ascii',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)
def n(r,k):
    return int(r[k])
for t in table('ssc_summary.csv'):
    assert n(t,'n')==20382*3*3
    assert n(t,'correct')-n(t,'correct_center')==n(t,'center_gain')-n(t,'center_loss')
    assert n(t,'vs_center')==sum(n(t,k) for k in ('center_gain','center_loss','center_wrong_other'))
hist=table('ssc_example.csv')
assert len(hist)==8 and hist[3]['record_id']==hist[7]['record_id']=='1966'
assert hist[3]['carry_prediction']=='six' and hist[7]['carry_prediction']=='two'
assert hist[3]['reset_prediction']==hist[7]['reset_prediction']=='two'
assert all(hist[3]['t'+str(k)]==hist[7]['t'+str(k)] for k in range(1,101))
shutil.copyfile(src/'ssc_example.csv',out/'fig1_example.csv')
shutil.copyfile(src/'ssc_summary.csv',out/'fig1.csv')

data=np.load(src/'shd_record5.npz',allow_pickle=False)
p=data['probability'].cumsum(0,dtype=np.int64)
assert p.shape==(100,256) and data['selected'].shape==(256,)
z0,z1=[np.diff((p+phase)//256,axis=0,prepend=0) for phase in (128,data['selected'])]
assert all(np.isin(z,[0,1]).all() for z in [z0,z1])
assert np.array_equal(z0.sum(0),z1.sum(0))
assert z0.sum()==12277 and (z0>z1).sum()==(z0<z1).sum()==2062 and np.any(z0!=z1,axis=0).sum()==249
scores=data['board_scores']
assert scores.argmax(1).tolist()==[5,18]
margins=scores[:,5]-scores[:,18]
assert margins.tolist()==[133387,-206213]
summary=table('shd_summary.csv')
assert [n(t,'changed') for t in summary]==[194,118,63,25,71]
rows=[['condition','presentations','changed','five_margin_center','five_margin_shifted','layer_two_events','displaced_events','predicted']]
for item in summary:
    details=[*margins,z0.sum(),(z0>z1).sum()] if item['condition']=='fixed_count' else ['']*4
    rows.append([item['condition'],item['presentations'],item['changed'],*details,item['predicted']])
write('fig5.csv',rows)
rng=range(1,11)
rows=[['step']+['reset'+str(i) for i in rng]+['selected'+str(i) for i in rng]]
for t in range(100):rows.append([t+1,*z0[t,:10],*z1[t,:10]])
write('fig5_raster.csv',rows)
print('Checked 256 counts, 12,277 spikes, 2,062 displacements, board margins and example words.')
