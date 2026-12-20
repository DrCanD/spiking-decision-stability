"""Export SHD reference witness and grid variations."""
import csv,sys,json,shutil
from pathlib import Path
from fractions import Fraction as F
import numpy as np
ROOT=Path(__file__).resolve().parent
def export(d,code):
    d.mkdir(parents=True,exist_ok=True);code.mkdir(parents=True,exist_ok=True)
    base=ROOT/'SHD_71001'
    a=np.load(base/'readout.npz');p=np.load(base/'p_last.npy',mmap_mode='r')
    v=np.load(base/'phase.npz');gr=np.load(base/'grid256/grid.npz');g8=np.load(base/'grid256/curve.npz')
    ids=a['ids']; c=v['winner'];labels=a['labels']
    i=int(np.flatnonzero((a['rounded'].argmax(1)==c)&v['adverse'])[0])
    assert ids[i]==5 and c[i]==5 and v['rival'][i]==18
    cw=v['code'][i];u=v['phase_display'][i]; m=gr['phase_numerator'][i]
    orig=a['mf'][i];mix=a['mixed'][i];r=a['rounded'][i];w=v['worst_scores'][i];g=gr['replay'][i]
    np.savez_compressed(code/'example.npz',p=p[i],q=a['q'],W=a['W'],bias=a['bias'],mf=orig,code=cw,grid=m,
                        minimum=v['min_by_rival'][i],continuous=w,discrete=g,center=r)
    with (d/'phase_witness.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('record neuron prefix_code left_numerator left_denominator interval_phase grid_numerator'.split())
        for h,(t,x,k) in enumerate(zip(cw,u,m)):
            left=1-(sum(map(F,p[i,:t,h]))%1) if t else F(0)
            assert left<=F(x)<1
            writer.writerow([5,h,t,left.numerator,left.denominator,x,k])
    with (d/'phase_scores.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow('record class mf mixed center continuous grid_8bit'.split())
        writer.writerows(zip([5]*20,range(20),orig,mix,r,w,g))
    with (d/'phase_grid.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('record mf continuous_margin grid8_margin grid8_rival grid8_class first_adverse_bit'.split())
        lookup=dict(zip(g8['ids'],(g8['minima'].min(2)<0).T))
        for k,index in enumerate(ids):
            y=lookup.get(index,None)
            bit=1+int(y.argmax()) if y is not None and y.any() else ''
            wr.writerow([index,c[k],v['min_by_rival'][k].min(),gr['minimum'][k].min(),gr['rival'][k],gr['replay'][k].argmax(),bit])
    shutil.copyfile(base/'grid256/phase_grid_curve.csv',d/'phase_grid_curve.csv')
    print('ID',ids[i],'phase=0',sum(cw==0),'n centers',sum(u==.5),'grid levels',len(np.unique(m)),'grid zero',sum(m==0),'grid half',sum(m==128))
    for k,x in zip(('MF','mixed','center','continuous','grid'),(orig,mix,r,w,g)):print(k,x[5],x[18],x[5]-x[18])
if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
