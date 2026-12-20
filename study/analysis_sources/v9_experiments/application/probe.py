import io,zipfile,numpy as np,scipy.signal as signal,scipy.ndimage as nd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]/'inputs'/'har'
RAW=ROOT/'work/extension'
def original(part='train'):
    with zipfile.ZipFile(RAW/'har.zip') as outer:
        archive=io.BytesIO(outer.read('UCI HAR Dataset.zip'))
    with zipfile.ZipFile(archive) as z:
        root='UCI HAR Dataset/'+part+'/'
        def rd(name):
            return np.loadtxt(io.BytesIO(z.read(root+name)),dtype=np.float32)
        y=rd('y_'+part+'.txt').astype(int)
        u=rd('subject_'+part+'.txt').astype(int)
        channels=[rd(f'Inertial Signals/{kind}_{a}_{part}.txt') for kind in ['body_acc','body_gyro','total_acc'] for a in 'xyz']
        return np.stack(channels,axis=-1),u,y
def rd341(z,exp,id):
    def load(name):return np.loadtxt(io.BytesIO(z.read(f'RawData/{name}_exp{exp:02d}_user{id:02d}.txt')))
    return np.column_stack((load('acc'),load('gyro')))
if __name__=='__main__':
    x,u,y=original()
    print(y[:40],x[0,:2],np.flatnonzero((x[:-1,64:]==x[1:,:64]).all((1,2)))[:40],flush=True)
    with zipfile.ZipFile('HAPT_UCI341.zip') as z:
        a=rd341(z,1,1)
    print(a.shape,a[249:251])
    for j in [0,1,8,35,83,100]:
        q=x[j,:,[6,7,8,3,4,5]].T
        mats=[]
        for med in [1,3,5]:
            v=nd.median_filter(a,size=(med,1))
            for f in ['raw','causal','both']:
                sig=signal.butter(3,20,fs=50)
                b=v if f=='raw' else signal.lfilter(*sig,v,axis=0) if f=='causal' else signal.filtfilt(*sig,v,axis=0)
                err=(signal.fftconvolve((b**2).sum(1),np.ones(len(q)),'valid')+(q.astype(float)**2).sum()-2*sum(signal.correlate(kk,tt,'valid') for kk,tt in zip(b.T,q.astype(float).T)))
                k=err.argmin()
                mats.append((round(max(err[k]/q.size,0)**.5,7),int(k),med,f))
        print(j,sorted(mats)[:4])
