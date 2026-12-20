"""Independently replay the compact prefix codes using Python fractions."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import csv,json
import numpy as np
from events import ROOT,SRC

def read(name):
    with (ROOT/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def events(probabilities,u):
    previous=0
    output=[]
    for x in probabilities:
        u+=x
        current=int(u)
        output.append(current-previous)
        previous=current
    return np.array(output)

def run():
    d=np.load(SRC/'readout.npz',allow_pickle=False)
    phase=np.load(SRC/'phase.npz',allow_pickle=False)
    assert np.array_equal(d['ids'],phase['ids'])
    P=np.load(SRC/'p_last.npy',mmap_mode='r')
    tol=json.loads((SRC/'report.json').read_text())['guard']
    w=defaultdict(list)
    for row in read('minimum_witnesses.csv'):
        w[int(row['id'])].append(row)
    pairs=defaultdict(list)
    for row in read('minimum_rivals.csv'):
        pairs[int(row['id'])].append(row)
    summary=read('minimum_counters.csv')
    wanted=d['ids'][(d['rounded'].argmax(1)==d['mf'].argmax(1)) & phase['adverse']]
    assert set(w)==set(pairs)==set(wanted)==set(int(r['id']) for r in summary)
    assert len(summary)==len(wanted)==180
    ids={int(v):i for i,v in enumerate(d['ids'])}
    W=d['W']
    q=d['q']
    ref=d['rounded']
    repro=[]
    for row in summary:
        n=int(row['id'])
        index=ids[n]
        k=int(row['minimum_counters'])
        c=int(row['winner'])
        j=int(row['rival'])
        assert len(w[n])==len({v['neuron'] for v in w[n]})==k
        assert sorted(int(r['rival']) for r in pairs[n])==[r for r in range(20) if r!=c]
        assert min(float(r['margin_at_k_minus_one']) for r in pairs[n])>tol
        assert min(int(r['minimum_counters']) for r in pairs[n] if r['minimum_counters'])==k
        assert int(np.argmax(ref[index]))==int(phase['winner'][index])==c
        scores=ref[index].copy()
        prior=float('inf')
        for rank,r in enumerate(w[n],1):
            assert int(r['rank'])==rank and int(r['rival'])==j
            i=int(r['neuron'])
            marker=int(r['prefix_code'])
            prob=[Fraction.from_float(float(x)) for x in P[index,:,i]]
            u=Fraction(0) if not marker else 1-sum(prob[:marker])%1
            assert 0<=u<1 and float(u)==float(r['phase_approx'])
            dz=events(prob,u)-events(prob,Fraction(1,2))
            assert np.any(dz)
            step=(dz@q)*W[:,i]
            drop=step[j]-step[c]
            assert drop>0 and drop<=prior+1e-12
            assert abs(drop-float(r['margin_drop']))<1e-12
            prior=drop
            scores+=step
            if rank<k:
                assert scores.argmax()==c
        margin=float(scores[c]-scores[j])
        assert margin<-tol and scores.argmax()==int(row['replay_winner'])!=c
        repro.append(abs(margin-float(row['replay_margin'])))
    out={'checked_witnesses':len(repro),'individual_counter_replays':sum(map(len,w.values())),
         'max_abs_margin_difference':max(repro),'guard':tol}
    assert max(repro)<tol
    (ROOT/'verified_minimum.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(out)

if __name__=='__main__':
    run()
