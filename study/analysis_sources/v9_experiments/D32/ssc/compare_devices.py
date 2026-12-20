"""Compare an archived independent A100 repeat to the local D32 run. No extraction."""
from pathlib import Path
import io,json,zipfile,argparse,hashlib
import numpy as np
R=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def compare(archive,checksum):
    assert sha(archive.read_bytes())==checksum.lower()
    keys=['starts.npy','raw.npz','run.json']
    seeds=[42,123,999]
    outputs=[]
    with zipfile.ZipFile(archive) as other:
        assert sorted(other.namelist())==sorted(f'repeat/SSC_{seed}/{item}' for seed in seeds for item in keys)
        for seed in seeds:
            local=R/'main'/f'SSC_{seed}'
            source=f'repeat/SSC_{seed}/'
            a=json.loads((local/'run.json').read_bytes())
            b=json.loads(other.read(source+'run.json'))
            assert 'A100' in b['device'] and a['device']!=b['device']
            for k in ['source','protocol','n','contexts','batch','seed','rad']:assert a[k]==b[k]
            for item,field in [('raw.npz','raw_sha'),('starts.npy','starts_sha')]:
                assert sha((local/item).read_bytes())==a[field] and sha(other.read(source+item))==b[field]
            ss=np.load(local/'starts.npy')-np.load(io.BytesIO(other.read(source+'starts.npy')))
            x=dict(np.load(local/'raw.npz'));y=dict(np.load(io.BytesIO(other.read(source+'raw.npz'))))
            for k in ['id','sp','center','mf','truth']:assert np.array_equal(x[k],y[k])
            def result(d,key):
                return np.where(d['direct']==d[key],d['verdict'],-1)
            def summaries(key):
                q=result(x,key)
                p=result(y,key)
                return dict(different_family_calls=int(np.sum(p!=q)),
                            changed_at_pool_sizes={i:int(((p[1:i+1]==1).all(0)!=(q[1:i+1]==1).all(0)).sum()) for i in (1,4,16,64)})
            outputs.append(dict(seed=seed,source=b['device'],seconds=b['elapsed'],local_seconds=a['elapsed'],
                                n_direct=int(x['direct'].size),n_score=int(x['scores'].size),
                                bitwise_scores=bool(x['scores'].tobytes()==y['scores'].tobytes()),
                                n_start_nonzero=int(np.count_nonzero(ss)),n_start=int(ss[1:].size),
                                n_screen_nonzero=int(np.sum(x['screen']!=y['screen'])),
                                max_screen_diff=float(np.max(abs(x['screen']-y['screen']))),
                                different_arrays={k:int(np.sum(x[k]!=y[k])) for k in ['path','verdict','rival','minimum','integer_replay']},
                                direct_diff=int((x['direct']!=y['direct']).sum()),
                                center=summaries('center'),mf=summaries('mf'),
                                alternative_winner_diff=int((x['witness']!=y['witness']).sum()),
                                different_breakpoint_codes=int((x['code']!=y['code']).sum()),
                                max_start_diff=float(np.max(abs(ss))),max_score_diff=float(np.max(abs(x['scores']-y['scores'])))))
    out=R/('device_compare_'+checksum[:12]+'.json')
    out.write_text(json.dumps(dict(sha256=checksum,results=outputs),indent=2))
    print(out.read_text())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('result',type=Path)
    parser.add_argument('sha256')
    args=parser.parse_args()
    compare(args.result,args.sha256)



