"""Reanalyse stored predictions, without training or evaluating a model.

python -B paired_checks.py                   verifies the portable summaries
python -B paired_checks.py --raw PATH        derives summaries from the archived
                                             v9_experiments directory
Pass --write to create the summary CSVs from the original archives.
Python 3.11 or later with NumPy. Keep assertions enabled.
"""
import argparse, csv, hashlib, json, os
from pathlib import Path
from itertools import combinations
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
SEEDS=(42,123,999)
ORDERS=(93532,93533,93534)
KS=(0,1,4,16,64)
a=argparse.ArgumentParser()
a.add_argument('--raw', type=Path)
a.add_argument('--write', action='store_true')
args=a.parse_args()
assert __debug__ and (not args.write or args.raw)
out={}
def table(path):
    with open(path,encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def dump(name,rows):
    path=HERE/name
    if args.write:
        with open(path,'w',encoding='utf8',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        ref=table(path)
        assert len(rows)==len(ref)
        for left,right in zip(rows,ref):
            assert left.keys()==right.keys()
            for k,v in left.items():
                if isinstance(v,(float,np.floating)):
                    assert abs(v-float(right[k]))<1e-10,(name,k,v,right[k])
                else:
                    assert str(v)==right[k],(name,k,v,right[k])
def same(*values):
    assert all(np.array_equal(values[0],v) for v in values[1:])
def checked(root,hashes,key):
    path=root/key
    with path.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    assert hashes[key]==sha,key
    out[str(path.relative_to(args.raw).as_posix())]=sha
    return path
def readjson(file):
    return json.loads(file.read_bytes())

def speech():
    root=args.raw/'stream_calibration'
    hashes={line[66:]:line[:64] for line in (root/'checksums.sha256').read_text().splitlines()}
    reset=[]; carry=[]; ref=[]; models=[]
    for seed in SEEDS:
        def file(name):
            return checked(root,hashes,f'allcarry_SSC_{seed}_full/'+name)
        meta=readjson(file('stream.json'))
        models.append(meta['sha'])
        source=np.load(file('source.npz'))
        ids,sp,y=source['ids'],source['speaker'],source['labels']
        ref.append((ids,sp,y,meta['x_sha']))
        same(ids,np.arange(20382))
        reset.append(source['rounded'].argmax(1))
        orders=[]
        for order in ORDERS:
            z=np.load(file(f'all_mixed_{order}.npz'))
            # The production scan stored scores and predictions in original ID order.
            same(z['order'],np.random.default_rng(order).permutation(len(ids)))
            same(z['restart'],np.arange(len(ids))==0)
            same(z['pred'],z['scores'].argmax(1))
            first=z['order'][0]
            assert z['pred'][first]==reset[-1][first]
            orders.append(z['pred'])
        carry.append(orders)
    for element in zip(*ref): same(*element)
    assert len(set(models))==3
    speakers,code=np.unique(sp,return_inverse=True)
    assert len(speakers)==498
    r=np.stack(reset)
    c=np.array(carry)
    old=r[:,None,:]==y
    new=c==y
    change=c!=r[:,None,:]
    unanimous=(r==r[0]).all(0)
    correct=(r==y).all(0)
    any_change=change.any((0,1))
    rows={}
    def add(k,v):
        values=np.asarray(v).reshape(-1,len(ids)).sum(0)
        rows[k]=np.bincount(code,weights=values).astype(int)
    add('n',np.ones(len(ids)))
    add('reset_correct',(r==y))
    add('carry_correct',new)
    add('lost',old&~new)
    add('gained',~old&new)
    add('different_error',~old&~new&change)
    add('changed',change)
    add('order_any',(c!=c[:,0:1,:]).any(1))
    for i,j in combinations(range(3),2):
        add(f'seed_{SEEDS[i]}_{SEEDS[j]}',r[i]!=r[j])
        add(f'order_{ORDERS[i]}_{ORDERS[j]}',c[:,i]!=c[:,j])
    for k,mask in [('unanimous',unanimous),('unanimous_correct',correct)]:
        add(k,mask)
        add(k+'_any',mask&any_change)
        add(k+'_presentations',mask&change)
    dump('ssc_cluster_counts.csv',[{k:int(v[j]) for k,v in rows.items()} for j in range(498)])
    return r,speakers,code,y

def interval_table():
    rows=table(HERE/'ssc_cluster_counts.csv')
    assert len(rows)==498
    keys=list(rows[0])
    data=np.array([[int(row[k]) for k in keys] for row in rows])
    g={k:data[:,j] for j,k in enumerate(keys)}
    n=g['n']; dn=9*n
    assert n.sum()==20382 and g['changed'].sum()==10765
    same(g['changed'],g['lost']+g['gained']+g['different_error'])
    same(g['carry_correct']-3*g['reset_correct'],g['gained']-g['lost'])
    pairs={}
    for name,num,den in [('reset_accuracy',g['reset_correct'],3*n),('carry_accuracy',g['carry_correct'],dn),
                         ('accuracy_delta_pp',g['gained']-g['lost'],dn)]:
        pairs[name]=(num,den)
    for k in ('changed','lost','gained','different_error'): pairs[k]=(g[k],dn)
    for kind,den in [('seed',n),('order',3*n)]:
        names=[k for k in keys if k.startswith(kind+'_') and k!='order_any']
        assert len(names)==3
        for k in names: pairs[k]=(g[k],den)
        pairs[kind+'_pairs']=(sum(g[k] for k in names),3*den)
    pairs['order_any']=(g['order_any'],3*n)
    for k in ('unanimous','unanimous_correct'):
        pairs[k+'_any']=(g[k+'_any'],g[k])
        pairs[k+'_presentations']=(g[k+'_presentations'],9*g[k])
    # One common draw of the 498 speakers for every measure and contrast.
    freq=np.random.default_rng(93536).multinomial(498,np.ones(498)/498,size=20000).astype('f8')
    ans=[]
    for name,(num,den) in pairs.items():
        lo,hi=np.percentile((freq@num)/(freq@den)*100,[2.5,97.5])
        ans.append(dict(measure=name,numerator=int(num.sum()),denominator=int(den.sum()),
                        value=100*num.sum()/den.sum(),p025=lo,p975=hi))
    dump('ssc_rates.csv',ans)
    print('SSC speaker bootstrap, 498 clusters, 20000 replicates')
    for row in ans:
        print('{measure:36} {numerator:8}/{denominator:8} {value:11.6f} [{p025:10.6f}, {p975:10.6f}]'.format(**row))

def cifar():
    root=args.raw/'D33'
    hashes=readjson(root/'audit_sha256.json')
    def arrays(name):
        return np.load(checked(root,hashes,name+'.npz'))
    d34=args.raw/'D34'/'box'
    d34h=readjson(d34/'hashes.json')['output']
    partition=np.random.default_rng(97000).permutation(10000)
    prior=partition[:5000]
    ids=partition[5000:]
    agg=[]
    perf=[]
    for precision in ('tf','fp'):
        base=arrays(precision+'/reset')
        logits=base['logits'][ids].astype(np.float64)
        y=base['label'][ids]
        reset=logits.argmax(1)
        scores=np.sort(logits,axis=1)
        gap=scores[:,-1]-scores[:,-2]
        ranking=np.argsort(gap,kind='stable')
        d=np.load(checked(d34,d34h,precision+'/box.npz'))
        same(d['target'],ids); same(d['prior'],prior);same(d['labels'],y);same(d['ref'],reset)
        for rule in ('reset','raw','clip'):
            if rule=='reset':
                predictions=reset[:,None]
            else:
                q=arrays('grid_pc/'+precision+'_'+rule)
                same(q['targets'],ids);same(q['predecessors'],prior)
                same(q['ref'],reset);same(q['labels'],y)
                predictions=q['classes']
                assert predictions.shape==(5000,5000) and len(q['ambiguous'])==0
            changed=predictions!=reset[:,None]
            affected=changed.any(1)
            if rule=='raw':same(d['grid_changed'],affected)
            if rule=='clip':
                left=~q['certified']
                assert np.all(~affected|left)
                counts=changed.sum(1)
                for rank,i in enumerate(ranking,1):
                    agg.append(dict(precision=precision,rank=rank,reset_gap=gap[i],
                                    left_for_replay=int(left[i]),changed_pairs=int(counts[i])))
            good=predictions==y[:,None]
            before=reset[:,None]==y[:,None]
            perf.append(dict(precision=precision,policy=rule,n=predictions.size,correct=int(good.sum()),
                             changed=int(changed.sum()),affected=int(affected.sum()),
                             lost=int((before&~good).sum()),gained=int((~before&good).sum()),
                             other_error=int((~before&~good&changed).sum())))
    dump('cifar_rank_counts.csv',agg)
    dump('cifar_policy_counts.csv',perf)

def check_cifar():
    ranking=table(HERE/'cifar_rank_counts.csv')
    policies=table(HERE/'cifar_policy_counts.csv')
    totals=[]
    for mode in ('tf','fp'):
        q=[row for row in ranking if row['precision']==mode]
        n=len(q)
        assert n==5000
        same([int(t['rank']) for t in q],np.arange(1,5001))
        x=np.array([int(t['changed_pairs']) for t in q])
        g=np.array([float(t['reset_gap']) for t in q])
        c=np.array([int(t['left_for_replay']) for t in q]).astype(bool)
        k=c.sum()
        a=x>0
        assert np.all(np.diff(g)>=0) and g[k-1]<g[k]
        assert np.all(c|~a)
        rows={r['policy']:r for r in policies if r['precision']==mode}
        for name,row in rows.items():
            assert int(row['lost'])+int(row['gained'])+int(row['other_error'])==int(row['changed'])
            assert int(row['correct'])==(int(row['n'])//5000)*int(rows['reset']['correct'])+int(row['gained'])-int(row['lost'])
            print('CIFAR-10',mode,name,int(row['correct']),int(row['n']),100*int(row['correct'])/int(row['n']))
        assert int(rows['clip']['changed'])==x.sum() and int(rows['clip']['affected'])==a.sum()
        totals.append(dict(precision=mode,target_budget=int(k),affected=int(a.sum()),
                          caught_certificate=int(a[c].sum()),caught_gap=int(a[:k].sum()),
                          missed_gap=int(a[k:].sum()),max_gap_selected=g[k-1],min_gap_omitted=g[k],
                          changed_pairs=int(x.sum()),caught_pairs_by_gap=int(x[:k].sum())))
        print(totals[-1])
    dump('cifar_equal_budget.csv',totals)

def panel(reset,speakers,code,labels):
    d=args.raw/'D32'/'ssc'
    l=args.raw/'layers'
    hd=readjson(d/'checksums.json')
    fixed=readjson(checked(d,hd,'frozen.json'))
    pairkeys=[]
    hl={k.replace(chr(92),'/'):v for k,v in readjson(l/'checksums.json').items()}
    p=np.load(checked(d,hd,'panel.npz'))
    ids=p['test_id']
    same(code[ids],p['test_sp'])
    assert len(np.unique(code[ids]))==len(ids)==498
    row_lookup={(int(x['seed']),int(x['row'])):x for x in table(checked(d,hd,'by_case.csv')) if x['reference']=='center'}
    candidates={(int(x['model'][4:]),int(x['id'])):x for x in table(checked(l,hl,'by_case.csv')) if x['model'].startswith('SSC_')}
    assert len(candidates)==len(row_lookup)==1494
    rows=[]; widths=[]
    for si,seed in enumerate(SEEDS):
        def archive(file):
            return checked(d,hd,f'main/SSC_{seed}/'+file)
        def search(file):
            return checked(l,hl,f'targeted/SSC_{seed}/'+file)
        data=dict(np.load(archive('raw.npz')))
        stream=readjson(args.raw/'stream_calibration'/f'allcarry_SSC_{seed}_full'/'stream.json')
        original=args.raw.parent/'03_Deneyler'/'D25'/f'SSC_{seed}'
        config=readjson(original/'forward.json')
        assert fixed[config['checkpoint']]==config['ck_sha']==stream['sha']
        assert fixed['ssc100_test.npy']==config['x_sha']==stream['x_sha']
        with (original/'readout.npz').open('rb') as stream_in:
            hash_readout=hashlib.file_digest(stream_in,'sha256').hexdigest()
        assert hash_readout==fixed[f'SSC_{seed}_readout']==config['readout_sha']
        orig=np.load(original/'readout.npz')
        reference=np.load(checked(d,hd,f'SSC_{seed}.npz'))
        same(orig['ids'],ids,reference['id'])
        for key in ['mf','rounded','W','bias','q','labels']:
            same(orig[key],reference[key])
        same(orig['mf'].argmax(1),data['mf'])
        same(orig['rounded'].argmax(1),data['center'])
        pairkeys.append(dict(seed=seed,checkpoint_sha256=config['ck_sha'],test_sha256=config['x_sha'],
                             readout_sha256=hash_readout,d32_input_sha256=hd[f'SSC_{seed}.npz']))
        starts=np.load(archive('starts.npy'))
        m=readjson(archive('run.json'))
        assert m['raw_sha']==hd[f'main/SSC_{seed}/raw.npz']
        assert m['starts_sha']==hd[f'main/SSC_{seed}/starts.npy']
        assert starts.shape==(65,6,1024) and (starts[0]==.5).all() and starts.min()>=0 and starts.max()<1
        check=dict(np.load(archive('validated.npz')))
        ct={(int(k),int(j)):i for i,(k,j) in enumerate(zip(check['ctx'],check['row']))}
        ref=data['center']; mf=data['mf']; pred=data['direct']
        same(data['id'],ids); same(data['sp'],code[ids]); same(data['truth'],labels[ids])
        same(ref,reset[si,ids],pred[0]);same(pred,data['scores'].argmax(-1))
        change=pred!=ref[None,:]
        bad=change|(data['verdict']<0)
        assert np.all((~change & (data['verdict']>0))|bad)
        assert not np.any(bad[0]&~bad[1:].any(0)) # No target fails at reset alone for K=64
        cand=dict(np.load(search('candidates.npz')))
        replay=dict(np.load(search('replay.npz')))
        initial=cand['initial_numerators']
        assert initial.shape==(498,6,1024) and initial.dtype==np.uint8
        m2=readjson(search('replay.json')); radius=2*(1024*100+1)/2**48
        assert m2['radius']==radius and m2['max_score_error']<1e-10
        assert m2['sha256']==hl[f'targeted/SSC_{seed}/candidates.npz']
        box=dict(np.load(search('box.npz'))); bmeta=readjson(search('box.json'))
        assert readjson(search('search.json'))['max_abs_errors_p_mf_rounded']==[0.,0.,0.]
        same(cand['ids'],ids,replay['ids'],box['ids'])
        assert np.all(box['lower']<0) and bmeta['positive']==0
        assert np.allclose(box['widths'].mean(0),bmeta['mean_count_interval_width'])
        widths.append(dict(seed=seed,n=len(ids),positive=bmeta['positive'],
                           **{f'layer_{j+1}':float(v) for j,v in enumerate(bmeta['mean_count_interval_width'])}))
        primary=replay['grid']
        score=cand['logits'].copy(); margin=replay['margin'].copy()
        same(cand['grid_change_by_step'][:,-1],primary,score.argmax(1)!=mf)
        assert np.all(cand['prefix_gaps'][primary]>1e-10)
        if (~primary).any():
            u=dict(np.load(search('secondary_witness.npz')))
            sec=readjson(search('secondary.json'))
            assert sec['witness']==hl[f'targeted/SSC_{seed}/secondary_witness.npz']
            assert sec['initial_digest']==m2['sha256']
            j=int(u['row'])
            same([j],np.flatnonzero(~primary))
            assert int(u['id'])==ids[j]==11165 and seed in (123,999)
            assert int(u['w'])==mf[j] and int(u['r'])==u['logits'].argmax()
            assert float(u['radius'])==radius
            score[j]=u['logits'];initial[j]=u['u8'];margin[j]=u['margin']
        assert initial.min()>=1 and initial.max()<=255
        winner=score.argmax(1)
        assert np.all(winner!=mf) and np.all(margin < -radius)
        err=score[np.arange(498),mf]-score.max(1)-margin
        assert np.max(abs(err))<=radius
        for j,recording in enumerate(ids):
            z=row_lookup[seed,j]; f=candidates[seed,int(recording)]
            assert int(z['id'])==recording and int(z['speaker_rank'])==code[recording]
            assert str(speakers[code[recording]])==f['speaker']
            assert int(f['label'])==int(z['label'])==labels[recording]
            assert int(f['center'])==int(z['reference_class'])==ref[j]
            assert int(f['mf'])==mf[j] and int(f['all_witness'])==1
            assert int(f['witness_decision'])==winner[j] and float(f['witness_margin'])==margin[j]
            assert int(f['primary_witness'])==int(primary[j]) and int(f['secondary'])==int(not primary[j])
            assert float(f['box_failed_lower'])==box['lower'][j]
            assert int(z['family_certified'])==int(not bad[1:,j].any())
            assert int(z['center_prefix_certified'])==int(not bad[0,j])
            assert int(z['matched_flips'])==int(change[1:,j].sum())
            assert int(z['family_adverse'])==int(bad[1:,j].sum())
            first_direct=int(z['matched_first']); first_changed=int(z['adverse_first'])
            for mask,v in [(change,first_direct),(bad,first_changed)]:
                assert v==(int(mask[1:,j].argmax()+1) if mask[1:,j].any() else -1)
            # Choose one disjoint path per target. Every D32 example uses an actual
            # recorded prefix, including cases with a separate reset-prefix failure.
            if first_direct>0:
                source='matched';k=first_direct
                ix=ct[k,j];assert check['matched'][ix]
                chosen=int(pred[k,j])
                assert chosen==int(check['direct'][ix])
                v=data['scores'][k,j]
                guard=m['guard']
                diff=v[ref[j]]-v[chosen]
                sha=hashlib.sha256(starts[k].astype('<f8').tobytes()).hexdigest()
            elif first_changed>0:
                source='final';k=first_changed
                ix=ct[k,j];assert check['exact'][ix] and data['path'][k,j]==2
                chosen=int(check['actual'][ix])
                v=check['adverse_scores'][ix]
                assert chosen==v.argmax()==data['witness'][k,j]
                assert data['integer_replay'][k,j]<-m['rad'] and data['minimum'][k,j]<-m['rad']
                guard=m['guard']
                diff=v[ref[j]]-v[chosen]
                sha=hashlib.sha256(starts[k,:5].astype('<f8').tobytes()+data['code'][k,j].tobytes()).hexdigest()
            else:
                assert ref[j]==mf[j]
                source='grid' if primary[j] else 'grid_followup'
                k=-1
                chosen=int(winner[j]);v=score[j];guard=radius;diff=margin[j]
                sha=hashlib.sha256(initial[j].tobytes()).hexdigest()
            assert diff < -guard and chosen!=ref[j] and abs(v[ref[j]]-v[chosen]-diff)<=guard
            rows.append(dict(seed=seed,row=j,reset=int(ref[j]),mean_field=int(mf[j]),
                             reset_prefix_certified=int(not bad[0,j]),first_matched=first_direct,
                             first_free_final=first_changed,source=source,context=k,alternative=chosen,
                             reset_class_score=float(v[ref[j]]),alternative_score=float(v[chosen]),
                             signed_margin=float(diff),guard=float(guard),state_or_code_sha256=sha,
                             grid_primary=int(primary[j]),grid_winner=int(winner[j]),
                             grid_margin_vs_mean_field=float(margin[j]),box_lower=float(box['lower'][j])))
    dump('ssc_panel_witnesses.csv',rows)
    dump('ssc_model_checksums.csv',pairkeys)
    dump('ssc_interval_widths.csv',widths)

def panel_summary():
    data=table(HERE/'ssc_panel_witnesses.csv')
    assert len(data)==1494
    same([(int(i['seed']),int(i['row'])) for i in data],[(s,r) for s in SEEDS for r in range(498)])
    def col(name):
        return np.array([int(q[name]) for q in data])
    w=col('reset');mf=col('mean_field')
    initial=col('reset_prefix_certified').astype(bool)
    matched=col('first_matched');free=col('first_free_final')
    assert np.all((free<0)==(free==-1))
    p=col('grid_primary').astype(bool)
    strict=col('grid_winner')!=w
    assert np.all(col('grid_winner')!=mf)
    assert np.all((w!=mf)|strict)
    assert not np.any((free<0)&~initial)
    assert np.all((matched<0)|((free>0)&(free<=matched)))
    assert np.all((mf==w)|(matched>0))
    for rec in data:
        v=int(rec['reset']); result=int(rec['alternative']);typ=rec['source']
        delta=float(rec['reset_class_score'])-float(rec['alternative_score'])
        err=float(rec['guard']);m=float(rec['signed_margin'])
        assert abs(delta-m)<=err and v!=result and m < -err
        assert len(rec['state_or_code_sha256'])==64
        assert float(rec['box_lower'])<0
        assert float(rec['grid_margin_vs_mean_field']) < -204802/2**48
        if int(rec['first_matched'])>0:
            assert typ=='matched' and rec['context']==rec['first_matched']
        elif int(rec['first_free_final'])>0:
            assert typ=='final' and rec['context']==rec['first_free_final']
        else:
            assert typ==('grid' if int(rec['grid_primary']) else 'grid_followup')
            assert v==int(rec['mean_field']) and result==int(rec['grid_winner'])
            assert m==float(rec['grid_margin_vs_mean_field']) and err==204802/2**48
    freq=np.random.default_rng(32032027).multinomial(498,np.ones(498)/498,size=10000).astype('f8')
    summary=[]
    for k in KS:
        obs=(matched==-1)|(matched>k)
        cert=(free==-1)|(free>k)
        both=initial&cert
        assert np.all(~both|obs)
        stat={'K':k,'n':len(w)}
        for name,choose in [('matched',obs),('with_reset',both),('without_reset',cert if k else initial)]:
            lo,hi=np.percentile(freq@choose.reshape(3,498).mean(0)/498,[2.5,97.5])*100
            stat.update({name:int(choose.sum()),name+'_pct':100*choose.mean(),name+'_lo':lo,name+'_hi':hi})
        summary.append(stat)
    dump('ssc_nested_check.csv',summary)
    same([x['with_reset'] for x in summary],[1114,1062,1010,963,921])
    same([x['matched'] for x in summary],[1494,1400,1313,1244,1169])
    counts=[]
    for name,mask in [('all',np.ones(1494,bool)),('reset_prefix',initial),('all_65_prefixes',free==-1)]:
        valid=mask&(w==mf)&strict
        counts.append(dict(group=name,n=int(mask.sum()),same_reference_with_witness=int(valid.sum()),
                           primary=int((valid&p).sum()),followup=int((valid&~p).sum())))
    dump('ssc_reference_checks.csv',counts)
    for row in counts: print(row)
    summary=[]
    for src in ['matched','final','grid','grid_followup']:
        subset=[r for r in data if r['source']==src]
        summary.append(dict(path=src,n=len(subset),percent=100*len(subset)/1494,
                            closest_margin=max(float(r['signed_margin']) for r in subset),
                            largest_guard=max(float(r['guard']) for r in subset)))
    dump('ssc_partition.csv',summary)
    same([r['n'] for r in summary],[325,248,919,2])
    print('SSC panel checked. Disjoint counts:')
    for row in summary: print(row)

if __name__=='__main__':
    if args.raw:
        panel(*speech())
        cifar()
        dump('input_sha256.csv',[dict(source=k,sha256=v) for k,v in sorted(out.items())])
    interval_table()
    panel_summary()
    check_cifar()
    print('PASS')
