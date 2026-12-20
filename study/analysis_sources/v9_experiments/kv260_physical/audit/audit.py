"""Read local archived observations and compare against two independent paths. No I/O to a board."""
from pathlib import Path
import argparse, csv, io, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reconstruct import HERE, REF, PIN, check, equal, reference, values, digest, read, Net, spikes, np
SIM=REF.parent/'results'/'simulation_1797418314503828500'
SIM_RECEIPT='458d0a5d7d980ba770c0e52f6c5856e1096a565c579e69b5a574a89e9ed3e1d0'
FIELDS={'id':'<i4','scores':'<i8','decision':'|u1','totals':'<u4','next_state':'|u1','n_events':'<u4'}
def observations(group,obs,exp,independent,n_events):
    check(set(obs)==set(FIELDS),group+' arrays')
    for key,fmt in FIELDS.items():
        a=obs[key]
        check(a.dtype.str==fmt,group+' dtype '+key)
        expected=exp[key] if key!='n_events' else n_events[exp['id']]
        equal(group+' '+key,a,expected)
        check(values(a)==independent[key],group+' reconstructed '+key)
    scores=obs['scores']
    equal(group+' unique winner',obs['decision'],scores.argmax(1))
    check(np.all((scores==scores.max(axis=1,keepdims=True)).sum(1)==1),group+' score tie')
def negative_tests(clean,exp,independent,n_events):
    # All edits in memory. The read-only evidence itself is left unchanged.
    rejected=[]
    for k in FIELDS:
        bad=clean.copy()
        bad[k]=clean[k].copy()
        bad[k].flat[-1]^=1
        try: observations('tamper',bad,exp,independent,n_events)
        except ValueError: rejected.append(k)
        else: raise ValueError('Missed corruption in '+k)
    try: observations('tamper',clean,exp,{**independent,'scores':'0'*64},n_events)
    except ValueError: rejected.append('secondary_reference_digest')
    else: raise ValueError('Missed secondary reference corruption')
    return rejected
def record5(data,base_name,base_score,base_totals,here_score,here_totals,u):
    # The device exposes L1/L2 totals. Per-neuron timing is independently reconstructed.
    r=5
    lo,hi=map(int,data['offset'][r:r+2])
    m=Net(dict(data,ids=np.array([r]),offset=np.array([0,hi-lo]),events=data['events'][lo:hi]))
    center,_,n0=spikes(m.p[1],np.full((1,256),128,'u1'))
    changed,_,n1=spikes(m.p[1],u[None,1,:])
    equal('witness scores baseline',m.scores(center)[0],base_score)
    equal('witness scores challenge',m.scores(changed)[0],here_score)
    equal('witness totals',base_totals,here_totals)
    equal('witness per-neuron counts',n0,n1)
    before=int(base_score[5]-base_score[18])
    after=int(here_score[5]-here_score[18])
    check((before,after)==(133387,-206213),'witness margins')
    displaced=int(np.count_nonzero(center>changed))
    return dict(id=r,label=int(data['labels'][r]),baseline=base_name,center=int(base_score.argmax()),
                fixed_count=int(here_score.argmax()),pair_margin_5_minus_18_before=before,
                pair_margin_5_minus_18_after=after,layer_totals=base_totals.tolist(),
                reconstructed_spikes_displaced=displaced,
                reconstructed_percent_displaced=100*displaced/int(base_totals[1]),
                reconstructed_neurons_changed=int((center!=changed).any(axis=1).sum()))
def audit(path,simulation):
    index=reference()
    check(index['build']=='ce48b3a5' and index['protocol']=='PH91' and index['package']=='e0f56d47','build tag')
    derived=json.loads((HERE/'reconstruction.json').read_bytes())
    check(derived['manifest']==PIN and derived['code']==digest(HERE/'reconstruct.py'),'stale replay')
    check(path.is_dir() and all(not (path/f).exists() for f in ['failed_row.npz','failure.json']),'failed/incomplete run')
    start=json.loads((path/'start.json').read_bytes())
    end=json.loads((path/'complete.json').read_bytes())
    receipt=digest(path/'complete.json')
    source='LOCAL_CPU_C_MODEL' if simulation else 'PHYSICAL_KV260'
    check(start['source']==source and start['manifest']==PIN,'receipt provenance')
    check(start['build']==index['build'] and start['protocol']==index['protocol'],'wrong project')
    check(all(end[k]==v for k,v in start.items()),'start/finish inconsistency')
    check((receipt==SIM_RECEIPT)==simulation,'simulation receipt mismatch')
    cases={s['name']:s for s in index['datasets']}
    seq=list(cases)
    scope=start['scope']
    sequence={'smoke':seq[:1],'core':seq[:5],'streams':seq[:1]+seq[5:],'full':seq}[scope]
    check(start['sequence']==sequence and [v['name'] for v in end['summary']]==sequence,'scope/sequence')
    check({p.name for p in path.glob('*.npz')}=={s+'.npz' for s in sequence},'missing/extra output archives')
    check(end['total']==sum(cases[k]['records'] for k in sequence),'wrong total')
    data=read(REF/'data/inputs.npz')
    offsets=data['offset']; packed=data['events']
    equal('id index',data['ids'],np.arange(2264))
    check(offsets[0]==0 and offsets[-1]==len(packed) and (np.diff(offsets)>0).all(),'input offsets')
    event_ct=np.add.reduceat(packed!=65535,offsets[:-1],dtype=np.uint32)
    equal('100 delimiters per row',np.diff(offsets)-event_ct,np.full(len(event_ct),100))
    base=read(REF/'data/center.npz')
    equal('center label',base['decision'],data['center'])
    challenge=read(REF/'data/free_count.npz')
    free_ids=set(np.flatnonzero(challenge['decision']!=base['decision']).tolist())
    report=dict(source_tag=source,scope=scope,receipt_sha256=receipt,reference_manifest=PIN,
                reconstructed_sha256=digest(HERE/'reconstruction.json'),audit_sha256=digest(HERE/'audit.py'),
                local_read_path=str(path),baseline='observed center' if 'center' in sequence else 'reference center',
                per_neuron_provenance='software reconstruction only. Observed next_state is retained state after the selected mode.',
                result_origin='Archive metadata and local file checks only. No live device access or independent attestation.',
                groups=[],streams={})
    ids_all=set();changes=[];fixed_ids=None
    for row in end['summary']:
        name=row['name']; spec=cases[name]; n=spec['records']
        fn=path/(name+'.npz')
        check(row['n']==n and row['score_count']==20*n==spec['score_words'],name+' quantities')
        check(digest(fn)==row['output_sha256'],name+' file hash')
        expected=read(REF/'data'/fn.name)
        obs=read(fn)
        second=derived['groups'][name]
        observations(name,obs,expected,second,event_ct)
        if name=='smoke':
            report['in_memory_corruptions_rejected']=negative_tests(obs,expected,second,event_ct)
        if name=='center':
            base=obs
            equal('observed center order',obs['id'],data['ids'])
        idx=obs['id']; labels=data['labels'][idx]; ids_all.update(idx.tolist())
        before=base['decision'][idx]; after=obs['decision']
        changed=before!=after
        changed_ids=set(idx[changed].tolist())
        hits=after==labels; init=before==labels
        check(int(changed.sum())==spec['differences_vs_center'] and int(hits.sum())==spec['correct'],name+' label statistics')
        stat=dict(name=name,n=n,changed=int(changed.sum()),changed_percent=100*int(changed.sum())/n,
                  correct=int(hits.sum()),center_correct=int(init.sum()),
                  right_to_wrong=int((init&~hits).sum()),wrong_to_right=int((~init&hits).sum()),
                  wrong_to_other=int((~init&~hits&changed).sum()),same_layer_totals=int((obs['totals']==base['totals'][idx]).all(1).sum()),
                  scores=20*n,counter_bytes=512*n,spike_totals=2*n,event_counts=n)
        report['groups'].append(stat)
        for i in np.flatnonzero(changed):
            a,b=int(before[i]),int(after[i])
            p=base['scores'][idx[i]];q=obs['scores'][i]
            changes.append([name,int(i),int(idx[i]),int(labels[i]),a,b,int(p[a]-p[b]),int(q[a]-q[b]),
                            *base['totals'][idx[i]].tolist(),*obs['totals'][i].tolist()])
        if name=='smoke':
            equal('smoke center repetitions',obs['scores'][[0,3,22,41]],np.repeat(obs['scores'][:1],4,axis=0))
            check(np.all(idx[[0,11]]==5),'witness indices')
            report['smoke_example']=record5(data,'observed smoke reset',obs['scores'][0],obs['totals'][0],
                    obs['scores'][11],obs['totals'][11],expected['phase'][11])
        if name=='free_count':
            check(free_ids==changed_ids,'free witness set')
        if name=='fixed_count':
            check(changed_ids<=free_ids,'subset')
            equal('fixed totals',base['totals'][idx],obs['totals'])
            fixed_ids=changed_ids
            j=int(np.flatnonzero(idx==5)[0])
            report['fixed_example']=record5(data,'observed center',base['scores'][5],base['totals'][5],
                    obs['scores'][j],obs['totals'][j],expected['phase'][j])
            report['fixed_counts_reconstructed']=derived['fixed_layer2_equal_per_neuron']
            report['overlap']=dict(free_and_fixed=len(fixed_ids),only_free=len(free_ids-fixed_ids),only_fixed=len(fixed_ids-free_ids))
        if name.startswith(('last_','both_','first_')):
            if name.startswith('last_'):check(changed_ids<=free_ids,'unexpected last-layer flip')
            kind,order,_=name.split('_')
            key=kind+'_'+('ordered' if order=='all' else 'held_permutations')
            agg=report['streams'].setdefault(key,dict(presentations=0,changed=0))
            agg['presentations']+=n
            agg['changed']+=int(changed.sum())
            agg['percent']=100*agg['changed']/agg['presentations']
    report['total']=dict(transactions=end['total'],unique_ids=len(ids_all),groups=len(sequence),decisions=end['total'],
                         scores=20*end['total'],stored_counter_bytes=512*end['total'],spike_totals=2*end['total'],event_counts=end['total'])
    report['verdict']='ALL_CHECKS_PASSED'
    records=io.StringIO()
    writer=csv.writer(records,lineterminator='\n')
    writer.writerow(['group','row','recording','label','center','winner','pair_center','pair_after','before_L1','before_L2','after_L1','after_L2'])
    writer.writerows(changes)
    token=('simulation' if simulation else 'physical')+'_'+scope+'_'+receipt[:12]
    (HERE/(token+'_changes.csv')).write_text(records.getvalue(),encoding='utf8')
    (HERE/(token+'.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print(token,report['verdict'],report['total'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    options=parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--simulation',action='store_true')
    options.add_argument('--local-physical-result',type=Path,metavar='LOCAL_DIR')
    args=parser.parse_args()
    if args.simulation:
        audit(SIM,True)
    else:
        p=args.local_physical_result
        check(p.is_absolute() and p.drive.lower()==HERE.drive.lower(),'absolute local project path required')
        check(HERE.parent in p.resolve().parents and HERE not in p.resolve().parents,'local physical project only')
        audit(p.resolve(),False)
