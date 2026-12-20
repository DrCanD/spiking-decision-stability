"""D27. Offline inference with pinned SpikingJelly, fixed MNIST order and per-item decisions."""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, os, platform, struct, sys, time, zipfile

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'inputs'
COMMIT = '83b836be696cf87f556ab086d6a5897099f9a437'
PACKAGE = 'sj-83b836be.zip'
WEIGHTS = 'SJ-mnist-cnn_model-sample.pth'
HASHES = {
    PACKAGE: 'c82183ef779ac735128fa0021af2618596026c59a623ec90978d219e9cc2228c',
    WEIGHTS: '85f555f8b7aac7893ed8fda742a496c8301810b3a281ab5d8048f996b5bc339a',
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
    'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
}
T, N, BATCH = 32, 10000, 50

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    for name, digest in HASHES.items():
        if sha(INPUT/name) != digest:
            raise ValueError(f'Hash mismatch: {name}')
    with zipfile.ZipFile(INPUT/PACKAGE) as z:
        if z.comment.decode() != COMMIT:
            raise ValueError('Wrong SpikingJelly release')
    sys.path.insert(0, str(INPUT/PACKAGE) + '/spikingjelly-' + COMMIT)

def download():
    # This distribution only verifies existing local files.
    verify()

def images(prefix, n):
    with gzip.open(INPUT/f'{prefix}-images-idx3-ubyte.gz', 'rb') as stream:
        assert struct.unpack('>IIII',stream.read(16)) == (2051,n,28,28)
        pixels = np.frombuffer(stream.read(), dtype=np.uint8).copy().reshape(n,1,28,28)
    return torch.from_numpy(pixels).float().div_(255)

def labels():
    with gzip.open(INPUT/'t10k-labels-idx1-ubyte.gz','rb') as stream:
        assert struct.unpack('>II',stream.read(8)) == (2049, N)
        return np.frombuffer(stream.read(),dtype=np.uint8).copy().reshape(N)

def metric(y, ref, cand, name, t):
    r, c, d = ref == y, cand == y, ref != cand
    row = {'snn':name, 'step':t, 'n':len(y), 'ann_correct':int(r.sum()),
           'snn_correct':int(c.sum()), 'disagree':int(d.sum()),
           'lost':int((r & ~c).sum()), 'gained':int((~r & c).sum()),
           'different_wrong':int((~r & ~c & d).sum()),
           'same_wrong':int((~r & ~c & ~d).sum()), 'both_correct':int((r & c).sum())}
    assert row['lost']+row['gained']+row['different_wrong'] == row['disagree']
    assert row['gained']-row['lost'] == row['snn_correct']-row['ann_correct']
    assert row['disagree']+row['same_wrong']+row['both_correct'] == row['n']
    for k in ['ann_correct','snn_correct','disagree','lost','gained','different_wrong','same_wrong','both_correct']:
        row[k+'_pct'] = round(100*row[k]/row['n'], 6)
    row['accuracy_delta_pp'] = round(100*(row['gained']-row['lost'])/row['n'], 6)
    return row

def new_ann():
    model = mnist_cnn.CNN()
    state = torch.load(INPUT/WEIGHTS, map_location='cpu', weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.eval()

def reset(net):
    for module in net.modules():
        if hasattr(module,'reset'):
            module.reset()

def run(out):
    from spikingjelly.activation_based.ann2snn.examples import cnn_mnist as official
    if COMMIT not in str(official.__file__):
        raise ImportError('Unexpected SpikingJelly installation')
    out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    def progress(msg):
        line = f'{time.perf_counter()-start:.2f}s  {msg}'
        print(line,flush=True)
        with (out/'progress.txt').open('a',encoding='utf-8') as f:
            print(line,file=f)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    from torch.utils.data import DataLoader, TensorDataset
    cal = DataLoader(TensorDataset(images('train',60000)),batch_size=100,shuffle=False)
    x, y = images('t10k',N), labels()
    test = DataLoader(TensorDataset(x,torch.from_numpy(y).long()),batch_size=BATCH,shuffle=False)
    env = dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,device='cpu',
               torchvision=official.torchvision.__version__,platform=platform.platform(),
               threads=torch.get_num_threads(),spikingjelly=COMMIT,sha256=HASHES,
               audit_sha256=sha(ROOT/'audit.py'),protocol_sha256=sha(ROOT/'PROTOKOL.md'),
               batch=BATCH,calibration_batch=100,calibration_samples=60000,steps=T)
    (out/'environment.json').write_text(json.dumps(env,indent=2),encoding='utf-8')
    ann = new_ann()
    progress('Inputs validated, pretrained ANN loaded.')
    raw = torch.cat([ann(xx) for xx,_ in test],0)
    assert torch.isfinite(raw).all() and raw.shape==(N,10)
    ref = raw.argmax(1).numpy()
    np.save(out/'ann_scores.npy',raw.numpy())
    progress(f'ANN {int((ref==y).sum())}/{N}.')
    results, traces, nets = [], {}, {}
    for name, recipe in [('ltb', ann2snn.LocalThresholdBalancingRecipe(
                              dataloader=cal,time_steps=T,mode='99.9%')),
                          ('robust', ann2snn.RateCodingRecipe(dataloader=cal,mode='99.9%'))]:
        progress(f'{name}: conversion starts.')
        net = ann2snn.Converter(recipe=recipe,device='cpu').convert(new_ann()).eval()
        nets[name] = net
        progress(f'{name}: conversion done.')
        (out/f'{name}_graph.txt').write_text(str(net),encoding='utf-8')
        np.savez(out/f'{name}_state.npz',**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
        scores = torch.empty(N,T,10)
        for b,(xx,_) in enumerate(test):
            reset(net)
            block = scores[b*BATCH:(b+1)*BATCH]
            for t in range(T):
                response = net(xx)
                if t == 0:
                    total = response
                else:
                    total += response
                block[:,t] = total
            if (b+1)%50 == 0:
                progress(f'{name}: {(b+1)*BATCH}/{N}')
        assert torch.isfinite(scores).all()
        np.save(out/f'{name}_scores.npy',scores.numpy())
        pred = scores.argmax(2).numpy()
        traces[name] = pred
        results.extend(metric(y,ref,pred[:,t],name,t+1) for t in range(T))
        progress(str(results[-1]))
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    with (out/'decisions.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['mnist_test_index','target','ann'] + [f'{k}_T{t:02d}' for k in traces for t in range(1,T+1)])
        w.writerows(np.column_stack([np.arange(N),y,ref,*traces.values()]))
    progress('Saved all predictions. Starting independent pass with upstream val().')
    check = {'ann':official.val(ann,'cpu',test)}
    assert int(round(check['ann']*N)) == (ref==y).sum()
    for name,net in nets.items():
        acc = official.val(net,'cpu',test,T=T)
        expected = (traces[name]==y[:,None]).sum(0)
        assert np.array_equal(np.rint(acc*N).astype(int),expected)
        check[name] = acc.tolist()
        progress(f'{name}: all {T} accuracy counts matched official val().')
    (out/'official_val.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    progress('Done.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args = parser.parse_args()
    if args.fetch:
        download()
        print('Input verification passed.')
        sys.exit(0)
    verify()
    import numpy as np
    import torch
    from spikingjelly.activation_based import ann2snn
    from spikingjelly.activation_based.ann2snn.sample_models import mnist_cnn
    with torch.no_grad():
        run(args.output)
