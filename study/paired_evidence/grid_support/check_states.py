"""Verify the archived independent counter settings against the signed-margin table."""
import csv
import hashlib
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Run without -O to enable all checks.')
with (here.parent / 'ssc_panel_witnesses.csv').open(encoding='utf-8', newline='') as f:
    rows = [r for r in csv.DictReader(f) if r['source'] in ('grid', 'grid_followup')]
assert len(rows) == 921
expected = {(int(r['seed']), int(r['row'])): r for r in rows}
assert len(expected) == len(rows)
with np.load(here / 'grid_states.npz', allow_pickle=False) as archive:
    assert set(archive.files) == {'seed', 'row', 'u8'}
    seed, row, u8 = (archive[k] for k in ('seed', 'row', 'u8'))
assert seed.shape == row.shape == (921,) and seed.dtype == row.dtype == np.dtype('<u2')
assert u8.dtype == np.uint8 and u8.shape == (921, 6, 1024)
assert 1 <= u8.min() and u8.max() <= 255
followup = []
for s, j, vector in zip(seed, row, u8):
    key = int(s), int(j)
    r = expected.pop(key)
    assert int(r['reset_prefix_certified']) == 1 and int(r['first_free_final']) == -1
    assert hashlib.sha256(vector.tobytes(order='C')).hexdigest() == r['state_or_code_sha256'], key
    if r['source'] == 'grid_followup':
        followup.append(key)
assert not expected and sorted(followup) == [(123, 264), (999, 264)]
print('PASS. All 921 state hashes match, including 919 initial and 2 follow-up settings.')
