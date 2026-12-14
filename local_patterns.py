"""Run with python local_patterns.py. Coordinates are zero-based."""
import json
import csv
from pathlib import Path
import numpy as np
from compare_heads import compare

ROOT = Path(__file__).resolve().parent


def load(size):
    path = ROOT / 'weights' / f'vit_{size}_patch16_224.augreg_in21k/model.safetensors'
    raw = path.read_bytes()
    start = 8 + int.from_bytes(raw[:8], 'little')
    result = {}
    for key, h in json.loads(raw[8:start]).items():
        if key == '__metadata__':
            continue
        assert h['dtype'] == 'F32'
        a, b = h['data_offsets']
        x = np.frombuffer(raw, '<f4', (b-a)//4, start+a).reshape(h['shape'])
        assert np.isfinite(x).all()
        result[key] = x
    return result


def patterns(x):
    c = x[1:-1, 1:-1]
    high = np.ones_like(c, bool)
    low = high.copy()
    for i in range(3):
        for j in range(3):
            if i == j == 1:
                continue
            v = x[i:i+c.shape[0], j:j+c.shape[1]]
            high &= c > v
            low &= c < v
    yield 'max', high
    yield 'min', low
    yield 'positive', c > 0
    threshold = .25*x.std()
    for label, a, b in [('right', x[1:-1,:-2], x[1:-1,2:]),
                        ('down', x[:-2,1:-1], x[2:,1:-1]),
                        ('diag', x[:-2,:-2], x[2:,2:])]:
        yield label+'_inc', (a<c) & (c<b)
        yield label+'_dec', (a>c) & (c>b)
        yield label+'_zero', (np.abs(a)<threshold) & (np.abs(c)<threshold) & (np.abs(b)<threshold)


def analyze(s, t):
    # All Small centers (including odd indices) map by floor division.
    # Head class rows are shared. Use native neighbors before mapping.
    dr, dc = (a//b for a,b in zip(s.shape,t.shape))
    assert s.shape == (dr*t.shape[0],dc*t.shape[1])
    for (name, a), (_, b) in zip(patterns(s),patterns(t)):
        for i in range(dr):
            for j in range(dc):
                m = a[dr-1+i::dr,dc-1+j::dc][:b.shape[0],:b.shape[1]]
                n = int(m.sum())
                hits = np.count_nonzero(m & b)
                # Exact expected hits under uniform permutation of Tiny event locations
                yield name, f'{i}{j}', n, hits, n*b.mean(), b.mean(), (
                    m.sum(axis=1) @ b.mean(axis=1)), (m.sum(axis=0) @ b.mean(axis=0))


def matrices(s,t):
    for k in range(12):
        for key in ['attn.qkv','attn.proj','mlp.fc1','mlp.fc2']:
            idx = f'blocks.{k}.{key}.weight'
            labels = ['Q','K','V'] if key=='attn.qkv' else [key]
            for label,a,b in zip(labels,np.split(s[idx],len(labels)),np.split(t[idx],len(labels))):
                yield str(k), label,a,b
    yield 'head','head',s['head.weight'],t['head.weight']


def main():
    s,t = load('small'),load('tiny')
    assert s.keys()==t.keys()
    print(len(s),'tensors each')
    compare(*[(x['head.weight'],x['head.bias']) for x in (s,t)])
    rows = []
    for layer,key,a,b in matrices(s,t):
        for item in analyze(a,b):
            rows.append((layer,key,*item))
    with (ROOT/'local_patterns.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer','matrix','pattern','offset','small_count','hits','expected_hits','tiny_rate','fixed_row_expected','fixed_col_expected'])
        w.writerows(rows)
    with (ROOT/'local_summary.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['group','offset','pattern','small_count','hits','match_pct','chance_pct','delta_pp','fixed_row_pct','fixed_col_pct'])
        for group in ['blocks','head','Q','K','V','attn.proj','mlp.fc1','mlp.fc2']:
            for off in ['all','00']:
                for pattern in sorted(set(r[2] for r in rows)):
                    n,h,e,er,ec = np.sum([r[4:7]+r[8:] for r in rows if (r[1]==group or
                        (group=='blocks' and r[1]!='head')) and r[2]==pattern and
                        (off=='all' or r[3]==off)],axis=0)
                    if n:
                        values = [group,off,pattern,int(n),int(h),*np.round(np.array([h,e,h-e,er,ec])*100/n,6)]
                        w.writerow(values)
                        if group in ('blocks','head') and off=='all':
                            print(*values)

if __name__=='__main__':
    main()
