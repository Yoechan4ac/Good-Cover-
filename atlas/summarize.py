"""Recompute means, paired differences and topology counts for the note."""
import argparse
from pathlib import Path
import csv
import numpy as np


def read(file):
    with file.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def summarize(folder):
    steps = read(folder/'steps.csv')
    print('states', len(steps), 'paths', sum(int(r['terminal']) for r in steps))
    for r in steps:
        if r['rule'] != 'pair':
            assert r['multinerve_ok'] == '1' and r['overlap_holes'] == '0'
    data = read(folder/'ae.csv')
    torus = {}
    for name, tag in sorted({(r['space'], r['regime']) for r in data}):
        rows = sorted([r for r in data if r['space'] == name and r['regime'] == tag],
                      key=lambda r: int(r['seed']))
        values = np.array([float(r['ae_test_mse']) for r in rows])
        print(name, tag, 'K', np.mean([int(r['charts']) for r in rows]),
              'MSE', values.mean(), 'sd', values.std(ddof=1) if len(values)>1 else None,
              'ordinary matches', sum(int(r['plain_ok']) for r in rows))
        if name == 'torus':
            torus[tag] = values
    for a, b in [('link_k9','forest_k9'), ('link_stop','forest_at_link_k'),
                 ('link_stop','forest_k6'), ('link_stop','forest_stop')]:
        x = torus[b] - torus[a]
        print(b, 'minus', a, 'mean', x.mean(), 'ratio', torus[b].mean()/torus[a].mean(),
              'lower/tie/higher', (x<0).sum(), (x==0).sum(), (x>0).sum())
        if len(x) == 20:
            print('paired t interval', x.mean()+np.array([-1,1])*2.093024*x.std(ddof=1)/np.sqrt(20))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out', type=Path, default=Path('rerun'))
    summarize(cli.parse_args().out)
