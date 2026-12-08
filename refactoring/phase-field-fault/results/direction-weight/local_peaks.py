"""Resolve the local peak of the pointwise RSF objective on each 5 ms capture."""
import argparse
import csv
from pathlib import Path

import mpmath as mp
from scores import binary, reference, rows, values


def peak(score, start):
    # A concave three-point interpolation, refined on successively smaller
    # physical angles. Sample again on either side of the final estimate.
    x = start
    for h in map(mp.mpf, ('0.01', '1e-4', '1e-6', '1e-9', '1e-12', '1e-14')):
        left, mid, right = (score(x+offset) for offset in (-h, 0, h))
        curvature = (right-mid)+(left-mid)
        assert curvature < 0 and mid > max(left, right)
        shift = h*(left-right)/(2*curvature)
        x += shift
    assert abs(shift) < mp.mpf('1e-20')
    best = score(x)
    assert best > max(score(x-h), score(x+h))
    return x, best, curvature/h**2


def choices(path):
    data = [row.split() for row in path.read_text().splitlines()]
    assert all(int(row[0]) == 1 for row in data)
    return {int(row[1]): row for row in data}


def analyze(work, ranks):
    sources = {side: work/f'native-{tag}-{ranks}'/'output'
               for side, tag in [('old','base'), ('new','remesh')]}
    for directory in sources.values():
        for rank in range(ranks):
            # The fourth call confirms the same field and installed plane.
            shard = lambda i: (directory/f'direction-{i}-r{rank}').read_bytes()
            assert shard(3) == shard(4)
        for k,r in choices(directory/'direction-4-choices').items():
            assert r[2] == r[3] == rows(directory,1)[k]['beta']
    for call in (1,2,3):
        decisions = {side: choices(directory/f'direction-{call}-choices') for side,directory in sources.items()}
        for k in range(13,17):
            aa, bb = (binary(decisions[side][k][3]) for side in ('old','new'))
            for side, directory in sources.items():
                m,h,width,pressure = map(binary, decisions[side][k][7:11])
                points, _ = reference(directory,call,k,m)
                age = binary(rows(directory,0)[k]['age'])
                def score(angle):
                    return values(points,angle,h,width,pressure,age)
                x, maximum, curvature = peak(score, (aa+bb)/2)
                sa, sb = score(aa), score(bb)
                assert maximum >= max(sa,sb)
                yield [ranks,call,k,side,aa,bb,x,maximum,abs(x-aa),abs(x-bb),
                       maximum-sa,maximum-sb,curvature]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    mp.mp.dps = 64
    with args.out.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('ranks call strip field old_rad new_rad peak_rad peak_Pa2m2 old_distance_rad '
                        'new_distance_rad old_loss_Pa2m2 new_loss_Pa2m2 curvature_Pa2m2_per_rad2'.split())
        for ranks in (1,2):
            for row in analyze(args.work,ranks):
                writer.writerow([mp.nstr(v,25) if isinstance(v,mp.mpf) else v for v in row])
                f.flush()


if __name__ == '__main__':
    main()
