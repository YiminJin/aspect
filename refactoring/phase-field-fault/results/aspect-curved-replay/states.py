"""Lossless native and FE stage series. Section curves load directly with np.load."""
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
small = ("quiet", "iAll-quiet", "alias", "alias-half", "parent", "parent-half", "iAll", "iDeep")
large = ("active32", "free32", "active64", "free64")
runs = small+large
labels = ("V", "f", "slip", "travel", "theta", "birth")
width = 16


def canonical(x):
    """Zero only x87 padding. Keep all 80 value bits including the exponent."""
    x = np.array(x, np.longdouble, order="C", copy=True)
    assert x.itemsize == 16 and np.finfo(x.dtype).nmant == 63 and sys.byteorder == "little"
    x.view(np.uint8).reshape(-1, 16)[:, 10:] = 0
    return x


def pack(x):
    # Put like bytes together for deflate. Adjacent solver fields share
    # many leading bits, including the sign on tiny positive increments.
    x = canonical(x)
    bits = x.view(np.uint8).reshape(*x.shape, 16)[..., :10].copy()
    bits[:, 1:] ^= bits[:, :1]
    return np.moveaxis(bits, -1, 0)


def unpack(bits):
    x = np.zeros((*bits.shape[1:], 16), np.uint8)
    x[..., :10] = np.moveaxis(bits, 0, -1)
    x[:, 1:] ^= x[:, :1]
    return x.view(np.longdouble)[..., 0]


def block(path):
    """Return full mixed fields and sparse phase/normal fields with physical IDs."""
    with np.load(path) as z:
        return {key:(unpack(z[key]) if z[key].dtype == np.uint8 else z[key]) for key in z}


def archive(o, destination, name):
    from cases import base, native, parent, read, wide
    from matched_stages import all_keys, native_read, restore, results
    source = name.replace("free", "active")
    folder = native/name
    expected = base/source
    count = len(list(expected.glob("pair*.npz")))
    clock, traces = [], {key:[] for key in labels}
    steps = np.loadtxt(folder/"accepted.txt", dtype=wide, ndmin=2)
    assert count == len(steps)
    # Direct substitutions can affect rows in cells crossed by newborn
    # rays. For unmatched free-search spans there is no such comparison.
    rows = read(results/(name+"_matched.csv.gz"))
    indices = {(int(r["step"]), int(r["stage"])):i for i, r in enumerate(rows)}
    detail = np.load(results/(name+"_rows.npz"))["values"]
    assert len(detail) == len(indices)
    points = np.flatnonzero(np.isin(o.station, all_keys))
    matrices = {key:[] for key in ("mixed", "phase", "reaction", "variation", "local_A", "substitution", "rebuilt")}
    frames = []
    for index in range(count+1):
        left = native_read(folder/("start.bin" if not index else f"pair{index}.bin"), o)
        if index:
            right = restore(expected/f"pair{index}.npz", o)[0]
        else:
            origin = "handoff" if name in large else name.split("-")[0]
            right, _ = parent(o, origin)
        for k, side in enumerate((left.mid, left.end)):
            s, r = side.s, right[k]
            clock.append([s.time, r.time])
            for key in labels:
                traces[key].append([getattr(state,key)[all_keys] for state in (s,r)])
            matrices["mixed"].append([s.u, r.u])
            matrices["phase"].append([s.d, r.d])
            matrices["reaction"].append([side.rows, right[k+2]])
            matrices["variation"].append([s.local[points], r.local[points]])
            matrices["local_A"].append([side.A[points]])
            compared = (index, k) in indices
            compare = detail[indices[index, k]] if compared else np.zeros((4, len(o.mass)), wide)
            matrices["substitution"].append(compare[:2])
            matrices["rebuilt"].append(compare[2:])
            frames.append((index, k, int(compared)))
        if len(frames) == 2*width or index == count:
            data = dict(frames=np.array(frames))
            for field, values in matrices.items():
                values = np.array(values)
                if field not in ("mixed", "reaction", "rebuilt"):
                    active = np.flatnonzero(np.any(values != 0, axis=(0, 1)))
                    ids = points[active] if field in ("variation", "local_A") else active
                    data[field+"_ids"] = ids
                    values = values[:, :, active]
                data[field] = pack(values)
                assert np.array_equal(unpack(data[field]), values)
            np.savez_compressed(destination/"fields"/f"{name}_{frames[0][0]:03}.npz", **data)
            frames.clear()
            for rows in matrices.values():
                rows.clear()
    series = {label:canonical(values) for label, values in traces.items()}
    np.savez_compressed(destination/"traces"/(name+".npz"), keys=all_keys, time=clock, **series)
    print(name, count, "lossless pairs plus parent", flush=True)


if __name__ == "__main__":
    from cases import ActivationPlane, root
    destination = root/"series"
    for sub in ("fields", "traces"):
        (destination/sub).mkdir(exist_ok=True, parents=True)
    o = ActivationPlane()
    np.savez_compressed(destination/"layout.npz", free=o.free, mass=o.mass, mean=o.mean,
                        allowed=o.allowed, first=o.first)
    for name in sys.argv[1:] or runs:
        archive(o, destination, name)
