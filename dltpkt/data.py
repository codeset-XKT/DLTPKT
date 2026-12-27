"""Read the bundled Statics histories and split learners before segmentation."""

from pathlib import Path

import numpy as np
import torch

# The two public files store an older partition. Interleave the histories in
# their original order before applying the fixed experiment permutation.
# These are zero-based positions of rows from test_all_feature.txt, in order.
# fmt: off
_TEST_POSITIONS = frozenset((
    6, 7, 8, 11, 13, 14, 26, 32, 36, 37, 38, 42, 44, 50, 52, 54, 55, 57, 61, 66, 70, 73, 75,
    83, 85, 86, 89, 90, 91, 93, 95, 96, 98, 101, 102, 105, 107, 111, 113, 117, 119, 120, 123,
    124, 125, 129, 131, 132, 136, 137, 139, 140, 146, 162, 165, 173, 174, 175, 178, 180, 185,
    191, 198, 200, 203, 209, 211, 212, 216, 218, 222, 224, 227, 231, 233, 234, 239, 241, 242,
    243, 245, 247, 249, 251, 252, 253, 256, 258, 260, 265, 266, 268, 277, 281, 282, 285, 287,
    288, 290, 293, 294, 295, 297, 298, 301, 306, 309, 310, 312, 315, 318, 322,
))
# fmt: on


def graph(qs, rows):
    # C[target,source] = mass of adjacent source->target transitions.
    C = np.zeros((qs.shape[1],) * 2, np.float64)
    wt = qs / qs.sum(1, keepdims=True).clip(min=1)
    for q, t, y in rows:
        a = wt[q]
        C += a[1:].T @ a[:-1]
    np.fill_diagonal(C, 0.0)
    return C / np.where(C.sum(1, keepdims=True) > 0, C.sum(1, keepdims=True), 1)


def parse(f):
    lines = f.read_text().splitlines()
    assert len(lines) % 6 == 0
    rows = []
    for i in range(0, len(lines), 6):
        q, t, y = [np.fromstring(lines[i + j], sep=",", dtype=np.float64) for j in [1, 2, 5]]
        assert len(q) == len(t) == len(y) == int(lines[i]) and len(q) >= 3
        assert np.isin(y, [0, 1]).all() and np.all(np.isfinite(t)) and (np.diff(t) >= 0).all()
        assert np.equal(q, q.astype(int)).all() and q.min() >= 0
        rows.append((q.astype(np.int64), t, y.astype(np.int64)))
    return rows


def load_statics(data_dir, max_len=200, min_len=3):
    """Return question tags, the training graph, and three padded splits."""
    if not 2 <= min_len <= max_len:
        raise ValueError("Expected 2 <= min_len <= max_len")
    root = Path(data_dir) / "statics"
    train, test = [
        parse(root / "train_test" / f"{part}_all_feature.txt") for part in ("train", "test")
    ]
    if (len(train), len(test)) != (219, 112):
        raise ValueError("Expected the bundled Statics history files")
    n = len(train) + len(test)
    a, b = iter(train), iter(test)
    rows = [next(b if i in _TEST_POSITIONS else a) for i in range(n)]
    if len({tuple(v.tobytes() for v in r) for r in rows}) != n:
        raise ValueError("Duplicate histories")
    qfile = root / "graph/ques_skill.csv"
    pairs = np.loadtxt(qfile, delimiter=",", skiprows=1, dtype=np.int64)
    assert pairs.shape[1] == 2 and pairs.min() >= 0
    qs = np.zeros(tuple(pairs.max(0) + 1), np.float32)
    qs[tuple(pairs.T)] = 1.0
    assert (qs.sum(1) > 0).all() and max(r[0].max() for r in rows) < len(qs)
    seed = 714
    n = len(rows)
    h = round(0.2 * n)
    ids = np.random.default_rng(seed).permutation(n)
    groups = {"train": ids[: n - 2 * h], "valid": ids[n - 2 * h : n - h], "test": ids[n - h :]}

    g = graph(qs, [rows[i] for i in groups["train"]]).astype(np.float32)
    splits = {}
    for name, idx in groups.items():
        segments = []
        for uid in idx:
            q, t, y = rows[uid]
            for k in range(0, len(q) - min_len + 1, max_len):
                end = k + max_len
                segments.append((q[k:end], t[k:end] - t[k], y[k:end], uid, k))
        segments.sort(key=lambda row: len(row[0]))
        if not segments:
            raise ValueError(f"No usable {name} segments")
        q = np.zeros((len(segments), max_len), np.int64)
        y = np.zeros_like(q)
        t = np.zeros_like(q, dtype=np.float64)
        lengths, users, offsets = np.empty((3, len(segments)), np.int64)
        for j, (questions, times, labels, uid, start) in enumerate(segments):
            size = len(questions)
            q[j, :size], t[j, :size], y[j, :size] = questions, times, labels
            lengths[j], users[j], offsets[j] = size, uid, start
        arrays = {"q": q, "t": t, "y": y, "l": lengths, "u": users, "off": offsets}
        splits[name] = {key: torch.from_numpy(v) for key, v in arrays.items()}
    return torch.from_numpy(qs), torch.from_numpy(g), splits


def iter_data(z, bs, rng=None):
    """Bucket by length, perturbing the order only during training."""
    if bs <= 0:
        raise ValueError("Batch size must be positive")
    lengths = z["l"].numpy()
    ids = np.arange(len(lengths))
    if rng is not None:
        ids = np.argsort(lengths + rng.uniform(-28, 28, len(ids)))
    groups = [ids[i : i + bs] for i in range(0, len(ids), bs)]
    if rng is not None:
        rng.shuffle(groups)
    for idx in groups:
        n = int(lengths[idx].max())
        ii = torch.as_tensor(idx)
        q, t, y = [z[k][ii, :n] for k in ("q", "t", "y")]
        mask = torch.arange(1, n)[None, :] < z["l"][ii, None]
        x = q[:, :-1], y[:, :-1], q[:, 1:], t[:, :-1, None]
        yield x, y[:, 1:].float(), mask
