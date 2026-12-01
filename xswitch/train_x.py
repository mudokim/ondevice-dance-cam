"""X-switch classifier: same input and CNN as the L-trend model (3 x 16 frames x 17 joints).

  python train_x.py eval      leave-one-video-out, then a holdout on the board recordings
  python train_x.py final     train on both videos + dance negatives, export ONNX

Positives come only from the two phone videos (labels.csv). Board recordings are never trained on.
"""
import csv
import glob
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(ROOT, "l_trend"))
sys.path.insert(0, os.path.join(ROOT, "vector_cam"))
from dancecam.keypoints import encode_window, flip_keypoints  # noqa: E402
from dancecam.models import Deployable, build, n_params  # noqa: E402
from gesturecam.actions import ActionController  # noqa: E402

WINDOW_S, EDGE_S = 0.33, 0.15
USED = [0, 5, 6, 7, 8, 9, 10, 11, 12]          # nose, shoulders, elbows, wrists, hips
UNUSED = [j for j in range(17) if j not in USED]
DANCE_TRAIN, DANCE_TEST = ["bad", "catch", "redred", "trendL"], ["hot2", "mirrorL"]
# X attempts in the board recordings (seconds from the start), checked on the frames
BOARD = {"183826": [(12.0, 17.6), (18.1, 20.2), (37.6, 39.9), (40.5, 41.8), (42.4, 45.9)],
         "184721": [(19.9, 22.4), (23.0, 24.8), (25.7, 27.3), (28.0, 29.9)], "171226": []}


def load(name):
    d = np.load(os.path.join(HERE, "data", name + ".npz"))      # t, kpts (frames, 17, 2), conf (frames, 17)
    t = d["t"] - d["t"][0]
    return t, d["kpts"].astype(np.float32), d["conf"]


def window(t, k, i):
    """Encoded window that ends at frame i, or None when the person is not visible."""
    j = int(np.searchsorted(t, t[i] - WINDOW_S + 1e-6))
    w = k[j:i + 1]
    if len(w) < 4 or not np.isfinite(w[:, USED]).all():
        return None
    w = np.nan_to_num(w)
    img = encode_window(w)
    if img is None:
        return None
    img[:2, :, UNUSED] = 127.5
    img[2, :, UNUSED] = 0
    return img


def augment(w, rng):
    """Jitter a keypoint window: mirror, tilt, stretch, noise."""
    if rng.random() < 0.5:
        w = flip_keypoints(w, 720)
    center = w[:, [11, 12]].mean((0, 1))
    torso = np.linalg.norm(w[:, [5, 6]].mean((0, 1)) - center) + 1e-6
    a = rng.uniform(-0.14, 0.14)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    w = (w - center) @ rot.T * rng.uniform(0.85, 1.15, 2).astype(np.float32)
    w = w + rng.normal(0, 0.025 * torso, w.shape).astype(np.float32) * 0.5 + rng.normal(0, 0.025 * torso, (1, 17, 2)).astype(np.float32)
    return (w + center).astype(np.float32)


def samples(names, labels, rng, copies):
    X, y = [], []
    for name in names:
        t, k, _ = load(name)
        segs = labels.get(name, [])
        for i in range(len(t)):
            inside = any(a <= t[i] <= b for a, b in segs)
            near = any(a - EDGE_S <= t[i] <= b + EDGE_S for a, b in segs)
            if near and not inside:
                continue
            j = int(np.searchsorted(t, t[i] - WINDOW_S + 1e-6))
            w = k[j:i + 1]
            if len(w) < 4 or not np.isfinite(w[:, USED]).all():
                continue
            for n in range(copies * (4 if inside else 1)):
                v = augment(np.nan_to_num(w), rng) if n else np.nan_to_num(w)
                img = encode_window(v)
                if img is None:
                    continue
                img[:2, :, UNUSED] = 127.5
                img[2, :, UNUSED] = 0
                X.append(img)
                y.append(int(inside))
    return np.stack(X), np.array(y)


def train(names, labels, seed, epochs=14):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y = samples(names, labels, rng, copies=3)
    net = Deployable(build("cnn2d", 2))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    counts = np.bincount(y, minlength=2)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (2.0 * counts), dtype=torch.float32))
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(Xt)).split(128):
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
        sched.step()
    net.eval()
    return net, counts


@torch.no_grad()
def probabilities(net, name):
    t, k, conf = load(name)
    imgs = [window(t, k, i) for i in range(len(t))]
    p = np.zeros(len(t))
    idx = [i for i, v in enumerate(imgs) if v is not None and min(conf[i][[7, 8, 9, 10]]) >= 0.15]
    for s in range(0, len(idx), 256):
        part = idx[s:s + 256]
        p[part] = net(torch.from_numpy(np.stack([imgs[i] for i in part]))).softmax(1)[:, 1].numpy()
    return t, p


def events(t, flags, hold_s):
    """The app's own hold / release / cooldown logic."""
    ctrl = ActionController(720, 1280, {"x_hold_s": hold_s})
    return [float(a) for a, f in zip(t, flags) if ctrl._x_switch(float(a), bool(f))[1]]


def score(t, p, segs, thr, hold_s):
    ev = events(t, p > thr, hold_s)
    hit = sum(any(a - 0.2 <= e <= b + 0.5 for e in ev) for a, b in segs)
    false = [round(e, 1) for e in ev if not any(a - 0.2 <= e <= b + 0.5 for a, b in segs)]
    return hit, len(segs), false


def main():
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    labels = {}
    for r in csv.DictReader(open(os.path.join(HERE, "labels.csv"))):
        labels.setdefault(r["video"], []).append((float(r["start_s"]), float(r["end_s"])))
    grid = [(th, h) for th in (0.5, 0.8, 0.95) for h in (0.15, 0.25)]
    if sys.argv[1] == "eval":
        print("== leave one video out (dance clips used as extra negatives:", DANCE_TRAIN, ")")
        total = {g: [0, 0, 0] for g in grid}
        for seed in (0, 1, 2):
            for test, other in (("v1132", "v1134"), ("v1134", "v1132")):
                net, counts = train([other] + DANCE_TRAIN, labels, seed)
                clips = [(test, labels[test])] + [(n, []) for n in DANCE_TEST]
                probs = [(segs, *probabilities(net, n)) for n, segs in clips]
                for g in grid:
                    for segs, t, p in probs:
                        h, n, f = score(t, p, segs, *g)
                        total[g][0] += h
                        total[g][1] += n
                        total[g][2] += len(f)
                print(f"  seed {seed} test {test}: train windows neg/pos {counts.tolist()}", flush=True)
        for g, (h, n, f) in total.items():
            print(f"  thr {g[0]:.2f} hold {g[1]:.2f}s : holds found {h}/{n}   false switches {f}  (3 seeds)")
        print("== board recordings, never trained on (train: both videos + dance)")
        for seed in (0, 1, 2):
            net, _ = train(["v1132", "v1134"] + DANCE_TRAIN, labels, seed)
            probs = {n: probabilities(net, n) for n in list(BOARD) + DANCE_TEST}
            for g in grid:
                out, hits, falses = [], 0, 0
                for name, (t, p) in probs.items():
                    h, n, f = score(t, p, BOARD.get(name, []), *g)
                    hits += h
                    falses += len(f)
                    out.append(f"{name} {h}/{n}" + (f" false{f}" if f else ""))
                print(f"  seed {seed} thr {g[0]:.2f} hold {g[1]:.2f}: found {hits}/9 false {falses} | " + " | ".join(out), flush=True)
    else:
        # 171226 holds hands-together / clap poses and no X: hard negatives. 183826 and 184721 stay unseen.
        net, counts = train(["v1132", "v1134", "171226"] + DANCE_TRAIN + DANCE_TEST, labels, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
        os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
        torch.save(net.state_dict(), os.path.join(HERE, "build", "xswitch.pt"))
        path = os.path.join(HERE, "build", "xswitch.onnx")
        torch.onnx.export(net, torch.zeros(1, 3, 16, 17), path, input_names=["input"], output_names=["logits"],
                          opset_version=12, dynamo=False)
        print("trained on neg/pos", counts.tolist(), "params", n_params(net))
        for thr in (0.5, 0.8, 0.95):
            for hold in (0.15, 0.2):
                out = []
                for name in ("183826", "184721", "171226"):
                    t, p = probabilities(net, name)
                    h, n, f = score(t, p, BOARD[name], thr, hold)
                    out.append(f"{name}{' (in training)' if name == '171226' else ''}: {h}/{n} false {f}")
                print(f"  thr {thr} hold {hold}: " + " | ".join(out))
        # compile for the NPU, calibrating on real windows (half X, half not)
        import dx_com
        X, y = samples(["v1132", "v1134", "171226"] + DANCE_TRAIN, labels, np.random.default_rng(1), copies=1)
        rng = np.random.default_rng(0)
        pick = np.concatenate([rng.choice(np.nonzero(y == c)[0], 50, replace=False) for c in (0, 1)])

        class Calib(torch.utils.data.Dataset):
            def __len__(self):
                return len(pick)

            def __getitem__(self, i):
                return torch.from_numpy(X[pick[i]])

        dx_com.compile(model=path, output_dir=os.path.join(HERE, "build", "xswitch_dxnn"),
                       dataloader=torch.utils.data.DataLoader(Calib(), batch_size=1, shuffle=False),
                       calibration_num=len(pick), opt_level=1, gen_log=True)
        # reference windows for comparing the board's INT8 outputs with this FP32 model
        ref_x, ref_p = [], []
        for name in ("183826", "184721"):
            t, k, _ = load(name)
            for i in range(0, len(t)):
                img = window(t, k, i)
                if img is not None:
                    q = np.clip(np.round(img), 0, 255).astype(np.uint8)
                    with torch.no_grad():
                        ref_p.append(float(net(torch.from_numpy(q.astype(np.float32))[None]).softmax(1)[0, 1]))
                    ref_x.append(q.transpose(1, 2, 0))
        np.savez_compressed(os.path.join(HERE, "build", "ref_windows.npz"), X=np.array(ref_x), p=np.array(ref_p))
        print("reference windows", len(ref_x))


if __name__ == "__main__":
    main()
