"""Export YOLOv8n-Pose at a smaller input size and compile it for the M1 (PC, dxcom-env).

  python tools/compile_pose.py --imgsz 416 --weights weights/yolov8n-pose.pt --videos data/raw_motion --out build_pose

The /255 normalisation is put inside the ONNX graph, so the .dxnn takes uint8 [1,H,W,3] RGB
exactly like the model shipped with dx_app (same letterbox pre-processing on the board).
Calibration: letterboxed frames spread over the dance videos.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch


def letterbox(img, size):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = round(w * s), round(h * s)
    out = np.full((size, size, 3), 114, np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh))
    return out


def calib_frames(folder, size, n):
    vids = sorted(glob.glob(os.path.join(folder, "*.mp4")))
    per = int(np.ceil(n / len(vids)))
    frames = []
    for v in vids:
        c = cv2.VideoCapture(v)
        want = set(np.linspace(5, int(c.get(7)) - 10, per).astype(int).tolist())
        i = 0
        while want:
            ok, f = c.read()
            if not ok:
                break
            if i in want:
                rgb = cv2.cvtColor(letterbox(f, size), cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32)))
                want.discard(i)
            i += 1
    return frames[:n]


class Div255(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x / 255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--weights", default="weights/yolov8n-pose.pt")
    ap.add_argument("--videos", default="data/raw_motion")
    ap.add_argument("--calib-num", type=int, default=100)
    ap.add_argument("--out", default="build_pose")
    a = ap.parse_args()
    from ultralytics import YOLO
    name = f"yolov8n-pose_{a.imgsz}"
    odir = os.path.join(a.out, name)
    os.makedirs(odir, exist_ok=True)
    net = YOLO(a.weights).model.float().eval().fuse()
    for m in net.modules():                       # same flags the Ultralytics exporter sets on the head
        if hasattr(m, "export"):
            m.export, m.format = True, "onnx"
    wrapped = Div255(net).eval()
    onnx_path = os.path.join(odir, name + ".onnx")
    dummy = torch.zeros(1, 3, a.imgsz, a.imgsz)
    with torch.no_grad():
        wrapped(dummy)
    torch.onnx.export(wrapped, dummy, onnx_path, input_names=["images"], output_names=["output0"],
                      opset_version=12, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(onnx_path))
    X = calib_frames(a.videos, a.imgsz, a.calib_num)
    print(name, "onnx ok, calibration frames", len(X), flush=True)

    class Calib(torch.utils.data.Dataset):
        def __len__(self):
            return len(X)

        def __getitem__(self, i):
            return X[i]

    import dx_com
    t0 = time.time()
    dx_com.compile(model=onnx_path, output_dir=odir, dataloader=torch.utils.data.DataLoader(Calib(), batch_size=1),
                   calibration_num=len(X), opt_level=1, gen_log=True)
    print("compiled in %.0f s:" % (time.time() - t0), glob.glob(odir + "/*.dxnn"))


if __name__ == "__main__":
    main()
