"""Export both models to ONNX for the phone app (mobile/models).

The pip reader is exported with its preprocessing and four-rotation averaging
built in: input is BGR pixels 0..255, shape (N, 3, 40, 40); output is (N, 7)
probabilities."""
import argparse
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics import YOLO

from vision.halves import HalfNet
from vision.pipeline import NAMES_DEFAULT

ap = argparse.ArgumentParser()
ap.add_argument("--imgsz", type=int, default=800)
ap.add_argument("--out", default="mobile/models")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


class HalfReaderGraph(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pixels):
        x = pixels / 255.0
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = ((x - mean) ** 2).sum(dim=(1, 2, 3), keepdim=True) / (x[0].numel() - 1)
        x = (x - mean) / var.sqrt().clamp_min(0.03)
        r1 = x.transpose(2, 3).flip(2)
        r2 = x.flip(2).flip(3)
        r3 = x.transpose(2, 3).flip(3)
        return sum(torch.softmax(self.net(v), 1) for v in (x, r1, r2, r3)) / 4


net = HalfNet()
net.load_state_dict(torch.load(NAMES_DEFAULT[1], map_location="cpu"))
graph = HalfReaderGraph(net).eval()
torch.onnx.export(graph, torch.rand(2, 3, 40, 40) * 255, str(out / "halves.onnx"), input_names=["pixels"],
                  output_names=["probs"], dynamic_axes={"pixels": {0: "n"}, "probs": {0: "n"}}, opset_version=17, dynamo=False)

path = YOLO(NAMES_DEFAULT[0]).export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True)
shutil.move(path, out / "tiles.onnx")
print("wrote", sorted(p.name for p in out.glob("*.onnx")))
