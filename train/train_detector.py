"""Train the oriented-box tile detector on the synthetic boards."""
import argparse

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=960)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="mps")
ap.add_argument("--weights", default="yolo11n-obb.pt")
ap.add_argument("--data", default="data/synth/dataset.yaml")
ap.add_argument("--name", default="tiles")
a = ap.parse_args()

model = YOLO(a.weights)
model.train(
    data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
    project="runs", name=a.name, exist_ok=True, workers=6, patience=10,
    degrees=180, flipud=0.5, fliplr=0.5, mosaic=0.5, close_mosaic=5, scale=0.4,
    hsv_h=0.05, hsv_s=0.6, hsv_v=0.4, plots=False,
)
