"""Export the selected YOLO segmentation checkpoint."""
from pathlib import Path

from ultralytics import YOLO


if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'weights'
    for name in ('yolo26s_full.pt',):
        YOLO(str(root / name)).export(format='onnx', imgsz=1024, batch=1,
                                     dynamic=False, simplify=False, opset=17, device='cpu')
