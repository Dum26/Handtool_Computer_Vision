# AITOOL

## Train YOLO26 segmentation (Windows, GPU 6 GB)

Run from `D:\AITOOL` using the project environment:

```powershell
.venv\Scripts\python.exe "Train_model\YOLO26 Small Segmentation.py"
```

Defaults: 150 epochs, image size 1024, batch 4, GPU 0, workers 0.
Workers stay at 0 to avoid Windows paging-file error 1455 when loading CUDA DLLs.
Check the training pipeline with a short run:

```powershell
.venv\Scripts\python.exe "Train_model\YOLO26 Small Segmentation.py" --epochs 1 --fraction 0.003
```

Checkpoints are saved under `runs/segment/<run>/weights/`.
Close the detection server before a full training run to free GPU memory.
Training requires `albumentations>=2,<3`; the unused installed VietOCR 0.3.13
package pins an older incompatible version and needs a separate environment if used.
The short run checks execution only, not model accuracy.



Sau khi thay `weights/weights.pt`, xuất lại `weights/weights.onnx` rồi chạy server:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe export_onnx.py
.\start.ps1
```

Mặc định sử dụng ONNX Runtime với TensorRT trên GPU, CUDA và CPU cho các phép toán dự phòng. Engine được lưu trong `.trt-cache` cạnh file `weights/weights.onnx`; lần tạo engine đầu có thể mất vài phút. Đặt `$env:YOLO_BACKEND='onnx'` để dùng ONNX Runtime CUDA hoặc `$env:YOLO_BACKEND='torch'` để dùng PyTorch. Mô hình OCR có thể cần tải xuống trong lần đầu.

