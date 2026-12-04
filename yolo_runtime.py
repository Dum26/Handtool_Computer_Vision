"""Project ONNX Runtime backend; retain Ultralytics preprocessing and results."""
import os
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.backends.onnx import ONNXBackend


class TensorRTONNXBackend(ONNXBackend):
    def load_model(self, weight):
        import onnxruntime as ort

        # Load CUDA/cuDNN from the installed PyTorch before opening ORT sessions.
        ort.preload_dlls()
        providers = ['CPUExecutionProvider']
        if self.device.type == 'cuda':
            providers.insert(0, ('CUDAExecutionProvider', {'device_id': self.device.index or 0}))
            if os.environ.get('YOLO_BACKEND', 'tensorrt') == 'tensorrt':
                import tensorrt  # Load the wheel's TensorRT DLLs on Windows.

                cache = Path(weight).parent / '.trt-cache'
                cache.mkdir(exist_ok=True)
                providers.insert(0, ('TensorrtExecutionProvider', {
                    'device_id': self.device.index or 0,
                    'trt_engine_cache_enable': True,
                    'trt_engine_cache_path': str(cache),
                    'trt_max_workspace_size': 512 * 1024 * 1024,
                }))
        print(f'Loading {Path(weight).name} ({providers[0][0] if isinstance(providers[0], tuple) else providers[0]})...', flush=True)
        self.session = ort.InferenceSession(str(weight), providers=providers)
        active = self.session.get_providers()
        requested = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        if requested not in active:
            raise RuntimeError(f'{requested} failed to load; active providers: {active}')
        print(f'{Path(weight).name}: {active}', flush=True)
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.apply_metadata(dict(self.session.get_modelmeta().custom_metadata_map))
        self.dynamic = isinstance(self.session.get_outputs()[0].shape[0], str)
        self.fp16 = 'float16' in self.session.get_inputs()[0].type
        # ORT owns output allocation, including segmentation prototypes.
        self.use_io_binding = False


def load_yolo(weight):
    weight = Path(weight)
    mode = os.environ.get('YOLO_BACKEND', 'tensorrt')
    if mode not in ('tensorrt', 'onnx', 'torch'):
        raise ValueError('YOLO_BACKEND must be tensorrt, onnx or torch')
    if mode == 'torch':
        return YOLO(str(weight))
    onnx = weight.with_suffix('.onnx')
    if not onnx.exists() or onnx.stat().st_mtime < weight.stat().st_mtime:
        raise RuntimeError(f'Export {weight.name} first: python export_onnx.py')
    task = YOLO(str(weight)).task
    AutoBackend._BACKEND_MAP['onnx'] = TensorRTONNXBackend
    model = YOLO(str(onnx), task=task)
    model.predict(Image.new('RGB', (640, 640), 'white'),
                  device=0 if torch.cuda.is_available() else 'cpu', verbose=False)
    return model
