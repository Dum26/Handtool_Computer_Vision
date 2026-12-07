import base64
import io
import json
import warnings
import traceback
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tool_fields import sorted_sizes

from PIL import Image, ImageOps, ImageDraw, ImageFont, UnidentifiedImageError
OPEN_IMAGE = Image.open
from yolo_runtime import load_yolo
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from excel_products import import_products, find_products, catalog_values, sizes
from character_reader import CharacterReader, extract_regions, assign_owner, select_sizes
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights'
Image.MAX_IMAGE_PIXELS = 20_000_000
MODELS = {'yolo26': load_yolo(WEIGHTS / 'yolo26s_full.pt'), 'yolo11': YOLO(str(WEIGHTS / 'yolo11m_full.pt'))}
FILTERED_YOLO26 = YOLO(str(WEIGHTS / 'yolo26s_loai_dau_hang.pt'))
FILTERED_YOLO11 = YOLO(str(WEIGHTS / 'yolo11m_loai_dau_hang.pt'))
SIZEPN_MODEL = YOLO(str(WEIGHTS / 'yolo_vung_ma_kich_thuoc.pt'))
DIGIT_MODEL = YOLO(str(WEIGHTS / 'yolo26m_chu_so.pt'))
FILTERED_CLASSES = [37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 52, 53]
LABELS = {39: 'Cờ lê 2 đầu miệng', 40: 'Cờ lê 2 đầu vòng', 41: 'Cờ lê đầu tuýp đuôi chuột', 42: 'Cờ lê vòng miệng tự động', 43: 'Cờ lê vòng miệng', 44: 'Cờ lê xích'}
HEAD_LABELS = {45: 'đầu đuôi chuột', 46: 'đầu miệng', 47: 'đầu tuýp', 48: 'đầu vòng', 49: 'đầu vòng tự động'}


def fallback_heads(boxes):
    best = {}
    for box in boxes:
        cls = int(box.cls.item())
        if cls in HEAD_LABELS:
            best[cls] = max(best.get(cls, 0), float(box.conf.item()))
    return [{'label': f'Cờ lê — {HEAD_LABELS[cls]}',
             'confidence': round(score * 100, 1), 'head_only': True,
             'fields': {'code': '', 'other': '', 'brand': ''}}
            for cls, score in best.items()]


def size_label(name):
    parts = name.split('-')
    if len(parts) == 2:
        return '/'.join(parts)
    if len(parts) == 3:
        return f'{parts[0]} {parts[1]}/{parts[2]}'
    return name
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
INFERENCE_LOCK = threading.Lock()


CHARACTER_READER = CharacterReader(DIGIT_MODEL, DEVICE)
REGION_MODES = ('sizepn', 'yolo11_sizepn', 'all_models', 'combined')
FULL_DIGIT_MODES = ('yolo26_digits', 'combined_digits')
TEXT_MODES = (*REGION_MODES, *FULL_DIGIT_MODES)


def model_sizes(result, source):
    observations = []
    for region in extract_regions(result, include_size_classes=True):
        if region['kind'] == 'size':
            name = result.names[int(result.boxes.cls[region['id']])]
            observations.append({'text': size_label('14' if name == '144' else name),
                                 'confidence': region['confidence'], 'source': source,
                                 'polygon': region['polygon'].tolist()})
    return observations


def merge_predictions(first, second):
    if first.names != second.names:
        raise ValueError('Model classes do not match')
    rows = torch.cat((first.boxes.data.cpu(), second.boxes.data.cpu()))
    sources = [0] * len(first.boxes) + [1] * len(second.boxes)
    keep = []
    def group(cls):
        return 0 if cls < 37 else 1 if cls in (37, 38, 51, 52, 53) else 2 if cls in LABELS else 3 if cls in HEAD_LABELS else cls
    for index in rows[:, 4].argsort(descending=True).tolist():
        a = rows[index, :4]
        duplicate = False
        for prev in keep:
            if sources[index] == sources[prev] or group(int(rows[index, 5])) != group(int(rows[prev, 5])):
                continue
            b = rows[prev, :4]
            intersection = (a[2:].minimum(b[2:]) - a[:2].maximum(b[:2])).clamp(min=0).prod()
            union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
            if float(intersection / union.clamp(min=1)) >= 0.65:
                duplicate = True
                break
        if not duplicate:
            keep.append(index)
    first.boxes = Boxes(rows[keep], first.orig_shape)
    return first


def draw_detections(image, result):
    scale = max(1, min(6, 640 / max(image.size)))
    if scale > 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    font_size = max(9, min(14, round(min(image.size) * 0.017)))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    occupied = []
    for box in result.boxes:
        cls = int(box.cls.item())
        coords = [round(v * scale) for v in box.xyxy[0].tolist()]
        color = (0, 220, 185) if cls in LABELS else (230, 75, 95) if cls == 50 else (0, 190, 160)
        draw.rectangle(coords, outline=color, width=1)
    for box in result.boxes:
        cls = int(box.cls.item())
        x1, y1, x2, y2 = [round(v * scale) for v in box.xyxy[0].tolist()]
        color = (0, 220, 185) if cls in LABELS else (230, 75, 95) if cls == 50 else (0, 190, 160)
        names = {45: "\u0110\u1ea7u \u0111u\u00f4i chu\u1ed9t", 46: "\u0110\u1ea7u mi\u1ec7ng", 47: "\u0110\u1ea7u tu\u00fdp", 48: "\u0110\u1ea7u v\u00f2ng", 49: "\u0110\u1ea7u v\u00f2ng t\u1ef1 \u0111\u1ed9ng", 50: "M\u00e3 s\u1ea3n ph\u1ea9m", 54: "K\u00edch th\u01b0\u1edbc"}
        label = f"{LABELS.get(cls, names.get(cls, result.names[cls]))} {float(box.conf.item()):.0%}"
        bounds = draw.textbbox((0, 0), label, font=font)
        w, h = bounds[2] - bounds[0] + 4, bounds[3] - bounds[1] + 4
        x = max(0, min(x1, image.width - w))
        desired = max(0, y1 - h)
        candidates = sorted(range(0, max(1, image.height - h + 1), max(1, h)), key=lambda y: abs(y - desired))
        y = next((y for y in candidates if all(x + w <= l or x >= r or y + h <= t or y >= b for l, t, r, b in occupied)), desired)
        draw.rectangle((x, y, x + w, y + h), fill=color)
        draw.text((x + 2, y + 2 - bounds[1]), label, font=font, fill=(0, 28, 38))
        occupied.append((x, y, x + w, y + h))
    return canvas


def remove_duplicates(result):
    keep = []
    anchors = []
    for box in sorted(result.boxes, key=lambda b: -float(b.conf.item())):
        if int(box.cls.item()) not in HEAD_LABELS:
            continue
        bounds = box.xyxy[0]
        center = (bounds[:2] + bounds[2:]) / 2
        radius = float((bounds[2:] - bounds[:2]).max()) * 0.5
        if not any(float(torch.linalg.vector_norm(center - point)) < min(radius, previous_radius)
                   for point, previous_radius in anchors):
            anchors.append((center, radius))
    for index in result.boxes.conf.argsort(descending=True).tolist():
        duplicate = False
        for previous in keep:
            is_tool = int(result.boxes.cls[index]) in LABELS
            previous_tool = int(result.boxes.cls[previous]) in LABELS
            if int(result.boxes.cls[index]) != int(result.boxes.cls[previous]) and not (is_tool and previous_tool):
                continue
            a, b = result.boxes.xyxy[index], result.boxes.xyxy[previous]
            intersection = (a[2:].minimum(b[2:]) - a[:2].maximum(b[:2])).clamp(min=0).prod()
            union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
            box_iou = float(intersection / union.clamp(min=1))
            threshold = 0.25 if is_tool and result.masks is not None else 0.9
            if is_tool and previous_tool and result.masks is None:
                endpoints = [point for point, _ in anchors if
                             bool(((a[:2] <= point) & (point <= a[2:])).all()) or
                             bool(((b[:2] <= point) & (point <= b[2:])).all())]
                # Partial detections of one wrench can cover opposite ends.
                # Keep overlapping tools when their boxes contain more than two distinct ends.
                if 1 <= len(endpoints) <= 2:
                    threshold = 0.6
            if box_iou < threshold:
                continue
            if result.masks is not None:
                first, second = result.masks.data[index] > 0, result.masks.data[previous] > 0
                shared = (first & second).sum()
                mask_union = (first | second).sum()
                smaller = first.sum().minimum(second.sum())
                if not int(smaller):
                    continue
                mask_iou = float(shared / mask_union.clamp(min=1))
                containment = float(shared / smaller)
                if is_tool:
                    area_ratio = float(smaller / first.sum().maximum(second.sum()).clamp(min=1))
                    same_mask = box_iou >= 0.4 and mask_iou >= 0.35
                    partial_mask = containment >= 0.85 and area_ratio >= 0.3
                    if not (same_mask or partial_mask):
                        continue
                if not is_tool and mask_iou < 0.85:
                    continue
            duplicate = True
            break
        if not duplicate:
            keep.append(index)
    return result[keep]


class Handler(BaseHTTPRequestHandler):
    def send(self, code, data, content_type='application/json; charset=utf-8'):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/':
            self.send(200, (ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        else:
            self.send(404, {'error': 'Không tìm thấy trang.'})

    def do_POST(self):
        with INFERENCE_LOCK:
            self.process_post()

    def process_post(self):
        if self.path != '/api/detect':
            return self.send(404, {'error': 'Không tìm thấy chức năng.'})
        model_name = self.headers.get('X-YOLO-Model', 'yolo26')
        if model_name not in (*MODELS, *TEXT_MODES):
            return self.send(400, {'error': 'Invalid model'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            return self.send(400, {'error': 'Dung lượng ảnh không hợp lệ.'})
        if not 0 < size <= 10 * 1024 * 1024:
            return self.send(413, {'error': 'Chọn ảnh không quá 10 MB.'})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                image = OPEN_IMAGE(io.BytesIO(self.rfile.read(size)))
                if image.format not in ('JPEG', 'PNG', 'WEBP'):
                    return self.send(400, {'error': 'Chọn ảnh JPG, PNG hoặc WEBP.'})
                image = ImageOps.exif_transpose(image).convert('RGB')
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
            return self.send(400, {'error': 'Ảnh bị lỗi hoặc quá lớn. Hãy chọn ảnh khác.'})
        try:
            text_regions = []
            size_observations = []
            if model_name in REGION_MODES:
                parts_models = ([FILTERED_YOLO26, FILTERED_YOLO11] if model_name in ('all_models', 'combined') else
                                [FILTERED_YOLO26 if model_name == 'sizepn' else FILTERED_YOLO11])
                with ThreadPoolExecutor(max_workers=len(parts_models) + 1) as pool:
                    parts_futures = [pool.submit(model.predict, image, conf=0.25, device=DEVICE, verbose=False, classes=FILTERED_CLASSES) for model in parts_models]
                    size_future = pool.submit(SIZEPN_MODEL.predict, image, conf=0.25, device=DEVICE, verbose=False)
                    parts_results = [future.result()[0] for future in parts_futures]
                    size_result = size_future.result()[0]
                result = merge_predictions(*parts_results) if len(parts_results) == 2 else parts_results[0]
                text_regions = extract_regions(size_result)
                rows = []
                for region in text_regions:
                    polygon = region['polygon']
                    rows.append([*polygon.min(axis=0), *polygon.max(axis=0), region['confidence'], 54 if region['kind'] == 'size' else 50])
                if rows:
                    result.boxes = Boxes(torch.cat((result.boxes.data.cpu(), torch.tensor(rows, dtype=torch.float32))), result.orig_shape)
                result.names = {**result.names, 54: 'Kich Thuoc'}
            elif model_name == 'combined_digits':
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(model.predict, image, conf=0.25, device=DEVICE, verbose=False) for model in MODELS.values()]
                    first, second = [future.result()[0] for future in futures]
                size_observations = model_sizes(first, 'YOLO26 Small') + model_sizes(second, 'YOLO11 Medium')
                result = merge_predictions(first, second)
                text_regions = extract_regions(result, include_size_classes=True)
            else:
                model = MODELS['yolo26'] if model_name == 'yolo26_digits' else MODELS[model_name]
                result = model.predict(image, conf=0.25, device=DEVICE, verbose=False)[0]
                if model_name == 'yolo26_digits':
                    size_observations = model_sizes(result, 'YOLO26 Small')
                    text_regions = extract_regions(result, include_size_classes=True)
            result.names = {cls: '14' if name == '144' else name for cls, name in result.names.items()}
            result = remove_duplicates(result)
            detections = []
            tools = [i for i, box in enumerate(result.boxes) if int(box.cls.item()) in LABELS]
            regions = [i for i, box in enumerate(result.boxes) if int(box.cls.item()) in range(0, 39) or int(box.cls.item()) in range(50, 54)]
            # Infer a single wrench only when there is exactly one unambiguous pair of ends.
            if not tools:
                mouth = [i for i, box in enumerate(result.boxes) if int(box.cls.item()) == 46]
                ratchet = [i for i, box in enumerate(result.boxes) if int(box.cls.item()) == 49]
                other_ends = [i for i, box in enumerate(result.boxes) if int(box.cls.item()) in (45, 47, 48)]
                if len(mouth) == len(ratchet) == 1 and not other_ends:
                    a, b = result.boxes[mouth[0]], result.boxes[ratchet[0]]
                    bounds = torch.cat((torch.minimum(a.xyxy[0][:2], b.xyxy[0][:2]),
                                        torch.maximum(a.xyxy[0][2:], b.xyxy[0][2:])))
                    row = torch.cat((bounds, torch.minimum(a.conf, b.conf), bounds.new_tensor([42])))
                    result.boxes.data = torch.cat((result.boxes.data, row.unsqueeze(0)))
                    tools.append(len(result.boxes) - 1)
            # Only associate an end when its center belongs to one wrench.
            for end in result.boxes:
                if int(end.cls.item()) != 49 or float(end.conf.item()) < 0.6:
                    continue
                center = (end.xyxy[0][:2] + end.xyxy[0][2:]) / 2
                owners = [i for i in tools if bool(((result.boxes.xyxy[i][:2] <= center) & (center <= result.boxes.xyxy[i][2:])).all())]
                if len(owners) == 1 and int(result.boxes.cls[owners[0]]) == 43:
                    result.boxes.data[owners[0], -1] = 42
            assigned = {i: [] for i in tools}
            if result.boxes is not None:
                for region in regions:
                    x1, y1, x2, y2 = result.boxes.xyxy[region].tolist()
                    center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    owners = [i for i in tools if (result.boxes.xyxy[i][0] <= center[0] <= result.boxes.xyxy[i][2] and result.boxes.xyxy[i][1] <= center[1] <= result.boxes.xyxy[i][3])]
                    if owners:
                        owner = min(owners, key=lambda i: float((result.boxes.xyxy[i][2:] - result.boxes.xyxy[i][:2]).prod()))
                        assigned[owner].append(region)
            tool_polygons = {}
            for index in tools:
                x1, y1, x2, y2 = result.boxes.xyxy[index].tolist()
                tool_polygons[index] = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], np.float32)
            for region in text_regions:
                region['owner'] = assign_owner(region['polygon'], tool_polygons)
            readings = []
            for index in tools:
                box = result.boxes[index]
                fields = {'code': [], 'other': [], 'brand': []}
                for region in assigned[index]:
                    region_box = result.boxes[region]
                    cls = int(region_box.cls.item())
                    if cls < 37:
                        if model_name not in FULL_DIGIT_MODES:
                            fields['other'].append(size_label(result.names[cls]))
                    elif cls in (50, 54):
                        continue
                    else:
                        fields['brand'].append((float(region_box.conf.item()), result.names[cls].removeprefix('Logo ')))
                brand = max(fields['brand'], default=(0, ''))[1]
                owned_readings = []
                if model_name in TEXT_MODES:
                    expected = catalog_values(LABELS[int(box.cls.item())], brand)
                    for region in sorted(text_regions, key=lambda r: r['kind'] != 'code'):
                        if region['owner'] != index:
                            continue
                        reading = CHARACTER_READER.read(image, region, expected[region['kind']])
                        reading['owner_index'] = index
                        readings.append(reading)
                        owned_readings.append(reading)
                        if reading['selected']:
                            fields['code' if region['kind'] == 'code' else 'other'].append(reading['selected'])
                            if region['kind'] == 'code' and len(set(fields['code'])) == 1:
                                expected = catalog_values(LABELS[int(box.cls.item())], brand, reading['selected'])
                codes = list(dict.fromkeys(fields['code']))
                size_choices = []
                if model_name in FULL_DIGIT_MODES:
                    observations = [item for item in size_observations if assign_owner(item['polygon'], tool_polygons) == index]
                    observations += [{'text': r['selected'], 'confidence': r['confidence'], 'source': 'YOLO26m chữ số', 'polygon': r['polygon']}
                                     for r in owned_readings if r['kind'] == 'size' and r['selected']]
                    size_choices = select_sizes(observations)
                    fields['other'] = [item['text'] for item in size_choices]
                size_conflict = None
                if len(codes) == 1:
                    known_sizes = catalog_values(LABELS[int(box.cls.item())], brand, codes[0], exact_code_only=True)['size']
                    valid = [value for value in fields['other'] if any(sizes(value) and sizes(value) <= sizes(known) for known in known_sizes)]
                    if known_sizes and fields['other'] and len(valid) != len(fields['other']):
                        size_conflict = {'observed': list(dict.fromkeys(fields['other'])), 'catalog': list(dict.fromkeys(known_sizes))}
                fields = {'code': codes[0] if len(codes) == 1 else '',
                          'other': ' · '.join(sorted_sizes(fields['other'])), 'brand': brand}
                detections.append({'label': LABELS[int(box.cls.item())],
                                   'confidence': round(float(box.conf.item()) * 100, 1),
                                   'fields': fields, 'text_regions': owned_readings, 'size_conflict': size_conflict, 'size_choices': size_choices,
                                   'code_candidates': list({c['text'] for r in owned_readings if r['kind'] == 'code' for c in r['candidates'] if c['confidence'] >= 0.5}),
                                   'size_candidates': list({c['text'] for r in owned_readings if r['kind'] == 'size' for c in r['candidates'] if c['confidence'] >= 0.5})})
            for region in text_regions:
                if region['owner'] is None:
                    reading = CHARACTER_READER.read(image, region)
                    reading['owner_index'] = None
                    reading['assignment_status'] = 'unassigned_or_ambiguous'
                    readings.append(reading)
            if not tools:
                detections = fallback_heads(result.boxes)
            output = io.BytesIO()
            draw_detections(image, result).save(output, format='JPEG', quality=90)
            try:
                products = find_products(detections)
                product_error = False
            except Exception:
                traceback.print_exc()
                products, product_error = [], True
            self.send(200, {'detections': detections,
                            'products': products, 'product_error': product_error, 'text_regions': readings,
                            'image': 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode()})
        except Exception:
            traceback.print_exc()
            self.log_error('Inference failed')
            self.send(500, {'error': 'Không xử lý được ảnh. Hãy thử ảnh khác.'})


if __name__ == '__main__':
    try:
        print(f'Đã nhập {import_products()} sản phẩm từ Excel', flush=True)
    except Exception:
        traceback.print_exc()
    print('Đang nạp và khởi động model...', flush=True)
    warmup = Image.new('RGB', (640, 640), 'white')
    for model in (*MODELS.values(), FILTERED_YOLO26, FILTERED_YOLO11, SIZEPN_MODEL, DIGIT_MODEL):
        model.predict(warmup, device=DEVICE, verbose=False)
    print('Mo http://127.0.0.1:8000 — Ctrl+C de dung', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 8000), Handler).serve_forever()
