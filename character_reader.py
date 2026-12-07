"""Read YOLO character detections in original-image Detect/OBB text regions."""
import base64
import math
import unicodedata

import cv2
import numpy as np
from PIL import Image
from tool_fields import size_value


def text_key(text):
    return ''.join(text.casefold().split()).replace(',', '.').replace('×', 'x')


def region_kind(name):
    name = ''.join(c for c in unicodedata.normalize('NFKD', name.casefold())
                   if not unicodedata.combining(c)).replace('đ', 'd')
    name = ''.join(c for c in name if c.isalnum())
    if name in ('kichthuoc', 'size'):
        return 'size'
    if name in ('masanpham', 'productcode', 'code', 'partnumber', 'vendorpn'):
        return 'code'
    return None


def extract_regions(result, include_size_classes=False):
    detections = result.obb if result.obb is not None else result.boxes
    if detections is None:
        return []
    regions = []
    for index, detection in enumerate(detections):
        name = result.names[int(detection.cls.item())]
        kind = region_kind(name)
        if not kind and include_size_classes and size_value(name.replace('-', '/')) is not None:
            kind = 'size'
        if not kind:
            continue
        if result.obb is not None:
            polygon = detection.xyxyxyxy[0].cpu().numpy().astype(np.float32)
        else:
            x1, y1, x2, y2 = detection.xyxy[0].tolist()
            polygon = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        regions.append({'id': index, 'kind': kind, 'polygon': polygon,
                        'obb': result.obb is not None, 'confidence': float(detection.conf.item())})
    kept = []
    for region in sorted(regions, key=lambda r: -r['confidence']):
        duplicate = False
        for previous in kept:
            if previous['kind'] != region['kind']:
                continue
            intersection, _ = cv2.intersectConvexConvex(region['polygon'], previous['polygon'])
            union = cv2.contourArea(region['polygon']) + cv2.contourArea(previous['polygon']) - intersection
            if union > 0 and intersection / union >= 0.6:
                duplicate = True
                break
        if not duplicate:
            kept.append(region)
    return kept


def assign_owner(polygon, tool_polygons):
    """Require most of a text region to belong to one geometrically distinct tool."""
    region = cv2.convexHull(np.asarray(polygon, np.float32))
    area = cv2.contourArea(region)
    if area <= 0:
        return None
    candidates = []
    for index, polygon in tool_polygons.items():
        intersection, _ = cv2.intersectConvexConvex(region, cv2.convexHull(np.asarray(polygon, np.float32)))
        if intersection / area >= 0.8:
            candidates.append(index)
    return candidates[0] if len(candidates) == 1 else None


def select_sizes(observations):
    kept = []
    for item in sorted(observations, key=lambda item: -item['confidence']):
        polygon = np.asarray(item['polygon'], np.float32)
        duplicate = False
        for previous in kept:
            other = np.asarray(previous['polygon'], np.float32)
            intersection, _ = cv2.intersectConvexConvex(polygon, other)
            smaller = min(cv2.contourArea(polygon), cv2.contourArea(other))
            if smaller > 0 and intersection / smaller >= 0.5:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def crop_region(pixels, polygon, padding=0.08):
    points = np.asarray(polygon, np.float32).reshape(4, 2)
    if not np.isfinite(points).all() or cv2.contourArea(cv2.convexHull(points)) < 1:
        raise ValueError('Invalid text region')
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
    points = center + (points - center) * (1 + 2 * padding)
    width = max(np.linalg.norm(points[1] - points[0]), np.linalg.norm(points[2] - points[3]))
    height = max(np.linalg.norm(points[3] - points[0]), np.linalg.norm(points[2] - points[1]))
    width, height = max(2, round(float(width))), max(2, round(float(height)))
    if width * height > 30_000_000 or not np.isfinite(points).all():
        raise ValueError('Invalid text region')
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(points.astype(np.float32), target)
    crop = cv2.warpPerspective(pixels, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return crop, matrix


def rotate_bound(pixels, angle):
    height, width = pixels.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = max(1, math.ceil(width * cosine + height * sine - 1e-6))
    new_height = max(1, math.ceil(height * cosine + width * sine - 1e-6))
    matrix[:, 2] += [(new_width - width) / 2, (new_height - height) / 2]
    homography = np.vstack([matrix, [0, 0, 1]])
    return cv2.warpAffine(pixels, matrix, (new_width, new_height), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE), homography


def estimate_skew(pixels):
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=15,
                            minLineLength=max(12, min(gray.shape) // 2), maxLineGap=5)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        angle = (angle + 45) % 90 - 45
        if 2 <= abs(angle) <= 35:
            angles.append(angle)
    return float(np.median(angles)) if len(angles) >= 3 else 0.0


def enhancements(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    mean, contrast = float(gray.mean()), float(gray.std())
    if mean < 70 or mean > 190:
        gamma = 0.7 if mean < 70 else 1.4
        lut = np.array([255 * (i / 255) ** gamma for i in range(256)], np.uint8)
        yield 'gamma', cv2.LUT(crop, lut)
    if contrast < 45:
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2, tileGridSize=(4, 4)).apply(lab[:, :, 0])
        yield 'clahe', cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 100:
        yield 'sharpen', cv2.addWeighted(crop, 1.3, cv2.GaussianBlur(crop, (0, 0), 1), -0.3, 0)
    if np.mean(gray > 245) > 0.15:
        yield 'denoise', cv2.medianBlur(crop, 3)


def decode_characters(result, inverse):
    detections = result.obb if result.obb is not None else result.boxes
    characters = []
    for item in detections:
        if result.obb is not None:
            polygon = item.xyxyxyxy[0].cpu().numpy().astype(np.float32)
        else:
            x1, y1, x2, y2 = item.xyxy[0].tolist()
            polygon = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        characters.append({'class_name': result.names[int(item.cls.item())],
                           'confidence': float(item.conf.item()), 'crop_polygon': polygon})
    kept = []
    for char in sorted(characters, key=lambda c: -c['confidence']):
        polygon = char['crop_polygon']
        duplicate = False
        for previous in kept:
            other = previous['crop_polygon']
            intersection, _ = cv2.intersectConvexConvex(polygon, other)
            union = cv2.contourArea(polygon) + cv2.contourArea(other) - intersection
            if union > 0 and intersection / union > 0.5:
                duplicate = True
                break
        if not duplicate:
            kept.append(char)
    lines = []
    typical_height = float(np.median([np.ptp(c['crop_polygon'][:, 1]) for c in kept])) if kept else 1
    for char in sorted(kept, key=lambda c: c['crop_polygon'][:, 1].mean()):
        y = float(char['crop_polygon'][:, 1].mean())
        height = max(1.0, typical_height, float(np.ptp(char['crop_polygon'][:, 1])))
        line = next((line for line in lines if abs(line[0]['crop_polygon'][:, 1].mean() - y) < height * 0.6), None)
        if line is None:
            lines.append([char])
        else:
            line.append(char)
    ordered, texts = [], []
    for line in lines:
        line.sort(key=lambda c: c['crop_polygon'][:, 0].mean())
        tokens = []
        typical_width = float(np.median([np.ptp(c['crop_polygon'][:, 0]) for c in line]))
        for index, char in enumerate(line):
            if index and char['crop_polygon'][:, 0].min() - line[index - 1]['crop_polygon'][:, 0].max() > typical_width:
                tokens.append(' ')
            tokens.append(char['class_name'])
        texts.append(''.join(tokens))
        ordered.extend(line)
    for char in ordered:
        char['polygon'] = cv2.perspectiveTransform(char['crop_polygon'][None], inverse)[0].tolist()
        char['crop_polygon'] = char['crop_polygon'].tolist()
    raw = ' '.join(texts)
    # User-defined interpretation of the trained '-' class; retain the raw label too.
    text = raw.replace('-', '/')
    return {'raw_text': raw, 'text': text, 'characters': ordered, 'lines': texts,
            'confidence': min((c['confidence'] for c in ordered), default=0),
            'mean_confidence': float(np.mean([c['confidence'] for c in ordered])) if ordered else 0,
            'multiline': len(lines) > 1}


class CharacterReader:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def read(self, image, region, expected=()):
        pixels = np.asarray(image.convert('RGB'))
        crop, transform = crop_region(pixels, region['polygon'])
        # Keep the unfiltered original crop for comparison and API inspection.
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        original = 'data:image/png;base64,' + base64.b64encode(encoded).decode() if ok else None
        skew = 0 if region['obb'] else estimate_skew(crop)
        base, correction = rotate_bound(crop, skew) if skew else (crop, np.eye(3))
        expected_keys = {text_key(value) for value in expected if value}
        candidates = []

        def attempt(angle, variant, pixels, alignment=None):
            rotated, rotation = rotate_bound(pixels, angle)
            result = self.model.predict(Image.fromarray(rotated), conf=0.15, device=self.device, verbose=False)[0]
            alignment = correction if alignment is None else alignment
            candidate = decode_characters(result, np.linalg.inv(rotation @ alignment @ transform))
            candidate.update(angle=angle, deskew_angle=skew if variant != 'uncorrected' else 0, variant=variant,
                             database_match=text_key(candidate['text']) in expected_keys if candidate['text'] else False)
            if candidate['text']:
                candidates.append(candidate)
            return candidate

        preferred = 0 if base.shape[1] >= base.shape[0] else 90
        first = attempt(preferred, 'original', base)
        # Geometry gives the line axis, but cannot distinguish 6/9 or M/W direction.
        ambiguous_glyph = any(c['class_name'] in ('6', '9', 'M', 'W', 'm', 'w') for c in first['characters'])
        if not first['database_match'] or ambiguous_glyph or first['confidence'] < 0.5 or first['multiline']:
            attempt((preferred + 180) % 360, 'original', base)
        def reliable(candidate):
            fraction = '/' in candidate['text'] and size_value(candidate['text']) is not None
            return candidate['confidence'] >= 0.5 and (not candidate['multiline'] or fraction)
        if not any(c['database_match'] and reliable(c) for c in candidates):
            if not reliable(first) or first['confidence'] < 0.75 or (expected_keys and not first['database_match']):
                if skew:
                    for angle in (preferred, (preferred + 180) % 360):
                        attempt(angle, 'uncorrected', crop, np.eye(3))
                for angle in ((preferred + 90) % 360, (preferred + 270) % 360):
                    attempt(angle, 'original', base)
                for variant, enhanced in enhancements(base):
                    for angle in (preferred, (preferred + 180) % 360):
                        attempt(angle, variant, enhanced)
        strong = [c for c in candidates if reliable(c)]
        database_strings = {c['text'] for c in strong if c['database_match']}
        strings = database_strings if database_strings else {c['text'] for c in strong}
        selected = next(iter(strings)) if len(strings) == 1 else ''
        if not database_strings and any(char['class_name'] in ('6', '9', 'M', 'W', 'm', 'w')
                                        for c in strong for char in c['characters']):
            selected = ''
        chosen = max((c for c in strong if c['text'] == selected), key=lambda c: c['confidence'], default=None)
        return {'region_id': region['id'], 'kind': region['kind'], 'polygon': region['polygon'].tolist(),
                'region_confidence': region['confidence'], 'crop_original': original,
                'selected': selected, 'confidence': chosen['confidence'] if chosen else None,
                'orientation_resolved': bool(selected and database_strings and len({c['angle'] for c in strong if c['text'] == selected}) == 1),
                'selection_reason': 'database' if selected and database_strings else 'consistent_reading' if selected else 'ambiguous_or_weak',
                'candidates': candidates}
