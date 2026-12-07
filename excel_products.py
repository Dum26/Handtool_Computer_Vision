"""Import the Excel catalog and match YOLO attributes against it."""
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from openpyxl import load_workbook
from rapidfuzz.distance import Levenshtein
from product_ranking import normalized, category
from tool_fields import size_value

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / 'Database' / 'Cole.xlsx'
DATABASE = ROOT / 'products.sqlite3'


def import_products():
    book = load_workbook(WORKBOOK, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        headers = next(rows)
        expected = ('Part ID', 'Part_Number', 'Tên sản phẩm', 'ID danh mục',
                    'Danh mục', 'Thương hiệu', 'Vendor_pn', 'Kích thước')
        if tuple(headers[:8]) != expected:
            raise ValueError('Unexpected Excel columns')
        products = []
        for row in rows:
            if not row[0]:
                continue
            products.append(tuple('' if value is None else str(value).strip() for value in row[:8]))
        if not products:
            raise ValueError('Excel catalog is empty')
        with closing(sqlite3.connect(DATABASE)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS excel_products (part_id TEXT PRIMARY KEY, part_number TEXT, name TEXT, category_id TEXT, category TEXT, brand TEXT, vendor_pn TEXT, size TEXT)')
            db.execute('DELETE FROM excel_products')
            db.executemany('INSERT INTO excel_products VALUES (?, ?, ?, ?, ?, ?, ?, ?)', products)
        return len(products)
    finally:
        book.close()


def kind(value):
    text = normalized(value)
    if 'tudong1daumieng' in text or 'tudongmotdaumieng' in text:
        return 'vongmiengtudong'
    return category(value)


def sizes(value):
    value = str(value).strip().lower().replace('×', 'x')
    parts = re.split(r'\s*(?:x|·)\s*', value)
    values = [size_value(part) for part in parts]
    return set(values) if values and all(number is not None for number in values) else set()


def catalog_values(label, brand='', code='', exact_code_only=False):
    with closing(sqlite3.connect(f'{DATABASE.as_uri()}?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT category, brand, vendor_pn, size FROM excel_products').fetchall()
    brand = normalized(brand)
    brand = 'topkogyo' if brand == 'top' else brand
    rows = [row for row in rows if kind(row[0]) == kind(label) and
            (not brand or normalized(row[1]) == brand)]
    exact_code = [row for row in rows if code and normalized(row[2]) == normalized(code)]
    if exact_code or exact_code_only:
        rows = exact_code
    return {'code': [row[2] for row in rows if row[2]], 'size': [row[3] for row in rows if row[3]]}


def code_readings(detection):
    readings = {}
    for region in detection.get('text_regions', []):
        if region['kind'] != 'code':
            continue
        for candidate in region['candidates']:
            text = candidate['text'].strip()
            confidence = float(candidate['confidence'])
            if text and confidence >= 0.15:
                readings[text] = max(readings.get(text, 0), confidence)
    for text in detection.get('code_candidates', []):
        readings.setdefault(text, 0.5)
    selected = detection['fields'].get('code', '').strip()
    if selected:
        readings.setdefault(selected, 1.0)
    return [(text, confidence, text != selected) for text, confidence in readings.items()]


def match_code(readings, vendor_pn):
    target = normalized(vendor_pn)
    if not target:
        return None
    matches = []
    for text, confidence, candidate in readings:
        query = normalized(text)
        if not query:
            continue
        # Very short fragments are not enough evidence to repair a product code.
        allowed = 0 if min(len(query), len(target)) < 4 else 1 if max(len(query), len(target)) < 8 else 2
        distance = Levenshtein.distance(query, target, score_cutoff=allowed)
        similarity = Levenshtein.normalized_similarity(query, target)
        if distance <= allowed and similarity >= 0.75:
            matches.append({'observed': text, 'vendor_pn': vendor_pn, 'distance': distance,
                            'similarity': round(similarity * 100, 1), 'confidence': confidence,
                            'candidate': candidate, 'weak': confidence < 0.5})
    return min(matches, key=lambda m: (m['distance'], -m['confidence'])) if matches else None


def find_products(detections, limit=10):
    with closing(sqlite3.connect(f'{DATABASE.as_uri()}?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        products = [dict(row) for row in db.execute('SELECT * FROM excel_products')]
    ranked = {}
    for detection in detections:
        if detection.get('head_only'):
            continue
        fields = detection['fields']
        target_kind = kind(detection['label'])
        brand = normalized(fields.get('brand', ''))
        brand = 'topkogyo' if brand == 'top' else brand
        wanted = sizes(fields.get('other', ''))
        code = normalized(fields.get('code', ''))
        readings = code_readings(detection)
        size_candidates = [sizes(v) for v in detection.get('size_candidates', [])]
        eligible = [item for item in products if target_kind and kind(item['category']) == target_kind]
        same_brand = [item for item in eligible if brand and normalized(item['brand']) == brand]
        if same_brand:
            eligible = same_brand
        for item in eligible:
            matched, conflicts = ['Loại'], []
            score = 1
            code_match = match_code(readings, item['vendor_pn'])
            if code_match:
                score += (6 if code_match['distance'] == 0 else 4) * code_match['confidence'] * code_match['similarity'] / 100
                if code_match['distance'] == 0 and not code_match['candidate'] and not code_match['weak']:
                    matched.append('Mã sản phẩm')
                else:
                    conflicts.append('Mã ứng viên cần xác nhận')
            elif code and item['vendor_pn']:
                conflicts.append('Mã sản phẩm'); score -= 3
            if brand and item['brand']:
                if brand == normalized(item['brand']):
                    matched.append('Thương hiệu'); score += 3
                else:
                    conflicts.append('Thương hiệu'); score -= 2
            found = sizes(item['size'])
            if wanted and found:
                if wanted <= found:
                    matched.append('Kích thước'); score += 4
                else:
                    conflicts.append('Kích thước'); score -= 2
            elif found and any(candidate and candidate <= found for candidate in size_candidates):
                matched.append('Kích thước ứng viên (chưa xác định chiều)'); score += 1
            result = {**item, 'matched': matched, 'conflicts': conflicts, 'code_match': code_match}
            if item['part_id'] not in ranked or score > ranked[item['part_id']][0]:
                ranked[item['part_id']] = (score, result)
    return [item for _, item in sorted(ranked.values(), key=lambda entry: (-entry[0], entry[1]['part_number']))[:limit]]
