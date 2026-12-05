"""Import the Excel catalog and match YOLO attributes against it."""
import re
import sqlite3
from pathlib import Path

from openpyxl import load_workbook
from product_ranking import normalized, category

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
        with sqlite3.connect(DATABASE) as db:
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
    if not re.fullmatch(r'\d+(?:[.,]\d+)?(?:\s*(?:x|·)\s*\d+(?:[.,]\d+)?)*(?:\s*mm)?', value):
        return set()
    return {float(x.replace(',', '.')) for x in re.findall(r'\d+(?:[.,]\d+)?', value)}


def find_products(detections, limit=10):
    with sqlite3.connect(f'{DATABASE.as_uri()}?mode=ro', uri=True) as db:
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
        for item in products:
            if not target_kind or kind(item['category']) != target_kind:
                continue
            matched, conflicts = ['Loại'], []
            score = 1
            if code and item['vendor_pn']:
                if code == normalized(item['vendor_pn']):
                    matched.append('Mã sản phẩm'); score += 6
                else:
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
            result = {**item, 'matched': matched, 'conflicts': conflicts}
            if item['part_id'] not in ranked or score > ranked[item['part_id']][0]:
                ranked[item['part_id']] = (score, result)
    return [item for _, item in sorted(ranked.values(), key=lambda entry: (-entry[0], entry[1]['part_number']))[:limit]]
