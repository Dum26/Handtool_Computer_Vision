"""Rank visual matches with conservative, explainable product metadata."""
import re
import unicodedata


def normalized(value):
    value = unicodedata.normalize('NFKD', value.casefold().replace('đ', 'd'))
    return ''.join(ch for ch in value if ch.isalnum() and not unicodedata.combining(ch))


def category(value):
    value = normalized(value)
    if 'duoichuot' in value:
        return 'duoichuot'
    if 'colexich' in value:
        return 'xich'
    if 'vongmiengtudong' in value:
        return 'vongmiengtudong'
    if 'vongmieng' in value:
        return 'vongmieng'
    if '2daumieng' in value or 'haidaumieng' in value:
        return 'haidaumieng'
    if '2dauvong' in value or 'haidauvong' in value:
        return 'haidauvong'
    return None


def metric_sizes(value, catalog=False):
    if not value:
        return set()
    value = value.casefold().strip()
    if catalog:
        match = re.fullmatch(r'\s*(\d+(?:[.,]\d+)?)(?:\s*[x×]\s*(\d+(?:[.,]\d+)?))?\s*mm\s*', value)
        if not match:
            return set()
        return {float(part.replace(',', '.')) for part in match.groups() if part}
    parts = [part.strip() for part in value.split('·')]
    # Bare integer/decimal YOLO classes do not specify a unit. Values below 5
    # and fractional/inch readings are ambiguous and cannot safely be compared.
    if not all(re.fullmatch(r'\d+(?:[.,]\d+)?\s*(?:mm)?', part) for part in parts):
        return set()
    numbers = {float(re.sub(r'\s*mm$', '', part).replace(',', '.')) for part in parts}
    return numbers if all(number >= 5 for number in numbers) else set()


def evidence(product, detected):
    matched, conflicts = [], []
    score = 0.0
    query_codes = [normalized(v) for v in detected.get('code', '').split('·') if v.strip()]
    product_code = normalized(product.get('code', ''))
    if query_codes and product_code:
        if product_code in query_codes:
            matched.append('Mã')
            score += 0.35
        else:
            conflicts.append('Mã')
            score -= 0.10
    brand = normalized(detected.get('brand', ''))
    item_brand = normalized(product.get('brand', ''))
    if brand == 'top':
        brand = 'topkogyo'
    if brand and item_brand:
        if brand == item_brand:
            matched.append('Thương hiệu')
            score += 0.12
        else:
            conflicts.append('Thương hiệu')
            score -= 0.06
    found_type = category(detected.get('category', ''))
    item_type = category(product.get('category', ''))
    if found_type and item_type:
        if found_type == item_type:
            matched.append('Loại')
            score += 0.10
        else:
            conflicts.append('Loại')
            score -= 0.05
    found_sizes = metric_sizes(detected.get('other', ''))
    item_sizes = metric_sizes(product.get('size', ''), catalog=True)
    if found_sizes and item_sizes:
        if found_sizes.issubset(item_sizes):
            matched.append('Kích thước')
            score += 0.12
        elif found_sizes.isdisjoint(item_sizes):
            conflicts.append('Kích thước')
            score -= 0.06
        else:
            conflicts.append('Một phần kích thước')
            score -= 0.03
    return score, matched, conflicts
