import re
from fractions import Fraction


def size_value(text):
    mixed = re.fullmatch(r'\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*(mm|cm|inch|in|\")?\s*', text, re.I)
    if mixed:
        if int(mixed.group(3)) == 0:
            return None
        value = int(mixed.group(1)) + int(mixed.group(2)) / int(mixed.group(3))
        unit = (mixed.group(4) or 'mm').lower()
        return value * (10 if unit == 'cm' else 25.4 if unit in ('inch', 'in', '"') else 1)
    match = re.fullmatch(r'\s*(\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?)\s*(mm|cm|inch|in|\")?\s*', text, re.I)
    if not match:
        return None
    try:
        value = float(Fraction(match.group(1).replace(',', '.').replace(' ', '')))
    except (ValueError, ZeroDivisionError):
        return None
    unit = (match.group(2) or 'mm').lower()
    return value * (10 if unit == 'cm' else 25.4 if unit in ('inch', 'in', '"') else 1)


def sorted_sizes(values):
    # Split only clear standalone sizes; retain uncertain OCR text verbatim.
    items = []
    for value in values:
        if size_value(value) is not None:
            items.append(value)
            continue
        parts = re.split(r'\s*(?:·|;|\s+-\s+|\s+)\s*', value.strip())
        if len(parts) > 1 and all(size_value(part) is not None for part in parts):
            items.extend(parts)
        else:
            items.append(value)
    items = list(dict.fromkeys(items))
    return sorted(items, key=lambda item: (size_value(item) is None, size_value(item) or 0))


BRANDS = ('ASAHI', 'BOSI', 'TOP KOGYO', 'SATA', 'TOPTUL', 'KINGTONY', 'KING TONY', 'STANLEY', 'YATO', 'TONE', 'KTC', 'TEKIRO', 'TOTAL', 'INGCO', 'TOLSEN', 'BAHCO', 'GEDORE')


def extract_fields(texts):
    fields = {'code': [], 'brand': [], 'other': []}
    for entry in texts:
        remaining = entry['text'].strip()
        for brand in BRANDS:
            pattern = r'(?<!\w)' + re.escape(brand) + r'(?!\w)'
            if re.search(pattern, remaining, re.I):
                if brand not in fields['brand']:
                    fields['brand'].append(brand)
                remaining = re.sub(pattern, '', remaining, flags=re.I)
        pattern = (r'(?<!\w)(?:MODEL|CODE|NO\.?|MÃ)\s*[:#.-]?\s*[A-Z0-9][A-Z0-9-]*'
                   r'|(?<!\w)\d+(?:[.,]\d+)?\s*(?:mm|cm|inch|in|\")(?!\w)'
                   r'|(?<!\w)[A-Z]+[- ]?\d[A-Z0-9-]*'
                   r'|(?<!\w)\d+(?:[.,/]\d+)?(?!\w)')
        for match in re.finditer(pattern, remaining, re.I):
            token = match.group().strip()
            if re.match(r'^(?:MODEL|CODE|NO\.?|MÃ)\b', token, re.I):
                key = 'code'
            elif re.search(r'(?:mm|cm|inch|in|\")$', token, re.I):
                key = 'other'
            elif re.search(r'[A-Za-z]', token) or (token.isdigit() and len(token) >= 5):
                # shortcut: five or more digits are treated as a code; refine with product examples.
                key = 'code'
            else:
                key = 'other'
            if token not in fields[key]:
                fields[key].append(token)
    return {key: ' · '.join(values) for key, values in fields.items()}
