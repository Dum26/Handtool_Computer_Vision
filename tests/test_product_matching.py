import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from excel_products import match_code, code_readings, find_products


class ProductMatchingTests(unittest.TestCase):
    def test_exact_and_one_wrong_character(self):
        exact = match_code([('43603', .8, False)], '43603')
        self.assertEqual(exact['distance'], 0)
        near = match_code([('43663', .25, True)], '43603')
        self.assertEqual(near['distance'], 1)
        self.assertEqual(near['similarity'], 80)
        self.assertTrue(near['weak'])
        self.assertTrue(near['candidate'])

    def test_reject_short_fragments_and_unrelated_codes(self):
        self.assertIsNone(match_code([('9', .9, True)], '43603'))
        self.assertIsNone(match_code([('063', .9, True)], '43603'))
        self.assertIsNone(match_code([('99999', .9, True)], '43603'))
        self.assertEqual(match_code([('007', .9, False)], '007')['distance'], 0)

    def test_no_manufactured_prefix_or_silent_overwrite(self):
        proposal = match_code([('380810', .9, False)], 'BS380810')
        self.assertEqual(proposal['distance'], 2)
        self.assertEqual(proposal['observed'], '380810')
        detection = {'fields': {'code': ''}, 'text_regions': [
            {'kind': 'code', 'candidates': [{'text': '43663', 'confidence': .2}]}]}
        self.assertEqual(code_readings(detection), [('43663', .2, True)])
        self.assertEqual(detection['fields']['code'], '')

    def test_database_ranking_uses_brand_and_weak_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            database=Path(temp)/'products.sqlite3'
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('CREATE TABLE excel_products (part_id TEXT, part_number TEXT, name TEXT, category TEXT, brand TEXT, vendor_pn TEXT, size TEXT)')
                db.executemany('INSERT INTO excel_products VALUES (?,?,?,?,?,?,?)',[
                    ('1','SAT-43603','one','Cờ Lê Vòng Miệng','Sata','43603','7'),
                    ('2','SAT-43101','two','Cờ Lê Vòng Miệng','Sata','43101','7'),
                    ('3','OTHER-43663','three','Cờ Lê Vòng Miệng','Bosi','43663','7'),
                    ('4','SAT-OTHER','four','Cờ Lê 2 Đầu Vòng','Sata','43663','7')])
            detection={'label':'Cờ lê vòng miệng','fields':{'brand':'SATA','other':'7','code':''},
                       'text_regions':[{'kind':'code','candidates':[{'text':'43663','confidence':.25}]}]}
            with patch('excel_products.DATABASE',database):
                products=find_products([detection])
            self.assertEqual([p['part_id'] for p in products],['1','2'])
            self.assertEqual(products[0]['code_match']['observed'],'43663')
            self.assertIn('Mã ứng viên cần xác nhận',products[0]['conflicts'])
            self.assertEqual(detection['fields']['code'],'')


if __name__=='__main__':
    unittest.main()
