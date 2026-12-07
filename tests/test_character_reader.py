import unittest
import ast
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics.engine.results import Results

from character_reader import (CharacterReader, assign_owner, crop_region,
                              decode_characters, extract_regions, rotate_bound, estimate_skew, select_sizes)
from excel_products import sizes


def result(chars, names=None):
    return Results(np.zeros((40, 100, 3), np.uint8), '', names or {7: '6', 11: '9'},
                   boxes=torch.tensor(chars, dtype=torch.float32).reshape(-1, 6))


class Model:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    def predict(self, *args, **kwargs):
        self.calls += 1
        return [next(self.outputs, result([]))]


class ReaderTests(unittest.TestCase):
    def region(self):
        return {'id': 1, 'kind': 'code', 'polygon': np.array([[10,10],[90,10],[90,30],[10,30]],np.float32),
                'obb': False, 'confidence': .9}

    def test_detect_and_obb_use_names(self):
        detection = Results(np.zeros((100,100,3),np.uint8),'',{8:'Size',12:'Ma San Pham'},
                            boxes=torch.tensor([[10,10,40,30,.9,8]],dtype=torch.float32))
        self.assertEqual(extract_regions(detection)[0]['kind'], 'size')
        oriented = Results(np.zeros((100,100,3),np.uint8),'',{12:'Ma San Pham'},
                           obb=torch.tensor([[50,50,40,10,.4,.9,12]],dtype=torch.float32))
        region = extract_regions(oriented)[0]
        self.assertTrue(region['obb'])
        self.assertEqual(region['kind'], 'code')
        self.assertEqual(region['polygon'].shape, (4,2))

    def test_original_pixels_and_padding(self):
        image = np.arange(100*100*3,dtype=np.uint8).reshape(100,100,3)
        crop, matrix = crop_region(image, self.region()['polygon'])
        self.assertGreater(crop.shape[1],80)
        self.assertGreater(crop.shape[0],20)
        point=np.array([[[50,20]]],np.float32)
        back=cv2.perspectiveTransform(cv2.perspectiveTransform(point,matrix),np.linalg.inv(matrix))
        np.testing.assert_allclose(back,point,atol=.001)
        self.assertEqual(image.shape,(100,100,3))

    def test_full_yolo_size_classes_can_be_read_by_character_model(self):
        prediction=Results(np.zeros((100,100,3),np.uint8),'',{4:'14',9:'Ma San Pham',12:'Bosi'},
                           boxes=torch.tensor([[0,0,10,10,.9,4],[20,0,50,10,.8,9],[0,30,40,40,.9,12]],dtype=torch.float32))
        self.assertEqual({r['kind'] for r in extract_regions(prediction,include_size_classes=True)},{'size','code'})
        self.assertEqual([r['kind'] for r in extract_regions(prediction)],['code'])

    def test_highest_size_confidence_wins_per_region(self):
        polygon=self.region()['polygon'].tolist()
        observations=[{'text':'14','confidence':.95,'source':'26','polygon':polygon},
                      {'text':'4','confidence':.8,'source':'digits','polygon':polygon},
                      {'text':'14','confidence':.9,'source':'11','polygon':polygon},
                      {'text':'17','confidence':.85,'source':'11','polygon':(self.region()['polygon']+100).tolist()}]
        chosen=select_sizes(observations)
        self.assertEqual([c['text'] for c in chosen],['14','17'])
        self.assertEqual(chosen[0]['source'],'26')

    def test_partial_wrench_duplicates_but_not_distinct_tools(self):
        tree=ast.parse(Path('server.py').read_text(encoding='utf-8'))
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='remove_duplicates')
        ns={'torch':torch,'LABELS':dict.fromkeys(range(39,45)),'HEAD_LABELS':dict.fromkeys(range(45,50))}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'server.py','exec'),ns)
        prediction=result([[51,66,251,606,.636,43],[34,147,237,649,.373,43],
                           [154,76,249,178,.95,46],[43,588,108,652,.97,48]])
        filtered=ns['remove_duplicates'](prediction)
        self.assertEqual(sum(int(b.cls)==43 for b in filtered.boxes),1)
        # Two overlapping wrenches have four distinct end locations.
        prediction=result([[0,0,100,100,.9,43],[10,0,110,100,.8,43],
                           [0,0,8,8,.95,46],[90,90,98,98,.95,48],
                           [12,0,20,8,.95,46],[102,90,110,98,.95,48]])
        filtered=ns['remove_duplicates'](prediction)
        self.assertEqual(sum(int(b.cls)==43 for b in filtered.boxes),2)

    def test_obb_crop_and_inverse_rotations(self):
        polygon=cv2.boxPoints(((60,60),(60,20),35))
        crop,matrix=crop_region(np.zeros((120,120,3),np.uint8),polygon)
        self.assertAlmostEqual(max(crop.shape[:2])/min(crop.shape[:2]),3,delta=.1)
        for angle in (0,90,180,270,17):
            rotated,rotation=rotate_bound(crop,angle)
            point=np.array([[[60,60]]],np.float32)
            transform=rotation@matrix
            back=cv2.perspectiveTransform(cv2.perspectiveTransform(point,transform),np.linalg.inv(transform))
            np.testing.assert_allclose(back,point,atol=.001)

    def test_skew_from_actual_opencv_lines(self):
        pixels=np.full((120,300,3),255,np.uint8)
        for y in (20,45,70):
            cv2.line(pixels,(10,y),(260,y+25),(0,0,0),2)
        angle=estimate_skew(pixels)
        self.assertTrue(2<angle<15,angle)

    def test_multiple_tools_and_ambiguous_ownership(self):
        polygon=self.region()['polygon']
        a=np.array([[0,0],[100,0],[100,40],[0,40]],np.float32)
        b=a+np.array([0,50],np.float32)
        self.assertEqual(assign_owner(polygon,{1:a,2:b}),1)
        self.assertIsNone(assign_owner(polygon,{1:a,2:a.copy()}))
        self.assertIsNone(assign_owner(polygon+200,{1:a}))

    def test_overlap_suppression_preserves_repeated_digits(self):
        prediction=result([[0,0,8,15,.9,3],[1,0,8,15,.6,9],[10,0,18,15,.8,3]],{3:'1',9:'7'})
        decoded=decode_characters(prediction,np.eye(3))
        self.assertEqual(decoded['text'],'11')
        self.assertEqual(len(decoded['characters']),2)

    def test_decimal_symbols_and_actual_class_names(self):
        prediction=result([[0,0,8,16,.9,12],[9,0,17,16,.9,12],[18,13,21,16,.8,34],[22,0,30,16,.9,56]],
                          {12:'1',34:'.',56:'5'})
        self.assertEqual(decode_characters(prediction,np.eye(3))['text'],'11.5')
        self.assertEqual(sizes('1/2 inch'),{12.7})
        self.assertEqual(sizes('7x8'),{7.,8.})
        self.assertEqual(sizes('1 1/2'),{1.5})

    def test_highest_confidence_does_not_resolve_six_nine(self):
        model=Model([result([[0,0,8,15,.99,7]]),result([[0,0,8,15,.7,11]])])
        reading=CharacterReader(model,'cpu').read(Image.new('RGB',(100,40)),self.region(),expected=['6','9'])
        self.assertEqual(reading['selected'],'')
        self.assertEqual({c['text'] for c in reading['candidates']},{'6','9'})
        self.assertFalse(reading['orientation_resolved'])
        self.assertTrue(reading['crop_original'].startswith('data:image/png'))

    def test_database_can_resolve_observed_orientation(self):
        model=Model([result([[0,0,8,15,.99,7]]),result([[0,0,8,15,.7,11]])])
        reading=CharacterReader(model,'cpu').read(Image.new('RGB',(100,40)),self.region(),expected=['9'])
        self.assertEqual(reading['selected'],'9')
        self.assertEqual(reading['selection_reason'],'database')
        self.assertEqual(reading['candidates'][1]['angle'],180)

    def test_six_without_database_evidence_is_not_forced(self):
        model=Model([result([[0,0,8,15,.99,7]]),result([])])
        reading=CharacterReader(model,'cpu').read(Image.new('RGB',(100,40)),self.region())
        self.assertEqual(reading['selected'],'')
        self.assertEqual(reading['candidates'][0]['text'],'6')

    def test_filters_only_after_weak_original_and_all_directions_available(self):
        good=result([[0,0,8,15,.9,4]],{4:'2'})
        model=Model([good,good])
        reading=CharacterReader(model,'cpu').read(Image.new('RGB',(100,40)),self.region())
        self.assertEqual(model.calls,2)
        self.assertTrue(all(c['variant']=='original' for c in reading['candidates']))
        weak=result([[0,0,8,15,.2,7]])
        model=Model([weak]*30)
        reading=CharacterReader(model,'cpu').read(Image.new('RGB',(100,40)),self.region())
        self.assertEqual(reading['selected'],'')
        self.assertEqual({c['angle'] for c in reading['candidates']},{0,90,180,270})

    def test_model_letters_are_preserved(self):
        prediction=result([[0,0,8,15,.9,18],[10,0,18,15,.8,24]],{18:'M',24:'W'})
        self.assertEqual(decode_characters(prediction,np.eye(3))['text'],'MW')


if __name__=='__main__':
    unittest.main()
