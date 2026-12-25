import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import context_pairs as pairs
import demo
from inspect_sign import read


def item(box, key='test'):
    return dict(frame_width=1000, frame_height=500, bbox_xyxy=box, observation_id=key,
                crop_id=key, source_id='source', time_sec=10, split='train',
                representative_observation_id=key)


class Geometry(unittest.TestCase):
    def view(self, box, neighbors=()):
        return pairs.geometry(item(box), [item(b) for b in neighbors])

    def test_rounding_and_truncation(self):
        r = self.view([402.8, 150.7, 503.4, 180.9])
        self.assertEqual(r['scale'], 2)
        self.assertEqual(r['view_xyxy'], [352, 100, 553, 230])
        self.assertEqual(r['target_xyxy'], [50, 50, 151, 80])

    def test_smaller_margin(self):
        r = self.view([400, 25, 500, 60])
        self.assertEqual(r['scale'], 1.5)
        self.assertEqual(r['view_xyxy'], [375, 0, 525, 85])

    def test_edge(self):
        r = self.view([400, 10, 500, 40])
        self.assertEqual(r['status'], 'edge')
        self.assertEqual(r['target_xyxy'], [0, 0, 100, 30])

    def test_corners(self):
        self.assertFalse(pairs.in_corner([200, 0, 800, 500], 1000, 500))
        for box in ([100,50,150,80], [870,50,920,80], [80,420,130,450], [870,420,920,450]):
            r = self.view(box)
            self.assertEqual(r['status'], 'corner')
            self.assertTrue(r['tight_corner'])
        r = self.view([100,65,150,95])
        self.assertEqual(r['status'], 'corner')
        self.assertFalse(r['tight_corner'])

    def test_neighbors(self):
        r = self.view([400,150,500,200], [[500,150,600,180], [510,150,610,190],
                                          [420,150,450,160]])
        self.assertEqual(r['added_neighbors'], 1)

    def test_source_and_time_separation(self):
        a = item([400,150,500,200])
        b = item([500,150,600,180], 'b')
        for key, value in [('source_id', 'elsewhere'), ('time_sec', 12)]:
            self.assertFalse(any(q['added_neighbors'] for q in pairs.plan([a, dict(b, **{key:value})])))

    def test_output_names(self):
        with self.assertRaises(ValueError):
            pairs.checked_name('../file')
        with self.assertRaises(ValueError):
            pairs.under(Path('export'), '../file')


class Images(unittest.TestCase):
    def setUp(self):
        space = tempfile.TemporaryDirectory()
        self.addCleanup(space.cleanup)
        self.tmp = Path(space.name)
        self.src, self.dst = self.tmp/'example', self.tmp/'pairs'
        demo.generate(self.src)
        self.rows = list(read(self.src))
        self.views = pairs.plan(self.rows)

    def test_export(self):
        result = pairs.render(self.src, self.rows, self.views, self.dst)
        self.assertEqual(len(result), 7)
        html = (self.dst/'index.html').read_text(encoding='utf-8')
        self.assertNotIn('__PAIR_DATA__', html)
        self.assertIn('tight/synth_', html)
        self.assertNotIn(str(self.tmp), html)
        hostile = dict(result[0], source_id='</script><script>bad()')
        self.assertNotIn(b'</script><script>bad()', pairs.viewer([hostile]))
        self.assertEqual([json.loads(s) for s in (self.dst/'pairs.jsonl').read_text().splitlines()], result)
        self.assertEqual(len(list((self.dst/'tight').iterdir())), 7)
        self.assertEqual(len(list((self.dst/'context').iterdir())), 1)
        for r in result:
            if r['context_file']:
                with Image.open(self.dst/r['tight_file']) as small, Image.open(self.dst/r['context_file']) as wide:
                    self.assertEqual(wide.crop(r['target_xyxy']).tobytes(), small.tobytes())
            else:
                self.assertEqual(r['scale'], 1)
                self.assertIsNone(r['context_sha256'])
        with self.assertRaises(ValueError):
            pairs.render(self.src, self.rows, self.views, self.dst)

    def test_incorrect_frame_fails_without_output(self):
        view = next(v for v in self.views if v['status'] == 'expanded')
        wrong = self.src/'frames/synth_src_quay.png'
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            pairs.render(self.src, self.rows, [view], self.dst, frame=wrong)
        self.assertFalse(self.dst.exists())

    def test_missing_manifest_entry(self):
        (self.tmp/'manifest.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'Missing frame'):
            pairs.render(self.src, self.rows, self.views, self.dst, export=self.tmp)
        self.assertFalse(self.dst.exists())
