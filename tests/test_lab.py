import unittest
import tempfile
from pathlib import Path
import json
import numpy as np
from bright_lab.data import read_counts, summarize_bands, TRAIN_EVENTS, VALID_EVENTS
from bright_lab.train import proportions, synthetic, train

class TestLab(unittest.TestCase):
    def test_events_are_disjoint(self):
        self.assertFalse(TRAIN_EVENTS & VALID_EVENTS)

    def test_bands(self):
        x = np.ma.array([[[1,2],[3,999]]],mask=[[[0,0],[0,1]]])
        f = summarize_bands(x)
        self.assertEqual(len(f),5)
        self.assertAlmostEqual(f[0],2)

    def test_counts(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"label.json"
            p.write_text(json.dumps({"images":[{"id":20}],"categories":[
                {"id":1,"name":"intact"},{"id":2,"name":"damaged"},{"id":3,"name":"destroyed"}],
                "annotations":[{"image_id":20,"category_id":1},{"image_id":20,"category_id":3}]}))
            self.assertEqual(read_counts(p).tolist(),[1,0,1])

    def test_output(self):
        p = proportions(np.array([[-1.,-2.,-3.],[2.,1.,0.]]))
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertTrue(np.all(p>=0))

    def test_learning(self):
        x,y,v,w = synthetic(42)
        result = train(x,y,v,w,50,42)
        self.assertLess(result["final_validation"]["mean_absolute_error"],
                        result["mean_baseline"]["mean_absolute_error"])

if __name__ == "__main__":
    unittest.main()
