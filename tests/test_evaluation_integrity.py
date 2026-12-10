import unittest
from training.evaluation_integrity import verify_scores

class EvaluationIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.expected=[dict(partition='validation',song_id=1,window_id='v1'),dict(partition='validation',song_id=1,window_id='v2'),dict(partition='validation',song_id=2,window_id='v3'),dict(partition='test',song_id=3,window_id='t1')]
        self.rows=[dict(r,original_nll=2.,step4000_nll=value) for r,value in zip(self.expected,[1.,1.,4.,1.])]

    def test_each_composition_has_equal_weight_and_test_stays_separate(self):
        report=verify_scores(self.rows,self.expected,['original','step4000'])
        validation=report['partitions']['validation']
        self.assertEqual(validation['composition_macro_nll']['step4000'],2.5)
        self.assertEqual(validation['regressed_against_original']['step4000'],['2'])
        self.assertEqual(report['partitions']['test']['composition_macro_nll']['step4000'],1.)

    def test_nan_and_missing_scores_fail_instead_of_succeeding(self):
        for value in [float('nan'),float('inf'),None,-1.]:
            rows=[dict(r) for r in self.rows];rows[0]['step4000_nll']=value
            with self.assertRaises(ValueError):verify_scores(rows,self.expected,['original','step4000'])

    def test_duplicate_window_cannot_hide_missing_pair(self):
        rows=[self.rows[0],self.rows[0],*self.rows[2:]]
        with self.assertRaises(ValueError):verify_scores(rows,self.expected,['original','step4000'])
