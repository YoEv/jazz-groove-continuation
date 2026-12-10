import unittest
import json
from pathlib import Path
import numpy as np
from literature_labels import moments,labels_from_onsets,seed_template,cwt_seed_profile,pippet_trace
from training.full_corpus import starts


class LiteratureLabelTests(unittest.TestCase):
    def test_empty_interval_history_has_no_attributed_confidence(self):
        labels=labels_from_onsets([5.1])
        np.testing.assert_array_equal(labels['desain_raw'],0)
        np.testing.assert_array_equal(labels['attribution_weight'],0)
        np.testing.assert_array_equal(labels['attribution_residual'],1)

    def test_actual_dense_window_is_stable_and_converges_without_clamping(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/pippet-dense-regression.json').read_text())
        times=np.asarray(fixture['onsets']);seed=times[times<5]
        period=cwt_seed_profile(seed)['seed_period']
        arguments=(times,*seed_template(seed,period),period)
        coarse=pippet_trace(*arguments,200)
        corrected=pippet_trace(*arguments,1000)
        finer=pippet_trace(*arguments,2000)
        self.assertGreater(coarse[3],30)
        self.assertEqual(corrected[3],0);self.assertEqual(finer[3],0)
        self.assertLess(np.max(np.abs(corrected[0]-finer[0])),.002)
        full=labels_from_onsets(times)
        truncated=labels_from_onsets(times[times<8])
        np.testing.assert_array_equal(full['dynamic_probability'][:150],truncated['dynamic_probability'][:150])

    def test_stride_includes_first_last_without_overrun(self):
        self.assertEqual(starts(17.2),[0.,1.,2.])
        self.assertEqual(starts(15),[0.]);self.assertEqual(starts(14.999),[])

    def test_single_peak_matches_gaussian_bayes_by_hand(self):
        rate,mean,second=moments(0.,1.,np.array([2.]),np.array([1.]),np.array([1.]),0.)
        self.assertAlmostEqual(rate,np.exp(-1)/np.sqrt(4*np.pi))
        self.assertAlmostEqual(mean,1.)
        self.assertAlmostEqual(second-mean*mean,.5)

    def test_future_events_and_boundary_onset_do_not_change_prior(self):
        seed=np.arange(0,5,.5)
        first=labels_from_onsets(np.r_[seed,5.,6.,8.])
        other=labels_from_onsets(np.r_[seed,5.3,6.,9.])
        self.assertEqual(first['dynamic_probability'][0],other['dynamic_probability'][0])
        # Same history through 6 s: events after 8 s cannot affect earlier prior.
        changed=labels_from_onsets(np.r_[seed,5.,6.,10.])
        np.testing.assert_array_equal(first['dynamic_probability'][:151],changed['dynamic_probability'][:151])
        np.testing.assert_array_equal(first['attribution_weight'][:151],changed['attribution_weight'][:151])
        np.testing.assert_array_equal(first['cwt_weighted_presence'],changed['cwt_weighted_presence'])
        self.assertFalse(np.array_equal(first['dynamic_probability'][16:50],other['dynamic_probability'][16:50]))

    def test_interval_attribution_normalization_and_past_only(self):
        data=labels_from_onsets(np.arange(0,15,.5))
        valid=data['desain_raw']>0
        np.testing.assert_allclose(data['attribution_weight'][valid].sum(1)+data['attribution_residual'][valid],1,atol=1e-6)
        for frame in range(500):
            indices=data['attribution_right'][frame];indices=indices[indices>=0]
            self.assertTrue(np.all(data['onsets'][indices]<5+frame*.02))
        self.assertLess(abs(float(data['seed_period'])-.5),.04)
        self.assertTrue(np.all((data['dynamic_probability']>0)&(data['dynamic_probability']<1)))

    def test_cwt_and_template_refuse_target_events(self):
        with self.assertRaises(ValueError):cwt_seed_profile(np.array([0,5.]))
        with self.assertRaises(ValueError):seed_template(np.array([0,5.]),.5)

    def test_exact_twenty_ms_boundary_belongs_to_following_bin(self):
        seed=np.arange(0,5,.5)
        result=labels_from_onsets(np.r_[seed,5.02])
        self.assertEqual(result['event_observed'][0],0)
        self.assertEqual(result['event_observed'][1],1)
        later=labels_from_onsets(np.r_[seed,5.03])
        self.assertEqual(result['dynamic_probability'][1],later['dynamic_probability'][1])


if __name__=='__main__':unittest.main()
