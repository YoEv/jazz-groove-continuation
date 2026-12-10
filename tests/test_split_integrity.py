import unittest
from training.audit_split_integrity import cross_split_hash_collisions


class SourceIdentityTests(unittest.TestCase):
    def test_different_filenames_do_not_hide_cross_partition_duplicate_audio(self):
        rows=[dict(path='a.flac',split='train',sha256='same'),
              dict(path='b.flac',split='validation',sha256='same')]
        self.assertEqual(cross_split_hash_collisions(rows),[rows])
        rows[1]['split']='train'
        self.assertEqual(cross_split_hash_collisions(rows),[])
