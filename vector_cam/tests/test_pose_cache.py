import tempfile
from pathlib import Path
import unittest
import numpy as np
from gesturecam.pose import CachedPose


class PoseCacheTests(unittest.TestCase):
    def test_actual_cache_scales_and_rejects_missing_or_stale_frames(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'poses.npz'
            k=np.full((3,17,2),[100,60],np.float32);k[2]=np.nan
            np.savez_compressed(p,t=np.array([0,.1,.2]),kpts=k,conf=np.ones((3,17)),width=320,height=240)
            pose=CachedPose(p)
            points,conf=pose.at(.1,640,480)
            self.assertTrue(np.allclose(points,[200,120]));self.assertEqual(conf.shape,(17,))
            self.assertEqual(pose.at(.2,640,480),(None,None))
            self.assertEqual(pose.at(.6,640,480),(None,None))
