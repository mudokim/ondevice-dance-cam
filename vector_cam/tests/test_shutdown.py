"""Exercise headless recording finalisation with mocked capture and pose I/O."""
from pathlib import Path
import tempfile,types,unittest
from unittest.mock import patch,Mock
import numpy as np
import gesture_cam


class ShutdownTests(unittest.TestCase):
    def test_ctrl_c_saves_headless_recording_and_releases_capture(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'result.mp4'
            cap=Mock();cap.isOpened.return_value=True;cap.get.return_value=30
            cap.read.side_effect=[(True,np.zeros((480,640,3),np.uint8)),KeyboardInterrupt()]
            wr=Mock();wr.isOpened.return_value=True
            cv=types.SimpleNamespace(VideoCapture=lambda _:cap,VideoWriter=lambda *a:wr,VideoWriter_fourcc=lambda *a:0,
                CAP_PROP_FRAME_WIDTH=1,CAP_PROP_FRAME_HEIGHT=2,CAP_PROP_FPS=3,CAP_PROP_BUFFERSIZE=4,CAP_PROP_FOURCC=5)
            camera=Mock();camera.z=1.35
            camera.render.side_effect=lambda f,t,c:(f,(0,0,640,480))
            def finish(tmp,path,*a):path.write_bytes(b'mocked recording')
            with patch.dict('sys.modules',{'cv2':cv}),patch('sys.argv',['gesture_cam.py','--src','0','--sync','--out',str(out)]),patch.object(gesture_cam,'UltralyticsPose',return_value=lambda f:(None,None)),patch.object(gesture_cam,'Camera',return_value=camera),patch.object(gesture_cam,'finish_video',side_effect=finish) as save:
                gesture_cam.main()
            self.assertTrue(out.exists());save.assert_called_once();cap.release.assert_called_once();wr.release.assert_called_once()
            self.assertTrue(out.with_name('result_report.json').exists())
            self.assertTrue(out.with_name('result_poses.npz').exists())


if __name__=='__main__':unittest.main(verbosity=2)
