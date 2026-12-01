"""Verify command routing with a fake interpreter; this is not a board test."""
from pathlib import Path
import os,subprocess,tempfile,unittest,shlex
ROOT=Path(__file__).resolve().parents[1]


class PiLauncherTests(unittest.TestCase):
    def test_missing_model_is_reported(self):
        r=subprocess.run(['bash',str(ROOT/'start_pi.sh'),'/missing/pose.dxnn'],capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertIn('포즈 모델이 없습니다',r.stderr)

    def test_routes_to_dxnn_and_handles_gui(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);model=d/'pose.dxnn';model.write_bytes(b'mock')
            log=d/'args.txt';py=d/'python'
            py.write_text('#!/bin/sh\nif [ "$1" = "-c" ]; then exit 0; fi\nprintf "%s\\n" "$@" > '+shlex.quote(str(log))+'\n')
            py.chmod(0o755)
            env=dict(os.environ,GESTURECAM_PI_PYTHON=str(py),GESTURECAM_DX_APP_PY=str(d),DISPLAY='',WAYLAND_DISPLAY='')
            for show in (False,True):
                env['DISPLAY']=':77' if show else ''
                r=subprocess.run(['bash',str(ROOT/'start_pi.sh'),str(model),'2','--duration','5'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)
                args=log.read_text().splitlines()
                self.assertEqual(args[args.index('--dxnn')+1],str(model))
                self.assertEqual(args[args.index('--src')+1],'2')
                self.assertEqual(args[args.index('--dx-app-py')+1],str(d))
                self.assertEqual('--show' in args,show)
                self.assertEqual(args[-2:],['--duration','5'])


if __name__=='__main__':unittest.main(verbosity=2)
