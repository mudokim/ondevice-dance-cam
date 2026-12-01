#!/usr/bin/env python3
"""USB/file -> pose -> temporal gestures -> full-frame virtual camera.

Examples:
  python gesture_cam.py --list-cameras
  python gesture_cam.py --src 0 --show --out recordings/camera.mp4
  python gesture_cam.py --src img_1085.mp4 --out recordings/1085.mp4
  python gesture_cam.py --src img_1086.mp4 --out recordings/1086.mp4
  python gesture_cam.py --src 0 --dxnn models/yolov8-n-pose_640x640.dxnn --show
"""
import argparse
from collections import Counter, deque
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from gesturecam.actions import ActionController
from gesturecam.audio import AudioRecorder,add_audio,camera_mic
from gesturecam.vector import VectorController
from gesturecam.camera import Camera      # every output pixel comes from the camera frame
from gesturecam.pipeline import LatestCapture,AsyncPipeline,LazyCapture,AsyncWriter,Display,to_portrait
from gesturecam.pose import UltralyticsPose,DxPose,CachedPose
ROOT=Path(__file__).resolve().parent


def list_cameras():
    devices=sorted(Path('/sys/class/video4linux').glob('video*'))
    if not devices:
        print('No Linux video nodes found. Check the USB connection.');return
    for d in devices:
        try:name=(d/'name').read_text().strip()
        except OSError:name='Camera'
        print(f'--src {d.name[5:]}    /dev/{d.name}    {name}')
    print('Some cameras expose an extra metadata node; use the node that displays video.')


def auto_camera(exclude=None):
    choices=[]
    for node in Path('/sys/class/video4linux').glob('video*'):
        try:
            name=(node/'name').read_text().strip().upper()
            index=int(node.name[5:])
        except (OSError,ValueError):continue
        if exclude is not None and str(index)==str(exclude):continue
        if not (node/'device').exists() or not _is_capture_node(index):continue
        priority=0 if 'ABKO' in name or 'APC930' in name else (1 if 'USB' in name else 2)
        choices.append((priority,index))
    return str(min(choices)[1]) if choices else '0'


def _is_capture_node(index):
    # UVC cameras expose a second (metadata) node; only the first one per device gives video.
    try:
        dev=os.path.realpath(f'/sys/class/video4linux/video{index}/device')
        nodes=sorted(int(n.name[5:]) for n in Path('/sys/class/video4linux').glob('video*')
                     if os.path.realpath(str(n/'device'))==dev)
        return index==nodes[0]
    except (OSError,ValueError,IndexError):return True


# camera capture size per mode (each measured at 30 fps on the board's USB camera)
CAPTURE_SIZE={'off':(1280,720),'crop':(1600,1200),'cw':(1920,1080),'ccw':(1920,1080)}


def portrait_size(max_size):
    h=min(1280,max_size)//2*2
    return (round(h*9/16/2)*2,h)


def open_camera(cv2,src,args,mode='off'):
    cw,ch=CAPTURE_SIZE[mode]
    cw,ch=args.cam_width or cw,args.cam_height or ch
    v4l2=getattr(cv2,'CAP_V4L2',None)
    cap=cv2.VideoCapture(src,v4l2) if v4l2 is not None and os.name=='posix' else cv2.VideoCapture(src)
    # Format before size. No BUFFERSIZE=1: with a single driver buffer this camera halves
    # its rate (30 -> 15 fps); the capture thread already keeps only the newest frame.
    cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*args.camera_format))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,cw);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,ch)
    cap.set(cv2.CAP_PROP_FPS,args.fps)
    return cap


def default_depth(pose):
    """A second frame in flight holds each result until the next camera frame arrives (+25 ms live).
    A fast model keeps 30 fps with one; yolov8n 640 needs two (26.5 fps with one)."""
    try:
        ie=pose.ie
        fast=bool(ie.is_ppu()) or int(ie.get_input_tensors_info()[0]['shape'][1])<640
    except (AttributeError,KeyError,IndexError,TypeError,ValueError):return 2
    return 1 if fast else 2


def finish_video(temporary,out,source,is_camera,start,duration):
    if shutil.which('ffmpeg'):
        cmd=['ffmpeg','-v','error','-y','-i',str(temporary)]
        if not is_camera:
            cmd+=['-ss',str(start),'-i',source,'-map','0:v:0','-map','1:a:0?']
        cmd+=['-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p']
        if not is_camera:cmd+=['-c:a','aac','-shortest']
        cmd+=['-movflags','+faststart',str(out)]
        subprocess.run(cmd,check=True);temporary.unlink()
    else:
        os.replace(temporary,out)
        print('Saved MP4V video. Install ffmpeg for H.264 output and source audio.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sync',action='store_true',help='diagnostic sequential mode; default is bounded async')
    ap.add_argument('--camera-format',default='MJPG',choices=['MJPG','YUYV'])
    ap.add_argument('--src',default='auto',help='auto (prefer ABKO), camera index, /dev/videoN, or video path')
    ap.add_argument('--depth',type=int,default=None,help='frames on the NPU at once (DEEPX run_async). Default: 1 for a fast model (PPU or input below 640), else 2')
    ap.add_argument('--monitor',action='store_true',help='with --src2: show both cameras side by side (active one marked) and also save that view as <out>_monitor.mp4')
    ap.add_argument('--src2',default=None,help="second camera (index or 'auto'): pose stays on --src, arms crossed in an X switch the output between the two cameras")
    ap.add_argument('--out',default=datetime.now().strftime('recordings/gesture_%Y%m%d_%H%M%S.mp4'))
    ap.add_argument('--mode',choices=['vector','actions'],default='vector',
                    help='vector: camera follows the distance from the standing pose; actions: one named motion at a time')
    ap.add_argument('--x-detector',choices=['rule','model'],default=None,
                    help='how the X is recognised: geometry rule, or the trained CNN (models/xswitch.dxnn)')
    ap.add_argument('--audio',default='off',help='off, auto (microphone of the first camera) or an ALSA device; camera input only')
    ap.add_argument('--audio-delay',type=float,default=.05,help='seconds; raise if the sound comes late in the saved video, lower if early')
    ap.add_argument('--config',default=str(ROOT/'presets/actions.json'))
    ap.add_argument('--weights',default=str(ROOT/'weights/yolov8n-pose.pt'))
    ap.add_argument('--dxnn',default=None,help='DEEPX YOLOv8n-Pose .dxnn; use the existing dx_app runtime')
    ap.add_argument('--dx-app-py',default=None,help='dx_app/src/python_example path for DEEPX postprocessing')
    ap.add_argument('--device',default=None,help='Ultralytics device, e.g. cpu or 0')
    ap.add_argument('--keypoints',help='replay a previously exported *_poses.npz')
    ap.add_argument('--fps',type=float,default=30)
    ap.add_argument('--max-size',type=int,default=960,help='maximum output dimension; keep CPU crop work bounded')
    ap.add_argument('--cam-width',type=int,default=None,help='camera capture width (default depends on --portrait)')
    ap.add_argument('--cam-height',type=int,default=None)
    ap.add_argument('--portrait',choices=['off','crop','cw','ccw'],default='off',
                    help='9:16 output from camera 1: crop = centre strip, cw/ccw = camera mounted on its side. Pose runs on the upright frame')
    ap.add_argument('--portrait2',choices=['crop','cw','ccw'],default=None,help='how camera 2 becomes 9:16 when --portrait is on (default crop)')
    ap.add_argument('--start',type=float,default=0,help='file start time, seconds')
    ap.add_argument('--duration',type=float,default=None)
    ap.add_argument('--show',action='store_true')
    ap.add_argument('--mirror',action='store_true',help='mirror input before pose detection and rendering')
    ap.add_argument('--hud',action='store_true',help='put gesture status on output')
    ap.add_argument('--compare',help='optional input + viewport / output video (no audio)')
    ap.add_argument('--list-cameras',action='store_true')
    args=ap.parse_args()
    print(f'GestureCam | mode {args.mode} | X = camera switch',flush=True)
    if args.list_cameras:list_cameras();return
    if args.fps<=0 or args.max_size<64 or args.start<0 or (args.duration is not None and args.duration<=0):
        ap.error('FPS, max-size and duration must be positive; start must be nonnegative')
    try:import cv2
    except ImportError:
        raise SystemExit('OpenCV is missing. Run: python -m pip install -r requirements.txt')
    if args.src=='auto':
        args.src=auto_camera()
        print('Selected camera index:',args.src,flush=True)
    camera_source=args.src.isdigit() or args.src.startswith('/dev/video')
    if args.start and camera_source:ap.error('--start applies to video files')
    src=int(args.src) if args.src.isdigit() else args.src
    if not camera_source and not Path(args.src).is_file():ap.error('Video not found: '+args.src)
    if Path(args.out).resolve()==Path(args.src).resolve():ap.error('Output must differ from input')
    def shaper(mode):
        if args.portrait=='off':return None
        size=portrait_size(args.max_size)
        return lambda frame:to_portrait(frame,mode,size)
    shape_a=shaper(args.portrait)
    cap=open_camera(cv2,src,args,args.portrait) if camera_source else cv2.VideoCapture(src)
    if not cap.isOpened():raise SystemExit('Cannot open camera/video. Close Cheese and check --src (use --list-cameras).')
    if not camera_source:cap.set(cv2.CAP_PROP_POS_MSEC,args.start*1000)
    cam_b=None
    if args.src2:
        src2=auto_camera(exclude=args.src) if args.src2=='auto' else args.src2
        mode_b='off' if args.portrait=='off' else (args.portrait2 or 'crop')
        cap_b=open_camera(cv2,int(src2) if str(src2).isdigit() else src2,args,mode_b)
        if not cap_b.isOpened():raise SystemExit('Cannot open second camera: '+str(src2))
        cam_b=LazyCapture(cap_b,shaper(mode_b))
        cam_b.want=bool(args.monitor)       # the monitor view needs every B frame
        print(f'Second camera {src2}: arms crossed in an X switch the output between camera A ({args.src}) and B ({src2})',flush=True)
    fps_src=cap.get(cv2.CAP_PROP_FPS) or 30
    if camera_source:
        print(f'Capture {args.camera_format} {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {args.fps:g}; reported FPS {fps_src:g}',flush=True)
    if shape_a:print(f'Portrait {args.portrait}: output {portrait_size(args.max_size)[0]}x{portrait_size(args.max_size)[1]}',flush=True)
    if args.dxnn:
        if not Path(args.dxnn).is_file():
            cap.release();ap.error('DEEPX pose model not found: '+args.dxnn)
        print('Loading DEEPX NPU pose model: '+args.dxnn,flush=True)
    else:
        print('Loading pose runtime. First PC launch may download YOLOv8n-Pose weights.',flush=True)
    try:
        if args.keypoints:
            pose=CachedPose(args.keypoints)
            cached_mirror=bool(pose.data['mirrored']) if 'mirrored' in pose.data.files else False
            if cached_mirror!=args.mirror:
                cap.release();ap.error('Use the same --mirror setting as the cached pose extraction')
        elif args.dxnn:pose=DxPose(args.dxnn,**({'dx_app_py':args.dx_app_py} if args.dx_app_py else {}))
        else:pose=UltralyticsPose(args.weights,device=args.device)
    except ImportError as exc:
        cap.release()
        raise SystemExit('Pose runtime is missing: '+str(exc)+'. Install requirements.txt; DEEPX mode needs its own dx_engine/dx_app environment.')
    outpath=Path(args.out);outpath.parent.mkdir(parents=True,exist_ok=True)
    temporary=outpath.with_name(outpath.stem+'.noaudio.mp4')
    writer=compare=None;ctrl=cam=None
    logs=[];ks=[];cs=[];ts=[];counts=Counter()
    processed=0;read_count=0;next_t=0.;written=0;t0=None;audio=None
    if args.audio!='off' and camera_source:
        index=int(str(src).replace('/dev/video',''))
        device=camera_mic(index) if args.audio=='auto' else args.audio
        if device is None or not shutil.which('arecord') or not shutil.which('ffmpeg'):
            print('No microphone (or arecord / ffmpeg missing): recording without sound',flush=True)
        else:
            audio=AudioRecorder(device,str(outpath.with_suffix('.wav')));audio.start()
            print(f'Recording sound from {device}',flush=True)
    elapsed_start=time.perf_counter();last_print=elapsed_start
    shown=deque();fps_now=0.;active='A';switches=0;switch_stamp=None;manual_switch=False
    if args.monitor and cam_b is None:ap.error('--monitor needs --src2')
    screen=Display('Gesture Camera') if args.show else None
    monitor=None;monitor_tmp=outpath.with_name(outpath.stem+'_monitor.noaudio.mp4');monitor_out=outpath.with_name(outpath.stem+'_monitor.mp4')
    live=LatestCapture(cap,shape_a) if camera_source and not args.sync else None
    def packets():
        nonlocal t0,read_count,next_t
        while True:
            if live is not None:ok,frame,stamp=live.read()
            else:
                ok,frame=cap.read();stamp=time.perf_counter()
            if not ok:break
            if shape_a and live is None:frame=shape_a(frame)      # live frames are shaped in the capture thread
            now=stamp
            if camera_source:
                if t0 is None:t0=now
                t=now-t0;source_t=t
            else:
                # POS_MSEC follows the actual media timeline when available.
                reported=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                source_t=reported if reported>0 else args.start+read_count/fps_src
                t=max(0.,source_t-args.start)
            read_count+=1
            if args.duration is not None and t>=args.duration:break
            if not camera_source and t+1e-6<next_t:continue
            next_t=t+1/args.fps*.95
            h,w=frame.shape[:2];scale=min(1.,args.max_size/max(w,h))
            size=(max(2,round(w*scale/2)*2),max(2,round(h*scale/2)*2))
            if (w,h)!=size:frame=cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
            if args.mirror:frame=cv2.flip(frame,1)
            yield frame,t,source_t,stamp
    def sequential():
        for packet in packets():
            frame,t,source_t,stamp=packet
            a=time.perf_counter();h,w=frame.shape[:2]
            result=pose.at(source_t,w,h) if args.keypoints else pose(frame)
            yield packet,result,(time.perf_counter()-a)*1000
    pipeline=None if args.sync else AsyncPipeline(packets(),pose,cached=bool(args.keypoints))
    if pipeline is not None:
        pipeline.depth=max(1,args.depth or default_depth(pose))
        if pipeline.native:print(f'NPU frames in flight: {pipeline.depth}',flush=True)
    stream=sequential() if args.sync else pipeline
    try:
        for (frame,t,source_t,stamp),(k,c),inference_ms in stream:
            h,w=frame.shape[:2];now=time.perf_counter()
            if ctrl is None:
                ctrl_cfg=json.loads(Path(args.config).read_text(encoding='utf-8'))
                if args.x_detector:ctrl_cfg['x_detector']=args.x_detector
                ctrl=(VectorController if args.mode=='vector' else ActionController)(w,h,ctrl_cfg)
                if ctrl.xmodel is not None:print(f'X detector: trained model on {ctrl.xmodel.backend}',flush=True)
                cam=Camera(w,h,ctrl.cfg)
                if cam_b is not None:ctrl.virtual_shots=False
                writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(w,h))
                if not writer.isOpened():raise RuntimeError('Cannot create output video: '+str(temporary))
                writer=AsyncWriter(writer)
                if args.compare:
                    Path(args.compare).parent.mkdir(parents=True,exist_ok=True)
                    compare=cv2.VideoWriter(args.compare,cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(w*2,h))
                    if not compare.isOpened():raise RuntimeError('Cannot create comparison video')
                    compare=AsyncWriter(compare)
            command=ctrl.update(t,k,c)
            if cam_b is not None and ('SWITCH' in command.events or manual_switch):
                manual_switch=False
                active='B' if active=='A' else 'A';switches+=1
                cam_b.want=active=='B' or bool(args.monitor);switch_stamp=time.perf_counter()
            def render_a():return cam.render(frame,t,command)
            output=None
            if active=='B':
                fb=cam_b.frame(newer_than=switch_stamp)
                switch_stamp=None
                if fb is not None:
                    if fb.shape[1]!=w or fb.shape[0]!=h:fb=cv2.resize(fb,(w,h),interpolation=cv2.INTER_AREA)
                    output=cv2.flip(fb,1) if args.mirror else fb.copy()
                    box=(0,0,w,h)
            if output is None:output,box=render_a()
            zoom_now=cam.z
            done=time.perf_counter();shown.append(done)
            while shown and shown[0]<done-1.0:shown.popleft()
            fps_now=(len(shown)-1)/(shown[-1]-shown[0]) if len(shown)>1 else 0.
            if args.hud:
                cv2.rectangle(output,(0,0),(w,min(68,h)),(20,20,20),-1)
                shown_label=command.label
                label=(f'CAM {active} | ' if cam_b is not None else '')+shown_label
                cv2.putText(output,label,(12,27),cv2.FONT_HERSHEY_SIMPLEX,.6,(70,255,120),2)
                cv2.putText(output,f'FPS {fps_now:4.1f}',(w-170,30) if w>=700 else (w-150,58),cv2.FONT_HERSHEY_SIMPLEX,.8 if w>=700 else .7,(0,255,255),2)
                cv2.putText(output,f'{"SYNC" if args.sync else "ASYNC"} | pose {inference_ms:.1f}ms | lat {(done-stamp)*1000:.0f}ms | {zoom_now:.2f}x',
                            (12,53),cv2.FONT_HERSHEY_SIMPLEX,.37,(255,255,255),1)
            if args.hud and getattr(command,'channels',None):
                for row,(key,name) in enumerate((('x','SIDE'),('up','UP'),('zoom','ZOOM'),('tilt','TILT'),('sit','SIT'))):
                    y=84+row*22;v=command.channels[key];mid=130
                    cv2.putText(output,name,(12,y+5),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
                    cv2.line(output,(mid,y-7),(mid,y+7),(160,160,160),1)
                    if abs(v)>.02:cv2.rectangle(output,(mid,y-5),(mid+int(v*64),y+5),(70,255,120),-1)
            # One file frame per 1/fps of capture time (with some slack for jitter), so the
            # saved video neither stutters nor drifts away from the sound.
            behind=t*args.fps+1-written
            repeats=0 if behind<-.5 else 1 if behind<2. else int(round(behind))
            written+=repeats
            for _ in range(repeats):writer.write(output)
            view=None
            if args.monitor:
                # copies: the output frame may still be queued in the writer thread
                # each panel is built at its display size (two panels <= 1600 px wide)
                pw=min(w,800);ph=round(h*pw/w)//2*2
                a_src=output if active=='A' else render_a()[0]
                a_view=cv2.resize(a_src,(pw,ph),interpolation=cv2.INTER_AREA)
                fb=cam_b.frame()
                b_view=np.zeros_like(a_view) if fb is None else cv2.resize(fb,(pw,ph),interpolation=cv2.INTER_AREA)
                if fb is not None and args.mirror:b_view=cv2.flip(b_view,1)
                w0,h0=w,h;w,h=pw,ph
                for img,name,on in ((a_view,'CAM 1 (pose)',active=='A'),(b_view,'CAM 2',active=='B')):
                    cv2.rectangle(img,(0,h-44),(w,h),(20,20,20),-1)
                    cv2.putText(img,name+('  ON AIR' if on else ''),(12,h-14),cv2.FONT_HERSHEY_SIMPLEX,.75,(70,255,120) if on else (210,210,210),2)
                    cv2.putText(img,f'FPS {fps_now:4.1f}',(w-170,h-14),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,255,255),2)
                    if on:cv2.rectangle(img,(0,0),(w-1,h-1),(0,220,0),6)
                view=np.hstack([a_view,b_view]);w,h=w0,h0
                if monitor is None:
                    mw=cv2.VideoWriter(str(monitor_tmp),cv2.VideoWriter_fourcc(*'mp4v'),args.fps,(view.shape[1],view.shape[0]))
                    if not mw.isOpened():raise RuntimeError('Cannot create monitor video')
                    monitor=AsyncWriter(mw)
                for _ in range(repeats):monitor.write(view)
            if compare:
                left=frame.copy();x0,y0,x1,y1=map(round,box)
                cv2.rectangle(left,(x0,y0),(x1,y1),(0,255,255),2)
                combined=np.hstack([left,output])
                for _ in range(repeats):compare.write(combined)
            counts[command.label]+=1
            logs.append({'t':round(t,4),'source_t':round(source_t,4),'gesture':command.label,'mode':command.mode,
                'point_policy':ctrl.point_mode,'direction':command.direction,'motion':command.motion,'zoom_target':command.zoom,'zoom':round(zoom_now,4),'amount':round(command.amount,3),'channels':getattr(command,'channels',None),'signals':dict(ctrl.signals),
                'pan_x':round(command.pan_x,4),'pan_y':round(command.pan_y,4),'jump':round(command.jump,4),
                'roll_deg':round(command.roll_deg,3),'squat':round(command.squat,3),'shot':command.shot,
                'pose_worker_ms':round(inference_ms,3),'capture_to_render_ms':round((time.perf_counter()-stamp)*1000,3),
                'events':command.events,'crop_xyxy':[round(v,2) for v in box],'camera':active,'fps':round(fps_now,1)})
            ts.append(source_t);ks.append(k if k is not None else np.full((17,2),np.nan))
            cs.append(c if c is not None else np.zeros(17))
            processed+=1
            if now-last_print>3:
                print(f'{t:6.1f}s | FPS {fps_now:4.1f} | cam {active} | {processed} poses | {command.label}',flush=True);last_print=now
            if args.show:
                display=view if view is not None else (output if compare is None else combined)
                dh,dw=display.shape[:2]
                sc=min(1,900/dh,1600/dw)
                screen.show(display if sc>=1 else cv2.resize(display,(round(dw*sc),round(dh*sc))))
                key=screen.key()
                if key in (27,ord('q')):break
                if key==ord('r'):ctrl.reset();cam.reset();getattr(ctrl,'recalibrate',lambda:None)()
                if key==ord('c') and cam_b is not None:manual_switch=True   # backup for the demo: switch without the X pose
    except KeyboardInterrupt:
        print("Stopping capture and saving the recording...",flush=True)
    finally:
        if pipeline:pipeline.close()
        released=live.close() if live is not None else False
        if not released:cap.release()
        if cam_b is not None:cam_b.close()
        if writer:writer.release()
        if compare:compare.release()
        if monitor:monitor.release()
        if screen is not None:screen.close()
        if audio is not None:audio.stop()
    if not processed:raise SystemExit('No frames processed. Check the input and camera format.')
    processing_seconds=time.perf_counter()-elapsed_start
    finish_video(temporary,outpath,args.src,camera_source,args.start,args.duration)
    sound=None
    if audio is not None and t0 is not None:
        sound=add_audio(str(outpath),audio,t0,args.audio_delay)
        print('Sound:',sound,flush=True)
    if monitor:
        finish_video(monitor_tmp,monitor_out,args.src,camera_source,args.start,args.duration)
        print('Saved:',monitor_out)
    stem=outpath.with_suffix('')
    np.savez_compressed(str(stem)+'_poses.npz',t=np.array(ts),kpts=np.array(ks,np.float32),conf=np.array(cs,np.float32),width=w,height=h,mirrored=np.array(args.mirror))
    report={'frames_processed':processed,'output_fps':args.fps,'wall_seconds':round(time.perf_counter()-elapsed_start,2),
        'pose_backend':'cached' if args.keypoints else ('DEEPX NPU' if args.dxnn else 'Ultralytics'),
        'gesture_backend':'joint-vector rules, one action at a time (no trained gesture CNN)',
        'point_mode':ctrl.point_mode,'control_scheme':'standing_pose_vector' if args.mode=='vector' else 'one_action_at_a_time','version':6,
        'pipeline':'sync' if args.sync else 'async','processing_seconds':round(processing_seconds,3),
        'processed_fps':round(processed/max(.001,processing_seconds),3),
        'capture_frames_read':live.sequence if live else read_count,
        'capture_frames_skipped':live.dropped if live else 0,
        'camera_b':None if cam_b is None else {'switches':switches,'frames_grabbed':cam_b.grabbed,'frames_decoded':cam_b.decoded},
        'writer_dropped':writer.dropped if writer is not None else 0,'frames_written':written,'audio':sound,
        'timing_note':'capture_to_render excludes camera/driver buffering and display scanout; worker timing is not NPU core time','counts':dict(counts),'log':logs}
    Path(str(stem)+'_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('Saved:',outpath)


if __name__=='__main__':main()
