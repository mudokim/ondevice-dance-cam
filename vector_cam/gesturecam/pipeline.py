"""Bounded async application pipeline. All results retain their source frame.

One capture thread overwrites a latest-frame slot for live cameras. One inference
worker runs a model once at a time. DEEPX inference overlaps CPU postprocessing,
controls/rendering of the previous frame. Files preserve all selected frames.
This uses the supported ie.run API on a worker, not a claimed vendor run_async API.
"""
from concurrent.futures import ThreadPoolExecutor
import threading
import time

def to_portrait(frame,mode,size):
    """9:16 frame of `size` (w, h) from a landscape camera.
    crop   : camera stays level, the centre 9:16 strip is used
    cw/ccw : camera mounted on its side, the frame is turned upright (keeps the full sensor width)
    Crop first, then resize, then rotate, so the costly steps run on few pixels."""
    import cv2
    h,w=frame.shape[:2];ow,oh=size
    if mode=='crop':
        cw=min(w,round(h*ow/oh));x0=(w-cw)//2;ch=min(h,round(cw*oh/ow));y0=(h-ch)//2
        return cv2.resize(frame[y0:y0+ch,x0:x0+cw],(ow,oh),interpolation=cv2.INTER_AREA)
    ch=min(h,round(w*ow/oh));y0=(h-ch)//2;cw=min(w,round(ch*oh/ow));x0=(w-cw)//2
    small=cv2.resize(frame[y0:y0+ch,x0:x0+cw],(oh,ow),interpolation=cv2.INTER_AREA)
    return cv2.rotate(small,cv2.ROTATE_90_CLOCKWISE if mode=='cw' else cv2.ROTATE_90_COUNTERCLOCKWISE)


class LatestCapture:
    def __init__(self,cap,transform=None):
        self.transform=transform
        self.cap=cap;self.condition=threading.Condition();self.stopped=False
        self.latest=None;self.sequence=0;self.consumed=0;self.dropped=0;self.error=None
        self.thread=threading.Thread(target=self._run,name='latest-capture',daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stopped:
                ok,frame=self.cap.read();stamp=time.perf_counter()
                if ok and self.transform:frame=self.transform(frame)
                with self.condition:
                    if not ok:self.stopped=True;self.condition.notify_all();return
                    self.sequence+=1;self.latest=(frame,stamp);self.condition.notify_all()
        except BaseException as exc:
            with self.condition:self.error=exc;self.stopped=True;self.condition.notify_all()

    def read(self):
        with self.condition:
            while self.sequence==self.consumed and not self.stopped:self.condition.wait(.1)
            if self.sequence==self.consumed:
                if self.error:raise self.error
                return False,None,None
            self.dropped+=max(0,self.sequence-self.consumed-1)
            self.consumed=self.sequence
            return True,*self.latest

    def close(self):
        self.stopped=True
        with self.condition:self.condition.notify_all()
        self.thread.join(timeout=2.)
        if self.thread.is_alive():
            self.cap.release();self.thread.join(timeout=2.)
            return True
        return False

class AsyncPipeline:
    def __init__(self,packets,pose,cached=False):
        self.source=iter(packets);self.pose=pose;self.cached=cached
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='pose')
        self.split=not cached and all(hasattr(pose,x) for x in ('prepare','finish','ie'))
        self.future=None;self.packet=None;self.ctx=None
        self.last_inference_ms=0.;self.source_error=None
        # Native DEEPX async when the runtime offers it (the board); worker thread otherwise.
        ie=getattr(pose,'ie',None)
        self.native=self.split and callable(getattr(ie,'run_async',None)) and callable(getattr(ie,'wait',None))
        self.depth=2;self.source_done=False

    @staticmethod
    def _timed(fn,*args):
        start=time.perf_counter();result=fn(*args)
        return result,(time.perf_counter()-start)*1000

    def _submit(self,packet):
        frame,t,source_t,stamp=packet
        self.packet=packet
        if self.cached:
            h,w=frame.shape[:2]
            self.future=self.executor.submit(self._timed,self.pose.at,source_t,w,h)
            self.ctx=None
        elif self.split:
            x,self.ctx=self.pose.prepare(frame)
            self.future=self.executor.submit(self._timed,self.pose.ie.run,[x])
        else:
            self.future=self.executor.submit(self._timed,self.pose,frame)
            self.ctx=None

    def __iter__(self):return self

    def _next_native(self):
        """DEEPX run_async: keep up to `depth` frames on the NPU at once (pre-processing of
        the next frame and NPU work of the current one overlap with CPU post-processing)."""
        from collections import deque
        if not hasattr(self,'inflight'):self.inflight=deque()
        while len(self.inflight)<self.depth and self.source_error is None and not self.source_done:
            try:packet=next(self.source)
            except StopIteration:self.source_done=True;break
            except BaseException as exc:self.source_error=exc;break
            x,ctx=self.pose.prepare(packet[0])
            self.inflight.append((packet,ctx,self.pose.ie.run_async([x]),time.perf_counter()))
        if not self.inflight:
            if self.source_error is not None:raise self.source_error
            raise StopIteration
        packet,ctx,job,started=self.inflight.popleft()
        raw=self.pose.ie.wait(job)
        ms=(time.perf_counter()-started)*1000;self.last_inference_ms=ms
        return packet,self.pose.finish(raw,ctx),ms

    def __next__(self):
        if self.native:return self._next_native()
        if self.source_error is not None:raise self.source_error
        if self.future is None:self._submit(next(self.source))
        packet,ctx,future=self.packet,self.ctx,self.future
        raw,ms=future.result();self.last_inference_ms=ms
        self.future=None
        # Submit the next input before CPU postprocess and rendering.
        try:self._submit(next(self.source))
        except StopIteration:pass
        except BaseException as exc:self.source_error=exc
        result=self.pose.finish(raw,ctx) if self.split else raw
        return packet,result,ms

    def close(self):
        for packet,ctx,job,started in getattr(self,'inflight',[]):
            try:self.pose.ie.wait(job)
            except Exception:pass
        self.executor.shutdown(wait=True,cancel_futures=True)
        close=getattr(self.source,'close',None)
        if close:close()


class LazyCapture:
    """Second camera. grab() keeps the USB stream flowing without decoding; a frame is
    decoded only while it is wanted (on screen), which saves one JPEG decode per frame."""
    def __init__(self,cap,transform=None):
        self.transform=transform
        self.cap=cap;self.condition=threading.Condition();self.stopped=False
        self.want=False;self.latest=None;self.stamp=0.;self.grabbed=0;self.decoded=0
        self.thread=threading.Thread(target=self._run,name='camera-b',daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopped:
            if not self.cap.grab():
                with self.condition:self.stopped=True;self.condition.notify_all()
                return
            stamp=time.perf_counter();self.grabbed+=1
            if self.want or self.latest is None:
                ok,frame=self.cap.retrieve()
                if ok:
                    if self.transform:frame=self.transform(frame)
                    with self.condition:
                        self.latest,self.stamp=frame,stamp;self.decoded+=1;self.condition.notify_all()

    def frame(self,newer_than=None,timeout=.06):
        """Latest decoded frame; with newer_than, wait briefly for a frame taken after it."""
        with self.condition:
            if newer_than is not None:
                self.condition.wait_for(lambda:self.stamp>newer_than or self.stopped,timeout)
            return self.latest

    def close(self):
        self.stopped=True
        self.thread.join(timeout=2.)
        self.cap.release()


class AsyncWriter:
    """Video encoding off the main loop (cv2.VideoWriter.write can take several ms)."""
    def __init__(self,writer,maxsize=120):
        import queue
        self.writer=writer;self.q=queue.Queue(maxsize=maxsize);self.dropped=0
        self.thread=threading.Thread(target=self._run,name='writer',daemon=True);self.thread.start()

    def isOpened(self):return self.writer.isOpened()

    def write(self,image):
        try:self.q.put_nowait(image)
        except Exception:self.dropped+=1

    def _run(self):
        while True:
            image=self.q.get()
            if image is None:break
            self.writer.write(image)

    def release(self):
        self.q.put(None);self.thread.join();self.writer.release()


class Display:
    """cv2.imshow/waitKey in its own thread: the processing loop hands over the newest
    image and never waits for the screen. Keys are queued for the main loop."""
    def __init__(self,title):
        import queue
        self.title=title;self.keys=queue.Queue();self.condition=threading.Condition()
        self.image=None;self.stopped=False
        self.thread=threading.Thread(target=self._run,name='display',daemon=True);self.thread.start()

    def show(self,image):
        with self.condition:self.image=image;self.condition.notify()

    def _run(self):
        import cv2
        while not self.stopped:
            with self.condition:
                self.condition.wait(.03)
                image,self.image=self.image,None
            if image is not None:cv2.imshow(self.title,image)
            key=cv2.waitKey(1)&0xff
            if key!=255:self.keys.put(key)
        cv2.destroyAllWindows()

    def key(self):
        try:return self.keys.get_nowait()
        except Exception:return 255

    def close(self):
        self.stopped=True;self.thread.join(timeout=2.)
