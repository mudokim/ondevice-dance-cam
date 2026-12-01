"""Microphone of the first camera -> sound in the saved video (same code as l_trend/pi_live.py)."""
import glob
import os
import subprocess
import threading
import time
import wave


def camera_mic(src):
    """ALSA device of the microphone built into /dev/video<src> (same USB device), or None."""
    video = os.path.realpath(f"/sys/class/video4linux/video{src}/device")
    for card in glob.glob("/sys/class/sound/card[0-9]*"):
        if os.path.dirname(os.path.realpath(card + "/device")) == os.path.dirname(video):
            return f"plughw:{card.rsplit('card', 1)[1]},0"
    return None


class AudioRecorder(threading.Thread):
    """arecord -> WAV, remembering when the first sample was taken (perf_counter clock)."""
    RATE, CHANNELS = 48000, 2

    def __init__(self, device, path):
        super().__init__(daemon=True)
        self.device, self.path, self.t0, self.samples = device, path, None, 0
        self.proc = subprocess.Popen(
            ["arecord", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-r", str(self.RATE),
             "-c", str(self.CHANNELS), "--period-time=20000"], stdout=subprocess.PIPE, start_new_session=True)

    def run(self):
        size = 2 * self.CHANNELS
        with wave.open(self.path, "wb") as w:
            w.setnchannels(self.CHANNELS)
            w.setsampwidth(2)
            w.setframerate(self.RATE)
            while True:
                chunk = self.proc.stdout.read(self.RATE // 50 * size)          # 20 ms
                if not chunk:
                    break
                if self.t0 is None:
                    self.t0 = time.perf_counter() - len(chunk) / size / self.RATE
                w.writeframes(chunk)
                self.samples += len(chunk) // size

    def stop(self):
        self.proc.terminate()
        self.join(5.0)
        self.proc.wait()


def add_audio(video, audio, video_t0, delay):
    """Mux the WAV into the video so that sound and picture start at the same moment.
    delay: how long after the real event a camera frame is time-stamped (USB transfer)."""
    if audio.t0 is None or audio.samples == 0:
        return {"error": "no sound was recorded (microphone busy?)"}
    offset = (video_t0 - delay) - audio.t0          # > 0: the sound started earlier than the picture
    tmp = video + ".audio.mp4"
    cut = ["-ss", f"{offset:.3f}"] if offset >= 0 else ["-itsoffset", f"{-offset:.3f}"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", video, *cut, "-i", audio.path, "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", tmp]
    if subprocess.run(cmd).returncode != 0:
        return {"error": "ffmpeg could not add the sound; the WAV file is kept", "wav": audio.path}
    os.replace(tmp, video)
    os.remove(audio.path)
    return {"device": audio.device, "seconds": round(audio.samples / audio.RATE, 1), "trimmed_s": round(offset, 3)}
