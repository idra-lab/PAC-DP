import av
import numpy as np


class VideoRecorder:
    """Encode RGB frames from the simulator as H.264 video."""

    def __init__(self, fps, crf):
        self.fps = fps
        self.crf = crf
        self.container = None
        self.stream = None

    def start(self, file_path):
        self.stop()
        self.container = av.open(file_path, mode='w')
        self.stream = self.container.add_stream('h264', rate=self.fps)
        codec = self.stream.codec_context
        codec.pix_fmt = 'yuv420p'
        codec.options = {'crf': str(self.crf), 'profile': 'high'}
        codec.thread_type = 'FRAME'
        codec.thread_count = 1
        self.shape = None

    def write_frame(self, img):
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Expected a uint8 RGB frame")
        if self.shape is None:
            self.shape = img.shape
            self.stream.height, self.stream.width = img.shape[:2]
        elif img.shape != self.shape:
            raise ValueError("Video frame size changed during recording")

        frame = av.VideoFrame.from_ndarray(img, format='rgb24')
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def stop(self):
        if self.container is None:
            return
        try:
            if self.stream is not None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()
            self.container = None
            self.stream = None
