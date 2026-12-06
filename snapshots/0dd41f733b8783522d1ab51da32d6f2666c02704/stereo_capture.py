"""固定 UVC 采集参数，并按驱动时间戳配对两台相机的图像。"""

from collections import deque
from contextlib import ExitStack
import fcntl
from os import O_RDWR, close, open as open_device
from pathlib import Path
from struct import pack, unpack
from threading import Condition, Thread
from time import monotonic

import cv2 as cv


# Linux V4L2 的 VIDIOC_G_CTRL 和 VIDIOC_S_CTRL，参数为一个控制编号和一个整数。
GET_CONTROL = 0xC008561B
SET_CONTROL = 0xC008561C
CONTROL_IDS = {
    'auto_exposure': 0x009A0901,
    'white_balance_automatic': 0x0098090C,
    'focus_automatic_continuous': 0x009A090C,
    'exposure_dynamic_framerate': 0x009A0903,
    'exposure_time_absolute': 0x009A0902,
    'focus_absolute': 0x009A090A,
    'white_balance_temperature': 0x0098091A,
    'brightness': 0x00980900,
    'contrast': 0x00980901,
    'saturation': 0x00980902,
    'hue': 0x00980903,
    'gamma': 0x00980910,
    'gain': 0x00980913,
    'power_line_frequency': 0x00980918,
    'sharpness': 0x0098091B,
    'backlight_compensation': 0x0098091C,
}


def set_camera_controls(device, controls):
    node = Path(f'/dev/video{device}' if isinstance(device, int) else device)
    if 'exposure_time_absolute' in controls:
        controls = {'auto_exposure': 1, 'exposure_dynamic_framerate': 0, **controls}
    if 'white_balance_temperature' in controls:
        controls = {'white_balance_automatic': 0, **controls}
    if 'focus_absolute' in controls:
        controls = {'focus_automatic_continuous': 0, **controls}
    fd = open_device(node, O_RDWR)
    try:
        for name, value in controls.items():
            if name not in CONTROL_IDS or type(value) is not int:
                raise ValueError(f'无效的 V4L2 相机控制项：{name}={value}')
            control = CONTROL_IDS[name]
            try:
                fcntl.ioctl(fd, SET_CONTROL, pack('=Ii', control, value))
            except OSError as error:
                raise RuntimeError(f'{node} 设置 {name}={value} 失败：{error.strerror}') from error
        for name, value in controls.items():
            raw = fcntl.ioctl(fd, GET_CONTROL, pack('=Ii', CONTROL_IDS[name], 0))
            _, actual = unpack('=Ii', raw)
            if actual != value:
                raise RuntimeError(f'{node} 的 {name} 请求 {value}，实际 {actual}。')
    finally:
        close(fd)


class StereoCapture:
    def __init__(self, open_camera, names, max_delta_ms):
        if not 0 < max_delta_ms < float('inf'):
            raise ValueError('capture_max_delta_ms 须为正数。')
        self.open_camera = open_camera
        self.names = names
        self.max_delta_ms = max_delta_ms
        self.condition = Condition()
        self.queues = [deque(maxlen=3), deque(maxlen=3)]
        self.stopped = False
        self.error = None
        self.last_rejected_ms = None
        self.discarded = 0
        self.resources = ExitStack()

    def __enter__(self):
        with ExitStack() as opening:
            cameras = []
            for name in self.names:
                camera = self.open_camera(name)
                opening.callback(camera.release)
                camera.set(cv.CAP_PROP_BUFFERSIZE, 2)
                cameras.append(camera)
            self.threads = [
                Thread(target=self._read, args=(camera, queue, name), daemon=True)
                for camera, queue, name in zip(cameras, self.queues, self.names)
            ]
            self.resources = opening.pop_all()
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *_):
        with self.condition:
            self.stopped = True
        for thread in self.threads:
            thread.join()
        self.resources.close()

    def _read(self, camera, queue, name):
        previous_ms = 0
        try:
            while not self.stopped:
                if not camera.grab():
                    raise RuntimeError(f'{name} 取帧失败。')
                timestamp_ms = camera.get(cv.CAP_PROP_POS_MSEC)
                if not previous_ms < timestamp_ms < float('inf'):
                    raise RuntimeError(f'{name} 的 V4L2 帧时间戳缺失或未递增。')
                previous_ms = timestamp_ms
                ok, frame = camera.retrieve()
                if not ok:
                    raise RuntimeError(f'{name} 解码失败。')
                with self.condition:
                    queue.append((timestamp_ms, frame))
                    self.condition.notify_all()
        except (RuntimeError, cv.error) as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def read(self, timeout=3):
        deadline = monotonic() + timeout
        with self.condition:
            while self.error is None:
                left, right = self.queues
                if left and right:
                    candidates = (
                        (min(a[0], b[0]), -abs(a[0] - b[0]), i, j)
                        for i, a in enumerate(left)
                        for j, b in enumerate(right)
                        if abs(a[0] - b[0]) <= self.max_delta_ms
                    )
                    best = max(candidates, default=None)
                    if best is not None:
                        _, negative_delta, i, j = best
                        frames = [left[i][1], right[j][1]]
                        for queue, index in zip(self.queues, (i, j)):
                            for _ in range(index + 1):
                                queue.popleft()
                        return frames, -negative_delta
                    delta_ms = abs(left[0][0] - right[0][0])
                    self.last_rejected_ms = delta_ms
                    self.discarded += 1
                    (left if left[0][0] < right[0][0] else right).popleft()
                    continue
                remaining = deadline - monotonic()
                if remaining <= 0:
                    detail = (f'最近超过阈值的时间差 {self.last_rejected_ms:.1f} ms。'
                              if self.last_rejected_ms is not None else '')
                    raise RuntimeError(f'未收到时间差在 {self.max_delta_ms:g} ms 内的双摄帧。{detail}')
                self.condition.wait(remaining)
            raise self.error
