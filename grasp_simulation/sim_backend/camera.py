"""Aligned Gemini color/depth proxy; image arrays use OpenCV pixel coordinates."""
from dataclasses import dataclass
import time
from types import SimpleNamespace

import cv2
import mujoco as mj
import numpy as np

from .env import CAMERA, as_transform


@dataclass(frozen=True)
class SimFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    T_base_camera: np.ndarray
    seg_body_ids: np.ndarray
    sequence: int
    hardware_ms: float
    received_monotonic: float
    serial: str
    backend: str = "orbbec"

    @property
    def bgr(self):
        return np.ascontiguousarray(self.rgb[..., ::-1])

    @property
    def D(self):
        return np.zeros(8)

    @property
    def intr(self):
        return SimpleNamespace(fx=self.K[0, 0], fy=self.K[1, 1], cx=self.K[0, 2], cy=self.K[1, 2])

    @property
    def raw_depth_m(self):
        return self.depth_m


class SimWristCamera:
    backend = "orbbec"
    optical_frame = "camera_color_optical_frame"
    serial = "CP0F4630000K"

    def __init__(self, env, *, mode="clean", noise_seed=0, extrinsic_perturbation=None,
                 width=1280, height=720):
        if mode not in ("clean", "noisy_orbbec"):
            raise ValueError("Unknown depth mode")
        if mode == "clean" and extrinsic_perturbation is not None:
            raise ValueError("Calibration perturbations require noisy_orbbec mode")
        if not all(isinstance(i, (int, np.integer)) and i > 0 for i in (width, height)):
            raise ValueError("Expected positive integer image dimensions")
        self.env, self.mode = env, mode
        self.width, self.height = width, height
        self._rng = np.random.default_rng(noise_seed)
        self._perturbation = np.eye(4) if extrinsic_perturbation is None else as_transform(extrinsic_perturbation)
        self._renderer = None
        self._last_pose = None
        self.last_sequence = 0
        cid = env.model.camera(CAMERA).id
        # Convert the MJCF film gate and principal offset into integer-center OpenCV pixels.
        pixels_per_m = np.array([width, height]) / env.model.cam_sensorsize[cid]
        fx, fy, dx, dy = env.model.cam_intrinsic[cid] * np.tile(pixels_per_m, 2)
        self.K = np.array([[fx, 0., (width-1)/2-dx], [0., fy, (height-1)/2+dy], [0., 0., 1.]])

    def start(self):
        if self._renderer is None:
            self._renderer = mj.Renderer(self.env.model, self.height, self.width)
        return self

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    __enter__ = start

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _noisy_depth(self, z):
        # Synthetic range-noise law in metres; larger discontinuities lose support.
        kernel = np.ones((3, 3), np.uint8)
        edge = cv2.dilate(z, kernel) - cv2.erode(z, kernel) > .015
        noise = self._rng.normal(size=z.shape) * (.0005 + .0015*z*z)
        holes = edge & (self._rng.random(z.shape) < .60)
        return np.where((z > 0) & ~holes, np.maximum(0., z+noise), 0.).astype(np.float32)

    def read(self):
        renderer = self.start()._renderer
        renderer.disable_segmentation_rendering()
        renderer.disable_depth_rendering()
        # Copy pose, timestamp and render scene at the same physics step. GL rendering
        # below works on that snapshot while an arm trajectory can keep advancing.
        with self.env.lock:
            renderer.update_scene(self.env.data, camera=CAMERA)
            pose = self.env.T_base_camera_optical() @ self._perturbation
            hardware_ms = self.env.data.time * 1000.
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        z = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        ids = np.full(z.shape, -1, dtype=np.int32)
        geom = seg[..., 1] == mj.mjtObj.mjOBJ_GEOM
        ids[geom] = self.env.model.geom_bodyid[seg[..., 0][geom]]
        z[~geom] = 0.
        if self.mode == "noisy_orbbec":
            z = self._noisy_depth(z)
        self._last_pose = pose
        self.last_sequence += 1
        return SimFrame(rgb, z, self.K.copy(), self._last_pose.copy(), ids, self.last_sequence,
                        hardware_ms, time.monotonic(), self.serial)

    def deproject_points_base(self, depth_m, mask, *, T_base_camera=None):
        """Use the last exposure's pose, or pass the saved frame pose for an older image."""
        T = self._last_pose if T_base_camera is None else as_transform(T_base_camera)
        if T is None:
            raise ValueError("Capture a frame or supply its optical pose")
        z = np.asarray(depth_m)
        mask = np.asarray(mask, dtype=bool)
        if z.shape != (self.height, self.width) or mask.shape != z.shape:
            raise ValueError("Depth and mask must match camera resolution")
        v, u = np.nonzero(mask & np.isfinite(z) & (z > 0))
        d = z[v, u]
        points = np.column_stack(((u-self.K[0, 2])*d/self.K[0, 0],
                                  (v-self.K[1, 2])*d/self.K[1, 1], d))
        return points @ T[:3, :3].T + T[:3, 3]
