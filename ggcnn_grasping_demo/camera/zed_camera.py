import math
import os
import numpy as np
import pyzed.sl as sl


class _ZedIntrinsics:
    """Intrinsics container with both RealSense-style (ppx/ppy) and ZED-style (cx/cy) names."""
    def __init__(self, fx, fy, cx, cy):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.ppx = cx   # alias matching RealSense interface used by run scripts
        self.ppy = cy


class ZedCamera:
    """
    ZED camera wrapper matching the RealSense/DepthAI interface expected by the
    ggcnn_grasping_demo run scripts.

    Depth is returned in metres (float32) with NaN for invalid pixels.
    Color is returned as BGR uint8 (alpha channel stripped from ZED's native BGRA).
    Depth is aligned to the left camera by default (ZED SDK handles this internally).

    Usage:
        cam = ZedCamera(serial_number=51737264)
        color_intrin, depth_intrin = cam.get_intrinsics()
        color_image, depth_image = cam.get_images()
        cam.stop()
    """

    def __init__(self, serial_number: int, fps: int = 30,
                 depth_mode: str = 'NEURAL_PLUS',
                 confidence_threshold: int = 60,
                 texture_confidence_threshold: int = 100):
        self._serial_number = serial_number

        self._cam = sl.Camera()
        init = sl.InitParameters()
        init.set_from_serial_number(serial_number)
        init.camera_fps = fps
        init.camera_resolution = sl.RESOLUTION.AUTO   # picks camera's native resolution
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        init.coordinate_units = sl.UNIT.METER
        init.depth_minimum_distance = float(os.environ.get("UFACTORY_ZED_DEPTH_MIN_M", "0.05"))

        err = self._cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(
                f'Failed to open ZED camera SN {serial_number}: {err}'
            )

        cam_info = self._cam.get_camera_information()
        cfg = cam_info.camera_configuration
        res = cfg.resolution
        print(f'[ZedCamera] SN {serial_number} opened: '
              f'{res.width}x{res.height} @ {cfg.fps}fps  '
              f'FW={cfg.firmware_version}  depth={depth_mode}  '
              f'conf<={confidence_threshold}  depth_min={init.depth_minimum_distance:.2f}m')

        # ZED confidence scale is 1..100 where LOWER value = more confident.
        # confidence_threshold discards pixels whose confidence value is GREATER
        # than the threshold. So setting it to 60 keeps roughly the top ~60% most
        # confident depths (= "remove points below 0.4 confidence" in normalized
        # terms: 1 - 60/100 = 0.4).
        self._runtime = sl.RuntimeParameters()
        self._runtime.confidence_threshold         = int(confidence_threshold)
        self._runtime.texture_confidence_threshold = int(texture_confidence_threshold)
        self._mat_color = sl.Mat()
        self._mat_depth = sl.Mat()

    # ------------------------------------------------------------------

    def stop(self):
        self._cam.close()

    def get_intrinsics(self, align=False):
        """
        Return (color_intrin, depth_intrin) each with attributes:
            .fx  .fy  .cx  .cy  .ppx  .ppy
        Depth is aligned to the left camera, so both objects are identical.
        """
        info = self._cam.get_camera_information()
        left = info.camera_configuration.calibration_parameters.left_cam
        intrin = _ZedIntrinsics(left.fx, left.fy, left.cx, left.cy)
        return intrin, intrin

    def get_images(self, align=False):
        """
        Grab a frame and return (color_image, depth_image).

        color_image : (H, W, 3) uint8 BGR
        depth_image : (H, W)    float32 metres, NaN = invalid
        """
        err = self._cam.grab(self._runtime)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'ZED grab failed: {err}')

        self._cam.retrieve_image(self._mat_color, sl.VIEW.LEFT)
        self._cam.retrieve_measure(self._mat_depth, sl.MEASURE.DEPTH)

        # ZED returns BGRA — drop alpha channel
        color_bgra = self._mat_color.get_data()
        color_image = color_bgra[:, :, :3].copy()

        # Depth: float32 metres; ZED uses ±inf / negative for out-of-range
        depth_image = self._mat_depth.get_data().copy()
        depth_image[~np.isfinite(depth_image)] = math.nan
        depth_image[depth_image <= 0.0] = math.nan

        return color_image, depth_image


# ---------------------------------------------------------------------------
# Quick standalone test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import sys
    sn = int(sys.argv[1]) if len(sys.argv) > 1 else 51737264

    cam = ZedCamera(serial_number=sn, depth_mode='NEURAL')
    color_intrin, depth_intrin = cam.get_intrinsics()
    print(f'Intrinsics: fx={depth_intrin.fx:.2f}  fy={depth_intrin.fy:.2f}  '
          f'cx={depth_intrin.cx:.2f}  cy={depth_intrin.cy:.2f}')

    for i in range(5):
        color, depth = cam.get_images()
        valid = np.sum(np.isfinite(depth))
        total = depth.size
        print(f'Frame {i}: color={color.shape}  depth={depth.shape}  '
              f'valid={valid}/{total} ({100*valid/total:.1f}%)  '
              f'mean_depth={np.nanmean(depth):.3f}m')

    cam.stop()
    print('Done.')
