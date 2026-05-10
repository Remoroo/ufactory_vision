import os
import sys
import time
import torch
import torch.nn.functional as F
import numpy as np
import threading

sys.path.append(os.path.join(os.path.dirname(__file__), '../ggcnn'))
torch.nn.Module.dump_patches = False


# ---------------------------------------------------------------------------
# Pure numpy + torch replacements for cv2 / scipy.ndimage / skimage.
# These are the only dependencies in this file — no OpenCV, no scipy,
# no scikit-image required.
# ---------------------------------------------------------------------------

def _t2d(arr):
    """2-D numpy float array → (1,1,H,W) float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(arr).astype(np.float32)).unsqueeze(0).unsqueeze(0)


def _t2np(t):
    """(1,1,H,W) tensor → 2-D numpy float32 array."""
    return t.squeeze().float().numpy()


def _make_gaussian_kernel(sigma, device=None):
    ks = max(3, int(6 * sigma + 1))
    if ks % 2 == 0:
        ks += 1
    coords = torch.arange(ks, dtype=torch.float32, device=device) - ks // 2
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)  # (1,1,ks,ks)
    return kernel, ks


def _gaussian_blur(arr, sigma):
    """Gaussian blur matching scipy.ndimage.gaussian_filter."""
    if sigma <= 0:
        return arr.astype(np.float32)
    kernel, ks = _make_gaussian_kernel(sigma)
    result = F.conv2d(_t2d(arr), kernel, padding=ks // 2)
    return _t2np(result)


def _max_pool2d(arr, size):
    """2-D max pooling (same padding)."""
    return _t2np(F.max_pool2d(_t2d(arr), kernel_size=size, stride=1, padding=size // 2))


def _dilate(mask_u8, size=3):
    """Binary dilation matching cv2.dilate / scipy binary_dilation."""
    return (_max_pool2d(mask_u8.astype(np.float32), size) > 0.5).astype(np.uint8)


def _inpaint(depth, mask):
    """Fill masked (hole) pixels via Gaussian-weighted propagation from valid neighbours."""
    result = depth.copy().astype(np.float32)
    valid  = (mask == 0)
    for sigma in [1, 2, 4, 8]:
        kernel, ks = _make_gaussian_kernel(sigma)
        bv = _t2np(F.conv2d(_t2d(np.where(valid, result, 0.0)), kernel, padding=ks // 2))
        bw = _t2np(F.conv2d(_t2d(valid.astype(np.float32)),       kernel, padding=ks // 2))
        with np.errstate(invalid='ignore', divide='ignore'):
            fill = np.where(bw > 1e-6, bv / bw, 0.0)
        newly_filled = (~valid) & (bw > 1e-6)
        result       = np.where(newly_filled, fill, result)
        valid        = valid | newly_filled
    return result


def _resize_bilinear(arr, out_size):
    """Bilinear resize matching cv2.resize(INTER_AREA for down-sampling)."""
    if arr.shape[0] == out_size and arr.shape[1] == out_size:
        return arr.astype(np.float32)
    return _t2np(F.interpolate(_t2d(arr), size=(out_size, out_size),
                               mode='bilinear', align_corners=False))


def _resize_nearest(arr, out_size):
    """Nearest-neighbour resize matching cv2.resize(INTER_NEAREST)."""
    if arr.shape[0] == out_size and arr.shape[1] == out_size:
        return arr
    return _t2np(F.interpolate(_t2d(arr.astype(np.float32)), size=(out_size, out_size),
                               mode='nearest')).astype(arr.dtype)


def _peak_local_max(arr, min_distance=10, threshold_abs=0.1, num_peaks=3):
    """Local maxima above threshold with minimum inter-peak spacing."""
    pool_size = 2 * min_distance + 1
    max_arr = _max_pool2d(arr, pool_size)
    is_max  = (np.abs(arr - max_arr) < 1e-6) & (arr > threshold_abs)
    coords  = np.argwhere(is_max)
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=np.intp)
    values = arr[coords[:, 0], coords[:, 1]]
    order  = np.argsort(-values)[:num_peaks]
    return coords[order]


def _disk(center, radius, shape=None):
    """Circle raster mask matching skimage.draw.disk."""
    cy, cx = int(center[0]), int(center[1])
    r  = int(radius)
    h  = shape[0] if shape is not None else cy + r + 1
    w  = shape[1] if shape is not None else cx + r + 1
    y, x = np.ogrid[:h, :w]
    mask = (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2
    return np.where(mask)  # rr, cc


def _colormap_hot(arr_u8):
    """BGR hot colormap matching cv2.COLORMAP_HOT."""
    out = np.zeros((*arr_u8.shape, 3), dtype=np.uint8)
    v   = arr_u8.astype(np.int32)
    out[..., 2] = np.clip(v * 3,          0, 255)   # R
    out[..., 1] = np.clip((v -  85) * 3,  0, 255)   # G
    out[..., 0] = np.clip((v - 170) * 3,  0, 255)   # B
    return out


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

class TimeIt:
    def __init__(self, s):
        self.s = s
        self.t0 = None
        self.t1 = None
        self.print_output = False

    def __enter__(self):
        self.t0 = time.time()

    def __exit__(self, t, value, traceback):
        self.t1 = time.time()
        if self.print_output:
            print('%s: %s' % (self.s, self.t1 - self.t0))


# ---------------------------------------------------------------------------
# Depth pre-processing
# ---------------------------------------------------------------------------

def process_depth_image(depth, crop_size, out_size=300, return_mask=False,
                        crop_y_inx=-1, crop_x_inx=-1, crop_y_offset=0):
    if crop_y_inx < 0 or crop_x_inx < 0:
        imh, imw = depth.shape
        if crop_y_inx < 0:
            crop_y_inx = max(0, imh - crop_size)
        if crop_x_inx < 0:
            crop_x_inx = max(0, imw - crop_size)

    with TimeIt('Crop'):
        depth_crop = depth[
            crop_y_inx // 2 - crop_y_offset : crop_y_inx // 2 + crop_size - crop_y_offset,
            crop_x_inx // 2                 : crop_x_inx // 2 + crop_size,
        ]

    with TimeIt('Inpainting_Processing'):
        # Pad 1 pixel so inpainting doesn't produce artefacts at the border.
        depth_crop = np.pad(depth_crop, 1, mode='reflect')

        depth_nan_mask = np.isnan(depth_crop).astype(np.uint8)
        depth_nan_mask = _dilate(depth_nan_mask, size=3)
        depth_crop[depth_nan_mask == 1] = 0

        depth_scale = np.abs(depth_crop).max()
        depth_crop  = depth_crop.astype(np.float32) / (depth_scale + 1e-9)

        with TimeIt('Inpainting'):
            depth_crop = _inpaint(depth_crop, depth_nan_mask)

        # Remove padding and restore scale.
        depth_crop = depth_crop[1:-1, 1:-1]
        depth_crop = depth_crop * depth_scale

    with TimeIt('Resizing'):
        depth_crop = _resize_bilinear(depth_crop, out_size)

    if return_mask:
        with TimeIt('Return Mask'):
            depth_nan_mask = depth_nan_mask[1:-1, 1:-1]
            depth_nan_mask = _resize_nearest(depth_nan_mask, out_size)
        return depth_crop, depth_nan_mask
    else:
        return depth_crop


# ---------------------------------------------------------------------------
# GGCNN inference
# ---------------------------------------------------------------------------

class TorchGGCNN(object):
    def __init__(self, ggcnn_config, depth_img_que, ggcnn_cmd_que):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model  = torch.load(ggcnn_config['MODEL_FILE'], map_location=self.device,
                                  weights_only=False).to(self.device)
        print(f'[GGCNN] running on {self.device}')
        self.prev_mp       = np.array([150, 150])
        self.depth_img_que = depth_img_que
        self.ggcnn_cmd_que = ggcnn_cmd_que
        self.open_loop_height = ggcnn_config['OPEN_LOOP_HEIGHT'] / 1000.0
        self.depth_cam_k      = ggcnn_config['DEPTH_CAM_K']
        # Reject grasp candidates whose GGCNN quality score is below this. Stops
        # the arm chasing "ghost" peaks when no object is in view.
        self.quality_threshold = ggcnn_config.get('QUALITY_THRESHOLD', 0.5)
        self.grasp_img        = None
        if ggcnn_config['GGCNN_IN_THREAD']:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def run(self):
        while True:
            data = self.depth_img_que.get()
            robot_pos, img = data[0], data[1]
            self.grasp_img, result = self.get_grasp_img(img, self.depth_cam_k, robot_pos[2])
            if result:
                if not self.ggcnn_cmd_que.empty():
                    self.ggcnn_cmd_que.get()
                self.ggcnn_cmd_que.put([robot_pos, result])

    def get_grasp_img(self, depth_image, depth_cam_k, robot_z):
        crop_size    = min(depth_image.shape[0], depth_image.shape[1], 300)
        crop_y_offset = 0
        out_size     = crop_size

        fx = depth_cam_k[0][0]
        fy = depth_cam_k[1][1]
        cx = depth_cam_k[0][2]
        cy = depth_cam_k[1][2]

        imh, imw   = depth_image.shape
        crop_y_inx = max(0, imh - crop_size)
        crop_x_inx = max(0, imw - crop_size)

        depth_crop, depth_nan_mask = process_depth_image(
            depth_image, crop_size, out_size, return_mask=True,
            crop_y_inx=crop_y_inx, crop_x_inx=crop_x_inx, crop_y_offset=crop_y_offset,
        )

        with TimeIt('Calculate Depth'):
            depth_center = depth_crop[100:141, 130:171].flatten()
            depth_center.sort()
            depth_center = depth_center[:10].mean() * 1000.0

        with TimeIt('Inference'):
            depth_input = np.clip(depth_crop - depth_crop.mean(), -1, 1)
            depthT = torch.from_numpy(
                depth_input.reshape(1, 1, out_size, out_size).astype(np.float32)
            ).to(self.device)
            with torch.no_grad():
                pred_out = self.model(depthT)

            points_out = pred_out[0].cpu().numpy().squeeze()
            # CNN output may differ from input size — align the mask.
            actual_size = points_out.shape[0]
            if actual_size != out_size:
                depth_nan_mask = _resize_nearest(depth_nan_mask, actual_size)
                out_size = actual_size
            points_out[depth_nan_mask.astype(bool)] = 0

        with TimeIt('Trig'):
            cos_out   = pred_out[1].cpu().numpy().squeeze()
            sin_out   = pred_out[2].cpu().numpy().squeeze()
            ang_out   = np.arctan2(sin_out, cos_out) / 2.0
            width_out = pred_out[3].cpu().numpy().squeeze() * 150.0

        with TimeIt('Filter'):
            points_out = _gaussian_blur(points_out, 5.0)
            ang_out    = _gaussian_blur(ang_out,    2.0)
            width_out  = _gaussian_blur(width_out,  2.0)
            points_out = np.clip(points_out, 0.0, 1.0 - 1e-3)

        with TimeIt('Control'):
            ALWAYS_MAX = False

            if robot_z > self.open_loop_height or ALWAYS_MAX:
                max_pixel = np.array(np.unravel_index(np.argmax(points_out), points_out.shape))
                top_quality = float(points_out[max_pixel[0], max_pixel[1]])
                if top_quality < self.quality_threshold:
                    return points_out, None
                self.prev_mp = max_pixel.astype(np.int64)
            else:
                maxes = _peak_local_max(points_out, min_distance=10,
                                        threshold_abs=self.quality_threshold,
                                        num_peaks=3)
                if maxes.shape[0] == 0:
                    return points_out, None
                max_pixel = maxes[np.argmin(np.linalg.norm(maxes - self.prev_mp, axis=1))]
                top_quality = float(points_out[max_pixel[0], max_pixel[1]])

                distance = np.linalg.norm(max_pixel - self.prev_mp)
                if distance > 30:
                    max_pixel = np.array(np.unravel_index(np.argmax(points_out), points_out.shape))
                    top_quality = float(points_out[max_pixel[0], max_pixel[1]])
                    if top_quality < self.quality_threshold:
                        return points_out, None
                    self.prev_mp = max_pixel.astype(np.int64)
                else:
                    self.prev_mp = (max_pixel * 0.25 + self.prev_mp * 0.75).astype(np.int64)

            ang   = ang_out[max_pixel[0],   max_pixel[1]]
            width = width_out[max_pixel[0], max_pixel[1]]

            # Map back to uncropped image coordinates for 3-D projection.
            max_pixel = (
                np.array(max_pixel) / out_size * crop_size
                + np.array([crop_y_inx // 2, crop_x_inx // 2])
            )
            max_pixel = np.round(max_pixel).astype(np.int64)

            point_depth = depth_image[max_pixel[0], max_pixel[1]]
            if np.isnan(point_depth):
                return points_out, None

            x = (max_pixel[1] - cx) / fx * point_depth
            y = (max_pixel[0] - cy) / fy * point_depth
            z = point_depth

        with TimeIt('Draw'):
            grasp_img  = _colormap_hot((points_out * 255).astype(np.uint8))
            rr, cc     = _disk(self.prev_mp, 5, shape=(out_size, out_size))
            grasp_img[rr, cc, 0] = 0
            grasp_img[rr, cc, 1] = 255
            grasp_img[rr, cc, 2] = 0

        return grasp_img, [x, y, z, ang, width, depth_center]
