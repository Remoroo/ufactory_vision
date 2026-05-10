import math
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False


def _colormap_bone(arr_u8):
    """BGR bone colormap (gray with slight blue lift) matching cv2.COLORMAP_BONE."""
    out = np.zeros((*arr_u8.shape, 3), dtype=np.uint8)
    v = arr_u8.astype(np.int32)
    # Bone: R = G ≈ 7/8 * v; B slightly higher
    rg = np.clip(v * 7 // 8, 0, 255).astype(np.uint8)
    b  = np.clip(v * 7 // 8 + v // 8, 0, 255).astype(np.uint8)
    out[..., 0] = b
    out[..., 1] = rg
    out[..., 2] = rg
    return out


def _colormap_hot(arr_u8):
    """BGR hot colormap matching cv2.COLORMAP_HOT."""
    out = np.zeros((*arr_u8.shape, 3), dtype=np.uint8)
    v = arr_u8.astype(np.int32)
    out[..., 2] = np.clip(v * 3,          0, 255)
    out[..., 1] = np.clip((v - 85)  * 3,  0, 255)
    out[..., 0] = np.clip((v - 170) * 3,  0, 255)
    return out


def get_combined_img(img, grasp_img):
    img_shape   = img.shape
    grasp_shape = grasp_img.shape

    img       = np.nan_to_num(img,       nan=0)
    grasp_img = np.nan_to_num(grasp_img, nan=0)

    if len(img_shape) != 3:
        arr = (img * 255).astype(np.uint8)
        if _HAS_CV2:
            img = cv2.applyColorMap(arr, cv2.COLORMAP_BONE)
        else:
            img = _colormap_bone(arr)

    if len(grasp_shape) != 3:
        arr = (grasp_img * 255).astype(np.uint8)
        if _HAS_CV2:
            grasp_img = cv2.applyColorMap(arr, cv2.COLORMAP_HOT)
        else:
            grasp_img = _colormap_hot(arr)

    combined_img = np.zeros((img_shape[0], img_shape[1] + grasp_shape[1] + 10, 3), np.uint8)
    combined_img[:img_shape[0], :img_shape[1]] = img
    combined_img[:grasp_img.shape[0], img_shape[1]+10:img_shape[1]+grasp_shape[1]+10] = grasp_img

    return combined_img


# def get_combined_img(color_img, depth_img, grasp_img):
#     depth_img = cv2.applyColorMap((depth_img * 255).astype(np.uint8), cv2.COLORMAP_BONE)
#     color_shape =  (0, 0) if color_img is None else color_img.shape
#     depth_shape =  (0, 0) if depth_img is None else depth_img.shape
#     grasp_shape =  (0, 0) if grasp_img is None else grasp_img.shape

#     if color_img is None:
#         combined_img = np.zeros((depth_shape[0], depth_shape[1] + grasp_shape[1] + 10, 3), np.uint8)
#         combined_img[:depth_shape[0], :depth_shape[1]] = depth_img
#         combined_img[:grasp_img.shape[0], depth_shape[1]+10:depth_shape[1]+grasp_shape[1]+10] = grasp_img
#     else:
#         combined_img = np.zeros((color_shape[0] + depth_shape[0], color_shape[1] + grasp_shape[1] + 10, 3), np.uint8)
#         combined_img[:color_shape[0], :color_shape[1]] = color_img
#         combined_img[color_shape[0]:color_shape[0]+depth_shape[0], :depth_shape[1]] = depth_img
#         combined_img[:grasp_img.shape[0], color_shape[1]+10:color_shape[1]+grasp_shape[1]+10] = grasp_img

#     return combined_img
    