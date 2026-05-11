"""Depth-box verification for held-object labels.

This module is intentionally separate from the grasping policy. It is an
oracle for labels: at the verification pose, inspect a fixed gripper-region
box and count ZED depth points closer than a camera-frame threshold.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass
class MaskPointCloudStats:
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    mask_area_px: int
    valid_points: int
    center_px_yx: list[float]
    center_xyz_m: list[float]
    size_xyz_m: list[float]
    center_base_xyz_m: Optional[list[float]]
    size_base_xyz_m: Optional[list[float]]
    tcp_delta_xyz_m: Optional[list[float]]
    gripper_points: int
    gripper_point_ratio: float
    novel_pixels: int
    novel_ratio: float
    in_gripper: bool
    reject_reason: str
    bbox_volume_m3: float
    surface_area_m2: float


@dataclass
class VerificationResult:
    success: bool
    object_count: int
    selected: Optional[MaskPointCloudStats]
    objects: list[MaskPointCloudStats]
    prompt_bbox_xyxy: Optional[list[float]]
    overlay_path: Optional[str]
    mask_path: Optional[str]
    json_path: Optional[str]
    reason: str
    diagnostics: dict[str, Any]


class DepthBoxVerifier:
    """Depth-only verifier using a fixed gripper-region image box."""

    def __init__(self, debug_dir: Path) -> None:
        self.debug_dir = debug_dir
        self.min_mask_px = int(os.environ.get("UFACTORY_VERIFY_MIN_MASK_PX", "80"))
        self.min_valid_points = int(os.environ.get("UFACTORY_VERIFY_MIN_POINTS", "40"))
        self.novel_depth_delta_m = float(os.environ.get("UFACTORY_VERIFY_NOVEL_DEPTH_DELTA_M", "0.030"))
        self.max_depth_m = float(os.environ.get("UFACTORY_VERIFY_MAX_DEPTH_M", "1.20"))
        self.foreground_depth_m = float(os.environ.get("UFACTORY_VERIFY_FOREGROUND_DEPTH_M", "0.30"))
        self.min_foreground_points = int(os.environ.get("UFACTORY_VERIFY_MIN_FOREGROUND_POINTS", "3000"))
        self.box_center_x_frac = float(os.environ.get("UFACTORY_VERIFY_BOX_CENTER_X_FRAC", "0.50"))
        self.box_center_y_frac = float(os.environ.get("UFACTORY_VERIFY_BOX_CENTER_Y_FRAC", "0.86"))
        self.box_width_frac = float(os.environ.get("UFACTORY_VERIFY_BOX_WIDTH_FRAC", "0.38"))
        self.box_height_frac = float(os.environ.get("UFACTORY_VERIFY_BOX_HEIGHT_FRAC", "0.34"))

    def verify(
        self,
        *,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        trial_idx: int,
        depth_to_base: Optional[np.ndarray] = None,
        tcp_xyz_m: Optional[np.ndarray] = None,
        baseline_color_bgr: Optional[np.ndarray] = None,
        baseline_depth_m: Optional[np.ndarray] = None,
        prompt_bbox_xyxy: Optional[list[float]] = None,
    ) -> VerificationResult:
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int((time.time() % 1) * 1000):03d}"
        prefix = self.debug_dir / f"trial_{trial_idx:04d}_{stamp}"
        box: Optional[list[float]] = None

        try:
            box = self._default_prompt_box(color_bgr, prompt_bbox_xyxy)
            if box is None:
                return self._finish_debug(
                    prefix, color_bgr, [], None, "no gripper prompt box", [], None, {}
                )

            diagnostics = self._depth_box_diagnostics(depth_m, box)
            mask = self._depth_foreground_mask(depth_m, box)
            objects: list[MaskPointCloudStats] = []
            stats = self._mask_stats(
                mask=mask,
                depth_m=depth_m,
                intrinsics=intrinsics,
                bbox_xyxy=box,
                confidence=1.0,
                class_name="depth_foreground_box",
                depth_to_base=depth_to_base,
                tcp_xyz_m=tcp_xyz_m,
                color_bgr=color_bgr,
                baseline_color_bgr=baseline_color_bgr,
                baseline_depth_m=baseline_depth_m,
            )
            if stats is not None:
                objects.append(stats)

            accepted = [
                obj for obj in objects
                if obj.mask_area_px >= self.min_mask_px
                and obj.valid_points >= self.min_valid_points
                and obj.valid_points >= self.min_foreground_points
                and obj.in_gripper
            ]
            selected = max(
                accepted,
                key=lambda obj: (obj.gripper_points, obj.valid_points, obj.confidence),
                default=None,
            )
            if selected is not None:
                reason = "object verified"
            elif objects:
                reason = objects[0].reject_reason
            else:
                reason = self._empty_mask_reason(diagnostics)
            return self._finish_debug(
                prefix, color_bgr, [mask], selected, reason, objects, box, diagnostics
            )
        except Exception as e:  # noqa: BLE001
            return self._finish_debug(
                prefix,
                color_bgr,
                [],
                None,
                f"verification error: {e!r}",
                [],
                box,
                {},
            )

    def _default_prompt_box(
        self,
        color_bgr: np.ndarray,
        prompt_bbox_xyxy: Optional[list[float]],
    ) -> Optional[list[float]]:
        h, w = color_bgr.shape[:2]
        if prompt_bbox_xyxy is None:
            cx = w * self.box_center_x_frac
            cy = h * self.box_center_y_frac
            half_w = w * self.box_width_frac * 0.5
            half_h = h * self.box_height_frac * 0.5
            prompt_bbox_xyxy = [cx - half_w, cy - half_h, cx + half_w, cy + half_h]
        x0, y0, x1, y1 = [float(v) for v in prompt_bbox_xyxy]
        x0 = float(np.clip(x0, 0, w - 1))
        x1 = float(np.clip(x1, 0, w - 1))
        y0 = float(np.clip(y0, 0, h - 1))
        y1 = float(np.clip(y1, 0, h - 1))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return None
        return [x0, y0, x1, y1]

    def _depth_foreground_mask(
        self,
        depth_m: np.ndarray,
        box_xyxy: list[float],
    ) -> np.ndarray:
        h, w = depth_m.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        x0 = max(0, min(w - 1, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h - 1, y0))
        y1 = max(0, min(h, y1))
        mask = np.zeros((h, w), dtype=bool)
        if x1 <= x0 or y1 <= y0:
            return mask
        depth = depth_m.astype(np.float32, copy=False)
        current = depth[y0:y1, x0:x1]
        valid_current = np.isfinite(current) & (current > 0.05) & (current <= self.max_depth_m)
        roi = valid_current & (current <= self.foreground_depth_m)
        mask[y0:y1, x0:x1] = roi
        return mask

    def _depth_box_diagnostics(
        self,
        depth_m: np.ndarray,
        box_xyxy: list[float],
    ) -> dict[str, Any]:
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        h, w = depth_m.shape[:2]
        x0 = max(0, min(w - 1, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h - 1, y0))
        y1 = max(0, min(h, y1))
        depth = depth_m.astype(np.float32, copy=False)
        current = depth[y0:y1, x0:x1]
        valid_current = np.isfinite(current) & (current > 0.05) & (current <= self.max_depth_m)
        close_current = valid_current & (current <= self.foreground_depth_m)
        valid_depth = current[valid_current]
        thresholds = [0.25, 0.35, 0.50, 0.75, 1.00]
        diag: dict[str, Any] = {
            "box_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "box_pixels": int(max(0, x1 - x0) * max(0, y1 - y0)),
            "valid_depth_points": int(valid_depth.size),
            "max_depth_m": float(self.max_depth_m),
            "foreground_depth_m": float(self.foreground_depth_m),
            "count_le_foreground": int(np.sum(valid_depth <= self.foreground_depth_m)),
            "count_le_threshold_m": {
                f"{threshold:.2f}": int(np.sum(valid_depth <= threshold))
                for threshold in thresholds
            },
        }
        if valid_depth.size > 0:
            percentiles = np.percentile(valid_depth.astype(np.float64), [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])
            diag["depth_percentiles_m"] = {
                name: float(value)
                for name, value in zip(
                    ["p0", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p100"],
                    percentiles,
                )
            }
        return diag

    def _empty_mask_reason(self, diagnostics: dict[str, Any]) -> str:
        return (
            f"not enough points below camera-depth threshold "
            f"(pts={diagnostics.get('count_le_foreground', 0)}, "
            f"z<{self.foreground_depth_m:.2f}m, "
            f"valid={diagnostics.get('valid_depth_points', 0)})"
        )

    def _mask_stats(
        self,
        *,
        mask: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        bbox_xyxy: list[float],
        confidence: float,
        class_name: str,
        depth_to_base: Optional[np.ndarray] = None,
        tcp_xyz_m: Optional[np.ndarray] = None,
        color_bgr: Optional[np.ndarray] = None,
        baseline_color_bgr: Optional[np.ndarray] = None,
        baseline_depth_m: Optional[np.ndarray] = None,
    ) -> Optional[MaskPointCloudStats]:
        if mask.shape != depth_m.shape[:2]:
            return None
        depth = depth_m.astype(np.float32, copy=False)
        valid = mask & np.isfinite(depth) & (depth > 0.05) & (depth <= self.max_depth_m)
        ys, xs = np.nonzero(valid)
        if ys.size == 0:
            return None

        z = depth[ys, xs].astype(np.float64)
        fx = float(intrinsics[0, 0])
        fy = float(intrinsics[1, 1])
        cx = float(intrinsics[0, 2])
        cy = float(intrinsics[1, 2])
        x = (xs.astype(np.float64) - cx) * z / fx
        y = (ys.astype(np.float64) - cy) * z / fy
        pts = np.stack([x, y, z], axis=1)

        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        size = np.maximum(hi - lo, 0.0)
        center = np.median(pts, axis=0)
        center_base = None
        size_base = None
        tcp_delta = None
        gripper_points = 0
        gripper_point_ratio = 0.0
        novel_pixels = 0
        novel_ratio = 0.0
        in_gripper = False
        reject_reason = (
            f"not enough points below camera-depth threshold "
            f"({ys.size}<{self.min_foreground_points}, z<{self.foreground_depth_m:.2f}m)"
        )

        # In depth-box mode, the fixed image box is the gripper region. The
        # transform into base coordinates is useful for logs, but it is not a
        # pass/fail dependency.
        gripper_points = int(ys.size)
        gripper_point_ratio = 1.0
        if gripper_points >= self.min_foreground_points:
            in_gripper = True
            reject_reason = (
                f"points below camera-depth threshold in fixed gripper box "
                f"({gripper_points} pts, z<{self.foreground_depth_m:.2f}m)"
            )

        if depth_to_base is not None and tcp_xyz_m is not None:
            pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
            pts_base = (np.asarray(depth_to_base, dtype=np.float64) @ pts_h.T).T[:, :3]
            base_lo = np.percentile(pts_base, 5, axis=0)
            base_hi = np.percentile(pts_base, 95, axis=0)
            size_base_arr = np.maximum(base_hi - base_lo, 0.0)
            center_base_arr = np.median(pts_base, axis=0)
            tcp = np.asarray(tcp_xyz_m, dtype=np.float64)
            delta = center_base_arr - tcp
            center_base = [float(v) for v in center_base_arr]
            size_base = [float(v) for v in size_base_arr]
            tcp_delta = [float(v) for v in delta]
        pixel_area = (z / fx) * (z / fy)
        surface_area_m2 = float(np.sum(pixel_area))
        bbox_volume_m3 = float(size[0] * size[1] * max(size[2], 0.002))

        return MaskPointCloudStats(
            class_name=class_name,
            confidence=float(confidence),
            bbox_xyxy=[float(v) for v in bbox_xyxy],
            mask_area_px=int(np.sum(mask)),
            valid_points=int(ys.size),
            center_px_yx=[float(np.mean(ys)), float(np.mean(xs))],
            center_xyz_m=[float(v) for v in center],
            size_xyz_m=[float(v) for v in size],
            center_base_xyz_m=center_base,
            size_base_xyz_m=size_base,
            tcp_delta_xyz_m=tcp_delta,
            gripper_points=gripper_points,
            gripper_point_ratio=gripper_point_ratio,
            novel_pixels=novel_pixels,
            novel_ratio=novel_ratio,
            in_gripper=in_gripper,
            reject_reason=reject_reason,
            bbox_volume_m3=bbox_volume_m3,
            surface_area_m2=surface_area_m2,
        )

    def _finish_debug(
        self,
        prefix: Path,
        color_bgr: np.ndarray,
        masks: list[np.ndarray],
        selected: Optional[MaskPointCloudStats],
        reason: str,
        objects: list[MaskPointCloudStats],
        prompt_bbox_xyxy: Optional[list[float]],
        diagnostics: dict[str, Any],
    ) -> VerificationResult:
        overlay_path = str(prefix.with_name(prefix.name + "_overlay.jpg"))
        mask_path = str(prefix.with_name(prefix.name + "_mask.png")) if masks else None
        json_path = str(prefix.with_name(prefix.name + "_stats.json"))
        Path(overlay_path).parent.mkdir(parents=True, exist_ok=True)

        self._write_overlay(
            Path(overlay_path),
            color_bgr,
            masks,
            objects,
            selected,
            reason,
            prompt_bbox_xyxy,
            diagnostics,
        )
        if mask_path is not None:
            selected_mask = self._select_mask_for_stats(masks, selected) if selected is not None else masks[0]
            if selected_mask is not None:
                self._write_mask(Path(mask_path), selected_mask)

        result = VerificationResult(
            success=selected is not None,
            object_count=1 if selected is not None else 0,
            selected=selected,
            objects=objects,
            prompt_bbox_xyxy=prompt_bbox_xyxy,
            overlay_path=overlay_path,
            mask_path=mask_path,
            json_path=json_path,
            reason=reason,
            diagnostics=diagnostics,
        )
        Path(json_path).write_text(json.dumps(asdict(result), indent=2))
        return result

    def _write_overlay(
        self,
        path: Path,
        color_bgr: np.ndarray,
        masks: list[np.ndarray],
        objects: list[MaskPointCloudStats],
        selected: Optional[MaskPointCloudStats],
        reason: str,
        prompt_bbox_xyxy: Optional[list[float]],
        diagnostics: dict[str, Any],
    ) -> None:
        try:
            import cv2
        except Exception:
            return
        vis = color_bgr.copy()
        h, w = vis.shape[:2]

        def draw_text(
            text: str,
            origin: tuple[int, int],
            *,
            scale: float,
            color: tuple[int, int, int],
            thickness: int = 2,
        ) -> None:
            # Black outline keeps labels readable over dark objects and masks.
            cv2.putText(
                vis, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thickness + 4, cv2.LINE_AA
            )
            cv2.putText(
                vis, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA
            )

        if prompt_bbox_xyxy is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in prompt_bbox_xyxy]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 255), 3)
            label_y = max(28, y0 - 10)
            cv2.rectangle(
                vis,
                (max(0, x0 - 4), max(0, label_y - 26)),
                (min(w - 1, x0 + 360), min(h - 1, label_y + 8)),
                (0, 0, 0),
                -1,
            )
            draw_text(
                f"DEPTH BOX z<{self.foreground_depth_m:.2f}m",
                (x0, label_y),
                scale=0.75,
                color=(255, 0, 255),
            )
        rng = np.random.default_rng(123)
        for i, obj in enumerate(objects):
            if i < len(masks):
                color = rng.integers(40, 255, size=3, dtype=np.uint8)
                vis[masks[i]] = (0.55 * vis[masks[i]] + 0.45 * color).astype(np.uint8)
            x0, y0, x1, y1 = [int(round(v)) for v in obj.bbox_xyxy]
            is_selected = selected is not None and obj == selected
            box_color = (0, 255, 0) if is_selected else ((255, 180, 0) if obj.in_gripper else (0, 0, 255))
            cv2.rectangle(vis, (x0, y0), (x1, y1), box_color, 2)
            cy, cx = obj.center_px_yx
            cv2.circle(vis, (int(round(cx)), int(round(cy))), 5, box_color, -1)
            label = (
                f"Depth box pts={obj.valid_points} grip_pts={obj.gripper_points} "
                f"novel={obj.novel_ratio:.2f} "
                f"vol={obj.bbox_volume_m3 * 1e6:.1f}cm3 "
                f"{'GRIP' if obj.in_gripper else obj.reject_reason}"
            )
            draw_text(label, (x0, max(18, y0 - 8)), scale=0.55, color=box_color)
        status = "HELD" if selected is not None else "NOT HELD"
        status_color = (0, 255, 0) if selected is not None else (0, 0, 255)
        panel_w = min(w - 20, 1180)
        panel_h = 112
        panel = vis.copy()
        cv2.rectangle(panel, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(panel, 0.78, vis, 0.22, 0, vis)
        cv2.rectangle(vis, (10, 10), (10 + panel_w, 10 + panel_h), status_color, 3)
        draw_text(f"VERIFY {status}", (26, 48), scale=1.05, color=status_color, thickness=3)
        reason_line = reason if len(reason) <= 95 else reason[:92] + "..."
        draw_text(reason_line, (26, 83), scale=0.72, color=(255, 255, 255), thickness=2)
        depth_p = diagnostics.get("depth_percentiles_m", {})
        if depth_p:
            diag_label = (
                f"pts<={self.foreground_depth_m:.2f}={diagnostics.get('count_le_foreground', 0)} "
                f"p5={depth_p.get('p5', 0.0):.2f} p50={depth_p.get('p50', 0.0):.2f}"
            )
            draw_text(diag_label, (26, 112), scale=0.68, color=(0, 255, 255), thickness=2)
        cv2.imwrite(str(path), vis)

    @staticmethod
    def _write_mask(path: Path, mask: np.ndarray) -> None:
        try:
            import cv2
        except Exception:
            return
        cv2.imwrite(str(path), mask.astype(np.uint8) * 255)

    @staticmethod
    def _select_mask_for_stats(
        masks: list[np.ndarray],
        selected: MaskPointCloudStats,
    ) -> Optional[np.ndarray]:
        if not masks:
            return None
        target_area = selected.mask_area_px
        return min(masks, key=lambda m: abs(int(np.sum(m)) - target_area))


# Backwards-compatible import names for the harness.
SamBoxVerifier = DepthBoxVerifier
YoloSamVerifier = DepthBoxVerifier
