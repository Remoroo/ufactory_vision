"""Replay buffer — EDITABLE BY ENGINE.

Append-only Parquet at `data/replay_buffer.parquet`. Schema:

  trial_idx       int
  timestamp       float (unix seconds)
  depth_crop_npy  bytes (np.float32, 300×300, normalised to [0,1])
  grasp_px_yx     list[float] (row, col in depth_crop)
  grasp_angle_rad float
  grasp_width_px  float
  crop_label      str
  crop_origin_yx  list[int] (row, col in full ZED frame)
  exec_pose       list[float] (x_mm, y_mm, z_mm, yaw_deg, width_mm)
  success         bool
  fail_mode       str
  ttp_s           float (NaN if not success)
  pose_resid_mm   float
  width_resid_mm  float
  grip_force_mA   float (NaN if unavailable)
  pickup_anchor   str ("LEFT" | "RIGHT")

Tier-1 hypotheses for the engine:

  - sampling success:failure ratio (currently 1:1 with replacement)
  - age weighting (currently uniform; try exponential)
  - hard-negative mining: oversample failures with high predicted score
  - margin loss: include both success crops AND failure crops

The harness writes one row per trial during collect mode. The engine
controls how those rows are sampled in finetune.py.
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _ARROW_OK = True
except ImportError:  # pragma: no cover — pyarrow is in requirements.txt
    _ARROW_OK = False

BUFFER_PATH = Path(__file__).parent.parent / "data" / "replay_buffer.parquet"
FALLBACK_BUFFER_PATH = Path(__file__).parent.parent / "data" / "replay_buffer.pkl"

# Editable knobs
SUCCESS_FAILURE_RATIO: float = 1.0  # 1.0 = balanced; 2.0 = 2× more failures
HARD_NEGATIVE_FRACTION: float = 0.0  # 0..1 share of batch reserved for failures
                                      # whose predicted quality was high
AGE_HALFLIFE_TRIALS: Optional[int] = None  # None = uniform; set e.g. 1000 for decay
MAX_BUFFER_ROWS: int = 20_000


@dataclass
class BufferRow:
    trial_idx: int
    timestamp: float
    depth_crop: np.ndarray  # (H, W) float32, normalised 0..1
    grasp_px_yx: list[float]
    grasp_angle_rad: float
    grasp_width_px: float
    crop_label: str
    crop_origin_yx: list[int]
    exec_pose: list[float]
    success: bool
    fail_mode: str
    ttp_s: float
    pose_resid_mm: float
    width_resid_mm: float
    grip_force_mA: float
    pickup_anchor: str


def append(rows: list[BufferRow]) -> None:
    """Append rows to the on-disk Parquet file (creates if missing)."""
    if not rows:
        return
    if not _ARROW_OK:
        existing = _load_pickle_rows()
        existing.extend(rows)
        existing = existing[-MAX_BUFFER_ROWS:]
        FALLBACK_BUFFER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FALLBACK_BUFFER_PATH.open("wb") as f:
            pickle.dump(existing, f)
        print(f"[replay_buffer] pyarrow missing; wrote pickle fallback → {FALLBACK_BUFFER_PATH}")
        return
    BUFFER_PATH.parent.mkdir(parents=True, exist_ok=True)

    table = _rows_to_table(rows)
    if BUFFER_PATH.exists():
        existing = _ensure_schema(pq.read_table(BUFFER_PATH))
        table = pa.concat_tables([existing, table], promote_options="default")
        if table.num_rows > MAX_BUFFER_ROWS:
            table = table.slice(table.num_rows - MAX_BUFFER_ROWS)
    pq.write_table(table, BUFFER_PATH)


def load_all() -> "pa.Table":
    if not _ARROW_OK:
        raise RuntimeError("pyarrow not installed")
    if not BUFFER_PATH.exists():
        return pa.table({})
    return pq.read_table(BUFFER_PATH)


def sample_batch(batch_size: int, rng: np.random.Generator) -> list[BufferRow]:
    """Default sampler: balanced success/failure with optional age weight.

    The engine may rewrite this to implement hard-negative mining or other
    sampling strategies. Returns a list of `BufferRow` ready for use in
    finetune.py.
    """
    if not _ARROW_OK:
        rows = _load_pickle_rows()
        return _sample_rows(rows, batch_size, rng)

    table = load_all()
    if table.num_rows == 0:
        return []

    successes = [
        i for i, s in enumerate(table.column("success").to_pylist()) if s
    ]
    failures = [
        i for i, s in enumerate(table.column("success").to_pylist()) if not s
    ]

    # Aim for SUCCESS_FAILURE_RATIO of failures-per-success in the batch.
    n_fail = int(batch_size * SUCCESS_FAILURE_RATIO / (1 + SUCCESS_FAILURE_RATIO))
    n_succ = batch_size - n_fail
    n_fail = min(n_fail, len(failures))
    n_succ = min(n_succ, len(successes))

    indices: list[int] = []
    if successes and n_succ:
        indices += list(rng.choice(successes, size=n_succ, replace=True))
    if failures and n_fail:
        indices += list(rng.choice(failures, size=n_fail, replace=True))

    rows = [_table_row_to_row(table, i) for i in indices]
    return rows


def _load_pickle_rows() -> list[BufferRow]:
    if not FALLBACK_BUFFER_PATH.exists():
        return []
    with FALLBACK_BUFFER_PATH.open("rb") as f:
        rows = pickle.load(f)
    return rows[-MAX_BUFFER_ROWS:]


def _sample_rows(rows: list[BufferRow], batch_size: int, rng: np.random.Generator) -> list[BufferRow]:
    if not rows:
        return []
    successes = [i for i, r in enumerate(rows) if r.success]
    failures = [i for i, r in enumerate(rows) if not r.success]
    n_fail = int(batch_size * SUCCESS_FAILURE_RATIO / (1 + SUCCESS_FAILURE_RATIO))
    n_succ = batch_size - n_fail
    n_fail = min(n_fail, len(failures))
    n_succ = min(n_succ, len(successes))
    indices: list[int] = []
    if successes and n_succ:
        indices += list(rng.choice(successes, size=n_succ, replace=True))
    if failures and n_fail:
        indices += list(rng.choice(failures, size=n_fail, replace=True))
    if not indices:
        indices = list(rng.choice(len(rows), size=min(batch_size, len(rows)), replace=True))
    return [rows[int(i)] for i in indices]


def _rows_to_table(rows: list[BufferRow]) -> "pa.Table":
    arr_bytes = [_arr_to_bytes(r.depth_crop) for r in rows]
    return pa.table({
        "trial_idx": pa.array([r.trial_idx for r in rows], type=pa.int64()),
        "timestamp": pa.array([r.timestamp for r in rows], type=pa.float64()),
        "depth_crop_npy": pa.array(arr_bytes, type=pa.binary()),
        "grasp_px_yx": pa.array([r.grasp_px_yx for r in rows]),
        "grasp_angle_rad": pa.array([r.grasp_angle_rad for r in rows], type=pa.float32()),
        "grasp_width_px": pa.array([r.grasp_width_px for r in rows], type=pa.float32()),
        "crop_label": pa.array([r.crop_label for r in rows], type=pa.string()),
        "crop_origin_yx": pa.array([r.crop_origin_yx for r in rows]),
        "exec_pose": pa.array([r.exec_pose for r in rows]),
        "success": pa.array([r.success for r in rows], type=pa.bool_()),
        "fail_mode": pa.array([r.fail_mode for r in rows], type=pa.string()),
        "ttp_s": pa.array([r.ttp_s for r in rows], type=pa.float32()),
        "pose_resid_mm": pa.array([r.pose_resid_mm for r in rows], type=pa.float32()),
        "width_resid_mm": pa.array([r.width_resid_mm for r in rows], type=pa.float32()),
        "grip_force_mA": pa.array([r.grip_force_mA for r in rows], type=pa.float32()),
        "pickup_anchor": pa.array([r.pickup_anchor for r in rows], type=pa.string()),
    })


def _table_row_to_row(table: "pa.Table", i: int) -> BufferRow:
    table = _ensure_schema(table)
    blob = table.column("depth_crop_npy")[i].as_py()
    return BufferRow(
        trial_idx=int(table.column("trial_idx")[i].as_py()),
        timestamp=float(table.column("timestamp")[i].as_py()),
        depth_crop=_bytes_to_arr(blob),
        grasp_px_yx=list(table.column("grasp_px_yx")[i].as_py()),
        grasp_angle_rad=float(table.column("grasp_angle_rad")[i].as_py()),
        grasp_width_px=float(table.column("grasp_width_px")[i].as_py()),
        crop_label=str(table.column("crop_label")[i].as_py()),
        crop_origin_yx=list(table.column("crop_origin_yx")[i].as_py()),
        exec_pose=list(table.column("exec_pose")[i].as_py()),
        success=bool(table.column("success")[i].as_py()),
        fail_mode=str(table.column("fail_mode")[i].as_py()),
        ttp_s=float(table.column("ttp_s")[i].as_py()),
        pose_resid_mm=float(table.column("pose_resid_mm")[i].as_py()),
        width_resid_mm=float(table.column("width_resid_mm")[i].as_py()),
        grip_force_mA=float(table.column("grip_force_mA")[i].as_py()),
        pickup_anchor=str(table.column("pickup_anchor")[i].as_py()),
    )


def _ensure_schema(table: "pa.Table") -> "pa.Table":
    """Add v2 training columns to older replay buffers with neutral defaults."""
    if table.num_rows == 0:
        return table
    n = table.num_rows
    cols = set(table.column_names)
    additions = {}
    if "grasp_px_yx" not in cols:
        additions["grasp_px_yx"] = pa.array([[150.0, 150.0]] * n)
    if "grasp_angle_rad" not in cols:
        additions["grasp_angle_rad"] = pa.array([float("nan")] * n, type=pa.float32())
    if "grasp_width_px" not in cols:
        additions["grasp_width_px"] = pa.array([float("nan")] * n, type=pa.float32())
    if "crop_label" not in cols:
        additions["crop_label"] = pa.array(["unknown"] * n, type=pa.string())
    if "crop_origin_yx" not in cols:
        additions["crop_origin_yx"] = pa.array([[0, 0]] * n)
    for name, arr in additions.items():
        table = table.append_column(name, arr)
    return table


def _arr_to_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a.astype(np.float32, copy=False), allow_pickle=False)
    return buf.getvalue()


def _bytes_to_arr(b: bytes) -> np.ndarray:
    return np.load(io.BytesIO(b), allow_pickle=False)
