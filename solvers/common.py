from typing import Tuple
import numpy as np
from scipy.ndimage import spline_filter


def split_with_remainder_at_end(total: int, n_parts: int) -> np.ndarray:
    """Split an integer total into n_parts, adding any remainder to the last part."""
    base = total // n_parts
    remainder = total % n_parts
    parts = np.full(n_parts, base, dtype=int)
    parts[-1] += remainder
    return parts


def divide_segment_with_waypoints(points: np.ndarray, divisions: np.ndarray) -> np.ndarray:
    """Linearly interpolate waypoints according to per-segment division counts."""
    if len(divisions) != len(points) - 1:
        raise ValueError("len(divisions) must be equal to len(points) - 1.")
    all_points = []
    for i in range(len(divisions)):
        start = np.asarray(points[i], dtype=np.float64)
        end = np.asarray(points[i + 1], dtype=np.float64)
        n = int(divisions[i])
        segment = np.linspace(start, end, n + 1)
        if i != 0:
            segment = segment[1:]
        all_points.append(segment)
    return np.vstack(all_points)


def compute_tendon_length(points: np.ndarray) -> float:
    """Compute total polyline arc length of a (N, 3) node array."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def solve_block_tridiagonal(
    A_sub: np.ndarray, B_diag: np.ndarray, C_sup: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """O(m) Block Thomas algorithm for 3x3 block-tridiagonal linear systems."""
    m = B_diag.shape[0]
    c_star = np.zeros((m, 3, 3), dtype=np.float64)
    d_star = np.zeros((m, 3), dtype=np.float64)

    c_star[0] = np.linalg.solve(B_diag[0], C_sup[0])
    d_star[0] = np.linalg.solve(B_diag[0], rhs[0])

    for i in range(1, m):
        denom = B_diag[i] - A_sub[i] @ c_star[i - 1]
        if i < m - 1:
            c_star[i] = np.linalg.solve(denom, C_sup[i])
        d_star[i] = np.linalg.solve(denom, rhs[i] - A_sub[i] @ d_star[i - 1])

    x = np.zeros((m, 3), dtype=np.float64)
    x[-1] = d_star[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] @ x[i + 1]

    return x


def extract_gridsdf_bspline_data(
    sdf_obj,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Extract grid metadata and precompute C^2 cubic B-spline coefficients for GridSDF."""
    origin = None
    for attr in ("origin", "_origin"):
        if hasattr(sdf_obj, attr) and getattr(sdf_obj, attr) is not None:
            origin = np.asarray(getattr(sdf_obj, attr), dtype=np.float64)
            break

    pitch = None
    for attr in ("resolution", "_resolution", "pitch", "_pitch"):
        if hasattr(sdf_obj, attr) and getattr(sdf_obj, attr) is not None:
            pitch = float(getattr(sdf_obj, attr))
            break

    grid = None
    for attr in ("_data", "data", "sdf_data", "_sdf_data", "sdf_grid", "_sdf_grid"):
        if hasattr(sdf_obj, attr) and getattr(sdf_obj, attr) is not None:
            grid = np.asarray(getattr(sdf_obj, attr), dtype=np.float64)
            break

    if origin is None or pitch is None or grid is None or grid.ndim != 3:
        raise ValueError("Invalid or incomplete 3D voxel grid attributes in GridSDF.")

    shape = np.array(grid.shape, dtype=np.int64)
    max_bound = origin + (shape - 1) * pitch
    coeffs = np.ascontiguousarray(spline_filter(grid, order=3, mode="nearest"), dtype=np.float64)
    inv_pitch = 1.0 / pitch
    inv_pitch2 = inv_pitch * inv_pitch

    return coeffs, origin, max_bound, shape, inv_pitch, inv_pitch2