from typing import Any, Dict
import numba as nb
import numpy as np
from skrobot.sdf import BoxSDF, CylinderSDF, GridSDF, SphereSDF, UnionSDF
from .common import compute_tendon_length, extract_gridsdf_bspline_data

SDF_GRID = 0
SDF_SPHERE = 1
SDF_BOX = 2
SDF_CYLINDER = 3


@nb.njit(fastmath=True)
def _bspline_basis_1d(t):
    t2 = t * t
    t3 = t2 * t
    omt = 1.0 - t
    omt2 = omt * omt
    omt3 = omt2 * omt

    w0 = (omt3 / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0)
    w1 = (-0.5 * omt2, 1.5 * t2 - 2.0 * t, -1.5 * t2 + t + 0.5, 0.5 * t2)
    w2 = (omt, 3.0 * t - 2.0, -3.0 * t + 1.0, t)
    return w0, w1, w2


@nb.njit(fastmath=True)
def _eval_grid_inside_single(px, py, pz, coeffs, origin, shape, inv_pitch, inv_pitch2):
    ux = (px - origin[0]) * inv_pitch
    uy = (py - origin[1]) * inv_pitch
    uz = (pz - origin[2]) * inv_pitch

    bx = min(max(int(np.floor(ux)), 1), shape[0] - 3)
    by = min(max(int(np.floor(uy)), 1), shape[1] - 3)
    bz = min(max(int(np.floor(uz)), 1), shape[2] - 3)

    tx = min(max(ux - bx, 0.0), 1.0)
    ty = min(max(uy - by, 0.0), 1.0)
    tz = min(max(uz - bz, 0.0), 1.0)

    wx0, wx1, wx2 = _bspline_basis_1d(tx)
    wy0, wy1, wy2 = _bspline_basis_1d(ty)
    wz0, wz1, wz2 = _bspline_basis_1d(tz)

    d = 0.0
    gx = gy = gz = 0.0
    hxx = hyy = hzz = hxy = hxz = hyz = 0.0

    for i in range(4):
        ix = bx - 1 + i
        x0, x1, x2 = wx0[i], wx1[i], wx2[i]
        for j in range(4):
            iy = by - 1 + j
            y0, y1, y2 = wy0[j], wy1[j], wy2[j]

            x0y0 = x0 * y0
            x1y0 = x1 * y0
            x0y1 = x0 * y1
            x2y0 = x2 * y0
            x0y2 = x0 * y2
            x1y1 = x1 * y1

            for k in range(4):
                c = coeffs[ix, iy, bz - 1 + k]
                z0, z1, z2 = wz0[k], wz1[k], wz2[k]

                d += c * x0y0 * z0
                gx += c * x1y0 * z0
                gy += c * x0y1 * z0
                gz += c * x0y0 * z1

                hxx += c * x2y0 * z0
                hyy += c * x0y2 * z0
                hzz += c * x0y0 * z2
                hxy += c * x1y1 * z0
                hxz += c * x1y0 * z1
                hyz += c * x0y1 * z1

    g = np.empty(3)
    g[0] = gx * inv_pitch
    g[1] = gy * inv_pitch
    g[2] = gz * inv_pitch

    H = np.empty((3, 3))
    H[0, 0] = hxx * inv_pitch2
    H[1, 1] = hyy * inv_pitch2
    H[2, 2] = hzz * inv_pitch2
    H[0, 1] = H[1, 0] = hxy * inv_pitch2
    H[0, 2] = H[2, 0] = hxz * inv_pitch2
    H[1, 2] = H[2, 1] = hyz * inv_pitch2

    return d, g, H


@nb.njit(fastmath=True)
def _eval_grid_single(px, py, pz, coeffs, origin, max_bound, shape, inv_pitch, inv_pitch2):
    if (
        origin[0] <= px <= max_bound[0]
        and origin[1] <= py <= max_bound[1]
        and origin[2] <= pz <= max_bound[2]
    ):
        return _eval_grid_inside_single(px, py, pz, coeffs, origin, shape, inv_pitch, inv_pitch2)

    cx = min(max(px, origin[0]), max_bound[0])
    cy = min(max(py, origin[1]), max_bound[1])
    cz = min(max(pz, origin[2]), max_bound[2])

    dx = px - cx
    dy = py - cy
    dz = pz - cz
    dist_ext = np.sqrt(dx * dx + dy * dy + dz * dz)

    d_bnd, g_bnd, _ = _eval_grid_inside_single(
        cx, cy, cz, coeffs, origin, shape, inv_pitch, inv_pitch2
    )
    d = d_bnd + dist_ext

    g = np.empty(3)
    H = np.zeros((3, 3))
    if dist_ext > 1e-12:
        inv_dist = 1.0 / dist_ext
        ux = dx * inv_dist
        uy = dy * inv_dist
        uz = dz * inv_dist
        g[0], g[1], g[2] = ux, uy, uz

        H[0, 0] = (1.0 - ux * ux) * inv_dist
        H[1, 1] = (1.0 - uy * uy) * inv_dist
        H[2, 2] = (1.0 - uz * uz) * inv_dist
        H[0, 1] = H[1, 0] = (-ux * uy) * inv_dist
        H[0, 2] = H[2, 0] = (-ux * uz) * inv_dist
        H[1, 2] = H[2, 1] = (-uy * uz) * inv_dist
    else:
        g[0], g[1], g[2] = g_bnd[0], g_bnd[1], g_bnd[2]

    return d, g, H


@nb.njit(fastmath=True)
def _eval_primitive_world_single(
    wx, wy, wz,
    sdf_type, params, t_vec, R_mat,
    grid_coeffs, grid_origin, grid_max_bound, grid_shape, grid_inv_pitch, grid_inv_pitch2
):
    dx = wx - t_vec[0]
    dy = wy - t_vec[1]
    dz = wz - t_vec[2]

    px = dx * R_mat[0, 0] + dy * R_mat[1, 0] + dz * R_mat[2, 0]
    py = dx * R_mat[0, 1] + dy * R_mat[1, 1] + dz * R_mat[2, 1]
    pz = dx * R_mat[0, 2] + dy * R_mat[1, 2] + dz * R_mat[2, 2]

    d = 0.0
    g_loc = np.zeros(3)
    H_loc = np.zeros((3, 3))

    if sdf_type == SDF_GRID:
        d, g_loc, H_loc = _eval_grid_single(
            px, py, pz,
            grid_coeffs, grid_origin, grid_max_bound,
            grid_shape, grid_inv_pitch, grid_inv_pitch2
        )

    elif sdf_type == SDF_SPHERE:
        r = params[0]
        norm = np.sqrt(px * px + py * py + pz * pz)
        d = norm - r
        if norm > 1e-12:
            inv_n = 1.0 / norm
            ux, uy, uz = px * inv_n, py * inv_n, pz * inv_n
            g_loc[0], g_loc[1], g_loc[2] = ux, uy, uz
            H_loc[0, 0] = (1.0 - ux * ux) * inv_n
            H_loc[1, 1] = (1.0 - uy * uy) * inv_n
            H_loc[2, 2] = (1.0 - uz * uz) * inv_n
            H_loc[0, 1] = H_loc[1, 0] = (-ux * uy) * inv_n
            H_loc[0, 2] = H_loc[2, 0] = (-ux * uz) * inv_n
            H_loc[1, 2] = H_loc[2, 1] = (-uy * uz) * inv_n

    elif sdf_type == SDF_BOX:
        hx, hy, hz, r = params[0], params[1], params[2], params[3]
        sx = 1.0 if px >= 0.0 else -1.0
        sy = 1.0 if py >= 0.0 else -1.0
        sz = 1.0 if pz >= 0.0 else -1.0

        qx = abs(px) - hx
        qy = abs(py) - hy
        qz = abs(pz) - hz

        qpx = max(qx, 0.0)
        qpy = max(qy, 0.0)
        qpz = max(qz, 0.0)
        ed = np.sqrt(qpx * qpx + qpy * qpy + qpz * qpz)

        if ed > 1e-12:
            d = ed - r
            inv_ed = 1.0 / ed
            ux, uy, uz = qpx * inv_ed, qpy * inv_ed, qpz * inv_ed
            g_loc[0], g_loc[1], g_loc[2] = sx * ux, sy * uy, sz * uz

            ax = 1.0 if qx > 0.0 else 0.0
            ay = 1.0 if qy > 0.0 else 0.0
            az = 1.0 if qz > 0.0 else 0.0

            H_loc[0, 0] = (ax - ux * ux) * inv_ed
            H_loc[1, 1] = (ay - uy * uy) * inv_ed
            H_loc[2, 2] = (az - uz * uz) * inv_ed
            H_loc[0, 1] = H_loc[1, 0] = (-ux * uy) * inv_ed
            H_loc[0, 2] = H_loc[2, 0] = (-ux * uz) * inv_ed
            H_loc[1, 2] = H_loc[2, 1] = (-uy * uz) * inv_ed
        else:
            if qx >= qy and qx >= qz:
                d = qx - r
                g_loc[0] = sx
            elif qy >= qx and qy >= qz:
                d = qy - r
                g_loc[1] = sy
            else:
                d = qz - r
                g_loc[2] = sz

    elif sdf_type == SDF_CYLINDER:
        r, half_h = params[0], params[1]
        rho = np.hypot(px, py)
        d_xy = rho - r
        d_z = abs(pz) - half_h
        if d_xy >= d_z:
            d = d_xy
            if rho > 1e-12:
                inv_r = 1.0 / rho
                inv_r3 = inv_r * inv_r * inv_r
                g_loc[0] = px * inv_r
                g_loc[1] = py * inv_r
                H_loc[0, 0] = (py * py) * inv_r3
                H_loc[0, 1] = H_loc[1, 0] = -(px * py) * inv_r3
                H_loc[1, 1] = (px * px) * inv_r3
        else:
            d = d_z
            g_loc[2] = 1.0 if pz >= 0.0 else -1.0

    g_w = np.empty(3)
    for i in range(3):
        g_w[i] = R_mat[i, 0] * g_loc[0] + R_mat[i, 1] * g_loc[1] + R_mat[i, 2] * g_loc[2]

    tmp = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            tmp[i, j] = R_mat[i, 0] * H_loc[0, j] + R_mat[i, 1] * H_loc[1, j] + R_mat[i, 2] * H_loc[2, j]

    H_w = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            H_w[i, j] = tmp[i, 0] * R_mat[j, 0] + tmp[i, 1] * R_mat[j, 1] + tmp[i, 2] * R_mat[j, 2]

    return d, g_w, H_w


@nb.njit(fastmath=True)
def _eval_union_world_single(
    wx, wy, wz, smooth_k,
    types, params, t_vecs, R_mats, grid_indices,
    grids_coeffs, grids_origin, grids_max_bound, grids_shape, grids_inv_pitch, grids_inv_pitch2
):
    n_sdfs = types.shape[0]
    g_idx0 = grid_indices[0]
    d, g, H = _eval_primitive_world_single(
        wx, wy, wz,
        types[0], params[0], t_vecs[0], R_mats[0],
        grids_coeffs[g_idx0], grids_origin[g_idx0], grids_max_bound[g_idx0],
        grids_shape[g_idx0], grids_inv_pitch[g_idx0], grids_inv_pitch2[g_idx0]
    )

    for idx in range(1, n_sdfs):
        g_idx = grid_indices[idx]
        d2, g2, H2 = _eval_primitive_world_single(
            wx, wy, wz,
            types[idx], params[idx], t_vecs[idx], R_mats[idx],
            grids_coeffs[g_idx], grids_origin[g_idx], grids_max_bound[g_idx],
            grids_shape[g_idx], grids_inv_pitch[g_idx], grids_inv_pitch2[g_idx]
        )

        if smooth_k > 0.0:
            diff = d - d2
            abs_diff = abs(diff)
            if d2 < d:
                d_base, g_base, H_base = d2, g2, H2
            else:
                d_base, g_base, H_base = d, g, H

            if abs_diff < smooth_k:
                h = (smooth_k - abs_diff) / smooth_k
                d = d_base - (h * h * h) * smooth_k / 6.0

                w1 = 0.5 * (1.0 - diff / smooth_k)
                w2 = 1.0 - w1
                inv_2k = 0.5 / smooth_k

                g_new = np.empty(3)
                H_new = np.empty((3, 3))
                dg = np.empty(3)
                for a in range(3):
                    dg[a] = g[a] - g2[a]
                    g_new[a] = w1 * g[a] + w2 * g2[a]

                for a in range(3):
                    for b in range(3):
                        H_new[a, b] = w1 * H[a, b] + w2 * H2[a, b] - inv_2k * dg[a] * dg[b]

                g = g_new
                H = H_new
            else:
                d, g, H = d_base, g_base, H_base
        else:
            if d2 < d:
                d, g, H = d2, g2, H2

    return d, g, H


@nb.njit(fastmath=True)
def _solve_3x3_inplace(A, b, out_x):
    a00, a01, a02 = A[0, 0], A[0, 1], A[0, 2]
    a10, a11, a12 = A[1, 0], A[1, 1], A[1, 2]
    a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    det = a00 * c00 + a10 * c01 + a20 * c02
    inv_det = 1.0 / det

    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12

    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10

    b0, b1, b2 = b[0], b[1], b[2]
    out_x[0] = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
    out_x[1] = (c10 * b0 + c11 * b1 + c12 * b2) * inv_det
    out_x[2] = (c20 * b0 + c21 * b1 + c22 * b2) * inv_det


@nb.njit(fastmath=True)
def _solve_3x3_mat_inplace(A, B, out_X):
    a00, a01, a02 = A[0, 0], A[0, 1], A[0, 2]
    a10, a11, a12 = A[1, 0], A[1, 1], A[1, 2]
    a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2]

    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    det = a00 * c00 + a10 * c01 + a20 * c02
    inv_det = 1.0 / det

    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12

    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10

    for col in range(3):
        b0, b1, b2 = B[0, col], B[1, col], B[2, col]
        out_X[0, col] = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        out_X[1, col] = (c10 * b0 + c11 * b1 + c12 * b2) * inv_det
        out_X[2, col] = (c20 * b0 + c21 * b1 + c22 * b2) * inv_det


@nb.njit(fastmath=True)
def solve_block_tridiagonal_numba(k_line, B_diag, rhs, c_star, d_star, x_out):
    m = B_diag.shape[0]
    neg_k_I = np.zeros((3, 3))
    neg_k_I[0, 0] = -k_line
    neg_k_I[1, 1] = -k_line
    neg_k_I[2, 2] = -k_line

    _solve_3x3_mat_inplace(B_diag[0], neg_k_I, c_star[0])
    _solve_3x3_inplace(B_diag[0], rhs[0], d_star[0])

    denom = np.empty((3, 3))
    rhs_mod = np.empty(3)

    for i in range(1, m):
        for r in range(3):
            for c in range(3):
                denom[r, c] = B_diag[i, r, c] + k_line * c_star[i - 1, r, c]
            rhs_mod[r] = rhs[i, r] + k_line * d_star[i - 1, r]

        if i < m - 1:
            _solve_3x3_mat_inplace(denom, neg_k_I, c_star[i])
        _solve_3x3_inplace(denom, rhs_mod, d_star[i])

    for r in range(3):
        x_out[m - 1, r] = d_star[m - 1, r]

    for i in range(m - 2, -1, -1):
        for r in range(3):
            val = d_star[i, r]
            for c in range(3):
                val -= c_star[i, r, c] * x_out[i + 1, c]
            x_out[i, r] = val


@nb.njit(fastmath=True)
def _compute_forces_and_jacobian_numba(
    X, p_start, p_end, k_line, k_contact, damping,
    f_out, B_diag_out, smooth_k,
    types, params, t_vecs, R_mats, grid_indices,
    grids_coeffs, grids_origin, grids_max_bound, grids_shape, grids_inv_pitch, grids_inv_pitch2
):
    m = X.shape[0]
    base_d = damping + 2.0 * k_line
    f_sq_sum = 0.0

    for i in range(m):
        xm1 = p_start if i == 0 else X[i - 1]
        x0 = X[i]
        xp1 = p_end if i == m - 1 else X[i + 1]

        d, n, H = _eval_union_world_single(
            x0[0], x0[1], x0[2], smooth_k,
            types, params, t_vecs, R_mats, grid_indices,
            grids_coeffs, grids_origin, grids_max_bound, grids_shape, grids_inv_pitch, grids_inv_pitch2
        )

        for r in range(3):
            for c in range(3):
                B_diag_out[i, r, c] = base_d if r == c else 0.0

        in_contact = d < 0.0
        for r in range(3):
            f_val = k_line * (xp1[r] - 2.0 * x0[r] + xm1[r])
            if in_contact:
                f_val += -k_contact * d * n[r]
                for c in range(3):
                    nabla_fc_rc = -k_contact * (n[r] * n[c] + d * H[r, c])
                    B_diag_out[i, r, c] -= nabla_fc_rc
            f_out[i, r] = f_val
            f_sq_sum += f_val * f_val

    return np.sqrt(f_sq_sum)


@nb.njit(fastmath=True)
def solve_tendon_newton_numba(
    x0_flat, p_start, p_end, m, k_line, k_contact, damping, l_tol, max_iter,
    smooth_k, types, params, t_vecs, R_mats, grid_indices,
    grids_coeffs, grids_origin, grids_max_bound, grids_shape, grids_inv_pitch, grids_inv_pitch2
):
    X = x0_flat.reshape((m, 3)).copy()

    l_est = 0.0
    for i in range(m + 1):
        pt_a = p_start if i == 0 else X[i - 1]
        pt_b = p_end if i == m else X[i]
        dx = pt_b[0] - pt_a[0]
        dy = pt_b[1] - pt_a[1]
        dz = pt_b[2] - pt_a[2]
        l_est += np.sqrt(dx * dx + dy * dy + dz * dz)

    f_tol = (k_line * max(l_est, 1e-6) / np.sqrt(float(m))) * l_tol

    f = np.empty((m, 3))
    B_diag = np.empty((m, 3, 3))
    f_cand = np.empty((m, 3))
    B_diag_cand = np.empty((m, 3, 3))
    X_cand = np.empty((m, 3))
    delta_X = np.empty((m, 3))
    c_star = np.empty((m, 3, 3))
    d_star = np.empty((m, 3))

    f_norm = _compute_forces_and_jacobian_numba(
        X, p_start, p_end, k_line, k_contact, damping,
        f, B_diag, smooth_k,
        types, params, t_vecs, R_mats, grid_indices,
        grids_coeffs, grids_origin, grids_max_bound, grids_shape, grids_inv_pitch, grids_inv_pitch2
    )

    it = 0
    for it in range(1, max_iter + 1):
        if f_norm < f_tol:
            break

        solve_block_tridiagonal_numba(k_line, B_diag, f, c_star, d_star, delta_X)

        alpha = 1.0
        f_cand_norm = f_norm
        for _ in range(10):
            for i in range(m):
                X_cand[i, 0] = X[i, 0] + alpha * delta_X[i, 0]
                X_cand[i, 1] = X[i, 1] + alpha * delta_X[i, 1]
                X_cand[i, 2] = X[i, 2] + alpha * delta_X[i, 2]

            f_cand_norm = _compute_forces_and_jacobian_numba(
                X_cand, p_start, p_end, k_line, k_contact, damping,
                f_cand, B_diag_cand, smooth_k,
                types, params, t_vecs, R_mats, grid_indices,
                grids_coeffs, grids_origin, grids_max_bound, grids_shape, grids_inv_pitch, grids_inv_pitch2
            )

            if f_cand_norm <= f_norm * 1.05 or alpha < 1e-3:
                break
            alpha *= 0.5

        X, X_cand = X_cand, X
        f, f_cand = f_cand, f
        B_diag, B_diag_cand = B_diag_cand, B_diag
        f_norm = f_cand_norm

    return X.reshape(m * 3), it, f_norm


class NumbaSDFBundle:
    """Flattened, JIT-friendly SDF structure with zero-recompilation pose updates."""

    def __init__(self, sdf_obj, box_corner_radius: float = 0.0, smooth_union_k: float = 0.0):
        self.box_corner_radius = float(box_corner_radius)
        self.smooth_union_k = float(smooth_union_k) if smooth_union_k is not None else 0.0

        self._sdf_objs = []
        self._flatten_sdf(sdf_obj)

        n = len(self._sdf_objs)
        self.types = np.zeros(n, dtype=np.int64)
        self.params = np.zeros((n, 4), dtype=np.float64)
        self.t_vecs = np.zeros((n, 3), dtype=np.float64)
        self.R_mats = np.zeros((n, 3, 3), dtype=np.float64)
        self.grid_indices = np.zeros(n, dtype=np.int64)

        grid_list = []
        for idx, obj in enumerate(self._sdf_objs):
            if isinstance(obj, GridSDF):
                self.types[idx] = SDF_GRID
                self.grid_indices[idx] = len(grid_list)
                grid_list.append(extract_gridsdf_bspline_data(obj))
            elif isinstance(obj, SphereSDF):
                self.types[idx] = SDF_SPHERE
                self.params[idx, 0] = float(getattr(obj, "_radius", getattr(obj, "radius", 0.0)))
            elif isinstance(obj, BoxSDF):
                self.types[idx] = SDF_BOX
                width = getattr(obj, "_width", getattr(obj, "width", None))
                half_ext = np.asarray(width, dtype=np.float64) / 2.0
                if self.box_corner_radius > 0.0:
                    half_ext = np.maximum(half_ext - self.box_corner_radius, 1e-6)
                self.params[idx, :3] = half_ext
                self.params[idx, 3] = self.box_corner_radius
            elif isinstance(obj, CylinderSDF):
                self.types[idx] = SDF_CYLINDER
                self.params[idx, 0] = float(getattr(obj, "_radius", getattr(obj, "radius", 0.0)))
                self.params[idx, 1] = float(getattr(obj, "_height", getattr(obj, "height", 0.0))) / 2.0
            else:
                raise NotImplementedError(f"Unsupported SDF class: {type(obj)}")

        if len(grid_list) == 0:
            dummy_coeffs = np.zeros((4, 4, 4), dtype=np.float64)
            grid_list.append((
                dummy_coeffs,
                np.zeros(3, dtype=np.float64),
                np.zeros(3, dtype=np.float64),
                np.array([4, 4, 4], dtype=np.int64),
                1.0,
                1.0,
            ))

        self.grids_coeffs = tuple(g[0] for g in grid_list)
        self.grids_origin = tuple(g[1] for g in grid_list)
        self.grids_max_bound = tuple(g[2] for g in grid_list)
        self.grids_shape = tuple(g[3] for g in grid_list)
        self.grids_inv_pitch = tuple(g[4] for g in grid_list)
        self.grids_inv_pitch2 = tuple(g[5] for g in grid_list)

        self.update_poses()

    def _flatten_sdf(self, obj) -> None:
        if isinstance(obj, UnionSDF):
            for sub in obj.sdf_list:
                self._flatten_sdf(sub)
        else:
            self._sdf_objs.append(obj)

    def update_poses(self) -> None:
        for idx, obj in enumerate(self._sdf_objs):
            coords = getattr(obj, "coords", None)
            if callable(coords):
                coords = coords()
            if coords is None:
                self.t_vecs[idx] = 0.0
                self.R_mats[idx] = np.eye(3)
            else:
                self.t_vecs[idx] = coords.worldpos()
                self.R_mats[idx] = coords.worldrot()


class NumbaTendonSolver:
    """Numba-accelerated damped Newton solver matching NumpyTendonSolver's interface."""

    def __init__(
        self,
        sdf_obj,
        m: int,
        k_line: float = 1.0,
        k_contact: float = 10.0,
        damping: float = None,
        l_tol: float = 1e-8,
        max_iter: int = 200,
        box_corner_radius: float = 0.0,
        smooth_union_k: float = 0.0,
    ):
        self.m = int(m)
        self.k_line = float(k_line)
        self.k_contact = float(k_contact)
        self.damping = float(damping) if damping is not None else 10.0 * self.k_line / (self.m ** 2)
        self.l_tol = float(l_tol)
        self.max_iter = int(max_iter)
        self.sdf_bundle = NumbaSDFBundle(
            sdf_obj=sdf_obj,
            box_corner_radius=box_corner_radius,
            smooth_union_k=smooth_union_k,
        )

    def update_poses(self) -> None:
        self.sdf_bundle.update_poses()

    def solve(self, x0: np.ndarray, p_start: np.ndarray, p_end: np.ndarray) -> Dict[str, Any]:
        x0_c = np.ascontiguousarray(x0, dtype=np.float64).reshape(-1)
        p_s = np.ascontiguousarray(p_start, dtype=np.float64).reshape(3)
        p_e = np.ascontiguousarray(p_end, dtype=np.float64).reshape(3)

        x_opt, it, f_norm = solve_tendon_newton_numba(
            x0_c,
            p_s,
            p_e,
            self.m,
            self.k_line,
            self.k_contact,
            self.damping,
            self.l_tol,
            self.max_iter,
            self.sdf_bundle.smooth_union_k,
            self.sdf_bundle.types,
            self.sdf_bundle.params,
            self.sdf_bundle.t_vecs,
            self.sdf_bundle.R_mats,
            self.sdf_bundle.grid_indices,
            self.sdf_bundle.grids_coeffs,
            self.sdf_bundle.grids_origin,
            self.sdf_bundle.grids_max_bound,
            self.sdf_bundle.grids_shape,
            self.sdf_bundle.grids_inv_pitch,
            self.sdf_bundle.grids_inv_pitch2,
        )

        full_points = np.vstack([p_s, x_opt.reshape(self.m, 3), p_e])
        return {
            "x": x_opt,
            "points": full_points,
            "curved": compute_tendon_length(full_points),
            "straight": float(np.linalg.norm(p_e - p_s)),
            "iter": int(it),
            "f_norm": float(f_norm),
        }