from typing import Any, Dict, List
import numpy as np
from skrobot.sdf import BoxSDF, CylinderSDF, GridSDF, SphereSDF, UnionSDF
from .common import (
    compute_tendon_length,
    extract_gridsdf_bspline_data,
    solve_block_tridiagonal,
)


def _cubic_bspline_weights(t: np.ndarray):
    """Evaluate uniform cubic B-spline basis values and 1st/2nd derivatives on [0, 1)."""
    t2 = t * t
    t3 = t2 * t
    one_m_t = 1.0 - t
    one_m_t2 = one_m_t * one_m_t
    one_m_t3 = one_m_t2 * one_m_t

    w0 = np.empty((t.shape[0], 4), dtype=np.float64)
    w0[:, 0] = one_m_t3 / 6.0
    w0[:, 1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w0[:, 2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w0[:, 3] = t3 / 6.0

    w1 = np.empty((t.shape[0], 4), dtype=np.float64)
    w1[:, 0] = -0.5 * one_m_t2
    w1[:, 1] = 1.5 * t2 - 2.0 * t
    w1[:, 2] = -1.5 * t2 + t + 0.5
    w1[:, 3] = 0.5 * t2

    w2 = np.empty((t.shape[0], 4), dtype=np.float64)
    w2[:, 0] = one_m_t
    w2[:, 1] = 3.0 * t - 2.0
    w2[:, 2] = -3.0 * t + 1.0
    w2[:, 3] = t

    return w0, w1, w2


def _build_gridsdf_evaluator(sdf_obj):
    """Build a C^2-continuous cubic B-spline evaluator for GridSDF in its local frame."""
    coeffs, origin, max_bound, shape, inv_pitch, inv_pitch2 = extract_gridsdf_bspline_data(sdf_obj)
    offsets = np.array([-1, 0, 1, 2], dtype=int)

    def eval_grid(P: np.ndarray):
        m = P.shape[0]
        d = np.zeros(m, dtype=np.float64)
        g = np.zeros((m, 3), dtype=np.float64)
        H = np.zeros((m, 3, 3), dtype=np.float64)

        in_box = np.all((P >= origin[None, :]) & (P <= max_bound[None, :]), axis=1)

        if np.any(in_box):
            P_in = P[in_box]
            u = (P_in - origin[None, :]) * inv_pitch

            base = np.floor(u).astype(int)
            base = np.clip(base, 1, shape[None, :] - 3)
            t = np.clip(u - base, 0.0, 1.0)

            wx0, wx1, wx2 = _cubic_bspline_weights(t[:, 0])
            wy0, wy1, wy2 = _cubic_bspline_weights(t[:, 1])
            wz0, wz1, wz2 = _cubic_bspline_weights(t[:, 2])

            ix = base[:, 0:1] + offsets[None, :]
            iy = base[:, 1:2] + offsets[None, :]
            iz = base[:, 2:3] + offsets[None, :]
            patch = coeffs[ix[:, :, None, None], iy[:, None, :, None], iz[:, None, None, :]]

            d[in_box] = np.einsum("nijk,ni,nj,nk->n", patch, wx0, wy0, wz0)

            g[in_box, 0] = np.einsum("nijk,ni,nj,nk->n", patch, wx1, wy0, wz0) * inv_pitch
            g[in_box, 1] = np.einsum("nijk,ni,nj,nk->n", patch, wx0, wy1, wz0) * inv_pitch
            g[in_box, 2] = np.einsum("nijk,ni,nj,nk->n", patch, wx0, wy0, wz1) * inv_pitch

            hxx = np.einsum("nijk,ni,nj,nk->n", patch, wx2, wy0, wz0) * inv_pitch2
            hyy = np.einsum("nijk,ni,nj,nk->n", patch, wx0, wy2, wz0) * inv_pitch2
            hzz = np.einsum("nijk,ni,nj,nk->n", patch, wx0, wy0, wz2) * inv_pitch2
            hxy = np.einsum("nijk,ni,nj,nk->n", patch, wx1, wy1, wz0) * inv_pitch2
            hxz = np.einsum("nijk,ni,nj,nk->n", patch, wx1, wy0, wz1) * inv_pitch2
            hyz = np.einsum("nijk,ni,nj,nk->n", patch, wx0, wy1, wz1) * inv_pitch2

            H_in = np.zeros((P_in.shape[0], 3, 3), dtype=np.float64)
            H_in[:, 0, 0] = hxx
            H_in[:, 1, 1] = hyy
            H_in[:, 2, 2] = hzz
            H_in[:, 0, 1] = H_in[:, 1, 0] = hxy
            H_in[:, 0, 2] = H_in[:, 2, 0] = hxz
            H_in[:, 1, 2] = H_in[:, 2, 1] = hyz
            H[in_box] = H_in

        out_box = ~in_box
        if np.any(out_box):
            P_out = P[out_box]
            P_clamped = np.clip(P_out, origin[None, :], max_bound[None, :])
            diff = P_out - P_clamped
            dist_ext = np.linalg.norm(diff, axis=1)

            d_bnd, g_bnd, _ = eval_grid(P_clamped)
            d[out_box] = d_bnd + dist_ext

            valid = dist_ext > 1e-12
            if np.any(valid):
                u_ext = diff[valid] / dist_ext[valid, None]
                g_out = g_bnd.copy()
                g_out[valid] = u_ext
                g[out_box] = g_out

                I3 = np.eye(3)[None, :, :]
                uuT = u_ext[:, :, None] * u_ext[:, None, :]
                H_out = np.zeros((P_out.shape[0], 3, 3), dtype=np.float64)
                H_out[valid] = (I3 - uuT) / dist_ext[valid, None, None]
                H[out_box] = H_out
            else:
                g[out_box] = g_bnd

        return d, g, H

    return eval_grid


class NumpySDFBundle:
    """Vectorized NumPy SDF evaluator supporting dynamic pose updates without re-compiling."""

    def __init__(self, sdf_obj, box_corner_radius: float = 0.0, smooth_union_k: float = 0.0):
        self.box_corner_radius = float(box_corner_radius)
        self.smooth_union_k = float(smooth_union_k) if smooth_union_k is not None else 0.0

        self._sdf_objs: List[Any] = []
        self._local_funcs = []
        self._t_vecs: List[np.ndarray] = []
        self._R_mats: List[np.ndarray] = []

        self._flatten_sdf(sdf_obj)
        for obj in self._sdf_objs:
            self._local_funcs.append(self._build_local_evaluator(obj))
            self._t_vecs.append(np.zeros(3, dtype=np.float64))
            self._R_mats.append(np.eye(3, dtype=np.float64))

        self.update_poses()

    def _flatten_sdf(self, obj) -> None:
        if isinstance(obj, UnionSDF):
            for sub in obj.sdf_list:
                self._flatten_sdf(sub)
        else:
            self._sdf_objs.append(obj)

    def _build_local_evaluator(self, sdf_obj):
        if isinstance(sdf_obj, CylinderSDF):
            r = float(getattr(sdf_obj, "_radius", getattr(sdf_obj, "radius", None)))
            half_h = float(getattr(sdf_obj, "_height", getattr(sdf_obj, "height", None))) / 2.0

            def eval_cylinder(P: np.ndarray):
                m = P.shape[0]
                x, y, z = P[:, 0], P[:, 1], P[:, 2]
                rho = np.hypot(x, y)
                d_xy = rho - r
                d_z = np.abs(z) - half_h

                use_xy = d_xy >= d_z
                d = np.where(use_xy, d_xy, d_z)
                g = np.zeros((m, 3), dtype=np.float64)
                H = np.zeros((m, 3, 3), dtype=np.float64)

                valid_rho = use_xy & (rho > 1e-12)
                if np.any(valid_rho):
                    xv = x[valid_rho]
                    yv = y[valid_rho]
                    inv_r = 1.0 / rho[valid_rho]
                    inv_r3 = inv_r ** 3
                    g[valid_rho, 0] = xv * inv_r
                    g[valid_rho, 1] = yv * inv_r
                    H[valid_rho, 0, 0] = (yv * yv) * inv_r3
                    H[valid_rho, 0, 1] = -(xv * yv) * inv_r3
                    H[valid_rho, 1, 0] = H[valid_rho, 0, 1]
                    H[valid_rho, 1, 1] = (xv * xv) * inv_r3

                cap_mask = ~use_xy
                if np.any(cap_mask):
                    g[cap_mask, 2] = np.where(z[cap_mask] >= 0.0, 1.0, -1.0)

                return d, g, H

            return eval_cylinder

        elif isinstance(sdf_obj, BoxSDF):
            width = getattr(sdf_obj, "_width", getattr(sdf_obj, "width", None))
            half_ext = np.asarray(width, dtype=np.float64) / 2.0
            r = self.box_corner_radius
            if r > 0.0:
                half_ext = np.maximum(half_ext - r, 1e-6)

            def eval_box(P: np.ndarray):
                m = P.shape[0]
                sgn = np.where(P >= 0.0, 1.0, -1.0)
                q = np.abs(P) - half_ext[None, :]
                q_pos = np.maximum(q, 0.0)
                ext_dist = np.linalg.norm(q_pos, axis=1)

                is_ext = ext_dist > 1e-12
                d = np.zeros(m, dtype=np.float64)
                g = np.zeros((m, 3), dtype=np.float64)
                H = np.zeros((m, 3, 3), dtype=np.float64)

                if np.any(is_ext):
                    ed = ext_dist[is_ext]
                    qp = q_pos[is_ext]
                    sg = sgn[is_ext]
                    active_axes = (q[is_ext] > 0.0).astype(np.float64)

                    d[is_ext] = ed - r
                    u = qp / ed[:, None]
                    g[is_ext] = sg * u

                    uuT = u[:, :, None] * u[:, None, :]
                    H_ext = -uuT
                    idx = np.arange(3)
                    H_ext[:, idx, idx] += active_axes
                    H[is_ext] = H_ext / ed[:, None, None]

                is_int = ~is_ext
                if np.any(is_int):
                    q_in = q[is_int]
                    max_axis = np.argmax(q_in, axis=1)
                    row_idx = np.arange(q_in.shape[0])
                    d[is_int] = q_in[row_idx, max_axis] - r

                    g_in = np.zeros_like(q_in)
                    g_in[row_idx, max_axis] = sgn[is_int][row_idx, max_axis]
                    g[is_int] = g_in

                return d, g, H

            return eval_box

        elif isinstance(sdf_obj, SphereSDF):
            r = float(getattr(sdf_obj, "_radius", getattr(sdf_obj, "radius", None)))

            def eval_sphere(P: np.ndarray):
                m = P.shape[0]
                norm = np.linalg.norm(P, axis=1)
                d = norm - r
                g = np.zeros((m, 3), dtype=np.float64)
                H = np.zeros((m, 3, 3), dtype=np.float64)

                valid = norm > 1e-12
                if np.any(valid):
                    nv = norm[valid]
                    u = P[valid] / nv[:, None]
                    g[valid] = u
                    I3 = np.eye(3)[None, :, :]
                    uuT = u[:, :, None] * u[:, None, :]
                    H[valid] = (I3 - uuT) / nv[:, None, None]

                return d, g, H

            return eval_sphere

        elif isinstance(sdf_obj, GridSDF):
            return _build_gridsdf_evaluator(sdf_obj)

        else:
            raise NotImplementedError(f"Unsupported skrobot SDF class: {type(sdf_obj)}")

    def update_poses(self) -> None:
        """Synchronize world translations and rotations from underlying skrobot SDF objects."""
        for idx, obj in enumerate(self._sdf_objs):
            coords = getattr(obj, "coords", None)
            if callable(coords):
                coords = coords()
            if coords is None:
                self._t_vecs[idx] = np.zeros(3, dtype=np.float64)
                self._R_mats[idx] = np.eye(3, dtype=np.float64)
            else:
                self._t_vecs[idx] = np.asarray(coords.worldpos(), dtype=np.float64)
                self._R_mats[idx] = np.asarray(coords.worldrot(), dtype=np.float64)

    def _eval_single_world(self, idx: int, P_world: np.ndarray):
        t = self._t_vecs[idx]
        R = self._R_mats[idx]
        local_func = self._local_funcs[idx]

        if np.allclose(t, 0.0) and np.allclose(R, np.eye(3)):
            return local_func(P_world)

        P_local = (P_world - t[None, :]) @ R
        d, g_local, H_local = local_func(P_local)
        g_world = g_local @ R.T
        H_world = np.einsum("ia,nab,jb->nij", R, H_local, R)
        return d, g_world, H_world

    def evaluate(self, P_world: np.ndarray):
        """Evaluate composite union SDF value, gradient, and Hessian in world frame."""
        d, g, H = self._eval_single_world(0, P_world)
        k = self.smooth_union_k

        for idx in range(1, len(self._sdf_objs)):
            d2, g2, H2 = self._eval_single_world(idx, P_world)
            use_d2 = d2 < d

            if k > 0.0:
                diff = d - d2
                abs_diff = np.abs(diff)
                in_band = abs_diff < k

                d_next = np.where(use_d2, d2, d)
                g_next = np.where(use_d2[:, None], g2, g)
                H_next = np.where(use_d2[:, None, None], H2, H)

                if np.any(in_band):
                    u = diff[in_band]
                    h = (k - abs_diff[in_band]) / k
                    d_next[in_band] -= (h ** 3) * k / 6.0

                    w1 = 0.5 * (1.0 - u / k)
                    w2 = 1.0 - w1
                    g1_b = g[in_band]
                    g2_b = g2[in_band]
                    dg = g1_b - g2_b

                    g_next[in_band] = w1[:, None] * g1_b + w2[:, None] * g2_b
                    H_next[in_band] = (
                        w1[:, None, None] * H[in_band]
                        + w2[:, None, None] * H2[in_band]
                        - (0.5 / k) * (dg[:, :, None] * dg[:, None, :])
                    )

                d, g, H = d_next, g_next, H_next
            else:
                d = np.where(use_d2, d2, d)
                g = np.where(use_d2[:, None], g2, g)
                H = np.where(use_d2[:, None, None], H2, H)

        return d, g, H


class NumpyTendonSolver:
    """Pure NumPy damped Newton solver using Block Thomas algorithm."""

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
        self.sdf_bundle = NumpySDFBundle(
            sdf_obj=sdf_obj,
            box_corner_radius=box_corner_radius,
            smooth_union_k=smooth_union_k,
        )

    def update_poses(self) -> None:
        self.sdf_bundle.update_poses()

    def _compute_forces_and_jacobian(self, X: np.ndarray, p_start: np.ndarray, p_end: np.ndarray):
        d, n, H = self.sdf_bundle.evaluate(X)

        X_ext = np.vstack([p_start, X, p_end])
        f_total = self.k_line * (X_ext[2:] - 2.0 * X_ext[1:-1] + X_ext[:-2])

        in_contact = d < 0.0
        nabla_fc = np.zeros((self.m, 3, 3), dtype=np.float64)

        if np.any(in_contact):
            d_c = d[in_contact, None]
            n_c = n[in_contact]
            H_c = H[in_contact]

            f_total[in_contact] += -self.k_contact * d_c * n_c
            nnT = n_c[:, :, None] * n_c[:, None, :]
            nabla_fc[in_contact] = -self.k_contact * nnT - self.k_contact * d_c[:, :, None] * H_c

        return f_total, nabla_fc

    def solve(self, x0: np.ndarray, p_start: np.ndarray, p_end: np.ndarray) -> Dict[str, Any]:
        X = np.asarray(x0, dtype=np.float64).reshape(self.m, 3).copy()
        p_s = np.asarray(p_start, dtype=np.float64).reshape(3)
        p_e = np.asarray(p_end, dtype=np.float64).reshape(3)

        X_init_ext = np.vstack([p_s, X, p_e])
        l_est = np.sum(np.linalg.norm(np.diff(X_init_ext, axis=0), axis=1))
        f_tol = (self.k_line * max(l_est, 1e-6) / np.sqrt(self.m)) * self.l_tol

        I3 = np.eye(3, dtype=np.float64)
        A_sub = np.broadcast_to(self.k_line * I3, (self.m, 3, 3)).copy()
        C_sup = np.broadcast_to(self.k_line * I3, (self.m, 3, 3)).copy()
        base_diag = (self.damping + 2.0 * self.k_line) * I3

        f, nabla_fc = self._compute_forces_and_jacobian(X, p_s, p_e)
        f_norm = np.linalg.norm(f)

        it = 0
        for it in range(1, self.max_iter + 1):
            if f_norm < f_tol:
                break

            B_diag = base_diag[None, :, :] - nabla_fc
            delta_X = solve_block_tridiagonal(-A_sub, B_diag, -C_sup, f)

            alpha = 1.0
            for _ in range(10):
                X_cand = X + alpha * delta_X
                f_cand, nabla_fc_cand = self._compute_forces_and_jacobian(X_cand, p_s, p_e)
                f_cand_norm = np.linalg.norm(f_cand)

                if f_cand_norm <= f_norm * 1.05 or alpha < 1e-3:
                    break
                alpha *= 0.5

            X = X_cand
            f = f_cand
            nabla_fc = nabla_fc_cand
            f_norm = f_cand_norm

        full_points = np.vstack([p_s, X, p_e])
        return {
            "x": X.flatten(),
            "points": full_points,
            "curved": compute_tendon_length(full_points),
            "straight": float(np.linalg.norm(p_e - p_s)),
            "iter": it,
            "f_norm": float(f_norm),
        }