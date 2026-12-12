import time
import numpy as np

from skrobot.coordinates import Coordinates
from skrobot.model.primitives import Box, Cylinder, Sphere
from skrobot.sdf import BoxSDF, CylinderSDF, SphereSDF, UnionSDF
from skrobot.viewers import ViserViewer


# =============================================================================
# 1. Common Helper Functions
# =============================================================================
def split_with_remainder_at_end(total: int, n_parts: int) -> np.ndarray:
    base = total // n_parts
    remainder = total % n_parts
    parts = np.full(n_parts, base, dtype=int)
    parts[-1] += remainder
    return parts


def divide_segment_with_waypoints(points, divisions):
    if len(divisions) != len(points) - 1:
        raise ValueError("len(divisions) should be equal to len(points) - 1.")
    all_points = []
    for i in range(len(divisions)):
        start = np.array(points[i])
        end = np.array(points[i + 1])
        n = divisions[i]
        segment = np.linspace(start, end, n + 1)
        if i != 0:
            segment = segment[1:]
        all_points.append(segment)
    return np.vstack(all_points)


# =============================================================================
# 2. O(m) Block Tridiagonal Solver (Block Thomas Algorithm)
# =============================================================================
def solve_block_tridiagonal(A_sub, B_diag, C_sup, rhs):
    m = B_diag.shape[0]
    c_star = np.zeros((m, 3, 3))
    d_star = np.zeros((m, 3))

    c_star[0] = np.linalg.solve(B_diag[0], C_sup[0])
    d_star[0] = np.linalg.solve(B_diag[0], rhs[0])

    for i in range(1, m):
        denom = B_diag[i] - A_sub[i] @ c_star[i - 1]
        if i < m - 1:
            c_star[i] = np.linalg.solve(denom, C_sup[i])
        d_star[i] = np.linalg.solve(denom, rhs[i] - A_sub[i] @ d_star[i - 1])

    x = np.zeros((m, 3))
    x[-1] = d_star[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] @ x[i + 1]

    return x


# =============================================================================
# 3. Pure NumPy Analytic SDF Evaluators (Value, Gradient, Hessian)
# =============================================================================
def sdf_union(*sdf_funcs):
    def _union(P):
        d, g, H = sdf_funcs[0](P)
        for f in sdf_funcs[1:]:
            d2, g2, H2 = f(P)
            mask = d2 < d
            d = np.where(mask, d2, d)
            g = np.where(mask[:, None], g2, g)
            H = np.where(mask[:, None, None], H2, H)
        return d, g, H
    return _union


def sdf_smooth_union(*sdf_funcs, k=0.05):
    def _smooth_union_pair(f1, f2):
        def _pair(P):
            d1, g1, H1 = f1(P)
            d2, g2, H2 = f2(P)

            diff = d1 - d2
            abs_diff = np.abs(diff)
            in_band = abs_diff < k

            # Base hard minimum
            use_d2 = d2 < d1
            d = np.where(use_d2, d2, d1)
            g = np.where(use_d2[:, None], g2, g1)
            H = np.where(use_d2[:, None, None], H2, H1)

            if np.any(in_band):
                # Cubic polynomial smooth min:
                # phi = min(d1, d2) - (k - |d1 - d2|)^3 / (6 * k^2)
                # Using u = d1 - d2:
                # d(phi)/d(d1) = 0.5 - 0.5 * u / k  (for |u| < k)
                # d(phi)/d(d2) = 0.5 + 0.5 * u / k
                u = diff[in_band]
                h = (k - abs_diff[in_band]) / k
                d[in_band] -= (h ** 3) * k / 6.0

                w1 = 0.5 * (1.0 - u / k)
                w2 = 1.0 - w1
                g1_b = g1[in_band]
                g2_b = g2[in_band]
                dg = g1_b - g2_b

                g[in_band] = w1[:, None] * g1_b + w2[:, None] * g2_b
                H[in_band] = (
                    w1[:, None, None] * H1[in_band]
                    + w2[:, None, None] * H2[in_band]
                    - (0.5 / k) * (dg[:, :, None] * dg[:, None, :])
                )

            return d, g, H
        return _pair

    combined = sdf_funcs[0]
    for f in sdf_funcs[1:]:
        combined = _smooth_union_pair(combined, f)
    return combined


def wrap_sdf_with_coords(eval_local_func, coords):
    """
    Wrap a local-frame SDF evaluator with a rigid transformation (worldpos, worldrot)
    to evaluate distance, gradient, and Hessian in the world frame.
    """
    if callable(coords):
        coords = coords()
    if coords is None:
        return eval_local_func

    t = np.asarray(coords.worldpos(), dtype=float)  # (3,)
    R = np.asarray(coords.worldrot(), dtype=float)  # (3, 3)

    # Skip transformation if pose is at origin with identity rotation
    if np.allclose(t, 0.0) and np.allclose(R, np.eye(3)):
        return eval_local_func

    def eval_world(P_world):
        # 1. Transform points from world frame to local frame:
        #    P_local = (P_world - t) @ R
        P_local = (P_world - t[None, :]) @ R

        # 2. Evaluate SDF in the local frame
        d, g_local, H_local = eval_local_func(P_local)

        # 3. Rotate gradient and Hessian back to the world frame:
        #    g_world = g_local @ R.T
        #    H_world = R @ H_local @ R.T
        g_world = g_local @ R.T
        H_world = np.einsum('ia,nab,jb->nij', R, H_local, R)

        return d, g_world, H_world

    return eval_world


def skrobot_sdf_to_numpy_sdf(
    sdf_obj,
    box_corner_radius=0.0,
    smooth_union_k=None,
):
    """
    Convert an skrobot.sdf object (BoxSDF, CylinderSDF, SphereSDF, or UnionSDF)
    into a vectorized NumPy function in the world frame:
        P (m, 3) -> (d (m,), grad (m, 3), hess (m, 3, 3))
    without CasADi.
    """
    if isinstance(sdf_obj, UnionSDF):
        sub_funcs = [
            skrobot_sdf_to_numpy_sdf(
                sub,
                box_corner_radius=box_corner_radius,
                smooth_union_k=smooth_union_k,
            )
            for sub in sdf_obj.sdf_list
        ]
        if smooth_union_k is not None and smooth_union_k > 0.0:
            return sdf_smooth_union(*sub_funcs, k=smooth_union_k)
        return sdf_union(*sub_funcs)

    if isinstance(sdf_obj, CylinderSDF):
        r = float(getattr(sdf_obj, '_radius', getattr(sdf_obj, 'radius', None)))
        half_h = float(getattr(sdf_obj, '_height', getattr(sdf_obj, 'height', None))) / 2.0

        def eval_cylinder(P):
            m = P.shape[0]
            x, y, z = P[:, 0], P[:, 1], P[:, 2]
            rho = np.hypot(x, y)
            d_xy = rho - r
            d_z = np.abs(z) - half_h

            use_xy = d_xy >= d_z
            d = np.where(use_xy, d_xy, d_z)
            g = np.zeros((m, 3))
            H = np.zeros((m, 3, 3))

            # Radial branch (d_xy >= d_z)
            valid_rho = use_xy & (rho > 1e-12)
            if np.any(valid_rho):
                xv = x[valid_rho]
                yv = y[valid_rho]
                rv = rho[valid_rho]
                inv_r = 1.0 / rv
                inv_r3 = inv_r ** 3

                g[valid_rho, 0] = xv * inv_r
                g[valid_rho, 1] = yv * inv_r

                H[valid_rho, 0, 0] = (yv * yv) * inv_r3
                H[valid_rho, 0, 1] = -(xv * yv) * inv_r3
                H[valid_rho, 1, 0] = H[valid_rho, 0, 1]
                H[valid_rho, 1, 1] = (xv * xv) * inv_r3

            # Cap branch (d_z > d_xy)
            cap_mask = ~use_xy
            if np.any(cap_mask):
                g[cap_mask, 2] = np.where(z[cap_mask] >= 0.0, 1.0, -1.0)

            return d, g, H

        local_func = eval_cylinder

    elif isinstance(sdf_obj, BoxSDF):
        width = getattr(sdf_obj, '_width', getattr(sdf_obj, 'width', None))
        half_ext = np.asarray(width, dtype=float) / 2.0
        r = float(box_corner_radius)
        if r > 0.0:
            half_ext = np.maximum(half_ext - r, 1e-6)

        def eval_box(P):
            m = P.shape[0]
            sgn = np.where(P >= 0.0, 1.0, -1.0)
            q = np.abs(P) - half_ext[None, :]
            q_pos = np.maximum(q, 0.0)
            ext_dist = np.linalg.norm(q_pos, axis=1)

            is_ext = ext_dist > 1e-12
            d = np.zeros(m)
            g = np.zeros((m, 3))
            H = np.zeros((m, 3, 3))

            # Exterior region: ||max(q, 0)|| - r
            if np.any(is_ext):
                ed = ext_dist[is_ext]
                qp = q_pos[is_ext]
                sg = sgn[is_ext]
                active_axes = (q[is_ext] > 0.0).astype(float)

                d[is_ext] = ed - r
                u = qp / ed[:, None]
                g[is_ext] = sg * u

                # Hessian: (diag(active) - u * u^T) / ext_dist
                uuT = u[:, :, None] * u[:, None, :]
                H_ext = -uuT
                idx = np.arange(3)
                H_ext[:, idx, idx] += active_axes
                H[is_ext] = H_ext / ed[:, None, None]

            # Interior region: max(qx, qy, qz) - r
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

        local_func = eval_box

    elif isinstance(sdf_obj, SphereSDF):
        r = float(getattr(sdf_obj, '_radius', getattr(sdf_obj, 'radius', None)))

        def eval_sphere(P):
            m = P.shape[0]
            norm = np.linalg.norm(P, axis=1)
            d = norm - r
            g = np.zeros((m, 3))
            H = np.zeros((m, 3, 3))

            valid = norm > 1e-12
            if np.any(valid):
                nv = norm[valid]
                u = P[valid] / nv[:, None]
                g[valid] = u
                I3 = np.eye(3)[None, :, :]
                uuT = u[:, :, None] * u[:, None, :]
                H[valid] = (I3 - uuT) / nv[:, None, None]

            return d, g, H

        local_func = eval_sphere

    else:
        raise NotImplementedError(f"Unsupported skrobot SDF class: {type(sdf_obj)}")

    # Apply world-frame transformation if the SDF object has associated coordinates
    coords = getattr(sdf_obj, 'coords', None)
    if coords is not None:
        return wrap_sdf_with_coords(local_func, coords)
    return local_func


# =============================================================================
# 4. Pure NumPy Tendon Wrapping Solver
# =============================================================================
def create_tendon_solver(
    m,
    k_line=1.0,
    k_contact=10.0,
    damping=None,
    l_tol=1e-8,
    max_iter=200
):
    if damping is None:
        damping = 10.0 * k_line / (m ** 2)

    def build_solver_with_sdf_func(sdf_eval_func):
        I3 = np.eye(3)

        def compute_forces_and_jacobian(X, p_start, p_end):
            d, n, H = sdf_eval_func(X)

            X_ext = np.vstack([p_start, X, p_end])
            f_total = k_line * (X_ext[2:] - 2.0 * X_ext[1:-1] + X_ext[:-2])

            in_contact = d < 0.0
            nabla_fc = np.zeros((m, 3, 3))

            if np.any(in_contact):
                d_c = d[in_contact, None]
                n_c = n[in_contact]
                H_c = H[in_contact]

                f_total[in_contact] += -k_contact * d_c * n_c
                nnT = n_c[:, :, None] * n_c[:, None, :]
                nabla_fc[in_contact] = -k_contact * nnT - k_contact * d_c[:, :, None] * H_c

            return f_total, nabla_fc, in_contact

        def solve_newton(x0, p):
            X = x0.reshape(m, 3).copy()
            p_start = p[:3]
            p_end = p[3:]

            X_init_ext = np.vstack([p_start, X, p_end])
            l_est = np.sum(np.linalg.norm(np.diff(X_init_ext, axis=0), axis=1))
            f_tol = (k_line * max(l_est, 1e-6) / np.sqrt(m)) * l_tol

            A_sub = np.broadcast_to(k_line * I3, (m, 3, 3)).copy()
            C_sup = np.broadcast_to(k_line * I3, (m, 3, 3)).copy()
            base_diag = (damping + 2.0 * k_line) * I3

            f, nabla_fc, _ = compute_forces_and_jacobian(X, p_start, p_end)
            f_norm = np.linalg.norm(f)

            it = 0
            for it in range(1, max_iter + 1):
                if f_norm < f_tol:
                    break

                B_diag = base_diag[None, :, :] - nabla_fc
                delta_X = solve_block_tridiagonal(-A_sub, B_diag, -C_sup, f)

                alpha = 1.0
                for _ in range(10):
                    X_cand = X + alpha * delta_X
                    f_cand, nabla_fc_cand, _ = compute_forces_and_jacobian(
                        X_cand, p_start, p_end
                    )
                    f_cand_norm = np.linalg.norm(f_cand)

                    if f_cand_norm <= f_norm * 1.05 or alpha < 1e-3:
                        break
                    alpha *= 0.5

                X = X_cand
                f = f_cand
                nabla_fc = nabla_fc_cand
                f_norm = f_cand_norm

            return {'x': X.flatten(), 'iter': it, 'f_norm': f_norm}

        return solve_newton

    return build_solver_with_sdf_func


# =============================================================================
# 5. Viser Visualization Helpers
# =============================================================================
def add_coords_path(
    viewer,
    coords_list,
    name="/trajectory",
    color=(255, 0, 0),
    line_width=3.0,
):
    """Add a 3D path defined by a list of Coordinates."""
    if len(coords_list) < 2:
        raise ValueError("At least two Coordinates are required.")

    positions = np.array([
        coord.translation for coord in coords_list
    ], dtype=np.float32)

    segments = np.stack(
        [positions[:-1], positions[1:]],
        axis=1,
    )

    handle = viewer._server.scene.add_line_segments(
        name=name,
        points=segments,
        colors=color,
        line_width=line_width,
    )
    return handle


# =============================================================================
# 6. Main Execution
# =============================================================================
def main():
    # 1. Define Cylinder and Box obstacles with world poses
    obs_cyl = Cylinder(radius=0.35, height=1.5, face_colors=[100, 180, 255, 160], with_sdf=True)
    obs_cyl.translate([0.25, 0.1, 0.0])
    obs_cyl.rotate(np.deg2rad(15), 'x')

    obs_box = Box(extents=[0.6, 0.55, 1.5], face_colors=[255, 180, 100, 160], with_sdf=True)
    obs_box.rotate(np.deg2rad(-55), 'x')

    # Combine transformed SDFs into a pure NumPy analytic evaluator
    union_sdf = UnionSDF([obs_cyl.sdf, obs_box.sdf])

    target_sdf = skrobot_sdf_to_numpy_sdf(
        union_sdf,
        box_corner_radius=0.02,
        smooth_union_k=0.06,
    )

    # 2. Define initial waypoints
    waypoint_coords = [
        Coordinates(pos=[1.0, 0.0, 0.0]),
        Coordinates(pos=[0.0, 1.0, 0.1]),
        Coordinates(pos=[-1.0, 0.0, 0.0]),
    ]

    keypoints = np.array([c.worldpos() for c in waypoint_coords])

    segments = 40
    keysegments = len(keypoints) - 1
    tendon_points_init = divide_segment_with_waypoints(
        keypoints, split_with_remainder_at_end(segments, keysegments)
    )

    all_points = tendon_points_init.copy().reshape(tendon_points_init.size)
    iter_points_init = all_points[3:-3]
    p_start_val = all_points[:3]
    p_end_val = all_points[-3:]
    m = int(len(iter_points_init) / 3)

    # 3. Initialize and run the pure NumPy solver
    solver_factory = create_tendon_solver(
        m=m,
        k_line=1.0,
        k_contact=10.0,
        l_tol=1e-8,
        max_iter=200
    )
    solver = solver_factory(target_sdf)

    p_param = np.concatenate([p_start_val, p_end_val])
    t0 = time.perf_counter()
    sol = solver(x0=iter_points_init, p=p_param)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    x_opt = sol['x']
    tendon_points_opt = np.concatenate(
        [p_start_val, x_opt, p_end_val]
    ).reshape(-1, 3)
    print(f"[NUMPY NEWTON] Finished in {elapsed_ms:.2f} ms (iters: {sol['iter']})")

    # 4. Visualize directly with ViserViewer
    viewer = ViserViewer()
    viewer.add(obs_cyl)
    viewer.add(obs_box)

    init_coords_list = [Coordinates(pos=pt) for pt in tendon_points_init]
    opt_coords_list = [Coordinates(pos=pt) for pt in tendon_points_opt]

    add_coords_path(
        viewer,
        init_coords_list,
        name="/tendon_initial",
        color=(150, 150, 150),
        line_width=2.0,
    )
    add_coords_path(
        viewer,
        opt_coords_list,
        name="/tendon_optimized",
        color=(255, 40, 40),
        line_width=5.0,
    )

    viewer._server.scene.add_point_cloud(
        name="/tendon_nodes",
        points=tendon_points_opt.astype(np.float32),
        colors=(255, 220, 0),
        point_size=0.025,
    )
    viewer._server.scene.add_point_cloud(
        name="/waypoints",
        points=keypoints.astype(np.float32),
        colors=(0, 220, 100),
        point_size=0.04,
    )

    viewer.show()
    viewer.wait_until_close()


if __name__ == "__main__":
    main()