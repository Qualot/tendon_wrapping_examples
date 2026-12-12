import time
import numpy as np

import skrobot
from skrobot.coordinates import Coordinates
from skrobot.model.primitives import Box, Cylinder, Sphere
from skrobot.sdf import BoxSDF, CylinderSDF, GridSDF, SphereSDF, UnionSDF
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
# 3. Tendon Wrapping Solver Factory (Pure NumPy Newton Solver)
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

    def build_solver_with_sdf_evaluator(eval_sdf_batch):
        """
        eval_sdf_batch(X): X is (m, 3) ndarray
        returns:
            d: (m,) signed distances
            n: (m, 3) gradients
            H: (m, 3, 3) Hessians
        """
        I3 = np.eye(3)

        def compute_forces_and_jacobian(X, p_start, p_end):
            d, n, H = eval_sdf_batch(X)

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

    return build_solver_with_sdf_evaluator


# =============================================================================
# 4. Origin-Centered skrobot.sdf -> Pure NumPy Differentiable SDF Bridge
# =============================================================================
def _build_single_sdf_value_fn(sdf_obj, box_corner_radius=0.0):
    """Returns a vectorized value-only function pts (N, 3) -> d (N,) in sdf_obj's local frame."""
    if isinstance(sdf_obj, SphereSDF):
        r = float(getattr(sdf_obj, '_radius', getattr(sdf_obj, 'radius', None)))
        return lambda pts: np.linalg.norm(pts, axis=1) - r

    elif isinstance(sdf_obj, CylinderSDF):
        r = float(getattr(sdf_obj, '_radius', getattr(sdf_obj, 'radius', None)))
        h = float(getattr(sdf_obj, '_height', getattr(sdf_obj, 'height', None)))
        def _cyl(pts):
            d_xy = np.hypot(pts[:, 0], pts[:, 1]) - r
            d_z = np.abs(pts[:, 2]) - h * 0.5
            return np.maximum(d_xy, d_z)
        return _cyl

    elif isinstance(sdf_obj, BoxSDF):
        width = getattr(sdf_obj, '_width', getattr(sdf_obj, 'width', None))
        half_ext = np.asarray(width, dtype=float) / 2.0
        r = float(box_corner_radius)
        if r > 0.0:
            half_ext = np.maximum(half_ext - r, 1e-6)
        def _box(pts):
            q = np.abs(pts) - half_ext
            ext_dist = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            int_dist = np.minimum(np.max(q, axis=1), 0.0)
            return ext_dist + int_dist - r
        return _box

    elif isinstance(sdf_obj, GridSDF):
        # Use skrobot's built-in GridSDF evaluation directly in its local frame
        return lambda pts: np.asarray(sdf_obj(pts), dtype=float).reshape(-1)

    else:
        raise NotImplementedError(f"Unsupported skrobot SDF class: {type(sdf_obj)}")


def _wrap_relative_pose_np(val_fn, rel_coords):
    R_rel = rel_coords.worldrot()
    t_rel = rel_coords.worldpos()
    if np.allclose(R_rel, np.eye(3)) and np.allclose(t_rel, np.zeros(3)):
        return val_fn
    return lambda pts: val_fn((pts - t_rel) @ R_rel)


def _build_sdf_value_tree(sdf_obj, anchor_frame=None, box_corner_radius=0.0, smooth_union_k=None):
    if isinstance(sdf_obj, UnionSDF):
        sub_fns = [
            _build_sdf_value_tree(
                sub,
                anchor_frame=anchor_frame,
                box_corner_radius=box_corner_radius,
                smooth_union_k=smooth_union_k,
            )
            for sub in sdf_obj.sdf_list
        ]
        if smooth_union_k is not None and smooth_union_k > 0.0:
            k = float(smooth_union_k)
            def _smooth_union(pts):
                d = sub_fns[0](pts)
                for fn in sub_fns[1:]:
                    d2 = fn(pts)
                    h = np.maximum(k - np.abs(d - d2), 0.0) / k
                    d = np.minimum(d, d2) - (h * h * h) * k / 6.0
                return d
            return _smooth_union
        else:
            def _union(pts):
                d = sub_fns[0](pts)
                for fn in sub_fns[1:]:
                    d = np.minimum(d, fn(pts))
                return d
            return _union

    base_fn = _build_single_sdf_value_fn(sdf_obj, box_corner_radius=box_corner_radius)
    if anchor_frame is not None and isinstance(sdf_obj, Coordinates):
        rel_coords = anchor_frame.transformation(sdf_obj.copy_worldcoords())
        return _wrap_relative_pose_np(base_fn, rel_coords)
    return base_fn


def skrobot_sdf_to_numpy_sdf(
    sdf_obj,
    anchor_frame=None,
    box_corner_radius=0.0,
    smooth_union_k=None,
    fd_eps=1e-4,
):
    """
    Convert an skrobot.sdf object into a batched NumPy evaluator:
        X (m, 3) -> (d (m,), grad (m, 3), hess (m, 3, 3))
    Uses vectorized central finite differences (19 * m points per batch) so
    GridSDF, UnionSDF, and smooth_union work seamlessly without CasADi.
    """
    val_fn = _build_sdf_value_tree(
        sdf_obj,
        anchor_frame=anchor_frame,
        box_corner_radius=box_corner_radius,
        smooth_union_k=smooth_union_k,
    )

    eps = float(fd_eps)
    inv_2eps = 1.0 / (2.0 * eps)
    inv_eps2 = 1.0 / (eps * eps)
    inv_4eps2 = 1.0 / (4.0 * eps * eps)

    eye = np.eye(3)

    def eval_sdf_batch(X):
        m = X.shape[0]
        # Build all stencil points in one batch:
        # 0: center (m)
        # 1..3: +e_i (3m)
        # 4..6: -e_i (3m)
        # 7..18: off-diagonal +/-e_i +/-e_j for (0,1), (0,2), (1,2) (12m)
        batches = [X]
        for i in range(3):
            batches.append(X + eps * eye[i])
        for i in range(3):
            batches.append(X - eps * eye[i])

        pairs = [(0, 1), (0, 2), (1, 2)]
        for i, j in pairs:
            ei, ej = eps * eye[i], eps * eye[j]
            batches.append(X + ei + ej)
            batches.append(X + ei - ej)
            batches.append(X - ei + ej)
            batches.append(X - ei - ej)

        all_pts = np.vstack(batches)
        all_vals = val_fn(all_pts).reshape(19, m)

        d = all_vals[0]
        f_plus = all_vals[1:4]    # (3, m)
        f_minus = all_vals[4:7]   # (3, m)

        grad = ((f_plus - f_minus) * inv_2eps).T  # (m, 3)

        H = np.zeros((m, 3, 3), dtype=float)
        for i in range(3):
            H[:, i, i] = (f_plus[i] - 2.0 * d + f_minus[i]) * inv_eps2

        for idx, (i, j) in enumerate(pairs):
            base = 7 + 4 * idx
            f_pp, f_pm, f_mp, f_mm = all_vals[base:base + 4]
            hij = (f_pp - f_pm - f_mp + f_mm) * inv_4eps2
            H[:, i, j] = hij
            H[:, j, i] = hij

        return d, grad, H

    return eval_sdf_batch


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


# Knee joint angle calculation (closed link)
def beta_acute(alpha):
    return 2.0 * np.arctan(((3 - 2 * np.sqrt(2)) * np.sin(alpha)) / (1 - np.cos(alpha)))


# =============================================================================
# 6. Main Execution
# =============================================================================
def main():
    # Parallel links as cruciate ligaments
    robot_fk_model = skrobot.models.urdf.RobotModelFromURDF(urdf_file="./urdf/two_link_fk.urdf")  # Tibia
    robot_ik_model = skrobot.models.urdf.RobotModelFromURDF(urdf_file="./urdf/two_link_ik.urdf")  # Femur

    ik_tip = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.75, 0.75, 0.75, 0.5))
    ik_tip.translate((0, 0, 0))
    robot_ik_model.ee_link.assoc(ik_tip, relative_coords='local')

    ## Femur link attach
    femur_link = skrobot.model.MeshLink('./urdf/femur_sdf.stl', with_sdf=True)
    femur_link.set_color([0.75, 0.75, 0.75, 0.5])
    femur_link.translate((0.0, 0.015, 0.0))
    robot_ik_model.ee_link.assoc(femur_link, relative_coords='local')

    ## Tibia link attach
    tibia_link = skrobot.model.MeshLink('./urdf/tibia_sdf.stl', with_sdf=True)
    tibia_link.set_color([0.75, 0.75, 0.75, 0.5])
    tibia_link.translate((0.0, 0.0, 0.016))
    robot_fk_model.tibia.assoc(tibia_link, relative_coords='local')

    ## Tibia ligament attachment points
    attachment_tibia_side = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_tibia_side.translate((0, 0.035, 0.015))
    robot_fk_model.tibia.assoc(attachment_tibia_side, relative_coords='local')

    attachment_tibia_forward = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_tibia_forward.translate((0.01, 0.02, -0.01))
    robot_fk_model.tibia.assoc(attachment_tibia_forward, relative_coords='local')

    attachment_tibia_backward = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.5))
    attachment_tibia_backward.translate((-0.01, 0.02, -0.01))
    robot_fk_model.tibia.assoc(attachment_tibia_backward, relative_coords='local')

    attachment_tibia_list = [attachment_tibia_side, attachment_tibia_forward, attachment_tibia_backward]

    ## Femur ligament attachment points
    attachment_femur_list = []
    circle_points = 6
    for i in range(circle_points):
        radius = 0.015
        angle_offset = np.pi / 2
        angle = -i * 2 * np.pi / circle_points + angle_offset
        attachment_femur = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
        attachment_femur.translate((radius * np.cos(angle), 0.035, radius * np.sin(angle)))
        robot_ik_model.ee_link.assoc(attachment_femur, relative_coords='local')
        attachment_femur_list.append(attachment_femur)

    attachment_femur_distant = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_femur_distant.translate((0.0025, 0.035, 0.04))
    robot_ik_model.ee_link.assoc(attachment_femur_distant, relative_coords='local')
    attachment_femur_list.append(attachment_femur_distant)

    ## Ligament via points
    # Femur side
    ligament_via_femur = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5))
    ligament_via_femur.translate((0.0, 0.05, 0.0))
    robot_ik_model.ee_link.assoc(ligament_via_femur, relative_coords='local')

    # Tibia side
    ligament_via_tibia = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5))
    ligament_via_tibia.translate((0.0, 0.05, 0.0))
    robot_fk_model.tibia.assoc(ligament_via_tibia, relative_coords='local')

    # Joint update
    alpha = np.pi * 1.0 / 4.0  # for pitch test
    beta = beta_acute(alpha)

    robot_fk_model.joint2.joint_angle(alpha - np.pi)
    robot_ik_model.joint1.joint_angle(-beta)
    robot_ik_model.joint2.joint_angle(alpha - np.pi)
    robot_fk_model.joint3.joint_angle(-np.pi * 0 / 4)

    # 1. Define Cylinder and Box obstacles in world coordinates
    obs_cyl = Cylinder(radius=0.035, height=0.15, face_colors=[100, 180, 255, 160], with_sdf=True)
    obs_cyl.translate([0.025, 0.01, 0.0])
    obs_cyl.rotate(np.deg2rad(15), 'x')

    obs_box = Box(extents=[0.06, 0.055, 0.15], face_colors=[255, 180, 100, 160], with_sdf=True)
    obs_box.translate([-0.025, 0.015, 0.0])
    obs_box.rotate(np.deg2rad(25), 'z')

    # Combine femur and tibia SDFs
    union_sdf = UnionSDF([femur_link._sdf, tibia_link._sdf])

    anchor_frame = tibia_link.copy_worldcoords()

    target_sdf = skrobot_sdf_to_numpy_sdf(
        union_sdf,
        anchor_frame=anchor_frame,
        box_corner_radius=0.002,
        smooth_union_k=0.006,
        fd_eps=1e-4,  # Adjust step size if GridSDF resolution is very fine/coarse
    )

    # 2. Define initial waypoints in world coordinates as a list of Coordinates
    waypoint_coords_world = [
        Coordinates(pos=attachment_femur_list[5].worldpos()),
        Coordinates(pos=ligament_via_femur.worldpos()),
        Coordinates(pos=ligament_via_tibia.worldpos()),
        Coordinates(pos=attachment_tibia_list[2].worldpos()),
    ]

    # Inverse-transform waypoints into anchor_frame before solving
    keypoints_local = np.array([
        anchor_frame.inverse_transform_vector(c.worldpos())
        for c in waypoint_coords_world
    ])

    segments = 40
    keysegments = len(keypoints_local) - 1
    tendon_points_local = divide_segment_with_waypoints(
        keypoints_local, split_with_remainder_at_end(segments, keysegments)
    )

    all_points_local = tendon_points_local.copy().reshape(tendon_points_local.size)
    iter_points_init = all_points_local[3:-3]
    p_start_val = all_points_local[:3]
    p_end_val = all_points_local[-3:]
    m = int(len(iter_points_init) / 3)

    # 3. Initialize and run the solver in anchor_frame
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

    x_opt_local = sol['x']
    tendon_points_opt_local = np.concatenate(
        [p_start_val, x_opt_local, p_end_val]
    ).reshape(-1, 3)
    print(f"[NUMPY-NEWTON] Finished in {elapsed_ms:.2f} ms (iters: {sol['iter']})")

    # 4. Transform optimized path back to world coordinates for visualization
    tendon_points_init_world = anchor_frame.transform_vector(tendon_points_local)
    tendon_points_opt_world = anchor_frame.transform_vector(tendon_points_opt_local)
    keypoints_world = anchor_frame.transform_vector(keypoints_local)

    # 5. Visualize in world coordinates with ViserViewer
    viewer = ViserViewer()
    @viewer._server.on_client_connect
    def _(client) -> None:
        client.camera.position = (0.25, 0.25, 0.20)
        client.camera.look_at = (0.0, 0.0, 0.0)

    viewer.add(obs_cyl)
    viewer.add(obs_box)

    viewer.add(robot_fk_model)
    viewer.add(robot_ik_model)

    viewer.add(femur_link)
    viewer.add(tibia_link)

    for attachment_tibia in attachment_tibia_list:
        viewer.add(attachment_tibia)

    for attachment_femur in attachment_femur_list:
        viewer.add(attachment_femur)

    viewer.add(ligament_via_femur)
    viewer.add(ligament_via_tibia)

    init_coords_list = [Coordinates(pos=pt) for pt in tendon_points_init_world]
    opt_coords_list = [Coordinates(pos=pt) for pt in tendon_points_opt_world]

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
        points=tendon_points_opt_world.astype(np.float32),
        colors=(255, 220, 0),
        point_size=0.0025,
    )
    viewer._server.scene.add_point_cloud(
        name="/waypoints",
        points=keypoints_world.astype(np.float32),
        colors=(0, 220, 100),
        point_size=0.004,
    )

    viewer.show()
    viewer.wait_until_close()


if __name__ == "__main__":
    main()