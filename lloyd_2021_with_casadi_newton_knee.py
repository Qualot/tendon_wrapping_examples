import time
import casadi as ca
import numpy as np
from scipy.ndimage import spline_filter

import skrobot
from skrobot.coordinates import Coordinates
from skrobot.model.primitives import Box, Cylinder, MeshLink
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
# 2. CasADi Symbolic SDF Builders (Box, Cylinder, Sphere, Grid, Smooth Union)
# =============================================================================
def _casadi_cubic_bspline_weights(t):
    """
    Evaluate uniform cubic B-spline basis values (4x1) for fractional offset t in [0, 1).
    """
    t2 = t * t
    t3 = t2 * t
    one_m_t = 1.0 - t
    one_m_t2 = one_m_t * one_m_t
    one_m_t3 = one_m_t2 * one_m_t

    w0 = one_m_t3 / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w3 = t3 / 6.0
    return ca.vertcat(w0, w1, w2, w3)


def build_casadi_gridsdf_func(sdf_obj, name_prefix="grid_sdf"):
    """
    Build a fast, C^2-continuous CasADi symbolic function for skrobot.sdf.GridSDF.
    Uses scipy.ndimage.spline_filter for O(N) precomputation and encapsulates
    the lookup inside a dedicated ca.Function so the grid is not duplicated
    during MX Jacobian/Hessian graph expansion.
    """
    origin = None
    for attr in ('origin', '_origin'):
        if hasattr(sdf_obj, attr) and getattr(sdf_obj, attr) is not None:
            origin = np.asarray(getattr(sdf_obj, attr), dtype=float)
            break

    pitch = None
    for attr in ('resolution', '_resolution', 'pitch', '_pitch'):
        if hasattr(sdf_obj, attr) and getattr(sdf_obj, attr) is not None:
            pitch = float(getattr(sdf_obj, attr))
            break

    grid = None
    for attr in ('_data', 'data', 'sdf_data', '_sdf_data', 'sdf_grid', '_sdf_grid'):
        if hasattr(sdf_obj, attr) and getattr(sdf_obj, attr) is not None:
            grid = np.asarray(getattr(sdf_obj, attr), dtype=float)
            break

    if grid is None or grid.ndim != 3:
        raise ValueError(f"Expected 3D sdf_data, got {None if grid is None else grid.shape}")

    shape = np.array(grid.shape, dtype=int)
    max_bound = origin + (shape - 1.0) * pitch
    inv_pitch = 1.0 / pitch

    # 1. Fast O(N) precomputation of cubic B-spline coefficients
    coeffs = spline_filter(grid, order=3, mode='nearest')
    nx, ny, nz = int(shape[0]), int(shape[1]), int(shape[2])

    # 2. Build a single-point SX function for the 64-coefficient contraction.
    #    Keeping the 64 coefficients as explicit function inputs prevents CasADi
    #    from embedding the entire 3D grid inside MX derivative graphs.
    patch_sym = ca.SX.sym("patch", 64)
    t_sym = ca.SX.sym("t", 3)

    wx = _casadi_cubic_bspline_weights(t_sym[0])
    wy = _casadi_cubic_bspline_weights(t_sym[1])
    wz = _casadi_cubic_bspline_weights(t_sym[2])

    w_list = []
    for i in range(4):
        for j in range(4):
            w_ij = wx[i] * wy[j]
            for k in range(4):
                w_list.append(w_ij * wz[k])
    weights_64 = ca.vertcat(*w_list)
    d_in_sx = ca.dot(patch_sym, weights_64)
    bspline_contract_fn = ca.Function(
        f"{name_prefix}_contract", [patch_sym, t_sym], [d_in_sx]
    )

    # 3. Use fast linear interpolant (zero setup overhead) as a C++ table lookup
    #    wrapper by querying prefiltered coefficients via linear interpolation,
    #    OR use parametric MX lookup isolated inside a leaf ca.Function.
    #    Here we isolate the lookup inside a leaf function using linear interpolants
    #    at integer grid indices to avoid MX array expansion.
    x_idx_grid = np.arange(nx, dtype=float)
    y_idx_grid = np.arange(ny, dtype=float)
    z_idx_grid = np.arange(nz, dtype=float)
    coeff_lut = ca.interpolant(
        f"{name_prefix}_coeff_lut",
        "linear",
        [x_idx_grid, y_idx_grid, z_idx_grid],
        coeffs.ravel(order="F"),
    )

    p = ca.MX.sym("p", 3)
    org_mx = ca.MX(ca.DM(origin))
    max_mx = ca.MX(ca.DM(max_bound))

    p_clamped = ca.fmin(ca.fmax(p, org_mx), max_mx)
    u = (p_clamped - org_mx) * inv_pitch

    base_x = ca.fmin(ca.fmax(ca.floor(u[0]), 1.0), float(nx - 3))
    base_y = ca.fmin(ca.fmax(ca.floor(u[1]), 1.0), float(ny - 3))
    base_z = ca.fmin(ca.fmax(ca.floor(u[2]), 1.0), float(nz - 3))

    tx = ca.fmin(ca.fmax(u[0] - base_x, 0.0), 1.0)
    ty = ca.fmin(ca.fmax(u[1] - base_y, 0.0), 1.0)
    tz = ca.fmin(ca.fmax(u[2] - base_z, 0.0), 1.0)

    # Query the 4x4x4 neighborhood at exact integer coordinates (zero-derivative lookup)
    base_pt = ca.vertcat(base_x, base_y, base_z)
    offsets = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                offsets.append(ca.DM([i - 1, j - 1, k - 1]))
    offsets_mat = ca.horzcat(*offsets)  # (3 x 64)
    query_pts = ca.repmat(base_pt, 1, 64) + offsets_mat

    coeff_lut_map = coeff_lut.map(64)
    patch_64 = coeff_lut_map(query_pts).T  # (64 x 1)

    d_in = bspline_contract_fn(patch_64, ca.vertcat(tx, ty, tz))

    # Analytic exterior Euclidean distance outside the voxel AABB
    diff = p - p_clamped
    eps = 1e-16
    dist_ext = ca.sqrt(ca.dot(diff, diff) + eps) - np.sqrt(eps)

    d_total = d_in + dist_ext
    return ca.Function(f"{name_prefix}_eval", [p], [d_total])


def build_casadi_boxsdf_func(sdf_obj, box_corner_radius=0.0, name_prefix="box_sdf"):
    width = getattr(sdf_obj, '_width', getattr(sdf_obj, 'width', None))
    half_ext = np.asarray(width, dtype=float) / 2.0
    r = float(box_corner_radius)
    if r > 0.0:
        half_ext = np.maximum(half_ext - r, 1e-6)

    p = ca.MX.sym("p", 3)
    he_mx = ca.MX(ca.DM(half_ext))
    eps = 1e-16

    abs_p = ca.sqrt(p * p + eps)
    q = abs_p - he_mx

    q_pos = ca.fmax(q, 0.0)
    ext_dist = ca.sqrt(ca.dot(q_pos, q_pos) + eps) - np.sqrt(eps)
    int_dist = ca.fmin(ca.fmax(q[0], ca.fmax(q[1], q[2])), 0.0)

    d = ext_dist + int_dist - r
    return ca.Function(f"{name_prefix}_eval", [p], [d])


def build_casadi_cylindersdf_func(sdf_obj, name_prefix="cyl_sdf"):
    r = float(getattr(sdf_obj, '_radius', getattr(sdf_obj, 'radius', None)))
    half_h = float(getattr(sdf_obj, '_height', getattr(sdf_obj, 'height', None))) / 2.0

    p = ca.MX.sym("p", 3)
    eps = 1e-16

    rho = ca.sqrt(p[0] * p[0] + p[1] * p[1] + eps)
    d_xy = rho - r
    d_z = ca.sqrt(p[2] * p[2] + eps) - half_h

    w_xy = ca.fmax(d_xy, 0.0)
    w_z = ca.fmax(d_z, 0.0)
    ext_dist = ca.sqrt(w_xy * w_xy + w_z * w_z + eps) - np.sqrt(eps)
    int_dist = ca.fmin(ca.fmax(d_xy, d_z), 0.0)

    d = ext_dist + int_dist
    return ca.Function(f"{name_prefix}_eval", [p], [d])


def build_casadi_spheresdf_func(sdf_obj, name_prefix="sphere_sdf"):
    r = float(getattr(sdf_obj, '_radius', getattr(sdf_obj, 'radius', None)))

    p = ca.MX.sym("p", 3)
    eps = 1e-16
    norm = ca.sqrt(ca.dot(p, p) + eps)
    d = norm - r
    return ca.Function(f"{name_prefix}_eval", [p], [d])


def wrap_casadi_sdf_with_coords(local_func, coords, name_prefix="world_sdf"):
    if callable(coords):
        coords = coords()
    if coords is None:
        return local_func

    t = np.asarray(coords.worldpos(), dtype=float)
    R = np.asarray(coords.worldrot(), dtype=float)

    if np.allclose(t, 0.0) and np.allclose(R, np.eye(3)):
        return local_func

    p_world = ca.MX.sym("p_world", 3)
    t_mx = ca.MX(ca.DM(t))
    R_mx = ca.MX(ca.DM(R))

    p_local = ca.mtimes(R_mx.T, p_world - t_mx)
    d = local_func(p_local)
    return ca.Function(f"{name_prefix}_world", [p_world], [d])


def casadi_sdf_union(*sdf_funcs, name_prefix="union_sdf"):
    p = ca.MX.sym("p", 3)
    d = sdf_funcs[0](p)
    for f in sdf_funcs[1:]:
        d = ca.fmin(d, f(p))
    return ca.Function(f"{name_prefix}_eval", [p], [d])


def casadi_sdf_smooth_union(*sdf_funcs, k=0.05, name_prefix="smooth_union_sdf"):
    p = ca.MX.sym("p", 3)
    d = sdf_funcs[0](p)
    for f in sdf_funcs[1:]:
        d2 = f(p)
        diff = d - d2
        abs_diff = ca.fabs(diff)
        h = ca.fmax(k - abs_diff, 0.0) / k
        d = ca.fmin(d, d2) - (h ** 3) * k / 6.0
    return ca.Function(f"{name_prefix}_eval", [p], [d])


def skrobot_sdf_to_casadi_sdf(
    sdf_obj,
    box_corner_radius=0.0,
    smooth_union_k=None,
    _counter=None,
):
    if _counter is None:
        _counter = [0]
    idx = _counter[0]
    _counter[0] += 1

    if isinstance(sdf_obj, UnionSDF):
        sub_funcs = [
            skrobot_sdf_to_casadi_sdf(
                sub,
                box_corner_radius=box_corner_radius,
                smooth_union_k=smooth_union_k,
                _counter=_counter,
            )
            for sub in sdf_obj.sdf_list
        ]
        if smooth_union_k is not None and smooth_union_k > 0.0:
            return casadi_sdf_smooth_union(
                *sub_funcs, k=smooth_union_k, name_prefix=f"smooth_union_{idx}"
            )
        return casadi_sdf_union(*sub_funcs, name_prefix=f"union_{idx}")

    if isinstance(sdf_obj, CylinderSDF):
        local_func = build_casadi_cylindersdf_func(sdf_obj, name_prefix=f"cyl_{idx}")
    elif isinstance(sdf_obj, BoxSDF):
        local_func = build_casadi_boxsdf_func(
            sdf_obj, box_corner_radius=box_corner_radius, name_prefix=f"box_{idx}"
        )
    elif isinstance(sdf_obj, SphereSDF):
        local_func = build_casadi_spheresdf_func(sdf_obj, name_prefix=f"sphere_{idx}")
    elif isinstance(sdf_obj, GridSDF):
        local_func = build_casadi_gridsdf_func(sdf_obj, name_prefix=f"grid_{idx}")
    else:
        raise NotImplementedError(f"Unsupported skrobot SDF class: {type(sdf_obj)}")

    coords = getattr(sdf_obj, 'coords', None)
    if coords is not None:
        return wrap_casadi_sdf_with_coords(
            local_func, coords, name_prefix=f"sdf_{idx}"
        )
    return local_func


# =============================================================================
# 3. CasADi + IPOPT Tendon Wrapping Solver (Full Automatic Differentiation)
# =============================================================================
def create_casadi_ipopt_tendon_solver(
    m,
    sdf_casadi_func,
    k_line=1.0,
    k_contact=10.0,
    l_tol=1e-8,
    max_iter=200,
    ipopt_print_level=0,
):
    # Purely symbolic decision vector x_vec (3*m x 1) as required by ca.nlpsol
    x_vec = ca.MX.sym("x", 3 * m)
    p_param = ca.MX.sym("p", 6)

    # Reshape x_vec (row-major [x0,y0,z0, x1,y1,z1, ...]) into (3 x m) matrix
    X_mat = ca.reshape(x_vec, 3, m)
    p_start = p_param[0:3]
    p_end = p_param[3:6]

    X_ext = ca.horzcat(p_start, X_mat, p_end)

    # 1. Elastic spring potential energy
    diffs = X_ext[:, 1:] - X_ext[:, :-1]
    E_line = 0.5 * k_line * ca.sumsqr(diffs)

    # 2. Contact penalty potential energy
    sdf_map = sdf_casadi_func.map(m)
    d_vec = sdf_map(X_mat)
    penetration = ca.fmin(d_vec, 0.0)
    E_contact = 0.5 * k_contact * ca.sumsqr(penetration)

    total_energy = E_line + E_contact

    nlp = {
        "x": x_vec,
        "p": p_param,
        "f": total_energy,
    }

    opts = {
        "print_time": True,
        "ipopt.print_level": ipopt_print_level,
        "ipopt.max_iter": max_iter,
        "ipopt.tol": l_tol,
        "ipopt.acceptable_tol": l_tol * 10.0,
        "ipopt.hessian_approximation": "exact",
        "ipopt.sb": "yes",
    }

    ipopt_solver = ca.nlpsol("tendon_ipopt", "ipopt", nlp, opts)

    grad_f = ca.gradient(total_energy, x_vec)
    grad_fn = ca.Function("grad_fn", [x_vec, p_param], [ca.norm_2(grad_f)])

    def solve(x0, p):
        res = ipopt_solver(x0=x0, p=p)
        x_opt = np.asarray(res["x"]).flatten()
        stats = ipopt_solver.stats()
        f_norm = float(grad_fn(x_opt, p))
        return {
            "x": x_opt,
            "iter": stats.get("iter_count", -1),
            "f_norm": f_norm,
            "success": stats.get("success", False),
            "return_status": stats.get("return_status", ""),
        }

    return solve


# =============================================================================
# 4. Viser Visualization Helpers
# =============================================================================
def add_coords_path(
    viewer,
    coords_list,
    name="/trajectory",
    color=(255, 0, 0),
    line_width=3.0,
):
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


def beta_acute(alpha):
    return 2.0 * np.arctan(((3 - 2 * np.sqrt(2)) * np.sin(alpha)) / (1 - np.cos(alpha)))


# =============================================================================
# 5. Main Execution
# =============================================================================
def main():
    robot_fk_model = skrobot.models.urdf.RobotModelFromURDF(urdf_file="./urdf/two_link_fk.urdf")
    robot_ik_model = skrobot.models.urdf.RobotModelFromURDF(urdf_file="./urdf/two_link_ik.urdf")

    ik_tip = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.75, 0.75, 0.75, 0.5))
    ik_tip.translate((0, 0, 0))
    robot_ik_model.ee_link.assoc(ik_tip, relative_coords='local')

    femur_link = skrobot.model.MeshLink('./urdf/femur_sdf.stl', with_sdf=True)
    femur_link.set_color([0.75, 0.75, 0.75, 0.5])
    femur_link.translate((0.0, 0.015, 0.0))
    robot_ik_model.ee_link.assoc(femur_link, relative_coords='local')

    tibia_link = skrobot.model.MeshLink('./urdf/tibia_sdf.stl', with_sdf=True)
    tibia_link.set_color([0.75, 0.75, 0.75, 0.5])
    tibia_link.translate((0.0, 0.0, 0.016))
    robot_fk_model.tibia.assoc(tibia_link, relative_coords='local')

    attachment_tibia_side = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_tibia_side.translate((0, 0.035, 0.015))
    robot_fk_model.tibia.assoc(attachment_tibia_side, relative_coords='local')

    attachment_tibia_forward = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.0))
    attachment_tibia_forward.translate((0.01, 0.02, -0.01))
    robot_fk_model.tibia.assoc(attachment_tibia_forward, relative_coords='local')

    attachment_tibia_backward = skrobot.model.Sphere(radius=(0.005), color=(0, 1, 0, 0.5))
    attachment_tibia_backward.translate((-0.01, 0.02, -0.01))
    robot_fk_model.tibia.assoc(attachment_tibia_backward, relative_coords='local')

    attachment_tibia_list = [
        attachment_tibia_side,
        attachment_tibia_forward,
        attachment_tibia_backward,
    ]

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

    ligament_via_femur = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5))
    ligament_via_femur.translate((0.0, 0.05, 0.0))
    robot_ik_model.ee_link.assoc(ligament_via_femur, relative_coords='local')

    ligament_via_tibia = skrobot.model.Box(extents=(0.01, 0.01, 0.01), face_colors=(0.0, 0.75, 0.75, 0.5))
    ligament_via_tibia.translate((0.0, 0.05, 0.0))
    robot_fk_model.tibia.assoc(ligament_via_tibia, relative_coords='local')

    alpha = np.pi * 1.0 / 16.0
    beta = beta_acute(alpha)
    theta = -alpha + beta

    robot_fk_model.joint2.joint_angle(alpha - np.pi)
    robot_ik_model.joint1.joint_angle(-beta_acute(alpha))
    robot_ik_model.joint2.joint_angle(alpha - np.pi)
    robot_fk_model.joint3.joint_angle(-np.pi * 1 / 4)

    union_sdf = UnionSDF([femur_link._sdf, tibia_link._sdf])

    t_build = time.perf_counter()
    target_sdf_casadi = skrobot_sdf_to_casadi_sdf(
        union_sdf,
        box_corner_radius=0.002,
        smooth_union_k=0.006,
    )
    print(f"[CASADI SDF BUILD] Built in {(time.perf_counter() - t_build) * 1000.0:.2f} ms")

    waypoint_coords = [
        Coordinates(pos=attachment_femur_list[5].worldpos()),
        Coordinates(pos=ligament_via_femur.worldpos()),
        Coordinates(pos=ligament_via_tibia.worldpos()),
        Coordinates(pos=attachment_tibia_list[2].worldpos()),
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

    solver = create_casadi_ipopt_tendon_solver(
        m=m,
        sdf_casadi_func=target_sdf_casadi,
        k_line=1.0,
        k_contact=100.0,
        l_tol=1e-8,
        max_iter=200,
        ipopt_print_level=0,
    )

    p_param = np.concatenate([p_start_val, p_end_val])
    t0 = time.perf_counter()
    sol = solver(x0=iter_points_init, p=p_param)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    x_opt = sol['x']
    tendon_points_opt = np.concatenate(
        [p_start_val, x_opt, p_end_val]
    ).reshape(-1, 3)
    print(
        f"[CASADI IPOPT AD] Finished in {elapsed_ms:.2f} ms "
        f"(iters: {sol['iter']}, f_norm: {sol['f_norm']:.3e}, status: {sol['return_status']})"
    )

    viewer = ViserViewer()

    @viewer._server.on_client_connect
    def _(client) -> None:
        client.camera.position = (0.25, 0.25, 0.20)
        client.camera.look_at = (0.0, 0.0, 0.0)

    viewer.add(robot_fk_model)
    viewer.add(robot_ik_model)
    viewer.add(femur_link)
    viewer.add(tibia_link)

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
        name="/waypoints",
        points=keypoints.astype(np.float32),
        colors=(0, 220, 100),
        point_size=0.004,
    )

    viewer.show()
    viewer.wait_until_close()


if __name__ == "__main__":
    main()