import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
import time

print("NumPy:", np.__version__)
print("CasADi:", ca.__version__)

# IPOPT solver test
x = ca.MX.sym('x')
nlp = {'x': x, 'f': (x - 2)**2}

solver = ca.nlpsol('test_solver', 'ipopt', nlp)

result = solver(x0=0)

print("IPOPT test result:", float(result['x']))


# --- Common Helper Functions ---
def split_with_remainder_at_end(total: int, n_parts: int) -> np.ndarray:
    base = total // n_parts
    remainder = total % n_parts
    parts = np.full(n_parts, base, dtype=int)
    parts[-1] += remainder
    return parts

def divide_segment_with_waypoints(points, divisions):
    if len(divisions) != len(points) - 1:
        raise ValueError("len(divisions) should be equal to len(points) -1.")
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


# --- O(m) Block Tridiagonal Solver (Block Thomas Algorithm) ---
def solve_block_tridiagonal(A_sub, B_diag, C_sup, rhs):
    """
    Solves a block tridiagonal system M * x = rhs in O(m) time,
    where each block is a 3x3 matrix.
    
    Parameters:
        A_sub  : (m, 3, 3) lower diagonal blocks (A_sub[0] is unused)
        B_diag : (m, 3, 3) main diagonal blocks
        C_sup  : (m, 3, 3) upper diagonal blocks (C_sup[m-1] is unused)
        rhs    : (m, 3)    right-hand side vectors
    Returns:
        x      : (m, 3)    solution vectors
    """
    m = B_diag.shape[0]
    c_star = np.zeros((m, 3, 3))
    d_star = np.zeros((m, 3))

    # Forward sweep
    c_star[0] = np.linalg.solve(B_diag[0], C_sup[0])
    d_star[0] = np.linalg.solve(B_diag[0], rhs[0])

    for i in range(1, m):
        denom = B_diag[i] - A_sub[i] @ c_star[i - 1]
        if i < m - 1:
            c_star[i] = np.linalg.solve(denom, C_sup[i])
        d_star[i] = np.linalg.solve(denom, rhs[i] - A_sub[i] @ d_star[i - 1])

    # Backward substitution
    x = np.zeros((m, 3))
    x[-1] = d_star[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] @ x[i + 1]

    return x


# --- Factory Function for Tendon Wrapping Solver ---
def create_tendon_solver(
    m,
    solver_type='newton',
    k_line=1.0,
    k_contact=10.0,
    damping=None,
    l_tol=1e-8,
    max_iter=200
):
    """
    Builds a tendon wrapping solver using either:
      - 'casadi': Nonlinear optimization (IPOPT) minimizing potential energy.
      - 'newton': Damped Newton method with O(m) block tridiagonal matrix solve (Lloyd et al., 2021).
    """
    if solver_type not in ('casadi', 'newton'):
        raise ValueError("solver_type must be 'casadi' or 'newton'.")

    # Paper recommendation (Section III-B / Supplemental I): D = 10 * K / m^2
    if damping is None:
        damping = 10.0 * k_line / (m ** 2)

    def build_solver_with_sdf_expr(sdf_expr_func):
        # =====================================================================
        # OPTION 1: CasADi IPOPT Solver (Energy Minimization)
        # =====================================================================
        if solver_type == 'casadi':
            X_sym = ca.MX.sym('X', 3 * m)
            p_start_sym = ca.MX.sym('p_start', 3)
            p_end_sym = ca.MX.sym('p_end', 3)

            # Elastic energy
            E_line = 0.5 * k_line * ca.sumsqr(X_sym[0:3] - p_start_sym)
            for j in range(m - 1):
                p_curr = X_sym[j*3 : (j+1)*3]
                p_next = X_sym[(j+1)*3 : (j+2)*3]
                E_line += 0.5 * k_line * ca.sumsqr(p_next - p_curr)
            E_line += 0.5 * k_line * ca.sumsqr(p_end_sym - X_sym[(m-1)*3 : m*3])

            # Contact energy
            E_contact = 0.0
            for j in range(m):
                p_j = X_sym[j*3 : (j+1)*3]
                sdf_j = sdf_expr_func(p_j)
                penetration = ca.fmin(sdf_j, 0.0)
                E_contact += 0.5 * k_contact * (penetration ** 2)

            objective = E_line + E_contact
            nlp = {'x': X_sym, 'f': objective, 'p': ca.vcat([p_start_sym, p_end_sym])}
            opts = {'ipopt.print_level': 0, 'ipopt.max_iter': max_iter, 'ipopt.tol': l_tol}
            nlp_solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

            def solve_casadi(x0, p):
                sol = nlp_solver(x0=x0, p=p)
                return {'x': np.array(sol['x']).flatten(), 'iter': -1}

            return solve_casadi

        # =====================================================================
        # OPTION 2: Paper's Damped Newton Method (Block Tridiagonal Matrix)
        # =====================================================================
        elif solver_type == 'newton':
            # Use CasADi AD once to compile fast vectorized evaluators for:
            # phi(x), grad_phi(x) = n, and hess_phi(x) = nabla^2 phi(x)
            p_sym = ca.MX.sym('p', 3)
            phi_sym = sdf_expr_func(p_sym)
            hess_sym, grad_sym = ca.hessian(phi_sym, p_sym)

            # Map over all m knots simultaneously for high speed in Python
            P_mat_sym = ca.MX.sym('P_mat', 3, m)
            eval_single = ca.Function('eval_sdf', [p_sym], [phi_sym, grad_sym, hess_sym])
            eval_mapped = eval_single.map(m)
            phi_all_sym, grad_all_sym, hess_all_sym = eval_mapped(P_mat_sym)
            eval_sdf_batch = ca.Function(
                'eval_sdf_batch',
                [P_mat_sym],
                [phi_all_sym, grad_all_sym, hess_all_sym]
            )

            I3 = np.eye(3)

            def compute_forces_and_jacobian(X, p_start, p_end):
                """
                Computes net force vector f (Eq. 1-3) and local stiffness matrix K_stiff = df/dx (Eq. 5).
                """
                # Evaluate SDF, gradient, and Hessian for all m knots
                d_res, grad_res, hess_res = eval_sdf_batch(X.T)
                d = np.array(d_res).flatten()                    # (m,)
                n = np.array(grad_res).T                         # (m, 3)
                H = np.array(hess_res).reshape(3, m, 3).transpose(1, 0, 2)  # (m, 3, 3)

                # Elastic wrap forces: f_line_k = K * (x_{k+1} - 2*x_k + x_{k-1})
                X_ext = np.vstack([p_start, X, p_end])
                f_total = k_line * (X_ext[2:] - 2.0 * X_ext[1:-1] + X_ext[:-2])

                # Contact forces (Eq. 1) & contact stiffness blocks (Eq. 5)
                in_contact = d < 0.0
                nabla_fc = np.zeros((m, 3, 3))

                if np.any(in_contact):
                    d_c = d[in_contact, None]       # (n_c, 1)
                    n_c = n[in_contact]             # (n_c, 3)
                    H_c = H[in_contact]             # (n_c, 3, 3)

                    # f_{c,k} = -K_c * d_k * n_k
                    f_total[in_contact] += -k_contact * d_c * n_c

                    # nabla f_{c,k} = -K_c * n_k * n_k^T - K_c * d_k * nabla^2 phi(x_k)
                    nnT = n_c[:, :, None] * n_c[:, None, :]
                    nabla_fc[in_contact] = -k_contact * nnT - k_contact * d_c[:, :, None] * H_c

                return f_total, nabla_fc, in_contact

            def solve_newton(x0, p):
                X = x0.reshape(m, 3).copy()
                p_start = p[:3]
                p_end = p[3:]

                # Estimate initial strand length l for convergence tolerance f_tol (Section III-B)
                X_init_ext = np.vstack([p_start, X, p_end])
                l_est = np.sum(np.linalg.norm(np.diff(X_init_ext, axis=0), axis=1))
                f_tol = (k_line * max(l_est, 1e-6) / np.sqrt(m)) * l_tol

                # Constant off-diagonal blocks of K_stiff: K * I
                A_sub = np.broadcast_to(k_line * I3, (m, 3, 3)).copy()
                C_sup = np.broadcast_to(k_line * I3, (m, 3, 3)).copy()
                base_diag = (damping + 2.0 * k_line) * I3

                f, nabla_fc, prev_contact = compute_forces_and_jacobian(X, p_start, p_end)
                f_norm = np.linalg.norm(f)

                it = 0
                for it in range(1, max_iter + 1):
                    if f_norm < f_tol:
                        break

                    # System matrix: (D*I - K_stiff) = (D + 2K)*I - nabla_fc on main diagonal,
                    # and -K*I on sub/super diagonals (Eq. 5 & 6)
                    B_diag = base_diag[None, :, :] - nabla_fc
                    delta_X = solve_block_tridiagonal(-A_sub, B_diag, -C_sup, f)

                    # Step-size adjustment alpha with backtracking line search (Section III-A)
                    alpha = 1.0
                    for _ in range(10):
                        X_cand = X + alpha * delta_X
                        f_cand, nabla_fc_cand, curr_contact = compute_forces_and_jacobian(
                            X_cand, p_start, p_end
                        )
                        f_cand_norm = np.linalg.norm(f_cand)

                        # Accept step if residual decreases or doesn't blow up significantly
                        if f_cand_norm <= f_norm * 1.05 or alpha < 1e-3:
                            break
                        alpha *= 0.5

                    X = X_cand
                    f = f_cand
                    nabla_fc = nabla_fc_cand
                    f_norm = f_cand_norm

                return {'x': X.flatten(), 'iter': it, 'f_norm': f_norm}

            return solve_newton

    return build_solver_with_sdf_expr


# --- Concrete SDF Geometry Definitions (Users can add more freely) ---
def sdf_cylinder(p, radius=0.5, height=2.0):
    d = ca.sqrt(p[0]**2 + p[1]**2) - radius
    return ca.fmax(d, ca.fabs(p[2]) - height / 2.0)

def sdf_sphere(p, radius=0.6, center=None):
    if center is None:
        center = [0.0, 0.2, 0.0] # A sphere with a slightly offset center
    return ca.norm_2(p - ca.MX(center)) - radius

def sdf_rectangle(p, sx=0.5, sy=0.3, height=2.0):
    """
    SDF for a centered rectangular cuboid.
    sx, sy: Half-lengths from the center to each side.
    height: Height along the Z-axis.
    """
    # 1. Calculate the rectangular SDF on the XY plane
    # Absolute the XY coordinates of point p, and compute the difference from the size (outward overflow)
    d_xy = ca.fabs(p[0:2]) - ca.vertcat(sx, sy)
    
    # Distance component when outside (norm of max(d, 0))
    ext_dist_xy = ca.norm_2(ca.fmax(d_xy, 0.0))
    # Distance component when inside (negative distance to the closest edge)
    int_dist_xy = ca.fmin(ca.fmax(d_xy[0], d_xy[1]), 0.0)
    
    sdf_xy = ext_dist_xy + int_dist_xy
    
    # 2. Extrusion processing along the Z-axis (height)
    return ca.fmax(sdf_xy, ca.fabs(p[2]) - height / 2.0)

def sdf_rounded_rectangle(p, sx=0.5, sy=0.3, r=0.1, height=2.0):
    """
    SDF for a rounded rectangular cuboid.
    sx, sy: Half-lengths from the center to the original corners before rounding.
    r: Radius of the corners (*The shape expands outward by this radius).
    height: Height along the Z-axis.
    """
    # The basic idea is the same as the rectangle, but the radius 'r' is subtracted from the size beforehand.
    d_xy = ca.fabs(p[0:2]) - ca.vertcat(sx - r, sy - r)
    
    ext_dist_xy = ca.norm_2(ca.fmax(d_xy, 0.0))
    int_dist_xy = ca.fmin(ca.fmax(d_xy[0], d_xy[1]), 0.0)
    
    # Subtracting the radius 'r' at the end smoothly rounds the corners.
    sdf_xy = ext_dist_xy + int_dist_xy - r
    
    # Extrusion processing along the Z-axis (height)
    return ca.fmax(sdf_xy, ca.fabs(p[2]) - height / 2.0)


# --- SDF Transformations & CSG Operations (Union / Smooth Union) ---
def sdf_translate(p, offset, sdf_func):
    """Translates an SDF by offset = [dx, dy, dz]."""
    return sdf_func(p - ca.MX(offset))

def sdf_union(*sdf_funcs):
    """
    Exact Union of multiple SDFs: min(d1, d2, ...).
    Best when obstacles are separated or when using 'casadi' solver.
    """
    def _union(p):
        d = sdf_funcs[0](p)
        for f in sdf_funcs[1:]:
            d = ca.fmin(d, f(p))
        return d
    return _union

def sdf_smooth_union(sdf_func1, sdf_func2, k=0.05):
    """
    C^2-continuous Smooth Union (Polynomial Smooth Min) of two SDFs.
    Prevents gradient/Hessian discontinuities at intersections, making
    Newton's method converge smoothly on overlapping composite shapes.
    """
    def _smooth_union(p):
        d1 = sdf_func1(p)
        d2 = sdf_func2(p)
        h = ca.fmax(k - ca.fabs(d1 - d2), 0.0) / k
        return ca.fmin(d1, d2) - (h * h * h) * k / 6.0
    return _smooth_union


def main():
    # =========================================================================
    # Switch solver here: 'newton' (Lloyd et al. 2021) or 'casadi' (IPOPT NLP)
    # =========================================================================
    SOLVER_TYPE = 'newton'  # <-- 'newton' または 'casadi' に切り替え可能

    # 1. Generate initial collision-free tendon configuration
    segments = 30
    keysegments = 2
    keypoints = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([-1.0, 0.0, 0.0])
    ]
    tendon_points = divide_segment_with_waypoints(
        keypoints, split_with_remainder_at_end(segments, keysegments)
    )

    all_points = tendon_points.copy().reshape(tendon_points.size)
    iter_points_init = all_points[3:-3]
    p_start_val = all_points[:3]
    p_end_val = all_points[-3:]

    m = int(len(iter_points_init) / 3)

    # 2. Initialize solver factory (Paper defaults: k_line=1.0, k_contact=10.0)
    solver_factory = create_tendon_solver(
        m=m,
        solver_type=SOLVER_TYPE,
        k_line=1.0,
        k_contact=10.0,
        l_tol=1e-8,
        max_iter=200
    )

    # 3. Build the solver with target SDF geometry
    # target_sdf = lambda p: sdf_cylinder(p, radius=0.5, height=2.0)
    # target_sdf = lambda p: sdf_sphere(p, radius=0.6)
    # target_sdf = lambda p: sdf_rectangle(p, sx=0.5, sy=0.3, height=2.0)
    target_sdf = lambda p: sdf_rounded_rectangle(p, sx=0.5, sy=0.5, r=0.1, height=2.0)



    # -------------------------------------------------------------------------
    # Boolean add of distant cylinder and sphere
    # -------------------------------------------------------------------------
    # obs1 = lambda p: sdf_cylinder(p - ca.MX([0.35, 0.1, 0.0]), radius=0.35, height=2.0)
    # obs2 = lambda p: sdf_sphere(p, radius=0.4, center=[-0.4, -0.1, 0.0])
    # target_sdf = sdf_union(obs1, obs2)

    # -------------------------------------------------------------------------
    # Boolean smooth add of overwrapping cylinder and sphere
    # -------------------------------------------------------------------------
    obs1 = lambda p: sdf_cylinder(p - ca.MX([0.2, 0.1, 0.0]), radius=0.4, height=2.0)
    obs2 = lambda p: sdf_sphere(p, radius=0.45, center=[-0.2, 0.15, 0.0])
    target_sdf = sdf_smooth_union(obs1, obs2, k=0.08)

    solver = solver_factory(target_sdf)

    # 4. Execute solver
    p_param = np.concatenate([p_start_val, p_end_val])
    t0 = time.perf_counter()
    sol = solver(x0=iter_points_init, p=p_param)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Retrieve optimization results
    x_opt = sol['x']
    tendon_points_opt = np.concatenate([p_start_val, x_opt, p_end_val]).reshape(-1, 3)

    print(f"[{SOLVER_TYPE.upper()}] Finished in {elapsed_ms:.2f} ms (iters: {sol['iter']})")

    # --- Visualization ---
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(tendon_points_opt[:, 0], tendon_points_opt[:, 1], tendon_points_opt[:, 2],
            label=f'Optimized Tendon ({SOLVER_TYPE})', color='k')
    ax.scatter(tendon_points_opt[:, 0], tendon_points_opt[:, 1], tendon_points_opt[:, 2],
               color='r', s=15)
    ax.plot(tendon_points[:, 0], tendon_points[:, 1], tendon_points[:, 2],
            label='Initial Guess', color='gray', linestyle=':')

    theta = np.linspace(0, 2.0 * np.pi, 100)
    ax.plot(0.5 * np.cos(theta), 0.5 * np.sin(theta), 0,
            color='blue', linestyle='--', label='Obstacle Bound')

    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(f"Tendon Wrapping Solver ({SOLVER_TYPE})")
    ax.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()