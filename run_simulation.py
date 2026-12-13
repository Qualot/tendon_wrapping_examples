import csv
import time
from typing import Dict, List, Optional
import numpy as np

from models import CylinderBoxObstacleModel, KneeJointModel, TendonSceneModel
from models.knee import beta_acute  # for csv plot
from solvers import (
    create_tendon_solver,
    divide_segment_with_waypoints,
    split_with_remainder_at_end,
)
from viz import TendonAnimator


def run_tendon_simulation(
    model: TendonSceneModel,
    state_sequence: List[Dict],
    backend: str = "numba",
    segments: int = 40,
    box_corner_radius: float = 0.002,
    smooth_union_k: float = 0.006,
    camera_pos=(0.25, 0.25, 0.20),
    waypoint_size: float = 0.004,
    sleep_dt: float = 0.015,
    show_initial_curve: bool = False, 
    csv_path: Optional[str] = None,  
):
    """Run single-step or multi-step animated tendon wrapping simulation."""
    if len(state_sequence) == 0:
        state_sequence = [{}]

    # 1. Initialize first state and discretize initial tendon path
    model.set_state(**state_sequence[0])
    waypoints_init = np.array([c.worldpos() for c in model.get_tendon_waypoints()])
    tendon_pts_init = divide_segment_with_waypoints(
        waypoints_init, split_with_remainder_at_end(segments, len(waypoints_init) - 1)
    )

    x_current = tendon_pts_init[1:-1].reshape(-1).copy()
    m = len(x_current) // 3

    # 2. Build solver ('numpy' or 'numba') and warm up JIT if needed
    solver = create_tendon_solver(
        backend=backend,
        sdf_obj=model.get_sdf(),
        m=m,
        k_line=1.0,
        k_contact=1.0,
        l_tol=1e-8,
        max_iter=200,
        box_corner_radius=box_corner_radius,
        smooth_union_k=smooth_union_k,
    )
    _ = solver.solve(x0=x_current, p_start=waypoints_init[0], p_end=waypoints_init[-1])

    # 3. Initialize Viser animator
    animator = TendonAnimator(
        visual_objects=model.get_visual_objects(),
        camera_pos=camera_pos,
        camera_look_at=(0.0, 0.0, 0.0),
    )

    # 4. Run trajectory sweep with warm-starting
    solve_times_us = []
    iters_list = []
    curved_lengths = []
    straight_lengths = []

    if csv_path is not None:
        csv_rows = []
        header = ["i", "alpha", "beta", "theta", "phi", "straight", "curved"]
        print(",".join(header))
    else:
        print(f"[{backend.upper()}] Starting simulation ({len(state_sequence)} steps)...")


    for step_idx, state_kwargs in enumerate(state_sequence):
        model.set_state(**state_kwargs)
        solver.update_poses()

        waypoints = np.array([c.worldpos() for c in model.get_tendon_waypoints()])
        p_start, p_end = waypoints[0], waypoints[-1]

        # waypoints initialization from current attachment / via points
        tendon_pts_step_init = divide_segment_with_waypoints(
            waypoints, split_with_remainder_at_end(segments, len(waypoints) - 1)
        )
        x0_step = tendon_pts_step_init[1:-1].reshape(-1)

        t0 = time.perf_counter()
        res = solver.solve(x0=x0_step, p_start=p_start, p_end=p_end)
        dt_us = (time.perf_counter() - t0) * 1e6

        iters_list.append(res["iter"])
        curved_lengths.append(res["curved"])
        straight_lengths.append(res["straight"])
        solve_times_us.append(dt_us)

        alpha = state_kwargs.get("alpha", np.pi / 4.0)
        phi = state_kwargs.get("phi", 0.0)
        beta = float(beta_acute(alpha))
        theta = float(-alpha + beta)

        # CSV output
        if csv_path is not None:  
            row = [step_idx, alpha, beta, theta, phi, res["straight"], res["curved"]]
            csv_rows.append(row)
            print(",".join(map(str, row)))

        animator.update(
            tendon_points=res["points"],
            waypoints=waypoints,
            init_points=tendon_pts_step_init if show_initial_curve else None,
            waypoint_size=waypoint_size,
        )

        if len(state_sequence) > 1 and sleep_dt > 0.0:
            time.sleep(sleep_dt)

    if csv_path is not None:
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(csv_rows)

    solve_times_arr = np.array(solve_times_us)
    iters_arr = np.array(iters_list)
    straight_arr = np.array(straight_lengths)
    curved_arr = np.array(curved_lengths)

    print(
        f"[{backend.upper()}] Complete | "
        f"Mean solve: {solve_times_arr.mean():.1f} us | "
        f"Mean iters: {iters_arr.mean():.1f} | "
        f"Straight Length range: [{straight_arr.min():.5f}, {straight_arr.max():.5f}] m"
        f"Curved Length range: [{curved_arr.min():.5f}, {curved_arr.max():.5f}] m"
    )

    animator.wait_until_close()
    return curved_arr


if __name__ == "__main__":
    # --- Example A: Knee Joint Model (100-step sweep with Numba or NumPy) ---
    # knee_model = KneeJointModel(urdf_dir="./urdf")
    # alphas = np.linspace(np.pi / 4.0, np.pi / 10.0, 10)
    # phis = np.linspace(np.pi / 4.0, -np.pi / 4.0, 10)
    # knee_states = [
    #     {"alpha": float(a), "phi": float(p)}
    #     for a in alphas
    #     for p in phis
    # ]

    # run_tendon_simulation(
    #     model=knee_model,
    #     state_sequence=knee_states,
    #     backend="numba",  # Switch between "numba" and "numpy"
    #     box_corner_radius=0.002,
    #     smooth_union_k=0.006,
    #     camera_pos=(0.25, 0.25, 0.20),
    #     waypoint_size=0.004, 
    #     sleep_dt=0.0,
    #     csv_path="tendon_length.csv",  # None if unnecessary
    # )

    # --- Example B: Cylinder + Box UnionSDF Model (Animated rotation) ---
    prim_model = CylinderBoxObstacleModel()
    prim_states = [
        {"cyl_angle_x": np.deg2rad(15 + 30 * np.sin(t)), "box_angle_z": np.deg2rad(25 - 20 * np.cos(t))}
        for t in np.linspace(0, 2 * np.pi, 100)
    ]
    run_tendon_simulation(
        model=prim_model,
        state_sequence=prim_states,
        backend="numba",
        box_corner_radius=0.002,
        smooth_union_k=0.006,
        camera_pos=(2.0, 2.0, 1.5),
        waypoint_size=0.04,
        show_initial_curve=True,
    )