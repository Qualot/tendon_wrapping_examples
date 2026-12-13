from .common import (
    compute_tendon_length,
    divide_segment_with_waypoints,
    split_with_remainder_at_end,
)
from .numpy_solver import NumpyTendonSolver
from .numba_solver import NumbaTendonSolver


def create_tendon_solver(
    backend: str,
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
    """Factory returning a unified solver instance ('numpy' or 'numba')."""
    backend_lower = backend.lower()
    if backend_lower == "numpy":
        return NumpyTendonSolver(
            sdf_obj=sdf_obj,
            m=m,
            k_line=k_line,
            k_contact=k_contact,
            damping=damping,
            l_tol=l_tol,
            max_iter=max_iter,
            box_corner_radius=box_corner_radius,
            smooth_union_k=smooth_union_k,
        )
    elif backend_lower == "numba":
        return NumbaTendonSolver(
            sdf_obj=sdf_obj,
            m=m,
            k_line=k_line,
            k_contact=k_contact,
            damping=damping,
            l_tol=l_tol,
            max_iter=max_iter,
            box_corner_radius=box_corner_radius,
            smooth_union_k=smooth_union_k,
        )
    else:
        raise ValueError(f"Unsupported backend '{backend}'. Choose 'numpy' or 'numba'.")


__all__ = [
    "create_tendon_solver",
    "NumpyTendonSolver",
    "NumbaTendonSolver",
    "compute_tendon_length",
    "divide_segment_with_waypoints",
    "split_with_remainder_at_end",
]