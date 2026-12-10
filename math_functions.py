import numpy as np
def block_tridiag(N=4, block_size=3):
    # Definitions
    I = np.eye(block_size)
    O = np.zeros((block_size, block_size))
    D = -2 * I

    # Initialize
    A = np.zeros((N * block_size, N * block_size))

    # Filling blocks
    for i in range(N):
        A[i*block_size:(i+1)*block_size, i*block_size:(i+1)*block_size] = D  # Diag

        if i > 0:
            A[i*block_size:(i+1)*block_size, (i-1)*block_size:i*block_size] = I  # Down
            A[(i-1)*block_size:i*block_size, i*block_size:(i+1)*block_size] = I  # Up

    return A

def compute_normals(points_world, sdf_func, epsilon=1e-4):
    """
    Compute normal vector at each point using numerical gradient

    Parameters
    ----------
    points_world : np.ndarray, shape (N, 3)
        points to calculate the normals (world frame)
    sdf_func : callable
        SDF object that has (__call__) method
    epsilon : float
        epsilon to calculate the numerical gradient

    Returns
    -------
    normals_world : np.ndarray, shape (N, 3)
        Normal vector at each point (world frame). The length is 1.0.
    """
    points_world = np.atleast_2d(points_world)
    normals = np.zeros_like(points_world)

    # Calculate numerical gradient of SDF at each point by calculating SDF(x+epsilon) and SDF(x-epsilon)
    for i in range(3):  # x, y, z
        delta = np.zeros(3)
        delta[i] = epsilon
        sdf_plus = sdf_func(points_world + delta)
        sdf_minus = sdf_func(points_world - delta)
        normals[:, i] = (sdf_plus - sdf_minus) / (2 * epsilon)

    # Normalizing the length of each normal vector
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    norm[norm == 0] = 1.0  # to avoid zero division
    normals_normalized = normals / norm
    return normals_normalized


def compute_hessians(points_world, sdf_func, epsilon=1e-4):
    """
    Compute Hessian (=double differentials of SDF) by numerical gradient

    Parameters
    ----------
    points_world : np.ndarray, shape (N, 3)
        points to evaluate SDF (world frame)
    sdf_func : callable
        Target SDF object
    epsilon : float
        epsilon to calculate the numerical gradient

    Returns
    -------
    hessians : np.ndarray, shape (N, 3, 3)
        Hessian matrix (symmetrical) at each point
    """
    points_world = np.atleast_2d(points_world)
    N = points_world.shape[0]
    hessians = np.zeros((N, 3, 3))

    # unit vector (x-, y-, z- axes) 
    eye = np.eye(3)

    for i in range(3):         # ddf/dxx, ddf/dxy, ddf/dxz, ddf/dyy, ddf/dyz, ddf/dzz
        for j in range(i, 3):  # symmetrical = calculated only when i<=j
            di = eye[i] * epsilon
            dj = eye[j] * epsilon

            if i == j:
                f_plus  = sdf_func(points_world + di)
                f       = sdf_func(points_world)
                f_minus = sdf_func(points_world - di)
                d2f = (f_plus - 2 * f + f_minus) / (epsilon ** 2)
            else:
                f_pp = sdf_func(points_world + di + dj)
                f_pm = sdf_func(points_world + di - dj)
                f_mp = sdf_func(points_world - di + dj)
                f_mm = sdf_func(points_world - di - dj)
                d2f = (f_pp - f_pm - f_mp + f_mm) / (4 * epsilon ** 2)

            hessians[:, i, j] = d2f
            if i != j:
                hessians[:, j, i] = d2f  # utilizing symmetry

    return hessians