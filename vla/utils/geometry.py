import numpy as np


def so3_to_matrix(so3) -> np.ndarray:
    """Convert a 2x3 partial SO(3) representation (first two rows) to a full 3x3 rotation matrix.

    Expects a flat array-like of length 6 representing the first two rows of a rotation matrix.
    """
    R1_partial = np.array(so3).reshape(2, 3)
    eps = 1e-8
    R1_norm = np.linalg.norm(R1_partial[0])
    R2_norm = np.linalg.norm(R1_partial[1])
    if R1_norm < eps:
        R1_norm = eps
    if R2_norm < eps:
        R2_norm = eps
    R1_partial[0] /= R1_norm
    R1_partial[1] /= R2_norm
    R1_third_row = np.cross(R1_partial[0], R1_partial[1])
    R1_third_row_norm = np.linalg.norm(R1_third_row)
    if R1_third_row_norm < eps:
        R1_third_row_norm = eps
    R1_third_row /= R1_third_row_norm
    R1 = np.vstack((R1_partial, R1_third_row))
    return R1


def quat_to_matrix(quat) -> np.ndarray:
    """Convert a quaternion [x, y, z, w] to a 3x3 rotation matrix."""
    quat = np.array(quat, dtype=np.float64)
    quat = quat / np.linalg.norm(quat)
    x, y, z, w = quat
    R = np.array([
        [1 - 2 * y ** 2 - 2 * z ** 2, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x ** 2 - 2 * z ** 2, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x ** 2 - 2 * y ** 2],
    ])
    return R


def matrix_to_so3(R1) -> np.ndarray:
    """Convert a 3x3 rotation matrix to its 2x3 partial (first two rows) flat representation."""
    R1 = np.array(R1).reshape(3, 3)
    R1_partial = R1[:2]
    return R1_partial.flatten()


if __name__ == "__main__":
    SO3_1 = np.array([0, 0, 0, 0, 0, 0]).astype(np.float64)
    SO3_2 = np.array([0, 0, 0, 0, 0, 0]).astype(np.float64)
    R1 = so3_to_matrix(SO3_1)
    R2 = so3_to_matrix(SO3_2)
    T_1 = np.array([0, 0, 0]).astype(np.float64)
    T_2 = np.array([0, 0, 0]).astype(np.float64)

    R_d = R1.T @ R2
    T_d = R1.T @ (T_2 - T_1)

    print(R_d)
    print(T_d)
    print(np.concatenate([T_d , matrix_to_so3(R_d)]))