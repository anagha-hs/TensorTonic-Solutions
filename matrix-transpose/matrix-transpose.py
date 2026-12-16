import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    A = np.array(A)
    r,c = A.shape
    B = np.zeros((c,r))
    for i in range(r):
        for j in range(c):
            B[j][i] = A[i][j]
    return B
