import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    m,n = X.shape
    w = np.zeros(n)
    b=0
    for i in range(steps):
        z = X@w + b
        dw = (1/m)*X.T@(_sigmoid(z)-y)
        db = np.mean(_sigmoid(z)-y)
        w = w - lr*dw
        b = b - lr*db
        
    return w,b