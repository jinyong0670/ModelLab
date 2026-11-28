#1: making conv2d and maxpool by numpy
import numpy as np

def conv2d(X, w, b, kernel_size, stride, padding):
    X = np.pad(X, pad_width=((0, 0), (padding, padding), (padding, padding)))
    c_output = w.shape[0]
    h_output = (X.shape[1] - kernel_size) // stride + 1
    w_output = (X.shape[2] - kernel_size) // stride + 1
    output = np.zeros((c_output, h_output, w_output))
    for k in range(c_output):
        for i in range(0, h_output):
            for j in range(0, w_output):
                X_cal = X[:, i * stride :i * stride + kernel_size, j * stride : j * stride + kernel_size]
                X_new = np.sum(X_cal * w[k]) + b[k]
                output[k][i][j] = X_new

    return output

def maxpool(X):
    c_output = X.shape[0]
    h_output = X.shape[1] // 2
    w_output = X.shape[2] // 2
    output = np.zeros((c_output, h_output, w_output))

    for i in range(c_output):
        for j in range(h_output):
            for k in range(w_output):
                X_cal = X[i, j * 2 : j * 2 + 2, k * 2 : k * 2 + 2]
                X_new = np.max(X_cal)
                output[i][j][k] = X_new

    return output