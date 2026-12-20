"""Backpropagation from scratch: manual NumPy gradients vs PyTorch autograd vs finite differences.

A 2-layer network (tanh or ReLU hidden layer, softmax + cross-entropy) is differentiated by hand
using the chain rule; the result is checked two independent ways. Usage: python scripts/04b_backprop_check.py
"""
import numpy as np
import torch


def forward(params, X, act):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = np.tanh(z1) if act == "tanh" else np.maximum(z1, 0)
    z2 = a1 @ W2 + b2
    z2 = z2 - z2.max(axis=1, keepdims=True)
    p = np.exp(z2) / np.exp(z2).sum(axis=1, keepdims=True)
    return z1, a1, p


def loss_fn(params, X, y, act):
    _, _, p = forward(params, X, act)
    return -np.log(p[np.arange(len(y)), y]).mean()


def manual_backprop(params, X, y, act):
    W1, b1, W2, b2 = params
    n = len(y)
    z1, a1, p = forward(params, X, act)
    dz2 = p.copy(); dz2[np.arange(n), y] -= 1; dz2 /= n          # d loss / d logits
    dW2 = a1.T @ dz2; db2 = dz2.sum(0)
    da1 = dz2 @ W2.T
    dz1 = da1 * ((1 - a1 ** 2) if act == "tanh" else (z1 > 0))      # chain rule through the activation
    dW1 = X.T @ dz1; db1 = dz1.sum(0)
    return [dW1, db1, dW2, db2]


def numeric_grad(params, X, y, act, eps=1e-5):
    grads = []
    for P in params:
        g = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + eps; lp = loss_fn(params, X, y, act)
            P[i] = old - eps; lm = loss_fn(params, X, y, act)
            P[i] = old
            g[i] = (lp - lm) / (2 * eps)
        grads.append(g)
    return grads


def torch_grad(params, X, y, act):
    tp = [torch.tensor(p, dtype=torch.float64, requires_grad=True) for p in params]
    z1 = torch.tensor(X, dtype=torch.float64) @ tp[0] + tp[1]
    a1 = torch.tanh(z1) if act == "tanh" else torch.relu(z1)
    loss = torch.nn.functional.cross_entropy(a1 @ tp[2] + tp[3], torch.tensor(y))
    loss.backward()
    return [p.grad.numpy() for p in tp]


def rel_err(a, b):
    return max(np.max(np.abs(x - y) / (np.abs(x) + np.abs(y) + 1e-12)) for x, y in zip(a, b))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4)); y = rng.integers(0, 3, size=8)
    for act in ("tanh", "relu"):
        params = [rng.normal(size=(4, 5)) * 0.5, np.zeros(5), rng.normal(size=(5, 3)) * 0.5, np.zeros(3)]
        man = manual_backprop(params, X, y, act)
        num = numeric_grad(params, X, y, act)
        tor = torch_grad(params, X, y, act)
        print(f"[{act}] max relative error  manual vs finite-difference: {rel_err(man, num):.2e}   manual vs PyTorch autograd: {rel_err(man, tor):.2e}")
        assert rel_err(man, num) < 1e-4 and rel_err(man, tor) < 1e-6
    print("Backpropagation check passed.")
