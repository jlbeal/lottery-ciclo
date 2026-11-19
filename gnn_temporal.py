#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gnn_temporal.py - LOTTERY 3.0: GNN temporal sobre grafos dinámicos de coocurrencia (GraphSAGE), evaluada con el MISMO
walk-forward anidado y el MISMO Honesty Gate que el resto de modelos.

Grafo por instante t (solo con sorteos < t):
  nodos = números (K), aristas = exceso de coocurrencia sobre el nulo hipergeométrico en la ventana (z de Poisson; se
  conservan los k mejores vecinos por nodo con z>umbral), atributos = frecuencia centrada, gap normalizado y grado.
Dos implementaciones con la interfaz de modelos_conjunto (fit/predict):
  * GNN_SAGE (nativa, siempre disponible): agregación media de 1 y 2 saltos [X, A X, A² X] y lectura logística compartida
    (IRLS con ridge) sobre logit(p0). Equivale a un GraphSAGE lineal; sin capa oculta.
  * GNN_SAGE_Torch (solo si hay torch; usa CUDA si existe): 2 capas SAGE con ReLU y salida inicializada en 0 (arranca en el
    uniforme) entrenada con Adam + L2. NO PROBADA en este entorno de desarrollo (sin torch): verificar con la GPU local.
Ninguna se activa por defecto: `registrar()` las añade al catálogo (modelos_conjunto.REGISTRO_EXTRA). La señal solo cuenta si
el IC de ganancia fuera de muestra excluye 0 DESPUÉS del Honesty Gate; con ruido uniforme se espera que no aporte.
"""
import numpy as np

try:
    import torch
except Exception:                                    # pragma: no cover
    torch = None

import modelos_conjunto as mc


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def construir_grafo(Yw, n_card, k_vecinos=5, umbral=1.0):
    """Matriz de adyacencia normalizada por filas (con autolazo) y z de exceso de coocurrencia. Yw: (w,K)."""
    w, K = Yw.shape
    C = Yw.T @ Yw
    E = w * n_card * (n_card - 1) / (K * (K - 1)) if K > 1 else 0.0
    Z = (C - E) / np.sqrt(E + 1.0)
    np.fill_diagonal(Z, -np.inf)
    A = np.zeros((K, K))
    kk = min(k_vecinos, K - 1)
    idx = np.argpartition(-Z, kk - 1, axis=1)[:, :kk]
    for i in range(K):
        for j in idx[i]:
            if Z[i, j] > umbral:
                A[i, j] = A[j, i] = Z[i, j]
    A = A + np.eye(K)
    return A / A.sum(1, keepdims=True), Z


def atributos_nodo(Y, t, w, p0, cap=100):
    """(K,3): frecuencia centrada*sqrt(w), gap normalizado, grado (lo pone el llamador). Usa solo filas < t."""
    K = Y.shape[1]
    lo = max(0, t - w)
    Yw = Y[lo:t]
    if len(Yw) == 0:
        return np.zeros((K, 2)), Yw
    f = (Yw.mean(0) - p0) * np.sqrt(len(Yw)) / np.sqrt(p0 * (1 - p0))
    ult = np.where(Yw.any(0), len(Yw) - 1 - np.argmax(Yw[::-1] > 0, axis=0), -1)
    gap = (len(Yw) - 1 - ult) if True else 0
    gap = np.minimum(gap, cap) / cap
    return np.c_[f, gap - np.mean(gap)], Yw


class GNN_SAGE:
    nombre, familia = "GNN_SAGE", "grafo"

    def __init__(self, p0, ventana=60, l2=50.0, k_vecinos=5, umbral=1.0, max_t=500, seed=0, n=None, **hp):
        self.p0, self.w, self.l2 = np.asarray(p0, float), int(ventana), float(l2)
        self.k, self.um, self.max_t, self.seed = int(k_vecinos), float(umbral), int(max_t), int(seed)
        self.n = n
        self.beta = None

    def _phi(self, Y, t):
        X, Yw = atributos_nodo(Y, t, self.w, self.p0)
        K = Y.shape[1]
        if len(Yw) < 5:
            return np.zeros((K, 7))
        n_card = float(Y[:t].sum(1).mean()) if self.n is None else float(self.n)
        A, _ = construir_grafo(Yw, n_card, self.k, self.um)
        deg = (A > 0).sum(1, keepdims=True) - 1.0
        X = np.c_[X, deg - deg.mean()]
        AX = A @ X
        A2X = A @ AX
        return np.c_[X, AX, A2X][:, :7] if False else np.c_[X[:, :2], AX[:, :2], A2X[:, :2], deg - deg.mean()]

    def fit(self, Y, idx):
        Y = np.asarray(Y, float)
        idx = np.asarray(idx)
        idx = idx[idx >= 10]
        if len(idx) > self.max_t:
            idx = np.random.default_rng(self.seed).choice(idx, self.max_t, replace=False)
        if len(idx) < 20:
            self.beta = None
            return self
        Phi = np.vstack([self._phi(Y, int(t)) for t in idx])
        y = np.concatenate([Y[int(t)] for t in idx])
        off = np.tile(_logit(self.p0), len(idx))
        beta = np.zeros(Phi.shape[1])
        for _ in range(12):                                  # IRLS con ridge
            eta = off + Phi @ beta
            p = 1 / (1 + np.exp(-eta))
            Wt = p * (1 - p)
            H = (Phi * Wt[:, None]).T @ Phi + self.l2 * np.eye(len(beta))
            g = Phi.T @ (y - p) - self.l2 * beta
            step = np.linalg.solve(H, g)
            beta += step
            if np.max(np.abs(step)) < 1e-6:
                break
        self.beta = beta
        return self

    def predict(self, Y, idx):
        Y = np.asarray(Y, float)
        idx = np.asarray(idx)
        K = Y.shape[1]
        P = np.tile(self.p0, (len(idx), 1))
        if self.beta is None:
            return P
        off = _logit(self.p0)
        for r, t in enumerate(idx):
            P[r] = 1 / (1 + np.exp(-(off + self._phi(Y, int(t)) @ self.beta)))
        return np.clip(P, 1e-6, 1 - 1e-6)


if torch is not None:
    class GNN_SAGE_Torch:                                    # SIN PROBAR en el entorno de desarrollo (sin torch)
        nombre, familia = "GNN_SAGE_Torch", "grafo"

        def __init__(self, p0, ventana=60, d=16, epocas=30, lr=3e-3, l2=1e-2, k_vecinos=5, umbral=1.0, max_t=400,
                     seed=0, n=None, **hp):
            self.p0, self.w, self.d, self.ep, self.lr, self.l2 = np.asarray(p0, float), int(ventana), int(d), int(epocas), \
                float(lr), float(l2)
            self.k, self.um, self.max_t, self.seed, self.n = int(k_vecinos), float(umbral), int(max_t), int(seed), n
            self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.net = None

        def _grafo(self, Y, t):
            X, Yw = atributos_nodo(Y, t, self.w, self.p0)
            K = Y.shape[1]
            if len(Yw) < 5:
                return torch.zeros(K, 3, device=self.dev), torch.eye(K, device=self.dev)
            n_card = float(Y[:t].sum(1).mean()) if self.n is None else float(self.n)
            A, _ = construir_grafo(Yw, n_card, self.k, self.um)
            deg = (A > 0).sum(1, keepdims=True) - 1.0
            X = np.c_[X, deg - deg.mean()]
            return (torch.as_tensor(X, dtype=torch.float32, device=self.dev),
                    torch.as_tensor(A, dtype=torch.float32, device=self.dev))

        def _build(self):
            d = self.d
            self.W1s, self.W1n = torch.nn.Linear(3, d).to(self.dev), torch.nn.Linear(3, d, bias=False).to(self.dev)
            self.W2s, self.W2n = torch.nn.Linear(d, d).to(self.dev), torch.nn.Linear(d, d, bias=False).to(self.dev)
            self.out = torch.nn.Linear(d, 1).to(self.dev)
            torch.nn.init.zeros_(self.out.weight)
            torch.nn.init.zeros_(self.out.bias)                       # arranca en el uniforme
            self.params = [p for m in (self.W1s, self.W1n, self.W2s, self.W2n, self.out) for p in m.parameters()]

        def _fwd(self, X, A):
            h = torch.relu(self.W1s(X) + self.W1n(A @ X))
            h = torch.relu(self.W2s(h) + self.W2n(A @ h))
            return self.out(h).squeeze(-1)

        def fit(self, Y, idx):
            Y = np.asarray(Y, float)
            idx = np.asarray(idx)
            idx = idx[idx >= 10]
            if len(idx) > self.max_t:
                idx = np.random.default_rng(self.seed).choice(idx, self.max_t, replace=False)
            torch.manual_seed(self.seed)
            self._build()
            if len(idx) < 20:
                return self
            datos = [(self._grafo(Y, int(t)), torch.as_tensor(Y[int(t)], dtype=torch.float32, device=self.dev))
                     for t in idx]
            off = torch.as_tensor(_logit(self.p0), dtype=torch.float32, device=self.dev)
            opt = torch.optim.Adam(self.params, lr=self.lr, weight_decay=self.l2)
            for _ in range(self.ep):
                for (X, A), y in datos:
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(off + self._fwd(X, A), y)
                    loss.backward()
                    opt.step()
            return self

        def predict(self, Y, idx):
            Y = np.asarray(Y, float)
            P = np.tile(self.p0, (len(idx), 1))
            if getattr(self, "out", None) is None:
                return P
            off = torch.as_tensor(_logit(self.p0), dtype=torch.float32, device=self.dev)
            with torch.no_grad():
                for r, t in enumerate(np.asarray(idx)):
                    X, A = self._grafo(Y, int(t))
                    P[r] = torch.sigmoid(off + self._fwd(X, A)).cpu().numpy()
            return np.clip(P, 1e-6, 1 - 1e-6)
else:
    GNN_SAGE_Torch = None


def registrar(torch_tambien=True):
    """Añade los modelos GNN al catálogo de modelos_conjunto (opt-in). Devuelve la lista de nombres registrados."""
    mc.REGISTRO_EXTRA["GNN_SAGE"] = (GNN_SAGE, [{"ventana": 60, "l2": 50.0}, {"ventana": 120, "l2": 200.0}])
    nombres = ["GNN_SAGE"]
    if torch_tambien and GNN_SAGE_Torch is not None:
        mc.REGISTRO_EXTRA["GNN_SAGE_Torch"] = (GNN_SAGE_Torch, [{"ventana": 60}])
        nombres.append("GNN_SAGE_Torch")
    return nombres


def desregistrar():
    for k in ("GNN_SAGE", "GNN_SAGE_Torch"):
        mc.REGISTRO_EXTRA.pop(k, None)
