#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tda_avanzado.py - LOTTERY 3.0: homología persistente H0/H1(/H2) sobre nubes de ventanas de sorteos.

Nube: cada punto = vector de frecuencias de una ventana móvil de `ventana` sorteos (sub-muestreada a ≤ max_pts puntos).
  * H0 y H1: implementación NATIVA de Vietoris-Rips (reducción de la matriz de borde en Z2 con columnas como enteros
    Python), exacta, adecuada hasta ~60 puntos. Si `ripser` está instalado se usa en su lugar (más rápido, y es el único
    camino a H2: la reducción nativa de tetraedros NO se implementa por coste; sin ripser H2 se informa como no disponible).
  * Paisajes de persistencia, entropía persistente, distancias Wasserstein-p y Bottleneck (persim si está; si no, nativo
    con scipy: emparejamiento óptimo con la diagonal).
Calibración: cada resumen (persistencia total H1, máxima, entropía) se compara con la misma cantidad en historias del nulo
físico exacto. La topología de una nube de ruido NO es trivial (siempre aparecen ciclos cortos): sólo el contraste contra el
nulo tiene interpretación.
"""
import importlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform

import games_spec as gs


def _ripser():
    try:
        return importlib.import_module("ripser")
    except Exception:
        return None


def disponible_ripser():
    return _ripser() is not None


def _persistencia_nativa(X):
    """Devuelve dict {0: array(k,2), 1: array(m,2)} para Rips con distancia euclídea (H1 finito)."""
    D = squareform(pdist(X))
    n = len(X)
    iu = np.triu_indices(n, 1)
    L = D[iu]
    orden = np.argsort(L, kind="stable")
    edges = [(int(iu[0][o]), int(iu[1][o]), float(L[o])) for o in orden]
    eid = {(a, b): i for i, (a, b, _) in enumerate(edges)}
    # H0 por union-find; aristas "negativas" (MST) vs "positivas" (crean ciclo)
    padre = list(range(n))

    def f(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]
            x = padre[x]
        return x
    h0, positiva = [], np.zeros(len(edges), bool)
    for i, (a, b, l) in enumerate(edges):
        ra, rb = f(a), f(b)
        if ra != rb:
            padre[ra] = rb
            h0.append((0.0, l))
        else:
            positiva[i] = True
    # H1: reducción de triángulos (ordenados por diámetro) sobre columnas = máscara de aristas
    tri = []
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                e1, e2, e3 = eid[(a, b)], eid[(a, c)], eid[(b, c)]
                tri.append((max(e1, e2, e3), e1, e2, e3))
    tri.sort()
    pivote, h1, emparejadas = {}, [], set()
    for (emax, e1, e2, e3) in tri:
        col = (1 << e1) | (1 << e2) | (1 << e3)
        while col:
            p = col.bit_length() - 1
            if p in pivote:
                col ^= pivote[p]
            else:
                pivote[p] = col
                emparejadas.add(p)
                nac, mue = edges[p][2], edges[emax][2]
                if mue > nac:
                    h1.append((nac, mue))
                break
    return {0: np.array(h0, float).reshape(-1, 2), 1: np.array(h1, float).reshape(-1, 2)}


def diagramas(X, maxdim=1, usar_ripser=True):
    """Devuelve (dict dim->array, motor, nota_H2)."""
    X = np.asarray(X, float)
    rp = _ripser() if usar_ripser else None
    if rp is not None:
        d = rp.ripser(X, maxdim=maxdim)["dgms"]
        out = {k: np.asarray(d[k], float)[np.isfinite(np.asarray(d[k], float)[:, 1])] for k in range(len(d))}
        return out, "ripser", ""
    out = _persistencia_nativa(X)
    nota = "" if maxdim <= 1 else "H2 requiere ripser (no instalado): no se calcula en la ruta nativa."
    return out, "nativo", nota


# ---- resúmenes --------------------------------------------------------------------------------------
def persistencia_total(dg, p=1):
    if len(dg) == 0:
        return 0.0
    return float(np.sum((dg[:, 1] - dg[:, 0]) ** p) ** (1 / p))


def persistencia_maxima(dg):
    return float(np.max(dg[:, 1] - dg[:, 0])) if len(dg) else 0.0


def entropia_persistente(dg):
    if len(dg) == 0:
        return 0.0
    l = dg[:, 1] - dg[:, 0]
    l = l[l > 0]
    if len(l) == 0:
        return 0.0
    p = l / l.sum()
    return float(-(p * np.log(p)).sum())


def paisaje(dg, k=3, n_t=200, rango=None):
    """Paisajes de persistencia λ_1..λ_k evaluados en n_t puntos. Devuelve (t, matriz (k, n_t))."""
    if len(dg) == 0:
        t = np.linspace(0, 1, n_t)
        return t, np.zeros((k, n_t))
    lo, hi = (dg[:, 0].min(), dg[:, 1].max()) if rango is None else rango
    t = np.linspace(lo, hi, n_t)
    tri = np.maximum(0.0, np.minimum(t[None, :] - dg[:, [0]], dg[:, [1]] - t[None, :]))   # (m, n_t)
    tri = -np.sort(-tri, axis=0)
    out = np.zeros((k, n_t))
    out[:min(k, tri.shape[0])] = tri[:k]
    return t, out


def distancia_paisajes(dg1, dg2, k=3, n_t=200, p=2):
    todos = np.vstack([d for d in (dg1, dg2) if len(d)]) if (len(dg1) or len(dg2)) else None
    if todos is None:
        return 0.0
    rango = (todos[:, 0].min(), todos[:, 1].max())
    t, a = paisaje(dg1, k, n_t, rango)
    _, b = paisaje(dg2, k, n_t, rango)
    dt = t[1] - t[0]
    return float((np.sum(np.abs(a - b) ** p) * dt) ** (1 / p))


def _matriz_costes(d1, d2, ord_=2):
    n, m = len(d1), len(d2)
    C = np.zeros((n + m, n + m))
    if n and m:
        C[:n, :m] = np.abs(d1[:, None, :] - d2[None, :, :]).max(-1) if ord_ == np.inf else \
            np.linalg.norm(d1[:, None, :] - d2[None, :, :], axis=-1)
    dg1 = (d1[:, 1] - d1[:, 0]) / 2 if n else np.zeros(0)
    dg2 = (d2[:, 1] - d2[:, 0]) / 2 if m else np.zeros(0)
    if ord_ == np.inf:
        C[:n, m:] = np.where(np.eye(n, dtype=bool), dg1[:, None], np.inf) if n else 0
        C[n:, :m] = np.where(np.eye(m, dtype=bool), dg2[None, :], np.inf) if m else 0
    else:
        C[:n, m:] = np.where(np.eye(n, dtype=bool), np.sqrt(2) * dg1[:, None], np.inf) if n else 0
        C[n:, :m] = np.where(np.eye(m, dtype=bool), np.sqrt(2) * dg2[None, :], np.inf) if m else 0
    C[n:, m:] = 0.0
    return C


def wasserstein(dg1, dg2, p=1):
    """Wasserstein-p entre diagramas (emparejamiento óptimo con la diagonal)."""
    d1, d2 = np.asarray(dg1, float).reshape(-1, 2), np.asarray(dg2, float).reshape(-1, 2)
    if len(d1) + len(d2) == 0:
        return 0.0
    C = _matriz_costes(d1, d2, 2) ** p
    C = np.where(np.isfinite(C), C, 1e18)
    r, c = linear_sum_assignment(C)
    return float(C[r, c].sum() ** (1 / p))


def bottleneck(dg1, dg2):
    """Distancia bottleneck (métrica L∞) por bisección sobre los candidatos de coste."""
    d1, d2 = np.asarray(dg1, float).reshape(-1, 2), np.asarray(dg2, float).reshape(-1, 2)
    if len(d1) + len(d2) == 0:
        return 0.0
    C = _matriz_costes(d1, d2, np.inf)
    cand = np.unique(C[np.isfinite(C)])
    lo, hi = 0, len(cand) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        M = np.where(C <= cand[mid], 0.0, 1.0)
        r, c = linear_sum_assignment(M)
        if M[r, c].sum() == 0:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


# ---- nube de ventanas y prueba calibrada -----------------------------------------------------------------
def nube_ventanas(vals_o_Y, sp, ventana=40, max_pts=50):
    sp = gs.spec(sp)
    Y = vals_o_Y if (isinstance(vals_o_Y, np.ndarray) and vals_o_Y.ndim == 2 and vals_o_Y.shape[1] == sp.K and
                     vals_o_Y.max() <= 1) else gs.indicadores(vals_o_Y, sp)
    N = len(Y)
    cs = np.vstack([np.zeros(Y.shape[1]), np.cumsum(Y, 0)])
    n_pts = N - ventana + 1
    idx = np.unique(np.linspace(0, n_pts - 1, min(max_pts, n_pts)).astype(int))
    return np.array([(cs[i + ventana] - cs[i]) / ventana for i in idx])


def resumen_tda(X, maxdim=1, usar_ripser=True):
    dg, motor, nota = diagramas(X, maxdim, usar_ripser)
    res = {"motor": motor, "nota": nota, "dgms": dg}
    for k, d in dg.items():
        res[f"H{k}_persistencia_total"] = persistencia_total(d)
        res[f"H{k}_persistencia_max"] = persistencia_maxima(d)
        res[f"H{k}_entropia"] = entropia_persistente(d)
        res[f"H{k}_n_barras"] = int(len(d))
    return res


def correr_tda_avanzado(draws, sp, B=60, seed=0, ventana=40, max_pts=40, maxdim=1, dispositivo="numpy", usar_ripser=True):
    """Resúmenes H0/H1 de la nube observada contra B nubes del nulo físico (mismo N, misma ventana)."""
    import pandas as pd
    import nulo_fisico as nf
    sp = gs.spec(sp)
    obs = resumen_tda(nube_ventanas(draws, sp, ventana, max_pts), maxdim, usar_ripser)
    lotes = nf.generar_lotes(sp, B, len(draws), seed=seed, dispositivo=dispositivo)
    nul = [resumen_tda(nube_ventanas(gs.indicadores(np.asarray(lotes[b]), sp), sp, ventana, max_pts), maxdim, usar_ripser)
           for b in range(B)]
    claves = [k for k in obs if k.startswith("H") and not isinstance(obs[k], dict)]
    filas = []
    for k in claves:
        a = np.array([d[k] for d in nul], float)
        sd = a.std(ddof=1) or 1e-12
        filas.append({"resumen": k, "obs": obs[k], "nula_media": float(a.mean()), "nula_sd": float(sd),
                      "z": float((obs[k] - a.mean()) / sd), "p_mc_2l": float(min(1, 2 * min(
                          (1 + np.sum(a >= obs[k])) / (B + 1), (1 + np.sum(a <= obs[k])) / (B + 1))))})
    # distancia W1 / bottleneck de H1: observada vs diagrama nulo medio (referencia: nula vs nula)
    d_obs = np.array([wasserstein(obs["dgms"].get(1, np.zeros((0, 2))), nul[b]["dgms"].get(1, np.zeros((0, 2))))
                      for b in range(min(B, 20))])
    d_ref = np.array([wasserstein(nul[i]["dgms"].get(1, np.zeros((0, 2))), nul[i + 1]["dgms"].get(1, np.zeros((0, 2))))
                      for i in range(min(B - 1, 20))])
    return {"tabla": pd.DataFrame(filas), "motor": obs["motor"], "nota": obs["nota"],
            "W1_H1_obs_vs_nulo_media": float(d_obs.mean()), "W1_H1_nulo_vs_nulo_media": float(d_ref.mean()),
            "diagramas": obs["dgms"]}
