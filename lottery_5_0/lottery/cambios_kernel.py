#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cambios_kernel.py - LOTTERY 3.0: Kernel Change Point Detection (KernelCPD, kernel RBF) con ruta nativa.

Ruta ruptures (opcional): ruptures.KernelCPD(kernel="rbf", min_size).fit(X).predict(n_bkps=k). Ruta nativa (siempre): coste
de segmento en RKHS  c(a,b) = Σ K_ii − (1/(b−a)) Σ_{i,j∈[a,b)} K_ij  con sumas 2D prefijas y programación dinámica exacta
para k cortes. Detección con calibración: el estadístico es la ganancia máxima de un único corte y se compara con la
distribución de la MISMA ganancia en historias del nulo físico exacto (sin cambio). Complementa al MMD existente: capta
cambios multivariados sin cambio evidente de media/varianza.
"""
import importlib

import numpy as np

import games_spec as gs


def _gram_rbf(X, bw=None):
    X = np.asarray(X, float)
    sq = (X ** 2).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0)
    if bw is None:
        med = np.median(D[np.triu_indices_from(D, 1)])
        bw = med if med > 0 else 1.0
    return np.exp(-D / bw)


def _prefijo(Kmat):
    P = np.zeros((Kmat.shape[0] + 1, Kmat.shape[1] + 1))
    P[1:, 1:] = Kmat.cumsum(0).cumsum(1)
    return P


def _coste_seg(P, diag_cum, a, b):
    s = P[b, b] - P[a, b] - P[b, a] + P[a, a]
    return (diag_cum[b] - diag_cum[a]) - s / (b - a)


def mejor_corte_unico(Kmat, min_size=30):
    """Ganancia máxima de partir en dos con coste RKHS. Devuelve (indice, ganancia)."""
    n = Kmat.shape[0]
    P = _prefijo(Kmat)
    dc = np.concatenate([[0.0], np.cumsum(np.diag(Kmat))])
    c0 = _coste_seg(P, dc, 0, n)
    t = np.arange(min_size, n - min_size + 1)
    if len(t) == 0:
        return None, 0.0
    cl = np.array([_coste_seg(P, dc, 0, x) + _coste_seg(P, dc, x, n) for x in t])
    g = c0 - cl
    j = int(np.argmax(g))
    return int(t[j]), float(g[j])


def segmentar_dp(Kmat, n_cortes=2, min_size=30):
    """DP exacta para n_cortes cortes (O(k n^2)). Devuelve lista de índices de corte."""
    n = Kmat.shape[0]
    P = _prefijo(Kmat)
    dc = np.concatenate([[0.0], np.cumsum(np.diag(Kmat))])
    C = np.full((n + 1, n + 1), np.inf)
    for a in range(0, n - min_size + 1):
        bs = np.arange(a + min_size, n + 1)
        s = P[bs, bs] - P[a, bs] - P[bs, a] + P[a, a]
        C[a, bs] = (dc[bs] - dc[a]) - s / (bs - a)
    kmax = n_cortes + 1
    D = np.full((kmax + 1, n + 1), np.inf)
    arg = np.zeros((kmax + 1, n + 1), dtype=int)
    D[0, 0] = 0.0
    for k in range(1, kmax + 1):
        for b in range(k * min_size, n + 1):
            a_lo, a_hi = (k - 1) * min_size, b - min_size
            if a_hi < a_lo:
                continue
            cand = D[k - 1, a_lo:a_hi + 1] + C[a_lo:a_hi + 1, b]
            j = int(np.argmin(cand))
            D[k, b] = cand[j]
            arg[k, b] = a_lo + j
    cuts, b = [], n
    for k in range(kmax, 1, -1):
        b = arg[k, b]
        cuts.append(int(b))
    return sorted(cuts)


def disponible_ruptures():
    try:
        importlib.import_module("ruptures")
        return True
    except Exception:
        return False


def kernel_cpd(X, n_cortes=2, min_size=30, bw=None, usar_ruptures=True):
    """Devuelve (cortes, motor). Si ruptures está instalado usa KernelCPD; si no, la DP nativa (mismo coste)."""
    X = np.asarray(X, float)
    if usar_ruptures and disponible_ruptures():
        import ruptures as rpt
        algo = rpt.KernelCPD(kernel="rbf", min_size=min_size).fit(X)
        return [int(b) for b in algo.predict(n_bkps=n_cortes)[:-1]], "ruptures.KernelCPD"
    return segmentar_dp(_gram_rbf(X, bw), n_cortes, min_size), "nativo"


def _sub(Y, tope):
    if len(Y) <= tope:
        return Y, 1
    paso = int(np.ceil(len(Y) / tope))
    N = (len(Y) // paso) * paso
    return Y[:N].reshape(-1, paso, Y.shape[1]).mean(1), paso      # promedia bloques: frecuencias locales


def correr_kernel_cpd(draws, sp, B=100, seed=0, min_size=30, tope=600, alpha=0.05, dispositivo="numpy"):
    """
    Prueba de existencia de cambio con KernelCPD calibrada vs nulo físico: ganancia máxima de un corte (obs) contra la
    de B historias nulas del mismo N; si p<alpha se localizan hasta 2 cortes con la DP. Hallazgo = evidencia de desviación
    bajo estas pruebas y periodos; exige además estabilidad antes de llamarlo cambio de régimen.
    """
    import nulo_fisico as nf
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    Z, paso = _sub(Y, tope)
    idx, g_obs = mejor_corte_unico(_gram_rbf(Z), min_size)
    lotes = nf.generar_lotes(sp, B, len(Y), seed=seed, dispositivo=dispositivo)
    gn = []
    for b in range(B):
        Zb, _ = _sub(gs.indicadores(np.asarray(lotes[b]), sp), tope)
        gn.append(mejor_corte_unico(_gram_rbf(Zb), min_size)[1])
    gn = np.array(gn)
    p = float((1 + np.sum(gn >= g_obs)) / (B + 1))
    res = {"ganancia_obs": g_obs, "ganancia_nula_media": float(gn.mean()), "ganancia_nula_q95": float(np.quantile(gn, 0.95)),
           "p_mc": p, "corte_unico": (idx * paso if idx is not None else None), "paso_submuestreo": paso,
           "z": float((g_obs - gn.mean()) / (gn.std(ddof=1) or 1e-12)), "cortes": [], "motor": "nativo"}
    if p < alpha:
        cuts, motor = kernel_cpd(Z, 2, min_size)
        res["cortes"] = [c * paso for c in cuts]
        res["motor"] = motor
    return res
