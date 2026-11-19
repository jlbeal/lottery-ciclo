#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
geometria_info.py - LOTTERY 3.0: geometría de la información sobre el símplex de frecuencias.

Fisher (multinomial) I(p) = diag(1/p) restringida al símplex; (Bernoulli producto) I(p) = diag(1/(p(1-p))).
Distancia de Fisher-Rao entre dos multinomiales = 2·arccos(Σ√(p_i q_i)); `bhattacharyya_angulo` devuelve arccos(Σ√(p_i q_i))
(la forma pedida) y `fisher_rao` el factor 2 geométrico completo. La curvatura seccional del símplex bajo Fisher-Rao es
constante (esfera de radio 2 → 1/4): es un hecho exacto, no un estimado de los datos. Todo estadístico empírico se calibra
contra el nulo físico exacto porque el ruido de muestreo ya contribuye d ≈ sqrt((K-1)/N)·c.
"""
import math

import numpy as np

import games_spec as gs


def matriz_fisher_multinomial(p):
    p = np.asarray(p, float)
    return np.diag(1.0 / p)


def matriz_fisher_bernoulli(p):
    p = np.asarray(p, float)
    return np.diag(1.0 / (p * (1 - p)))


def bhattacharyya_angulo(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    return float(np.arccos(np.clip(np.sum(np.sqrt(p * q)), -1.0, 1.0)))


def fisher_rao(p, q):
    return 2.0 * bhattacharyya_angulo(p, q)


def kl(p, q, eps=1e-12):
    p, q = np.asarray(p, float) + eps, np.asarray(q, float) + eps
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def hellinger(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p / p.sum()) - np.sqrt(q / q.sum())) ** 2)))


CURVATURA_SECCIONAL = 0.25     # exacta: símplex con métrica de Fisher = esfera de radio 2


def _frec(Y):
    f = Y.sum(0)
    return f / f.sum()


def deriva_geometrica(draws, sp, ventana=200, paso=50):
    """d_FR de la frecuencia empírica por ventana móvil al punto uniforme, y longitud de la trayectoria entre ventanas."""
    import pandas as pd
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    u = np.full(Y.shape[1], 1.0 / Y.shape[1])
    if sp.tipo != "subset":                               # posicional: promedio por posición
        u = np.tile(np.full(sp.V, 1.0 / sp.V), sp.n) / sp.n
    filas, prev = [], None
    for a in range(0, len(Y) - ventana + 1, paso):
        f = _frec(Y[a:a + ventana])
        filas.append({"inicio": a, "fin": a + ventana, "d_FR_uniforme": fisher_rao(f, u), "KL_uniforme": kl(f, u),
                      "Hellinger": hellinger(f, u), "salto_FR": (fisher_rao(prev, f) if prev is not None else 0.0)})
        prev = f
    df = pd.DataFrame(filas)
    return df


def prueba_geometrica(draws, sp, B=100, seed=0, ventana=200, paso=50, dispositivo="numpy"):
    """Estadísticos: d_FR global, d_FR máxima por ventana, longitud de trayectoria. p MC vs nulo físico exacto."""
    import pandas as pd
    import nulo_fisico as nf
    sp = gs.spec(sp)

    def stats(vals):
        Y = gs.indicadores(vals, sp)
        u = np.full(Y.shape[1], 1.0 / Y.shape[1])
        if sp.tipo != "subset":
            u = np.tile(np.full(sp.V, 1.0 / sp.V), sp.n) / sp.n
        d_gl = fisher_rao(_frec(Y), u)
        dw, prev, L = [], None, 0.0
        for a in range(0, len(Y) - ventana + 1, paso):
            f = _frec(Y[a:a + ventana])
            dw.append(fisher_rao(f, u))
            if prev is not None:
                L += fisher_rao(prev, f)
            prev = f
        return {"d_FR_global": d_gl, "d_FR_ventana_max": max(dw) if dw else float("nan"), "longitud_trayectoria": L}
    obs = stats(gs.valores(draws, sp))
    lotes = nf.generar_lotes(sp, B, len(draws), seed=seed, dispositivo=dispositivo)
    nul = [stats(np.asarray(lotes[b])) for b in range(B)]
    filas = []
    for k, v in obs.items():
        a = np.array([d[k] for d in nul])
        sd = a.std(ddof=1) or 1e-12
        filas.append({"estadistico": k, "obs": v, "nula_media": float(a.mean()), "nula_sd": float(sd),
                      "z": float((v - a.mean()) / sd), "p_mc": float((1 + np.sum(a >= v)) / (B + 1)),
                      "exceso_relativo": float(v / a.mean() - 1) if a.mean() else float("nan")})
    return pd.DataFrame(filas)
