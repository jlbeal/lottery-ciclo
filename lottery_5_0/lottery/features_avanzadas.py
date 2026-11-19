#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
features_avanzadas.py - Ingeniería de características enriquecida, SIN fuga de datos.

Contrato: la fila i de `matriz_avanzada(Y, sp)` usa SOLO Y[:i] (la fila N sirve para predecir el sorteo N+1).
Bloques (por esfera K columnas, o escalares):
  * EWMA multiescala (vidas medias 5/25/100 sorteos) de la frecuencia de cada esfera;
  * atraso (gap) de cada esfera convertido a u=(1-p0)^gap  (≈ Uniforme(0,1) si la lotería es justa) y KS de la
    distribución EXACTA de tiempos de espera contra la geométrica nula;
  * prueba de rachas de Wald-Wolfowitz (z) sobre "suma del sorteo > mediana nula";
  * estadísticos estructurales del sorteo (suma, dispersión, paridad, terminaciones, consecutivos, rango) como z de
    la media móvil contra sus momentos NULOS (suma y paridad exactos; el resto por Monte Carlo con semilla fija);
  * entropía de Shannon, exceso de KL y Wasserstein-1 de la ventana contra la distribución nula exacta;
  * detección de cambio de régimen: CUSUM unilateral/bilateral sobre z(suma) y z(paridad) (causal) y tiempo desde
    la última alarma. `detectar_cambios_offline` (segmentación binaria) usa TODA la serie: es solo diagnóstico.
Nada aquí predice nada por sí mismo: son rasgos para modelos/detectores que se evalúan con walk-forward.
"""
import functools
import math

import numpy as np
import pandas as pd
from scipy import stats

import games_spec as gs

VIDAS_MEDIAS = (5, 25, 100)
V_RACHAS = 100
V_ENTROPIA = 100
V_ESTRUCT = 50
V_KS_GAP = 300
CUSUM_K, CUSUM_H = 0.5, 5.0


# ----------------------------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------------------------
def valores_desde_Y(Y, sp):
    """Reconstruye los valores jugados (N,n) a partir de la matriz binaria Y (N,K)."""
    sp = gs.spec(sp)
    Y = np.asarray(Y)
    N = len(Y)
    if sp.tipo == "subset":
        r, c = np.nonzero(Y > 0.5)
        return (c.reshape(N, sp.n) + sp.vmin).astype(int)
    return (Y.reshape(N, sp.n, sp.V).argmax(2) + sp.vmin).astype(int)


def _stats_sorteo(A, sp):
    """Estadísticos estructurales por sorteo. A:(N,n) -> dict nombre->(N,) float."""
    N, n = A.shape
    d = np.diff(np.sort(A, axis=1), axis=1) if sp.tipo == "subset" else np.diff(A, axis=1)
    cons = (np.abs(d) <= 1).sum(1) if sp.tipo == "posicional" else (d == 1).sum(1)
    term = np.array([len(set((r % 10).tolist())) for r in A], dtype=float) if N < 200000 else np.zeros(N)
    return {"suma": A.sum(1).astype(float), "dispersion": A.std(1, ddof=0), "paridad": (A % 2 == 0).sum(1).astype(float),
            "terminaciones": term, "consecutivos": cons.astype(float), "rango": (A.max(1) - A.min(1)).astype(float)}


def momentos_nulos(sp, M=20000, seed=12345):
    return _momentos_cache(gs.spec(sp).clave, int(M), int(seed))


@functools.lru_cache(maxsize=32)
def _momentos_cache(clave, M, seed):
    return _momentos_calc(gs.spec(clave), M, seed)


def _momentos_calc(sp, M, seed):
    """
    Media y desviación NULAS de cada estadístico estructural. `suma` y `paridad` son EXACTOS (población finita /
    hipergeométrica / binomial); el resto se estima por Monte Carlo con semilla fija (determinista).
    """
    sp = gs.spec(sp)
    A = gs.valores(gs.simular_sorteos(sp, int(M), seed=seed), sp)
    out = {k: (float(v.mean()), float(max(v.std(ddof=1), 1e-9))) for k, v in _stats_sorteo(A, sp).items()}
    n, V, vmin = sp.n, sp.V, sp.vmin
    mu_x = vmin + (V - 1) / 2
    var_x = (V * V - 1) / 12
    fpc = (V - n) / (V - 1) if sp.tipo == "subset" else 1.0
    out["suma"] = (n * mu_x, math.sqrt(n * var_x * fpc))
    pares = sum(1 for v in range(vmin, vmin + V) if v % 2 == 0)
    if sp.tipo == "subset":
        mu_p, var_p = stats.hypergeom.stats(V, pares, n, moments="mv")
    else:
        mu_p, var_p = n * pares / V, n * (pares / V) * (1 - pares / V)
    out["paridad"] = (float(mu_p), float(math.sqrt(max(float(var_p), 1e-12))))
    return out


def _rodante_media(x, w):
    """Media de los w valores PREVIOS a cada fila i (filas 0..N): usa x[:i]; NaN si i < 3."""
    N = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(N + 1, np.nan)
    for i in range(3, N + 1):
        lo = max(0, i - w)
        out[i] = (c[i] - c[lo]) / (i - lo)
    return out


# ----------------------------------------------------------------------------------------------
# Bloques
# ----------------------------------------------------------------------------------------------
def ewma_multiescala(Y, sp, vidas=VIDAS_MEDIAS):
    """{vida: (N+1,K)}; la fila i usa Y[:i]; inicia en p0."""
    sp = gs.spec(sp)
    N, K = Y.shape
    out = {}
    for hl in vidas:
        a = 1.0 - 2.0 ** (-1.0 / hl)
        E = np.empty((N + 1, K))
        e = np.full(K, sp.p0)
        E[0] = e
        for i in range(N):
            e = (1 - a) * e + a * Y[i]
            E[i + 1] = e
        out[hl] = E
    return out


def gaps_u(Y, sp):
    """(N+1,K): u=(1-p0)^gap con gap = sorteos desde la última aparición (sin aparecer aún: gap = i). Fila i usa Y[:i]."""
    sp = gs.spec(sp)
    N, K = Y.shape
    last = np.full(K, -1.0)
    G = np.empty((N + 1, K))
    q = 1.0 - sp.p0
    for i in range(N + 1):
        G[i] = q ** (i - last - 1)
        if i < N:
            last[Y[i] > 0] = i
    return G


def ks_distribucion_gaps(Y, sp, ventana=V_KS_GAP, paso=10):
    """
    (N+1,) KS entre la distribución empírica de los tiempos de espera COMPLETADOS en los últimos `ventana` sorteos y la
    geométrica nula (u = 1-(1-p0)^(gap+1) ~ U(0,1) en el caso continuo). Se recalcula cada `paso` filas (ffill).
    """
    sp = gs.spec(sp)
    N, K = Y.shape
    q = 1.0 - sp.p0
    last = np.full(K, -1)
    t_ev, u_ev = [], []
    for t in range(N):
        vis = np.nonzero(Y[t] > 0)[0]
        for b in vis:
            if last[b] >= 0:
                gap = t - last[b] - 1
                t_ev.append(t)
                u_ev.append(1.0 - q ** (gap + 1))
            last[b] = t
    t_ev, u_ev = np.asarray(t_ev, dtype=int), np.asarray(u_ev)
    out = np.full(N + 1, np.nan)
    for i in range(0, N + 1, paso):
        lo = np.searchsorted(t_ev, i - ventana, side="left")
        hi = np.searchsorted(t_ev, i, side="left")
        u = np.sort(u_ev[lo:hi])
        if len(u) >= 30:
            m = len(u)
            e = np.arange(1, m + 1) / m
            out[i] = max(np.max(e - u), np.max(u - (e - 1.0 / m)))
    s = pd.Series(out).ffill()
    return s.to_numpy()


def rachas_z(z_suma, ventana=V_RACHAS):
    """(N+1,) z de Wald-Wolfowitz sobre b_t = 1[z_suma_t > 0] en los `ventana` sorteos previos a cada fila."""
    b = (np.asarray(z_suma) > 0).astype(int)
    N = len(b)
    tr = np.concatenate([[0], (b[1:] != b[:-1]).astype(int)])
    ct = np.concatenate([[0], np.cumsum(tr)])
    c1 = np.concatenate([[0], np.cumsum(b)])
    out = np.zeros(N + 1)
    for i in range(12, N + 1):
        lo = max(0, i - ventana)
        n = i - lo
        n1 = c1[i] - c1[lo]
        n0 = n - n1
        if n1 == 0 or n0 == 0:
            continue
        R = 1 + (ct[i] - ct[lo + 1])
        mu = 2.0 * n1 * n0 / n + 1.0
        var = (mu - 1.0) * (mu - 2.0) / (n - 1.0)
        out[i] = (R - mu) / math.sqrt(var) if var > 1e-12 else 0.0
    return out


def estructurales_z(Y, sp, ventana=V_ESTRUCT):
    """
    (dict nombre->(N+1,) z de la media móvil previa contra el nulo, z por sorteo de suma y paridad (N,)).
    """
    sp = gs.spec(sp)
    A = valores_desde_Y(Y, sp)
    st = _stats_sorteo(A, sp)
    mom = momentos_nulos(sp)
    z_mov = {}
    for k, x in st.items():
        mu, sd = mom[k]
        m = _rodante_media(x, ventana)
        w = np.minimum(np.arange(len(m)), ventana).astype(float)
        z_mov[k] = np.nan_to_num((m - mu) / (sd / np.sqrt(np.maximum(w, 1.0))), nan=0.0)
    z_suma_t = (st["suma"] - mom["suma"][0]) / mom["suma"][1]
    z_par_t = (st["paridad"] - mom["paridad"][0]) / mom["paridad"][1]
    return z_mov, z_suma_t, z_par_t


def entropia_kl_wasserstein(Y, sp, ventana=V_ENTROPIA):
    """
    (N+1,3): [H_norm, exceso_KL, W1_norm] de la frecuencia de la ventana previa contra la nula exacta (uniforme).
    exceso_KL = KL(p̂||u) - (cat-1)/(2T)  (corrige el sesgo de muestra finita de primer orden; ≈0 si es justa).
    """
    sp = gs.spec(sp)
    N, K = Y.shape
    C = np.vstack([np.zeros((1, K)), np.cumsum(Y, axis=0)])
    bloques = [(0, K)] if sp.tipo == "subset" else [(p * sp.V, (p + 1) * sp.V) for p in range(sp.n)]
    V = sp.V
    out = np.zeros((N + 1, 3))
    out[:, 0] = 1.0
    for i in range(10, N + 1):
        lo = max(0, i - ventana)
        w = i - lo
        h = kl = ws = 0.0
        for a, b in bloques:
            c = C[i, a:b] - C[lo, a:b]
            T = c.sum()
            if T <= 0:
                continue
            p = c / T
            nz = p > 0
            h += -(p[nz] * np.log(p[nz])).sum() / math.log(V)
            kl += (p[nz] * np.log(p[nz] * V)).sum() - (V - 1) / (2.0 * T)
            ws += np.abs(np.cumsum(p) - np.arange(1, V + 1) / V).sum() / (V - 1)
        k = len(bloques)
        out[i] = (h / k, kl / k, ws / k)
    return out


def cusum_causal(z, k=CUSUM_K, h=CUSUM_H):
    """
    CUSUM bilateral causal. Devuelve (N+1,3): [S+, S-, log1p(sorteos desde la última alarma)] donde la fila i refleja el
    estado tras procesar z[:i]. Al alarmar (S>h) se reinicia (cambio de régimen/urna sospechado).
    """
    z = np.asarray(z, float)
    N = len(z)
    out = np.zeros((N + 1, 3))
    sp_, sn_, desde = 0.0, 0.0, 0
    for i in range(N):
        sp_ = max(0.0, sp_ + z[i] - k)
        sn_ = max(0.0, sn_ - z[i] - k)
        desde += 1
        if sp_ > h or sn_ > h:
            sp_, sn_, desde = 0.0, 0.0, 0
        out[i + 1] = (sp_, sn_, math.log1p(desde))
    out[0, 2] = 0.0
    return out


def detectar_cambios_offline(x, min_seg=30, umbral=1.95, max_cambios=20):
    """
    Segmentación binaria de cambios de MEDIA sobre una serie ~N(0,1) bajo el nulo. Estadístico: sup |puente
    browniano estandarizado| (umbral 1.95 ≈ 0.1% asintótico por tramo). Usa TODA la serie: diagnóstico exploratorio de
    épocas (cambio de urna/mantenimiento), NO es un rasgo para predecir. Devuelve DataFrame [indice, estadistico].
    """
    x = np.asarray(x, float)
    res = []

    def rec(lo, hi):
        if len(res) >= max_cambios or hi - lo < 2 * min_seg:
            return
        seg = x[lo:hi]
        n = len(seg)
        s = np.cumsum(seg - seg.mean())
        sd = seg.std(ddof=1) or 1.0
        stat = np.abs(s) / (sd * math.sqrt(n))
        stat[:min_seg] = 0
        stat[n - min_seg:] = 0
        k = int(np.argmax(stat))
        if stat[k] > umbral:
            res.append((lo + k + 1, float(stat[k])))
            rec(lo, lo + k + 1)
            rec(lo + k + 1, hi)

    rec(0, len(x))
    return pd.DataFrame(sorted(res), columns=["indice", "estadistico"])


# ----------------------------------------------------------------------------------------------
# Matriz final
# ----------------------------------------------------------------------------------------------
def matriz_avanzada(Y, sp):
    """
    Devuelve (X:(N+1,d), nombres:list[str], grupos:list[str]). Fila i usa SOLO Y[:i]; X[N] predice el sorteo N+1.
    """
    sp = gs.spec(sp)
    Y = np.asarray(Y, float)
    N, K = Y.shape
    bloques, nombres, grupos = [], [], []

    def add(M, nom, grupo):
        M = np.asarray(M, float)
        if M.ndim == 1:
            M = M[:, None]
        bloques.append(M)
        if M.shape[1] == K and K > 1:
            nombres.extend([f"{nom}_{j}" for j in range(K)])
        else:
            nombres.extend([nom] if M.shape[1] == 1 else [f"{nom}_{j}" for j in range(M.shape[1])])
        grupos.extend([grupo] * M.shape[1])

    for hl, E in ewma_multiescala(Y, sp).items():
        add(E - sp.p0, f"ewma{hl}", "EWMA multiescala")
    add(gaps_u(Y, sp), "gap_u", "Atraso (gap)")
    add(np.nan_to_num(ks_distribucion_gaps(Y, sp), nan=0.0), "ks_gaps", "Atraso (gap)")
    z_mov, z_suma_t, z_par_t = estructurales_z(Y, sp)
    add(rachas_z(z_suma_t), "rachas_z", "Rachas")
    for k, v in z_mov.items():
        add(v, f"z_{k}", "Estructura del sorteo")
    eh = entropia_kl_wasserstein(Y, sp)
    add(eh[:, 0], "entropia_norm", "Entropía / KL / Wasserstein")
    add(eh[:, 1], "kl_exceso", "Entropía / KL / Wasserstein")
    add(eh[:, 2], "wasserstein1", "Entropía / KL / Wasserstein")
    for nom, z in (("suma", z_suma_t), ("paridad", z_par_t)):
        cu = cusum_causal(z)
        add(cu[:, 0], f"cusum_{nom}_pos", "Cambio de régimen")
        add(cu[:, 1], f"cusum_{nom}_neg", "Cambio de régimen")
        add(cu[:, 2], f"desde_alarma_{nom}", "Cambio de régimen")
    X = np.nan_to_num(np.hstack(bloques), nan=0.0, posinf=0.0, neginf=0.0)
    return X, nombres, grupos


def resumen_regimen(Y, sp):
    """Diagnóstico offline de épocas: cambios de media detectados en z(suma) y z(paridad). DataFrame [serie, indice, estadistico]."""
    _, zs, zp = estructurales_z(np.asarray(Y, float), sp)
    filas = []
    for nom, z in (("suma", zs), ("paridad", zp)):
        d = detectar_cambios_offline(z)
        for _, r in d.iterrows():
            filas.append({"serie": nom, "indice": int(r["indice"]), "estadistico": float(r["estadistico"])})
    return pd.DataFrame(filas, columns=["serie", "indice", "estadistico"])
