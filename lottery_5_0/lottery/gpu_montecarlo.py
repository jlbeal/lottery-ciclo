#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gpu_montecarlo.py - Monte Carlo masivo vectorizado (CUDA / CPU / NumPy) y modelo Dirichlet-Multinomial jerárquico.

  * `simular_nulo_conteos`: B historias justas de N sorteos (hasta 10^6-10^7 sorteos por pasada en GPU) -> estadísticos
    de frecuencia -> p-valores empíricos EXACTOS respecto a la simulación (corrección +1: p=(1+#{null>=obs})/(1+B)).
  * `posterior_dirichlet_jerarquico`: conteos por esfera ~ Multinomial(θ), θ|a ~ Dirichlet(a·1), log a ~ uniforme en
    rejilla (se propaga la incertidumbre del hiperparámetro de contracción hacia el prior uniforme). Intervalos de
    credibilidad por muestreo Gamma->Dirichlet en el dispositivo.
Aviso honesto: en un sorteo SIN reemplazo los conteos por esfera no son multinomiales exactos (hay una leve
sub-dispersión); el posterior es una aproximación estándar y el p-valor MC (que sí simula el mecanismo real) es la
referencia para decidir.
"""
import time

import numpy as np
import pandas as pd
from scipy import special

import games_spec as gs
import gpu_utils as gu

ESTADISTICOS = ("chi2_frecuencias", "max_z_esfera", "KL_vs_uniforme")


def conteos_historia(draws_or_Y, sp):
    """Conteos por grupo: array (G,V) (subset: G=1; posicional: G=n posiciones)."""
    sp = gs.spec(sp)
    Y = draws_or_Y if isinstance(draws_or_Y, np.ndarray) else gs.indicadores(draws_or_Y, sp)
    c = Y.sum(0)
    return c.reshape(1, sp.V) if sp.tipo == "subset" else c.reshape(sp.n, sp.V)


def _esperado(sp, N):
    return N * (sp.n / sp.V if sp.tipo == "subset" else 1.0 / sp.V)


def estadisticos_conteos(C, sp, N):
    """C:(R,G,V) conteos -> DataFrame-like dict de arrays (R,) con los 3 estadísticos de frecuencia."""
    sp = gs.spec(sp)
    C = np.asarray(C, dtype=np.float64)
    E = _esperado(sp, N)
    chi2 = ((C - E) ** 2 / E).sum((1, 2))
    maxz = (np.abs(C - E) / np.sqrt(E)).max((1, 2))
    T = C.sum(2, keepdims=True)
    p = np.where(T > 0, C / np.maximum(T, 1), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(p > 0, p * np.log(p * sp.V), 0.0).sum(2).mean(1)
    return {"chi2_frecuencias": chi2, "max_z_esfera": maxz, "KL_vs_uniforme": kl}


def simular_nulo_conteos(sp, N, B, be, max_elementos=40_000_000, progreso=None):
    """
    B historias justas de N sorteos. Devuelve (C:(B,G,V) float32 en host). Procesa por trozos para acotar memoria:
    cada trozo materializa ~R*N*V elementos (R historias a la vez).
    """
    sp = gs.spec(sp)
    G = 1 if sp.tipo == "subset" else sp.n
    V = sp.V
    por_hist = N * V * (1 if sp.tipo == "subset" else sp.n)
    R = int(max(1, min(B, max_elementos // max(por_hist, 1))))
    out = np.zeros((B, G, V), dtype=np.float32)
    hecho = 0
    logw = np.zeros(V, dtype=np.float32)
    while hecho < B:
        r = min(R, B - hecho)
        if sp.tipo == "subset":
            m = gu.gumbel_topk_mascara(be, logw, sp.n, r * N, V)               # (r*N, V)
            c = be.sum(m.reshape(r, N, V), axis=1, dtype="f32")                # (r, V)
            out[hecho:hecho + r, 0] = be.to_numpy(c)
        else:
            idx = be.randint(V, (r, N, sp.n))
            oh = be.scatter_unos(idx.reshape(r, N, sp.n, 1), V, "u8")          # (r,N,n,V)
            out[hecho:hecho + r] = be.to_numpy(be.sum(oh, axis=1, dtype="f32"))
        hecho += r
        if progreso:
            progreso(hecho / B)
    return out


def pvalor_empirico(obs, nulo):
    """Cola derecha con corrección +1 (nunca 0): (1 + #{nulo >= obs}) / (1 + B)."""
    nulo = np.asarray(nulo)
    return float((1 + np.sum(nulo >= obs)) / (1 + len(nulo)))


def bh_qvalores(p):
    """Benjamini-Hochberg: q_i = min_{j>=i} p_(j) m / j (monótono)."""
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p
    o = np.argsort(p)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / (np.arange(m) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def posterior_dirichlet_jerarquico(C, sp, be, S=200_000, n_grilla=60, seed=0, nivel=0.95, chunk=200_000):
    """
    C:(G,V) conteos. Retorna (DataFrame por (grupo, esfera), dict resumen). Probabilidad por salida:
      subset: P(esfera en un sorteo) = n·θ_j ;  posicional: P(dígito j en la posición g) = θ_gj.
    El hiperparámetro `a` (concentración simétrica, compartida entre grupos) tiene posterior sobre una rejilla
    log-uniforme [0.5, 1e6]: a grande ≡ contracción total hacia el uniforme.
    """
    sp = gs.spec(sp)
    C = np.asarray(C, float)
    G, V = C.shape
    T = C.sum(1)
    grilla = np.exp(np.linspace(np.log(0.5), np.log(1e6), n_grilla))
    ll = np.zeros(n_grilla)
    for g in range(G):
        ll += (special.gammaln(V * grilla) - special.gammaln(V * grilla + T[g])
               + special.gammaln(grilla[:, None] + C[g][None, :]).sum(1) - V * special.gammaln(grilla))
    w = np.exp(ll - ll.max())
    w /= w.sum()
    rng = np.random.default_rng(int(seed))
    a_s = rng.choice(grilla, size=int(S), p=w)
    esc = sp.n if sp.tipo == "subset" else 1.0
    cols = []
    lo_q, hi_q = (1 - nivel) / 2, 1 - (1 - nivel) / 2
    filas = []
    for g in range(G):
        th = np.empty((int(S), V), dtype=np.float32)
        for s0 in range(0, int(S), chunk):
            s1 = min(int(S), s0 + chunk)
            conc = a_s[s0:s1, None] + C[g][None, :]
            gam = be.to_numpy(be.gamma(conc))
            th[s0:s1] = gam / np.maximum(gam.sum(1, keepdims=True), 1e-30)
        prob = th * esc
        p0 = 1.0 / V * esc
        media = prob.mean(0)
        lo, hi = np.quantile(prob, [lo_q, hi_q], axis=0)
        for j in range(V):
            filas.append({"grupo": g if sp.tipo == "posicional" else 0, "valor": j + sp.vmin,
                          "freq_obs": C[g, j] / max(T[g], 1) * esc, "post_media": float(media[j]),
                          "ic_lo": float(lo[j]), "ic_hi": float(hi[j]), "p_nulo": p0,
                          "P(theta>nulo)": float((prob[:, j] > p0).mean()),
                          "excluye_nulo": bool(lo[j] > p0 or hi[j] < p0)})
    a_med = float(np.sum(grilla * w))
    contraccion = float(np.mean([V * a_med / (V * a_med + T[g]) for g in range(G)]))
    resumen = {"a_post_media": a_med, "a_log10_mediana": float(np.log10(np.median(a_s))),
               "contraccion_hacia_uniforme": contraccion, "S": int(S)}
    return pd.DataFrame(filas), resumen


def analisis_mc(draws, sp, gestor=None, n_sorteos_mc=2_000_000, B_min=200, S_post=200_000, seed=0, alpha=0.05,
                progreso=None):
    """
    Orquesta: p-valores MC exactos de 3 estadísticos de frecuencia + posterior jerárquico por esfera.
    `n_sorteos_mc` = presupuesto TOTAL de sorteos simulados por pasada (B = n_sorteos_mc // N, mínimo B_min).
    """
    t0 = time.time()
    sp = gs.spec(sp)
    gestor = gestor or gu.GestorDispositivo("auto", seed=seed)
    be = gestor.backend(seed)
    Y = gs.indicadores(draws, sp)
    N = len(Y)
    B = int(max(B_min, int(n_sorteos_mc) // max(N, 1)))
    Cobs = conteos_historia(Y, sp)
    obs = estadisticos_conteos(Cobs[None], sp, N)
    nulo = estadisticos_conteos(simular_nulo_conteos(sp, N, B, be, progreso=progreso), sp, N)
    filas = []
    for k in ESTADISTICOS:
        filas.append({"estadistico": k, "observado": float(obs[k][0]), "nulo_media": float(nulo[k].mean()),
                      "nulo_p95": float(np.quantile(nulo[k], 0.95)), "p_valor_mc": pvalor_empirico(obs[k][0], nulo[k]),
                      "B": B})
    df = pd.DataFrame(filas)
    df["q_BH"] = bh_qvalores(df["p_valor_mc"].to_numpy())
    df["significativo"] = df["q_BH"] < alpha
    post, res = posterior_dirichlet_jerarquico(Cobs, sp, be, S=S_post, seed=seed)
    be.sync()
    return {"pvalores": df, "posterior": post, "resumen_posterior": res, "B": B, "N": N,
            "sorteos_simulados": int(B) * int(N), "backend": be.nombre, "tiempo_s": round(time.time() - t0, 2)}
