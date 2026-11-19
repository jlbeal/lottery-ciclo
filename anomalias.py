#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
anomalias.py - CAPA 3 (2.0-thesis): anomalías, predicción conforme, e-values, redes de co-ocurrencia y TDA (H0).

Todo se calibra contra el nulo físico exacto (nulo_fisico.generar_lotes), que es simulable, así que no hay supuestos
distribucionales sobre los puntajes:
* iforest_conforme: IsolationForest ajustado SOLO a sorteos justos simulados; el puntaje de cada sorteo real recibe un
  p-valor conforme (1+#{cal>=s})/(n_cal+1), válido bajo H0 por intercambiabilidad. Se prueba (a) uniformidad de esos p
  (exceso de p pequeños, binomial) y (b) cada sorteo con BH.
* e-values: procesos de apuesta (mezcla Beta(1,1) de razones de verosimilitud vs p0) por bola. Son supermartingalas bajo
  H0: sup_t E_t >= 1/alfa rechaza con validez en cualquier momento de paro (desigualdad de Ville). Entre bolas se usa
  e-BH (Wang-Ramdas), válido bajo dependencia arbitraria.
* red de co-ocurrencia: autovalor máximo y modularidad espectral de la matriz de residuos estandarizados; p por MC.
* TDA: SOLO homología persistente de dimensión 0 (vida de componentes = aristas del árbol generador mínimo) sobre una
  inmersión de retardos de la suma. NO se calcula H1 (no hay ripser/gudhi en el entorno); se dice en la nota.
Cada función devuelve filas {prueba, familia, estadistico, p_value, nota}.
"""
import math

import numpy as np
from scipy import stats
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

import games_spec as gs
import nulo_fisico as nf


def _fila(prueba, familia, est, p, nota=""):
    return {"prueba": prueba, "familia": familia, "estadistico": float(est), "p_value": float(p), "nota": nota}


def _mc_p(obs, nula, lado="der"):
    nula = np.asarray(nula, float)
    nula = nula[np.isfinite(nula)]
    if lado == "der":
        return (1 + int((nula >= obs).sum())) / (len(nula) + 1)
    return (1 + int((nula <= obs).sum())) / (len(nula) + 1)


# ---------------------------------------------------------------------------------------------- Isolation Forest
def features_sorteo(vals, sp):
    """Descriptores permutación-invariantes por sorteo (N, F): suma, rango, pares, huecos, consecutivos, desv. est."""
    sp = gs.spec(sp)
    v = np.sort(np.asarray(vals, float), axis=1)
    d = np.diff(v, axis=1) if v.shape[1] > 1 else np.zeros((len(v), 1))
    F = [v.sum(1), v[:, -1] - v[:, 0], (v % 2 == 0).sum(1), d.max(1), (d == 1).sum(1), v.std(1),
         (v <= sp.vmin + sp.V / 2).sum(1)]
    return np.column_stack(F)


def iforest_conforme(draws, sp, n_cal=20000, seed=0, q=0.05, dispositivo="numpy"):
    """Devuelve (filas de la batería, DataFrame de sorteos con p conforme y q_BH)."""
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    from multiplicidad import bh_q
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    pool = nf.generar_lotes(sp, 1, int(n_cal), seed=seed + 31, dispositivo=dispositivo)[0]
    Xcal = features_sorteo(pool, sp)
    mitad = len(Xcal) // 2                                   # mitad ajusta, mitad calibra (split conforme)
    f = IsolationForest(n_estimators=200, random_state=seed, contamination="auto").fit(Xcal[:mitad])
    s_cal = -f.score_samples(Xcal[mitad:])                  # mayor = más anómalo
    s_obs = -f.score_samples(features_sorteo(vals, sp))
    s_sorted = np.sort(s_cal)
    ge = len(s_sorted) - np.searchsorted(s_sorted, s_obs, side="left")
    p = (1.0 + ge) / (len(s_sorted) + 1.0)
    qv = bh_q(p)
    k = int((p <= 0.05).sum())
    p_exceso = float(stats.binomtest(k, N, 0.05, alternative="greater").pvalue)
    ks = float(stats.kstest(p, "uniform").pvalue)
    filas = [_fila("iforest_exceso_p05", "anomalias", k / N, p_exceso,
                   "fracción de sorteos con p conforme<=0.05 (esperada 0.05); binomial unilateral"),
             _fila("iforest_uniformidad_KS", "anomalias", float(stats.kstest(p, "uniform").statistic), ks,
                   "p conformes vs U(0,1); los p son super-uniformes bajo H0 (conservador)")]
    df = pd.DataFrame({"concurso": draws["concurso"].to_numpy() if "concurso" in draws else np.arange(N),
                       "score": s_obs, "p_conforme": p, "q_BH": qv, "anomalo": qv <= q})
    return filas, df


# ---------------------------------------------------------------------------------------------- e-values
def eproceso_beta(y, p0):
    """log E_t de la mezcla Beta(1,1) vs Bernoulli(p0), t=1..N. Supermartingala bajo H0 (E_0=1)."""
    y = np.asarray(y, float)
    t = np.arange(1, len(y) + 1, dtype=float)
    s = np.cumsum(y)
    from scipy.special import betaln
    lg = betaln(1 + s, 1 + t - s) - (s * math.log(p0) + (t - s) * math.log(1 - p0))
    return lg


def ebh(e, alpha=0.05):
    """e-BH (Wang & Ramdas 2022): rechaza las k* hipótesis con mayor e, k*=max{k: k*e_(k)/m >= 1/alpha}."""
    e = np.asarray(e, float)
    m = len(e)
    orden = np.argsort(-e)
    ks = np.arange(1, m + 1)
    ok = ks * e[orden] / m >= 1.0 / alpha
    rech = np.zeros(m, bool)
    if ok.any():
        rech[orden[: int(ks[ok].max())]] = True
    return rech


def eprocesos_bolas(draws, sp, alpha=0.05):
    """e-proceso por bola. Devuelve (filas, DataFrame por bola con log10 e_final, log10 e_max, rechaza_ebh)."""
    import pandas as pd
    sp = gs.spec(sp)
    Y = gs.indicadores(gs.valores(draws, sp), sp)
    p0 = gs.uniforme_vector(sp)
    K = Y.shape[1]
    lE = np.array([eproceso_beta(Y[:, k], p0[k]) for k in range(K)])      # (K, N) en ln
    fin, mx = lE[:, -1], lE.max(1)
    reb = ebh(np.exp(np.clip(fin, -700, 700)), alpha)
    # e-valor combinado (promedio de e entre bolas = e-valor válido bajo H0, dependencia arbitraria)
    lprom = float(np.logaddexp.reduce(fin) - math.log(K))
    # p válido a partir de e: min(1, 1/e)  (Markov); usar el e-valor máximo "en cualquier momento" por bola con Bonferroni
    p_prom = min(1.0, math.exp(-max(lprom, 0.0)))
    p_max = min(1.0, K * math.exp(-max(mx.max(), 0.0)))
    filas = [_fila("eproceso_prom_bolas", "e-values", lprom / math.log(10), p_prom,
                   "log10 de la media de e finales entre bolas; p=min(1,1/e) (Markov)"),
             _fila("eproceso_sup_bonferroni", "e-values", mx.max() / math.log(10), p_max,
                   "sup_t E_t por bola (Ville) con Bonferroni entre K bolas; válido en paro opcional")]
    df = pd.DataFrame({"bola": np.arange(K) + (sp.vmin if sp.tipo == "subset" else 0),
                       "log10_e_final": fin / math.log(10), "log10_e_max": mx / math.log(10), "rechaza_ebh": reb})
    return filas, df


# ---------------------------------------------------------------------------------------------- redes
def _residuos_coocurrencia(vals, sp):
    """Matriz (V,V) de residuos estandarizados de co-ocurrencia para subset."""
    Y = gs.indicadores(vals, sp)[:, :sp.V].astype(float)
    N = len(Y)
    C = Y.T @ Y
    p2 = sp.n * (sp.n - 1) / (sp.V * (sp.V - 1))
    var = N * p2 * (1 - p2)
    R = (C - N * p2) / math.sqrt(var)
    np.fill_diagonal(R, 0.0)
    return R


def _modularidad_espectral(R):
    """Mayor autovalor de la matriz de residuos y modularidad Q de la partición por signo del autovector principal."""
    w, U = np.linalg.eigh(R)
    lam = float(w[-1])
    s = np.sign(U[:, -1])
    s[s == 0] = 1
    A = np.clip(R, 0, None)
    m2 = A.sum()
    if m2 <= 0:
        return lam, 0.0
    k = A.sum(1)
    B = A - np.outer(k, k) / m2
    Q = float((s @ B @ s) / (2 * m2))
    return lam, Q


def red_coocurrencia(draws, sp, B=200, seed=0, dispositivo="numpy"):
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return [_fila("red_coocurrencia", "red", np.nan, np.nan, "solo juegos subset")]
    vals = gs.valores(draws, sp)
    lam, Q = _modularidad_espectral(_residuos_coocurrencia(vals, sp))
    lotes = nf.generar_lotes(sp, int(B), len(vals), seed=seed + 5, dispositivo=dispositivo)
    nl, nq = [], []
    for b in range(int(B)):
        l, q = _modularidad_espectral(_residuos_coocurrencia(lotes[b], sp))
        nl.append(l), nq.append(q)
    return [_fila("red_lambda_max", "red", lam, _mc_p(lam, nl), "autovalor máximo de residuos de pares; MC"),
            _fila("red_modularidad", "red", Q, _mc_p(Q, nq), "modularidad espectral de residuos positivos; MC")]


# ---------------------------------------------------------------------------------------------- TDA (H0)
def persistencia_h0(X):
    """Vidas H0 (Vietoris-Rips) = longitudes de aristas del MST."""
    D = squareform(pdist(X))
    T = minimum_spanning_tree(D).toarray()
    return np.sort(T[T > 0])


def _embed(z, dim=3, tau=1):
    n = len(z) - (dim - 1) * tau
    return np.column_stack([z[i * tau:i * tau + n] for i in range(dim)])


def tda_h0(draws, sp, B=100, seed=0, dim=3, tau=1, max_pts=600, dispositivo="numpy"):
    import regimenes as rg
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    n_use = min(N, max_pts + (dim - 1) * tau)
    ini = N - n_use

    def stat(v):
        z = rg.series_z(v[ini:], sp)["suma"]
        z = (z - z.mean()) / (z.std() + 1e-12)
        vid = persistencia_h0(_embed(z, dim, tau))
        return float(vid.sum()), float(vid.max())
    tot, mx = stat(vals)
    lotes = nf.generar_lotes(sp, int(B), N, seed=seed + 9, dispositivo=dispositivo)
    nulo = np.array([stat(lotes[b]) for b in range(int(B))])
    nota = f"solo H0 (MST) sobre inmersión de retardos dim={dim}, últimos {n_use} sorteos; H1 no calculada"
    return [_fila("tda_h0_persistencia_total", "tda", tot, 2 * min(_mc_p(tot, nulo[:, 0]), _mc_p(tot, nulo[:, 0], "izq")), nota),
            _fila("tda_h0_persistencia_max", "tda", mx, 2 * min(_mc_p(mx, nulo[:, 1]), _mc_p(mx, nulo[:, 1], "izq")), nota)]


# ---------------------------------------------------------------------------------------------- orquestador
def correr_capa3(draws, sp, B=100, seed=0, n_cal=20000, dispositivo="numpy", q=0.05):
    """Filas de batería + tablas por sorteo/bola. Cada familia aislada: un error se anota y no detiene."""
    sp = gs.spec(sp)
    filas, tablas, errores = [], {}, []
    for nombre, f in (("iforest", lambda: iforest_conforme(draws, sp, n_cal, seed, q, dispositivo)),
                      ("eprocesos", lambda: eprocesos_bolas(draws, sp, q)),
                      ("red", lambda: (red_coocurrencia(draws, sp, B, seed, dispositivo), None)),
                      ("tda", lambda: (tda_h0(draws, sp, max(19, B // 2), seed, dispositivo=dispositivo), None))):
        try:
            fl, tb = f()
            filas += fl
            if tb is not None:
                tablas[nombre] = tb
        except Exception as e:
            errores.append({"paso": nombre, "error": f"{type(e).__name__}: {e}"})
    return {"filas": filas, "tablas": tablas, "errores": errores}
