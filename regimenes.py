#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regimenes.py - Econometría de regímenes y cambio estructural.

Volatilidad y regímenes sobre series por sorteo (suma estandarizada y dispersión):
  * ARCH-LM (Engle, analítico chi2) y GARCH(1,1) por máxima verosimilitud (filtro IIR vectorizado); LRT contra
    varianza constante con p Monte Carlo contra el nulo físico (la nula del LRT está en la frontera del espacio de
    parámetros: no es chi2).
  * Markov-Switching de Hamilton, 2 regímenes gaussianos (media y varianza), por EM; LRT vs 1 régimen con p MC.
  * HSMM de 2 regímenes con duraciones binomiales negativas (r=2 fases por régimen, expandido a un HMM de 4 estados),
    por MLE directa. Se reporta ΔlogL frente a 1 régimen y frente a Markov-Switching (mismo número de parámetros);
    p MC opcional (costoso).
Detección de cambio (Hipótesis, no veredicto):
  * CUSUM bilateral, Page-Hinkley y Shiryaev-Roberts sobre la serie estandarizada; umbral calibrado por Monte Carlo para
    una tasa de falsas alarmas dada (no un umbral "de manual").
  * PELT multivariado sobre los indicadores (coste = -logverosimilitud Bernoulli por tramo, penalidad MBIC).
  * BCPD (Adams-MacKay) con prior Normal-Gamma sobre la serie.
  * LRT antes/después: chi2 de tabla 2xK en cada corte con p del SUPREMO por Monte Carlo (pruebas_extra.barrido_corte).
CONFIRMACIÓN EN 2 ETAPAS: se declara cambio estructural solo si coinciden (1) una alarma CUSUM, (2) un cambio de BCPD o
PELT a menos de `tol` sorteos del punto de CUSUM y (3) el LRT del supremo rechaza H0: theta_antes = theta_despues.
Limitación: CUSUM y BCPD miran la SERIE (suma/dispersión): un cambio de peso de una sola bola puede no moverla; en ese
caso solo PELT multivariado y el LRT lo ven y el resultado queda como "hipótesis no confirmada en 2 etapas".
Metadatos operativos (opcional): `cruzar_metadatos` compara los cortes con un CSV (fecha, evento) dado por el usuario.
"""
import math

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.signal import lfilter

import games_spec as gs
import nulo_fisico as nf
import pruebas_extra as px


# ----------------------------------------------------------------------------------------------
# Series
# ----------------------------------------------------------------------------------------------
def series_z(vals, sp):
    """dict nombre -> serie estandarizada con momentos NULOS exactos (suma) o muestrales (dispersión)."""
    sp = gs.spec(sp)
    v = np.asarray(vals, float)
    sig2 = (sp.V ** 2 - 1) / 12.0
    mu = sp.vmin + (sp.V - 1) / 2.0
    var_mean = sig2 / sp.n * ((sp.V - sp.n) / (sp.V - 1) if sp.tipo == "subset" else 1.0)
    z_suma = (v.mean(1) - mu) / math.sqrt(var_mean)
    d = v.std(1)
    return {"suma": z_suma, "dispersion": (d - d.mean()) / (d.std() + 1e-12)}


# ----------------------------------------------------------------------------------------------
# ARCH-LM y GARCH(1,1)
# ----------------------------------------------------------------------------------------------
def arch_lm(e, q=5):
    e = np.asarray(e, float) - np.mean(e)
    y = e[q:] ** 2
    X = np.column_stack([np.ones(len(y))] + [e[q - j:-j] ** 2 for j in range(1, q + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lm = len(y) * r2
    return float(lm), float(stats.chi2.sf(lm, q))


def _garch_nll(par, e, v0):
    w, a, b = par
    if w <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
        return 1e10
    u = w + a * np.concatenate([[v0], e[:-1] ** 2])
    h = lfilter([1.0], [1.0, -b], u, zi=[b * v0])[0]
    if np.any(h <= 0):
        return 1e10
    return 0.5 * float((np.log(h) + e ** 2 / h).sum() + len(e) * math.log(2 * math.pi))


def garch11(e):
    """MLE de GARCH(1,1) con media cero sobre e (se resta la media). Devuelve dict: omega, alfa, beta, ll, ll_const."""
    e = np.asarray(e, float) - np.mean(e)
    v0 = float(e.var())
    best = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.60), (0.02, 0.30)):
        r = optimize.minimize(_garch_nll, [v0 * (1 - a0 - b0), a0, b0], args=(e, v0), method="Nelder-Mead",
                              options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 600})
        if best is None or r.fun < best.fun:
            best = r
    ll_c = -0.5 * float(len(e) * (math.log(2 * math.pi * v0) + 1))
    w, a, b = best.x
    return {"omega": float(w), "alfa": float(a), "beta": float(b), "ll": float(-best.fun), "ll_const": ll_c,
            "LR": float(max(0.0, 2 * (-best.fun - ll_c)))}


def prueba_garch(z, nombre, lotes_z=None):
    """ARCH-LM (analítico) y LRT GARCH con p MC contra `lotes_z` (lista de series nulas de la misma longitud)."""
    lm, p_lm = arch_lm(z)
    g = garch11(z)
    filas = [{"prueba": f"ARCH_LM_{nombre}", "familia": "volatilidad", "estadistico": lm, "p_value": p_lm,
              "nota": "chi2(5) analítico"}]
    p_g = float("nan")
    if lotes_z is not None and len(lotes_z) >= 19:
        s = np.array([garch11(x)["LR"] for x in lotes_z])
        p_g = float((1 + (s >= g["LR"]).sum()) / (len(s) + 1))
    filas.append({"prueba": f"GARCH11_LRT_{nombre}", "familia": "volatilidad", "estadistico": g["LR"], "p_value": p_g,
                  "nota": f"alfa={g['alfa']:.3f} beta={g['beta']:.3f}; p MC B={0 if lotes_z is None else len(lotes_z)}"})
    return filas


# ----------------------------------------------------------------------------------------------
# Markov-Switching (Hamilton) por EM y HSMM por MLE directa
# ----------------------------------------------------------------------------------------------
def _dens(x, mu, sg):
    return np.exp(-0.5 * ((x - mu) / sg) ** 2) / (sg * math.sqrt(2 * math.pi))


def ms2_em(x, iters=40, seed=0, tol=1e-6):
    """2 regímenes gaussianos (mu_i, sigma_i) con matriz de transición P. Devuelve dict con ll, params, prob_suave."""
    x = np.asarray(x, float)
    N = len(x)
    rng = np.random.default_rng(seed)
    q1, q2 = np.quantile(x, [0.3, 0.7])
    mu = np.array([x[x <= q1].mean(), x[x >= q2].mean()]) + rng.normal(0, 0.01, 2)
    sg = np.array([x.std(), x.std() * 1.3])
    P = np.array([[0.95, 0.05], [0.05, 0.95]])
    pi0 = np.array([0.5, 0.5])
    ll_old = -np.inf
    for it in range(iters):
        B = np.stack([_dens(x, mu[0], sg[0]), _dens(x, mu[1], sg[1])], 1) + 1e-300
        al = np.empty((N, 2))
        c = np.empty(N)
        a = pi0 * B[0]
        c[0] = a.sum()
        al[0] = a / c[0]
        for t in range(1, N):
            a = (al[t - 1] @ P) * B[t]
            c[t] = a.sum()
            al[t] = a / c[t]
        ll = float(np.log(c).sum())
        be = np.empty((N, 2))
        be[-1] = 1.0
        for t in range(N - 2, -1, -1):
            be[t] = (P @ (B[t + 1] * be[t + 1])) / c[t + 1]
        gam = al * be
        gam /= gam.sum(1, keepdims=True)
        xi = np.zeros((2, 2))
        for t in range(N - 1):
            m = al[t][:, None] * P * (B[t + 1] * be[t + 1])[None, :]
            xi += m / m.sum()
        P = xi / xi.sum(1, keepdims=True)
        w = gam.sum(0)
        mu = (gam * x[:, None]).sum(0) / w
        sg = np.sqrt((gam * (x[:, None] - mu) ** 2).sum(0) / w)
        sg = np.maximum(sg, 1e-3)
        pi0 = gam[0]
        if abs(ll - ll_old) < tol:
            break
        ll_old = ll
    ll_1 = float(stats.norm.logpdf(x, x.mean(), x.std()).sum())
    return {"ll": ll, "ll_1": ll_1, "LR": float(max(0.0, 2 * (ll - ll_1))), "mu": mu, "sigma": sg, "P": P, "gamma": gam}


def _hsmm_ll(par, x):
    """log-verosimilitud HSMM 2 regímenes, duraciones NegBin(r=2): 4 estados (1a,1b,2a,2b)."""
    m1, m2, ls1, ls2, lq1, lq2 = par
    s1, s2 = math.exp(ls1), math.exp(ls2)
    q1, q2 = 1 / (1 + math.exp(-lq1)), 1 / (1 + math.exp(-lq2))
    if not (1e-3 < q1 < 1 - 1e-3 and 1e-3 < q2 < 1 - 1e-3 and s1 > 1e-3 and s2 > 1e-3):
        return -1e10
    T = np.array([[1 - q1, q1, 0, 0], [0, 1 - q1, q1, 0], [0, 0, 1 - q2, q2], [q2, 0, 0, 1 - q2]])
    E = np.stack([_dens(x, m1, s1), _dens(x, m1, s1), _dens(x, m2, s2), _dens(x, m2, s2)], 1) + 1e-300
    a = np.array([0.5, 0, 0.5, 0]) * E[0]
    ll = math.log(a.sum())
    a /= a.sum()
    for t in range(1, len(x)):
        a = (a @ T) * E[t]
        s = a.sum()
        ll += math.log(s)
        a /= s
    return ll


def hsmm2(x, ms=None, seed=0):
    """MLE directa del HSMM (2 regímenes, NegBin r=2). Devuelve dict con ll y parámetros; compara con MS y 1 régimen."""
    x = np.asarray(x, float)
    if ms is None:
        ms = ms2_em(x, seed=seed)
    mu, sg, P = ms["mu"], ms["sigma"], ms["P"]
    inicio = np.array([mu[0], mu[1], math.log(sg[0]), math.log(sg[1]),
                       math.log(max(1 - P[0, 0], 1e-3) * 2 / (1 - max(1 - P[0, 0], 1e-3) * 2 + 1e-9) + 1e-9),
                       math.log(max(1 - P[1, 1], 1e-3) * 2 / (1 - max(1 - P[1, 1], 1e-3) * 2 + 1e-9) + 1e-9)])
    inicio[4:] = np.clip(np.nan_to_num(inicio[4:], nan=-2.0), -6, 4)
    r = optimize.minimize(lambda p: -_hsmm_ll(p, x), inicio, method="Nelder-Mead",
                          options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 400})
    q = 1 / (1 + np.exp(-r.x[4:]))
    return {"ll": float(-r.fun), "ll_1": ms["ll_1"], "ll_ms": ms["ll"], "LR_vs_1": float(max(0, 2 * (-r.fun - ms["ll_1"]))),
            "dLL_vs_MS": float(-r.fun - ms["ll"]), "dur_media": (2 / q).tolist(), "mu": r.x[:2].tolist()}


def tabla_regimenes(draws, sp, B_ms=20, B_hsmm=0, seed=0, series=("suma",), dispositivo="numpy"):
    """Markov-Switching + HSMM por serie. p MC con B_ms (y B_hsmm opcional) simulaciones del nulo físico."""
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    zs = series_z(vals, sp)
    lotes = nf.generar_lotes(sp, int(max(B_ms, B_hsmm, 1)), N, seed=seed, dispositivo=dispositivo)
    filas = []
    for s in series:
        x = zs[s]
        ms = ms2_em(x, seed=seed)
        nulas = [ms2_em(series_z(lotes[b], sp)[s], iters=25, seed=b) for b in range(int(B_ms))] if B_ms else []
        p = float((1 + sum(n["LR"] >= ms["LR"] for n in nulas)) / (len(nulas) + 1)) if len(nulas) >= 19 else float("nan")
        filas.append({"prueba": f"MarkovSwitching_LRT_{s}", "familia": "regimenes", "estadistico": ms["LR"],
                      "p_value": p, "nota": f"mu={np.round(ms['mu'], 3).tolist()} sigma={np.round(ms['sigma'], 3).tolist()} "
                                            f"persist={np.round(np.diag(ms['P']), 3).tolist()}; B={len(nulas)}"})
        if B_hsmm is not None:
            h = hsmm2(x, ms=ms, seed=seed)
            p_h = float("nan")
            if B_hsmm and B_hsmm >= 19:
                sims = []
                for b in range(int(B_hsmm)):
                    zb = series_z(lotes[b], sp)[s]
                    sims.append(hsmm2(zb, seed=b)["LR_vs_1"])
                p_h = float((1 + (np.array(sims) >= h["LR_vs_1"]).sum()) / (len(sims) + 1))
            filas.append({"prueba": f"HSMM_LRT_{s}", "familia": "regimenes", "estadistico": h["LR_vs_1"], "p_value": p_h,
                          "nota": f"dLL vs MS={h['dLL_vs_MS']:.3f}; duración media={np.round(h['dur_media'], 1).tolist()}; "
                                  f"{'p MC B=' + str(B_hsmm) if B_hsmm else 'sin p (B_hsmm=0): solo descriptivo'}"})
    return filas


# ----------------------------------------------------------------------------------------------
# Detectores secuenciales (generan hipótesis) con umbral calibrado por Monte Carlo
# ----------------------------------------------------------------------------------------------
def cusum_bilateral(z, k=0.25):
    """Devuelve (S_max_bilateral (N,), S+, S-)."""
    sp_, sm_ = np.zeros(len(z)), np.zeros(len(z))
    a = b = 0.0
    for t, x in enumerate(z):
        a = max(0.0, a + x - k)
        b = max(0.0, b - x - k)
        sp_[t], sm_[t] = a, b
    return np.maximum(sp_, sm_), sp_, sm_


def page_hinkley(z, delta=0.25):
    """Estadístico PH bilateral: max de (suma acumulada centrada - su mínimo/máximo previo)."""
    m = np.cumsum(z - np.mean(z[:20]) - delta)
    ph_up = m - np.minimum.accumulate(m)
    m2 = np.cumsum(-(z - np.mean(z[:20])) - delta)
    ph_dn = m2 - np.minimum.accumulate(m2)
    return np.maximum(ph_up, ph_dn)


def shiryaev_roberts(z, delta=0.5):
    """SR bilateral (log): max de los dos SR de cambio de media +-delta."""
    out = np.empty(len(z))
    r1 = r2 = 0.0
    for t, x in enumerate(z):
        r1 = (1 + r1) * math.exp(delta * x - delta ** 2 / 2)
        r2 = (1 + r2) * math.exp(-delta * x - delta ** 2 / 2)
        out[t] = math.log(max(r1, r2))
    return out


def calibrar_umbral(estadistico_fn, sp, N, serie="suma", alpha=0.05, B=200, seed=0, dispositivo="numpy"):
    """Umbral h tal que P(max_t S_t > h | nulo físico) = alpha (tasa de falsa alarma por serie completa)."""
    sp = gs.spec(sp)
    lotes = nf.generar_lotes(sp, B, N, seed=seed, dispositivo=dispositivo)
    mx = np.array([estadistico_fn(series_z(lotes[b], sp)[serie]).max() for b in range(B)])
    return float(np.quantile(mx, 1 - alpha))


def _corte_ml(x):
    """Estimador de máxima verosimilitud de un único cambio de media: argmax t(n-t)/n * (m1-m2)^2."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 20:
        return 0
    c = np.cumsum(x)
    t = np.arange(5, n - 5)
    m1 = c[t - 1] / t
    m2 = (c[-1] - c[t - 1]) / (n - t)
    return int(t[np.argmax(t * (n - t) / n * (m1 - m2) ** 2)])


def detectar_cusum(z, h, k=0.25):
    """Primera alarma CUSUM bilateral y, con los datos hasta la alarma, el corte de máxima verosimilitud
    (`inicio_estimado`: el último cero del CUSUM es un localizador pobre cuando el salto es pequeño)."""
    S, sp_, sm_ = cusum_bilateral(z, k)
    idx = np.where(S > h)[0]
    if len(idx) == 0:
        return None
    t = int(idx[0])
    return {"alarma": t, "inicio_estimado": _corte_ml(z[:t + 1]), "direccion": "sube" if sp_[t] >= sm_[t] else "baja"}


# ----------------------------------------------------------------------------------------------
# PELT multivariado y BCPD
# ----------------------------------------------------------------------------------------------
def _coste_tramos(cum, ini, fin):
    """-logverosimilitud Bernoulli independiente por columna, tramos [ini, fin) (ini vector, fin escalar)."""
    m = (fin - ini).astype(float)[:, None]
    s = cum[fin][None, :] - cum[ini]
    p = np.clip(s / m, 1e-12, 1 - 1e-12)
    return -(s * np.log(p) + (m - s) * np.log(1 - p)).sum(1)


def pelt(Y, penal=None, minseg=30, paso=1):
    """
    Cambios de PELT con coste Bernoulli multivariado. penal por defecto MBIC: 0.5 * K * ln N con K = columnas libres.
    paso>1 restringe los puntos de corte a múltiplos de `paso` (acelera; resolución = paso sorteos).
    Devuelve (lista de índices de corte, penalidad usada).
    """
    Y = np.asarray(Y, float)
    N, K = Y.shape
    if penal is None:
        penal = 0.5 * K * math.log(N)
    cum = np.vstack([np.zeros((1, K)), np.cumsum(Y, 0)])
    F = np.full(N + 1, np.inf)
    F[0] = -penal
    last = np.zeros(N + 1, dtype=int)
    R = [0]
    for t in range(minseg, N + 1):
        if paso > 1 and t % paso and t != N:
            continue
        cand = np.array([c for c in R if t - c >= minseg])
        if len(cand) == 0:
            continue
        val = F[cand] + _coste_tramos(cum, cand, t) + penal
        j = int(np.argmin(val))
        F[t], last[t] = val[j], cand[j]
        keep = [c for c, v in zip(cand, val - penal) if v <= F[t]]
        R = [c for c in R if (t - c < minseg) or c in set(keep)] + [t]
    cps, t = [], N
    while t > 0 and last[t] > 0:
        cps.append(int(last[t]))
        t = int(last[t])
    return sorted(cps), float(penal)


def bcpd(x, hazard=1 / 250.0, mu0=0.0, kappa0=1.0, alpha0=1.0, beta0=1.0, ventana=15):
    """
    Adams & MacKay con Normal-Gamma. Devuelve dict: p_reciente (N,) = P(run length <= ventana), run_map (N,).
    Un cambio en t se sugiere cuando p_reciente > 0.9 (la a priori es ~ventana*hazard ≈ 6%).
    """
    x = np.asarray(x, float)
    N = len(x)
    R = np.zeros(N + 1)
    R[0] = 1.0
    mu = np.array([mu0])
    kappa = np.array([kappa0])
    alpha = np.array([alpha0])
    beta = np.array([beta0])
    p_rec, run_map = np.zeros(N), np.zeros(N, dtype=int)
    for t in range(N):
        xt = x[t]
        df = 2 * alpha
        scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
        pred = stats.t.pdf(xt, df, loc=mu, scale=scale)
        growth = R[:t + 1] * pred * (1 - hazard)
        cp = float((R[:t + 1] * pred * hazard).sum())
        R[1:t + 2] = growth
        R[0] = cp
        R[:t + 2] /= R[:t + 2].sum()
        mu_n = np.concatenate([[mu0], (kappa * mu + xt) / (kappa + 1)])
        beta_n = np.concatenate([[beta0], beta + kappa * (xt - mu) ** 2 / (2 * (kappa + 1))])
        kappa = np.concatenate([[kappa0], kappa + 1])
        alpha = np.concatenate([[alpha0], alpha + 0.5])
        mu, beta = mu_n, beta_n
        p_rec[t] = R[:min(ventana, t + 1) + 1].sum()
        run_map[t] = int(np.argmax(R[:t + 2]))
    return {"p_reciente": p_rec, "run_map": run_map}


def cambios_bcpd(x, umbral=0.9, burn=60, **kw):
    r = bcpd(x, **kw)
    pr = r["p_reciente"].copy()
    pr[:burn] = 0
    idx = np.where(pr > umbral)[0]
    if len(idx) == 0:
        return [], r
    cps, ult = [], -10 ** 9
    for t in idx:
        c = int(t - r["run_map"][t])
        if c - ult > 50:
            cps.append(c)
            ult = c
    return cps, r


# ----------------------------------------------------------------------------------------------
# Confirmación en 2 etapas y metadatos
# ----------------------------------------------------------------------------------------------
def confirmar_cambio(draws, sp, alpha=0.05, B_cal=150, B_lrt=200, tol=150, seed=0, serie="suma", paso_pelt=5,
                     dispositivo="numpy"):
    """
    Resultado: dict con cusum (alarma/umbral), bcpd (cambios), pelt (cambios), lrt (tau*, chi2, p_sup) y 'confirmado'
    (CUSUM + (BCPD o PELT a < tol sorteos) + LRT p<alpha). Estas son hipótesis hasta que se crucen con metadatos.
    """
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    Y = gs.indicadores(vals, sp)
    z = series_z(vals, sp)[serie]
    h = calibrar_umbral(lambda s: cusum_bilateral(s)[0], sp, N, serie, alpha, B_cal, seed, dispositivo)
    cus = detectar_cusum(z, h)
    cps_b, _ = cambios_bcpd(z)
    cps_p, pen = pelt(Y, paso=paso_pelt)
    tau, chi2, p = px.barrido_corte(Y, B=B_lrt, seed=seed, sp=sp)
    lrt = {"tau": int(tau), "chi2": float(chi2), "p_sup": float(p)}
    cerca = lambda cps, t: any(abs(c - t) <= tol for c in cps)
    et1 = cus is not None
    et2 = bool(et1 and (cerca(cps_b, cus["inicio_estimado"]) or cerca(cps_p, cus["inicio_estimado"])
                         or cerca(cps_b, cus["alarma"]) or cerca(cps_p, cus["alarma"])))
    et3 = p < alpha
    conf = bool(et1 and et2 and et3)
    return {"serie": serie, "umbral_cusum": h, "cusum": cus, "bcpd": cps_b, "pelt": cps_p, "pelt_penal": pen, "lrt": lrt,
            "etapas": {"cusum": et1, "bcpd_o_pelt_cercano": et2, "lrt": et3}, "confirmado": conf,
            "texto": ("Cambio estructural CONFIRMADO en 2 etapas (CUSUM + BCPD/PELT + LRT): evidencia de desviación del "
                      "mecanismo nulo en ese periodo; requiere cruce con metadatos operativos."
                      if conf else
                      "Sin confirmación en 2 etapas. Las señales aisladas son hipótesis, no un cambio estructural.")}


def tabla_cambio(res, draws=None):
    """Convierte confirmar_cambio en filas comparables (p del LRT) para la batería con FDR."""
    f = [{"prueba": "LRT_cambio_supremo", "familia": "cambio_estructural", "estadistico": res["lrt"]["chi2"],
          "p_value": res["lrt"]["p_sup"], "nota": f"corte en {res['lrt']['tau']}; PELT={res['pelt']} BCPD={res['bcpd']}"}]
    return f


def cruzar_metadatos(indices_corte, draws, meta, tol_dias=45):
    """
    indices_corte: posiciones (en `draws`) de cortes detectados. meta: DataFrame con columnas fecha y evento (máquina,
    maletín de esferas, cambio de reglamento, mantenimiento...). Devuelve DataFrame: corte, fecha_corte, evento_cercano,
    dias_diferencia (None si no hay evento a menos de tol_dias).
    """
    f = pd.to_datetime(draws["fecha"]).reset_index(drop=True)
    m = meta.copy()
    m["fecha"] = pd.to_datetime(m["fecha"])
    filas = []
    for c in indices_corte:
        fc = f[min(int(c), len(f) - 1)]
        d = (m["fecha"] - fc).abs().dt.days
        j = int(d.idxmin()) if len(m) else None
        ok = j is not None and d[j] <= tol_dias
        filas.append({"corte": int(c), "fecha_corte": str(fc)[:10], "evento_cercano": m.loc[j, "evento"] if ok else None,
                      "dias_diferencia": int(d[j]) if ok else None})
    return pd.DataFrame(filas)
