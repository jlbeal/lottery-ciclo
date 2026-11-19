#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bayes_jerarquico.py - LOTTERY 3.0: modelado bayesiano jerárquico con efectos cruzados, regularizado hacia el uniforme.

Dos rutas con la MISMA pregunta (¿hay desviación persistente del uniforme que sobreviva al encogimiento parcial?):
  * Ruta nativa (siempre disponible, sin dependencias): modelo Beta-Binomial jerárquico con concentración κ desconocida
        x_k | θ_k ~ Binomial(n, θ_k),   θ_k | κ ~ Beta(κ p0, κ (1-p0)),   κ ~ prior log-uniforme en rejilla.
    κ grande = todos los números idénticos al uniforme (partial pooling total). La posterior de κ se muestrea EXACTA por
    rejilla (marginalizando θ) y θ_k | κ, datos es Beta conjugada: las cadenas son i.i.d. exactas, pero se reportan
    R-hat y ESS de todos modos para que el diagnóstico sea el mismo que con NUTS. Niveles cruzados: número, sesión×número
    (κ propio por sesión) y época×número. Incluye PPC (χ² predictiva posterior), WAIC y factor de Bayes cerrado
    Dirichlet-Multinomial vs uniforme (Savage-Dickey no hace falta: la marginal es analítica).
  * Ruta PyMC + ArviZ (opcional): `ajustar_pymc` construye el mismo modelo con efectos número, sesión, época e interacción
    y devuelve NUTS (R-hat, ESS), PPC y PSIS-LOO. Solo corre si pymc/arviz están instalados; aquí no se pudo ejecutar
    (se prueba solo la importación perezosa y el aviso).
No se afirma sesgo con un BF: BF<1 favorece el uniforme; BF>>1 con p0 bien calibrada es evidencia de desviación bajo
estas pruebas y periodos.
"""
import os
import importlib
import math

import numpy as np
from scipy import special, stats

import games_spec as gs

_RHO = np.logspace(0, 6, 241)          # rejilla de κ (concentración): 1 .. 1e6


def _logbetabin(x, n, a, b):
    """log pmf Beta-Binomial(x | n, a, b), vectorizada."""
    return (special.gammaln(n + 1) - special.gammaln(x + 1) - special.gammaln(n - x + 1)
            + special.betaln(x + a, n - x + b) - special.betaln(a, b))


def posterior_kappa(x, n, p0, rho=_RHO):
    """Posterior de κ en la rejilla (prior ∝ 1/κ, log-uniforme). Devuelve (rho, prob)."""
    x = np.asarray(x, float)
    ll = np.array([_logbetabin(x, n, k * p0, k * (1 - p0)).sum() for k in rho])
    lp = ll - ll.max()
    w = np.exp(lp)
    return rho, w / w.sum()


def _rhat(ch):
    """Gelman-Rubin split-R-hat para cadenas (M, T)."""
    ch = np.asarray(ch, float)
    M, T = ch.shape
    if T < 4:
        return float("nan")
    h = T // 2
    ch = np.vstack([ch[:, :h], ch[:, h:2 * h]])
    m, n = ch.shape
    W = ch.var(1, ddof=1).mean()
    Bv = n * ch.mean(1).var(ddof=1)
    if W <= 0:
        return 1.0
    return float(math.sqrt(((n - 1) / n * W + Bv / n) / W))


def _ess(ch):
    """ESS por autocorrelación (Geyer truncado) para cadenas (M, T)."""
    ch = np.asarray(ch, float)
    M, T = ch.shape
    x = ch - ch.mean(1, keepdims=True)
    v = (x * x).mean()
    if v <= 0:
        return float(M * T)
    rho_sum = 0.0
    for lag in range(1, min(T - 1, 200)):
        r = (x[:, :-lag] * x[:, lag:]).mean() / v
        if r < 0.05:
            break
        rho_sum += r
    return float(M * T / (1 + 2 * rho_sum))


def ajuste_nativo(x, n, p0, M=4, T=1000, seed=0):
    """
    Ajuste Beta-Binomial jerárquico para conteos x_k (K,) en n ensayos por número. Devuelve dict con draws de θ (M,T,K) y
    κ (M,T), diagnósticos (R-hat, ESS de κ y del θ más extremo), PPC (p predictivo posterior de χ²), WAIC y el factor de
    Bayes (cerrado, Dirichlet-multinomial) del modelo jerárquico contra el uniforme.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    K = len(x)
    rho, pr = posterior_kappa(x, n, p0)
    kap = rng.choice(rho, size=(M, T), p=pr)
    a = kap[..., None] * p0 + x
    b = kap[..., None] * (1 - p0) + n - x
    th = rng.beta(a, b)                                           # (M,T,K)
    # PPC: χ² de conteos replicados vs χ² de los observados, ambos respecto a p0
    xrep = rng.binomial(n, th)
    esp, var = n * p0, n * p0 * (1 - p0)
    chi_rep = ((xrep - esp) ** 2 / var).sum(-1)
    chi_obs = float(((x - esp) ** 2 / var).sum())
    p_ppc = float((chi_rep >= chi_obs).mean())
    # WAIC (lppd - p_waic) con log-verosimilitud puntual por número
    ll = stats.binom.logpmf(x, n, th.reshape(-1, K))              # (M*T, K)
    lppd = special.logsumexp(ll, axis=0) - math.log(ll.shape[0])
    p_waic = ll.var(axis=0, ddof=1)
    waic = float(-2 * (lppd - p_waic).sum())
    ll0 = stats.binom.logpmf(x, n, p0)
    waic_unif = float(-2 * ll0.sum())
    # Factor de Bayes cerrado: Dirichlet-Multinomial(α=1) vs multinomial uniforme (sobre los K conteos)
    BF10 = bayes_factor_dirmult(x, p0=None)
    k_med = float(np.median(kap))
    k_post_unif = float(np.sum(pr[rho >= 1e4]))                   # masa posterior de "prácticamente uniforme"
    kk = kap.reshape(M, T)
    return {"theta": th, "kappa": kap, "rhat_kappa": _rhat(np.log(kk)), "ess_kappa": _ess(np.log(kk)),
            "rhat_theta_max": _rhat(th[:, :, int(np.argmax(np.abs(x - esp)))]),
            "ess_theta_max": _ess(th[:, :, int(np.argmax(np.abs(x - esp)))]),
            "p_ppc_chi2": p_ppc, "waic": waic, "waic_uniforme": waic_unif, "BF10_dirmult": BF10,
            "kappa_mediana": k_med, "masa_posterior_casi_uniforme": k_post_unif,
            "theta_media": th.mean((0, 1)), "theta_ic95": np.quantile(th.reshape(-1, K), [0.025, 0.975], axis=0)}


def bayes_factor_dirmult(x, p0=None, alpha=1.0):
    """BF10 = p(x | Dirichlet(α) multinomial) / p(x | uniforme). >1 favorece desviación; <1 favorece uniforme."""
    x = np.asarray(x, float)
    K = len(x)
    n = x.sum()
    A = alpha * K
    lm1 = (special.gammaln(A) - special.gammaln(n + A) + special.gammaln(x + alpha).sum() - K * special.gammaln(alpha))
    lm0 = -n * math.log(K)
    return float(math.exp(min(lm1 - lm0, 700))) if lm1 - lm0 < 700 else float("inf")


def log10_bayes_factor_dirmult(x, alpha=1.0):
    x = np.asarray(x, float)
    K = len(x)
    n = x.sum()
    A = alpha * K
    lm1 = (special.gammaln(A) - special.gammaln(n + A) + special.gammaln(x + alpha).sum() - K * special.gammaln(alpha))
    return float((lm1 + n * math.log(K)) / math.log(10))


def _conteos(draws, sp):
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    return Y, sp


def correr_bayes_jerarquico(draws, sp, M=4, T=800, seed=0, n_epocas=3):
    """
    Efectos cruzados sobre el juego: (1) número, (2) sesión×número con κ por sesión, (3) época×número (la historia dividida
    en `n_epocas` tramos cronológicos). Para cada nivel: κ mediana, masa posterior 'casi uniforme', log10 BF, PPC, R-hat/ESS
    y el número más desviado con su IC95 posterior. Devuelve dict de DataFrames.
    """
    import pandas as pd
    Y, sp = _conteos(draws, sp)
    N, K = Y.shape
    p0 = sp.p0
    S = gs.sesion_codes(draws, sp)
    filas, detalles = [], {}

    def nivel(nombre, Yg):
        n = len(Yg)
        if n < 30:
            return
        x = Yg.sum(0)
        r = ajuste_nativo(x, n, p0, M=M, T=T, seed=seed)
        j = int(np.argmax(np.abs(r["theta_media"] - p0)))
        filas.append({"nivel": nombre, "n_sorteos": n, "kappa_mediana": r["kappa_mediana"],
                      "masa_casi_uniforme": r["masa_posterior_casi_uniforme"],
                      "log10_BF10": log10_bayes_factor_dirmult(x), "p_PPC": r["p_ppc_chi2"],
                      "WAIC": r["waic"], "WAIC_uniforme": r["waic_uniforme"], "Rhat_kappa": r["rhat_kappa"],
                      "ESS_kappa": r["ess_kappa"], "salida_mas_desviada": j,
                      "theta_media": float(r["theta_media"][j]), "IC95_lo": float(r["theta_ic95"][0, j]),
                      "IC95_hi": float(r["theta_ic95"][1, j]), "p0": p0})
        detalles[nombre] = r
    nivel("número", Y)
    ns = int(S.max()) + 1
    for s in range(ns):
        if (S == s).sum() >= 30 and ns > 1:
            nivel(f"sesión {sp.sesiones[s] if s < len(sp.sesiones) else s}×número", Y[S == s])
    for e, idx in enumerate(np.array_split(np.arange(N), n_epocas)):
        nivel(f"época {e + 1}/{n_epocas}×número", Y[idx])
    tabla = pd.DataFrame(filas)
    texto = ("BF10<1 (log10_BF10<0) favorece el uniforme; κ grande (masa 'casi uniforme' alta) indica encogimiento total "
             "hacia el uniforme. Un BF>1 solo es evidencia de desviación bajo estas pruebas y periodos, no predicción.")
    return {"tabla": tabla, "detalle": detalles, "texto": texto}


# ----------------------------------------------------------------------------------------------
# Ruta PyMC + ArviZ (opcional, carga perezosa)
# ----------------------------------------------------------------------------------------------
def disponible_pymc():
    try:
        importlib.import_module("pymc")
        importlib.import_module("arviz")
        return True
    except Exception:
        return False


def ajustar_pymc(draws, sp, draws_mcmc=1000, tune=1000, chains=4, seed=0):
    """
    Modelo logit-normal jerárquico con efectos número (a_k), sesión (b_s), época (c_e) e interacción número×sesión (g_ks)
    centrados en logit(p0), con sd half-normal pequeñas (regularización hacia el uniforme). Devuelve dict con trace,
    resumen R-hat/ESS, PPC y PSIS-LOO. Si pymc/arviz no están instalados devuelve {'disponible': False, 'nota': ...}.
    NO verificado en este entorno (sin pymc): úsalo como adaptador y revisa los diagnósticos que imprime.
    """
    if not disponible_pymc():
        return {"disponible": False, "nota": "pymc/arviz no están instalados: pip install pymc arviz. Se usa la ruta nativa."}
    import arviz as az
    import pymc as pm
    Y, sp = _conteos(draws, sp)
    N, K = Y.shape
    S = gs.sesion_codes(draws, sp)
    ns = int(S.max()) + 1
    E = np.minimum((np.arange(N) * 3) // N, 2)
    logit0 = math.log(sp.p0 / (1 - sp.p0))
    with pm.Model():
        s_a, s_b, s_c, s_g = (pm.HalfNormal(n, 0.1) for n in ("s_num", "s_ses", "s_epo", "s_int"))
        a = pm.Normal("a", 0, s_a, shape=K)
        b = pm.Normal("b", 0, s_b, shape=ns)
        c = pm.Normal("c", 0, s_c, shape=3)
        g = pm.Normal("g", 0, s_g, shape=(ns, K))
        eta = logit0 + a[None, :] + b[S][:, None] + c[E][:, None] + g[S]
        pm.Bernoulli("y", logit_p=eta, observed=Y)
        idata = pm.sample(draws_mcmc, tune=tune, chains=chains, random_seed=seed, progressbar=False,
                          cores=(1 if os.environ.get("LOTTERY_EN_PARALELO") else None), idata_kwargs={"log_likelihood": True})
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, progressbar=False)
    resumen = az.summary(idata, var_names=["s_num", "s_ses", "s_epo", "s_int"])
    loo = az.loo(idata, pointwise=False)
    return {"disponible": True, "idata": idata, "resumen": resumen, "loo": loo,
            "max_rhat": float(resumen["r_hat"].max()), "min_ess": float(resumen["ess_bulk"].min())}
