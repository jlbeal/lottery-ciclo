#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evt_avanzado.py - LOTTERY 3.0: Teoría de Valores Extremos avanzada.

Complementa nulo_fisico.ajuste_gpd/p_extremo (que solo ajustan una GPD a un umbral fijo) con:
  * Índice de valor extremo ξ: estimadores de Hill y de GPD por máxima verosimilitud.
  * Selección ADAPTATIVA de umbral POT: mean residual life (MRL) y estabilidad de parámetros (ξ y σ* = σ - ξu) a lo largo
    de una rejilla de cuantiles, con bondad de ajuste Anderson-Darling por simulación.
  * Declustering por rachas (runs) e ÍNDICE EXTREMAL θ (estimador de intervalos de Ferro-Segers y de rachas).
  * Contraste GEV (máximos por bloque) vs GPD (picos sobre umbral): ξ de cada método y su diferencia con bootstrap.
  * Dependencia en la cola λ_U empírica entre dos series.
Aplicado a series derivadas del sorteo (suma, rango...) y comparado SIEMPRE contra B réplicas del nulo físico exacto.
Con datos justos e i.i.d. se espera θ≈1 (sin agrupamiento de extremos) y ξ≈ el de la nula; la evidencia es la
diferencia respecto a la nula, no el valor absoluto.
"""
import math

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------------------------
# Índice de valor extremo
# ----------------------------------------------------------------------------------------------
def hill(x, k):
    """Estimador de Hill de ξ (>0, colas pesadas) con las k mayores observaciones positivas."""
    x = np.sort(np.asarray(x, float))[::-1]
    k = int(min(k, len(x) - 1))
    if k < 5 or x[k] <= 0:
        return float("nan")
    return float(np.mean(np.log(x[:k]) - np.log(x[k])))


def gpd_mle(exc):
    """(ξ, σ) de la GPD por máxima verosimilitud (loc=0) sobre excesos > 0. NaN si hay pocos datos."""
    e = np.asarray(exc, float)
    e = e[e > 0]
    if len(e) < 15:
        return float("nan"), float("nan")
    try:
        c, _, sc = stats.genpareto.fit(e, floc=0)
        return float(c), float(sc)
    except Exception:
        return float("nan"), float("nan")


def ad_gpd(exc, xi, sigma, B=100, seed=0):
    """Anderson-Darling de ajuste GPD con p por bootstrap paramétrico (reajustando en cada réplica)."""
    e = np.sort(np.asarray(exc, float))
    n = len(e)
    if n < 20 or not np.isfinite(xi):
        return float("nan"), float("nan")

    def A2(v, c, s):
        u = np.clip(stats.genpareto.cdf(np.sort(v), c, scale=s), 1e-12, 1 - 1e-12)
        i = np.arange(1, len(v) + 1)
        return float(-len(v) - np.mean((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1]))))
    obs = A2(e, xi, sigma)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(B):
        r = stats.genpareto.rvs(xi, scale=sigma, size=n, random_state=rng)
        c2, s2 = gpd_mle(r)
        if np.isfinite(c2):
            cnt += A2(r, c2, s2) >= obs
    return obs, float((1 + cnt) / (B + 1))


# ----------------------------------------------------------------------------------------------
# Selección adaptativa de umbral POT
# ----------------------------------------------------------------------------------------------
def mrl(x, umbrales):
    """Mean residual life e(u) = E[X-u | X>u] y su error estándar para cada umbral."""
    x = np.asarray(x, float)
    out = []
    for u in umbrales:
        e = x[x > u] - u
        out.append((float(e.mean()), float(e.std(ddof=1) / math.sqrt(len(e)))) if len(e) > 5 else (float("nan"), float("nan")))
    return np.array(out)


def estabilidad_parametros(x, cuantiles=(0.70, 0.75, 0.80, 0.85, 0.90, 0.95)):
    """Tabla por umbral: u, n_exc, ξ, σ, σ*=σ-ξu, e(u). Bajo una GPD válida σ* y ξ son constantes sobre el umbral correcto."""
    import pandas as pd
    x = np.asarray(x, float)
    filas = []
    for q in cuantiles:
        u = float(np.quantile(x, q))
        e = x[x > u] - u
        xi, sg = gpd_mle(e)
        filas.append({"cuantil": q, "u": u, "n_exc": len(e), "xi": xi, "sigma": sg,
                      "sigma_star": sg - xi * u if np.isfinite(xi) else float("nan"),
                      "mrl": float(e.mean()) if len(e) else float("nan")})
    return pd.DataFrame(filas)


def seleccionar_umbral(x, cuantiles=(0.70, 0.75, 0.80, 0.85, 0.90, 0.95), B_gof=60, seed=0, min_exc=30, p_min=0.10):
    """
    Umbral adaptativo: el MENOR cuantil cuyo ajuste GPD no se rechaza (AD p >= p_min) y cuyo ξ está a menos de 1 error
    estándar aproximado del ξ del cuantil siguiente (estabilidad). Si ninguno cumple, el de mayor p de AD.
    Devuelve dict {cuantil, u, n_exc, xi, sigma, p_ad, tabla, criterio}.
    """
    tab = estabilidad_parametros(x, cuantiles)
    x = np.asarray(x, float)
    cand = []
    for i, r in tab.iterrows():
        if r["n_exc"] < min_exc or not np.isfinite(r["xi"]):
            continue
        e = x[x > r["u"]] - r["u"]
        _, p = ad_gpd(e, r["xi"], r["sigma"], B_gof, seed)
        se = (1 + r["xi"]) / math.sqrt(r["n_exc"])
        sig_sig = tab["xi"].iloc[min(i + 1, len(tab) - 1)]
        estable = (not np.isfinite(sig_sig)) or abs(r["xi"] - sig_sig) <= se
        cand.append((r, p, estable))
    if not cand:
        return {"cuantil": float("nan"), "u": float("nan"), "n_exc": 0, "xi": float("nan"), "sigma": float("nan"),
                "p_ad": float("nan"), "tabla": tab, "criterio": "sin excesos suficientes"}
    ok = [c for c in cand if np.isfinite(c[1]) and c[1] >= p_min and c[2]]
    if ok:
        r, p, _ = ok[0]
        crit = "menor umbral con ajuste AD aceptado y ξ estable"
    else:
        r, p, _ = max(cand, key=lambda c: -1 if not np.isfinite(c[1]) else c[1])
        crit = "ningún umbral cumple; se usa el de mejor ajuste (interpretar con cautela)"
    return {"cuantil": float(r["cuantil"]), "u": float(r["u"]), "n_exc": int(r["n_exc"]), "xi": float(r["xi"]),
            "sigma": float(r["sigma"]), "p_ad": float(p), "tabla": tab, "criterio": crit}


# ----------------------------------------------------------------------------------------------
# Declustering e índice extremal
# ----------------------------------------------------------------------------------------------
def declustering_rachas(x, u, r=3):
    """Método de rachas: dos excedencias separadas por ≥ r no-excedencias pertenecen a clusters distintos. Devuelve
    (máximos de cluster, índices de inicio de cluster)."""
    x = np.asarray(x, float)
    idx = np.where(x > u)[0]
    if not len(idx):
        return np.array([]), np.array([], dtype=int)
    cortes = np.where(np.diff(idx) > r)[0] + 1
    grupos = np.split(idx, cortes)
    return np.array([x[g].max() for g in grupos]), np.array([g[0] for g in grupos])


def indice_extremal(x, u, r=3):
    """θ por rachas (nº de clusters / nº de excedencias) y por intervalos (Ferro-Segers). θ=1 sin agrupamiento."""
    x = np.asarray(x, float)
    idx = np.where(x > u)[0]
    nexc = len(idx)
    if nexc < 5:
        return {"theta_rachas": float("nan"), "theta_intervalos": float("nan"), "n_exc": nexc, "n_clusters": 0}
    mx, _ = declustering_rachas(x, u, r)
    T = np.diff(idx).astype(float)                       # tiempos entre excedencias
    if len(T) == 0:
        th = float("nan")
    elif T.max() <= 2:
        th = min(1.0, 2 * T.sum() ** 2 / (len(T) * (T ** 2).sum()))
    else:
        th = min(1.0, 2 * (T - 1).sum() ** 2 / (len(T) * ((T - 1) * (T - 2)).sum()))
    return {"theta_rachas": float(len(mx) / nexc), "theta_intervalos": float(th), "n_exc": int(nexc),
            "n_clusters": int(len(mx))}


# ----------------------------------------------------------------------------------------------
# GEV vs GPD
# ----------------------------------------------------------------------------------------------
def gev_bloques(x, bloque=50):
    """ξ de la GEV ajustada a máximos por bloques (scipy usa c = -ξ). NaN si hay < 10 bloques."""
    x = np.asarray(x, float)
    nb = len(x) // bloque
    if nb < 10:
        return {"xi": float("nan"), "n_bloques": nb}
    m = x[:nb * bloque].reshape(nb, bloque).max(1)
    try:
        c, loc, sc = stats.genextreme.fit(m)
        return {"xi": float(-c), "loc": float(loc), "scale": float(sc), "n_bloques": nb}
    except Exception:
        return {"xi": float("nan"), "n_bloques": nb}


def gev_vs_gpd(x, bloque=50, cuantil=0.90, B=100, seed=0):
    """ξ_GEV (bloques) vs ξ_GPD (POT) y su diferencia con IC95 por bootstrap de bloques. Discrepancias grandes indican
    que la cola no es estable/agrupada o que hay pocos datos."""
    x = np.asarray(x, float)
    g = gev_bloques(x, bloque)
    u = float(np.quantile(x, cuantil))
    xi_p, sg = gpd_mle(x[x > u] - u)
    rng = np.random.default_rng(seed)
    dif = []
    for _ in range(B):
        nb = max(len(x) // bloque, 1)
        sel = rng.integers(0, nb, nb)
        xb = np.concatenate([x[i * bloque:(i + 1) * bloque] for i in sel])
        gb = gev_bloques(xb, bloque)["xi"]
        ub = float(np.quantile(xb, cuantil))
        pb, _ = gpd_mle(xb[xb > ub] - ub)
        if np.isfinite(gb) and np.isfinite(pb):
            dif.append(gb - pb)
    ic = (float(np.quantile(dif, .025)), float(np.quantile(dif, .975))) if len(dif) > 10 else (float("nan"),) * 2
    return {"xi_GEV": g["xi"], "xi_GPD": xi_p, "diferencia": g["xi"] - xi_p if np.isfinite(g["xi"] + xi_p) else float("nan"),
            "IC95_dif": ic, "u": u, "n_bloques": g["n_bloques"]}


def dependencia_cola(x, y, q=0.95):
    """λ_U = P(Y>q_y | X>q_x) empírico (esperado ≈ 1-q bajo independencia)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sx, sy = x > np.quantile(x, q), y > np.quantile(y, q)
    return float((sx & sy).sum() / max(sx.sum(), 1))


# ----------------------------------------------------------------------------------------------
# Aplicación a un juego con calibración contra el nulo físico
# ----------------------------------------------------------------------------------------------
def _serie(vals, sp):
    """Suma centrada y estandarizada de los valores de cada sorteo (rango 'general' sin tocar el orden temporal)."""
    s = vals.sum(1).astype(float)
    return (s - s.mean()) / (s.std() + 1e-12)


def correr_evt(draws, sp, B=100, seed=0, cuantil=0.90, bloque=50, dispositivo="numpy"):
    """
    EVT sobre la serie de sumas (cola derecha y cola izquierda) comparada con B réplicas del nulo. Devuelve DataFrame con
    estadístico, valor observado, media/sd de la nula, z y p MC bilateral para: ξ_GPD, θ_intervalos, θ_rachas, ξ_GEV.
    """
    import pandas as pd
    import games_spec as gs
    import nulo_fisico as nf
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    N = len(vals)
    lotes = nf.generar_lotes(sp, B, N, seed=seed, dispositivo=dispositivo)

    def medidas(v):
        out = {}
        for lado, sg in (("der", 1.0), ("izq", -1.0)):
            z = sg * _serie(v, sp)
            u = float(np.quantile(z, cuantil))
            xi, _ = gpd_mle(z[z > u] - u)
            ei = indice_extremal(z, u)
            out[f"xi_GPD_{lado}"] = xi
            out[f"theta_int_{lado}"] = ei["theta_intervalos"]
            out[f"theta_rachas_{lado}"] = ei["theta_rachas"]
            out[f"xi_GEV_{lado}"] = gev_bloques(z, bloque)["xi"]
        return out
    obs = medidas(vals)
    nul = [medidas(lotes[b]) for b in range(B)]
    filas = []
    for k, v in obs.items():
        z = np.array([n[k] for n in nul], float)
        z = z[np.isfinite(z)]
        if len(z) < 20 or not np.isfinite(v):
            filas.append({"medida": k, "obs": v, "nula_media": np.nan, "nula_sd": np.nan, "z": np.nan, "p_mc": np.nan})
            continue
        p = float((1 + (np.abs(z - z.mean()) >= abs(v - z.mean())).sum()) / (len(z) + 1))
        filas.append({"medida": k, "obs": v, "nula_media": float(z.mean()), "nula_sd": float(z.std(ddof=1)),
                      "z": float((v - z.mean()) / (z.std(ddof=1) + 1e-12)), "p_mc": p})
    return pd.DataFrame(filas)
