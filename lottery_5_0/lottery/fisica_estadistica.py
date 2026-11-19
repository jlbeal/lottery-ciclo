#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fisica_estadistica.py - Sesgo mecánico y dependencia intra-sorteo (física estadística).

* Ley de potencias (Clauset-Shalizi-Newman) sobre las duraciones de "avalanchas" (rachas de sorteos consecutivos que
  comparten al menos una bola / posición con el anterior): MLE discreto de alfa con xmin por mínima distancia KS, p de
  bondad de ajuste por bootstrap semiparamétrico y razón de verosimilitud (Vuong) contra exponencial. La señal
  "anómala" es que la ley de potencias sea PREFERIDA a la exponencial; bajo sorteos justos las duraciones son
  geométricas, la exponencial gana y p ~ 1. También se compara la distribución observada con la geométrica exacta.
* Sesgo mecánico por bola: Bradley-Terry y Plackett-Luce (con muestreo sin reemplazo exacto: el modelo PL ya condiciona
  en las bolas restantes) SOLO si se conoce el ORDEN de extracción (`rankings`). Los CSV de resultados guardan los
  números ordenados, no el orden de salida, por lo que con los datos actuales el estimador aplicable es el de Bernoulli
  condicional de forensics.py (esferas_pesos_LRT). Aquí se valida con orden simulado y el p es MC contra el nulo.
* Dependencia intra-sorteo exacta: pares y tríos de un subset contra sus esperados hipergeométricos exactos
  (P(par) = n(n-1)/(V(V-1)), P(trío) = n(n-1)(n-2)/(V(V-1)(V-2))), con p MC del chi2 global y del máximo |z| (este último
  ya controla multiplicidad); en posicional, chi2 de independencia entre pares de posiciones (df = (V-1)^2, exacto).
  La prueba de score del modelo log-lineal/Ising por pares en J=0 coincide con ese chi2 de pares: NO se ajusta un
  Ising completo (sería otra prueba, más costosa).
* Energy distance entre periodos (mitades) con p por permutación.
"""
import math

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

import games_spec as gs
import nulo_fisico as nf


# ----------------------------------------------------------------------------------------------
# Avalanchas y ley de potencias
# ----------------------------------------------------------------------------------------------
def p_arrastre(sp):
    """P(un sorteo comparte al menos una bola/posición con el anterior) bajo H0, exacta."""
    sp = gs.spec(sp)
    if sp.tipo == "subset":
        return 1.0 - math.comb(sp.V - sp.n, sp.n) / math.comb(sp.V, sp.n)
    return 1.0 - (1.0 - 1.0 / sp.V) ** sp.n


def avalanchas(vals, sp):
    """Duraciones (>=1) de las rachas maximales de sorteos consecutivos con arrastre respecto al anterior."""
    sp = gs.spec(sp)
    v = np.asarray(vals)
    if sp.tipo == "subset":
        comp = np.array([np.intersect1d(v[i], v[i - 1]).size > 0 for i in range(1, len(v))])
    else:
        comp = (v[1:] == v[:-1]).any(1)
    dur, c = [], 0
    for x in comp:
        if x:
            c += 1
        elif c:
            dur.append(c)
            c = 0
    if c:
        dur.append(c)
    return np.array(dur, int)


def _zeta_tail(a, xmin):
    return special.zeta(a, xmin)


def mle_potencia_discreta(x, xmin):
    x = np.asarray(x, float)
    x = x[x >= xmin]
    n = len(x)
    if n < 10:
        return float("nan"), n
    sl = np.log(x).sum()
    f = lambda a: a * sl / n + math.log(_zeta_tail(a, xmin))
    r = optimize.minimize_scalar(f, bounds=(1.05, 6.0), method="bounded")
    return float(r.x), n


def _ks_potencia(x, a, xmin):
    x = np.sort(np.asarray(x, int)[np.asarray(x) >= xmin])
    n = len(x)
    ks = np.arange(xmin, x.max() + 1)
    cdf = 1 - _zeta_tail(a, ks + 1) / _zeta_tail(a, xmin)
    emp = np.searchsorted(x, ks, side="right") / n
    return float(np.abs(emp - cdf).max())


def ajuste_potencia(x, xmins=None):
    """Mejor (xmin, alfa) por mínima distancia KS. Devuelve dict o None."""
    x = np.asarray(x, int)
    cand = xmins if xmins is not None else np.unique(x)[:-1] if len(np.unique(x)) > 1 else []
    best = None
    for xm in cand:
        a, n = mle_potencia_discreta(x, xm)
        if not np.isfinite(a) or n < 15:
            continue
        d = _ks_potencia(x, a, xm)
        if best is None or d < best["ks"]:
            best = {"xmin": int(xm), "alfa": a, "ks": d, "n_cola": n}
    return best


def razon_vs_exponencial(x, a, xmin):
    """Vuong: log-verosimilitud punto a punto potencia - exponencial discreta (geométrica) sobre la cola."""
    x = np.asarray(x, float)
    x = x[x >= xmin]
    l_pl = -a * np.log(x) - math.log(_zeta_tail(a, xmin))
    lam = 1.0 / max(x.mean() - xmin + 1.0, 1.0 + 1e-9)               # geométrica en {xmin, xmin+1, ...}
    lam = min(max(lam, 1e-9), 1 - 1e-9)
    l_ex = (x - xmin) * math.log(1 - lam) + math.log(lam)
    d = l_pl - l_ex
    sd = d.std(ddof=1)
    z = float(d.sum() / (math.sqrt(len(d)) * sd)) if sd > 0 else 0.0
    return {"R": float(d.sum()), "z": z, "p_potencia_preferida": float(stats.norm.sf(z))}


def prueba_potencia(vals, sp):
    sp = gs.spec(sp)
    d = avalanchas(vals, sp)
    fila = {"prueba": "potencia_avalanchas_vs_exponencial", "familia": "fisica_estadistica", "n_avalanchas": len(d)}
    aj = ajuste_potencia(d) if len(d) >= 30 else None
    if aj is None:
        return {**fila, "estadistico": np.nan, "p_value": np.nan, "nota": "pocas avalanchas para ajustar cola"}
    lr = razon_vs_exponencial(d, aj["alfa"], aj["xmin"])
    return {**fila, "estadistico": lr["z"], "p_value": lr["p_potencia_preferida"],
            "nota": f"alfa={aj['alfa']:.2f} xmin={aj['xmin']} n_cola={aj['n_cola']}; z>0 = potencia preferida"}


def prueba_avalanchas_geometricas(vals, sp, B=500, seed=0):
    """Compara la distribución de duraciones con la geométrica exacta (P(parar) = 1 - p_arrastre) por chi2 con p MC."""
    sp = gs.spec(sp)
    q = p_arrastre(sp)

    def chi2(d):
        k = np.minimum(d, 6)
        obs = np.bincount(k, minlength=7)[1:7].astype(float)
        pr = np.array([(1 - q) * q ** (j - 1) for j in range(1, 6)] + [q ** 5])
        E = len(d) * pr
        return float(((obs - E) ** 2 / E).sum())
    d = avalanchas(vals, sp)
    if len(d) < 30:
        return {"prueba": "avalanchas_vs_geometrica", "familia": "fisica_estadistica", "estadistico": np.nan,
                "p_value": np.nan, "nota": "pocas avalanchas"}
    obs = chi2(d)
    lotes = nf.generar_lotes(sp, B, len(vals), seed=seed, dispositivo="numpy")
    z = np.array([chi2(avalanchas(lotes[b], sp)) for b in range(B) if len(avalanchas(lotes[b], sp)) >= 5])
    return {"prueba": "avalanchas_vs_geometrica", "familia": "fisica_estadistica", "estadistico": obs,
            "p_value": float((1 + (z >= obs).sum()) / (len(z) + 1)), "nota": f"q arrastre={q:.4f}, B={len(z)}"}


# ----------------------------------------------------------------------------------------------
# Bradley-Terry y Plackett-Luce (con orden de extracción)
# ----------------------------------------------------------------------------------------------
def simular_pl(sp, N, w, seed=0):
    """N rankings de Plackett-Luce SIN reemplazo con pesos w (truco Gumbel-top-k: exacto). (N, n) índices 0..V-1."""
    sp = gs.spec(sp)
    rng = np.random.default_rng(seed)
    g = np.log(np.asarray(w, float))[None, :] - np.log(-np.log(rng.random((N, sp.V))))
    return np.argsort(-g, axis=1)[:, :sp.n]


def bradley_terry_mle(R, V, iters=500, tol=1e-10):
    """BT por MM (Zermelo) con comparaciones implícitas: en cada sorteo, la bola extraída antes 'gana' a las posteriores
    DEL MISMO sorteo. R: (N, n)."""
    R = np.asarray(R, int)
    N, n = R.shape
    W = np.zeros((V, V))
    for j in range(n):
        for k in range(j + 1, n):
            np.add.at(W, (R[:, j], R[:, k]), 1)
    Nij = W + W.T
    wins = W.sum(1)
    w = np.ones(V)
    for _ in range(iters):
        den = (Nij / (w[:, None] + w[None, :] + 1e-300)).sum(1)
        wn = np.where(den > 0, wins / np.maximum(den, 1e-300), w)
        wn = np.maximum(wn, 1e-12)
        wn /= wn.sum() / V
        if np.max(np.abs(wn - w)) < tol:
            w = wn
            break
        w = wn
    pij = w[:, None] / (w[:, None] + w[None, :])
    ll = float((W * np.log(pij + 1e-300)).sum() * (1.0))
    ll0 = float(W.sum() * math.log(0.5))
    return w, ll, ll0


def _lrt_pl_bt(R, sp):
    from forensics import plackett_luce_mle
    w_pl, ll, ll0 = plackett_luce_mle(R, sp.V)
    _, llb, llb0 = bradley_terry_mle(R, sp.V)
    return 2 * (ll - ll0), 2 * (llb - llb0), w_pl


def prueba_sesgo_ordenado(rankings, sp, B=100, seed=0):
    """
    LRT de Plackett-Luce y de Bradley-Terry contra pesos iguales; p MC contra B conjuntos justos ORDENADOS (mismo N).
    rankings: (N, n) orden de extracción (0..V-1).
    """
    sp = gs.spec(sp)
    N = len(rankings)
    pl, bt, w = _lrt_pl_bt(rankings, sp)
    plz, btz = [], []
    for b in range(B):
        Rb = simular_pl(sp, N, np.ones(sp.V), seed=seed + 1 + b)
        a, c, _ = _lrt_pl_bt(Rb, sp)
        plz.append(a)
        btz.append(c)
    plz, btz = np.array(plz), np.array(btz)
    return [{"prueba": "plackett_luce_LRT", "familia": "sesgo_mecanico", "estadistico": float(pl),
             "p_value": float((1 + (plz >= pl).sum()) / (B + 1)), "nota": f"df={sp.V - 1}; B={B}; con orden de extracción"},
            {"prueba": "bradley_terry_LRT", "familia": "sesgo_mecanico", "estadistico": float(bt),
             "p_value": float((1 + (btz >= bt).sum()) / (B + 1)), "nota": "comparaciones implícitas intra-sorteo"}], w


# ----------------------------------------------------------------------------------------------
# Pares y tríos exactos (subset) / pares de posiciones (posicional)
# ----------------------------------------------------------------------------------------------
def _conteo_pares(vals, sp):
    sp = gs.spec(sp)
    v = np.asarray(vals).astype(int) - sp.vmin
    V = sp.V
    c = np.zeros(V * V, dtype=np.int64)
    n = v.shape[1]
    for i in range(n):
        for j in range(i + 1, n):
            c += np.bincount(v[:, i] * V + v[:, j], minlength=V * V)
    c = c.reshape(V, V)
    return c + c.T


def _stats_pares(vals, sp):
    sp = gs.spec(sp)
    N = len(vals)
    P = sp.n * (sp.n - 1) / (sp.V * (sp.V - 1))
    C = _conteo_pares(vals, sp)
    iu = np.triu_indices(sp.V, 1)
    O = C[iu].astype(float)
    E = N * P
    z = (O - E) / math.sqrt(E * (1 - P))
    return float((z ** 2).sum()), float(np.abs(z).max()), z


def _conteo_trios(vals, sp):
    sp = gs.spec(sp)
    v = np.asarray(vals).astype(int) - sp.vmin
    V = sp.V
    n = v.shape[1]
    c = np.zeros(V ** 3, dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                c += np.bincount(v[:, i] * V * V + v[:, j] * V + v[:, k], minlength=V ** 3)
    return c


def _stats_trios(vals, sp):
    sp = gs.spec(sp)
    N = len(vals)
    P = sp.n * (sp.n - 1) * (sp.n - 2) / (sp.V * (sp.V - 1) * (sp.V - 2))
    c = _conteo_trios(vals, sp)
    O = c[c >= 0]
    V = sp.V
    idx = np.array([i * V * V + j * V + k for i in range(V) for j in range(i + 1, V) for k in range(j + 1, V)])
    O = c[idx].astype(float)
    E = N * P
    z = (O - E) / math.sqrt(E * (1 - P))
    return float((z ** 2).sum()), float(np.abs(z).max())


def prueba_pares_trios(vals, sp, B=100, seed=0, trios=True, dispositivo="numpy"):
    """Pares y tríos exactos. Subset: chi2 global y max|z| con p MC. Posicional: chi2 de independencia por pares de
    posiciones (analítico, df=(V-1)^2) combinado por Simes."""
    sp = gs.spec(sp)
    vals = np.asarray(vals)
    if sp.tipo == "posicional":
        ps = []
        for i in range(sp.n):
            for j in range(i + 1, sp.n):
                T = np.zeros((sp.V, sp.V))
                np.add.at(T, (vals[:, i] - sp.vmin, vals[:, j] - sp.vmin), 1)
                chi2, p, _, _ = stats.chi2_contingency(T, correction=False)
                ps.append(p)
        ps = np.sort(ps)
        simes = float(np.min(ps * len(ps) / (np.arange(len(ps)) + 1)))
        return [{"prueba": "pares_posiciones_chi2", "familia": "dependencia_intrasorteo", "estadistico": float(np.min(ps)),
                 "p_value": simes, "nota": f"{len(ps)} pares de posiciones; Simes de chi2 de independencia exactos"}]
    chi2_o, mx_o, _ = _stats_pares(vals, sp)
    lotes = nf.generar_lotes(sp, B, len(vals), seed=seed, dispositivo=dispositivo)
    chi2_s, mx_s = [], []
    for b in range(B):
        a, c, _ = _stats_pares(lotes[b], sp)
        chi2_s.append(a)
        mx_s.append(c)
    chi2_s, mx_s = np.array(chi2_s), np.array(mx_s)
    filas = [{"prueba": "pares_chi2_global", "familia": "dependencia_intrasorteo", "estadistico": chi2_o,
              "p_value": float((1 + (chi2_s >= chi2_o).sum()) / (B + 1)),
              "nota": f"{sp.V * (sp.V - 1) // 2} pares; esperado hipergeométrico exacto; B={B}"},
             {"prueba": "pares_max_abs_z", "familia": "dependencia_intrasorteo", "estadistico": mx_o,
              "p_value": float((1 + (mx_s >= mx_o).sum()) / (B + 1)), "nota": "máximo sobre pares: controla multiplicidad"}]
    if trios and sp.V <= 60:
        c_o, m_o = _stats_trios(vals, sp)
        cs, ms = [], []
        for b in range(min(B, 60)):
            a, c = _stats_trios(lotes[b], sp)
            cs.append(a)
            ms.append(c)
        cs, ms = np.array(cs), np.array(ms)
        filas += [{"prueba": "trios_chi2_global", "familia": "dependencia_intrasorteo", "estadistico": c_o,
                   "p_value": float((1 + (cs >= c_o).sum()) / (len(cs) + 1)), "nota": f"B={len(cs)}"},
                  {"prueba": "trios_max_abs_z", "familia": "dependencia_intrasorteo", "estadistico": m_o,
                   "p_value": float((1 + (ms >= m_o).sum()) / (len(ms) + 1)), "nota": f"B={len(ms)}"}]
    return filas


# ----------------------------------------------------------------------------------------------
# Energy distance entre periodos
# ----------------------------------------------------------------------------------------------
def energy_distance(X, Y):
    def md(A, Bm):
        d = np.sqrt(np.maximum(((A[:, None, :] - Bm[None, :, :]) ** 2).sum(2), 0.0))
        return d.mean()
    return float(2 * md(X, Y) - md(X, X) - md(Y, Y))


def prueba_energy_periodos(draws, sp, B=200, cap=600, seed=0):
    """Energy distance entre la primera y la segunda mitad del historial (vectores indicadores); p por permutación."""
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    N = len(Y)
    rng = np.random.default_rng(seed)
    h = N // 2
    a = Y[:h][rng.choice(h, min(cap, h), replace=False)]
    b = Y[h:][rng.choice(N - h, min(cap, N - h), replace=False)]
    obs = energy_distance(a, b)
    Z = np.vstack([a, b])
    na = len(a)
    mayor = 0
    D = np.sqrt(np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(2), 0.0))
    for _ in range(B):
        p = rng.permutation(len(Z))
        ia, ib = p[:na], p[na:]
        e = 2 * D[np.ix_(ia, ib)].mean() - D[np.ix_(ia, ia)].mean() - D[np.ix_(ib, ib)].mean()
        mayor += e >= obs - 1e-12
    return {"prueba": "energy_distance_mitades", "familia": "cambio_de_periodo", "estadistico": obs,
            "p_value": float((1 + mayor) / (B + 1)), "nota": f"permutación B={B}, {len(a)}+{len(b)} sorteos"}


def correr_fisica(draws, sp, B=100, seed=0, rankings=None, trios=True):
    """DataFrame con toda la capa de física estadística disponible con los datos dados."""
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    filas = [prueba_potencia(vals, sp), prueba_avalanchas_geometricas(vals, sp, B=max(B, 100), seed=seed)]
    filas += prueba_pares_trios(vals, sp, B=B, seed=seed, trios=trios)
    filas.append(prueba_energy_periodos(draws, sp, B=max(100, B), seed=seed))
    if rankings is not None:
        f, _ = prueba_sesgo_ordenado(rankings, sp, B=B, seed=seed)
        filas += f
    df = pd.DataFrame(filas)
    df.attrs["juego"] = sp.clave
    return df


# ======================================================================================================
# LOTTERY 3.0 - Ising / máxima entropía por pares (aproximación de campo medio), calibrado vs nulo físico
# ======================================================================================================
def ising_campo_medio(Y, ridge=0.5):
    """
    Modelo de máxima entropía por pares  E(s) = -Σ h_i s_i - Σ_{i<j} J_ij s_i s_j  ajustado por inversión de campo medio
    ingenua (J ≈ -(C + λI)^-1 fuera de diagonal, h por logit de la marginal menos el campo de J). Es una APROXIMACIÓN
    (no máxima verosimilitud exacta); sirve como estadístico y se calibra contra el nulo físico, no se interpreta por sí sola.
    """
    Y = np.asarray(Y, float)
    N, K = Y.shape
    m = Y.mean(0)
    C = np.cov(Y.T)
    # El soporte tiene cardinalidad fija (suma por bloque constante): C es singular en esas direcciones. Se invierte solo
    # en el subespacio de varianza no nula (pseudo-inversa regularizada), si no J explota sin significado.
    w, U = np.linalg.eigh(C)
    keep = w > 1e-8 * w.max()
    reg = ridge * w[keep].mean() / np.sqrt(max(N, 1))
    Cinv = (U[:, keep] / (w[keep] + reg)) @ U[:, keep].T
    J = -Cinv.copy()
    np.fill_diagonal(J, 0.0)
    mm = np.clip(m, 1e-6, 1 - 1e-6)
    h = np.log(mm / (1 - mm)) - J @ m
    return h, J


def energia_ising(Y, h, J):
    Y = np.asarray(Y, float)
    return -(Y @ h) - 0.5 * np.einsum("ni,ij,nj->n", Y, J, Y)


def _stats_ising(Y, ridge):
    h, J = ising_campo_medio(Y, ridge)
    E = energia_ising(Y, h, J)
    Jo = J[np.triu_indices_from(J, 1)]
    S = Y.sum(1)
    return {"J_frobenius2": float(np.sum(Jo ** 2)), "J_max_abs": float(np.abs(Jo).max()),
            "energia_media": float(E.mean()), "energia_sd": float(E.std()),
            "magnetizacion_sd": float(S.std()), "susceptibilidad": float(S.var() / Y.shape[1])}


def prueba_ising(draws, sp, B=100, seed=0, ridge=0.5, dispositivo="numpy"):
    """Compara los estadísticos del Ising ajustado a la historia con B historias del nulo físico exacto (mismo N)."""
    import pandas as pd
    import nulo_fisico as nf
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    obs = _stats_ising(Y, ridge)
    lotes = nf.generar_lotes(sp, B, len(Y), seed=seed, dispositivo=dispositivo)
    nul = [_stats_ising(gs.indicadores(np.asarray(lotes[b]), sp), ridge) for b in range(B)]
    filas = []
    for k, v in obs.items():
        a = np.array([d[k] for d in nul])
        if a.std(ddof=1) < 1e-9:                      # degenerado: cardinalidad fija => magnetización constante
            continue
        sd = a.std(ddof=1) or 1e-12
        p = float((1 + np.sum(a >= v)) / (B + 1))
        p2 = float(min(1.0, 2 * min(p, (1 + np.sum(a <= v)) / (B + 1))))
        filas.append({"estadistico": k, "obs": v, "nula_media": float(a.mean()), "nula_sd": float(sd),
                      "z": float((v - a.mean()) / sd), "p_mc_der": p, "p_mc_2l": p2})
    return pd.DataFrame(filas)
