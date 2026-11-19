#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
info_teoria.py - Teoría de la información con calibración por permutación / nulo físico (nunca se acepta una señal por
I(X;Y) > 0 o H < H_max crudos: en muestra finita siempre fluctúan).

* Shannon y Rényi (alfa en {0.5, 2, 3}) de la distribución marginal observada (inclusión por bola / dígito por posición)
  frente a su valor TEÓRICO exacto (ln V; en subset la distribución de inclusión normalizada es uniforme bajo H0) y frente
  a la nula simulada (z y p MC bilateral).
* Entropía permutacional de Bandt-Pompe (órdenes 3..6) sobre la serie de sumas estandarizadas del sorteo; z contra el
  bootstrap del nulo físico exacto (mismo N) y p MC. Empates desempatados con ruido determinista.
* Información mutua MI(X_t ; X_{t+k}) para k en {1,2,3,5,10,20,50} sobre series discretizadas por cuantiles (suma y
  dispersión del sorteo); p = (1 + #{I_perm >= I_obs}) / (B + 1) permutando el orden temporal (nula: sorteos i.i.d.).
* Transferencia de entropía TE_{X->Y}(k) = I(Y_{t+1} ; X_{t+1-k} | Y_t), k en {1,2,3,5}: dentro del juego entre las dos
  series y, si se dan varios juegos que comparten concurso (p.ej. Melate -> Revancha), entre juegos. p por permutación
  de la fuente.
Las series se discretizan en `q` cuantiles (por rango); q=4 por defecto (con N de miles y q^3 celdas en TE queda >=
decenas de observaciones por celda). Con N pequeño sube el sesgo del estimador plug-in, pero la permutación lo hereda.
"""
import math

import numpy as np
import pandas as pd

import games_spec as gs
import nulo_fisico as nf


# ----------------------------------------------------------------------------------------------
# Series y discretización
# ----------------------------------------------------------------------------------------------
def series_sorteo(vals, sp):
    """dict nombre -> serie (N,) de estadísticos por sorteo: suma y dispersión (desv. típica de los valores)."""
    v = np.asarray(vals, float)
    return {"suma": v.sum(1), "dispersion": v.std(1)}


def discretizar(x, q=4, seed=0):
    """Códigos 0..q-1 por cuantiles de rango; empates desempatados con ruido determinista."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    r = np.argsort(np.argsort(x + rng.random(len(x)) * 1e-9 * (np.ptp(x) + 1)))
    return np.minimum((r * q) // len(x), q - 1).astype(np.int64)


# ----------------------------------------------------------------------------------------------
# Entropías de la marginal
# ----------------------------------------------------------------------------------------------
def frecuencias_marginales(vals, sp):
    sp = gs.spec(sp)
    Y = gs.indicadores(vals, sp)
    if sp.tipo == "subset":
        c = Y.sum(0)
        return c / c.sum()
    c = Y.sum(0).reshape(sp.n, sp.V)
    return c / c.sum(1, keepdims=True)                    # una distribución por posición


def entropia_shannon(f):
    f = np.asarray(f, float)
    g = np.where(f > 0, f, 1.0)
    return float(-(np.where(f > 0, f * np.log(g), 0.0)).sum(-1).mean())


def entropia_renyi(f, a):
    f = np.asarray(f, float)
    if abs(a - 1) < 1e-12:
        return entropia_shannon(f)
    return float((np.log((f ** a).sum(-1)) / (1 - a)).mean())


def _p2(z, obs):
    """p bilateral contra la nula simulada z; las colas por debajo de la resolución 1/(B+1) se estiman con GPD
    (nulo_fisico.p_extremo), si no la multiplicidad de la batería haría imposible rechazar con B pequeño."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    qu = 0.8 if len(z) < 500 else 0.9
    pi_ = nf.p_extremo(z, obs, "izquierda", q_umbral=qu, B_gof=100)["p"]
    pd_ = nf.p_extremo(z, obs, "derecha", q_umbral=qu, B_gof=100)["p"]
    return float(min(1.0, 2 * min(pi_, pd_)))


def entropias_marginales(vals, sp, lotes, alphas=(0.5, 2, 3)):
    """Filas: Shannon y Rényi observados vs teórico (ln V) y vs nula simulada."""
    sp = gs.spec(sp)
    f_obs = frecuencias_marginales(vals, sp)
    H0 = math.log(sp.V)
    nulas = [frecuencias_marginales(lotes[b], sp) for b in range(len(lotes))]
    filas = []
    for nombre, fn in [("shannon", entropia_shannon)] + [(f"renyi_{a}", (lambda f, a=a: entropia_renyi(f, a)))
                                                          for a in alphas]:
        obs = fn(f_obs)
        z = np.array([fn(f) for f in nulas])
        filas.append({"prueba": f"entropia_{nombre}", "familia": "entropia_marginal", "estadistico": obs,
                      "teorico": H0, "media_nula": float(z.mean()), "z": float((obs - z.mean()) / z.std(ddof=1)),
                      "p_value": _p2(z, obs), "nota": f"H teórica máxima ln V = {H0:.4f}"})
    return filas


# ----------------------------------------------------------------------------------------------
# Entropía permutacional
# ----------------------------------------------------------------------------------------------
def entropia_permutacional(x, m, tau=1, seed=0):
    """Entropía de Bandt-Pompe normalizada (0..1). nan si N < 5 * m!."""
    x = np.asarray(x, float)
    n = len(x) - (m - 1) * tau
    if n < 5 * math.factorial(m):
        return float("nan")
    rng = np.random.default_rng(seed)
    x = x + rng.random(len(x)) * 1e-9 * (np.ptp(x) + 1)
    X = np.stack([x[j * tau:j * tau + n] for j in range(m)], 1)
    code = np.zeros(n, dtype=np.int64)
    for i in range(m):
        code = code * (m - i) + (X[:, i + 1:] < X[:, [i]]).sum(1)
    c = np.bincount(code, minlength=math.factorial(m)).astype(float)
    p = c[c > 0] / n
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(m)))


def entropia_permutacional_tabla(vals, sp, lotes, ordenes=(3, 4, 5, 6)):
    obs_s = series_sorteo(vals, sp)["suma"]
    filas = []
    for m in ordenes:
        obs = entropia_permutacional(obs_s, m)
        if not np.isfinite(obs):
            filas.append({"prueba": f"entropia_permutacional_m{m}", "familia": "entropia_permutacional",
                          "estadistico": np.nan, "z": np.nan, "p_value": np.nan,
                          "nota": f"N insuficiente (< 5*{m}! patrones)"})
            continue
        z = np.array([entropia_permutacional(series_sorteo(lotes[b], sp)["suma"], m, seed=b) for b in range(len(lotes))])
        zz = float((obs - z.mean()) / z.std(ddof=1))
        filas.append({"prueba": f"entropia_permutacional_m{m}", "familia": "entropia_permutacional", "estadistico": obs,
                      "media_nula": float(z.mean()), "z": zz, "p_value": _p2(z, obs),
                      "nota": f"|Z|>1.96 = {abs(zz) > 1.96}"})
    return filas


# ----------------------------------------------------------------------------------------------
# Información mutua y transferencia de entropía con permutación
# ----------------------------------------------------------------------------------------------
def _mi_de_conteos(C, qx, qy):
    """C: (..., qx*qy) conteos -> MI plug-in (nats) para cada fila."""
    C = C.reshape(-1, qx, qy).astype(float)
    P = C / C.sum((1, 2), keepdims=True)
    px, py = P.sum(2, keepdims=True), P.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(P > 0, P * np.log(P / (px * py)), 0.0)
    return t.sum((1, 2))


def informacion_mutua(x, k, q=4, B=2000, seed=0, chunk=500):
    """MI(X_t; X_{t+k}) y p por permutación temporal."""
    x = np.asarray(x, np.int64)
    n = len(x) - k
    if n < 10 * q * q:
        return float("nan"), float("nan")
    obs = float(_mi_de_conteos(np.bincount(x[:-k] * q + x[k:], minlength=q * q), q, q)[0])
    rng = np.random.default_rng(seed)
    mayor, hechos = 0, 0
    while hechos < B:
        c = min(chunk, B - hechos)
        P = rng.permuted(np.tile(x, (c, 1)), axis=1)
        cod = (P[:, :-k] * q + P[:, k:]) + (np.arange(c)[:, None] * q * q)
        cnt = np.bincount(cod.ravel(), minlength=c * q * q).reshape(c, q * q)
        mayor += int((_mi_de_conteos(cnt, q, q) >= obs - 1e-15).sum())
        hechos += c
    return obs, float((1 + mayor) / (B + 1))


def _cmi(cnt, q):
    """I(Y1; X | Y0) con conteos (c, q^3) indexados [y1, x, y0]."""
    C = cnt.reshape(-1, q, q, q).astype(float)
    P = C / C.sum((1, 2, 3), keepdims=True)
    p_y0 = P.sum((1, 2), keepdims=True)            # (c,1,1,q)
    p_xy0 = P.sum(1, keepdims=True)                # (c,1,q,q)
    p_y1y0 = P.sum(2, keepdims=True)               # (c,q,1,q)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(P > 0, P * np.log(P * p_y0 / (p_xy0 * p_y1y0)), 0.0)
    return t.sum((1, 2, 3))


def transferencia_entropia(x, y, k, q=4, B=2000, seed=0, chunk=300):
    """TE_{X->Y}(k) = I(Y_{t+1}; X_{t+1-k} | Y_t); p por permutación de la fuente X."""
    x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
    n = len(y) - 1
    lo = k - 1
    if n - lo < 10 * q ** 3:
        return float("nan"), float("nan")
    y1 = y[1 + lo:]
    y0 = y[lo:-1]
    xs = x[:len(y1)]                               # X_{t+1-k}: alineado con y1 (desfase k)
    base = (y1 * q * q + xs * q + y0)
    obs = float(_cmi(np.bincount(base, minlength=q ** 3), q)[0])
    rng = np.random.default_rng(seed)
    mayor, hechos = 0, 0
    while hechos < B:
        c = min(chunk, B - hechos)
        Xp = rng.permuted(np.tile(xs, (c, 1)), axis=1)
        cod = (y1 * q * q)[None, :] + Xp * q + y0[None, :] + (np.arange(c)[:, None] * q ** 3)
        cnt = np.bincount(cod.ravel(), minlength=c * q ** 3).reshape(c, q ** 3)
        mayor += int((_cmi(cnt, q) >= obs - 1e-15).sum())
        hechos += c
    return obs, float((1 + mayor) / (B + 1))


def tabla_dependencia(vals, sp, lags_mi=(1, 2, 3, 5, 10, 20, 50), lags_te=(1, 2, 3, 5), q=4, B=2000, seed=0):
    sp = gs.spec(sp)
    ser = {k: discretizar(v, q, seed) for k, v in series_sorteo(vals, sp).items()}
    filas = []
    for nom, x in ser.items():
        for k in lags_mi:
            mi, p = informacion_mutua(x, k, q, B, seed + k)
            filas.append({"prueba": f"MI_{nom}_k{k}", "familia": "informacion_mutua", "estadistico": mi,
                          "p_value": p, "nota": "perm. temporal" + ("" if np.isfinite(p) else " | N insuficiente")})
    nombres = list(ser)
    for a in nombres:
        for b_ in nombres:
            if a == b_:
                continue
            for k in lags_te:
                te, p = transferencia_entropia(ser[a], ser[b_], k, q, B, seed + 100 + k)
                filas.append({"prueba": f"TE_{a}->{b_}_k{k}", "familia": "transferencia_entropia", "estadistico": te,
                              "p_value": p, "nota": "perm. de la fuente" + ("" if np.isfinite(p) else " | N insuficiente")})
    return filas


def te_entre_juegos(draws_por_juego, origen, destino, lags=(1, 2, 3, 5), q=4, B=2000, seed=0):
    """TE de la suma del sorteo de `origen` hacia la de `destino` alineados por concurso (juegos que comparten calendario)."""
    a, b = draws_por_juego[origen], draws_por_juego[destino]
    comunes = np.intersect1d(a["concurso"].to_numpy(), b["concurso"].to_numpy())
    if len(comunes) < 10 * q ** 3:           # juegos con numeración de concursos distinta (p. ej. Melate vs Tris): no hay calendario común
        return []
    a = a.set_index("concurso").loc[comunes]
    b = b.set_index("concurso").loc[comunes]
    xa = discretizar(series_sorteo(gs.valores(a.reset_index(), origen), origen)["suma"], q, seed)
    xb = discretizar(series_sorteo(gs.valores(b.reset_index(), destino), destino)["suma"], q, seed)
    filas = []
    for k in lags:
        te, p = transferencia_entropia(xa, xb, k, q, B, seed + k)
        filas.append({"prueba": f"TE_{origen}->{destino}_k{k}", "familia": "transferencia_entre_juegos",
                      "estadistico": te, "p_value": p, "nota": f"{len(comunes)} concursos comunes"})
    return filas


def correr_info(draws, sp, B_nula=300, B_perm=2000, seed=0, q=4, lags_mi=(1, 2, 3, 5, 10, 20, 50),
                lags_te=(1, 2, 3, 5), renyi=(0.5, 2, 3), ordenes_pe=(3, 4, 5, 6), dispositivo="numpy"):
    """DataFrame de toda la capa de información: prueba, familia, estadistico, z, p_value, nota."""
    sp = gs.spec(sp)
    vals = gs.valores(draws, sp)
    lotes = nf.generar_lotes(sp, int(B_nula), len(vals), seed=seed, dispositivo=dispositivo)
    filas = entropias_marginales(vals, sp, lotes, renyi)
    filas += entropia_permutacional_tabla(vals, sp, lotes, ordenes_pe)
    filas += tabla_dependencia(vals, sp, lags_mi, lags_te, q, B_perm, seed)
    df = pd.DataFrame(filas)
    df.attrs["juego"] = sp.clave
    return df
