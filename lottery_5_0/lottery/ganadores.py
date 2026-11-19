#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ganadores.py - Lee, consolida y ACTUALIZA los archivos de ganadores (Melate, Revancha, Revanchita, Melate-Retro) y
prueba con coganadores REALES la hipótesis de anti-selección.

Idea (sin supuestos de comportamiento de los jugadores para la prueba principal):
  Si N_t boletos independientes juegan el sorteo t y el sorteo es justo, el número esperado de ganadores de la categoría
  c es  E[W_tc] = S_t · p_c  (S_t = boletos vendidos, p_c = probabilidad exacta de la categoría), porque promediando sobre
  un sorteo uniforme cualquier distribución de boletos produce exactamente p_c. Un operador que eligiera combinaciones
  IMPOPULARES produciría  Σ W_tc < Σ S_t p_c  (menos ganadores de los esperados) en las categorías altas.
  · S_t se estima con las categorías bajas (muchísimos ganadores) de ese mismo sorteo.
  · Prueba A: razón R_c = ΣW / ΣS p con varianza corregida por sobredispersión (popularidad heterogénea).
  · Prueba B: regresión de Poisson (errores robustos por sorteo) de W_tc sobre rasgos de popularidad de los números
    sorteados: CALIBRA con datos reales los pesos que `games_spec.PESOS_POPULARIDAD` solo suponía.
  · Prueba D: ¿los sorteos son menos populares que el azar? (media del puntaje de popularidad contra Monte Carlo),
    fuera de muestra en el periodo previo a los datos de ganadores.
Límites honestos: S_t es un estimador (usa categorías bajas, sensibles a la popularidad de números concretos → sesgo
hacia 0 en B); los pesos estructurales (consecutivos, dispersión, progresión) solo afectan al premio mayor y no son
identificables con estas categorías; las categorías 6-7 de Retro no se modelan (reglas no verificadas).
"""
import json
import os
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

import audit_db
import games_spec as gs

JUEGO_LARGO = {"MELATE": "Melate", "RETRO": "Melate-Retro", "REVANCHA": "Revancha", "REVANCHITA": "Revanchita"}
JUEGOS_GANADORES = ("Melate", "Revancha", "Revanchita", "Melate-Retro")
# lugar -> (naturales acertados, con_adicional | None si el juego no usa adicional en esa categoría).
# Verificado contra los datos: las ventas implícitas S = W/p coinciden entre categorías dentro de ±5% (ver `validar_mapeo`).
CATEGORIAS = {
    "Melate": {1: (6, 0), 2: (5, 1), 3: (5, 0), 4: (4, 1), 5: (4, 0), 6: (3, 1), 7: (3, 0), 8: (2, 1), 9: (2, 0)},
    "Revancha": {1: (6, None), 2: (5, None), 3: (4, None), 4: (3, None), 5: (2, None)},
    "Revanchita": {1: (6, None)},
    "Melate-Retro": {1: (6, None), 2: (5, 1), 3: (5, 0), 4: (4, None), 5: (3, None)},
}
EXPOSICION = {"Melate": (7, 8, 9), "Revancha": (4, 5), "Melate-Retro": (4, 5)}   # categorías bajas -> ventas S_t
OBJETIVO_B = {"Melate": (3, 4, 5, 6), "Revancha": (2, 3), "Melate-Retro": (3, 4)}
FECHA_INICIO_GANADORES = pd.Timestamp("2019-01-01")
CANONICO = "ganadores_canonico.csv"
COLS = ["juego", "concurso", "fecha", "lugar", "ganadores", "premio_individual", "bolsa_prox_millones",
        "naturales_pdf", "fuente"]
RASGOS = ["cumple", "mes", "siete", "mult5", "consec", "disp", "prog"]
RASGO_A_PESO = {"cumple": "cumple", "mes": "mes", "siete": "siete", "mult5": "multiplos", "consec": "consecutivos",
                "disp": "dispersion", "prog": "progresion"}
NIVEL_NUMERO = ("cumple", "mes", "siete", "mult5")     # rasgos por número: identificables con categorías bajas


# ----------------------------------------------------------------------------------------------
# Probabilidades exactas por categoría
# ----------------------------------------------------------------------------------------------
def p_categoria(sp, n, ad):
    """P(un boleto de 6 números acierte n naturales [y adicional si ad is not None]) en un juego de 6 de V."""
    sp = gs.spec(sp)
    V, k = sp.V, sp.n
    h = comb(k, n) * comb(V - k, k - n) / comb(V, k)
    if ad is None:
        return h
    q = (k - n) / (V - k)                    # el adicional sale de los V-k no naturales
    return h * (q if ad else 1.0 - q)


# ----------------------------------------------------------------------------------------------
# Lectura de fuentes (formatos largo y ancho) y consolidación
# ----------------------------------------------------------------------------------------------
def _leer_largo(df, prio):
    d = df.copy()
    d["juego"] = d["juego"].astype(str).str.upper().map(JUEGO_LARGO)
    d = d[d["juego"].notna()]
    out = pd.DataFrame({
        "juego": d["juego"], "concurso": pd.to_numeric(d["sorteo"], errors="coerce"),
        "fecha": pd.to_datetime(d["fecha"], errors="coerce"), "lugar": pd.to_numeric(d["lugar"], errors="coerce"),
        "ganadores": pd.to_numeric(d["ganadores"], errors="coerce"),
        "premio_individual": pd.to_numeric(d.get("premio_individual"), errors="coerce"),
        "bolsa_prox_millones": pd.to_numeric(d.get("bolsa_prox_millones"), errors="coerce"),
        "naturales_pdf": d.get("naturales"), "fuente": prio})
    return out


def _leer_ancho(df, prio, nombre):
    cats = sorted(int(c.split("_")[1]) for c in df.columns if c.startswith("GANADORES_"))
    juego = "Melate-Retro" if (len(cats) == 7 or "retro" in nombre.lower()) else "Melate"
    filas = []
    for k in cats:
        filas.append(pd.DataFrame({
            "juego": juego, "concurso": pd.to_numeric(df["CONCURSO"], errors="coerce"),
            "fecha": pd.to_datetime(df["FECHA"], errors="coerce"), "lugar": k,
            "ganadores": pd.to_numeric(df[f"GANADORES_{k}"], errors="coerce"),
            "premio_individual": pd.to_numeric(df.get(f"PREMIO_{k}"), errors="coerce"),
            "bolsa_prox_millones": np.nan, "naturales_pdf": None, "fuente": prio}))
    return pd.concat(filas, ignore_index=True)


def leer_fuente(ruta):
    """Lee un CSV de ganadores en formato largo (fecha,juego,sorteo,lugar,ganadores,...) o ancho (CONCURSO,GANADORES_k).
    Devuelve DataFrame canónico o None si el archivo no tiene ninguno de los dos formatos."""
    try:
        df = pd.read_csv(ruta)
    except Exception:
        return None
    nombre = os.path.basename(ruta)
    prio = 2 if "corregido" in nombre.lower() else 1
    cols = set(df.columns)
    if {"juego", "sorteo", "lugar", "ganadores"} <= cols:
        return _leer_largo(df, prio)
    if "CONCURSO" in cols and any(c.startswith("GANADORES_") for c in cols):
        return _leer_ancho(df, prio, nombre)
    return None


def buscar_fuentes(carpetas):
    """CSV candidatos (nombre que contenga 'ganadores', salvo el canónico) en las carpetas dadas."""
    vistos, out = set(), []
    for c in carpetas:
        if not c or not os.path.isdir(c):
            continue
        for f in sorted(os.listdir(c)):
            ruta = os.path.abspath(os.path.join(c, f))
            if f.lower().endswith(".csv") and "ganadores" in f.lower() and f != CANONICO and ruta not in vistos:
                vistos.add(ruta)
                out.append(ruta)
    return out


def _cargar_resultados(data_dir):
    out = {}
    for j in JUEGOS_GANADORES:
        try:
            out[j] = gs.cargar_sorteos(j, data_dir)
        except Exception:
            out[j] = None
    return out


def consolidar(frames, resultados):
    """
    Une las fuentes: rescata el concurso faltante por FECHA contra los resultados, descarta filas sin concurso o sin
    conteo, y conserva por (juego, concurso, lugar) el dato de mayor prioridad (rellenando huecos con el resto).
    Devuelve (canónico, informe_calidad).
    """
    if not frames:
        return pd.DataFrame(columns=COLS), {"filas_sin_concurso": 0, "rescatadas_por_fecha": 0, "reasignadas_por_fecha": 0}
    d = pd.concat(frames, ignore_index=True)
    d = d[d["lugar"].notna()]
    sin = d["concurso"].isna()
    resc = 0
    for j, draws in resultados.items():
        if draws is None:
            continue
        m = sin & (d["juego"] == j) & d["fecha"].notna()
        if m.any():
            mapa = dict(zip(draws["fecha"].dt.normalize(), draws["concurso"]))
            nuevo = d.loc[m, "fecha"].dt.normalize().map(mapa)
            d.loc[m, "concurso"] = nuevo
            resc += int(nuevo.notna().sum())
    # concursos presentes en los ganadores pero inexistentes en los resultados (numeración distinta/errónea): se reasignan
    # por FECHA cuando esa fecha existe en los resultados del mismo juego
    reasig = 0
    for j, draws in resultados.items():
        if draws is None:
            continue
        mapa = dict(zip(draws["fecha"].dt.normalize(), draws["concurso"]))
        m = (d["juego"] == j) & d["concurso"].notna() & ~d["concurso"].isin(set(draws["concurso"])) & d["fecha"].notna()
        if m.any():
            nuevo = d.loc[m, "fecha"].dt.normalize().map(mapa)
            ok = nuevo.notna()
            d.loc[nuevo.index[ok], "concurso"] = nuevo[ok]
            reasig += int(ok.sum())
    sin_final = int(d["concurso"].isna().sum())
    huerf = 0
    for j, draws in resultados.items():
        if draws is None:
            continue
        m = (d["juego"] == j) & d["concurso"].notna() & ~d["concurso"].isin(set(draws["concurso"]))
        huerf += int(m.sum())
        d = d[~m]
    d = d[d["concurso"].notna()].copy()
    d["concurso"] = d["concurso"].astype(int)
    d["lugar"] = d["lugar"].astype(int)
    d = d.sort_values(["juego", "concurso", "lugar", "fuente"], ascending=[True, True, True, False])
    # primer no-nulo de cada columna por clave, en orden de prioridad descendente
    g = d.groupby(["juego", "concurso", "lugar"], as_index=False).first()
    g = g[g["ganadores"].notna()]
    g["fuente"] = g["fuente"].astype(int)
    g = g[COLS].sort_values(["juego", "concurso", "lugar"]).reset_index(drop=True)
    return g, {"filas_sin_concurso": sin_final, "rescatadas_por_fecha": resc, "reasignadas_por_fecha": reasig, "filas_descartadas_sin_sorteo": huerf}


def validar_contra_resultados(gan, resultados):
    """Cuenta sorteos de ganadores cuyos números (PDF) difieren de los CSV de resultados y concursos inexistentes."""
    filas = []
    for j, draws in resultados.items():
        g = gan[gan["juego"] == j]
        if draws is None or not len(g):
            continue
        idx = draws.set_index("concurso")
        ns = [f"n{i}" for i in range(1, gs.spec(j).n + 1)]
        ex = g["concurso"].isin(idx.index)
        d1 = g[ex].drop_duplicates("concurso")
        mismatch = 0
        comparados = 0
        for r in d1.itertuples():
            txt = r.naturales_pdf
            if not isinstance(txt, str):
                continue
            try:
                pdf = sorted(int(x) for x in txt.split())
            except ValueError:
                continue
            comparados += 1
            if pdf != sorted(int(v) for v in idx.loc[r.concurso, ns].tolist()):
                mismatch += 1
        filas.append({"juego": j, "concursos_en_ganadores": int(g["concurso"].nunique()),
                      "concursos_inexistentes_en_resultados": int((~ex).groupby(g["concurso"]).first().sum()),
                      "naturales_comparadas": comparados, "naturales_distintas": mismatch})
    return pd.DataFrame(filas)


def faltantes(gan, resultados):
    """Sorteos de resultados (desde 2019) SIN fila de ganadores: lo que falta para actualizar."""
    filas = []
    for j, draws in resultados.items():
        if draws is None:
            continue
        g = gan[gan["juego"] == j]
        d = draws[draws["fecha"] >= FECHA_INICIO_GANADORES]
        tiene = set(g["concurso"].unique())
        falt = d[~d["concurso"].isin(tiene)]
        filas.append({"juego": j, "ultimo_concurso_ganadores": int(g["concurso"].max()) if len(g) else None,
                      "ultimo_concurso_resultados": int(draws["concurso"].max()),
                      "sorteos_sin_ganadores": int(len(falt)),
                      "primer_faltante": int(falt["concurso"].min()) if len(falt) else None,
                      "ultimo_faltante": int(falt["concurso"].max()) if len(falt) else None,
                      "fecha_ultimo_ganadores": str(g["fecha"].max())[:10] if len(g) else None})
    return pd.DataFrame(filas)


def actualizar_ganadores(data_dir="Data", carpetas_extra=(".", ".."), db=None, escribir=True):
    """
    Importa/actualiza: lee todos los CSV de ganadores hallados en `data_dir` y `carpetas_extra`, consolida y escribe
    `<data_dir>/ganadores_canonico.csv` SOLO si cambió (idempotente). Devuelve informe con filas, rangos, calidad y los
    sorteos que faltan (resultados más nuevos que los ganadores). Los datos nuevos de ganadores vienen de los PDF de
    resultados: este módulo los incorpora en cuanto aparezcan en cualquiera de esas carpetas.
    """
    rutas = buscar_fuentes([data_dir, *carpetas_extra])
    frames = [f for f in (leer_fuente(r) for r in rutas) if f is not None]
    resultados = _cargar_resultados(data_dir)
    gan, calidad = consolidar(frames, resultados)
    ruta_can = os.path.join(data_dir, CANONICO)
    antes = pd.read_csv(ruta_can, parse_dates=["fecha"]) if os.path.exists(ruta_can) else None
    cambio = True
    if antes is not None and len(antes) == len(gan):
        a = antes.reset_index(drop=True)
        cambio = not (np.array_equal(a["concurso"].to_numpy(), gan["concurso"].to_numpy())
                      and np.allclose(a["ganadores"].to_numpy(float), gan["ganadores"].to_numpy(float))
                      and np.array_equal(a["lugar"].to_numpy(), gan["lugar"].to_numpy()))
    if escribir and cambio and len(gan):
        os.makedirs(data_dir, exist_ok=True)
        gan.to_csv(ruta_can, index=False)
    estado = "sin_cambios" if not cambio else ("actualizado" if escribir else "vista_previa")
    inf = {"fuentes": [os.path.basename(r) for r in rutas], "filas": int(len(gan)), "estado": estado,
           "ruta": ruta_can, "calidad": calidad, "faltantes": faltantes(gan, resultados),
           "validacion": validar_contra_resultados(gan, resultados), "canonico": gan}
    if db:
        for j in JUEGOS_GANADORES:
            g = gan[gan["juego"] == j]
            antes_j = 0 if antes is None else int((antes["juego"] == j).sum())
            audit_db.log_db_update(f"ganadores:{j}", estado, antes_j, int(len(g)),
                                   int(g["concurso"].max()) if len(g) else 0,
                                   f"fuentes={len(rutas)}; sin_concurso={calidad['filas_sin_concurso']}", db)
    return inf


def cargar_ganadores(data_dir="Data"):
    ruta = os.path.join(data_dir, CANONICO)
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No existe {ruta}: ejecuta actualizar_ganadores() (o `python lottery_master.py --ganadores`)")
    return pd.read_csv(ruta, parse_dates=["fecha"])


# ----------------------------------------------------------------------------------------------
# Rasgos de popularidad de la combinación sorteada (vectorizados; coinciden con games_spec.puntaje_antipopularidad)
# ----------------------------------------------------------------------------------------------
def rasgos_combos(A, sp):
    """A:(M,n) valores sorteados -> DataFrame de rasgos (subset)."""
    sp = gs.spec(sp)
    A = np.sort(np.asarray(A, int), axis=1)
    M, n = A.shape
    f = {}
    f["cumple"] = (A <= 31).mean(1) if sp.V > 31 else np.zeros(M)
    f["mes"] = (A <= 12).mean(1) if sp.V > 12 else np.zeros(M)
    f["siete"] = (A == 7).any(1).astype(float)
    f["mult5"] = (A % 5 == 0).mean(1)
    run = np.ones(M)
    best = np.ones(M)
    for j in range(n - 1):
        run = np.where(A[:, j + 1] == A[:, j] + 1, run + 1, 1)
        best = np.maximum(best, run)
    f["consec"] = (best - 1) / max(1, n - 1)
    f["disp"] = 1.0 - (A[:, -1] - A[:, 0]) / (sp.V - 1)
    d = np.diff(A, axis=1)
    f["prog"] = ((d != 0).all(1) & (d == d[:, :1]).all(1)).astype(float)
    return pd.DataFrame(f)


def puntaje_vectorizado(F, pesos=None):
    """Puntaje de popularidad con los pesos dados (por defecto los supuestos de games_spec)."""
    P = pesos or gs.PESOS_POPULARIDAD
    return sum(P[RASGO_A_PESO[k]] * F[k].to_numpy() for k in RASGOS)


# ----------------------------------------------------------------------------------------------
# GLM de Poisson con offset y errores robustos por sorteo
# ----------------------------------------------------------------------------------------------
def glm_poisson(X, y, offset, grupos, maxit=60, ridge=1e-8):
    X, y, offset = np.asarray(X, float), np.asarray(y, float), np.asarray(offset, float)
    b = np.zeros(X.shape[1])
    b[0] = 0.0
    for _ in range(maxit):
        eta = np.clip(X @ b + offset, -30, 30)
        mu = np.exp(eta)
        z = eta - offset + (y - mu) / np.maximum(mu, 1e-12)
        XtW = X.T * mu
        nb = np.linalg.solve(XtW @ X + ridge * np.eye(X.shape[1]), XtW @ z)
        if np.max(np.abs(nb - b)) < 1e-9:
            b = nb
            break
        b = nb
    mu = np.exp(np.clip(X @ b + offset, -30, 30))
    bread = np.linalg.inv((X.T * mu) @ X + ridge * np.eye(X.shape[1]))
    s = X * (y - mu)[:, None]
    g = pd.factorize(np.asarray(grupos))[0]
    G = g.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, g, s)
    meat = S.T @ S
    cov = bread @ meat @ bread * (G / max(G - 1, 1))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return b, se, mu


# ----------------------------------------------------------------------------------------------
# Matriz sorteo x categoría y ventas estimadas
# ----------------------------------------------------------------------------------------------
def matriz_ganadores(gan, juego):
    g = gan[gan["juego"] == juego]
    return g.pivot_table(index="concurso", columns="lugar", values="ganadores", aggfunc="first")


def estimar_ventas(W, juego):
    """S_t = Σ_{c en exposición} W_tc / Σ p_c (boletos-equivalentes por sorteo); NaN si falta alguna categoría."""
    sp = gs.spec(juego)
    cats = EXPOSICION[juego]
    if any(c not in W.columns for c in cats):
        return pd.Series(np.nan, index=W.index)
    p = sum(p_categoria(sp, *CATEGORIAS[juego][c]) for c in cats)
    ok = W[list(cats)].notna().all(axis=1)
    S = W[list(cats)].sum(axis=1) / p
    return S.where(ok)


def validar_mapeo(gan, juego):
    """Ventas implícitas por categoría (W/p promedio): deben coincidir entre categorías (±10%) si el mapeo es correcto."""
    sp = gs.spec(juego)
    W = matriz_ganadores(gan, juego)
    filas = []
    for c, (n, ad) in CATEGORIAS[juego].items():
        if c in W.columns:
            filas.append({"juego": juego, "lugar": c, "naturales": n, "adicional": ad,
                          "p_categoria": p_categoria(sp, n, ad), "ventas_implicitas": float(W[c].mean() / p_categoria(sp, n, ad))})
    df = pd.DataFrame(filas)
    if len(df):
        med = df["ventas_implicitas"].median()
        df["desv_vs_mediana_pct"] = 100 * (df["ventas_implicitas"] / med - 1)
    return df


# ----------------------------------------------------------------------------------------------
# Prueba A: razón de ganadores observados / esperados
# ----------------------------------------------------------------------------------------------
def prueba_razon(gan, juego):
    sp = gs.spec(juego)
    if juego not in EXPOSICION:
        return pd.DataFrame()
    W = matriz_ganadores(gan, juego)
    S = estimar_ventas(W, juego)
    filas = []
    objetivos = [c for c in CATEGORIAS[juego] if c not in EXPOSICION[juego] and c in W.columns]
    for c in objetivos:
        p = p_categoria(sp, *CATEGORIAS[juego][c])
        m = W[c].notna() & S.notna()
        w, E = W.loc[m, c].to_numpy(float), (S[m] * p).to_numpy(float)
        obs, exp = w.sum(), E.sum()
        if exp <= 0 or m.sum() < 5:
            continue
        phi = max(1.0, float(np.sum((w - E) ** 2 / np.maximum(E, 1e-9)) / max(len(w) - 1, 1)))
        z = (obs - exp) / np.sqrt(phi * exp)
        if obs < 30:                                         # Garwood exacto (sin sobredispersión: pocos eventos)
            lo = stats.chi2.ppf(0.025, 2 * obs) / 2 / exp if obs > 0 else 0.0
            hi = stats.chi2.ppf(0.975, 2 * (obs + 1)) / 2 / exp
            pval = float(min(1.0, 2 * min(stats.poisson.cdf(obs, exp), stats.poisson.sf(obs - 1, exp))))
        else:
            se = np.sqrt(phi * obs) / exp
            lo, hi = obs / exp - 1.96 * se, obs / exp + 1.96 * se
            pval = float(2 * stats.norm.sf(abs(z)))
        filas.append({"juego": juego, "lugar": c, "naturales": CATEGORIAS[juego][c][0], "adicional":
                      CATEGORIAS[juego][c][1], "sorteos": int(m.sum()), "observado": float(obs), "esperado": float(exp),
                      "razon_obs_esp": float(obs / exp), "ic95_lo": float(lo), "ic95_hi": float(hi),
                      "sobredispersion": phi, "z": float(z), "p_valor": pval})
    df = pd.DataFrame(filas)
    if len(df):
        from gpu_montecarlo import bh_qvalores
        df["q_BH"] = bh_qvalores(df["p_valor"].to_numpy())
    return df


# ----------------------------------------------------------------------------------------------
# Prueba B: calibración de la popularidad con regresión de Poisson
# ----------------------------------------------------------------------------------------------
def regresion_popularidad(gan, draws, juego):
    sp = gs.spec(juego)
    if juego not in OBJETIVO_B:
        return None
    W = matriz_ganadores(gan, juego)
    S = estimar_ventas(W, juego)
    idx = draws.set_index("concurso")
    ns = [f"n{i}" for i in range(1, sp.n + 1)]
    conc = [c for c in W.index if c in idx.index and np.isfinite(S.get(c, np.nan))]
    if len(conc) < 50:
        return None
    A = idx.loc[conc, ns].to_numpy(int)
    F = rasgos_combos(A, sp)
    F.index = conc
    cols = []
    for k in RASGOS:                                          # descarta rasgos sin variación suficiente
        v = F[k].to_numpy()
        if np.std(v) < 1e-9 or (k in ("siete", "prog") and v.sum() < 10):
            continue
        cols.append(k)
    filas_X, y, off, grp = [], [], [], []
    tiers = [c for c in OBJETIVO_B[juego] if c in W.columns]
    for ti, c in enumerate(tiers):
        p = p_categoria(sp, *CATEGORIAS[juego][c])
        for cc in conc:
            w = W.loc[cc, c]
            if not np.isfinite(w):
                continue
            dummies = [1.0 if i == ti else 0.0 for i in range(len(tiers))]
            filas_X.append(dummies + [F.loc[cc, k] for k in cols])
            y.append(w)
            off.append(np.log(S[cc] * p))
            grp.append(cc)
    X = np.array(filas_X)
    b, se, _ = glm_poisson(X, y, off, grp)
    nt = len(tiers)
    P = gs.PESOS_POPULARIDAD
    filas = []
    for i, k in enumerate(cols):
        coef, s = b[nt + i], se[nt + i]
        z = coef / s if s > 0 else np.nan
        sup = gs.BETA_POPULARIDAD * P[RASGO_A_PESO[k]]
        filas.append({"rasgo": k, "nivel": "número" if k in NIVEL_NUMERO else "estructura (solo premio mayor)",
                      "coef_log_tasa": float(coef), "se_robusto": float(s), "z": float(z),
                      "p_valor": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
                      "supuesto_beta_x_peso": float(sup), "signo_coincide": bool(np.sign(coef) == np.sign(sup)),
                      "peso_calibrado": float(coef / gs.BETA_POPULARIDAD)})
    tab = pd.DataFrame(filas)
    # modelo de un solo regresor: ¿predice el puntaje supuesto el número de ganadores?
    sc = puntaje_vectorizado(F)
    sc_rows = [sc[conc.index(cc)] for cc in grp]
    X1 = np.column_stack([X[:, :nt], np.array(sc_rows)])
    b1, se1, _ = glm_poisson(X1, y, off, grp)
    psi, spsi = float(b1[-1]), float(se1[-1])
    return {"tabla": tab, "n_sorteos": len(conc), "n_obs": len(y), "tiers": tiers,
            "psi_puntaje_supuesto": {"coef": psi, "se": spsi, "z": psi / spsi if spsi > 0 else float("nan"),
                                     "esperado_si_modelo_correcto": gs.BETA_POPULARIDAD},
            "nota": ("Las categorías bajas solo identifican popularidad por NÚMERO; los pesos de estructura "
                     "(consecutivos, dispersión, progresión) siguen siendo supuestos. El offset usa ventas estimadas con "
                     "categorías bajas, lo que atenúa los coeficientes hacia 0 (cota conservadora).")}


def pesos_calibrados(reg, alpha=0.05):
    """Dict de pesos: los de nivel NÚMERO con p<alpha (y coef>0 acotado a >=0) reemplazan al supuesto; el resto se queda."""
    pesos = dict(gs.PESOS_POPULARIDAD)
    cambios = {}
    if reg is None:
        return pesos, cambios
    for r in reg["tabla"].itertuples():
        if r.nivel == "número" and np.isfinite(r.p_valor) and r.p_valor < alpha:
            nuevo = float(max(0.0, r.peso_calibrado))
            cambios[RASGO_A_PESO[r.rasgo]] = (pesos[RASGO_A_PESO[r.rasgo]], nuevo)
            pesos[RASGO_A_PESO[r.rasgo]] = nuevo
    return pesos, cambios


def aplicar_pesos_popularidad(pesos):
    """Actualiza `games_spec.PESOS_POPULARIDAD` en el proceso (afecta a EV_OPTIMIZED y al wheeling)."""
    gs.PESOS_POPULARIDAD.update({k: float(v) for k, v in pesos.items()})
    return dict(gs.PESOS_POPULARIDAD)


def guardar_pesos(pesos, ruta):
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in pesos.items()}, f, indent=1)
    return ruta


# ----------------------------------------------------------------------------------------------
# Prueba D: ¿los sorteos son MENOS populares que el azar? (Monte Carlo, fuera de muestra y en muestra)
# ----------------------------------------------------------------------------------------------
def prueba_popularidad_sorteos(draws, juego, pesos=None, primer_concurso_ganadores=None, B=20000, seed=0):
    sp = gs.spec(juego)
    rng = np.random.default_rng(seed)
    ns = [f"n{i}" for i in range(1, sp.n + 1)]
    sims = np.sort(np.argsort(rng.random((int(B), sp.V)), axis=1)[:, :sp.n] + sp.vmin, axis=1)
    nulo = puntaje_vectorizado(rasgos_combos(sims, sp), pesos)
    filas = []
    partes = [("todos", draws)]
    if primer_concurso_ganadores is not None:
        partes = [("previo a los datos de ganadores (fuera de muestra)", draws[draws["concurso"] < primer_concurso_ganadores]),
                  ("con datos de ganadores (muestra de calibración)", draws[draws["concurso"] >= primer_concurso_ganadores])]
    for nom, d in partes:
        if len(d) < 30:
            continue
        obs = float(puntaje_vectorizado(rasgos_combos(d[ns].to_numpy(int), sp), pesos).mean())
        sd = nulo.std(ddof=1) / np.sqrt(len(d))
        z = (obs - nulo.mean()) / sd
        filas.append({"juego": juego, "periodo": nom, "sorteos": len(d), "puntaje_medio_observado": obs,
                      "puntaje_medio_nulo": float(nulo.mean()), "z": float(z),
                      "p_izquierda_menos_populares": float(stats.norm.cdf(z)),
                      "p_dos_colas": float(2 * stats.norm.sf(abs(z)))})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# Orquestador
# ----------------------------------------------------------------------------------------------
def analizar_coganadores(data_dir="Data", juegos=None, alpha=0.05, db=None, actualizar=True):
    """
    Pipeline completo: (opcional) actualiza el canónico y corre pruebas A, B y D por juego.
    Devuelve dict con: informe (actualización), razon (A), regresion (B por juego), pesos_calibrados, popularidad (D),
    mapeo (verificación de categorías), veredicto (texto).
    """
    inf = actualizar_ganadores(data_dir, db=db) if actualizar else None
    gan = inf["canonico"] if inf else cargar_ganadores(data_dir)
    resultados = _cargar_resultados(data_dir)
    juegos = juegos or [j for j in JUEGOS_GANADORES if j in set(gan["juego"])]
    razon, reg, mapeo, popu = [], {}, [], []
    cal_pesos, cambios = dict(gs.PESOS_POPULARIDAD), {}
    for j in juegos:
        draws = resultados.get(j)
        if draws is None:
            continue
        mapeo.append(validar_mapeo(gan, j))
        r = prueba_razon(gan, j)
        if len(r):
            razon.append(r)
        reg[j] = regresion_popularidad(gan, draws, j)
    # pesos calibrados: se combinan las regresiones de los juegos de 6 de 56 (misma geometría numérica)
    reg56 = [reg[j] for j in ("Melate", "Revancha") if reg.get(j) is not None]
    if reg56:
        tabs = pd.concat([r["tabla"].assign(juego=j) for j, r in zip(("Melate", "Revancha"), reg56)], ignore_index=True)
        pooled = {"tabla": tabs.groupby(["rasgo", "nivel"], as_index=False).agg(
            coef_log_tasa=("coef_log_tasa", "mean"), se_robusto=("se_robusto", lambda s: float(np.sqrt((s ** 2).mean() / len(s)))),
            supuesto_beta_x_peso=("supuesto_beta_x_peso", "first"))}
        pooled["tabla"]["z"] = pooled["tabla"]["coef_log_tasa"] / pooled["tabla"]["se_robusto"]
        pooled["tabla"]["p_valor"] = 2 * stats.norm.sf(np.abs(pooled["tabla"]["z"]))
        pooled["tabla"]["peso_calibrado"] = pooled["tabla"]["coef_log_tasa"] / gs.BETA_POPULARIDAD
        cal_pesos, cambios = pesos_calibrados(pooled, alpha)
        reg["_agregado_6de56"] = pooled
    for j in juegos:
        draws = resultados.get(j)
        if draws is None:
            continue
        g = gan[gan["juego"] == j]
        primero = int(g["concurso"].min()) if len(g) else None
        p_sup = prueba_popularidad_sorteos(draws, j, None, primero)
        p_cal = prueba_popularidad_sorteos(draws, j, cal_pesos, primero)
        if len(p_sup):
            popu.append(p_sup.assign(pesos="supuestos"))
        if len(p_cal):
            popu.append(p_cal.assign(pesos="calibrados"))
    razon_df = pd.concat(razon, ignore_index=True) if razon else pd.DataFrame()
    popu_df = pd.concat(popu, ignore_index=True) if popu else pd.DataFrame()
    partes = []
    if len(razon_df):
        sig = razon_df[razon_df["q_BH"] < alpha]
        partes.append(f"Razón ganadores obs/esp: {len(sig)}/{len(razon_df)} categorías con q_BH<{alpha}"
                      + (f" ({', '.join(f'{r.juego} cat.{r.lugar}' for r in sig.itertuples())})" if len(sig) else ""))
    if len(popu_df):
        s2 = popu_df[(popu_df["p_izquierda_menos_populares"] < alpha) & (popu_df["pesos"] == "calibrados")]
        partes.append(f"Sorteos menos populares que el azar: {len(s2)}/{(popu_df['pesos'] == 'calibrados').sum()} periodos con p<{alpha}")
    return {"informe": inf, "ganadores": gan, "razon": razon_df, "regresion": reg, "pesos_calibrados": cal_pesos,
            "cambios_pesos": cambios, "popularidad": popu_df,
            "mapeo": pd.concat(mapeo, ignore_index=True) if mapeo else pd.DataFrame(),
            "veredicto": " | ".join(partes) if partes else "sin resultados"}
