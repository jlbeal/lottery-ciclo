#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auditoria_loteria.py - Auditoría de uniformidad/independencia de los sorteos tradicionales de billete
(Superior, Mayor, Zodiaco) a partir del histórico leído de las listas oficiales de premios.

NO es el ciclo de predicciones selladas: un billete de 5 cifras (1 entre 60,000 en Superior) y ~40-52 sorteos al año no dan
potencia para evaluar modelos. Aquí solo se pregunta si los números se comportan como extracciones uniformes e independientes.

ENTRADA  CSV con columnas  sorteo, fecha, primero, segundo [, ok, nota, archivo]   (salida de listas_premios.py)
         Se usan las filas con primero y segundo leídos y verificados (se excluyen las marcadas con aproximaciones/principales
         inconsistentes). 'espacio' = cuántos números distintos existen (Superior: 60000 -> 00000..59999).

PRUEBAS (todas contra el nulo "uniforme sobre el espacio e independiente entre sorteos"):
  1 digitos        chi-cuadrada por posición (probabilidades esperadas EXACTAS enumerando el espacio) para primero, segundo y ambos,
                   más los dígitos agrupados de las posiciones que son uniformes 0-9 (más potencia contra un dígito sesgado).
  2 terminaciones  chi-cuadrada de las últimas 2 (y 3) cifras con p de Monte Carlo (celdas con pocas observaciones).
  3 independencia  Spearman primero vs segundo, autocorrelación lag-1 (permutación) y Ljung-Box (h=10) por premio.
  4 repetidos      pares de números idénticos vs lo esperado (Monte Carlo, cola superior).
  5 nist           batería NIST SP 800-22 (nist_sp800_22.py del proyecto) sobre el flujo de bits derivado de los dígitos uniformes
                   (dígito<8 -> 3 bits; 8 y 9 se descartan, lo que deja bits exactamente equiprobables bajo el nulo). Con flujos
                   cortos el p analítico de NIST no es fiable: se reporta el p CALIBRADO por Monte Carlo (bits justos, mismo largo).

Multiplicidad: Benjamini-Hochberg (multiplicidad.bh_q) sobre TODAS las pruebas. Las filas 'ambos' y las de cada premio se
traslapan (no son independientes entre sí): BH sigue siendo válido bajo dependencia positiva, pero es solo una guía.

Lectura permitida: "evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo" o "sin evidencia de
desviación bajo estas pruebas y este periodo". Nunca se concluye fraude; no ver desviación no prueba que el sorteo sea perfecto.
"""
from __future__ import annotations

import argparse
import math
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

import multiplicidad as mp

ALPHA = 0.05
CIFRAS = 5
PREMIOS = ("primero", "segundo", "tercero")


def _premios(df):
    """Columnas de premio presentes (2 en Superior, 3 en Mayor)."""
    return [c for c in PREMIOS if c in df.columns]


def _grupos(df):
    """{nombre: [series]}: cada premio por separado y el conjunto ('ambos' con 2 premios, 'todos' con 3)."""
    pr = _premios(df)
    g = {c: [df[c]] for c in pr}
    if len(pr) > 1:
        g["ambos" if len(pr) == 2 else "todos"] = [df[c] for c in pr]
    return g


def _todos(df):
    return np.concatenate([df[c].astype(int).to_numpy() for c in _premios(df)])


# ----------------------------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------------------------
def cargar(ruta_csv):
    """Lee el CSV del lector de PDFs. Devuelve DataFrame ordenado por sorteo con primero/segundo como str de 5 cifras."""
    df = pd.read_csv(ruta_csv, dtype=str, keep_default_na=False)
    pr_ = [c for c in PREMIOS if c in df and (c != "tercero" or df[c].str.strip().ne("").any())]
    for c in pr_:
        df[c] = df[c].str.strip()
    ok = pd.Series(True, index=df.index)
    for c in pr_:
        ok &= df[c].str.fullmatch(r"\d{1,5}")
    nota = df["nota"] if "nota" in df else pd.Series([""] * len(df), index=df.index)
    ok &= ~nota.str.contains("aproximaciones|principales_inesperados|error_lectura", regex=True)
    df = df[ok].copy()
    for c in pr_:
        df[c] = df[c].str.zfill(CIFRAS)
    if "sorteo" not in df:
        df["sorteo"] = ""
    num = pd.to_numeric(df["sorteo"], errors="coerce")
    if "archivo" in df:
        num = num.fillna(pd.to_numeric(df["archivo"].str.extract(r"(\d+)")[0], errors="coerce"))
    df["sorteo"] = num
    df = df.dropna(subset=["sorteo"]).sort_values("sorteo").drop_duplicates("sorteo").reset_index(drop=True)
    df["sorteo"] = df["sorteo"].astype(int)
    return df[[c for c in ("sorteo", "fecha") + PREMIOS if c in df and (c in pr_ or c in ("sorteo", "fecha"))]]


def probs_digitos(espacio):
    """(CIFRAS, 10): probabilidad exacta de cada dígito en cada posición si el número es uniforme en 0..espacio-1."""
    x = np.arange(int(espacio))
    out = np.zeros((CIFRAS, 10))
    for k in range(CIFRAS):
        d = (x // 10 ** (CIFRAS - 1 - k)) % 10
        out[k] = np.bincount(d, minlength=10) / len(x)
    return out


def _dig(series):
    return np.array([[int(ch) for ch in s] for s in series], int)


def _fila(familia, prueba, p, estad=np.nan, n=np.nan, detalle="", p_analitico=np.nan):
    return dict(familia=familia, prueba=prueba, n=n, estadistico=estad, p_analitico=p_analitico, p=p, detalle=detalle)


# ----------------------------------------------------------------------------------------------
# 1 dígitos
# ----------------------------------------------------------------------------------------------
def pruebas_digitos(df, espacio):
    pr = probs_digitos(espacio)
    out = []
    for g, ss in _grupos(df).items():
        D = np.vstack([_dig(s) for s in ss])
        n = len(D)
        for k in range(CIFRAS):
            ok = pr[k] > 0
            obs = np.bincount(D[:, k], minlength=10)
            if obs[~ok].sum() > 0:
                out.append(_fila("digitos", f"{g}: pos{k + 1} dígito fuera del espacio", 0.0, n=n,
                                 detalle="hay dígitos imposibles: revisar lectura o 'espacio'"))
                continue
            exp = n * pr[k][ok]
            ch = stats.chisquare(obs[ok], exp)
            out.append(_fila("digitos", f"{g}: chi2 dígito pos{k + 1}", float(ch.pvalue), float(ch.statistic), n,
                             "obs=" + str(obs[ok].tolist())))
        unif = [k for k in range(CIFRAS) if np.allclose(pr[k], 0.1)]
        if unif:
            obs = np.bincount(D[:, unif].ravel(), minlength=10)
            exp = np.full(10, obs.sum() / 10.0)
            ch = stats.chisquare(obs, exp)
            out.append(_fila("digitos", f"{g}: chi2 dígitos agrupados (pos {','.join(str(k + 1) for k in unif)})",
                             float(ch.pvalue), float(ch.statistic), int(obs.sum()), "obs=" + str(obs.tolist())))
    return out


# ----------------------------------------------------------------------------------------------
# 2 terminaciones
# ----------------------------------------------------------------------------------------------
def _chi2_mc_terminacion(vals, espacio, k, B, rng):
    M = 10 ** k
    base = np.bincount(np.arange(int(espacio)) % M, minlength=M) / float(espacio)
    ok = base > 0
    n = len(vals)
    e = n * base[ok]
    obs = np.bincount(np.asarray(vals) % M, minlength=M)[ok]
    est = float(((obs - e) ** 2 / e).sum())
    mayor = 0
    hechos = 0
    paso = max(1, int(2_000_000 // max(n, 1)))
    while hechos < B:
        b = min(paso, B - hechos)
        x = rng.integers(0, int(espacio), size=(b, n)) % M
        c = np.bincount((np.arange(b)[:, None] * M + x).ravel(), minlength=b * M).reshape(b, M)[:, ok]
        s = ((c - e) ** 2 / e).sum(1)
        mayor += int((s >= est - 1e-12).sum())
        hechos += b
    return est, (1 + mayor) / (1 + B), float(e.min())


def pruebas_terminaciones(df, espacio, B, rng):
    out = []
    grp = {c: df[c].astype(int).to_numpy() for c in _premios(df)}
    if len(grp) > 1:
        grp["ambos" if len(grp) == 2 else "todos"] = _todos(df)
    for g, v in grp.items():
        for k in (2, 3):
            if k == 3 and g not in ("ambos", "todos") and len(v) < 2000:
                continue                                     # 1000 celdas con ~0.4 obs/celda: solo con ambos
            est, p, emin = _chi2_mc_terminacion(v, espacio, k, B, rng)
            out.append(_fila("terminaciones", f"{g}: chi2 últimas {k} cifras (MC)", p, est, len(v),
                             f"esperado/celda={len(v) / 10 ** k:.2f}"))
    return out


# ----------------------------------------------------------------------------------------------
# 3 independencia
# ----------------------------------------------------------------------------------------------
def _rangos(M):
    return np.argsort(np.argsort(M, axis=-1), axis=-1).astype(float)


def _perm_corr_p(a, b, B, rng):
    """Spearman entre a y b con p por permutación (bilateral)."""
    ra, rb = _rangos(a), _rangos(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    obs = float((ra * rb).sum() / den)
    n = len(a)
    cnt = 0
    hechos = 0
    paso = max(1, int(2_000_000 // n))
    while hechos < B:
        b_ = min(paso, B - hechos)
        perm = np.argsort(rng.random((b_, n)), axis=1)
        r = (ra[None, :] * rb[perm]).sum(1) / den
        cnt += int((np.abs(r) >= abs(obs) - 1e-12).sum())
        hechos += b_
    return obs, (1 + cnt) / (1 + B)


def _lag_p(u, lag, B, rng):
    n = len(u)
    x = (u - u.mean())
    obs = float((x[:-lag] * x[lag:]).sum() / (x ** 2).sum())
    cnt = 0
    hechos = 0
    paso = max(1, int(2_000_000 // n))
    while hechos < B:
        b_ = min(paso, B - hechos)
        X = x[np.argsort(rng.random((b_, n)), axis=1)]
        r = (X[:, :-lag] * X[:, lag:]).sum(1) / (x ** 2).sum()
        cnt += int((np.abs(r) >= abs(obs) - 1e-12).sum())
        hechos += b_
    return obs, (1 + cnt) / (1 + B)


def _ljung_box(u, h=10):
    n = len(u)
    x = u - u.mean()
    d = (x ** 2).sum()
    r = np.array([(x[:-k] * x[k:]).sum() / d for k in range(1, h + 1)])
    Q = n * (n + 2) * float((r ** 2 / (n - np.arange(1, h + 1))).sum())
    return Q, float(stats.chi2.sf(Q, h))


def pruebas_independencia(df, espacio, B, rng):
    pr = _premios(df)
    U = {c: df[c].astype(int).to_numpy().astype(float) for c in pr}
    n = len(df)
    out = []
    for i in range(len(pr)):
        for j in range(i + 1, len(pr)):
            rho, p = _perm_corr_p(U[pr[i]], U[pr[j]], B, rng)
            out.append(_fila("independencia", f"{pr[i]} vs {pr[j]} del mismo sorteo: Spearman (perm.)", p, rho, n, f"rho={rho:.3f}"))
    for g, u in U.items():
        r, p = _lag_p(u, 1, B, rng)
        out.append(_fila("independencia", f"{g}: autocorrelación lag-1 sorteos consecutivos (perm.)", p, r, n, f"r={r:.3f}"))
        Q, pq = _ljung_box(u, 10)
        out.append(_fila("independencia", f"{g}: Ljung-Box h=10", pq, Q, n, "p asintótico chi2(10)"))
    # primero(t) vs segundo(t+1): ¿el segundo premio "hereda" algo del primero anterior?
    if "primero" in U and "segundo" in U:
        rho2, p2 = _perm_corr_p(U["primero"][:-1], U["segundo"][1:], B, rng)
        out.append(_fila("independencia", "primero(t) vs segundo(t+1): Spearman (perm.)", p2, rho2, n - 1, f"rho={rho2:.3f}"))
    return out


# ----------------------------------------------------------------------------------------------
# 4 repetidos
# ----------------------------------------------------------------------------------------------
def _pares_iguales(M):
    """M: (b, m) enteros -> (b,) número de pares (i<j) con valor idéntico."""
    s = np.sort(M, axis=1)
    tot = np.zeros(len(s), int)
    k = 1
    while k < s.shape[1]:
        e = (s[:, k:] == s[:, :-k])
        if not e.any():
            break
        tot += e.sum(1)
        k += 1
    return tot


def prueba_repetidos(df, espacio, B, rng):
    v = _todos(df)
    m = len(v)
    obs = int(_pares_iguales(v[None, :])[0])
    esp = m * (m - 1) / 2.0 / float(espacio)
    sup = inf = 0
    hechos = 0
    paso = max(1, int(2_000_000 // m))
    while hechos < B:
        b = min(paso, B - hechos)
        x = _pares_iguales(rng.integers(0, int(espacio), size=(b, m)))
        sup += int((x >= obs).sum())
        inf += int((x <= obs).sum())
        hechos += b
    p_sup = (1 + sup) / (1 + B)
    p_inf = (1 + inf) / (1 + B)
    rep = pd.Series(v).value_counts()
    rep = rep[rep > 1]
    det = f"obs={obs} esp={esp:.2f}; P(menos o igual)={p_inf:.3f}; repetidos: " + (", ".join(f"{int(k):05d}x{c}" for k, c in rep.items()) or "ninguno")
    return [_fila("repetidos", "pares de números idénticos (cola superior, MC)", p_sup, obs, m, det)]


# ----------------------------------------------------------------------------------------------
# 5 NIST
# ----------------------------------------------------------------------------------------------
def flujo_bits(df, espacio, que="ambos"):
    """Dígitos de las posiciones uniformes 0-9, en orden de sorteo (primero y luego segundo); d<8 -> 3 bits (MSB primero)."""
    pr = probs_digitos(espacio)
    pos = [k for k in range(CIFRAS) if np.allclose(pr[k], 0.1)]
    if not pos:
        return np.zeros(0, np.int8)
    D = {c: _dig(df[c]) for c in _premios(df)}
    if que in D:
        seq = D[que][:, pos].ravel()
    else:
        seq = np.stack([D[c][:, pos] for c in D], axis=1).reshape(-1)        # por sorteo: primero, segundo[, tercero]
    seq = seq[seq < 8]
    return np.stack([(seq >> 2) & 1, (seq >> 1) & 1, seq & 1], axis=1).reshape(-1).astype(np.int8)


def _bateria(e):
    import nist_sp800_22 as nist
    s3 = nist.serial(e, 3)
    return {"frequency": nist.frequency(e), "block_frequency_128": nist.block_frequency(e, 128), "runs": nist.runs(e),
            "longest_run": nist.longest_run(e), "cusum_adelante": nist.cusum(e), "cusum_atras": nist.cusum(e, True),
            "approx_entropy_m2": nist.approximate_entropy(e, 2), "serial_m3_d1": s3[0], "serial_m3_d2": s3[1]}


def pruebas_nist(df, espacio, B, rng):
    out = []
    for que in (["ambos"] if len(_premios(df)) > 1 else []) + _premios(df):
        e = flujo_bits(df, espacio, que)
        if len(e) < 256:
            out.append(_fila("nist", f"{que}: flujo demasiado corto ({len(e)} bits)", np.nan, n=len(e)))
            continue
        obs = _bateria(e)
        sim = {k: [] for k in obs}
        for _ in range(B):
            r = _bateria(rng.integers(0, 2, size=len(e)).astype(np.int8))
            for k in obs:
                sim[k].append(r[k])
        for k, po in obs.items():
            if po is None or (isinstance(po, float) and math.isnan(po)):
                continue
            ps = np.asarray(sim[k], float)
            ps = ps[~np.isnan(ps)]
            pmc = (1 + int((ps <= po + 1e-12).sum())) / (1 + len(ps))
            out.append(_fila("nist", f"{que}: NIST {k}", pmc, np.nan, len(e), f"p analítico={po:.4f}; bits={len(e)}", po))
    return out


# ----------------------------------------------------------------------------------------------
# Orquestación e informe
# ----------------------------------------------------------------------------------------------
def auditar(df, espacio, B=5000, B_nist=1000, semilla=0, alpha=ALPHA):
    """Devuelve DataFrame con todas las pruebas y q_BH global."""
    rng = np.random.default_rng(semilla)
    filas = (pruebas_digitos(df, espacio) + pruebas_terminaciones(df, espacio, B, rng)
             + pruebas_independencia(df, espacio, B, rng) + prueba_repetidos(df, espacio, B, rng)
             + pruebas_nist(df, espacio, B_nist, rng))
    t = pd.DataFrame(filas)
    t["q_BH"] = mp.bh_q(t["p"].to_numpy(float))
    t["senal"] = t["q_BH"] < alpha
    return t


def sesgo_minimo_digito(n_digitos, potencia=0.8, alpha=ALPHA):
    """Desviación relativa mínima detectable de UN dígito (p=0.1) con prueba unilateral y aproximación normal; orientativo y
    sin corrección por comparaciones múltiples (con BH hace falta más)."""
    p = 0.1
    z = stats.norm.isf(alpha) + stats.norm.ppf(potencia)
    return float(z * math.sqrt(p * (1 - p) / n_digitos) / p)


def texto_veredicto(t, nombre, df, espacio, alpha=ALPHA):
    n = len(df)
    huecos = int(df["sorteo"].max() - df["sorteo"].min() + 1 - n)
    per = ""
    if "fecha" in df and df["fecha"].astype(str).str.len().gt(0).any():
        f = df["fecha"][df["fecha"].astype(str).str.len() > 0]
        per = f" ({f.min()} a {f.max()})"
    m = int(t["p"].notna().sum())
    sen = t[t["senal"]]
    L = [f"# Auditoría de uniformidad: {nombre}", "",
         f"- Sorteos leídos: {n}{per}; números de 5 cifras analizados: {len(_premios(df)) * n}; espacio supuesto: {int(espacio)} números distintos.",
         f"- Sorteos faltantes dentro del rango: {huecos} (la independencia entre 'consecutivos' usa el orden de los sorteos disponibles).",
         f"- Pruebas: {m}; corrección Benjamini-Hochberg (q<{alpha}). Las filas 'ambos' y por premio se traslapan.",
         f"- Sensibilidad orientativa: con {4 * len(_premios(df)) * n} dígitos agrupados se detecta ~{100 * sesgo_minimo_digito(4 * len(_premios(df)) * n):.0f}% de desviación "
         f"relativa en UN dígito (80% de potencia); por posición y premio, {100 * sesgo_minimo_digito(n):.0f}%. Sesgos menores pasan inadvertidos.", ""]
    if len(sen):
        L.append(f"**Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo** en {len(sen)} prueba(s) "
                 "(no implica fraude: pueden ser un sesgo mecánico, un cambio de procedimiento, un error de lectura o azar):")
        for _, r in sen.iterrows():
            L.append(f"- {r['prueba']}: p={r['p']:.4g}, q={r['q_BH']:.3g}. {r['detalle']}")
    else:
        pmin = t.loc[t["p"].idxmin()]
        L.append("**Sin evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo.** "
                 "No demuestra que el sorteo sea perfecto: solo que estas pruebas, con esta muestra, no lo distinguen del azar.")
        L.append(f"- p más baja: {pmin['p']:.3g} ({pmin['prueba']}); q BH correspondiente: {pmin['q_BH']:.3g}.")
    return "\n".join(L)


def informe(ruta_csv, nombre="Superior", espacio=60000, salida_dir="resultados/auditoria_loteria", B=5000, B_nist=1000,
            semilla=0, alpha=ALPHA):
    df = cargar(ruta_csv)
    if len(df) < 30:
        raise ValueError(f"solo {len(df)} sorteos utilizables en {ruta_csv}: muy pocos para auditar")
    t = auditar(df, espacio, B, B_nist, semilla, alpha)
    os.makedirs(salida_dir, exist_ok=True)
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", nombre)
    t.to_csv(os.path.join(salida_dir, f"{base}_auditoria.csv"), index=False, encoding="utf-8")
    md = texto_veredicto(t, nombre, df, espacio, alpha)
    tab = t[["familia", "prueba", "n", "p", "q_BH", "detalle"]].copy()
    tab["p"] = tab["p"].map(lambda x: f"{x:.4g}")
    tab["q_BH"] = tab["q_BH"].map(lambda x: f"{x:.3g}")
    md += "\n\n## Todas las pruebas\n\n" + tab.to_markdown(index=False)
    with open(os.path.join(salida_dir, f"{base}_auditoria.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    return {"tabla": t, "md": md, "df": df}


# ----------------------------------------------------------------------------------------------
# Zodiaco (números de 4 cifras 0000-9999 + signo)
# ----------------------------------------------------------------------------------------------
SIGNOS_ZOD = ["ARIES", "TAURO", "GEMINIS", "CANCER", "LEO", "VIRGO", "LIBRA", "ESCORPION", "SAGITARIO", "CAPRICORNIO",
              "ACUARIO", "PISCIS"]


def cargar_zodiaco(ruta_csv, incluir_especial=True):
    """CSV largo del lector (sorteo,fecha,variante,tipo,numero,signo). Devuelve DataFrame con numero de 4 cifras (str)."""
    d = pd.read_csv(ruta_csv, dtype=str, keep_default_na=False)
    if not incluir_especial and "variante" in d:
        d = d[d["variante"] != "especial"]
    d = d[d["numero"].str.fullmatch(r"\d{1,4}")].copy()
    d["numero"] = d["numero"].str.zfill(4)
    d["sorteo"] = pd.to_numeric(d["sorteo"], errors="coerce")
    d = d.dropna(subset=["sorteo"])
    d["sorteo"] = d["sorteo"].astype(int)
    return d.sort_values(["sorteo", "tipo"], ascending=[True, False], kind="stable").reset_index(drop=True)


def auditar_zodiaco(d, B=5000, B_nist=1000, semilla=0, alpha=ALPHA):
    """Auditoría del Zodiaco. Nulo: número uniforme en 0000-9999 e independiente; signo principal uniforme en 12.
    Solo el PRINCIPAL se prueba como serie de sorteos (independencia, repetidos); los 7 premios con número se
    agrupan para dígitos, terminaciones y NIST. Se usa CIFRAS=4 mientras corre."""
    global CIFRAS
    old, CIFRAS = CIFRAS, 4
    try:
        rng = np.random.default_rng(semilla)
        esp = 10000
        P = d[d["tipo"] == "principal"].drop_duplicates("sorteo").sort_values("sorteo")
        dp = pd.DataFrame({"sorteo": P["sorteo"].to_numpy(), "primero": P["numero"].to_numpy()})
        da = pd.DataFrame({"sorteo": d["sorteo"].to_numpy(), "primero": d["numero"].to_numpy()})
        filas = []
        def pref(fs, txt):
            for f in fs:
                f["prueba"] = f"{txt}: {f['prueba']}"
            return fs
        filas += pref(pruebas_digitos(dp, esp), "principal")
        filas += pref(pruebas_terminaciones(dp, esp, B, rng), "principal")
        filas += pref(pruebas_independencia(dp, esp, B, rng), "principal")
        filas += pref(prueba_repetidos(dp, esp, B, rng), "principal")
        filas += pref(pruebas_nist(dp, esp, B_nist, rng), "principal")
        filas += pref(pruebas_digitos(da, esp), f"todos los premios con número ({len(da)})")
        filas += pref(pruebas_terminaciones(da, esp, B, rng), f"todos los premios con número ({len(da)})")
        filas += pref(pruebas_nist(da, esp, B_nist, rng), f"todos los premios con número ({len(da)})")
        # signo del principal
        sg = P["signo"].to_numpy()
        obs = np.array([(sg == s_).sum() for s_ in SIGNOS_ZOD])
        ch = stats.chisquare(obs)
        filas.append(_fila("signo", "principal: chi2 uniformidad de los 12 signos", float(ch.pvalue), float(ch.statistic), len(sg),
                           "obs=" + str(dict(zip(SIGNOS_ZOD, obs.tolist())))))
        if len(sg) > 1:
            igual = int((sg[1:] == sg[:-1]).sum())
            bt = stats.binomtest(igual, len(sg) - 1, 1 / 12.0)
            filas.append(_fila("signo", "principal: mismo signo en sorteos consecutivos (binomial, p=1/12)", float(bt.pvalue), igual,
                               len(sg) - 1, f"obs={igual} esp={(len(sg) - 1) / 12.0:.1f}"))
        t = pd.DataFrame(filas)
        t["q_BH"] = mp.bh_q(t["p"].to_numpy(float))
        t["senal"] = t["q_BH"] < alpha
        return t, dp
    finally:
        CIFRAS = old


def informe_zodiaco(ruta_csv, nombre="Zodiaco", salida_dir="resultados/auditoria_loteria", B=5000, B_nist=1000, semilla=0,
                    alpha=ALPHA, incluir_especial=True):
    d = cargar_zodiaco(ruta_csv, incluir_especial)
    if d[d["tipo"] == "principal"]["sorteo"].nunique() < 30:
        raise ValueError(f"muy pocos sorteos de Zodiaco utilizables en {ruta_csv}")
    t, dp = auditar_zodiaco(d, B, B_nist, semilla, alpha)
    n = len(dp)
    huecos = int(dp["sorteo"].max() - dp["sorteo"].min() + 1 - n)
    sen = t[t["senal"]]
    L = [f"# Auditoría de uniformidad: {nombre}", "",
         f"- Sorteos: {n} (sorteo {dp['sorteo'].min()} a {dp['sorteo'].max()}); premios con número: {len(d)}; sorteos 'Zodiaco Especial' " + ("incluidos (se asume el mismo mecanismo de extracción)." if incluir_especial else "excluidos."),
         f"- Faltantes dentro del rango: {huecos}. Espacio supuesto: 0000-9999 por premio; signo principal uniforme en 12.",
         f"- Pruebas: {int(t['p'].notna().sum())}; Benjamini-Hochberg q<{alpha}. Las pruebas 'principal' y 'todos los premios' se traslapan.",
         "- Supuesto: los premios secundarios se agrupan solo para dígitos/terminaciones/NIST; su signo no se prueba (el reparto por signo es por diseño).",
         f"- Sensibilidad orientativa (un dígito, 80% de potencia): principal {100 * sesgo_minimo_digito(4 * n):.0f}%; todos {100 * sesgo_minimo_digito(4 * len(d)):.0f}%.", ""]
    if len(sen):
        L.append(f"**Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo** en {len(sen)} prueba(s) "
                 "(no implica fraude: pueden ser sesgo mecánico, cambio de procedimiento, error de lectura o azar):")
        for _, r in sen.iterrows():
            L.append(f"- {r['prueba']}: p={r['p']:.4g}, q={r['q_BH']:.3g}. {r['detalle']}")
    else:
        pm = t.loc[t["p"].idxmin()]
        L.append("**Sin evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y este periodo.** "
                 "No demuestra que el sorteo sea perfecto: solo que estas pruebas, con esta muestra, no lo distinguen del azar.")
        L.append(f"- p más baja: {pm['p']:.3g} ({pm['prueba']}); q BH correspondiente: {pm['q_BH']:.3g}.")
    md = "\n".join(L)
    os.makedirs(salida_dir, exist_ok=True)
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", nombre)
    t.to_csv(os.path.join(salida_dir, f"{base}_auditoria.csv"), index=False, encoding="utf-8")
    tab = t[["familia", "prueba", "n", "p", "q_BH", "detalle"]].copy()
    tab["p"] = tab["p"].map(lambda x: f"{x:.4g}")
    tab["q_BH"] = tab["q_BH"].map(lambda x: f"{x:.3g}")
    md += "\n\n## Todas las pruebas\n\n" + tab.to_markdown(index=False)
    with open(os.path.join(salida_dir, f"{base}_auditoria.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    return {"tabla": t, "md": md, "df": dp}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("csv")
    ap.add_argument("--nombre", default="Superior")
    ap.add_argument("--espacio", type=int, default=60000, help="cuántos números distintos existen (Superior: 60000)")
    ap.add_argument("--salida", default="resultados/auditoria_loteria")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--B_nist", type=int, default=1000)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    if "signo" in open(a.csv, encoding="utf-8").readline():
        r = informe_zodiaco(a.csv, a.nombre, a.salida, a.B, a.B_nist, a.semilla)
    else:
        r = informe(a.csv, a.nombre, a.espacio, a.salida, a.B, a.B_nist, a.semilla)
    print(r["md"])


if __name__ == "__main__":
    main()
