#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verificacion.py - Cruce POST-SORTEO de las predicciones guardadas contra los resultados oficiales.

No predice nada: toma lo ya registrado en SQLite (predictions y capa5_boletos) y, cuando el concurso objetivo ya
existe en el CSV, calcula aciertos, cercanía y la probabilidad de haber acertado tanto o más por puro azar.
Un acierto aislado NO es evidencia de nada: con cientos de boletos y modelos, algunos aciertan de sobra por azar.
"""
import json
import math

import numpy as np
import pandas as pd
from scipy import stats

import audit_db
import games_spec as gs

VERDE = "background-color: #1b5e20; color: #ffffff"
AMARILLO = "background-color: #fff59d; color: #000000"


def comparar(sp, predicho, real):
    """
    Compara un boleto contra el sorteo real. Subconjunto: aciertos = números en común. Posicional: coincidencias
    posición a posición. Devuelve dict con aciertos, de, esperado_azar, p_azar (P[X>=aciertos]), diff_min, mascara
    (qué elementos del boleto acertaron), estado (EXACTO / CERCANO / SIN_ACIERTO_RELEVANTE).
    """
    sp = gs.spec(sp)
    p = [int(x) for x in predicho]
    r = [int(x) for x in real]
    if sp.tipo == "subset":
        sr = set(r)
        mascara = [x in sr for x in p]
        a = int(sum(mascara))
        n = sp.n
        esperado = n * n / sp.V
        p_azar = float(stats.hypergeom.sf(a - 1, sp.V, n, n)) if a > 0 else 1.0
        diff = int(min(abs(x - y) for x in p for y in r))
    else:
        if len(p) != len(r):
            raise ValueError("longitudes distintas entre boleto y sorteo")
        mascara = [x == y for x, y in zip(p, r)]
        a = int(sum(mascara))
        n = sp.n
        esperado = n / sp.V
        p_azar = float(stats.binom.sf(a - 1, n, 1.0 / sp.V)) if a > 0 else 1.0
        diff = int(min(abs(x - y) for x, y in zip(p, r)))
    exacto = a == n
    cercano = (not exacto) and a >= max(2, math.ceil(0.6 * n))
    return {"aciertos": a, "de": n, "esperado_azar": round(esperado, 3), "p_azar": p_azar, "diff_min": diff,
            "mascara": mascara, "estado": "EXACTO" if exacto else ("CERCANO" if cercano else "SIN_ACIERTO_RELEVANTE")}


def sorteo_real(draws, sp, concurso, sesion=None):
    """Valores del sorteo `concurso` (o None si todavía no está en el CSV)."""
    sp = gs.spec(sp)
    d = draws[draws["concurso"] == int(concurso)]
    if sesion is not None and "sesion" in d.columns and len(d[d["sesion"] == sesion]):
        d = d[d["sesion"] == sesion]
    if not len(d):
        return None
    return [int(x) for x in gs.valores(d.iloc[[0]], sp)[0]]


def cruzar(db, data_dir="Data", juego=None, run_id=None, modelo=None, solo_sorteados=True):
    """
    DataFrame con una fila por predicción de modelo (fuente 'modelo') y por boleto de cobertura (fuente 'cobertura')
    cuyo concurso objetivo ya ocurrió. Columnas: juego, run_id, fuente, modelo, concurso, boleto, real, aciertos, de,
    esperado_azar, p_azar, diff_min, estado, sorteado, mascara.
    """
    juegos = [juego] if juego else list(gs.GAMES)
    filas = []
    for j in juegos:
        sp = gs.spec(j)
        try:
            draws = gs.cargar_sorteos(sp, data_dir)
        except Exception:
            draws = None
        regs = []
        for p in audit_db.predicciones_juego(j, False, db):
            regs.append(("modelo", p["run_id"], p["modelo"], p["concurso_objetivo"], json.loads(p["ticket_json"]), p.get("sesion"), p.get("ts")))
        c5 = audit_db.leer_capa5(None, j, db)
        for _, r in c5.iterrows():
            if pd.notna(r["concurso_objetivo"]):
                regs.append(("cobertura", r["run_id"], r["origen"], int(r["concurso_objetivo"]), json.loads(r["boleto_json"]), None, r["ts"]))
        for fuente, rid, mod, conc, bol, ses, ts in regs:
            if run_id and rid != run_id:
                continue
            if modelo and modelo not in str(mod):
                continue
            real = sorteo_real(draws, sp, conc, ses) if draws is not None else None
            fila = {"juego": j, "ts": ts, "run_id": rid, "fuente": fuente, "modelo": mod, "concurso": int(conc),
                    "boleto": " ".join(map(str, bol)), "real": " ".join(map(str, real)) if real else "", "sorteado": real is not None}
            if real:
                c = comparar(sp, bol, real)
                fila.update(c)
            else:
                fila.update({"aciertos": np.nan, "de": sp.n, "esperado_azar": np.nan, "p_azar": np.nan,
                             "diff_min": np.nan, "mascara": None, "estado": "PENDIENTE"})
            filas.append(fila)
    df = pd.DataFrame(filas)
    if solo_sorteados and len(df):
        df = df[df["sorteado"]]
    return df.reset_index(drop=True)


def resumen_azar(df):
    """Por juego y fuente: aciertos medios observados vs esperados por azar (para no sobreinterpretar un acierto)."""
    if df is None or not len(df) or "aciertos" not in df:
        return pd.DataFrame()
    d = df.dropna(subset=["aciertos"])
    if not len(d):
        return pd.DataFrame()
    g = d.groupby(["juego", "fuente"]).agg(boletos=("aciertos", "size"), aciertos_medios=("aciertos", "mean"),
                                           esperado_azar=("esperado_azar", "mean"), mejor=("aciertos", "max"))
    return g.round(3).reset_index()


def estilo(df):
    """Styler: fila VERDE (#1b5e20 sobre blanco) si el boleto es exacto, amarillo suave si fue cercano."""
    def f(fila):
        if fila.get("estado") == "EXACTO":
            return [VERDE] * len(fila)
        if fila.get("estado") == "CERCANO":
            return [AMARILLO] * len(fila)
        return [""] * len(fila)
    cols = [c for c in df.columns if c != "mascara"]
    return df[cols].style.apply(f, axis=1)


def boleto_html(boleto, mascara):
    """Boleto con cada número acertado en VERDE (#1b5e20 / blanco)."""
    partes = []
    for v, ok in zip(boleto, mascara):
        est = "background-color:#1b5e20;color:#ffffff;" if ok else "background-color:#eee;color:#111;"
        partes.append(f"<span style='{est}padding:2px 6px;margin:1px;border-radius:4px;font-weight:700'>{v}</span>")
    return " ".join(partes)
