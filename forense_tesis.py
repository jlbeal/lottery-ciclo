#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forense_tesis.py - Orquestador de la batería forense 2.0-thesis (Capas 1-2): NIST SP800-22, Dieharder escalado,
información, física estadística, regímenes y cambio estructural, con control de multiplicidad sobre TODA la batería.

Regla de decisión (multiplicidad.clasificar_evidencia): Benjamini-Hochberg (y Benjamini-Yekutieli como robustez bajo
dependencia arbitraria) conjuntamente sobre los m p-valores de la batería; la evidencia se clasifica por la proporción de
rechazos R/m: R=0 compatible con azar; 0<R/m<5% débil; 5-15% moderada; >15% fuerte. Además FDR jerárquico por
familia. NUNCA se rechaza aleatoriedad con reglas del tipo "fallan >= k pruebas". Los resultados son evidencia de
desviación respecto al mecanismo nulo bajo estas pruebas y periodos, no afirmaciones de fraude.

Los p que entran a la batería son: NIST -> p_final (p calibrado contra el nulo físico exacto por GPD/empírico; el analítico se conserva solo como referencia); Dieharder -> p2; información y física
-> p por permutación/MC; regímenes -> p MC cuando B>0 (si no, se excluyen y se avisa); cambio estructural -> p del
supremo del LRT. Pruebas sin p válido (flujo corto, B insuficiente) quedan fuera de m y listadas en `excluidas`.
"""
import numpy as np
import pandas as pd

import dieharder_py as dh
import fisica_estadistica as fe
import games_spec as gs
import info_teoria as it
import multiplicidad as mu
import nist_sp800_22 as ns
import regimenes as rg


def _get(cfg, *ks, default=None):
    x = cfg
    for k in ks:
        if not isinstance(x, dict) or k not in x:
            return default
        x = x[k]
    return x


def correr_forense_tesis(draws, sp, cfg, draws_por_juego=None, rankings=None, progreso=None, db=None):
    """
    Corre la batería completa para un juego. Cualquier familia que falle se registra y NO detiene el lote (aparece en
    `errores`). Devuelve dict: bateria (DataFrame con q_BH, q_BY, rechaza_BH, rechaza_jerarquico), clasificacion_BH/BY,
    tablas por familia, cambio (confirmar_cambio), excluidas (pruebas sin p) y errores.
    """
    sp = gs.spec(sp)
    seed = int(cfg.get("seed", 0))
    disp = _get(cfg, "nulo_fisico", "dispositivo", default="auto")
    q = float(_get(cfg, "significancia", "fdr_q", default=0.05))
    errores, tablas, filas = [], {}, []

    def paso(nombre, f, frac):
        try:
            r = f()
            if progreso:
                progreso(frac, f"{sp.clave}: {nombre}")
            return r
        except Exception as e:                                   # nunca ocultar: queda en `errores`
            errores.append({"paso": nombre, "error": f"{type(e).__name__}: {e}"})
            if db:
                import audit_db
                audit_db.log_error(f"forense_tesis:{sp.clave}:{nombre}", e, db, mostrar=False)
            return None

    nc = cfg.get("nist_sp800_22", {})
    if nc.get("activar", True):
        df = paso("nist_sp800_22", lambda: ns.correr_nist(
            draws, sp, nc.get("codificacion", "paridad"), int(nc.get("B_mc", 200)), seed, disp,
            bloques=tuple(nc.get("bloques", (128, 256, 512))), n_plantillas=int(nc.get("plantillas", 4))), 0.2)
        if df is not None:
            tablas["nist"] = df
            for _, r in df.iterrows():
                filas.append({"prueba": "NIST_" + r["prueba"], "familia": "nist_sp800_22",
                              "p_value": r["p_final"] if np.isfinite(r["p_final"]) else np.nan,
                              "nota": r["nota"] or r["metodo_p"]})
    dc = cfg.get("dieharder", {})
    if dc.get("activar", True):
        df = paso("dieharder", lambda: dh.correr_dieharder(draws, sp, dc.get("codificacion", "paridad"),
                                                           max(19, int(dc.get("B_mc", 200))), seed, disp), 0.35)
        if df is not None:
            tablas["dieharder"] = df
            for _, r in df.iterrows():
                filas.append({"prueba": "DIEHARDER_" + r["prueba"], "familia": "dieharder", "p_value": r["p2"],
                              "nota": r["nota"]})
    fc = cfg.get("forense", {})
    dep = fc.get("dependencia", {})
    ent = fc.get("entropia", {})
    df = paso("informacion", lambda: it.correr_info(
        draws, sp, B_nula=int(fc.get("B", 100)) * 3, B_perm=int(_get(fc, "bootstrap", "B", default=2000)), seed=seed,
        q=int(dep.get("cuantiles", 4)), lags_mi=tuple(dep.get("mi_lags", (1, 2, 3, 5, 10, 20, 50))),
        lags_te=tuple(dep.get("te_lags", (1, 2, 3, 5))), renyi=tuple(ent.get("renyi", (0.5, 2, 3))),
        ordenes_pe=tuple(ent.get("permutacional", (3, 4, 5, 6))), dispositivo=disp), 0.5)
    if df is not None:
        tablas["info"] = df
        filas += [{"prueba": "INFO_" + r["prueba"], "familia": r["familia"], "p_value": r["p_value"],
                   "nota": r.get("nota", "")} for _, r in df.iterrows()]
    if draws_por_juego:                                           # TE entre juegos que comparten calendario
        pares = [(a, b) for a in draws_por_juego for b in draws_por_juego if a != b and sp.clave in (a, b)]
        te = []
        for a, b in pares:
            r = paso(f"TE_{a}->{b}", lambda a=a, b=b: it.te_entre_juegos(
                draws_por_juego, a, b, tuple(dep.get("te_lags", (1, 2, 3, 5))), int(dep.get("cuantiles", 4)),
                int(_get(fc, "bootstrap", "B", default=2000)), seed), 0.55)
            te += r or []
        if te:
            tablas["te_juegos"] = pd.DataFrame(te)
            filas += [{"prueba": r["prueba"], "familia": r["familia"], "p_value": r["p_value"],
                       "nota": r["nota"]} for r in te]
    pc = cfg.get("fisica_estadistica", {})
    if pc.get("activar", True):
        df = paso("fisica_estadistica", lambda: fe.correr_fisica(draws, sp, int(pc.get("B", 100)), seed, rankings,
                                                                 bool(pc.get("trios", True))), 0.65)
        if df is not None:
            tablas["fisica"] = df
            filas += [{"prueba": "FISICA_" + r["prueba"], "familia": r["familia"], "p_value": r["p_value"],
                       "nota": r.get("nota", "")} for _, r in df.iterrows()]
    rc = cfg.get("regimenes", {})
    vals = gs.valores(draws, sp)
    zs = rg.series_z(vals, sp)
    reg = []
    for s, zz in zs.items():
        nul = None
        nB = int(rc.get("garch_B", 50))
        if nB >= 19:
            lotes = __import__("nulo_fisico").generar_lotes(sp, nB, len(vals), seed=seed + 7, dispositivo=disp)
            nul = [rg.series_z(lotes[b], sp)[s] for b in range(nB)]
        reg += paso(f"garch_{s}", lambda zz=zz, s=s, nul=nul: rg.prueba_garch(zz, s, nul), 0.75) or []
    reg += paso("markov_switching_hsmm", lambda: rg.tabla_regimenes(
        draws, sp, int(rc.get("B_ms", 20)), int(rc.get("B_hsmm", 0)), seed, ("suma",), disp), 0.85) or []
    cd = fc.get("change_detection", {})
    cambio = paso("cambio_estructural", lambda: rg.confirmar_cambio(
        draws, sp, alpha=float(_get(cfg, "significancia", "alpha_global", default=0.05)),
        tol=int(cd.get("tolerancia_sorteos", 150)), seed=seed, dispositivo=disp), 0.95)
    if cambio is not None:
        reg += rg.tabla_cambio(cambio)
    if reg:
        tablas["regimenes"] = pd.DataFrame(reg)
        filas += [{"prueba": "REG_" + r["prueba"], "familia": r["familia"], "p_value": r["p_value"],
                   "nota": r.get("nota", "")} for r in reg]

    c3 = cfg.get("capa3", {})
    if c3.get("activar", True):
        import anomalias as an
        r3 = paso("capa3", lambda: an.correr_capa3(draws, sp, int(c3.get("B", 100)), seed, int(c3.get("n_cal", 20000)), disp, q), 0.97)
        if r3 is not None:
            errores += [{"paso": "capa3:" + e["paso"], "error": e["error"]} for e in r3["errores"]]
            tablas.update({f"capa3_{k}": v for k, v in r3["tablas"].items()})
            filas += [{"prueba": "C3_" + f["prueba"], "familia": f["familia"], "p_value": f["p_value"], "nota": f["nota"]}
                      for f in r3["filas"]]
    bat = pd.DataFrame(filas, columns=["prueba", "familia", "p_value", "nota"])
    ok = bat["p_value"].notna()
    excl = bat[~ok].copy()
    bat = bat[ok].reset_index(drop=True)
    cBH = mu.clasificar_evidencia(bat["p_value"].to_numpy(), q, "BH")
    cBY = mu.clasificar_evidencia(bat["p_value"].to_numpy(), q, "BY")
    bat["q_BH"], bat["q_BY"] = cBH["q"], cBY["q"]
    bat["rechaza_BH"], bat["rechaza_BY"] = bat["q_BH"] <= q, bat["q_BY"] <= q
    bat["juego"] = sp.clave
    jer = mu.fdr_jerarquico(bat, ["juego", "familia"], "p_value", q)
    bat["rechaza_jerarquico"] = jer["rechaza_jerarquico"].to_numpy()
    return {"juego": sp.clave, "bateria": bat, "excluidas": excl, "clasificacion_BH": {k: v for k, v in cBH.items() if k != "q"},
            "clasificacion_BY": {k: v for k, v in cBY.items() if k != "q"}, "tablas": tablas, "cambio": cambio,
            "errores": errores, "texto": cBH["texto"]}
