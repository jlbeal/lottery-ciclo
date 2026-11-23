#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forense_investigacion.py - Orquestador de la investigación forense 4.0. No duplica motores: encadena los existentes.

Flujo (cada paso con aislamiento de errores; un módulo roto nunca tumba el resto, y queda registrado):
  1 integridad (duplicados/huecos/fechas) + orden de extracción + reglas históricas (política de mezcla)
  2 descubrimiento: Signal Discovery 3.0 (scan, CRT, EVT, Bayes jerárquico, Ising, TDA, wavelets, Fisher-Rao, KernelCPD...)
  3 confirmación: réplica INDEPENDIENTE (otra semilla, más B) de lo que el piloto marcó (protocolo adaptativo)
  4 atribución a factores (sesión, época, día, máquina, conjunto, operador) con regla de confusión
  5 forense físico (solo con datos reales; si no, PENDIENTE_DE_INSTRUMENTACION)
  6 controles negativos y potencia medidos con el MISMO pipeline
  7 clasificación en 8 niveles (nunca "fraude") y reporte
"""
import json
import time

import numpy as np
import pandas as pd

import games_spec as gs
import config_forense as cf
import integridad_datos as idt


def _guardar(db, run_id, juego, perfil, resumen, md, cfg):
    if not db:
        return
    import audit_db
    audit_db.init_db(db)
    with audit_db.conectar(db) as con:
        con.execute("INSERT INTO forense_resultados(run_id,ts,juego,perfil,resumen_json,reporte_md,config_json) VALUES(?,?,?,?,?,?,?)",
                    (run_id, audit_db._ts(), juego, perfil, audit_db._j(resumen), md, audit_db._j(cfg)))


def _cfg_sd_ligero(cf_sd, B):
    c = dict(cf_sd)
    c.update({"B": B, "B_modulos": B})
    return c


def control_negativo(sp, N, reps, B, seed, cfg_sd, alpha=0.05):
    """Corre el pipeline de descubrimiento sobre `reps` historiales nulos exactos. Devuelve tasas con IC de Clopper-Pearson."""
    import signal_discovery as sd
    from mc_adaptativo import ic_clopper_pearson
    sp = gs.spec(sp)
    fw = ex = 0
    for r in range(reps):
        d = gs.simular_sorteos(sp.clave, N, seed=900_000 + seed + r)
        t = sd.correr_signal_discovery(d, sp, cfg=_cfg_sd_ligero(cfg_sd, B), seed=seed + r)["hallazgos"]
        pr = t[t["primaria"]] if len(t) else t
        fw += int(len(pr) and (pr["estado"].isin(["EXPLORATORIA_PENDIENTE", "INESTABLE", "CONFIRMADA_PROSPECTIVA"])).any())
        ex += int(len(pr) and (pr["p_mc"] < alpha).any())
    lo, hi = ic_clopper_pearson(fw, reps)
    return {"reps": reps, "N": N, "B": B, "tasa_falso_positivo_ajustado": fw / reps, "IC95": (round(lo, 3), round(hi, 3)),
            "tasa_alguna_p_cruda_menor_alpha": ex / reps, "alpha": alpha,
            "nota": "Falso positivo ajustado = algún estadístico primario sobrevive a BH en un historial SIN sesgo."}


def potencia_sembrada(sp, efectos, reps, N, B, seed, cfg_sd):
    """Potencia medida: bola 'sesgada' con multiplicador `efecto` desde el inicio, mismo pipeline. Solo juegos subset."""
    import simulador_escenarios as se
    from mc_adaptativo import ic_clopper_pearson
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        return {"estado": "NO_APLICA", "motivo": "el sesgo sembrado de bola solo se define para juegos subset; use los escenarios"}
    filas = []
    for f in efectos:
        h = 0
        for r in range(reps):
            g = se.generar("sesgo_leve_bola", juego=sp.clave, N=N, seed=seed + r + int(f * 1000), intensidad=float(f))
            det, _, _ = se._detectar_sesgo(g["draws"], sp, B, seed + r, cfg_sd)
            h += det
        lo, hi = ic_clopper_pearson(h, reps)
        filas.append({"efecto": float(f), "potencia": h / reps, "IC95": (round(lo, 3), round(hi, 3)), "reps": reps})
    return {"estado": "MEDIDA", "N": N, "B": B, "curva": filas}


def _confirmar(draws, sp, cfg, hall, cfg_sd, seed, progreso=None):
    """Réplica independiente de los primarios con p piloto < umbral: otra semilla (réplicas nuevas) y B mayor."""
    import signal_discovery as sd
    mc = cfg["monte_carlo"]
    if not mc["precision_adaptativa"] or hall is None or not len(hall):
        return {}, {"ejecutada": False}
    pr = hall[hall["primaria"] & (hall["p_mc"] < mc["umbral_piloto"])]
    if not len(pr):
        return {}, {"ejecutada": False, "motivo": "ningún primario con p piloto < umbral"}
    B2 = int(mc["B_confirmacion"])
    r2 = sd.correr_signal_discovery(draws, sp, cfg=_cfg_sd_ligero(cfg_sd, B2), seed=seed + 7_777, progreso=progreso)
    h2 = r2["hallazgos"]
    pc = {(r["modulo"], r["prueba"]): float(r["p_mc"]) for _, r in h2.iterrows() if r.get("primaria")}
    return pc, {"ejecutada": True, "B": B2, "candidatos": int(len(pr)), "semilla": seed + 7_777}


def investigar(draws, sp, cfg=None, perfil=None, db=None, run_id="", seed=None, progreso=None, carpeta_registros="registros_forense",
               registros=None, ruta_archivo=None, fuente="", tipo_archivo="oficial", hipotesis_lab=0):
    """Investigación forense completa de un juego. `hipotesis_lab`>0: corre el laboratorio de hipótesis alternativas (5.0) sobre los N
    candidatos más fuertes del motor. `cfg`: dict de config_forense.cargar_config_forense (o None = defaults del perfil)."""
    t0 = time.time()
    sp = gs.spec(sp)
    cfg = cfg or cf.cargar_config_forense(None, perfil)
    perfil = cfg["perfil"]
    seed = int(cfg["forensic_statistics"]["seed"] if seed is None else seed)
    alpha = float(cfg["forensic_statistics"]["alpha"])
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    res = {"juego": sp.clave, "perfil": perfil, "run_id": run_id, "seed": seed, "alpha": alpha, "N_entrada": int(len(draws)),
           "errores": [], "tiempos": {}, "config": cfg}

    def paso(nombre, f, frac=None):
        t = time.time()
        try:
            r = f()
        except Exception as e:
            res["errores"].append({"modulo": nombre, "error": f"{type(e).__name__}: {e}"})
            r = None
        res["tiempos"][nombre] = round(time.time() - t, 2)
        if progreso and frac is not None:
            progreso(frac, f"{sp.clave}: {nombre}")
        return r

    di, hr = cfg["data_integrity"], cfg["historical_rules"]
    # 1. integridad ------------------------------------------------------------------------
    integ = paso("integridad", lambda: idt.diagnosticar_integridad(draws, sp, di["tolerancia_hueco_concursos"]), 0.03) or {}
    res["integridad"] = integ
    res["orden"] = paso("orden_extraccion", lambda: idt.diagnosticar_orden(draws, sp), 0.05)
    if ruta_archivo and di["hash_sha256"] and db:
        res["archivo"] = paso("hash_archivo", lambda: idt.registrar_archivo(ruta_archivo, sp.clave, fuente, tipo_archivo, db=db))
    d_uso, info_reglas = draws, None
    try:
        d_uso, info_reglas = idt.segmentar_por_reglas(draws, sp, politica=hr["politica_mezcla"])
    except idt.ErrorReglas as e:
        res["errores"].append({"modulo": "reglas_historicas", "error": str(e)})
        res["bloqueado"] = "Datos de reglas distintas mezclados (política 'rechazar'): recorte la serie a la era vigente o cambie politica_mezcla."
        res["reglas"] = {"mezcla": True, "politica": hr["politica_mezcla"]}
        res["nivel_global"] = "NORMAL"
        res["clasificacion"] = []
        res["duracion_s"] = round(time.time() - t0, 1)
        return res
    res["reglas"] = info_reglas
    res["N_usado"] = int(len(d_uso))
    ok_integ = bool(integ.get("ok", True))
    # 2. descubrimiento -------------------------------------------------------------------
    import signal_discovery as sd
    cfg_sd = cf.a_cfg_signal_discovery(cfg)
    sdres = paso("descubrimiento", lambda: sd.correr_signal_discovery(d_uso, sp, cfg=cfg_sd, db=db, run_id=run_id, seed=seed,
                                                                     progreso=None), 0.35)
    hall = sdres["hallazgos"] if sdres else None
    res["descubrimiento"] = ({"hallazgos": hall, "preguntas": sdres.get("preguntas"), "advertencias": sdres.get("advertencias", []),
                              "errores_modulos": sdres.get("errores", [])} if sdres else None)
    # 3. confirmación ---------------------------------------------------------------------
    pc, info_conf = ({}, {"ejecutada": False})
    if hall is not None:
        out = paso("confirmacion", lambda: _confirmar(d_uso, sp, cfg, hall, cfg_sd, seed), 0.5)
        if out:
            pc, info_conf = out
    res["confirmacion"] = info_conf
    if hall is not None and len(hall):
        hall = hall.copy()
        hall["p_confirmado"] = [pc.get((r["modulo"], r["prueba"]), np.nan) for _, r in hall.iterrows()]
        res["descubrimiento"]["hallazgos"] = hall
    # 4. atribución -----------------------------------------------------------------------
    ba = cfg["bias_attribution"]
    if ba["activar"]:
        import atribucion_sesgo as ab
        regs = dict(registros or {})
        import os
        for nom, clave in (("maquina", cfg["machine_registry"]["archivo"]), ("conjunto", cfg["ball_set_registry"]["archivo"]),
                           ("operador", cfg["ball_set_registry"]["archivo_operadores"])):
            if nom not in regs:
                r_ = ab.cargar_registro(clave if os.path.isabs(clave) or os.path.exists(clave) else os.path.join(carpeta_registros, os.path.basename(clave)), sp.clave)
                if r_ is not None:
                    regs[nom] = r_
        res["atribucion"] = paso("atribucion", lambda: ab.atribuir(d_uso, sp, ba, registros=regs, seed=seed, alpha=alpha), 0.6)
        # 5.0: atribución INDEPENDIENTE por hallazgo del motor (cada candidato explica su propio evento; nada se hereda del análisis global)
        tm = ((res.get("descubrimiento") or {}).get("motor") or {}).get("tabla")
        res["atribucion_hallazgos"] = paso("atribucion_por_hallazgo",
                                           lambda: ab.atribuciones_para_motor(d_uso, sp, tm, ba, regs, seed, alpha=alpha), 0.62) or {}
        # 5.0: atribución de los hallazgos omnibus (EVT, Ising, geometría, wavelet, TDA, KernelCPD, CRT) por re-prueba estratificada
        hall_o = (res.get("descubrimiento") or {}).get("hallazgos")
        res["atribucion_omnibus"] = paso("atribucion_omnibus",
                                         lambda: ab.atribuciones_para_modulos(d_uso, sp, hall_o, ba, regs, seed, alpha=alpha), 0.64) or {}
    if hipotesis_lab:
        import forensic_hypothesis_lab as fhl
        tmh = ((res.get("descubrimiento") or {}).get("motor") or {}).get("tabla")
        regs_h = dict(registros or {})
        res["laboratorio_hipotesis"] = paso("laboratorio_hipotesis", lambda: fhl.investigar_candidatos(
            d_uso, sp, tmh, regs_h or None, max_hallazgos=int(hipotesis_lab), seed=seed, run_id=run_id, db=db), 0.66) or []
    # 5. físico ---------------------------------------------------------------------------
    pf = cfg["physical_forensics"]
    if pf["activar"]:
        import forense_fisico as ff
        res["fisico"] = paso("fisico", lambda: ff.forense_fisico(d_uso, sp, pf, carpeta=carpeta_registros, seed=seed), 0.7)
    # 6. controles negativos y potencia ---------------------------------------------------
    n_ctrl = min(len(d_uso), 800)
    B_ctrl = cfg["monte_carlo"]["B_descubrimiento"]
    nc = cfg["negative_controls"]
    if nc["activar"]:
        res["control_negativo"] = paso("control_negativo", lambda: control_negativo(sp, n_ctrl, nc["reps"], B_ctrl, seed, cfg_sd, alpha), 0.85)
        cn = res["control_negativo"]
        if cn and cn["tasa_falso_positivo_ajustado"] > nc["tolerancia_fwer"]:
            res.setdefault("advertencias", []).append(
                f"Control negativo: falso positivo observado {cn['tasa_falso_positivo_ajustado']:.2f} > tolerancia {nc['tolerancia_fwer']}; "
                "los hallazgos de esta corrida deben leerse con cautela.")
    pw = cfg["power_analysis"]
    if pw["activar"]:
        res["potencia"] = paso("potencia", lambda: potencia_sembrada(sp, pw["efectos"], pw["reps"], n_ctrl, B_ctrl, seed, cfg_sd), 0.95)
    # 7. clasificación --------------------------------------------------------------------
    import clasificacion_forense as cl
    ev_fis = None
    if res.get("fisico") and res["fisico"].get("activo"):
        ev_fis = (None if res["fisico"]["disponibilidad"]["mediciones"]["estado"] != "DISPONIBLE" else
                  bool(any(x.get("p_holm", 1) < alpha for x in res["fisico"]["bolas"].get("resultados", []))))
    hall_c = res["descubrimiento"]["hallazgos"] if res.get("descubrimiento") else None
    tm_c = ((res.get("descubrimiento") or {}).get("motor") or {}).get("tabla")
    cls = (cl.clasificar_hallazgos(hall_c, res.get("atribucion"), ok_integ, alpha, ev_fis, res.get("atribucion_omnibus"))
           + cl.clasificar_motor(tm_c, res.get("atribucion_hallazgos"), ok_integ, alpha, ev_fis)
           + cl.clasificar_factores(res.get("atribucion"), ok_integ, alpha, ev_fis))
    res["clasificacion"] = cls
    res["nivel_global"] = cl.nivel_global(cls)
    res["veredicto_maestro"] = cl.veredicto_maestro(cls, run_id=run_id, integridad=ok_integ, fisico=ev_fis, alpha=alpha)
    res["duracion_s"] = round(time.time() - t0, 1)
    if progreso:
        progreso(1.0, f"{sp.clave}: listo")
    return res


def resumen_json(res):
    """Versión serializable (sin DataFrames) para SQLite/JSON."""
    def conv(o):
        if isinstance(o, pd.DataFrame):
            return o.to_dict("records")
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    return json.loads(json.dumps(res, default=conv, allow_nan=True).replace("NaN", "null"))


def investigar_y_guardar(draws, sp, **kw):
    import reporte_forense as rf
    res = investigar(draws, sp, **kw)
    md = rf.generar_reporte(res)
    res["reporte_md"] = md
    if kw.get("db"):
        try:
            import audit_db
            audit_db.registrar_paso(res["run_id"], res["juego"], "forense_4_0", "COMPLETA" if not res["errores"] else "ERROR",
                                    int(draws["concurso"].max()), f"nivel {res['nivel_global']}", ruta=kw["db"])
        except Exception:
            pass
    _guardar(kw.get("db"), res["run_id"], res["juego"], res["perfil"], {k: v for k, v in resumen_json(res).items() if k not in ("config", "reporte_md")},
             md, res["config"])
    return res
