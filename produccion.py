#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
produccion.py - Pronóstico diario con modelos GUARDADOS y reentrenamiento solo cuando toca.

Separa dos cosas que el backtest mezcla:
  * AUDITORÍA (backtest walk-forward): reentrena siempre, por diseño (prueba honesta); es cara y se corre aparte.
  * PRODUCCIÓN (este módulo): un modelo por (juego, modelo) guardado en <modelos_dir>/produccion/<juego>/.
    Cada vez que se pide "entrenar":
       - si han salido menos de `periodo` sorteos nuevos desde su último entrenamiento -> NO se reentrena: se carga
         el guardado y solo se predice el sorteo N+1 (segundos);
       - si ya toca (o nunca se entrenó, o cambió la configuración que afecta a los rasgos) -> se reentrena;
       - `modo="forzar"` reentrena todo (en la interfaz solo se llega ahí tras una confirmación).
    Periodo por defecto = `modelos.refit_cada` (100 sorteos): es el ritmo con el que se VALIDÓ cada modelo en el
    backtest, así que producción reentrena con la misma cadencia que se evaluó. Se puede sobrescribir por juego o
    por modelo en config.yaml -> produccion.
Las predicciones N+1 se registran en la misma base (gate="PRODUCCION") y las evalúa el Meta-Evaluador como siempre.
El Ensamble_LBFGS no se produce aquí (sus pesos salen del backtest).
"""
import json
import os
import time

import numpy as np
import pandas as pd

import audit_db
import games_spec as gs
import meta_evaluator as me
import models_forensic as mf

REGISTRO = "registro.json"


def _carpeta(cfg):
    return os.path.join(cfg.get("modelos_dir", "modelos_entrenados"), "produccion")


def cargar_registro(cfg):
    ruta = os.path.join(_carpeta(cfg), REGISTRO)
    try:
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def guardar_registro(cfg, reg):
    os.makedirs(_carpeta(cfg), exist_ok=True)
    ruta = os.path.join(_carpeta(cfg), REGISTRO)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=1)
    os.replace(tmp, ruta)


def periodo(cfg, juego, modelo):
    """Sorteos nuevos que deben pasar antes de reentrenar. Prioridad: por_modelo > por_juego > global > refit_cada."""
    p = cfg.get("produccion", {})
    for dic, clave in ((p.get("por_modelo", {}), modelo), (p.get("por_juego", {}), juego)):
        if dic and clave in dic and int(dic[clave]) > 0:
            return int(dic[clave])
    if int(p.get("periodo_sorteos", 0) or 0) > 0:
        return int(p["periodo_sorteos"])
    return int(cfg["modelos"]["refit_cada"])


def _firma(cfg):
    """Lo que, si cambia, invalida un modelo guardado (cambia la forma de los rasgos o la ventana de entrenamiento)."""
    return {"avanzadas": bool(cfg.get("gpu_y_avanzado", {}).get("features_avanzadas", False)),
            "ventana": int(cfg["modelos"]["ventana"])}


def _nombres(cfg, sp, nombres=None):
    import lottery_master as lm
    nom = nombres if nombres is not None else lm.resolver_conjunto(cfg["modelos"]["conjunto"])
    ok, no = mf.construir_zoo(sp, nom)
    ok.pop("Uniforme", None)
    return ok, no


def _estado(reg_ent, N, per, firma, existe):
    if reg_ent is None or not existe:
        return "NUNCA ENTRENADO", None
    nuevos = N - int(reg_ent["N"])
    if reg_ent.get("firma") != firma:
        return "CONFIG CAMBIÓ", nuevos
    return ("TOCA" if nuevos >= per else "AL DÍA"), nuevos


def plan(cfg, juegos, nombres=None, draws_por_juego=None):
    """Tabla de qué modelo toca reentrenar. No entrena nada. Columnas: juego, modelo, entrenado_en_N, N_actual,
    sorteos_nuevos, periodo, faltan, estado."""
    reg, filas = cargar_registro(cfg), []
    firma = _firma(cfg)
    for j in juegos:
        sp = gs.spec(j)
        d = (draws_por_juego or {}).get(sp.clave)
        if d is None:
            d = gs.cargar_sorteos(sp, cfg["data_dir"])
        N = len(d)
        ok, _ = _nombres(cfg, sp, nombres)
        for nom in ok:
            ent = reg.get(sp.clave, {}).get(nom)
            existe = bool(ent) and os.path.exists(os.path.join(_carpeta(cfg), sp.clave, ent.get("archivo", "")))
            per = periodo(cfg, sp.clave, nom)
            est, nuevos = _estado(ent, N, per, firma, existe)
            filas.append({"juego": sp.clave, "modelo": nom, "entrenado_en_N": ent["N"] if ent else None,
                          "N_actual": N, "sorteos_nuevos": nuevos, "periodo": per,
                          "faltan": (max(0, per - nuevos) if nuevos is not None and est == "AL DÍA" else 0),
                          "estado": est})
    return pd.DataFrame(filas, columns=["juego", "modelo", "entrenado_en_N", "N_actual", "sorteos_nuevos", "periodo",
                                        "faltan", "estado"])


def hay_algo_por_entrenar(df_plan):
    return bool((df_plan["estado"] != "AL DÍA").any()) if len(df_plan) else False


def _guardar_modelo(cfg, juego, nom, mod):
    import joblib
    d = os.path.join(_carpeta(cfg), juego)
    os.makedirs(d, exist_ok=True)
    if isinstance(mod, mf._KerasSeq):
        fn = f"{nom}.keras"
        mod.m.save(os.path.join(d, fn))
    else:
        fn = f"{nom}.joblib"
        if hasattr(mod, "a_cpu"):
            mod.a_cpu()
        joblib.dump(mod, os.path.join(d, fn))
    return fn


def _cargar_modelo(cfg, juego, fn):
    import lottery_master as lm
    return lm.cargar_modelo(os.path.join(_carpeta(cfg), juego, fn))


def ejecutar(cfg, juegos, nombres=None, modo="auto", run_id=None, draws_por_juego=None, progreso=None):
    """
    modo: "auto"   reentrena solo lo que toca (lo demás se carga y se predice);
          "forzar" reentrena todo;
          "nunca"  jamás entrena: solo predice con lo guardado (los que no existen se omiten y se reportan).
    Registra la predicción N+1 de cada modelo. Devuelve DataFrame: juego, modelo, accion (entrenado|cargado|omitido|
    error), seg, N, objetivo, detalle.
    """
    assert modo in ("auto", "forzar", "nunca"), modo
    import lottery_master as lm
    db = cfg["db"]
    run_id = run_id or audit_db.nuevo_run_id()
    audit_db.log_run(run_id, ",".join(juegos), "produccion:" + modo, cfg, audit_db.hash_codigo(lm.CODIGO), None, db)
    reg = cargar_registro(cfg)
    firma = _firma(cfg)
    gestor = lm.gestor_desde_cfg(cfg)
    mf.fijar_gestor(gestor)
    mf.activar_avanzadas(firma["avanzadas"])
    filas = []
    try:
        for ij, j in enumerate(juegos):
            sp = gs.spec(j)
            d = (draws_por_juego or {}).get(sp.clave)
            if d is None:
                d = gs.cargar_sorteos(sp, cfg["data_dir"])
            Y, S = gs.indicadores(d, sp), gs.sesion_codes(d, sp)
            ds = mf.construir_dataset(Y, S, sp)
            N = len(Y)
            obj, ses = me.concurso_objetivo(d), me.sesion_objetivo(d, sp)
            ya = {p["modelo"] for p in audit_db.predicciones_juego(sp.clave, False, db)
                  if p["concurso_objetivo"] == obj}
            ok, no = _nombres(cfg, sp, nombres)
            for nom, motivo in no.items():
                filas.append({"juego": sp.clave, "modelo": nom, "accion": "omitido", "seg": 0.0, "N": N,
                              "objetivo": obj, "detalle": motivo})
            regj = reg.setdefault(sp.clave, {})
            for k, (nom, cls) in enumerate(ok.items()):
                t0, et = time.time(), mf.etiqueta(nom, 0)
                ent = regj.get(nom)
                existe = bool(ent) and os.path.exists(os.path.join(_carpeta(cfg), sp.clave, ent.get("archivo", "")))
                est, _ = _estado(ent, N, periodo(cfg, sp.clave, nom), firma, existe)
                entrenar = (modo == "forzar") or (modo == "auto" and est != "AL DÍA")
                fila = {"juego": sp.clave, "modelo": nom, "N": N, "objetivo": obj, "detalle": ""}
                try:
                    if not entrenar and existe and est != "CONFIG CAMBIÓ":
                        try:
                            mod = _cargar_modelo(cfg, sp.clave, ent["archivo"])
                            fila["accion"] = "cargado"
                            fila["detalle"] = f"entrenado en N={ent['N']} ({N - ent['N']} sorteos nuevos)"
                        except Exception as e_load:
                            if modo != "auto":
                                raise
                            entrenar = True
                            fila["detalle"] = f"reentrenado tras error al cargar ({type(e_load).__name__})"
                    if entrenar:
                        lo = max(0, N - firma["ventana"])
                        mod = cls(sp, seed=0).fit(ds["F"][lo:N], ds["S"][lo:N], Y[lo:N])
                        fn = _guardar_modelo(cfg, sp.clave, nom, mod)
                        regj[nom] = {"N": N, "ultimo_concurso": int(d["concurso"].iloc[-1]), "archivo": fn,
                                     "fecha": time.strftime("%Y-%m-%dT%H:%M:%S"), "firma": firma,
                                     "seg_entrenar": round(time.time() - t0, 1)}
                        guardar_registro(cfg, reg)
                        fila["accion"] = "entrenado"
                    elif not fila.get("accion"):
                        fila["accion"] = "omitido"
                        fila["detalle"] = f"{est}: modo 'nunca' no entrena"
                        fila["seg"] = round(time.time() - t0, 2)
                        filas.append(fila)
                        continue
                    P = mf._norm_rows(mod.predict(ds["F"][N:N + 1], ds["S"][N:N + 1]), sp)[0]
                    if et not in ya:
                        audit_db.log_prediction(run_id, sp.clave, obj, ses, et, P, gs.boleto_desde_scores(sp, P, desempate="csprng"),
                                                "PRODUCCION", db)
                except Exception as e:
                    audit_db.log_error(f"produccion:{sp.clave}:{nom}", e, db)
                    fila["accion"], fila["detalle"] = "error", f"{type(e).__name__}: {e}"
                fila["seg"] = round(time.time() - t0, 2)
                filas.append(fila)
                if progreso:
                    progreso((ij + (k + 1) / max(1, len(ok))) / len(juegos), f"{sp.clave}: {nom} {fila['accion']}")
            if "Uniforme#s0" not in ya:                       # referencia para el Meta-Evaluador
                P = gs.uniforme_vector(sp)
                audit_db.log_prediction(run_id, sp.clave, obj, ses, "Uniforme#s0", P, gs.boleto_desde_scores(sp, P, desempate="csprng"),
                                        "PRODUCCION", db)
    finally:
        mf.activar_avanzadas(False)
    audit_db.log_run(run_id, ",".join(juegos), "produccion:" + modo, cfg, audit_db.hash_codigo(lm.CODIGO),
                     {"acciones": pd.Series([f["accion"] for f in filas]).value_counts().to_dict()}, db)
    for j in juegos:                                          # registro maestro común CLI/UI
        fj = [f for f in filas if f["juego"] == gs.spec(j).clave]
        err = sum(f["accion"] == "error" for f in fj)
        try:
            audit_db.registrar_paso(run_id, gs.spec(j).clave, "produccion", "ERROR" if fj and err == len(fj) else "COMPLETA",
                                    max((f["N"] for f in fj), default=None), f"{len(fj)} modelos, {err} con error", ruta=db)
        except Exception:
            pass
    return pd.DataFrame(filas, columns=["juego", "modelo", "accion", "seg", "N", "objetivo", "detalle"])
