#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
acciones.py - Operaciones del sistema ejecutables SIN terminal (Centro de Control del navegador, 4.1).

Cada acción es una función normal (sin Streamlit): la UI solo le pasa `progreso(fr, msg)` y `log(texto)`. Así se pueden probar
sin interfaz y usan EXACTAMENTE las mismas funciones que el CLI (mismo registro maestro en SQLite):
  actualizar_csvs  -> descargar_sorteos.verificar_y_actualizar_datos        (= --actualizar)
  reentrenar       -> lottery_master.correr_auditoria con cfg de --reentrenar (= --reentrenar)
  forense_sd       -> Signal Discovery 3.0 + Investigación Forense 4.0       (= --signal_discovery --forense_4_0)
  coberturas       -> wheeling.correr_todas (la UI inyecta su propia función)  (= coberturas de todos los juegos)
  verificar        -> evaluar_pendientes + cruce post-sorteo                  (= --evaluar)
"""
import copy
import json
import os
import time
import traceback

import audit_db
import games_spec as gs

ACCIONES = (
    ("actualizar_csvs", "📥 Actualizar CSVs Oficiales"),
    ("reentrenar", "🧠 Reentrenar Todos los Modelos (GPU/CPU)"),
    ("forense_sd", "🔬 Correr Auditoría Forense + Signal Discovery 3.0"),
    ("coberturas", "🚀 Correr Todas las Coberturas (Todos los Juegos)"),
    ("verificar", "✅ Verificar Resultados contra Sorteos Reales (Post-Sorteo)"),
)
PIPELINE = tuple(a for a, _ in ACCIONES)
# paso del registro maestro que cada acción deja completo (para "correr lo que falta")
PASO_A_ACCION = {"datos": "actualizar_csvs", "capa_1_nulo": "reentrenar", "capa_2_forense": "reentrenar", "capa_3_exploracion": "reentrenar",
                 "capa_4_prediccion": "reentrenar", "capa_5_economia_wheeling": "coberturas", "signal_discovery": "forense_sd",
                 "forense_4_0": "forense_sd", "produccion": "reentrenar", "verificacion": "verificar"}


def cfg_reentrenar(cfg):
    """Misma configuración que `lottery_master.py --reentrenar`."""
    c = copy.deepcopy(cfg)
    c["modelos"].update({"conjunto": "todos", "semillas": 3, "backtest_auto": True})
    c["persistir_modelos"] = True
    return c


def _noop(*a, **k):
    return None


def ejecutar_accion(nombre, cfg, juegos=None, progreso=None, log=None, contexto=None):
    """
    Ejecuta UNA acción y devuelve {accion, estado: OK|ERROR, seg, detalle, run_id, res}. Nunca lanza: el error queda en el
    resultado, en el log visible y en SQLite (error_logs).
    """
    import lottery_master as lm
    progreso, log = progreso or _noop, log or _noop
    contexto = contexto or {}
    juegos = list(juegos or cfg["juegos"])
    db = cfg["db"]
    audit_db.init_db(db)
    t0 = time.time()
    r = {"accion": nombre, "estado": "OK", "detalle": "", "run_id": None, "res": None}
    etiqueta = dict(ACCIONES).get(nombre, nombre)
    log(f"▶ {etiqueta} · juegos: {', '.join(juegos)}")
    try:
        if nombre == "actualizar_csvs":
            import descargar_sorteos as dl
            est = dl.verificar_y_actualizar_datos(juegos, True, cfg["data_dir"], db=db)
            for e in est:
                log(f"   {e['juego']}: {e['estado']} · último concurso {e.get('ultimo_concurso')} ({e.get('ultima_fecha')})")
            r["detalle"] = "; ".join(f"{e['juego']}={e['estado']}" for e in est)
            r["res"] = est
            progreso(1.0, "CSVs verificados")
        elif nombre == "reentrenar":
            run_id, res = lm.correr_auditoria(cfg_reentrenar(cfg), juegos, progreso)
            r.update(run_id=run_id, res=res, detalle=f"{len(res)} juegos reentrenados · run {run_id}")
            for j, x in res.items():
                log(f"   {j}: {str(x.get('veredicto', ''))[:200]}")
        elif nombre == "forense_sd":
            import config_forense as cff
            import forense_investigacion as fin
            import signal_discovery as sd
            carp_sd = os.path.join(cfg["salida_dir"], "signal_discovery")
            carp_f4 = os.path.join(cfg["salida_dir"], "forense_4_0")
            os.makedirs(carp_sd, exist_ok=True)
            os.makedirs(carp_f4, exist_ok=True)
            cf = cff.cargar_config_forense(cfg.get("config_forense", "config_forensic.yaml"), contexto.get("perfil_forense"))
            scfg = dict(cfg.get("signal_discovery", {}))
            niveles = {}
            for i, j in enumerate(juegos):
                d = gs.cargar_sorteos(j, cfg["data_dir"])
                f0 = i / len(juegos)
                sub = lambda fr, m, f0=f0, j=j: progreso(f0 + float(fr) / len(juegos) / 2, f"{j}: {m}")
                run_sd = audit_db.nuevo_run_id()
                s = sd.correr_signal_discovery(d, j, scfg, db=db, run_id=run_sd, seed=cfg["seed"], progreso=sub)
                s["hallazgos"].to_csv(os.path.join(carp_sd, f"{j}_hallazgos.csv"), index=False)
                log(f"   {j}: Signal Discovery 3.0 listo (run {run_sd}; {len(s['errores'])} módulos con error)")
                run_f4 = audit_db.nuevo_run_id()
                sub2 = lambda fr, m, f0=f0, j=j: progreso(f0 + (0.5 + float(fr) / 2) / len(juegos), f"{j}: {m}")
                x = fin.investigar_y_guardar(d, j, cfg=cf, db=db, run_id=run_f4, seed=cfg["seed"], progreso=sub2)
                with open(os.path.join(carp_f4, f"{j}_{run_f4}.md"), "w", encoding="utf-8") as f:
                    f.write(x["reporte_md"])
                with open(os.path.join(carp_f4, f"{j}_{run_f4}.json"), "w", encoding="utf-8") as f:
                    json.dump({k: v for k, v in fin.resumen_json(x).items() if k != "reporte_md"}, f, ensure_ascii=False, indent=1)
                niveles[j] = x["nivel_global"]
                log(f"   {j}: Forense 4.0 (run {run_f4}) → {x['nivel_global']}")
            r.update(run_id=None, res=niveles, detalle="; ".join(f"{j}={n}" for j, n in niveles.items()))
        elif nombre == "coberturas":
            fn = contexto.get("coberturas")
            if fn is None:
                raise RuntimeError("la acción 'coberturas' necesita contexto['coberturas'] (función que las calcula)")
            out = fn(juegos, contexto.get('run_id'))
            errs = [j for j, x in (out or {}).items() if "error" in x]
            r.update(res=out, detalle=f"{len(out or {}) - len(errs)} juegos con cobertura" + (f"; errores: {errs}" if errs else ""))
            if errs:
                r["estado"] = "ERROR"
        elif nombre == "verificar":
            import meta_evaluator as me
            import verificacion as ve
            n = 0
            for i, j in enumerate(juegos):
                d = gs.cargar_sorteos(j, cfg["data_dir"])
                ev = me.evaluar_pendientes(d, j, db)
                n += len(ev)
                audit_db.registrar_paso(audit_db.nuevo_run_id(), gs.spec(j).clave, "verificacion", "COMPLETA",
                                        int(d["concurso"].max()), f"{len(ev)} evaluadas", ruta=db)
                log(f"   {j}: {len(ev)} predicciones evaluadas")
                progreso((i + 1) / len(juegos), f"{j}: verificado")
            try:
                r["res"] = ve.cruzar(db, cfg["data_dir"], None, None, None, False)
            except Exception as e2:
                log(f"   (cruce post-sorteo sin datos: {type(e2).__name__}: {e2})")
            r["detalle"] = f"{n} predicciones evaluadas"
        else:
            raise ValueError(f"acción desconocida: {nombre}")
    except Exception as e:
        r["estado"] = "ERROR"
        r["detalle"] = f"{type(e).__name__}: {e}"
        audit_db.log_error(f"accion:{nombre}", e, db, mostrar=False)
        log(f"   ✖ {r['detalle']}")
        log(traceback.format_exc(limit=3))
    r["seg"] = round(time.time() - t0, 1)
    log(f"{'✔' if r['estado'] == 'OK' else '✖'} {etiqueta}: {r['estado']} en {r['seg']} s")
    return r


def ejecutar_pipeline(cfg, juegos=None, acciones=PIPELINE, progreso=None, log=None, contexto=None):
    """Pipeline completo: actualizar CSVs → reentrenar (capas 1-4) → forense + Signal Discovery → coberturas → verificar.
    Un paso que falla NO detiene a los demás. Devuelve {accion: resultado}."""
    progreso, log = progreso or _noop, log or _noop
    contexto = dict(contexto or {})
    out = {}
    for i, a in enumerate(acciones):
        base = i / len(acciones)
        sub = lambda fr, m, base=base: progreso(min(1.0, base + float(fr) / len(acciones)), m)
        out[a] = ejecutar_accion(a, cfg, juegos, sub, log, contexto)
        if a == "reentrenar" and out[a]["run_id"]:
            contexto["run_id"] = out[a]["run_id"]                    # SD/forense/coberturas cuelgan del mismo run_id
            contexto["res_reentrenar"] = out[a]["res"]
        progreso((i + 1) / len(acciones), dict(ACCIONES)[a])
    return out


def acciones_para_faltantes(faltantes_juego):
    """['capa_4_prediccion','signal_discovery'] -> ['reentrenar','forense_sd'] (orden del pipeline, sin repetir)."""
    nec = {PASO_A_ACCION[p] for p in faltantes_juego if p in PASO_A_ACCION}
    return [a for a in PIPELINE if a in nec]


# ==============================================================================================
# Tablero Maestro: filas a partir de audit_db.obtener_ultima_ejecucion_completa (sin Streamlit, probable por unittest)
# ==============================================================================================
import json as _json
import sqlite3 as _sqlite3

COLUMNAS_PASOS = (("capa_1_nulo", "Capa 1 Nulo"), ("capa_2_forense", "Capa 2 Forense/NIST"), ("capa_3_exploracion", "Capa 3 Anomalías"),
                  ("capa_4_prediccion", "Capa 4 Predicción"), ("capa_5_economia_wheeling", "Capa 5 Coberturas"),
                  ("signal_discovery", "Signal Discovery 3.0"))
# pestaña principal de detalle de cada paso (etiqueta EXACTA de st.tabs) y clave del selector de juego que se prefiltra
DESTINO_PASO = {
    "datos": ("1. Configurar y Ejecutar", None), "capa_1_nulo": ("4. Forense 2.0", "f2_juego"), "capa_2_forense": ("4. Forense 2.0", "f2_juego"),
    "capa_3_exploracion": ("4. Forense 2.0", "f2_juego"), "capa_4_prediccion": ("5. Evaluación Predictiva", "c4_juego"),
    "capa_5_economia_wheeling": ("6. Economía +EV y Wheeling", "wh_juego"), "signal_discovery": ("🔬 Signal Discovery 3.0", "sd_juego"),
    "forense_4_0": ("🕵️ Investigación Forense 4.0", "f4_juego"), "produccion": ("3. Predicciones y Pronóstico", "pp_juego"),
    "verificacion": ("📋 Resumen e Histórico", "r7_juego")}
ETIQUETA_PASO = {"datos": "Datos (CSV)", "capa_1_nulo": "Capa 1 · Nulo", "capa_2_forense": "Capa 2 · Forense/NIST",
                 "capa_3_exploracion": "Capa 3 · Anomalías/exploración", "capa_4_prediccion": "Capa 4 · Predicción",
                 "capa_5_economia_wheeling": "Capa 5 · Economía/Coberturas", "signal_discovery": "Signal Discovery 3.0",
                 "forense_4_0": "Investigación Forense 4.0", "produccion": "Producción (modelos guardados)",
                 "verificacion": "Verificación post-sorteo"}
FAMILIAS_SD = (("CRT / Teorema chino del resto", ("crt", "chino", "resto")), ("Scan Statistics MaxT", ("maxt", "scan")),
               ("Ising", ("ising",)), ("Wavelets", ("wavelet",)), ("Fisher-Rao", ("fisher", "rao")),
               ("KernelCPD (cambio de régimen)", ("kernel", "cpd", "cambio")), ("GNN (GraphSAGE)", ("gnn", "graph")), ("ADWIN", ("adwin",)))
ICONO = {"COMPLETA": "✅ Ejecutado", "PENDIENTE": "⏳ No corrió / Pendiente", "ERROR": "❌ Error"}


def accion_para_paso(paso):
    return PASO_A_ACCION.get(paso)


def nivel_confianza(gate=None, delta_ll=None, p_spa=None, alpha=0.05, confirmada=False):
    """Nivel de confianza ESTADÍSTICO (calibrado contra azar y multiplicidad). 'Confirmado' solo con replicación prospectiva."""
    if confirmada:
        return "Confirmado (replicado en sorteos posteriores)"
    if gate != "ABIERTA":
        return "Nulo/Uniforme (sin señal)"
    if p_spa is not None and p_spa < alpha and (delta_ll or 0) > 0:
        return "Exploratorio (pasa SPA; falta validar prospectivo)"
    return "Exploratorio débil"


def _fmt_comb(c):
    if c is None:
        return "—"
    if isinstance(c, dict):
        return json_corto(c)
    return " - ".join(str(x) for x in c) if isinstance(c, (list, tuple)) else str(c)


def json_corto(x):
    s = _json.dumps(x, ensure_ascii=False)
    return s if len(s) < 120 else s[:117] + "..."


def prediccion_texto(juego, comb):
    """Combinación en texto; Gana-Gato: cuadrantes (ver games_spec) -> 'cuadrante: marca'."""
    if comb is None:
        return "—"
    if juego == "Gana-Gato" and isinstance(comb, (list, tuple)):
        return " · ".join(f"C{i + 1}:{v}" for i, v in enumerate(comb))
    return _fmt_comb(comb)


def filas_tablero_general(ult, juegos=None):
    """Una fila por juego: concurso objetivo N+1, estado por paso, Honesty Gate, mejor modelo, confianza, predicción, qué falta."""
    filas = []
    for j in (juegos or list(ult["juegos"])):
        o = ult["juegos"][j]
        csv_n = o.get("ultimo_concurso_csv")
        obj = o.get("objetivo") or (csv_n + 1 if csv_n else None)
        if csv_n and obj and obj <= csv_n:
            obj = csv_n + 1                                    # el objetivo guardado ya se sorteó: el siguiente real es N+1
        f = {"Juego": j, "Concurso objetivo (N+1)": obj, "Último concurso CSV": csv_n}
        for p, etq in COLUMNAS_PASOS:
            f[etq] = ICONO.get(o["pasos"][p]["estado"], o["pasos"][p]["estado"])
        f["Honesty Gate"] = o.get("honesty_gate") or "—"
        f["Mejor modelo"] = o.get("mejor_modelo") or "—"
        f["Nivel de confianza"] = o.get("confianza") or "—"
        f["Predicción principal"] = prediccion_texto(j, o.get("prediccion_principal"))
        f["Datos nuevos sin reentrenar"] = "⚠️ sí" if o.get("datos_nuevos_tras_entrenar") else "no"
        f["Falta"] = ", ".join(ETIQUETA_PASO[p] for p in o.get("faltantes", [])) or "nada"
        filas.append(f)
    return filas


def _q(db, sql, par=()):
    con = _sqlite3.connect(db, timeout=30)
    con.row_factory = _sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, par)]
    finally:
        con.close()


def filas_detalle_juego(ult, juego, db, alpha=0.05):
    """Todos los modelos y módulos de un juego: Capa 4 por modelo + hipótesis de Signal Discovery + pasos sin detalle fino.
    Columnas: Paso, Familia, Modelo/módulo, Qué predijo/halló, LogLoss, Delta_LL, Information Gain, p_SPA, q_BH, Confianza, Estado,
    _paso (clave interna para saltar a su pestaña)."""
    o = ult["juegos"][juego]
    filas = []
    p4 = o["pasos"]["capa_4_prediccion"]
    rid4 = p4.get("run_id") or (o.get("run_meta") or {}).get("run_id")
    gate = o.get("honesty_gate")
    if rid4:
        try:
            for r in _q(db, "SELECT * FROM capa4_modelos WHERE run_id=? AND juego=? ORDER BY delta_ll DESC", (rid4, juego)):
                comb = _json.loads(r["combinacion_json"]) if r["combinacion_json"] else None
                filas.append({"Paso": "Capa 4 · Predicción", "Familia": r["familia"] or "—", "Modelo / módulo": r["modelo"],
                              "Qué predijo / halló": prediccion_texto(juego, comb), "LogLoss": r["logloss"], "Delta_LL": r["delta_ll"],
                              "Information Gain": r["information_gain"], "p_SPA": r["p_spa"], "q_BH": None,
                              "Nivel de confianza": nivel_confianza(r["honesty_gate"] or gate, r["delta_ll"], r["p_spa"], alpha),
                              "Estado": ICONO["COMPLETA"], "_paso": "capa_4_prediccion"})
        except Exception:
            pass
    if not any(f["_paso"] == "capa_4_prediccion" for f in filas):
        filas.append({"Paso": "Capa 4 · Predicción", "Familia": "—", "Modelo / módulo": "(sin modelos registrados)", "Qué predijo / halló": "—",
                      "LogLoss": None, "Delta_LL": None, "Information Gain": None, "p_SPA": None, "q_BH": None,
                      "Nivel de confianza": "—", "Estado": ICONO["PENDIENTE"], "_paso": "capa_4_prediccion"})
    try:
        hs = _q(db, "SELECT * FROM hipotesis WHERE juego=? ORDER BY id DESC LIMIT 400", (juego,))
    except Exception:
        hs = []
    for h in hs:
        conf = str(h["estado"]) == "CONFIRMADA_PROSPECTIVA"
        filas.append({"Paso": "Signal Discovery 3.0", "Familia": h["tipo"] or "—", "Modelo / módulo": (h["metodo"] or "")[:60],
                      "Qué predijo / halló": (h["descripcion"] or "")[:140], "LogLoss": None, "Delta_LL": None, "Information Gain": None,
                      "p_SPA": None, "q_BH": h["p_ajustado"],
                      "Nivel de confianza": nivel_confianza("ABIERTA", 1.0, 0.0, alpha, conf) if conf else
                      ("Exploratorio (pendiente de replicar)" if h["estado"] == "EXPLORATORIA_PENDIENTE" else str(h["estado"])),
                      "Estado": ICONO["COMPLETA"], "_paso": "signal_discovery"})
    for p in ("datos", "capa_1_nulo", "capa_2_forense", "capa_3_exploracion", "signal_discovery", "forense_4_0", "capa_5_economia_wheeling",
              "produccion", "verificacion"):
        x = o["pasos"][p]
        if p == "signal_discovery" and any(f["_paso"] == "signal_discovery" for f in filas) and x["estado"] == "COMPLETA":
            continue
        det = ""
        if p == "forense_4_0" and x.get("nivel"):
            det = f"Nivel global: {x['nivel']}"
        elif x["estado"] == "COMPLETA":
            det = f"{x.get('fuente') or ''} · {x.get('origen') or ''} · {str(x.get('ts') or '')[:19]}"
        filas.append({"Paso": ETIQUETA_PASO[p], "Familia": "—", "Modelo / módulo": ETIQUETA_PASO[p], "Qué predijo / halló": det or "—",
                      "LogLoss": None, "Delta_LL": None, "Information Gain": None, "p_SPA": None, "q_BH": None,
                      "Nivel de confianza": x.get("nivel") or "—", "Estado": ICONO.get(x["estado"], x["estado"]), "_paso": p})
    return filas


def _familia_de(texto):
    t = str(texto).lower()
    for nombre, claves in FAMILIAS_SD:
        if any(c in t for c in claves):
            return nombre
    return None


def filas_hipotesis(ult, db, juegos=None):
    """Tabla consolidada Signal Discovery + forense: familia × juego -> DESCARTADA / EXPLORATORIA / CONFIRMADA (o sin candidatos).
    Las hipótesis DESCARTADAS que el motor no persiste se deducen de `hipotesis_familias` (m examinadas − candidatos)."""
    filas = []
    for j in (juegos or list(ult["juegos"])):
        try:
            hs = _q(db, "SELECT * FROM hipotesis WHERE juego=?", (j,))
        except Exception:
            hs = []
        cont = {n: {"EXPLORATORIA": 0, "INESTABLE": 0, "CONFIRMADA": 0, "q_min": None} for n, _ in FAMILIAS_SD}
        for h in hs:
            fam = _familia_de(f"{h['metodo']} {h['descripcion']} {h['tipo']}")
            if not fam:
                continue
            e = str(h["estado"])
            k = "CONFIRMADA" if e == "CONFIRMADA_PROSPECTIVA" else ("EXPLORATORIA" if e == "EXPLORATORIA_PENDIENTE" else "INESTABLE")
            cont[fam][k] += 1
            q = h["p_ajustado"]
            if q is not None and (cont[fam]["q_min"] is None or q < cont[fam]["q_min"]):
                cont[fam]["q_min"] = q
        ejecuto = ult["juegos"][j]["pasos"]["signal_discovery"]["estado"] == "COMPLETA"
        for fam, c in cont.items():
            if c["CONFIRMADA"]:
                est = "CONFIRMADA"
            elif c["EXPLORATORIA"]:
                est = "EXPLORATORIA"
            elif c["INESTABLE"]:
                est = "INESTABLE (no replicó)"
            else:
                est = "DESCARTADA / sin candidatos" if ejecuto else "No corrió"
            filas.append({"Juego": j, "Hipótesis / módulo": fam, "Estado": est, "Candidatos": c["EXPLORATORIA"] + c["INESTABLE"] + c["CONFIRMADA"],
                          "q_BH mínimo": c["q_min"], "Forense 4.0": ult["juegos"][j]["pasos"]["forense_4_0"].get("nivel") or "—"})
    return filas
