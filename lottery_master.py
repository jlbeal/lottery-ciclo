#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lottery_master.py - Orquestador CLI del sistema de auditoría de loterías (7 juegos).

Ejemplos:
  python lottery_master.py                              # auditoría completa, todos los juegos, con auto-actualización
  python lottery_master.py --juegos Melate Tris --rapido
  python lottery_master.py --actualizar                 # solo verificar/descargar CSVs
  python lottery_master.py --evaluar                    # solo evaluar predicciones pendientes (N->N+1)
  python lottery_master.py --validar_pipeline           # prueba extremo a extremo con datos sintéticos
  python lottery_master.py --tesis                      # MDE, placebo CSPRNG y tablas LaTeX en tesis_output/

Flujo por juego: carga -> evalúa pendientes -> forense (22 detectores) -> outliers -> econometría ->
backtest walk-forward del zoo -> ensamble L-BFGS-B -> Honesty Gate -> pronóstico N+1 (100% uniforme si CERRADA)
-> registro SQLite + CSV/PNG.
"""
import argparse
import copy
import contextlib
import json
import math
import os
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd
import yaml

import audit_db
import black_box as bb
import descargar_sorteos as dl
import econometrics_forensic as ef
import deep_audit as da
import forensics as fz
import games_spec as gs
import gpu_montecarlo as gmc
import gpu_utils as gu
import meta_evaluator as me
import models_forensic as mf
import outliers_forensic as of
import pruebas_extra as px
import thesis_experiments as te

CODIGO = ["games_spec.py", "audit_db.py", "acciones.py", "false_positive_lab.py", "forensic_hypothesis_lab.py", "deteccion_temporal.py", "forense_operativo.py", "paralelo.py", "paralelo_juegos.py", "ciclo_sellado.py", "auditoria_loteria.py", "listas_premios.py", "sellado_billete.py", "config_unificada.py", "control_center.py", "descargar_sorteos.py", "forensics.py", "outliers_forensic.py",
          "econometrics_forensic.py", "models_forensic.py", "meta_evaluator.py", "thesis_experiments.py",
          "lottery_master.py", "gpu_utils.py", "features_avanzadas.py", "gpu_montecarlo.py", "deep_audit.py",
          "wheeling.py", "ganadores.py", "pruebas_extra.py", "crf_lineal.py", "black_box.py", "produccion.py", "nulo_fisico.py",
          "multiplicidad.py", "nist_sp800_22.py", "dieharder_py.py", "info_teoria.py", "fisica_estadistica.py",
          "regimenes.py", "forense_tesis.py", "anomalias.py", "modelos_conjunto.py", "validacion_negativa.py", "economia.py", "latex_tesis.py",
          "signal_discovery.py", "evt_avanzado.py", "bayes_jerarquico.py", "tda_avanzado.py", "espectral_wavelet.py",
          "geometria_info.py", "cambios_kernel.py", "gnn_temporal.py", "online_conformal.py", "data_engineering.py",
          "config_forense.py", "mc_adaptativo.py", "integridad_datos.py", "atribucion_sesgo.py", "forense_fisico.py",
          "clasificacion_forense.py", "simulador_escenarios.py", "forense_investigacion.py", "reporte_forense.py", "reporte_telegram.py"]

CFG_DEFECTO = {
    "juegos": list(gs.GAMES), "data_dir": "Data", "db": audit_db.DB_DEFECTO, "salida_dir": "resultados",
    "tesis_dir": "tesis_output", "auto_actualizar": True, "seed": 20260101, "alpha": 0.05,
    "version": "2.0-thesis",
    "significancia": {"alpha_global": 0.05, "multiple_testing": "Benjamini-Hochberg", "fdr_q": 0.05},
    "nulo_fisico": {"dispositivo": "auto"},
    "forense": {"B": 100, "incluir_pesados": True, "bootstrap": {"B": 10000},
                "entropia": {"renyi": [0.5, 2, 3], "permutacional": [3, 4, 5, 6]},
                "dependencia": {"mi_lags": [1, 2, 3, 5, 10, 20, 50], "te_lags": [1, 2, 3, 5], "cuantiles": 4},
                "change_detection": {"tolerancia_sorteos": 150}},
    "nist_sp800_22": {"activar": True, "codificacion": "paridad", "B_mc": 200, "bloques": [128, 256, 512],
                      "plantillas": 4},
    "dieharder": {"activar": True, "codificacion": "paridad", "B_mc": 200},
    "fisica_estadistica": {"activar": True, "B": 100, "trios": True},
    "regimenes": {"B_ms": 20, "B_hsmm": 0, "garch_B": 50},
    "persistir_payload": True,
    "signal_discovery": {"activar": True, "en_auditoria": False, "B": 300, "B_modulos": 300, "alpha": 0.05,
                         "ventanas": [15, 30, 60, 100], "evt": True, "bayes": True, "ising": True, "tda": True,
                         "wavelet": True, "geometria": True, "kernel_cpd": True, "gnn": False, "online": True,
                         "conformal": True, "hipotesis": True, "ventaja_oos": True, "K_externo": 3, "estabilidad": True},
    "data_engineering": {"activar": True, "base": "Data", "estricto": False, "version_reglas": "reglas-2.x-games_spec"},
    "capa3": {"activar": True, "B": 100, "n_cal": 20000},
    "ciclo_sellado": {"modelos": ["Shrink_Frec#s0", "Frec_EWM#s0", "Markov#s0", "Ridge#s0", "Hawkes_Point#s0"], "control_uniforme": True, "B": 20000, "alpha": 0.05,
                       "sesiones_del_dia": True, "zona_utc": -6, "margen_min": 30},
    "ciclo_billete": {"metodos": ["control_uniforme", "control_uniforme_b", "frec_digitos", "frio_digitos", "repite_ultimo"], "n_sellar": 10, "B": 20000, "alpha": 0.05, "zona_utc": -6},
    "auditoria_loteria": {"B": 5000, "B_nist": 1000, "alpha": 0.05, "semilla": 0},
    "ensemble": {"K_externo": 5, "min_train": 0.4, "B_boot": 1000, "modelos": None},
    "metricas": {"ganancia_informacion": True, "reality_check": True, "spa": True, "estabilidad_binomial": True},
    "economia": {"bolsa": 51_600_000, "otros_boletos": 3_000_000, "beta": None, "impuesto": 0.0, "n_boletos": 5,
                 "ancho_rejilla": 7},
    "validacion": {"N": 1000, "reps": 20, "B": 40, "alfa": 0.05, "curvas": {"reps": 30, "tipos": ["sesgo", "deriva", "repeticion"]}},
    "outliers": {"n_calibracion": 100000, "alpha_extremo": 0.01},
    "econometria": {"B": 40},
    "modelos": {"conjunto": "rapidos", "backtest": 600, "refit_cada": 100, "ventana": 1500, "eta_hedge": 5.0,
                "piso_hedge": 0.05, "lambda_ensamble": 5.0, "semillas": 1, "backtest_auto": False},
    "telegram": {"activar": True, "solo_si_cambios": True, "gpu_cada_dias": 14, "gpu_sorteos_umbral": 100,
                 "gpu_calendario": {"corta_ventana": 300, "mediana_ventana": 800, "larga_ventana": 1500, "larga_cada_dias": 90,
                                    "umbral_por_juego": {"Tris": 150, "Chispazo": 60, "Gana-Gato": 40, "Melate": 30,
                                                         "Revancha": 30, "Revanchita": 30, "Melate-Retro": 25}}},
    "persistir_modelos": False, "modelos_dir": "modelos_entrenados",
    "produccion": {"periodo_sorteos": 0, "por_juego": {}, "por_modelo": {}},
    "tesis": {"n_sim_placebo": 200, "potencia": 0.8},
    "pruebas_extra": {"activar": True, "B_cortes": 200},
    "caja_negra": {"activar": True, "carpeta": "", "intervalo_s": 30, "umbral_ram_pct": 92, "umbral_vram_pct": 95,
                   "umbral_temp_gpu": 83, "quickedit_off": True},
    "gpu_y_avanzado": {
        "dispositivo": "auto", "precision": "auto", "fraccion_vram": 0.6, "features_avanzadas": False,
        "monte_carlo": {"activar": False, "n_sorteos": 2000000, "n_posterior": 200000},
        "auditoria_profunda": {"activar": False, "modelo": "auto", "ventana": 64, "parche": 8, "d_model": 64,
                               "cabezas": 4, "capas": 2, "zdim": 16, "dropout": 0.0, "beta": 1.0, "lr": 0.001,
                               "lote": 1024, "epocas": 12, "paciencia": 3, "n_sorteos_sinteticos": 20000000,
                               "n_calibracion": 5000, "n_placebo": 20, "n_potencia": 400, "n_val": 2048,
                               "deltas": [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]},
        "wheeling": {"boletos": 10, "k_candidatos": 20, "escenarios": 200000, "escenarios_validacion": 400000,
                     "iteraciones": 3000, "cadenas": 32, "lam_popularidad": 0.5,
                     "pesos_nivel": {3: 1.0, 4: 3.0, 5: 10.0, 6: 30.0}, "T0": 0.002, "T1": 0.00002},
    },
}


def _merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def cargar_config(ruta="config.yaml"):
    if ruta and os.path.exists(ruta):
        with open(ruta, "r", encoding="utf-8") as f:
            return _merge(CFG_DEFECTO, yaml.safe_load(f) or {})
    return copy.deepcopy(CFG_DEFECTO)


# ----------------------------------------------------------------------------------------------
# Backtest + ensamble + gate
# ----------------------------------------------------------------------------------------------
def fmt_duracion(seg):
    """Segundos -> texto legible: '12.3 s', '2 min 05 s', '1 h 02 min 03 s'."""
    seg = max(0.0, float(seg))
    if seg < 60:
        return f"{seg:.1f} s"
    s = int(round(seg))
    h, r = divmod(s, 3600)
    mi, se = divmod(r, 60)
    return f"{h} h {mi:02d} min {se:02d} s" if h else f"{mi} min {se:02d} s"


def resumen_semillas(df_eval):
    """
    Agregado entre semillas por familia de modelo: n_semillas, mean_delta_ll, std_delta_ll (ddof=1; NaN con una
    sola semilla), best_seed, worst_seed (+ sus delta_ll). Excluye Uniforme (referencia) y Ensamble. Exponer la
    varianza entre semillas evita el sesgo de supervivencia de reportar solo la mejor semilla.
    """
    filas = []
    base = pd.Series({i: mf.base_nombre(i) for i in df_eval.index})
    for fam in sorted(set(base) - {"Uniforme", "Ensamble_LBFGS"}):
        sub = df_eval.loc[base[base == fam].index, "delta_ll"].astype(float)
        mejor, peor = sub.idxmax(), sub.idxmin()
        filas.append({"familia": fam, "n_semillas": len(sub), "mean_delta_ll": float(sub.mean()),
                      "std_delta_ll": float(sub.std(ddof=1)) if len(sub) > 1 else float("nan"),
                      "best_seed": mejor, "best_delta_ll": float(sub[mejor]),
                      "worst_seed": peor, "worst_delta_ll": float(sub[peor])})
    return pd.DataFrame(filas, columns=["familia", "n_semillas", "mean_delta_ll", "std_delta_ll", "best_seed",
                                        "best_delta_ll", "worst_seed", "worst_delta_ll"])


def guardar_modelos(draws, sp, bt, run_id, cfg, db):
    """
    Ajusta cada modelo del backtest con TODA la historia (hasta el sorteo N) y lo guarda en
    modelos_entrenados/<juego>/<run_id>/ (joblib para sklearn/numpy, .keras para redes TF) + manifest.json
    (ultimo_concurso, concurso_objetivo N+1, gate y delta_ll por modelo). Devuelve el manifest.
    """
    import joblib
    sp = gs.spec(sp)
    carpeta = os.path.join(cfg.get("modelos_dir", "modelos_entrenados"), sp.clave, run_id)
    os.makedirs(carpeta, exist_ok=True)
    det, ev = bt["detalle_gate"], bt["eval"]
    manifest = {"juego": sp.clave, "run_id": run_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "N": len(draws), "ultimo_concurso": int(draws["concurso"].iloc[-1]),
                "concurso_objetivo": me.concurso_objetivo(draws), "sesion_objetivo": me.sesion_objetivo(draws, sp),
                "gate": bt["gate"], "n_test": bt["n_test"], "n_ensayos": bt["n_ensayos"],
                "semillas": bt.get("semillas", 1), "ventana": int(cfg["modelos"]["ventana"]), "modelos": {}}
    for et, nom, k in bt["trabajos"]:
        if et not in ev.index:
            continue
        ent = {"modelo": nom, "semilla": k, "delta_ll": float(ev.loc[et, "delta_ll"]),
               "p_unilateral": float(det.loc[et, "p_unilateral"]) if et in det.index else None,
               "p_bonf": float(det.loc[et, "p_bonf"]) if et in det.index else None, "archivo": None}
        try:
            mod, _, _ = mf.ajustar_final(draws, sp, nom, k, int(cfg["modelos"]["ventana"]))
            if isinstance(mod, mf._KerasSeq):
                fn = f"{et}.keras"
                mod.m.save(os.path.join(carpeta, fn))
            else:
                fn = f"{et}.joblib"
                if hasattr(mod, "a_cpu"):          # modelos PyTorch: pasar a CPU para poder cargarlos sin CUDA
                    mod.a_cpu()
                joblib.dump(mod, os.path.join(carpeta, fn))
            ent["archivo"] = fn
        except Exception as e:
            audit_db.log_error(f"guardar_modelo:{sp.clave}:{et}", e, db)
            ent["error"] = f"{type(e).__name__}: {e}"
        manifest["modelos"][et] = ent
    if len(bt.get("pesos", [])):
        with open(os.path.join(carpeta, "Ensamble_LBFGS_pesos.json"), "w", encoding="utf-8") as f:
            json.dump({k: float(v) for k, v in bt["pesos"].items()}, f, indent=1)
        manifest["modelos"]["Ensamble_LBFGS"] = {
            "modelo": "Ensamble_LBFGS", "delta_ll": float(ev.loc["Ensamble_LBFGS", "delta_ll"]),
            "p_unilateral": float(det.loc["Ensamble_LBFGS", "p_unilateral"]) if "Ensamble_LBFGS" in det.index else None,
            "p_bonf": float(det.loc["Ensamble_LBFGS", "p_bonf"]) if "Ensamble_LBFGS" in det.index else None,
            "archivo": "Ensamble_LBFGS_pesos.json"}
    with open(os.path.join(carpeta, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    manifest["carpeta"] = carpeta
    return manifest


def cargar_modelo(ruta):
    """Carga un artefacto guardado por guardar_modelos (.joblib o .keras)."""
    if ruta.endswith(".keras"):
        import tensorflow as tf
        return tf.keras.models.load_model(ruta)
    import joblib
    return joblib.load(ruta)


def predecir_rapido(ruta_modelo, draws, sp):
    """Inferencia rápida con un modelo guardado: probabilidades marginales para el sorteo N+1 sin reentrenar."""
    sp = gs.spec(sp)
    mod = cargar_modelo(ruta_modelo)
    Y = gs.indicadores(draws, sp)
    ds = mf.construir_dataset(Y, gs.sesion_codes(draws, sp), sp)
    N = len(Y)
    return mf._norm_rows(mod.predict(ds["F"][N:N + 1], ds["S"][N:N + 1]), sp)[0]


def tabla_reentrenamiento(resultados):
    """Resumen por juego: N usado, modelos entrenados, mejor delta_ll, su p_bonf, Honesty Gate y concurso N+1."""
    filas = []
    for j, r in resultados.items():
        bt = r.get("backtest")
        if bt is None:
            filas.append({"juego": j, "N": r.get("N"), "estado": "SIN BACKTEST: " +
                          "; ".join(e["error"] for e in r.get("errores", []))})
            continue
        det = bt["detalle_gate"]
        mejor = det["delta_ll"].idxmax() if len(det) else None
        filas.append({"juego": j, "N": r.get("N"), "n_backtest": bt["n_test"],
                      "modelos_entrenados": int(sum(1 for i in bt["eval"].index
                                                    if mf.base_nombre(i) not in ("Uniforme", "Ensamble_LBFGS"))),
                      "mejor_modelo": mejor, "mejor_delta_ll": float(det.loc[mejor, "delta_ll"]) if mejor else None,
                      "p_bonf_mejor": float(det.loc[mejor, "p_bonf"]) if mejor else None,
                      "gate": bt["gate"], "concurso_objetivo": r.get("objetivo")})
    return pd.DataFrame(filas)


def resolver_conjunto(conj):
    """'rapidos' | 'todos' | lista de nombres -> lista de nombres (o None = todos). Uniforme siempre incluido."""
    if conj == "rapidos":
        nombres = list(mf.RAPIDOS)
    elif conj == "todos":
        nombres = None
    elif isinstance(conj, str):
        nombres = [conj]
    else:
        nombres = list(conj)
    if nombres is not None and "Uniforme" not in nombres:
        nombres.append("Uniforme")
    return nombres


def validar_nombres_modelo(pedidos):
    """Acepta nombres sin importar mayúsculas; error claro con sugerencias si alguno no existe."""
    import difflib
    mapa = {n.lower(): n for n in mf.TODOS}
    ok, mal = [], []
    for p in pedidos:
        n = mapa.get(str(p).lower())
        (ok if n else mal).append(n or p)
    if mal:
        sug = {m: difflib.get_close_matches(m, list(mf.TODOS), n=3, cutoff=0.4) for m in mal}
        raise SystemExit(f"Modelo(s) desconocido(s): {sug}. Usa --modelo ? para ver la lista.")
    return ok


def backtest_modelos(draws, sp, cfg, db, nombres=None, progreso=None):
    """
    Walk-forward de cada modelo sobre los últimos `backtest` sorteos. Devuelve dict con:
      eval (DataFrame por modelo#semilla), gate, detalle_gate, P_next (etiqueta->vector del próximo sorteo), no_disp.
    Con semillas>1 los modelos estocásticos se repiten con cada semilla (etiqueta `nombre#s{k}`); los
    deterministas corren una vez (`#s0`). La Honesty Gate aplica Bonferroni sobre TODOS los ensayos
    (guarda contra la supervivencia de la mejor semilla).
    progreso(fraccion_0_1, mensaje): avance dentro del backtest.
    """
    sp = gs.spec(sp)
    mc = cfg["modelos"]
    Y = gs.indicadores(draws, sp)
    S = gs.sesion_codes(draws, sp)
    N = len(Y)
    ds = mf.construir_dataset(Y, S, sp)
    pedido = int(mc["backtest"])
    if mc.get("backtest_auto"):                       # --reentrenar: ventana ampliada según el tamaño del juego
        pedido = 1000 if N >= 3000 else 600
    bt = min(pedido, max(60, N // 3))
    start = N - bt
    if start < 100:
        raise ValueError(f"{sp.clave}: solo {N} sorteos; se necesitan al menos 160 para un backtest honesto")
    semillas = max(1, int(mc.get("semillas", 1)))
    nombres = nombres if nombres is not None else resolver_conjunto(mc["conjunto"])
    ok, no = mf.construir_zoo(sp, nombres)
    ok.setdefault("Uniforme", mf.Uniforme)
    trabajos = []                       # (etiqueta, clase, semilla)
    for nom, cls in ok.items():
        for k in (range(semillas) if cls.estocastico else [0]):
            trabajos.append((mf.etiqueta(nom, k), cls, k))
    lista_trabajos = [(et, cls.nombre, k) for et, cls, k in trabajos]
    Ptest, Pnext, evals, tiempos = {}, {}, {}, {}
    nt = len(trabajos)
    for i, (et, cls, k) in enumerate(trabajos):
        t0 = time.time()
        bb.evento("MODELO", f"{sp.clave} [{i + 1}/{nt}] {et} INICIO")

        def sub(fr, i=i, et=et):
            if progreso:
                progreso((i + fr) / nt, f"{sp.clave}: modelo ({i + 1}/{nt}) {et} ({100 * fr:.0f}%)")
        estado = "ok"
        try:
            P = mf.walk_forward(cls, ds, sp, start, int(mc["refit_cada"]), int(mc["ventana"]), db, seed=k,
                                progreso=sub)
            Ptest[et], Pnext[et] = P[:-1], P[-1]
            evals[et] = mf.evaluar(P[:-1], Y[start:], sp)
        except Exception as e:
            estado = f"error:{type(e).__name__}"
            audit_db.log_error(f"backtest:{sp.clave}:{et}", e, db)
        tiempos[et] = round(time.time() - t0, 1)
        dll = evals[et].get("delta_ll") if et in evals else None
        bb.evento("MODELO", f"{sp.clave} [{i + 1}/{nt}] {et} FIN {estado} {tiempos[et]}s"
                            + (f" delta_ll={dll:.4f}" if dll is not None else ""))
        bb.registrar_tiempo(sp.clave, et, tiempos[et], estado, bt)
        if progreso:
            progreso((i + 1) / nt, f"{sp.clave}: modelo ({i + 1}/{nt}) {et} listo")
    cand = [n for n in Ptest if mf.base_nombre(n) != "Uniforme"]
    if len(cand) >= 2:
        w = mf.aprender_pesos([Ptest[n] for n in cand], Y[start:], sp, float(mc["lambda_ensamble"]))
        Pens = mf._norm_rows(np.tensordot(w, np.stack([Ptest[n] for n in cand]), axes=1), sp)
        Pens_next = mf._norm_rows(np.tensordot(w, np.stack([Pnext[n] for n in cand]), axes=1)[None], sp)[0]
        Ptest["Ensamble_LBFGS"], Pnext["Ensamble_LBFGS"] = Pens, Pens_next
        evals["Ensamble_LBFGS"] = mf.evaluar(Pens, Y[start:], sp)
        pesos = pd.Series(w, index=cand, name="peso_ensamble")
    else:
        pesos = pd.Series(dtype=float)
    df = pd.DataFrame(evals).T.astype(float)
    df["seg"] = pd.Series(tiempos)
    n_ens = max(1, sum(1 for n in df.index if mf.base_nombre(n) != "Uniforme"))
    gate, det = mf.honesty_gate(df, cfg["alpha"], n_ens)
    return {"eval": df, "gate": gate, "detalle_gate": det, "P_next": Pnext, "pesos": pesos,
            "no_disponibles": no, "start": start, "n_test": bt, "n_ensayos": n_ens, "semillas": semillas,
            "trabajos": lista_trabajos, "resumen_semillas": resumen_semillas(df), "P_test": Ptest}


def registrar_pronosticos(draws, sp, bt, run_id, db):
    """Persiste (antes de conocer el sorteo) la predicción de cada modelo para N+1. Evita duplicados."""
    sp = gs.spec(sp)
    obj = me.concurso_objetivo(draws)
    ses = me.sesion_objetivo(draws, sp)
    existentes = {p["modelo"] for p in audit_db.predicciones_juego(sp.clave, False, db)
                  if p["concurso_objetivo"] == obj}
    n = 0
    for nom, P in bt["P_next"].items():
        etiqueta = nom if "#" in nom else f"{nom}#s0"
        if etiqueta in existentes:
            continue
        boleto = gs.boleto_desde_scores(sp, P, desempate="csprng")
        audit_db.log_prediction(run_id, sp.clave, obj, ses, etiqueta, P, boleto, bt["gate"], db)
        audit_db.log_ticket(run_id, sp.clave, obj, boleto, "modelo:" + etiqueta, db)
        n += 1
    return obj, n


def pronostico_final(sp, bt):
    """Boleto y probabilidades finales: 100% uniforme si la Honesty Gate está CERRADA."""
    sp = gs.spec(sp)
    if bt["gate"] == "ABIERTA":
        mejor = bt["detalle_gate"].sort_values("p_bonf").index[0]
        P = bt["P_next"][mejor]
        origen = mejor
    else:
        P = gs.uniforme_vector(sp)
        origen = "Uniforme (Honesty Gate CERRADA: sin señal)"
    return {"probabilidades": P, "boleto": gs.boleto_desde_scores(sp, P, desempate="csprng") if bt["gate"] == "ABIERTA" else None,
            "origen": origen}


# ----------------------------------------------------------------------------------------------
# Gráficas
# ----------------------------------------------------------------------------------------------
def graficar(juego, res, carpeta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sp = gs.spec(juego)
    os.makedirs(carpeta, exist_ok=True)
    rutas = {}
    d = res["draws"]
    ctx = fz.ctx_desde_draws(d, sp)
    N = len(d)
    # 1) frecuencias con banda 99%
    obs = ctx.Y.sum(0)
    mu, sd = N * sp.p0, math.sqrt(N * sp.p0 * (1 - sp.p0))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(np.arange(len(obs)), obs, color="#4c78a8")
    ax.axhline(mu, color="k", lw=1)
    ax.axhspan(mu - 2.576 * sd, mu + 2.576 * sd, color="gray", alpha=0.2, label="banda 99% (justo)")
    ax.set_title(f"{juego}: frecuencia por salida (N={N})")
    ax.legend()
    p = os.path.join(carpeta, f"{sp.clave}_frecuencias.png")
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    rutas["frecuencias"] = p
    # 2) CUSUM con envolvente Monte Carlo
    rng = np.random.default_rng(1)
    S = np.cumsum(ctx.serie - 0)
    env = np.array([np.max(np.abs(np.cumsum(fz._serie(fz.simular_vals(sp, N, rng), sp)))) for _ in range(60)])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(S, color="#e45756")
    ax.axhline(np.percentile(env, 95), color="gray", ls="--", label="p95 máx|CUSUM| (justo)")
    ax.axhline(-np.percentile(env, 95), color="gray", ls="--")
    ax.set_title(f"{juego}: CUSUM de la media estandarizada")
    ax.legend()
    p = os.path.join(carpeta, f"{sp.clave}_cusum.png")
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    rutas["cusum"] = p
    # 3) Δ log-loss por modelo
    ev = res["backtest"]["eval"].drop(index=[i for i in res["backtest"]["eval"].index if mf.base_nombre(i) == "Uniforme"], errors="ignore").sort_values("delta_ll")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(ev))))
    ax.barh(ev.index, ev["delta_ll"], color=["#54a24b" if v > 0 else "#e45756" for v in ev["delta_ll"]])
    ax.axvline(0, color="k", lw=1)
    ax.set_title(f"{juego}: Δ log-loss vs uniforme (>0 = mejor que el azar)")
    p = os.path.join(carpeta, f"{sp.clave}_delta_logloss.png")
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    rutas["delta_logloss"] = p
    # 4) q-valores forenses
    f = res["forense"].dropna(subset=["q_BH"]).sort_values("q_BH")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(f))))
    ax.barh(f["detector"], -np.log10(np.clip(f["q_BH"], 1e-12, 1)), color="#4c78a8")
    ax.axvline(-math.log10(0.05), color="r", ls="--", label="q=0.05")
    ax.set_title(f"{juego}: -log10(q BH) por detector")
    ax.legend()
    p = os.path.join(carpeta, f"{sp.clave}_forense_q.png")
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    rutas["forense_q"] = p
    return rutas



# ----------------------------------------------------------------------------------------------
# Pipeline por juego
# ----------------------------------------------------------------------------------------------
def gestor_desde_cfg(cfg):
    """GestorDispositivo según `gpu_y_avanzado` (cuda/float16 con fallback automático a CPU/NumPy)."""
    g = cfg.get("gpu_y_avanzado", {})
    return gu.GestorDispositivo(g.get("dispositivo", "auto"), g.get("precision", "auto"), cfg.get("seed", 0),
                                g.get("fraccion_vram", 0.6))


def ejecutar_profundo(draws, sp, cfg, run_id, gestor=None, progreso=None):
    """Auditoría profunda (VAE+PatchTST o respaldo estadístico) + Monte Carlo masivo con posterior Dirichlet."""
    g = cfg.get("gpu_y_avanzado", {})
    gestor = gestor or gestor_desde_cfg(cfg)
    out = {"gpu": gestor.info()}
    ap = {k: v for k, v in g.get("auditoria_profunda", {}).items() if k != "activar"}
    out["profunda"] = da.auditoria_profunda(draws, sp, ap, gestor, cfg["alpha"], cfg["seed"], cfg["db"], run_id,
                                            progreso)
    mcc = g.get("monte_carlo", {})
    out["monte_carlo"] = gmc.analisis_mc(draws, sp, gestor, mcc.get("n_sorteos", 2_000_000),
                                         S_post=mcc.get("n_posterior", 200_000), seed=cfg["seed"], alpha=cfg["alpha"])
    return out


def auditar_juego(juego, cfg, run_id, progreso=None, graficas=True, guardar=True, draws=None):
    """Ejecuta el pipeline completo de un juego. Devuelve dict de resultados (nunca oculta errores)."""
    sp = gs.spec(juego)
    db = cfg["db"]
    res = {"juego": sp.clave, "errores": []}

    def paso(nombre, f, frac):
        t0 = time.time()
        try:
            r = f()
            if progreso:
                progreso(frac, f"{sp.clave}: {nombre}")
            return r
        except Exception as e:
            tb = audit_db.log_error(f"{sp.clave}:{nombre}", e, db)
            res["errores"].append({"paso": nombre, "error": f"{type(e).__name__}: {e}", "traceback": tb})
            return None
    d = draws if draws is not None else paso("carga", lambda: gs.cargar_sorteos(sp, cfg["data_dir"]), 0.02)
    if d is None:
        return res
    res["draws"] = d
    res["N"] = len(d)
    ev = paso("evaluar_pendientes", lambda: me.evaluar_pendientes(d, sp, db), 0.05)
    res["evaluadas_ahora"] = ev
    fc = cfg["forense"]
    res["forense"] = paso("forense", lambda: fz.correr_forense(d, sp, fc["B"], cfg["seed"], fc["incluir_pesados"], db),
                          0.25)
    oc = cfg["outliers"]
    out = paso("outliers", lambda: of.correr_outliers(d, sp, oc["n_calibracion"], cfg["seed"], oc["alpha_extremo"], db),
               0.45)
    if out is not None:
        res["outliers"], res["outliers_detalle"] = out
    bol = None
    try:
        bol = ef.cargar_bolsas(sp, cfg["data_dir"])
    except Exception as e:
        audit_db.log_error(f"{sp.clave}:bolsas", e, db)
    res["econometria"] = paso("econometria", lambda: ef.correr_econometria(d, sp, bol, cfg["econometria"]["B"],
                                                                         cfg["seed"], db), 0.55)
    def sub_bt(fr, msg):          # el backtest ocupa el tramo 0.55 -> 0.80 de la barra, modelo a modelo
        if progreso:
            progreso(0.55 + 0.25 * fr, msg)
    gcfg = cfg.get("gpu_y_avanzado", {})
    gestor = gestor_desde_cfg(cfg)
    mf.fijar_gestor(gestor)                                        # modelos PyTorch (Torch_MLP/GRU) usan este gestor
    mf.activar_avanzadas(bool(gcfg.get("features_avanzadas", False)))
    bt = paso("backtest", lambda: backtest_modelos(d, sp, cfg, db, progreso=sub_bt), 0.8)
    res["backtest"] = bt
    if bt is not None:
        res["pronostico"] = pronostico_final(sp, bt)
        res["objetivo"], res["n_registradas"] = paso("registro_N+1",
                                                    lambda: registrar_pronosticos(d, sp, bt, run_id, db), 0.85) or (None, 0)
        if cfg.get("persistir_modelos"):
            res["manifest"] = paso("guardar_modelos", lambda: guardar_modelos(d, sp, bt, run_id, cfg, db), 0.88)
        res["meta"] = paso("meta_reporte", lambda: me.reporte_meta(d, sp, db, cfg["alpha"]), 0.9)
    mf.activar_avanzadas(False)
    if gcfg.get("auditoria_profunda", {}).get("activar") or gcfg.get("monte_carlo", {}).get("activar"):
        res["profundo"] = paso("auditoria_profunda", lambda: ejecutar_profundo(d, sp, cfg, run_id, gestor), 0.93)
    if cfg.get("pruebas_extra", {}).get("activar", True):
        res["extra"] = paso("pruebas_extra", lambda: px.pruebas_extra(
            d, sp, int(cfg.get("pruebas_extra", {}).get("B_cortes", 200)), cfg["seed"], cfg["alpha"], bt), 0.92)
    sdc = cfg.get("signal_discovery", {})
    if sdc.get("activar", True) and sdc.get("en_auditoria", False):
        import signal_discovery as sdm
        res["signal_discovery"] = paso("signal_discovery_3.0", lambda: sdm.correr_signal_discovery(
            d, sp, sdc, db=db, run_id=run_id, seed=cfg["seed"]), 0.94)
    res["veredicto"] = veredicto_texto(res, cfg["alpha"])
    if graficas and res.get("backtest") is not None and res.get("forense") is not None:
        res["graficas"] = paso("graficas", lambda: graficar(sp.clave, res, os.path.join(cfg["salida_dir"], run_id)), 0.95)
    if guardar:
        guardar_resultados(res, cfg, run_id)
    try:
        persistir_trazabilidad(res, sp, cfg, run_id, db, gestor)
    except Exception as e:                                       # la trazabilidad nunca tumba una auditoría
        audit_db.log_error(f"{sp.clave}:trazabilidad", e, db, mostrar=False)
    if progreso:
        progreso(1.0, f"{sp.clave}: listo")
    return res


# ----------------------------------------------------------------------------------------------
# Trazabilidad total en SQLite (run_meta, run_layers, capa4_modelos)
# ----------------------------------------------------------------------------------------------
def _sha256_archivo(ruta):
    import hashlib
    if not os.path.exists(ruta):
        return ""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def capas_desde_resultado(res):
    """
    Qué capas dejó completas una corrida de `auditar_juego`. Correspondencia (documentada, no inventada):
      capa_1_nulo        <- forense con calibración contra el mecanismo nulo simulado (res['forense'])
      capa_2_forense     <- pruebas extra: barrido de cortes, repetición, etc. (res['extra'])
      capa_3_exploracion <- outliers / econometría / auditoría profunda (res['outliers'], ['econometria'], ['profundo'])
      capa_4_prediccion  <- backtest de modelos con Honesty Gate (res['backtest'])
    La Capa 5 (economía y wheeling) NO la produce la auditoría: la marca quien guarda boletos de cobertura.
    """
    return {"capa_1_nulo": res.get("forense") is not None,
            "capa_2_forense": res.get("extra") is not None,
            "capa_3_exploracion": any(res.get(k) is not None for k in ("outliers", "econometria", "profundo")),
            "capa_4_prediccion": res.get("backtest") is not None,
            "capa_5_economia_wheeling": False}


def persistir_trazabilidad(res, sp, cfg, run_id, db, gestor=None, B_boot=300):
    """Guarda metadatos exactos de reproducibilidad, estado de capas y cada modelo de la Capa 4 (con su combinación)."""
    sp = gs.spec(sp)
    d = res.get("draws")
    bt = res.get("backtest")
    obj = res.get("objetivo")
    corte = int(d["concurso"].max()) if d is not None and len(d) else None
    gcfg = cfg.get("gpu_y_avanzado", {})
    disp = getattr(gestor, "dispositivo", None) or gcfg.get("dispositivo", "cpu")
    prec = getattr(gestor, "precision", None) or gcfg.get("precision", "float32")
    origen = (res.get("pronostico") or {}).get("origen", "")
    audit_db.guardar_meta(run_id, sp.clave, obj, corte, _sha256_archivo(os.path.join(cfg["data_dir"], sp.archivo)),
                          origen, cfg.get("seed", 0), str(disp), str(prec),
                          bool(gcfg.get("features_avanzadas", False)), cfg, db)
    for capa, ok in capas_desde_resultado(res).items():
        audit_db.marcar_capa(run_id, sp.clave, capa, "COMPLETA" if ok else "PENDIENTE", db)
    if bt is None:
        return
    # contraste múltiple de la familia de modelos (mismo p para todos: es un contraste conjunto, no por modelo)
    p_rc = p_spa = None
    try:
        import modelos_conjunto as mc4
        Y = gs.indicadores(d, sp)[bt["start"]:]
        nom = [n for n in bt["P_test"] if mf.base_nombre(n) not in ("Uniforme",)]
        if nom:
            llu = gs.logloss_uniforme(sp)
            D = np.column_stack([llu - gs.logloss_binario(bt["P_test"][n], Y) for n in nom])
            r = mc4.reality_check_spa(D, B_boot, seed=int(cfg.get("seed", 0)))
            p_rc, p_spa = r.get("p_RC"), r.get("p_SPA_consistente")
            est = dict(zip(nom, mc4.estabilidad_binomial(D, np.arange(len(D)) * 5 // len(D))))
        else:
            est = {}
    except Exception as e:
        audit_db.log_error(f"trazabilidad_spa:{sp.clave}", e, db, mostrar=False)
        est = {}
    preds = {p["modelo"]: p for p in audit_db.predicciones_juego(sp.clave, False, db) if p["run_id"] == run_id}
    ev = bt["eval"]
    for et in ev.index:
        e = ev.loc[et]
        pr = preds.get(et if "#" in et else f"{et}#s0")
        semilla = int(et.split("#s")[-1]) if "#s" in et else 0
        es_ens = mf.base_nombre(et).startswith("Ensamble")
        audit_db.guardar_capa4_modelo(
            run_id, sp.clave, et, familia=mf.base_nombre(et), hiperparametros={"semilla": semilla,
            "refit_cada": cfg["modelos"].get("refit_cada"), "ventana": cfg["modelos"].get("ventana"),
            "backtest": bt["n_test"]}, semilla=semilla,
            combinacion=json.loads(pr["ticket_json"]) if pr else None,
            probabilidades=bt["P_next"].get(et), logloss=e.get("logloss"), delta_ll=e.get("delta_ll"),
            information_gain=float(e.get("delta_ll", np.nan)) / np.log(2), brier=e.get("brier"), p_spa=p_spa,
            p_wrc=p_rc, estabilidad_binom=(est.get(et) or {}).get("p_binomial"), honesty_gate=bt["gate"],
            es_ensamble=es_ens, ruta=db)


def estado_capas_combinado(juegos, run_id, res=None, db=None, resultados_dir=None):
    """
    Matriz {juego: {capa: 'COMPLETA'|'PENDIENTE'}} de la corrida `run_id`. Fuentes, en orden: marcas en SQLite
    (run_layers); si la corrida es anterior a la trazabilidad y hay payload `res`, se derivan de él; la Capa 5 también
    cuenta si hay boletos de cobertura guardados para ese run_id; y las Capas 1-2 / 4 también cuentan si el CLI dejó
    sus CSV (resultados/forense_tesis/<juego>_bateria.csv, resultados/capa4/<juego>_modelos.csv).
    """
    db = db or CFG_DEFECTO["db"]
    est = audit_db.estado_capas(juegos, run_id, db) if run_id else {j: {c: "PENDIENTE" for c in audit_db.CAPAS} for j in juegos}
    c5 = audit_db.leer_capa5(run_id, None, db) if run_id else pd.DataFrame()
    for j in juegos:
        sin_marcas = all(v == "PENDIENTE" for v in est[j].values())
        if sin_marcas and res and j in res and isinstance(res[j], dict):
            for capa, ok in capas_desde_resultado(res[j]).items():
                if ok:
                    est[j][capa] = "COMPLETA"
        if len(c5) and (c5["juego"] == j).any():
            est[j]["capa_5_economia_wheeling"] = "COMPLETA"
        if resultados_dir:
            if os.path.exists(os.path.join(resultados_dir, "forense_tesis", f"{j}_bateria.csv")):
                est[j]["capa_1_nulo"] = est[j]["capa_2_forense"] = "COMPLETA"
            if os.path.exists(os.path.join(resultados_dir, "capa4", f"{j}_modelos.csv")):
                est[j]["capa_4_prediccion"] = "COMPLETA"
    return est


def texto_capas_faltantes(est):
    """'⚠️ Melate: falta correr Capa 5; Tris: faltan Capas 4 y 5' (o None si todo está completo)."""
    partes = []
    for j, v in est.items():
        f = [c for c, e in v.items() if e != "COMPLETA"]
        if f:
            nums = [c.split("_")[1] for c in f]
            etiq = ("falta correr Capa " + nums[0]) if len(nums) == 1 else ("faltan Capas " + ", ".join(nums[:-1]) + " y " + nums[-1])
            partes.append(f"{j}: {etiq}")
    return ("⚠️ " + "; ".join(partes)) if partes else None


def reproducir_modelos(run_id, juego, modelos=None, modo="corte", db=None, data_dir=None, progreso=None):
    """
    Re-ejecuta modelos de una corrida con EXACTAMENTE su configuración (config_json, semilla, dispositivo, precisión,
    características avanzadas). modo="corte": usa solo los sorteos hasta `concurso_corte_train` => debe reproducir las
    probabilidades guardadas (determinismo; solo se garantiza en el mismo dispositivo/precisión). modo="actualizado":
    usa los CSV actuales para ver si el patrón persiste fuera de muestra. Devuelve dict con la comparación contra lo
    guardado (max_diff por modelo) y el nuevo backtest. En modo "corte" no escribe nada en la base de auditoría.
    """
    import copy
    db = db or CFG_DEFECTO["db"]
    meta = audit_db.leer_meta(run_id, juego, db)
    if meta is None:
        raise ValueError(f"no hay metadatos de reproducibilidad para {juego} en la corrida {run_id}")
    cfg = _merge(CFG_DEFECTO, copy.deepcopy(meta["config"]))
    cfg["db"] = db
    if data_dir:
        cfg["data_dir"] = data_dir
    cfg["seed"] = int(meta["semilla"] if meta["semilla"] is not None else cfg.get("seed", 0))
    cfg.setdefault("gpu_y_avanzado", {})["dispositivo"] = meta["dispositivo"] or "auto"
    cfg["gpu_y_avanzado"]["precision"] = meta["precision"] or "auto"
    cfg["gpu_y_avanzado"]["features_avanzadas"] = meta["caracteristicas_avanzadas"]
    sp = gs.spec(juego)
    d = gs.cargar_sorteos(sp, cfg["data_dir"])
    if modo == "corte" and meta["concurso_corte_train"] is not None:
        d = d[d["concurso"] <= int(meta["concurso_corte_train"])].reset_index(drop=True)
    guardado = audit_db.leer_capa4(run_id, juego, db)
    todos = list(guardado["modelo"]) if len(guardado) else []
    pedir = modelos or todos
    bases = sorted({mf.base_nombre(m) for m in pedir if mf.base_nombre(m) not in ("Uniforme",) and not mf.base_nombre(m).startswith("Ensamble")})
    if not bases:
        raise ValueError("no hay modelos reproducibles seleccionados")
    gestor = gestor_desde_cfg(cfg)
    mf.fijar_gestor(gestor)
    mf.activar_avanzadas(bool(meta["caracteristicas_avanzadas"]))
    try:
        bt = backtest_modelos(d, sp, cfg, db, nombres=bases, progreso=(lambda fr, msg: progreso(fr, msg)) if progreso else None)
    finally:
        mf.activar_avanzadas(False)
    comp = []
    todas_bases = {mf.base_nombre(m) for m in todos if mf.base_nombre(m) != "Uniforme" and not mf.base_nombre(m).startswith("Ensamble")}
    ensamble_comparable = set(bases) == todas_bases       # el ensamble solo se reproduce si se re-ejecutan TODOS sus miembros
    for et, Pn in bt["P_next"].items():
        if mf.base_nombre(et) == "Uniforme" or (mf.base_nombre(et).startswith("Ensamble") and not ensamble_comparable):
            continue
        fila = guardado[guardado["modelo"] == et]
        if not len(fila) or not fila.iloc[0]["probabilidades_json"]:
            continue
        P0 = np.asarray(json.loads(fila.iloc[0]["probabilidades_json"]), float)
        comp.append({"modelo": et, "max_diff": float(np.max(np.abs(P0 - np.asarray(Pn, float)))),
                     "delta_ll_nuevo": float(bt["eval"].loc[et, "delta_ll"]),
                     "delta_ll_guardado": float(fila.iloc[0]["delta_ll"]) if fila.iloc[0]["delta_ll"] is not None else float("nan")})
    cmp_df = pd.DataFrame(comp)
    ident = bool(len(cmp_df) and (cmp_df["max_diff"] < 1e-9).all()) if modo == "corte" else None
    return {"modo": modo, "run_id": run_id, "juego": juego, "n_sorteos": len(d), "backtest": bt, "comparacion": cmp_df,
            "identico": ident, "meta": meta}


def veredicto_texto(res, alpha):
    partes = []
    f = res.get("forense")
    if f is not None:
        sig = f[f["q_BH"] < alpha]
        partes.append(f"Forense: {len(sig)}/{f['q_BH'].notna().sum()} detectores con q_BH<{alpha}"
                      + (f" ({', '.join(sig['detector'])})" if len(sig) else ""))
    o = res.get("outliers")
    if o is not None:
        so = o[o["q_BH"] < alpha]
        partes.append(f"Outliers: {len(so)} detectores con exceso significativo")
    e = res.get("econometria")
    if e is not None and "resumen" in e:
        se = e["resumen"][e["resumen"]["q_BH"] < alpha]
        partes.append(f"Econometría (anti-selección): {len(se)} pruebas con q_BH<{alpha}")
    pf = res.get("profundo")
    if pf and pf.get("profunda"):
        pp = pf["profunda"]
        partes.append(f"Auditoría profunda ({pp['modelo']}): {pp['n_anomalias']}/{pp['m_ventanas']} ventanas con q_BH<{alpha}")
    x = res.get("extra")
    if x:
        partes.append(px.resumen_texto(x, alpha))
    b = res.get("backtest")
    if b is not None:
        partes.append(f"Honesty Gate: {b['gate']} (n_test={b['n_test']}, ensayos={b['n_ensayos']})")
    return " | ".join(partes) if partes else "sin resultados"


def guardar_resultados(res, cfg, run_id):
    carpeta = os.path.join(cfg["salida_dir"], run_id)
    os.makedirs(carpeta, exist_ok=True)
    j = res["juego"]
    for k in ("forense", "outliers"):
        if res.get(k) is not None:
            res[k].to_csv(os.path.join(carpeta, f"{j}_{k}.csv"), index=False)
    if res.get("econometria"):
        res["econometria"]["resumen"].to_csv(os.path.join(carpeta, f"{j}_econometria.csv"), index=False)
    if res.get("backtest") is not None:
        res["backtest"]["eval"].to_csv(os.path.join(carpeta, f"{j}_backtest.csv"))
        if "seg" in res["backtest"]["eval"]:
            res["backtest"]["eval"][["seg"]].sort_values("seg", ascending=False).rename_axis("modelo").to_csv(
                os.path.join(carpeta, f"{j}_tiempos_modelos.csv"))
    if res.get("meta") is not None and len(res["meta"]):
        res["meta"].to_csv(os.path.join(carpeta, f"{j}_meta_evaluador.csv"), index=False)
    if res.get("profundo"):
        pf = res["profundo"]
        pf["profunda"]["ventanas"].to_csv(os.path.join(carpeta, f"{j}_auditoria_profunda.csv"), index=False)
        pf["profunda"]["potencia"].to_csv(os.path.join(carpeta, f"{j}_potencia_mde.csv"), index=False)
        pf["monte_carlo"]["pvalores"].to_csv(os.path.join(carpeta, f"{j}_montecarlo_pvalores.csv"), index=False)
        pf["monte_carlo"]["posterior"].to_csv(os.path.join(carpeta, f"{j}_posterior_dirichlet.csv"), index=False)
    if res.get("extra"):
        x = res["extra"]
        x["rachas"].to_csv(os.path.join(carpeta, f"{j}_rachas_ww.csv"), index=False)
        x["epocas"]["rango"].to_csv(os.path.join(carpeta, f"{j}_rango_observado.csv"), index=False)
        x["epocas"]["cortes"].to_csv(os.path.join(carpeta, f"{j}_cortes_epoca.csv"), index=False)
        if x.get("diagnostico"):
            x["diagnostico"]["confiabilidad"].to_csv(os.path.join(carpeta, f"{j}_calibracion.csv"), index=False)
            x["diagnostico"]["lift"].to_csv(os.path.join(carpeta, f"{j}_lift_deciles.csv"), index=False)
    resumen = {"juego": j, "N": res.get("N"), "veredicto": res.get("veredicto"),
               "gate": res["backtest"]["gate"] if res.get("backtest") else None,
               "objetivo": res.get("objetivo"), "errores": [e["error"] for e in res["errores"]]}
    with open(os.path.join(carpeta, f"{j}_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1, default=str)


def lanzar_en_segundo_plano(cfg, juegos, carpeta="corridas"):
    """
    Lanza la auditoría en un PROCESO APARTE (independiente del navegador y de la consola que lo abrió): no se detiene
    por recargar/cerrar/suspender la pestaña de Streamlit ni por cerrar PowerShell. Escribe la configuración efectiva en
    <carpeta>/cfg_<id>.yaml y la salida en <carpeta>/corrida_<id>.log. Devuelve {pid, log, cfg}.
    Sigue sin sobrevivir a: suspensión/apagado/cierre de sesión de Windows, ni a matar el proceso a mano.
    """
    import subprocess
    os.makedirs(carpeta, exist_ok=True)
    ident = time.strftime("%Y%m%d-%H%M%S")
    ruta_cfg = os.path.abspath(os.path.join(carpeta, f"cfg_{ident}.yaml"))
    ruta_log = os.path.abspath(os.path.join(carpeta, f"corrida_{ident}.log"))
    with open(ruta_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg, default=str)), f, allow_unicode=True, sort_keys=False)
    script = os.path.abspath(__file__)
    cmd = [sys.executable, "-u", script, "--config", ruta_cfg, "--juegos", *juegos, "--sin_auto_actualizar"]
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    log = open(ruta_log, "w", encoding="utf-8")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=os.getcwd(),
                         creationflags=flags, **({} if os.name == "nt" else {"start_new_session": True}))
    return {"pid": p.pid, "log": ruta_log, "cfg": ruta_cfg, "cmd": cmd}


def correr_auditoria(cfg, juegos=None, progreso=None, graficas=True):
    """Auditoría completa multi-juego. Devuelve (run_id, {juego: resultados}). Con `caja_negra.activar` deja en
    monitor/<run_id>/ el registro de recursos y la CAUSA de fin (o la autopsia si la corrida muere sin avisar)."""
    juegos = juegos or cfg["juegos"]
    db = cfg["db"]
    audit_db.init_db(db)
    run_id = audit_db.nuevo_run_id()
    cn = bb.desde_cfg(cfg, run_id)
    if cn is not None:
        for rid, texto in bb.autopsia(os.path.dirname(cn.dir)).items():       # corridas previas que murieron sin avisar
            print(texto, flush=True)
            audit_db.log_error(f"autopsia:{rid}", RuntimeError(texto), db, mostrar=False)
        cn.iniciar({"juegos": juegos})
    audit_db.log_run(run_id, ",".join(juegos), "auditoria", cfg, audit_db.hash_codigo(CODIGO), None, db)
    out = {}
    with (cn if cn is not None else contextlib.nullcontext()):
        for i, j in enumerate(juegos):
            def prog(fr, msg, i=i, j=j):
                # los "(NN%)" de cada modelo solo actualizan estado.json; el log recibe INICIO/FIN por modelo
                msg_idx = msg.replace(f"{j}:", f"{j} ({i + 1}/{len(juegos)}):", 1) if msg.startswith(f"{j}:") else f"({i + 1}/{len(juegos)}) {msg}"
                bb.etapa(msg_idx, (i + fr) / len(juegos), registrar=not msg.endswith("%)"))
                if progreso:
                    progreso((i + fr) / len(juegos), msg_idx)
            out[j] = auditar_juego(j, cfg, run_id, prog, graficas)
    audit_db.log_run(run_id, ",".join(juegos), "auditoria", cfg, audit_db.hash_codigo(CODIGO),
                     {j: r.get("veredicto") for j, r in out.items()}, db)
    try:                                                         # misma huella CLI y UI: config, semilla, método, SHA-256 de CSV, corte
        import config_forense as _cff
        import control_center as _cc
        try:
            _cf = _cff.cargar_config_forense("config_forensic.yaml")
        except Exception:
            _cf = None
        _cc.registrar_config_run(db, run_id, cfg, _cf, juegos, metodo="auditoria", concurso_corte_train=_cc.corte_de_run(db, run_id))
    except Exception as e:
        audit_db.log_error("registrar_config_run", e, db, mostrar=False)
    if cfg.get("persistir_payload", True):                       # la interfaz recarga la última auditoría desde aquí
        try:
            audit_db.guardar_payload(run_id, out, cfg["salida_dir"], db)
        except Exception as e:                                   # nunca tumbar una corrida larga por esto
            audit_db.log_error("guardar_payload", e, db, mostrar=False)
    return run_id, out


# ----------------------------------------------------------------------------------------------
# Validación del pipeline con datos sintéticos
# ----------------------------------------------------------------------------------------------
def validar_pipeline(verbose=True):
    """
    Prueba extremo a extremo SIN red ni CSV reales: para cada juego genera sorteos justos, verifica que
    (a) los rasgos no usan el futuro, (b) el N->N+1 se registra y se evalúa, (c) la Honesty Gate queda CERRADA,
    (d) un sesgo fuerte inyectado SÍ es detectado por el forense. Devuelve DataFrame de PASS/FAIL.
    """
    filas = []
    tmp = tempfile.mkdtemp()
    db = os.path.join(tmp, "v.db")
    cfg = _merge(CFG_DEFECTO, {"db": db, "salida_dir": tmp, "forense": {"B": 30, "incluir_pesados": False},
                               "outliers": {"n_calibracion": 5000}, "econometria": {"B": 10},
                               "modelos": {"backtest": 150, "refit_cada": 75, "conjunto": ["Frecuencia", "Markov", "Ridge",
                                                                                          "Hazard_Atraso", "Shrink_Frec"]}})
    for j in gs.GAMES:
        sp = gs.spec(j)
        try:
            full = gs.simular_sorteos(sp, 500, seed=7)
            Y = gs.indicadores(full, sp)
            S = gs.sesion_codes(full, sp)
            ds1 = mf.construir_dataset(Y, S, sp)
            Y2 = Y.copy()
            Y2[250:] = 1 - Y2[250:]
            ds2 = mf.construir_dataset(Y2, S, sp)
            sin_fuga = bool(np.allclose(ds1["F"][:251], ds2["F"][:251]))
            hist = full.iloc[:499].copy()
            bt = backtest_modelos(hist, sp, cfg, db)
            obj, n = registrar_pronosticos(hist, sp, bt, "val", db)
            ev = me.evaluar_pendientes(full, sp, db)
            nn = obj == 500 and len(ev) == n and len(audit_db.pendientes(sp.clave, db)) == 0
            cerrada = bt["gate"] == "CERRADA"
            filas.append({"juego": j, "sin_fuga": sin_fuga, "N->N+1": nn, "gate_cerrada_en_justo": cerrada,
                          "estado": "PASS" if sin_fuga and nn and cerrada else "FAIL"})
        except Exception as e:
            audit_db.log_error(f"validar:{j}", e, db)
            filas.append({"juego": j, "sin_fuga": False, "N->N+1": False, "gate_cerrada_en_justo": False,
                          "estado": f"FAIL ({type(e).__name__}: {e})"})
    # sensibilidad: sesgo modular en Tris debe ser detectado
    try:
        sp = gs.spec("Tris")
        rng = np.random.default_rng(3)
        d = gs.simular_sorteos(sp, 3000, seed=3)
        x = rng.integers(0, 16, size=(3000, 5)) % 10
        for i in range(5):
            d[f"n{i + 1}"] = x[:, i]
        f = fz.correr_forense(d, sp, B=30, incluir_pesados=False, db=db)
        det = bool((f.loc[f["detector"] == "sesgo_modular", "q_BH"] < 0.01).any())
        filas.append({"juego": "Tris(sesgo modular inyectado)", "sin_fuga": True, "N->N+1": True,
                      "gate_cerrada_en_justo": True, "estado": "PASS" if det else "FAIL (no detectado)"})
    except Exception as e:
        audit_db.log_error("validar:sesgo", e, db)
        filas.append({"juego": "sesgo", "sin_fuga": False, "N->N+1": False, "gate_cerrada_en_justo": False,
                      "estado": f"FAIL ({e})"})
    df = pd.DataFrame(filas)
    if verbose:
        print(df.to_string(index=False))
    return df


# ----------------------------------------------------------------------------------------------
# Tesis
# ----------------------------------------------------------------------------------------------
def exportar_tesis(cfg, resultados):
    tablas = {}
    for j, r in resultados.items():
        N = r.get("N")
        tablas[f"mde_{j}"] = (te.mde_tabla(j, potencia=cfg["tesis"]["potencia"], N_real=N),
                              f"Efecto mínimo detectable (potencia {cfg['tesis']['potencia']:.0%}), {j}")
        if r.get("forense") is not None:
            tablas[f"forense_{j}"] = (r["forense"][["detector", "pilar", "estadistico", "p_value", "q_BH"]],
                                      f"Detectores forenses, {j}")
        if r.get("backtest") is not None:
            tablas[f"backtest_{j}"] = (r["backtest"]["eval"].reset_index().rename(columns={"index": "modelo"})[
                ["modelo", "delta_ll", "delta_ll_h1", "delta_ll_h2", "p_unilateral"]], f"Backtest walk-forward, {j}")
        if r.get("draws") is not None:
            try:
                tablas[f"placebo_{j}"] = (te.placebo_csprng(r["draws"], j, cfg["tesis"]["n_sim_placebo"]),
                                          f"Envolvente CSPRNG, {j}")
            except Exception as e:
                audit_db.log_error(f"tesis:placebo:{j}", e, cfg["db"])
    return te.exportar_latex(tablas, cfg["tesis_dir"])


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def imprimir_estado(estados):
    df = pd.DataFrame(estados)[["juego", "estado", "ultimo_concurso", "ultima_fecha", "esperada", "dias_atraso"]]
    print("\n=== Estado de los datos ===")
    print(df.to_string(index=False))


def _consola_segura():
    """En Windows la salida redirigida (Measure-Command, | tee, >) usa cp1252 y no puede imprimir α, ≥, ·: se imprime con '?' en vez de abortar."""
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _consola_segura()
    ap = argparse.ArgumentParser(description="Auditoría forense de loterías mexicanas (7 juegos)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--juegos", nargs="+", choices=list(gs.GAMES))
    ap.add_argument("--rapido", action="store_true", help="forense sin detectores pesados, B pequeño, 100k->20k calibración")
    ap.add_argument("--actualizar", action="store_true", help="solo verificar/descargar CSVs")
    ap.add_argument("--sin_auto_actualizar", action="store_true")
    ap.add_argument("--evaluar", action="store_true", help="solo evaluar predicciones pendientes N->N+1")
    ap.add_argument("--validar_pipeline", action="store_true")
    ap.add_argument("--tesis", action="store_true", help="exporta MDE/placebo/tablas LaTeX a tesis_output/")
    ap.add_argument("--backtest", type=int)
    ap.add_argument("--ventana", type=int, help="sobrescribe modelos.ventana (ej. 300 para probar ventanas cortas)")
    ap.add_argument("--modelos", choices=["rapidos", "todos"])
    ap.add_argument("--modelo", nargs="+", metavar="NOMBRE",
                    help="corre solo estos modelos (p. ej. --modelo Torch_LSTM ElasticNet); Uniforme se agrega siempre. "
                         "Tiene prioridad sobre --modelos. --modelo ? lista los nombres válidos")
    ap.add_argument("--semillas", type=int, help="repeticiones por modelo estocástico (Bonferroni sobre todas)")
    ap.add_argument("--reentrenar", action="store_true",
                    help="reentrenamiento completo: conjunto todos, 3 semillas, backtest 1000 (N>=3000) o 600, "
                         "guarda modelos en modelos_entrenados/")
    ap.add_argument("--sin_graficas", action="store_true")
    ap.add_argument("--gpu", choices=["auto", "cuda", "cpu", "numpy"],
                    help="dispositivo para los módulos PyTorch (auto: CUDA si existe, si no CPU)")
    ap.add_argument("--profundo", action="store_true",
                    help="añade auditoría profunda (VAE+PatchTST) y Monte Carlo masivo con posterior Dirichlet")
    ap.add_argument("--features_avanzadas", action="store_true",
                    help="agrega el bloque de características avanzadas (EWMA, gaps, rachas, KL/Wasserstein, CUSUM)")
    ap.add_argument("--autopsia", action="store_true",
                    help="diagnostica por qué murieron las corridas que no registraron su fin (monitor/)")
    ap.add_argument("--signal_discovery", action="store_true",
                    help="LOTTERY 3.0: motor de hipótesis + EVT/Bayes/Ising/TDA/wavelets/Fisher-Rao/KernelCPD y las 5 preguntas")
    ap.add_argument("--modo_tesis", action="store_true", help="con --signal_discovery: B=700 (resolución para BH con 12 primarias)")
    ap.add_argument("--false_positive_lab", action="store_true",
                    help="LOTTERY 5.0 Fase 2: mide FPR/FWER/FDR, selección de ventanas y falsas atribuciones sobre historiales nulos exactos")
    ap.add_argument("--reps_lab", type=int, default=100, help="con --false_positive_lab: historiales nulos por juego (defecto 100)")
    ap.add_argument("--B_lab", type=int, default=199, help="con --false_positive_lab: réplicas Monte Carlo por prueba (defecto 199)")
    ap.add_argument("--lab_detectores", default="", metavar="evt,ising,...",
                    help="con --false_positive_lab: activa detectores pesados en el laboratorio (evt,ising,geometria,wavelet,tda; gnn requiere torch/TF). "
                         "Escribe en false_positive_lab_pesado/ y un validacion_<run>.json por módulo")
    ap.add_argument("--juegos_lab", default="", help="con --false_positive_lab: juegos separados por coma (por defecto todos los válidos)")
    ap.add_argument("--nucleos", type=int, default=1,
                    help="LOTTERY 5.0: procesos de CPU: laboratorio de falsos positivos, detección temporal y, un juego por proceso, signal_discovery / forense_4_0 / forense_tesis "
                         "(defecto 1 = serie; con 6 núcleos físicos usa 5). Mismos resultados que en serie")
    ap.add_argument("--hipotesis_lab", type=int, default=0, metavar="N",
                    help="con --forense_4_0: laboratorio de hipótesis alternativas (5.0) sobre los N hallazgos más fuertes del motor")
    ap.add_argument("--deteccion_temporal", action="store_true",
                    help="LOTTERY 5.0 Fase 4: salto/tendencia/burbuja con maxT + tríos condicionados en márgenes (resultados/deteccion_temporal/)")
    ap.add_argument("--B_temporal", type=int, default=499, help="con --deteccion_temporal: réplicas Monte Carlo (defecto 499)")
    ap.add_argument("--forense_operativo", action="store_true",
                    help="LOTTERY 5.0 Fase 5: lee Data/operativo/<tipo>.csv (mediciones_bolas, maquinas, juegos_bolas, mantenimiento, ambiente, "
                         "trayectorias); lo que falte queda PENDIENTE_DE_INSTRUMENTACION")
    ap.add_argument("--forense_4_0", action="store_true",
                    help="LOTTERY 4.0: investigación forense (integridad, descubrimiento, confirmación, atribución, físico, controles)")
    ap.add_argument("--perfil_forense", default=None, choices=["DISCOVERY", "CONFIRMATORY", "PHYSICAL_FORENSICS", "DEEP_RESEARCH",
                                                               "CONTINUOUS_MONITORING"], help="con --forense_4_0 (defecto: el de config_forensic.yaml)")
    ap.add_argument("--config_forense", default="config_forensic.yaml", help="con --forense_4_0: ruta del YAML forense")
    ap.add_argument("--escenarios_4_0", action="store_true",
                    help="LOTTERY 4.0: mide detección/falsos positivos en los 13 escenarios sintéticos (verdad conocida)")
    ap.add_argument("--reps_escenarios", type=int, default=10, help="con --escenarios_4_0: réplicas por escenario")
    ap.add_argument("--pipeline_datos", action="store_true",
                    help="LOTTERY 3.0: data lake de 6 capas (raw inmutable, validado, derivado, features) + linaje en SQLite")
    ap.add_argument("--forense_tesis", action="store_true",
                    help="batería 2.0-thesis (NIST, Dieharder, información, física, regímenes) con FDR sobre toda la batería")
    ap.add_argument("--capa4", action="store_true",
                    help="modelos de conjunto + walk-forward anidado + SPA/RC + ensamble (resultados/capa4/)")
    ap.add_argument("--validacion_negativa", action="store_true",
                    help="8 escenarios con mecanismo conocido (falsos positivos, potencia, integridad, cambio de reglas)")
    ap.add_argument("--curvas_potencia", action="store_true", help="curvas de potencia vs tamaño de efecto (CSV + PNG)")
    ap.add_argument("--economia", action="store_true",
                    help="Capa 5: EV, bolsa de equilibrio y cota de la anti-aglomeración (resultados/economia/)")
    ap.add_argument("--actualizar_pozos", action="store_true", help="actualiza Data/pozos_vigentes.json desde loterianacional.gob.mx")
    ap.add_argument("--bolsa", type=float, help="con --economia: premio mayor en MXN (por defecto economia.bolsa)")
    ap.add_argument("--otros_boletos", type=int, help="con --economia: boletos de los demás jugadores (supuesto)")
    ap.add_argument("--ciclo_sellado", action="store_true",
                    help="LOTTERY 5.0: evalúa los sellos pendientes y sella (ex-ante) un boleto por método pre-registrado + control uniforme "
                         "para el siguiente sorteo de cada juego AL DÍA (corre --pronostico antes para que existan las predicciones)")
    ap.add_argument("--informe_sellos", action="store_true",
                    help="informe estadístico exacto del desempeño de los sellos evaluados contra el azar (resultados/ciclo_sellado/)")
    ap.add_argument("--ciclo_billete", action="store_true",
                    help="Superior/Mayor/Zodiaco: baja la lista de premios nueva, evalúa sellos y sella números ex-ante (Data/billete, registros/ DB)")
    ap.add_argument("--auditoria_billete", action="store_true",
                    help="re-audita (uniformidad/independencia/NIST) el historial de Superior, Mayor y Zodiaco si la última tiene >= 28 días "
                         "(resultados/auditoria_billete/); con --forzar_auditoria_billete siempre")
    ap.add_argument("--forzar_auditoria_billete", action="store_true", help="con --auditoria_billete: corre aunque no hayan pasado 28 días")
    ap.add_argument("--informe_billete", action="store_true",
                    help="informe estadístico de los sellos de billete evaluados contra el azar (resultados/ciclo_billete/)")
    ap.add_argument("--auditoria_loteria", metavar="CSV",
                    help="auditoría de uniformidad/independencia/NIST de sorteos de billete (Superior) desde el CSV de listas_premios.py leer "
                         "(resultados/auditoria_loteria/)")
    ap.add_argument("--loteria_nombre", default="Superior", help="con --auditoria_loteria: nombre del sorteo")
    ap.add_argument("--loteria_espacio", type=int, default=60000,
                    help="con --auditoria_loteria: cuántos números distintos existen (Superior: 60000 = 00000..59999)")
    ap.add_argument("--latex_2_0", action="store_true",
                    help="arma tesis_output/main_2_0.tex con los CSV de resultados/ de todas las capas")
    ap.add_argument("--pronostico", action="store_true",
                    help="pronóstico N+1 con modelos guardados; reentrena SOLO los que ya cumplieron su periodo")
    ap.add_argument("--plan", action="store_true", help="con --pronostico: muestra qué toca reentrenar y no hace nada más")
    ap.add_argument("--forzar_entrenamiento", action="store_true", help="con --pronostico: reentrena todo aunque no toque")
    ap.add_argument("--solo_cargar", action="store_true", help="con --pronostico: nunca entrena, solo usa lo guardado")
    ap.add_argument("--ganadores", action="store_true",
                    help="actualiza los archivos de ganadores y prueba la anti-selección con coganadores reales")
    ap.add_argument("--aplicar_pesos", action="store_true", help="con --ganadores: guarda Data/pesos_popularidad.json")
    ap.add_argument("--info_gpu", action="store_true", help="muestra el estado de PyTorch/CUDA/VRAM y termina")
    ap.add_argument("--reporte_telegram", action="store_true",
                    help="genera el reporte de muestra/avance/recordatorio GPU y lo envía por Telegram si hay credenciales")
    ap.add_argument("--forzar_telegram", action="store_true",
                    help="con --reporte_telegram: envía aunque no haya cambios respecto al último reporte")
    ap.add_argument("--logs_ciclo", default="logs_ciclo", help="con --reporte_telegram: carpeta de logs del ciclo")
    a = ap.parse_args(argv)
    cfg = cargar_config(a.config)
    if a.rapido:
        cfg = _merge(cfg, {"forense": {"B": 40, "incluir_pesados": False}, "outliers": {"n_calibracion": 20000}})
    if a.backtest:
        cfg["modelos"]["backtest"] = a.backtest
    if a.ventana:
        cfg["modelos"]["ventana"] = a.ventana
    if a.modelos:
        cfg["modelos"]["conjunto"] = a.modelos
    if a.modelo:
        if a.modelo == ["?"]:
            print("Modelos válidos:", ", ".join(mf.TODOS))
            return 0
        cfg["modelos"]["conjunto"] = validar_nombres_modelo(a.modelo)
    if a.semillas:
        cfg["modelos"]["semillas"] = a.semillas
    if a.gpu:
        cfg["gpu_y_avanzado"]["dispositivo"] = a.gpu
    if a.profundo:
        cfg["gpu_y_avanzado"]["auditoria_profunda"]["activar"] = True
        cfg["gpu_y_avanzado"]["monte_carlo"]["activar"] = True
    if a.features_avanzadas:
        cfg["gpu_y_avanzado"]["features_avanzadas"] = True
    if a.info_gpu:
        for k, v in gestor_desde_cfg(cfg).info().items():
            print(f"{k:22s}: {v}")
        return
    if a.autopsia:
        c = cfg.get("caja_negra", {}) or {}
        carp = c.get("carpeta") or os.path.join(os.path.dirname(os.path.abspath(cfg["db"])), "monitor")
        res_a = bb.autopsia(carp)
        print("\n\n".join(res_a.values()) if res_a else "Todas las corridas registraron su fin (o siguen en ejecución).")
        return
    if a.ganadores:
        import ganadores as gan_mod
        audit_db.init_db(cfg["db"])
        r = gan_mod.analizar_coganadores(cfg["data_dir"], alpha=cfg["alpha"], db=cfg["db"])
        inf = r["informe"]
        print(f"Ganadores: {inf['estado']} · {inf['filas']} filas · {inf['ruta']}")
        print(inf["faltantes"].to_string(index=False))
        os.makedirs(cfg["salida_dir"], exist_ok=True)
        for nom in ("razon", "popularidad", "mapeo"):
            r[nom].to_csv(os.path.join(cfg["salida_dir"], f"ganadores_{nom}.csv"), index=False)
        print(r["razon"].round(4).to_string(index=False))
        print("\n" + r["veredicto"])
        if a.aplicar_pesos and r["cambios_pesos"]:
            print("pesos ->", gan_mod.guardar_pesos(r["pesos_calibrados"], os.path.join(cfg["data_dir"], "pesos_popularidad.json")))
        return
    if a.reentrenar:
        cfg["modelos"].update({"conjunto": "todos", "semillas": 3, "backtest_auto": True})
        cfg["persistir_modelos"] = True
    juegos = a.juegos or cfg["juegos"]
    audit_db.init_db(cfg["db"])
    try:
        if a.validar_pipeline:
            df = validar_pipeline()
            sys.exit(0 if df["estado"].eq("PASS").all() else 1)
        if a.validacion_negativa or a.curvas_potencia:
            import validacion_negativa as vneg
            carpeta = os.path.join(cfg["salida_dir"], "validacion_negativa")
            os.makedirs(carpeta, exist_ok=True)
            vc = cfg.get("validacion", {})
            for j in juegos:                # no necesita datos reales: todo es simulado
                if a.validacion_negativa:
                    t = vneg.correr_validacion(j, int(vc.get("N", 1000)), int(vc.get("reps", 20)), cfg.get("seed", 0),
                                               float(vc.get("alfa", 0.05)), int(vc.get("B", 40)))
                    t.to_csv(os.path.join(carpeta, f"{j}_escenarios.csv"), index=False)
                    print(f"\n## {j}: validación negativa\n{t.round(3).to_string(index=False)}")
                if a.curvas_potencia:
                    cc = vc.get("curvas", {})
                    import pandas as _pd
                    cur = _pd.concat([vneg.curva_potencia(j, int(vc.get("N", 1000)), tp, reps=int(cc.get("reps", 30)),
                                                          seed=cfg.get("seed", 0), B=int(vc.get("B", 40)))
                                      for tp in cc.get("tipos", ["sesgo", "deriva", "repeticion"])])
                    cur.to_csv(os.path.join(carpeta, f"{j}_potencia.csv"), index=False)
                    print(f"{j}: curva de potencia ->", vneg.graficar_potencia(cur, os.path.join(carpeta, f"{j}_potencia.png")))
            return
        if a.actualizar_pozos:
            import economia as eco
            r = eco.actualizar_pozos_vigentes(cfg["data_dir"])
            print(f"[pozos] actualizados={r['actualizados']} -> {r['ruta']}")
            for err in r["errores"]:
                sys.stderr.write(f"[AVISO][pozos] {err}\n")
            return
        if a.economia:
            import economia as eco
            if cfg["auto_actualizar"] and not a.sin_auto_actualizar:
                rp = eco.actualizar_pozos_vigentes(cfg["data_dir"])
                if rp["actualizados"]:
                    print(f"[economia] pozos actualizados: {', '.join(rp['actualizados'])}")
                for err in rp["errores"]:
                    sys.stderr.write(f"[AVISO][pozos] {err}\n")
            carpeta = os.path.join(cfg["salida_dir"], "economia")
            os.makedirs(carpeta, exist_ok=True)
            ce = cfg.get("economia", {})
            ruta_pesos = os.path.join(cfg["data_dir"], "pesos_popularidad.json")
            if os.path.exists(ruta_pesos):                       # pesos calibrados con --ganadores --aplicar_pesos (antes solo los usaba la UI)
                import ganadores as gan_mod
                gan_mod.aplicar_pesos_popularidad(json.load(open(ruta_pesos, encoding="utf-8")))
                print(f"[economia] pesos de popularidad calibrados aplicados desde {ruta_pesos}")
            for j in juegos:
                bol, otros, fb, fo = eco.bolsa_vigente(j, cfg["data_dir"], ce, a.bolsa, a.otros_boletos)
                print(f"\n[economia] {j}: bolsa {bol:,.0f} ← {fb}; boletos ajenos {otros:,} ← {fo}")
                r = eco.resumen_economico(j, bol, None,
                                          otros, ce.get("beta"),
                                          float(ce.get("impuesto", 0.0)), int(ce.get("n_boletos", 5)), cfg.get("seed", 0))
                print("\n## " + r["texto"])
                for nom, t in (("boletos", r["boletos"]), ("curva", r["curva"]), ("sensibilidad", r["sensibilidad"])):
                    if t is not None:
                        t.to_csv(os.path.join(carpeta, f"{j}_{nom}.csv"), index=False)
            return
        if a.informe_sellos:
            import ciclo_sellado as cs
            r = cs.informe(cfg["db"], cfg, juegos, os.path.join(cfg["salida_dir"], "ciclo_sellado"))
            print(r["md"])
            return
        if a.reporte_telegram:
            import reporte_telegram as rt
            r = rt.ejecutar_reporte(cfg, juegos=juegos, logs_dir=a.logs_ciclo,
                                    salida_dir=os.path.join(cfg["salida_dir"], "ciclo_sellado"),
                                    forzar=a.forzar_telegram)
            print(r["texto"])
            print(f"\n[telegram] enviado={r['envio']['enviado']} ({r['envio']['motivo']})")
            return
        if a.auditoria_billete:
            import sellado_billete as sb
            r = sb.reauditar(os.path.join(cfg["data_dir"], "billete"), os.path.join(cfg["salida_dir"], "auditoria_billete"),
                             forzar=a.forzar_auditoria_billete)
            print(r["omitido"] or f"re-auditado: {r['corrio']}")
            return
        if a.ciclo_billete or a.informe_billete:
            import sellado_billete as sb
            if a.ciclo_billete:
                r = sb.ciclo(cfg["db"], os.path.join(cfg["data_dir"], "billete"), os.path.join(cfg["salida_dir"], "billete_pdfs"), cfg=cfg,
                             seed=cfg.get("seed", 0))
                print(json.dumps({k: v for k, v in r.items() if k != "actualizados"}, ensure_ascii=False, indent=1, default=str))
                for j, u in r["actualizados"].items():
                    print(f"{j}: nuevos={u['nuevos']} huecos={u['huecos']}")
            if a.informe_billete:
                print(sb.informe(cfg["db"], cfg, os.path.join(cfg["salida_dir"], "ciclo_billete"))["md"])
            return
        if a.auditoria_loteria:
            import auditoria_loteria as al
            cal = cfg.get("auditoria_loteria") or {}
            _args = (os.path.join(cfg["salida_dir"], "auditoria_loteria"), int(cal.get("B", 5000)),
                     int(cal.get("B_nist", 1000)), int(cal.get("semilla", 0)), float(cal.get("alpha", 0.05)))
            if "signo" in open(a.auditoria_loteria, encoding="utf-8").readline():      # CSV largo del Zodiaco
                r = al.informe_zodiaco(a.auditoria_loteria, a.loteria_nombre, *_args)
            else:
                r = al.informe(a.auditoria_loteria, a.loteria_nombre, a.loteria_espacio, *_args)
            print(r["md"])
            return
        if a.latex_2_0:
            import latex_tesis as lt
            main, tabs, figs, avisos = lt.exportar_latex_2_0(cfg["salida_dir"], cfg["tesis_dir"])
            print(f"{main}: {len(tabs)} tablas, {len(figs)} figuras")
            for av in avisos:
                sys.stderr.write(f"[AVISO] {av}\n")
            return
        auto = cfg["auto_actualizar"] and not a.sin_auto_actualizar
        estados = dl.verificar_y_actualizar_datos(juegos, auto, cfg["data_dir"], db=cfg["db"])
        imprimir_estado(estados)
        if a.actualizar:
            return
        validos = [e["juego"] for e in estados if e["estado"] in ("AL DÍA", "DESACTUALIZADO")]
        omit = [e["juego"] for e in estados if e["juego"] not in validos]
        if omit:
            sys.stderr.write(f"[AVISO] juegos omitidos por falta de datos: {omit}\n")
        if a.evaluar:
            for j in validos:
                d = gs.cargar_sorteos(j, cfg["data_dir"])
                ev = me.evaluar_pendientes(d, j, cfg["db"])
                print(f"{j}: {len(ev)} predicciones evaluadas")
                audit_db.registrar_paso(audit_db.nuevo_run_id(), gs.spec(j).clave, "verificacion", "COMPLETA",
                                        int(d["concurso"].max()), f"{len(ev)} evaluadas", ruta=cfg["db"])
                r = me.reporte_meta(d, j, cfg["db"], cfg["alpha"])
                if len(r):
                    print(r.round(4).to_string(index=False))
            return
        if a.ciclo_sellado:
            import ciclo_sellado as cs
            r = cs.ciclo(cfg, validos, {e["juego"]: e["estado"] for e in estados})
            print(f"Ciclo sellado (protocolo {r['protocolo_sha']}): {len(r['evaluados'])} evaluados · {len(r['sellados'])} sellados · "
                  f"{len(r['omitidos'])} omitidos")
            for e in r["evaluados"]:
                print(f"  EVALUADO {e['sello_id']}: aciertos={e['aciertos']} resultado={e['resultado']}")
            for s_ in r["sellados"]:
                print(f"  SELLADO  {s_['juego']} concurso {s_['concurso']} {s_['metodo']}: {s_['boleto']} · {s_['sello_id']} · {s_['ts_utc']}")
            for j_, m_ in r["omitidos"]:
                print(f"  omitido  {j_}: {m_}")
            for e in r["errores"]:
                sys.stderr.write(f"   [ERROR] {e}\n")
            if r["errores"]:
                sys.exit(1)
            return
        if a.capa4:
            import modelos_conjunto as mcj
            carpeta = os.path.join(cfg["salida_dir"], "capa4")
            os.makedirs(carpeta, exist_ok=True)
            ec = cfg.get("ensemble", {})
            for j in validos:
                r = mcj.correr_capa4(gs.cargar_sorteos(j, cfg["data_dir"]), j, int(ec.get("K_externo", 5)),
                                     float(ec.get("min_train", 0.4)), int(ec.get("B_boot", 1000)), cfg.get("seed", 0),
                                     ec.get("modelos"))
                r["modelos"].to_csv(os.path.join(carpeta, f"{j}_modelos.csv"), index=False)
                print(f"\n## {j}\n{r['modelos'].round(4).to_string(index=False)}\n   contraste: "
                      f"{ {k: round(v, 4) for k, v in r['contraste'].items()} }\n   ensamble: {r['ensamble']}\n   {r['texto']}")
            return
        if a.signal_discovery:
            scfg = dict(cfg.get("signal_discovery", {}))
            if a.modo_tesis:
                scfg.update({"B": 700, "B_modulos": 700})
            import paralelo
            import paralelo_juegos as pj
            par = paralelo.nucleos_utiles(a.nucleos) > 1 and len(validos) > 1
            tareas = [(j, cfg, scfg, f"[{j}] " if par else "") for j in (pj.ordenar_por_carga(validos, cfg) if par else validos)]
            if pj.emitir(paralelo.iterar(pj.signal_discovery_juego, tareas, a.nucleos)):
                sys.exit(1)
            return
        if a.deteccion_temporal:
            import deteccion_temporal as dtm
            carpeta = os.path.join(cfg["salida_dir"], "deteccion_temporal")
            os.makedirs(carpeta, exist_ok=True)
            for j in validos:
                d = gs.cargar_sorteos(j, cfg["data_dir"])
                r = dtm.detectar(d, j, B=a.B_temporal, seed=cfg["seed"], alpha=cfg["alpha"], nucleos=a.nucleos)
                r["tabla"].to_csv(os.path.join(carpeta, f"{j}_temporal.csv"), index=False)
                tr = dtm.trios_dado_marginales(d, j, B=min(a.B_temporal, 200), seed=cfg["seed"])
                print(f"\n## {j}: N={r['N']} · significativos (α={r['alpha']}) = {r['n_significativos']}"
                      + (" · SIN RESOLUCIÓN (sube --B_temporal)" if r["sin_resolucion"] else ""))
                print(r["tabla"].head(5).to_string(index=False))
                print("   tríos|márgenes:", ("p=%.4f (B=%d)" % (tr["p"], tr["B"])) if tr["aplica"] else tr["nota"])
                print("   " + r["advertencia"])
            return
        if a.forense_operativo:
            import forense_operativo as fop
            import pandas as _pd
            carpeta_in = os.path.join(cfg["data_dir"], "operativo")
            tablas = {}
            for t in fop.ESQUEMAS:
                rt = os.path.join(carpeta_in, t + ".csv")
                if os.path.exists(rt):
                    tablas[t] = _pd.read_csv(rt)
            for j in validos:
                r = fop.forense_operativo(gs.cargar_sorteos(j, cfg["data_dir"]), j, tablas=tablas or None, seed=cfg["seed"])
                print(f"\n## {j}: tablas con datos = {sorted(tablas) or 'ninguna'}")
                print("   estado:", r["estado"])
                for t, v in r["validacion"].items():
                    if v["errores"]:
                        print(f"   ERRORES en {t}:", v["errores"])
                for k in ("asociacion", "eventos_vs_cambios"):
                    if k in r:
                        print("  ", k, r[k])
            if not tablas:
                print(f"\nSin datos operativos en {carpeta_in}: todo queda {fop.PENDIENTE}. No se inventó nada.")
            return
        if a.false_positive_lab:
            import false_positive_lab as fpl
            dets = [x for x in a.lab_detectores.split(",") if x.strip()]
            jl = [x.strip() for x in a.juegos_lab.split(",") if x.strip()]
            if jl:
                mal = [x for x in jl if x not in validos]
                if mal:
                    sys.exit(f"--juegos_lab: juegos no válidos {mal}; válidos: {list(validos)}")
                validos = jl
            o = fpl.correr_laboratorio(tuple(validos), N=1500, reps=a.reps_lab, B=a.B_lab, seed=cfg["seed"], alpha=cfg["alpha"],
                                       cfg_sd=fpl.cfg_sd_con_detectores(dets) if dets else None,
                                       progreso=lambda f, m: print(f"[{f * 100:5.1f}%] {m}"),
                                       salida_dir=os.path.join(cfg["salida_dir"], "false_positive_lab_pesado" if dets else "false_positive_lab"),
                                       db=cfg["db"], nucleos=a.nucleos)
            print(o["informe_md"])
            return
        if a.forense_4_0:
            import config_forense as cff
            import forense_investigacion as fin
            carpeta = os.path.join(cfg["salida_dir"], "forense_4_0")
            os.makedirs(carpeta, exist_ok=True)
            cff.cargar_config_forense(a.config_forense, a.perfil_forense)      # valida el YAML antes de repartir
            import paralelo
            import paralelo_juegos as pj
            par = paralelo.nucleos_utiles(a.nucleos) > 1 and len(validos) > 1
            tareas = [(j, cfg, a.config_forense, a.perfil_forense, a.hipotesis_lab, f"[{j}] " if par else "") for j in (pj.ordenar_por_carga(validos, cfg) if par else validos)]
            if pj.emitir(paralelo.iterar(pj.forense_4_0_juego, tareas, a.nucleos)):
                sys.exit(1)
            return
        if a.escenarios_4_0:
            import simulador_escenarios as sce
            tabla = sce.medir(reps=a.reps_escenarios, seed=cfg["seed"], progreso=lambda f, m: print(f"[{f * 100:5.1f}%] {m}"))
            carpeta = os.path.join(cfg["salida_dir"], "forense_4_0")
            os.makedirs(carpeta, exist_ok=True)
            tabla.to_csv(os.path.join(carpeta, "escenarios_sinteticos.csv"), index=False)
            print(tabla.to_string(index=False))
            return
        if a.pipeline_datos:
            import data_engineering as de
            dcfg = cfg.get("data_engineering", {})
            for j in validos:
                ruta = os.path.join(cfg["data_dir"], gs.spec(j).archivo)
                if not os.path.exists(ruta):
                    sys.stderr.write(f"   [{j}] no existe {ruta}\n")
                    continue
                r = de.correr_pipeline(ruta, j, base=dcfg.get("base", cfg["data_dir"]), db=cfg["db"], semilla=cfg["seed"],
                                       estricto=bool(dcfg.get("estricto", False)),
                                       version_reglas=dcfg.get("version_reglas", de.VERSION_REGLAS_DEF))
                print(f"{j}: {r['validacion']['filas_validas']}/{r['validacion']['filas_entrada']} filas válidas; "
                      f"sha256={r['hash_datos'][:16]}…; formato={r['manifiesto']['formato']}; errores={r['validacion']['errores']}")
            return
        if a.forense_tesis:
            import forense_tesis as ft
            carpeta = os.path.join(cfg["salida_dir"], "forense_tesis")
            os.makedirs(carpeta, exist_ok=True)
            import paralelo
            import paralelo_juegos as pj
            par = paralelo.nucleos_utiles(a.nucleos) > 1 and len(validos) > 1
            tareas = [(j, cfg, tuple(validos), f"[{j}] " if par else "") for j in (pj.ordenar_por_carga(validos, cfg) if par else validos)]
            if pj.emitir(paralelo.iterar(pj.forense_tesis_juego, tareas, a.nucleos)):
                sys.exit(1)
            return
        if a.pronostico:
            import produccion as prod
            if a.plan:
                print(prod.plan(cfg, validos).to_string(index=False))
                return
            for j in validos:                                    # primero se califican las predicciones pendientes
                me.evaluar_pendientes(gs.cargar_sorteos(j, cfg["data_dir"]), j, cfg["db"])
            modo = "forzar" if a.forzar_entrenamiento else ("nunca" if a.solo_cargar else "auto")
            r = prod.ejecutar(cfg, validos, modo=modo)
            print(r.drop(columns=["objetivo"]).to_string(index=False))
            print("\nAcciones:", r["accion"].value_counts().to_dict())
            return
        t0_aud = time.time()
        run_id, res = correr_auditoria(cfg, validos, progreso=lambda f, m: print(f"[{f * 100:5.1f}%] {m}"),
                                       graficas=not a.sin_graficas)
        dur_aud = time.time() - t0_aud
        print(f"\nrun_id = {run_id}")
        for j, r in res.items():
            print(f"\n## {j}: {r.get('veredicto')}")
            if r.get("pronostico"):
                p = r["pronostico"]
                print(f"   Pronóstico N+1 (concurso {r.get('objetivo')}): {p['origen']}"
                      + (f" -> boleto {p['boleto']}" if p["boleto"] else ""))
            for e in r["errores"]:
                sys.stderr.write(f"   [ERROR en {e['paso']}] {e['error']}\n")
        if a.reentrenar:
            tab = tabla_reentrenamiento(res)
            print("\n=== Resumen del reentrenamiento ===")
            print(tab.round(5).to_string(index=False))
            carpeta = os.path.join(cfg["salida_dir"], run_id)
            os.makedirs(carpeta, exist_ok=True)
            tab.to_csv(os.path.join(carpeta, "reentrenamiento_resumen.csv"), index=False)
        if a.tesis:
            print("\nTesis:", exportar_tesis(cfg, res))
        try:
            import reporte_telegram as rt
            tit = "Reentrenamiento GPU" if a.reentrenar else "Auditoría completa"
            env = rt.notificar_fin_corrida(cfg, run_id, res, duracion_s=dur_aud, titulo=tit)
            if env["enviado"]:
                print("[telegram] notificación de fin (100%) enviada")
            else:
                print(f"[telegram] fin (100%) sin enviar ({env['motivo']})")
        except Exception as e_tg:
            sys.stderr.write(f"[AVISO][telegram] no se pudo notificar fin: {e_tg}\n")
    except SystemExit:
        raise
    except Exception as e:
        audit_db.log_error("lottery_master", e, cfg["db"])
        sys.exit(2)


if __name__ == "__main__":
    main()
