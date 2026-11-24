#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
false_positive_lab.py - Laboratorio de falsos positivos (LOTTERY 5.0, Fase 2).

Mide, con simulación y no por suposición, qué tan bien calibrada está la batería forense:
  1. FPR por detector (prueba), familia (módulo), juego: P(p_mc < α) bajo historiales NULOS EXACTOS (gs.simular_sorteos = sorteo
     uniforme sin reemplazo, el mecanismo físico declarado). IC95 de Clopper-Pearson, KS contra U(0,1) y error de calibración
     (desviación media |F_emp(u) − u|). Veredicto por detector: ANTICONSERVADOR (mal calibrado: el IC está por encima de α) |
     CONSERVADOR | CALIBRADO | SIN_RESOLUCION (con B réplicas el menor p posible es 1/(B+1) ≥ α: no puede rechazar nunca (se rechaza con p < α); es un
     límite de configuración, NO un defecto del detector).
  2. FWER/FDR de la familia completa de primarios tras BH (en nulo global FDR = FWER).
  3. Efecto de selección retrospectiva de ventanas: elegir a posteriori la mejor de W ventanas infla el error; se mide la inflación
     y cuánto la corrige Bonferroni/Šidák.
  4. Falsas atribuciones a factores (máquina/conjunto/época...) con registros ALEATORIOS (no hay factor real) y error de atribución
     bajo una alternativa con factor conocido.
  5. Potencia/sensibilidad, especificidad, FDR de mezcla (nulos + alternativas) y retardo de detección de un detector de referencia.
Todo reproducible: semilla por historial = semilla_base + índice. Los informes separan FALLO DEL DETECTOR de LIMITACIÓN DE POTENCIA.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import games_spec as gs
from mc_adaptativo import ic_clopper_pearson

CFG_SD_LIGERO = {"hipotesis": True, "evt": False, "ising": False, "geometria": False, "wavelet": False, "tda": False,
                 "kernel_cpd": True, "bayes": False, "gnn": False, "estabilidad": False}
GRILLA_U = (0.01, 0.02, 0.05, 0.10, 0.20, 0.50)


# ----------------------------------------------------------------------------------------------
# Veredictos y métricas de calibración
# ----------------------------------------------------------------------------------------------
def veredicto_calibracion(k, n, alpha, p_min_posible=None):
    """-> (veredicto, IC95). SIN_RESOLUCION si 1/(B+1) > α; ANTICONSERVADOR si el IC queda por encima de α."""
    lo, hi = ic_clopper_pearson(int(k), int(n))
    if p_min_posible is not None and p_min_posible >= alpha:
        return "SIN_RESOLUCION", (lo, hi)
    if lo > alpha:
        return "ANTICONSERVADOR", (lo, hi)
    if hi < alpha / 2 and n >= 200:
        return "CONSERVADOR", (lo, hi)
    return "CALIBRADO", (lo, hi)


def error_calibracion(p, grilla=GRILLA_U):
    """Desviación media y máxima |F_emp(u) − u| de los p observados bajo H0 (con p discretos hay un sesgo ≤ 1/(B+1))."""
    p = np.asarray(p, float)
    p = p[np.isfinite(p)]
    if not len(p):
        return {"ece": float("nan"), "max": float("nan")}
    d = np.array([abs(float((p <= u).mean()) - u) for u in grilla])
    return {"ece": float(d.mean()), "max": float(d.max())}


# ----------------------------------------------------------------------------------------------
# 1-2. Batería sobre historiales nulos
# ----------------------------------------------------------------------------------------------
def correr_nulos(juego, N=1500, reps=100, B=99, seed=0, cfg_sd=None, progreso=None, alpha=0.05):
    """Signal Discovery completo sobre `reps` historiales nulos exactos. -> DataFrame (una fila por rep × prueba)."""
    import signal_discovery as sd
    sp = gs.spec(juego)
    c = dict(CFG_SD_LIGERO)
    c.update(cfg_sd or {})
    c.update({"B": B, "B_modulos": B})
    filas = []
    for r in range(reps):
        d = gs.simular_sorteos(sp.clave, N, seed=seed + 1_000 * (r + 1))
        res = sd.correr_signal_discovery(d, sp, cfg=c, seed=seed + r)
        t = res["hallazgos"]
        for _, x in t.iterrows():
            filas.append({"juego": sp.clave, "rep": r, "modulo": x["modulo"], "prueba": x["prueba"], "p_mc": float(x["p_mc"]),
                          "q_BH": float(x["q_BH"]) if np.isfinite(x["q_BH"]) else np.nan, "primaria": bool(x["primaria"]),
                          "p_min_posible": float(x["p_min_posible"]), "estado": x["estado"]})
        # Ventaja fuera de muestra (EWMA, GNN_SAGE): "rechazo" = ventaja_medible (IC95 de la ganancia de información > 0 en marginal y conjunta).
        # No es un p-valor: se codifica 0.0 (rechazo) / 1.0 (no) y NO es primaria; KS y ECE de estas filas no tienen sentido.
        vent = res.get("ventaja_oos")
        if vent is not None and len(vent):
            for _, x in vent.iterrows():
                mod = "gnn" if str(x["modelo"]).upper().startswith("GNN") else "ventaja_oos"
                filas.append({"juego": sp.clave, "rep": r, "modulo": mod, "prueba": f"{x['modelo']}: ventaja OOS medible",
                              "p_mc": 0.0 if bool(x["ventaja_medible"]) else 1.0, "q_BH": np.nan, "primaria": False,
                              "p_min_posible": 0.0, "estado": "NA"})
        if progreso:
            progreso((r + 1) / reps, f"{sp.clave}: historial nulo {r + 1}/{reps}")
    return pd.DataFrame(filas)


def tabla_fpr(df, alpha=0.05):
    """FPR por detector (modulo, prueba) y por familia (modulo). Columnas: tasa, IC95, veredicto, KS, error de calibración."""
    filas = []
    for (j, mod, pru), g in df.groupby(["juego", "modulo", "prueba"], sort=False):
        p = g["p_mc"].to_numpy(float)
        p = p[np.isfinite(p)]
        n = len(p)
        if not n:
            continue
        k = int((p < alpha).sum())
        v, ic = veredicto_calibracion(k, n, alpha, float(g["p_min_posible"].max()))
        ks = stats.kstest(p, "uniform").pvalue if n >= 20 else float("nan")
        ec = error_calibracion(p)
        filas.append({"juego": j, "modulo": mod, "prueba": pru, "primaria": bool(g["primaria"].iloc[0]), "n": n, "rechazos": k,
                      "FPR": k / n, "IC95": (round(ic[0], 4), round(ic[1], 4)), "alpha": alpha, "veredicto": v,
                      "p_min_posible": float(g["p_min_posible"].max()), "KS_p": ks, "ECE": ec["ece"], "ECE_max": ec["max"]})
    return pd.DataFrame(filas)


def tabla_familias(df, alpha=0.05):
    """FPR por familia (módulo: ¿alguna de sus pruebas p<α en un historial nulo?) y FWER/FDR de los primarios tras BH."""
    filas = []
    for (j, mod), g in df.groupby(["juego", "modulo"], sort=False):
        por_rep = g.groupby("rep")["p_mc"].min()
        n = len(por_rep)
        m = g["prueba"].nunique()
        k = int((por_rep < alpha).sum())
        filas.append({"juego": j, "nivel": f"familia:{mod}", "pruebas": m, "n": n, "rechazos": k, "tasa_alguna_p<α": k / n,
                      "esperada_si_indep": 1 - (1 - alpha) ** m})
    out = pd.DataFrame(filas)
    prim = df[df["primaria"]]
    glob = []
    for j, g in prim.groupby("juego", sort=False):
        por_rep = g.groupby("rep")["q_BH"].min()
        n = len(por_rep)
        k = int((por_rep < alpha).sum())
        lo, hi = ic_clopper_pearson(k, n)
        glob.append({"juego": j, "nivel": "FWER_primarios_BH", "pruebas": int(g["prueba"].nunique()), "n": n, "rechazos": k,
                     "tasa_alguna_p<α": k / n, "IC95": (round(lo, 4), round(hi, 4)),
                     "veredicto": "ANTICONSERVADOR" if lo > alpha else "CONTROLADO",
                     "nota": "En nulo global FDR = FWER = P(alguna primaria sobrevive a BH)."})
    return out, pd.DataFrame(glob)


# ----------------------------------------------------------------------------------------------
# 3. Selección retrospectiva de ventanas
# ----------------------------------------------------------------------------------------------
def _p_chi2_frecuencias(Y):
    """p analítico (Pearson, gl=K-1) de uniformidad de las frecuencias de una ventana (Y: (L,K) binaria)."""
    L, K = Y.shape
    c = Y.sum(0)
    e = Y.mean() * L                                       # frecuencia esperada por salida (probabilidad uniforme exacta)
    chi = float(((c - e) ** 2 / max(e, 1e-12)).sum())
    return float(stats.chi2.sf(chi, K - 1))


def efecto_seleccion_ventanas(juego, N=1500, reps=300, longitud=200, paso=50, seed=0, alpha=0.05):
    """
    Bajo el nulo: para cada historial se evalúan W ventanas deslizantes y se queda con la de menor p.
      naive      : P(min p < α)                       (selección retrospectiva sin corregir)  -> debe INFLARSE
      bonferroni : P(W·min p < α)                      -> debe quedar <= α
      sidak      : P(1 − (1 − min p)^W < α)            -> debe quedar <= α
    Las ventanas se traslapan, así que las correcciones son conservadoras (no exactas).
    """
    sp = gs.spec(juego)
    naive = bonf = sid = 0
    W = 0
    for r in range(reps):
        d = gs.simular_sorteos(sp.clave, N, seed=seed + 7 * (r + 1))
        Y = gs.indicadores(d.reset_index(drop=True), sp)
        ps = [_p_chi2_frecuencias(Y[a:a + longitud]) for a in range(0, N - longitud + 1, paso)]
        W = len(ps)
        mn = min(ps)
        naive += mn < alpha
        bonf += min(1.0, W * mn) < alpha
        sid += (1 - (1 - mn) ** W) < alpha
    f = lambda k: {"tasa": k / reps, "IC95": tuple(round(x, 4) for x in ic_clopper_pearson(int(k), reps))}
    return {"juego": sp.clave, "reps": reps, "ventanas_por_historial": W, "longitud": longitud, "paso": paso, "alpha": alpha,
            "naive": f(naive), "bonferroni": f(bonf), "sidak": f(sid),
            "inflacion_naive": (naive / reps) / alpha,
            "nota": "Las ventanas se traslapan: Bonferroni/Šidák sobrecorrigen. La inflación 'naive' es el costo de elegir la mejor ventana a posteriori."}


# ----------------------------------------------------------------------------------------------
# 4. Falsas atribuciones
# ----------------------------------------------------------------------------------------------
def _registro_aleatorio(d, rng, valores, n_int):
    c0, c1 = int(d["concurso"].min()), int(d["concurso"].max())
    cortes = np.sort(rng.choice(np.arange(c0 + 40, c1 - 40), n_int - 1, replace=False)) if n_int > 1 else np.array([], int)
    ini = np.r_[c0, cortes]
    fin = np.r_[cortes - 1, c1]
    return pd.DataFrame({"concurso_desde": ini, "concurso_hasta": fin, "valor": [valores[i % len(valores)] for i in range(len(ini))]})


def falsas_atribuciones(juego, N=1500, reps=100, B=99, seed=0, alpha=0.05, n_intervalos=6):
    """
    Historial NULO + registros de máquina/conjunto con intervalos ALEATORIOS (no hay efecto real). Cada rep explica un evento (la
    frecuencia de una bola elegida al azar). Tasa de falsa atribución = P(estado ATRIBUIBLE). La estimada se compara con α.
    """
    import atribucion_sesgo as ab
    sp = gs.spec(juego)
    rng = np.random.default_rng(seed)
    falsas = {"maquina": 0, "conjunto": 0, "cualquiera": 0}
    for r in range(reps):
        d = gs.simular_sorteos(sp.clave, N, seed=seed + 13 * (r + 1))
        regs = {"maquina": _registro_aleatorio(d, rng, ["M1", "M2", "M3"], n_intervalos),
                "conjunto": _registro_aleatorio(d, rng, ["S1", "S2"], n_intervalos)}
        Y = gs.indicadores(d.reset_index(drop=True), sp)
        k = int(rng.integers(0, Y.shape[1]))
        res = ab.atribuir_evento(d, sp, Y[:, k], f"bola[{k}]", {"B": B, "min_sorteos_por_nivel": 30}, registros=regs, seed=seed + r, alpha=alpha)
        at = {f["factor"] for f in res["factores"] if f["estado"] == "ATRIBUIBLE"}
        for fac in ("maquina", "conjunto"):
            falsas[fac] += fac in at
        falsas["cualquiera"] += bool(at)
    filas = []
    for fac, k in falsas.items():
        v, ic = veredicto_calibracion(k, reps, alpha)
        filas.append({"factor": fac, "falsas_atribuciones": k, "n": reps, "tasa": k / reps, "IC95": (round(ic[0], 4), round(ic[1], 4)), "alpha": alpha,
                      "veredicto": v})
    return pd.DataFrame(filas)


def error_atribucion_conocida(juego="Chispazo", N=1500, reps=30, B=99, seed=0, alpha=0.05):
    """Alternativa con factor conocido (cambio de conjunto sobre una bola): fracción atribuida al factor correcto / a otro / no atribuida."""
    import atribucion_sesgo as ab
    import simulador_escenarios as se
    ok = otro = ninguno = 0
    for r in range(reps):
        g = se.generar("cambio_conjunto", juego=juego, N=N, seed=seed + 17 * (r + 1))
        sp = gs.spec(g["juego"])
        Y = gs.indicadores(g["draws"].reset_index(drop=True), sp)
        k = max(sp.vmin + 3, sp.vmin) - sp.vmin
        res = ab.atribuir_evento(g["draws"], sp, Y[:, k], "bola sesgada", {"B": B, "min_sorteos_por_nivel": 30}, registros=g["registros"], seed=seed + r, alpha=alpha)
        s = res["resumen_hallazgo"]
        if s["estado"] == "ATRIBUIBLE" and s["factor"] == "conjunto":
            ok += 1
        elif s["estado"] == "ATRIBUIBLE":
            otro += 1
        else:
            ninguno += 1
    return {"juego": juego, "reps": reps, "correcta": ok / reps, "factor_equivocado": otro / reps, "sin_atribucion": ninguno / reps,
            "error_atribucion": (otro + ninguno) / reps, "IC95_error": tuple(round(x, 4) for x in ic_clopper_pearson(otro + ninguno, reps))}


# ----------------------------------------------------------------------------------------------
# 5. Potencia, sensibilidad, especificidad, FDR de mezcla y retardo
# ----------------------------------------------------------------------------------------------
def potencia_mezcla(juego="Chispazo", N=1500, reps=30, B=99, seed=0, cfg_sd=None, escenarios=("sesgo_fuerte_bola",)):
    """Detección a nivel de historial (¿alguna primaria sobrevive a BH?) en nulos y en alternativas. FDR de la mezcla 50/50 = nulos_detectados/detectados."""
    import simulador_escenarios as se
    import forense_investigacion as fin
    c = dict(CFG_SD_LIGERO)
    c.update(cfg_sd or {})
    c = fin._cfg_sd_ligero(c, B)
    sp = gs.spec(juego)
    det_nulo = 0
    for r in range(reps):
        det_nulo += bool(se._detectar_sesgo(gs.simular_sorteos(sp.clave, N, seed=seed + 31 * (r + 1)), sp, B, seed + r, c)[0])
    filas = []
    for esc in escenarios:
        det = 0
        for r in range(reps):
            g = se.generar(esc, juego=sp.clave, N=N, seed=seed + 37 * (r + 1))
            det += bool(se._detectar_sesgo(g["draws"], sp, B, seed + r, c)[0])
        lo, hi = ic_clopper_pearson(det, reps)
        fdr = det_nulo / (det_nulo + det) if (det_nulo + det) else 0.0
        filas.append({"escenario": esc, "potencia_sensibilidad": det / reps, "IC95_potencia": (round(lo, 3), round(hi, 3)),
                      "FPR_nulo": det_nulo / reps, "especificidad": 1 - det_nulo / reps, "FDR_mezcla_50_50": fdr, "reps": reps})
    return pd.DataFrame(filas)


def retardo_deteccion(juego="Chispazo", N=1500, reps=40, intensidad=4.0, ventana=300, cada=50, seed=0, alpha=0.05):
    """
    Detector de REFERENCIA (chi² de frecuencias sobre la ventana móvil de `ventana` sorteos, Bonferroni por número de puntos de control):
    en `cambio_regimen` (cambio real en el 60 % de la serie) mide fracción detectada, falsas alarmas ANTES del cambio y retardo
    (sorteos entre el cambio y la primera alarma). Es el retardo de ESTE detector, no el de toda la batería.
    """
    import simulador_escenarios as se
    sp = gs.spec(juego)
    cambio = int(N * 0.6)
    retardos, falsas, no_det = [], 0, 0
    for r in range(reps):
        g = se.generar("cambio_regimen", juego=sp.clave, N=N, seed=seed + 41 * (r + 1), intensidad=intensidad)
        Y = gs.indicadores(g["draws"].reset_index(drop=True), sp)
        pts = list(range(ventana, N + 1, cada))
        alarma = next((t for t in pts if min(1.0, len(pts) * _p_chi2_frecuencias(Y[t - ventana:t])) < alpha), None)
        if alarma is None:
            no_det += 1
        elif alarma <= cambio:
            falsas += 1
        else:
            retardos.append(alarma - cambio)
    return {"juego": sp.clave, "reps": reps, "cambio_en": cambio, "detectadas": len(retardos), "falsas_alarmas_previas": falsas,
            "no_detectadas": no_det, "retardo_mediano": float(np.median(retardos)) if retardos else None,
            "retardo_p90": float(np.percentile(retardos, 90)) if retardos else None, "ventana": ventana, "detector": "chi² frecuencias, ventana móvil"}


# ----------------------------------------------------------------------------------------------
# Orquestación e informe
# ----------------------------------------------------------------------------------------------
ESCENARIOS_POTENCIA_OOS = ("sesgo_leve_bola", "sesgo_fuerte_bola", "dependencia_pares")


def potencia_ventaja_oos(juego="Chispazo", N=1500, reps=30, seed=0, cfg_sd=None, escenarios=ESCENARIOS_POTENCIA_OOS):
    """POTENCIA de la ventaja fuera de muestra: en historiales con un efecto real plantado (sesgo leve 2x, fuerte 6x en una bola, o pares que
    salen juntos) ¿con qué frecuencia cada modelo (EWMA, GNN_SAGE si cfg_sd['gnn']) declara `ventaja_medible`? Complementa el FPR: un modelo
    que nunca declara ventaja tendría FPR 0 pero potencia 0. -> DataFrame (escenario, modelo, detectadas, reps, potencia, IC95)."""
    import signal_discovery as sd
    import simulador_escenarios as se
    sp = gs.spec(juego)
    c = dict(sd.CFG_SD_DEF)
    c.update(cfg_sd or {})
    filas = []
    for esc in escenarios:
        cuenta, vistos = {}, 0
        for r in range(reps):
            g = se.generar(esc, juego=sp.clave, N=N, seed=seed + 43 * (r + 1))
            v = sd._ventaja_oos(g["draws"], sp, c, seed + r)
            vistos += 1
            for _, x in v.iterrows():
                cuenta[x["modelo"]] = cuenta.get(x["modelo"], 0) + int(bool(x["ventaja_medible"]))
        for mod, k in cuenta.items():
            lo, hi = ic_clopper_pearson(k, vistos)
            filas.append({"escenario": esc, "modelo": mod, "detectadas": k, "reps": vistos, "potencia": k / vistos,
                          "IC95": (round(lo, 3), round(hi, 3))})
    return pd.DataFrame(filas)


def _laboratorio_juego(args):
    """Todo el laboratorio de UN juego (unidad de reparto entre núcleos). `sub` solo existe en modo serial."""
    j, N, reps, B, seed, alpha, cfg_sd, ra, sub, anuncio = args
    nulos = correr_nulos(j, N, reps, B, seed, cfg_sd, sub, alpha)
    fam, glob = tabla_familias(nulos, alpha)
    r = {"nulos": nulos, "fpr": tabla_fpr(nulos, alpha), "familias": fam, "fwer": glob}
    anuncio(0.65, f"{j}: selección de ventanas")
    r["ventanas"] = efecto_seleccion_ventanas(j, N, max(100, reps), seed=seed, alpha=alpha)
    anuncio(0.75, f"{j}: falsas atribuciones")
    r["atribucion_nula"] = falsas_atribuciones(j, N, ra, B, seed, alpha)
    r["atribucion_conocida"] = (error_atribucion_conocida(j, N, max(10, ra // 2), B, seed, alpha)
                                if gs.spec(j).tipo == "subset" else {"estado": "NO_APLICA (juego posicional)"})
    anuncio(0.88, f"{j}: potencia y retardo")
    r["potencia"] = potencia_mezcla(j, N, ra, B, seed, cfg_sd) if gs.spec(j).tipo == "subset" else pd.DataFrame()
    r["potencia_oos"] = (potencia_ventaja_oos(j, N, ra, seed, cfg_sd) if gs.spec(j).tipo == "subset" else pd.DataFrame())
    r["retardo"] = (retardo_deteccion(j, N, ra, seed=seed, alpha=alpha)
                    if gs.spec(j).tipo == "subset" else {"estado": "NO_APLICA (juego posicional)"})
    return r


def _laboratorio_juego_paralelo(args):
    """Versión para procesos hijos: sin callbacks (no son serializables)."""
    return _laboratorio_juego(args[:8] + (None, lambda f, m: None))


def correr_laboratorio(juegos=("Chispazo",), N=1500, reps=100, B=99, seed=0, alpha=0.05, cfg_sd=None, reps_aux=None, progreso=None,
                       salida_dir=None, db=None, run_id=None, nucleos=1):
    """Ejecuta 1-5 para cada juego y devuelve un dict con todas las tablas + informe Markdown. Guarda CSV/JSON/MD si `salida_dir`.
    nucleos>1: un juego por proceso (mismos resultados que en serie: cada réplica lleva su semilla); el progreso se informa
    por juego terminado."""
    import paralelo
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    ra = int(reps_aux or max(10, reps // 3))
    out = {"run_id": run_id, "N": N, "reps": reps, "B": B, "seed": seed, "alpha": alpha, "juegos": {}}
    nj = len(juegos)
    n = paralelo.nucleos_utiles(nucleos)
    if n > 1 and nj > 1:
        tareas = [(j, N, reps, B, seed, alpha, cfg_sd, ra) for j in juegos]
        if progreso:
            progreso(0.0, f"{nj} juegos en {min(n, nj)} procesos")
        for j, r in zip(juegos, paralelo.mapear(_laboratorio_juego_paralelo, tareas, n)):
            out["juegos"][j] = r
    else:
        for i, j in enumerate(juegos):
            def sub(fr, m, i=i):
                if progreso:
                    progreso((i + 0.6 * fr) / nj, m)

            def anuncio(f, m, i=i):
                if progreso:
                    progreso((i + f) / nj, m)
            out["juegos"][j] = _laboratorio_juego((j, N, reps, B, seed, alpha, cfg_sd, ra, sub, anuncio))
    out["informe_md"] = informe_md(out)
    if salida_dir:
        guardar(out, salida_dir)
    if db:
        try:
            import audit_db
            for j in juegos:
                audit_db.registrar_paso(run_id, j, "false_positive_lab", "COMPLETA", None,
                                        f"reps={reps} B={B} N={N}", ruta=db)
        except Exception:
            pass
    if progreso:
        progreso(1.0, "laboratorio terminado")
    return out


DETECTORES_PESADOS = ("evt", "ising", "geometria", "wavelet", "tda")      # implementaciones NumPy propias (sin TensorFlow/torch)
DETECTORES_CON_DEPENDENCIA = ("gnn",)                                      # requieren torch/TensorFlow: solo en tu PC


def cfg_sd_con_detectores(detectores):
    """CFG_SD_LIGERO + los detectores pedidos activados. Un nombre desconocido es un error (no se ignora en silencio)."""
    c = dict(CFG_SD_LIGERO)
    validos = set(DETECTORES_PESADOS) | set(DETECTORES_CON_DEPENDENCIA) | {"bayes", "estabilidad"}
    for d in detectores:
        d = str(d).strip().lower()
        if not d:
            continue
        if d not in validos:
            raise ValueError(f"detector desconocido '{d}'; válidos: {sorted(validos)}")
        c[d] = True
    return c


def resumen_validacion(out, min_reps=100, min_B=199):
    """Estado de validación por (juego, módulo) a partir de los veredictos del laboratorio.
    VALIDADO exige: ningún detector del módulo ANTICONSERVADOR, ninguno SIN_RESOLUCION, y reps>=min_reps y B>=min_B (con menos réplicas el
    IC95 del FPR es demasiado ancho para afirmar calibración: queda NO_CONCLUYENTE). ANTICONSERVADOR si algún detector lo es."""
    res = {}
    for j, r in out["juegos"].items():
        f = r["fpr"]
        mods = {}
        for mod, g in f.groupby("modulo"):
            v = g["veredicto"].value_counts().to_dict()
            if v.get("ANTICONSERVADOR", 0):
                est = "ANTICONSERVADOR"
            elif v.get("SIN_RESOLUCION", 0) or out["reps"] < min_reps or out["B"] < min_B:
                est = "NO_CONCLUYENTE"
            else:
                est = "VALIDADO"
            mods[mod] = {"estado": est, "detectores": int(len(g)), "veredictos": {k: int(x) for k, x in v.items()},
                         "anticonservadores": g.loc[g["veredicto"] == "ANTICONSERVADOR", "prueba"].tolist()}
        po = r.get("potencia_oos")
        if po is not None and len(po):
            for mod, patron in (("gnn", "GNN"), ("ventaja_oos", "EWMA")):
                g2 = po[po["modelo"].str.upper().str.startswith(patron)]
                if mod in mods and len(g2):
                    mods[mod]["potencia"] = {x["escenario"]: {"detectadas": int(x["detectadas"]), "reps": int(x["reps"]),
                                                              "potencia": round(float(x["potencia"]), 3), "IC95": list(x["IC95"])}
                                             for _, x in g2.iterrows()}
        res[j] = mods
    return {"run_id": out["run_id"], "reps": out["reps"], "B": out["B"], "N": out["N"], "alpha": out["alpha"], "juegos": res,
            "criterio": f"VALIDADO = sin anticonservadores ni sin-resolución con reps>={min_reps} y B>={min_B}; no prueba calibración fina."}


def combinar_validaciones(rutas, salida):
    """Une los JSON de validación de varios juegos (un trabajo por juego en GitHub) en un solo archivo."""
    tot = {"juegos": {}, "corridas": []}
    for r in rutas:
        with open(r, encoding="utf-8") as f:
            v = json.load(f)
        tot["juegos"].update(v["juegos"])
        tot["corridas"].append({k: v[k] for k in ("run_id", "reps", "B", "N", "alpha")})
        tot["criterio"] = v.get("criterio")
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(tot, f, ensure_ascii=False, indent=1)
    return tot


def informe_md(out):
    a = out["alpha"]
    M = [f"# Laboratorio de falsos positivos — run `{out['run_id']}`\n",
         f"Historiales nulos exactos: {out['reps']} por juego · N={out['N']} · B={out['B']} · α={a} · semilla {out['seed']}.\n",
         "> Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos; este laboratorio mide la CALIBRACIÓN del sistema, "
         "no afirma nada sobre sorteos reales.\n"]
    for j, r in out["juegos"].items():
        M.append(f"## {j}\n")
        f = r["fpr"]
        mal = f[f["veredicto"] == "ANTICONSERVADOR"]
        sinres = f[f["veredicto"] == "SIN_RESOLUCION"]
        M.append("### Detectores (FPR bajo nulo exacto)\n")
        M.append(f"- Anticonservadores (**fallo del detector**): {', '.join(mal['prueba']) if len(mal) else 'ninguno'}.")
        M.append(f"- Sin resolución con B={out['B']} (**limitación de configuración, no del detector**): "
                 f"{', '.join(sinres['prueba']) if len(sinres) else 'ninguno'}.")
        M.append("")
        M.append("| módulo | prueba | n | FPR | IC95 | veredicto | ECE |\n|---|---|---:|---:|---|---|---:|")
        for _, x in f.iterrows():
            M.append(f"| {x['modulo']} | {x['prueba']} | {x['n']} | {x['FPR']:.3f} | {x['IC95']} | {x['veredicto']} | {x['ECE']:.3f} |")
        M.append("\n### FWER / FDR de los primarios tras BH\n")
        for _, x in r["fwer"].iterrows():
            M.append(f"- {x['nivel']}: {x['rechazos']}/{x['n']} = {x['tasa_alguna_p<α']:.3f} (IC95 {x['IC95']}) → {x['veredicto']}.")
        v = r["ventanas"]
        M.append(f"\n### Selección retrospectiva de ventanas ({v['ventanas_por_historial']} ventanas)\n")
        M.append(f"- Sin corregir: {v['naive']['tasa']:.3f} {v['naive']['IC95']} (inflación ×{v['inflacion_naive']:.1f} sobre α) · "
                 f"Bonferroni {v['bonferroni']['tasa']:.3f} · Šidák {v['sidak']['tasa']:.3f}.")
        M.append("\n### Falsas atribuciones (registros aleatorios, sin efecto real)\n")
        for _, x in r["atribucion_nula"].iterrows():
            M.append(f"- {x['factor']}: {x['falsas_atribuciones']}/{x['n']} = {x['tasa']:.3f} (IC95 {x['IC95']}) → {x['veredicto']}.")
        ac = r["atribucion_conocida"]
        if "error_atribucion" in ac:
            M.append(f"- Con factor real (conjunto): correcta {ac['correcta']:.2f}, otro factor {ac['factor_equivocado']:.2f}, sin atribución {ac['sin_atribucion']:.2f}.")
        if len(r["potencia"]):
            M.append("\n### Potencia, especificidad y FDR de mezcla\n")
            for _, x in r["potencia"].iterrows():
                M.append(f"- {x['escenario']}: potencia {x['potencia_sensibilidad']:.2f} (IC95 {x['IC95_potencia']}), especificidad {x['especificidad']:.2f}, "
                         f"FDR de la mezcla 50/50 {x['FDR_mezcla_50_50']:.2f}.")
        po = r.get("potencia_oos")
        if po is not None and len(po):
            M.append("\n### Potencia de la ventaja fuera de muestra (efecto real plantado)\n")
            for _, x in po.iterrows():
                M.append(f"- {x['escenario']} · {x['modelo']}: {x['detectadas']}/{x['reps']} = {x['potencia']:.2f} (IC95 {x['IC95']}).")
        rt = r["retardo"]
        if "retardo_mediano" in rt:
            M.append(f"\n### Retardo de detección (detector de referencia)\n- {rt['detectadas']}/{rt['reps']} detectadas, {rt['falsas_alarmas_previas']} falsas alarmas antes del cambio, "
                     f"retardo mediano {rt['retardo_mediano']} sorteos (p90 {rt['retardo_p90']}).")
        M.append("")
    M.append("## Cómo leer este informe\n- *ANTICONSERVADOR* = el IC95 del FPR queda por encima de α: el detector rechaza más de lo debido y sus hallazgos no son confiables.\n"
             "- *SIN_RESOLUCION* = con B réplicas el menor p posible es 1/(B+1) ≥ α: no es un defecto, sube B.\n"
             "- Un IC ancho (pocas réplicas) NO prueba calibración: solo que no se detecta descalibración con esta potencia. La batería no se declara validada hasta correr el laboratorio con réplicas suficientes en los 7 juegos.")
    return "\n".join(M)


def guardar(out, carpeta):
    os.makedirs(carpeta, exist_ok=True)
    rid = out["run_id"]
    for j, r in out["juegos"].items():
        r["fpr"].to_csv(os.path.join(carpeta, f"{j}_fpr_{rid}.csv"), index=False)
        r["nulos"].to_csv(os.path.join(carpeta, f"{j}_nulos_{rid}.csv"), index=False)
    with open(os.path.join(carpeta, f"validacion_{rid}.json"), "w", encoding="utf-8") as f:
        json.dump(resumen_validacion(out), f, ensure_ascii=False, indent=1)
    with open(os.path.join(carpeta, f"informe_{rid}.md"), "w", encoding="utf-8") as f:
        f.write(out["informe_md"])
    resumen = {"run_id": rid, "N": out["N"], "reps": out["reps"], "B": out["B"], "seed": out["seed"], "alpha": out["alpha"],
               "juegos": {j: {"fpr": r["fpr"].to_dict("records"), "fwer": r["fwer"].to_dict("records"), "ventanas": r["ventanas"],
                              "atribucion_nula": r["atribucion_nula"].to_dict("records"), "atribucion_conocida": r["atribucion_conocida"],
                              "retardo": r["retardo"], "potencia": r["potencia"].to_dict("records"),
                              "potencia_oos": r["potencia_oos"].to_dict("records") if "potencia_oos" in r else []} for j, r in out["juegos"].items()}}
    with open(os.path.join(carpeta, f"resumen_{rid}.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
