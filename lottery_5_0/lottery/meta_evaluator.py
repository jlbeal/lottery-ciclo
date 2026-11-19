#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
meta_evaluator.py - Bucle cerrado N -> N+1 (pre-registro de predicciones y evaluación posterior).

Flujo:
  1) predecir_y_registrar(): con la historia hasta el concurso N, cada modelo emite probabilidades para el
     concurso N+1; se guardan en SQLite ANTES de conocerlo (estado 'pendiente', concurso_objetivo=N+1).
  2) evaluar_pendientes(): cuando el CSV ya contiene el concurso objetivo, se compara cada predicción
     pendiente contra el resultado real (aciertos, log-loss vs uniforme, Brier, percentil de rango).
  3) estado secuencial (recalculado desde la tabla, determinista):
       * e-process por modelo (martingala de apuestas, mezcla sobre lambda; Ville: P(sup e >= 1/a) <= a bajo H0)
       * pesos Hedge  w <- w * exp(-eta * perdida), con piso uniforme eps/M
       * guarda de supervivencia: el umbral de señal se corrige por TODOS los (modelo, semilla) registrados.

Bajo H0 (sorteo uniforme) y con probabilidades marginales p fijadas antes del sorteo,
  Z_t = sum_i y_i (p_i/p0 - 1)   tiene esperanza 0  (porque sum_i p_i = sum_i p0),
  así X_t = 1 + lambda * Z_t es una martingala no negativa para 0 <= lambda <= 1/n.
"""
import json
import math
import sys

import numpy as np
import pandas as pd

import audit_db
import games_spec as gs
import models_forensic as mf


# ----------------------------------------------------------------------------------------------
# Piezas matemáticas
# ----------------------------------------------------------------------------------------------
LAMBDAS = np.linspace(0.0, 0.99, 34)  # se multiplica por 1/n


def z_apuesta(sp, scores, resultado):
    """Z_t = sum_i y_i (p_i/p0 - 1) con p = marginales normalizadas y y = indicador del resultado real."""
    sp = gs.spec(sp)
    p = gs.normalizar_scores(sp, scores)
    y = gs.indicadores(np.asarray([resultado], dtype=int), sp)[0]
    return float((y * (p / sp.p0 - 1.0)).sum())


def e_process(Z, n):
    """Mezcla uniforme sobre lambda en (0, 1/n) de prod(1 + lambda Z_t). Devuelve trayectoria (len(Z),)."""
    Z = np.asarray(Z, float)
    lam = LAMBDAS / n
    logw = np.cumsum(np.log1p(np.clip(np.outer(Z, lam), -0.999999, None)), axis=0)  # (T, nlam)
    m = logw.max(1, keepdims=True)
    return np.exp(m[:, 0]) * np.exp(logw - m).mean(1)


def hedge_pesos(perdidas, eta=5.0, piso=0.05):
    """
    perdidas: (T, M) pérdida por ronda y modelo (menor = mejor; aquí log-loss - log-loss uniforme).
    Devuelve (T+1, M): pesos antes de cada ronda y tras la última. w <- w exp(-eta*l), luego mezcla con el piso
    uniforme: w = (1-piso) w/sum + piso/M (el piso impide que un modelo ruidoso 'gane' todo el peso).
    """
    T, M = perdidas.shape
    w = np.full(M, 1.0 / M)
    out = [w.copy()]
    for t in range(T):
        w = w * np.exp(-eta * np.clip(perdidas[t], -1, 1))
        w /= w.sum()
        w = (1 - piso) * w + piso / M
        out.append(w.copy())
    return np.array(out)


# ----------------------------------------------------------------------------------------------
# Registro N -> N+1
# ----------------------------------------------------------------------------------------------
def concurso_objetivo(draws):
    """Concurso objetivo = último + 1. Si la numeración tiene huecos, la evaluación usa el primer sorteo con
    concurso >= objetivo (ver _resultado)."""
    return int(draws["concurso"].max()) + 1


def sesion_objetivo(draws, sp):
    sp = gs.spec(sp)
    ns = len(sp.sesiones)
    if ns == 1:
        return sp.sesiones[0]
    ult = gs.sesion_codes(draws, sp)[-1]
    return sp.sesiones[(int(ult) + 1) % ns]


def predecir_y_registrar(draws, sp, nombres=None, run_id=None, gate="CERRADA", db=audit_db.DB_DEFECTO,
                         seed_label="s0", ventana=1500):
    """
    Entrena cada modelo con TODA la historia disponible (hasta N) y registra su predicción para N+1.
    Siempre registra 'Uniforme' como línea base. Devuelve DataFrame con los boletos propuestos.
    """
    sp = gs.spec(sp)
    run_id = run_id or audit_db.nuevo_run_id()
    Y = gs.indicadores(draws, sp)
    S = gs.sesion_codes(draws, sp)
    ds = mf.construir_dataset(Y, S, sp)
    N = len(Y)
    objetivo = concurso_objetivo(draws)
    ses = sesion_objetivo(draws, sp)
    ok, no = mf.construir_zoo(sp, nombres)
    if "Uniforme" not in ok and (nombres is None or "Uniforme" in nombres):
        ok["Uniforme"] = mf.Uniforme
    filas = []
    for nom, cls in ok.items():
        try:
            lo = max(0, N - ventana)
            m = cls(sp).fit(ds["F"][lo:N], ds["S"][lo:N], Y[lo:N])
            P = mf._norm_rows(m.predict(ds["F"][N:N + 1], ds["S"][N:N + 1]), sp)[0]
            etiqueta = f"{nom}#{seed_label}"
            boleto = gs.boleto_desde_scores(sp, P)
            pid = audit_db.log_prediction(run_id, sp.clave, objetivo, ses, etiqueta, P, boleto, gate, db)
            audit_db.log_ticket(run_id, sp.clave, objetivo, boleto, "modelo:" + etiqueta, db)
            filas.append({"prediction_id": pid, "modelo": etiqueta, "concurso_objetivo": objetivo,
                          "sesion": ses, "boleto": boleto})
        except Exception as e:
            audit_db.log_error(f"predecir:{nom}", e, db)
    for nom, motivo in no.items():
        sys.stderr.write(f"[AVISO] modelo {nom} omitido: {motivo}\n")
    return pd.DataFrame(filas)


def _resultado(draws, concurso, sp):
    """
    Resultado del sorteo objetivo. Coincidencia exacta si existe; si el portal numera con huecos (p.ej. Tris),
    se toma el PRIMER sorteo con concurso >= objetivo, que es precisamente el siguiente publicado tras el último
    que se conocía al predecir (todo lo nuevo tiene concurso > N).
    """
    r = draws[draws["concurso"] == concurso]
    if r.empty:
        r = draws[draws["concurso"] >= concurso].sort_values("concurso").head(1)
    if r.empty:
        return None
    return [int(r.iloc[0][f"n{i}"]) for i in range(1, gs.spec(sp).n + 1)]


def evaluar_pendientes(draws, sp, db=audit_db.DB_DEFECTO):
    """Evalúa las predicciones pendientes cuyo concurso objetivo ya aparece en `draws`. Devuelve DataFrame."""
    sp = gs.spec(sp)
    filas = []
    for pr in audit_db.pendientes(sp.clave, db):
        try:
            res = _resultado(draws, pr["concurso_objetivo"], sp)
            if res is None:
                continue
            P = np.array(json.loads(pr["scores_json"]), float)
            Yr = gs.indicadores(np.asarray([res]), sp)[0]
            ll = float(gs.logloss_binario(P, Yr))
            llu = gs.logloss_uniforme(sp)
            br = float(gs.brier_binario(P, Yr))
            boleto = json.loads(pr["ticket_json"])
            h = gs.aciertos(sp, boleto, res)
            rk = gs.rank_percentil(sp, P, res)
            audit_db.log_evaluation(pr["id"], sp.clave, pr["concurso_objetivo"], pr["modelo"], h, ll, llu, br, rk,
                                    None, None, db)
            filas.append({"prediction_id": pr["id"], "modelo": pr["modelo"],
                          "concurso": pr["concurso_objetivo"], "resultado": res, "aciertos": h,
                          "logloss": ll, "logloss_unif": llu, "brier": br, "rank_pct": rk})
        except Exception as e:
            audit_db.log_error(f"evaluar:{pr.get('modelo')}:{pr.get('concurso_objetivo')}", e, db)
    if filas:
        recalcular_estado(draws, sp, db)
    return pd.DataFrame(filas)


def recalcular_estado(draws, sp, db=audit_db.DB_DEFECTO, eta=5.0, piso=0.05):
    """Recalcula e-values y pesos Hedge desde TODAS las predicciones evaluadas y actualiza `evaluations`."""
    sp = gs.spec(sp)
    preds = [p for p in audit_db.predicciones_juego(sp.clave, True, db)]
    if not preds:
        return {}
    modelos = sorted({p["modelo"] for p in preds})
    conc = sorted({p["concurso_objetivo"] for p in preds})
    por = {(p["modelo"], p["concurso_objetivo"]): p for p in preds}
    llu = gs.logloss_uniforme(sp)
    Zs = {m: [] for m in modelos}
    Ls = np.zeros((len(conc), len(modelos)))
    for t, c in enumerate(conc):
        res = _resultado(draws, c, sp)
        Yr = gs.indicadores(np.asarray([res]), sp)[0] if res else None
        for j, m in enumerate(modelos):
            p = por.get((m, c))
            if p is None or Yr is None:
                Zs[m].append(0.0)
                continue
            P = np.array(json.loads(p["scores_json"]), float)
            Zs[m].append(z_apuesta(sp, P, res))
            Ls[t, j] = float(gs.logloss_binario(P, Yr)) - llu
    W = hedge_pesos(Ls, eta, piso)
    estado = {}
    for j, m in enumerate(modelos):
        ep = e_process(np.array(Zs[m]), sp.n)
        estado[m] = {"e_final": float(ep[-1]), "e_max": float(ep.max()), "peso_hedge": float(W[-1, j]),
                     "n_eval": sum((m, c) in por for c in conc)}
        for t, c in enumerate(conc):
            if (m, c) in por:
                audit_db.actualizar_evaluacion(por[(m, c)]["id"], float(ep[t]), float(W[t + 1, j]), db)
    return estado


def reporte_meta(draws, sp, db=audit_db.DB_DEFECTO, alpha=0.05):
    """
    Tabla por modelo: n_eval, aciertos medios, delta_logloss (uniforme - modelo; >0 = mejor), delta_brier,
    percentil de rango medio (azar = 0.5), e-value final/máx, peso Hedge y veredicto.
    El veredicto usa la guarda de supervivencia: e_max/M >= 1/alpha con M = nº de (modelo, semilla) registrados.
    """
    sp = gs.spec(sp)
    ev = audit_db.leer_tabla("evaluations", db, sp.clave)
    if ev.empty:
        return pd.DataFrame()
    est = recalcular_estado(draws, sp, db)
    M = max(1, len(est))
    g = ev.groupby("modelo")
    r = pd.DataFrame({
        "n_eval": g.size(), "aciertos_medios": g["hits"].mean(),
        "delta_logloss": g["logloss_unif"].mean() - g["logloss"].mean(),
        "rank_pct_medio": g["rank_pct"].mean(),
    })
    llb = ev.assign(db=lambda d: 0).groupby("modelo")["brier"].mean()
    r["brier"] = llb
    r["e_final"] = pd.Series({m: v["e_final"] for m, v in est.items()})
    r["e_max"] = pd.Series({m: v["e_max"] for m, v in est.items()})
    r["peso_hedge"] = pd.Series({m: v["peso_hedge"] for m, v in est.items()})
    r["umbral_e"] = M / alpha
    r["veredicto"] = np.where((r["e_max"] >= M / alpha) & (r["delta_logloss"] > 0), "SEÑAL", "SIN SEÑAL")
    return r.reset_index().rename(columns={"index": "modelo"})


def detalle_evaluaciones(draws, sp, db=audit_db.DB_DEFECTO, limite=200):
    """
    Detalle sorteo por sorteo del bucle N->N+1: una fila por (concurso objetivo, modelo) ya evaluado, de más
    reciente a más antiguo. Columnas: concurso_objetivo, sesion, modelo, boleto_predicho, resultado_real, hits,
    delta_logloss (uniforme - modelo; >0 = mejor que el azar), brier, rank_pct, e_value, hedge_w, gate.
    """
    sp = gs.spec(sp)
    cols = ["concurso_objetivo", "sesion", "modelo", "boleto_predicho", "resultado_real", "hits", "delta_logloss",
            "brier", "rank_pct", "e_value", "hedge_w", "gate"]
    with audit_db.conectar(db) as con:
        rows = con.execute(
            "SELECT e.concurso_objetivo, p.sesion, e.modelo, p.ticket_json, e.hits, e.logloss, e.logloss_unif, "
            "e.brier, e.rank_pct, e.e_value, e.hedge_w, p.gate FROM evaluations e "
            "LEFT JOIN predictions p ON p.id = e.prediction_id WHERE e.juego=? "
            "ORDER BY e.concurso_objetivo DESC, e.id DESC LIMIT ?", (sp.clave, int(limite))).fetchall()
    out = []
    for r in rows:
        r = tuple(r)
        real = _resultado(draws, r[0], sp)
        try:
            boleto = " ".join(str(x) for x in json.loads(r[3])) if r[3] else ""
        except Exception:
            boleto = str(r[3])
        out.append({"concurso_objetivo": r[0], "sesion": r[1], "modelo": r[2], "boleto_predicho": boleto,
                    "resultado_real": " ".join(str(x) for x in real) if real else "",
                    "hits": r[4], "delta_logloss": (r[6] - r[5]) if r[5] is not None and r[6] is not None else None,
                    "brier": r[7], "rank_pct": r[8], "e_value": r[9], "hedge_w": r[10], "gate": r[11]})
    return pd.DataFrame(out, columns=cols)


def simular_bucle_historico(draws, sp, nombres=None, ultimos_k=30, ventana=1500, db=audit_db.DB_DEFECTO,
                            eta=5.0, piso=0.05, alpha=0.05, guardar=True, run_id=None, progreso=None):
    """
    REPLAY retrospectivo del bucle N->N+1 sobre los últimos `ultimos_k` sorteos reales, estrictamente temporal:
    para cada t en [N-K, N-1] cada modelo se ENTRENA SOLO con sorteos < t (ventana `ventana`), predice el sorteo t
    y se puntúa de inmediato contra el resultado real; se acumulan e-values (martingala de apuestas, Ville) y pesos
    Hedge igual que en vivo.

    Aislamiento: el replay NO escribe en `predictions` ni `evaluations` (que son el pre-registro en vivo); sus filas
    van a la tabla aparte `replay_evaluations` (modo 'replay'). Es evidencia retrospectiva, NO pre-registrada:
    los modelos y la ventana ya se conocían al ver los datos.
    Devuelve dict: detalle (una fila por t y modelo), resumen (por modelo), e_values y hedge (pivotes t x modelo).
    """
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    S = gs.sesion_codes(draws, sp)
    N = len(Y)
    K = int(min(ultimos_k, N - 100))
    if K < 2:
        raise ValueError(f"{sp.clave}: solo {N} sorteos; se necesitan al menos 102 para un replay")
    run_id = run_id or "replay-" + audit_db.nuevo_run_id()
    nombres = nombres if nombres is not None else list(mf.RAPIDOS)
    ok, no = mf.construir_zoo(sp, nombres)
    ok.setdefault("Uniforme", mf.Uniforme)
    ds = mf.construir_dataset(Y, S, sp)          # F[i] usa SOLO Y[:i] (verificado por pruebas de no-fuga)
    modelos = list(ok)
    llu = gs.logloss_uniforme(sp)
    T0 = N - K
    ses_txt = lambda i: sp.sesiones[int(S[i])] if len(sp.sesiones) > 1 else sp.sesiones[0]
    Zs = {n: [] for n in modelos}
    filas = []
    Ls = np.zeros((K, len(modelos)))
    for r, t in enumerate(range(T0, N)):
        res = [int(draws.iloc[t][f"n{i}"]) for i in range(1, sp.n + 1)]
        Yr = Y[t]
        lo = max(0, t - int(ventana))
        for j, nom in enumerate(modelos):
            cls = ok[nom]
            try:
                mod = cls(sp, seed=0).fit(ds["F"][lo:t], ds["S"][lo:t], Y[lo:t])
            except Exception as e:
                audit_db.log_error(f"replay:{sp.clave}:{nom}", e, db, mostrar=(r == 0))
                mod = mf.Uniforme(sp)
            P = mf._norm_rows(mod.predict(ds["F"][t:t + 1], ds["S"][t:t + 1]), sp)[0]
            bol = gs.boleto_desde_scores(sp, P)
            Zs[nom].append(z_apuesta(sp, P, res))
            ll = float(gs.logloss_binario(P, Yr))
            Ls[r, j] = ll - llu
            filas.append({"run_id": run_id, "juego": sp.clave, "concurso": int(draws.iloc[t]["concurso"]),
                          "sesion": ses_txt(t), "modelo": nom, "boleto_predicho": " ".join(map(str, bol)),
                          "resultado_real": " ".join(map(str, res)), "hits": gs.aciertos(sp, bol, res),
                          "logloss": ll, "logloss_unif": llu, "brier": float(gs.brier_binario(P, Yr)),
                          "rank_pct": float(gs.rank_percentil(sp, P, res)), "_r": r, "_j": j})
        if progreso:
            progreso((r + 1) / K, f"replay {sp.clave}: sorteo {int(draws.iloc[t]['concurso'])}")
    W = hedge_pesos(Ls, eta, piso)
    traj = {n: e_process(np.array(Zs[n]), sp.n) for n in modelos}
    for f in filas:
        n = modelos[f["_j"]]
        f["e_value"] = float(traj[n][f["_r"]])
        f["hedge_w"] = float(W[f["_r"] + 1, f["_j"]])
    det = pd.DataFrame(filas).drop(columns=["_r", "_j"])
    det["delta_logloss"] = det["logloss_unif"] - det["logloss"]
    M = max(1, len([n for n in modelos if n != "Uniforme"]))
    g = det.groupby("modelo")
    resumen = pd.DataFrame({"n_eval": g.size(), "delta_logloss": g["delta_logloss"].mean(),
                            "aciertos_medios": g["hits"].mean(), "rank_pct_medio": g["rank_pct"].mean(),
                            "e_final": g["e_value"].last(), "e_max": g["e_value"].max(),
                            "peso_hedge": g["hedge_w"].last()})
    resumen["umbral_e"] = M / alpha
    resumen["veredicto"] = np.where((resumen["e_max"] >= M / alpha) & (resumen["delta_logloss"] > 0), "SEÑAL",
                                    "SIN SEÑAL")
    resumen = resumen.reset_index()
    if guardar:
        audit_db.log_replay(det.drop(columns=["delta_logloss"]).to_dict("records"), db)
    conc = det["concurso"].unique()
    out = {"detalle": det, "resumen": resumen, "run_id": run_id, "K": K, "no_disponibles": no,
           "e_values": det.pivot_table(index="concurso", columns="modelo", values="e_value").loc[conc],
           "hedge": det.pivot_table(index="concurso", columns="modelo", values="hedge_w").loc[conc]}
    return out


if __name__ == "__main__":
    print(__doc__)
