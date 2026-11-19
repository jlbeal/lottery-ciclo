#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wheeling.py - Optimizador de cobertura (wheeling) por Recocido Simulado vectorizado (CUDA / CPU / NumPy).

Problema: dado un conjunto candidato de K números (ponderados por una probabilidad posterior calibrada), un
presupuesto de B boletos y pesos por nivel de acierto {t: w_t}, elegir B boletos de n números dentro de los
candidatos que maximicen
        J = sum_t  w_t · P( max_b aciertos_b >= t )   -   lam_pop · popularidad_media
estimado sobre M escenarios (sorteos simulados) que viven en VRAM. Cada chain de recocido propone un cambio de un
número en un boleto, recalcula los aciertos de ESE boleto contra los M escenarios (un matmul) y acepta con Metropolis.

Lo que esto NO hace (honestidad): con sorteos justos todo boleto tiene la misma probabilidad de cada nivel y el valor
esperado del conjunto es el mismo para cualquier elección; el wheeling solo cambia la FORMA de la distribución
(concentra premios menores con menos solapamiento) y la penalización de popularidad solo reduce el reparto esperado de
un premio parimutuel compartido. No eleva el valor esperado ni la probabilidad de ganar.
Calidad de la estimación: tras optimizar se re-evalúa en escenarios FRESCOS (sin sesgo de optimización) contra
conjuntos aleatorios de referencia, con error estándar.
"""
import itertools
import math
import time
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

import games_spec as gs
import gpu_utils as gu

PESOS_NIVEL_DEFECTO = {3: 1.0, 4: 3.0, 5: 10.0, 6: 30.0}


def _niveles(sp, pesos_nivel):
    sp = gs.spec(sp)
    p = {int(t): float(w) for t, w in (pesos_nivel or PESOS_NIVEL_DEFECTO).items() if 1 <= int(t) <= sp.n}
    if not p:
        raise ValueError("pesos_nivel vacío para este juego")
    tot = sum(p.values())
    return {t: w / tot for t, w in p.items()}


def prob_exacta_boleto(sp, t):
    """P(un boleto tenga >= t aciertos) exacta (hipergeométrica)."""
    sp = gs.spec(sp)
    return float(stats.hypergeom.sf(t - 1, sp.V, sp.n, sp.n))


def _pop_vectorizada(be, ind, sp, tab):
    """Popularidad vectorizada (proxy de `games_spec.puntaje_antipopularidad` sin la progresión aritmética).
    ind:(...,V) {0,1}. Devuelve (...) en el backend."""
    P = gs.PESOS_POPULARIDAD
    n, V = sp.n, sp.V
    s = 0.0
    if V > 31:
        s = s + P["cumple"] * (ind * tab["le31"]).sum(-1) / n
    if V > 12:
        s = s + P["mes"] * (ind * tab["le12"]).sum(-1) / n
    s = s + P["siete"] * (ind * tab["es7"]).sum(-1)
    s = s + P["multiplos"] * (ind * tab["m5"]).sum(-1) / n
    s = s + P["consecutivos"] * (ind[..., 1:] * ind[..., :-1]).sum(-1) / max(1, n - 1)
    mx = be.max_last(ind * tab["pos_hi"]) - 1.0           # índice máximo
    mn = tab["V"] - be.max_last(ind * tab["pos_lo"])      # índice mínimo
    s = s + P["dispersion"] * (1.0 - (mx - mn) / (V - 1))
    return s


def _tablas_pop(be, sp, dt):
    V = sp.V
    vals = np.arange(sp.vmin, sp.vmin + V)
    ar = np.arange(V, dtype=np.float32)
    f = lambda a: be.asarray(np.asarray(a, np.float32), dt)  # noqa: E731
    return {"le31": f(vals <= 31), "le12": f(vals <= 12), "es7": f(vals == 7), "m5": f(vals % 5 == 0),
            "pos_hi": f(ar + 1), "pos_lo": f(V - ar), "V": float(V)}


def generar_escenarios(be, sp, M, pesos=None):
    """M sorteos simulados (M,V) uint8. `pesos` (V,) ∝ probabilidad de inclusión (None = uniforme exacto)."""
    sp = gs.spec(sp)
    logw = np.zeros(sp.V, np.float32) if pesos is None else np.log(np.maximum(np.asarray(pesos, float), 1e-12))
    return gu.gumbel_topk_mascara(be, logw, sp.n, int(M), sp.V)


def _cobertura(be, scen, tickets_idx, sp, niveles, chunk=50_000):
    """
    P(max aciertos >= t) para R conjuntos de B boletos. tickets_idx:(R,B,n) (índices 0..V-1, backend).
    Devuelve (R, n+1) probabilidades (columna t) y (R,) la métrica J_cobertura. Por trozos de escenarios.
    """
    R, B, n = tickets_idx.shape
    V = sp.V
    dt = "f16" if be.half else "f32"
    ind = be.scatter_unos(tickets_idx.reshape(R * B, n), V, dt)             # (R*B, V)
    M = scen.shape[0]
    acum = np.zeros((R, n + 1))
    for s0 in range(0, M, chunk):
        sc = scen[s0:s0 + chunk]
        sc = sc.to(ind.dtype) if be.es_torch else sc.astype(np.float32)
        h = be.matmul(sc, ind.T)                                          # (m, R*B)
        h = h.reshape(sc.shape[0], R, B)
        mx = be.to_numpy(be.max_last(h)).astype(int)                      # (m, R)
        for t in range(n + 1):
            acum[:, t] += (mx >= t).sum(0)
    P = acum / M
    J = sum(w * P[:, t] for t, w in niveles.items())
    return P, J


def optimizar_cobertura(sp, B=10, K=None, candidatos=None, pesos=None, gestor=None, M=100_000, M_valid=200_000,
                        iteraciones=3000, cadenas=16, pesos_nivel=None, lam_pop=0.0, T0=2e-3, T1=2e-5, n_ref=20,
                        seed=0, progreso=None):
    """
    Devuelve dict: boletos (lista de listas de valores), tabla (DataFrame), cobertura (DataFrame: nivel, opt, ref,
    se), historial (J por bloque de iteraciones), candidatos, info (backend, tiempos).
    sp: solo juegos 'subset' (Melate/Revancha/Revanchita/Retro/Chispazo/Gana-Gato no aplica: posicional).
    """
    t_ini = time.time()
    sp = gs.spec(sp)
    if sp.tipo != "subset":
        raise ValueError(f"{sp.clave}: el wheeling aplica a juegos de subconjunto (no posicionales)")
    n, V = sp.n, sp.V
    B = int(B)
    if B < 1:
        raise ValueError("B debe ser >= 1")
    niveles = _niveles(sp, pesos_nivel)
    rng = np.random.default_rng(int(seed))
    p = np.full(V, 1.0 / V) if pesos is None else np.asarray(pesos, float) / np.sum(pesos)
    if candidatos is None:
        K = int(K or V)
        K = min(max(K, n), V)
        orden = np.lexsort((rng.random(V), -p))                 # mayor peso primero; empates al azar (semilla)
        cand = np.sort(orden[:K])
    else:
        cand = np.unique(np.asarray([int(c) - sp.vmin for c in candidatos]))
        if len(cand) < n or cand.min() < 0 or cand.max() >= V:
            raise ValueError("candidatos inválidos (mínimo n números dentro del universo)")
    K = len(cand)
    if comb(K, n) < B:
        raise ValueError(f"con K={K} solo existen {comb(K, n)} boletos distintos (< B={B})")
    gestor = gestor or gu.GestorDispositivo("auto", seed=seed)
    be = gestor.backend(seed)
    dt = "f16" if be.half else "f32"
    C = int(cadenas)
    tabla_val = be.asarray(gu.tabla_pesos_nivel(n, niveles), "f32")
    scen_raw = generar_escenarios(be, sp, M, None if pesos is None else p)
    scen = scen_raw.to(_dtype_torch(be, dt)) if be.es_torch else scen_raw.astype(np.float32)
    popt = _tablas_pop(be, sp, dt)

    def valores_de(idx):                                         # idx (C,B,n) -> J por escenario (C,M,B)
        ind = be.scatter_unos(idx.reshape(idx.shape[0] * B, n), V, dt)
        h = be.matmul(scen, ind.T)                               # (M, C*B)
        v = be.take(tabla_val, be.to_index(h))
        return v.reshape(M, idx.shape[0], B).permute(1, 0, 2) if be.es_torch else \
            np.ascontiguousarray(v.reshape(M, idx.shape[0], B).transpose(1, 0, 2))

    def tickets_aleatorios(r):
        return np.stack([np.stack([rng.choice(cand, n, replace=False) for _ in range(B)]) for _ in range(r)])

    T_h = tickets_aleatorios(C)                                  # (C,B,n) host
    idx = be.asarray(T_h, "i64")
    Vall = valores_de(idx)                                       # (C,M,B)
    best = be.max_last(Vall)
    f_cur = be.to_numpy(best.mean(-1)).astype(np.float64)        # (C,)
    ind_all = be.scatter_unos(idx.reshape(C * B, n), V, dt).reshape(C, B, V)
    pop_cur = be.to_numpy(_pop_vectorizada(be, ind_all, sp, popt)).astype(np.float64)   # (C,B)
    ar_h = np.arange(C)
    ar = be.arange(C)
    hist = []
    bloque = max(1, iteraciones // 20)
    for it in range(int(iteraciones)):
        T = T0 * (T1 / T0) ** (it / max(1, iteraciones - 1))
        b_h = rng.integers(0, B, C)
        p_h = rng.integers(0, n, C)
        nv_h = cand[rng.integers(0, K, C)]
        fila_h = T_h[ar_h, b_h]                                  # (C,n) boleto actual
        dup = (fila_h == nv_h[:, None]).any(1)
        nueva_h = fila_h.copy()
        nueva_h[ar_h, p_h] = nv_h
        b = be.asarray(b_h, "i64")
        nueva = be.asarray(nueva_h, "i64")
        ind2 = be.scatter_unos(nueva, V, dt)                     # (C,V)
        hits = be.matmul(scen, ind2.T)                           # (M,C)
        newcol = be.take(tabla_val, be.to_index(hits)).T         # (C,M)
        oldcol = Vall[ar, :, b]                                  # (C,M)
        Vall[ar, :, b] = newcol
        f_new = be.to_numpy(be.max_last(Vall).mean(-1)).astype(np.float64)
        pop_new = be.to_numpy(_pop_vectorizada(be, ind2, sp, popt)).astype(np.float64)
        dE = (f_new - f_cur) - lam_pop * (pop_new - pop_cur[ar_h, b_h]) / B
        acepta = (~dup) & ((dE >= 0) | (rng.random(C) < np.exp(np.clip(dE / T, -50, 0))))
        acc = be.asarray(acepta, "bool")
        Vall[ar, :, b] = be.where(acc[:, None], newcol, oldcol)
        T_h[ar_h[acepta], b_h[acepta]] = nueva_h[acepta]
        f_cur = np.where(acepta, f_new, f_cur)
        pop_cur[ar_h[acepta], b_h[acepta]] = pop_new[acepta]
        if (it + 1) % bloque == 0:
            hist.append({"iter": it + 1, "J_mejor": float(f_cur.max() - lam_pop * pop_cur.mean(1)[f_cur.argmax()]),
                         "T": T})
            if progreso:
                progreso((it + 1) / iteraciones)
    obj = f_cur - lam_pop * pop_cur.mean(1)
    mejor = int(np.argmax(obj))
    sel = T_h[mejor]                                             # (B,n)
    # --- validación en escenarios FRESCOS contra conjuntos aleatorios de referencia (sin sesgo de optimización) ---
    be2 = gestor.backend(int(seed) + 7919)
    scen2_raw = generar_escenarios(be2, sp, M_valid, None if pesos is None else p)
    scen2 = scen2_raw.to(_dtype_torch(be2, dt)) if be2.es_torch else scen2_raw.astype(np.float32)
    ref = tickets_aleatorios(int(n_ref))
    conj = np.concatenate([sel[None], ref], axis=0)              # (1+n_ref,B,n)
    Pm, _ = _cobertura(be2, scen2, be2.asarray(conj, "i64"), sp, niveles)
    filas = []
    for t in range(1, n + 1):
        po = float(Pm[0, t])
        pr = Pm[1:, t]
        se = math.sqrt(max(po * (1 - po), 1e-12) / M_valid)
        filas.append({"nivel_aciertos": t, "P_optimizado": po, "se_opt": se, "P_aleatorio_media": float(pr.mean()),
                      "P_aleatorio_sd_entre_conjuntos": float(pr.std(ddof=1)) if len(pr) > 1 else float("nan"),
                      "ganancia_rel_pct": 100 * (po / max(pr.mean(), 1e-12) - 1),
                      "P_un_boleto_exacta": prob_exacta_boleto(sp, t),
                      "cota_union_B_boletos": min(1.0, B * prob_exacta_boleto(sp, t))})
    boletos = [sorted(int(v) + sp.vmin for v in row) for row in sel]
    w_ref = [math.exp(gs.BETA_POPULARIDAD * gs.puntaje_antipopularidad(sp, sorted(int(x) + sp.vmin for x in
             rng.choice(V, n, replace=False)))) for _ in range(1500)]
    w_medio = float(np.mean(w_ref))
    filas_b = []
    for bol in boletos:
        sc = gs.puntaje_antipopularidad(sp, bol)
        filas_b.append({"boleto": " - ".join(f"{v:02d}" for v in bol), "pop_score": round(sc, 4),
                        "dilution_reduction_pct": round(100 * (1 - math.exp(gs.BETA_POPULARIDAD * sc) / w_medio), 2)})
    info = {"backend": be.nombre, "dispositivo": gestor.dispositivo, "precision": gestor.precision, "K": K, "B": B,
            "M": int(M), "M_valid": int(M_valid), "iteraciones": int(iteraciones), "cadenas": C,
            "lam_pop": float(lam_pop), "tiempo_s": round(time.time() - t_ini, 2),
            "J_opt": float(sum(w * Pm[0, t] for t, w in niveles.items())),
            "J_aleatorio_media": float(np.mean([sum(w * Pm[r, t] for t, w in niveles.items())
                                                for r in range(1, Pm.shape[0])]))}
    return {"boletos": boletos, "tabla": pd.DataFrame(filas_b), "cobertura": pd.DataFrame(filas),
            "historial": pd.DataFrame(hist), "candidatos": [int(c) + sp.vmin for c in cand], "info": info,
            "niveles": niveles}


def _dtype_torch(be, dt):
    import torch
    return {"f16": torch.float16, "f32": torch.float32}[dt]


def cobertura_exacta_pequena(sp, boletos, max_combinaciones=3_000_000):
    """
    P(max aciertos >= t) EXACTA por enumeración de todos los sorteos (solo si C(V,n) <= max_combinaciones; sirve
    para validar el estimador Monte Carlo en juegos pequeños y en Chispazo).
    """
    sp = gs.spec(sp)
    if comb(sp.V, sp.n) > max_combinaciones:
        raise ValueError("espacio demasiado grande para enumerar")
    T = np.zeros((len(boletos), sp.V), np.int8)
    for i, b in enumerate(boletos):
        for v in b:
            T[i, int(v) - sp.vmin] = 1
    cuenta = np.zeros(sp.n + 1)
    tot = 0
    for combo in itertools.combinations(range(sp.V), sp.n):
        h = T[:, list(combo)].sum(1).max()
        cuenta[: h + 1] += 1
        tot += 1
    return cuenta / tot


# ----------------------------------------------------------------------------------------------
# Cobertura para TODOS los juegos (botón "Correr todas las coberturas") + persistencia en la Capa 5
# ----------------------------------------------------------------------------------------------
def _liberar_vram():
    """Libera la caché de VRAM entre juegos (no hace nada sin torch/CUDA)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def cobertura_juego(juego, B=10, probs=None, gate="CERRADA", ww=None, gestor=None, seed=0, eco=None, progreso=None):
    """
    Cobertura de UN juego. Subconjunto (Melate, Revancha, Revanchita, Melate-Retro, Chispazo): wheeling por recocido
    simulado, ponderado por `probs` solo si la Honesty Gate está ABIERTA (si está CERRADA => uniforme + penalización
    anti-crowding). Posicional (Tris, Gana-Gato): NO existe wheeling aplicable; se generan B boletos distintos por
    muestreo CSPRNG con el filtro Anti-Crowding (no cambia la probabilidad de ganar de ningún boleto).
    Devuelve dict {juego, tipo, boletos, tabla, info, wheeling}; `tabla` trae índice anti-crowding y EV por boleto.
    """
    import economia as eco_m
    sp = gs.spec(juego)
    ww = ww or {}
    eco = eco or {}
    B = int(B)
    abierta = str(gate).upper() == "ABIERTA"
    if sp.tipo == "subset":
        pesos = None
        if abierta and probs is not None and len(probs) == sp.V:
            pesos = np.asarray(probs, float)
        M = int(ww.get("escenarios", 200000))
        r = optimizar_cobertura(
            sp, B, int(min(sp.V, max(sp.n, ww.get("k_candidatos", 20)))), None, pesos, gestor, M,
            int(ww.get("escenarios_validacion", 400000)), int(ww.get("iteraciones", 3000)), int(ww.get("cadenas", 32)),
            {int(k): float(v) for k, v in ww.get("pesos_nivel", {}).items()} or None,
            float(ww.get("lam_popularidad", 0.5)), float(ww.get("T0", 0.002)), float(ww.get("T1", 0.00002)), 20,
            int(seed), progreso)
        boletos = r["boletos"]
        metodo = "wheeling (recocido simulado)" + (" ponderado por modelo" if pesos is not None else " uniforme + anti-crowding")
        evs = []
        bolsa_j = (eco.get("bolsas") or {}).get(sp.clave, None if sp.clave == "Chispazo" else eco.get("bolsa", 51_600_000))
        try:
            if bolsa_j is None:
                raise ValueError("sin bolsa configurada para este juego")
            Ew = eco_m.normalizador_w(sp, eco.get("beta") or gs.BETA_POPULARIDAD, seed=seed)[0]
            for b in boletos:
                evs.append(eco_m.ev_boleto(sp, b, float(bolsa_j), None,
                                           int(eco.get("otros_boletos", 3_000_000)), eco.get("beta"),
                                           float(eco.get("impuesto", 0.0)), Ew).get("ev", np.nan))
        except Exception:
            evs = [np.nan] * len(boletos)
        info = dict(r["info"])
        wheel = r
    else:
        rng = __import__("secrets").SystemRandom()
        scores = np.asarray(probs, float) if (abierta and probs is not None) else gs.uniforme_vector(sp)
        vistos, boletos = set(), []
        for _ in range(B * 20):
            if len(boletos) >= B:
                break
            b = eco_m.generar_anticrowding(sp, scores, n_cand=300, rng=rng)
            b = b[0] if isinstance(b, tuple) else b
            b = [int(x) for x in (b["boleto"] if isinstance(b, dict) else b)]
            if tuple(b) not in vistos:
                vistos.add(tuple(b))
                boletos.append(b)
        evs = [np.nan] * len(boletos)
        metodo = "muestreo CSPRNG + anti-crowding (posicional: no hay wheeling)"
        info = {"backend": "CSPRNG", "B": B}
        wheel = None
    filas = []
    for b, ev in zip(boletos, evs):
        ia = eco_m.indice_anticrowding(sp, b)
        filas.append({"juego": sp.clave, "boleto": " ".join(str(v) for v in b), "indice_anticrowding": ia["indice"],
                      "pop_score": ia["pop_score"], "ev": ev})
    return {"juego": sp.clave, "tipo": sp.tipo, "boletos": boletos, "tabla": pd.DataFrame(filas), "info": info,
            "metodo": metodo, "gate": "ABIERTA" if abierta else "CERRADA", "wheeling": wheel}


def persistir_cobertura(run_id, rc, db, concurso_objetivo=None, presupuesto=None):
    """Guarda en la Capa 5 del run_id todos los boletos de una cobertura y marca la capa como COMPLETA."""
    import audit_db
    t = rc["tabla"]
    cob = None
    w = rc.get("wheeling")
    if w is not None and "cobertura" in w:
        cob = w["cobertura"].to_dict("records")
    audit_db.guardar_capa5_boletos(
        run_id, rc["juego"], rc["boletos"], concurso_objetivo, rc["metodo"],
        presupuesto or len(rc["boletos"]), cob, t["indice_anticrowding"].tolist(), t["ev"].tolist(),
        {"info": rc["info"], "gate": rc["gate"]}, db)
    audit_db.marcar_capa(run_id, rc["juego"], "capa_5_economia_wheeling", "COMPLETA", db)


def correr_todas(juegos, run_id, db, cfg, probs_por_juego=None, gate_por_juego=None, objetivo_por_juego=None,
                 gestor=None, progreso=None, B=None):
    """
    Itera sobre los juegos: cobertura -> persistencia Capa 5 -> liberar VRAM. progreso(fr, mensaje).
    Devuelve {juego: resultado | {'error': str}} (un juego que falla no detiene a los demás).
    """
    import audit_db
    probs_por_juego, gate_por_juego, objetivo_por_juego = probs_por_juego or {}, gate_por_juego or {}, objetivo_por_juego or {}
    ww = cfg.get("gpu_y_avanzado", {}).get("wheeling", {})
    B = int(B or ww.get("boletos", 10))
    out = {}
    for i, j in enumerate(juegos):
        if progreso:
            progreso(i / len(juegos), f"{j}: generando cobertura ({i + 1}/{len(juegos)})")
        try:
            rc = cobertura_juego(j, B, probs_por_juego.get(j), gate_por_juego.get(j, "CERRADA"), ww, gestor,
                                 int(cfg.get("seed", 0)), cfg.get("economia", {}))
            persistir_cobertura(run_id, rc, db, objetivo_por_juego.get(j), B)
            out[j] = rc
        except Exception as e:
            audit_db.log_error(f"cobertura_todas:{j}", e, db, mostrar=False)
            out[j] = {"error": f"{type(e).__name__}: {e}"}
        _liberar_vram()
        if progreso:
            progreso((i + 1) / len(juegos), f"{j}: listo")
    return out


def consolidar_coberturas(resultados):
    """DataFrame único con todos los volantes (los juegos con error se omiten)."""
    partes = [r["tabla"].assign(metodo=r["metodo"], gate=r["gate"]) for r in resultados.values() if "tabla" in r]
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
