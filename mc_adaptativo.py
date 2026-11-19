#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mc_adaptativo.py - Monte Carlo de precisión adaptativa bajo el nulo físico (LOTTERY 4.0).

Protocolo (config_forensic.yaml › monte_carlo):
  piloto       B=999     -> si p_piloto > umbral_piloto (0.10) se termina: no hay nada que confirmar.
  confirmación B=19999   -> réplicas INDEPENDIENTES (semilla distinta; no se reutilizan las del piloto, así el p final no
                            hereda la selección "pasó el piloto"). Si p ≤ umbral_confirmación (0.001) -> extremo.
  extremo      B=199999  -> de nuevo réplicas independientes; es el p final de los casos extremos.
p = (extremos + 1) / (B + 1) siempre (nunca 0). El p reportado es el de la ÚLTIMA etapa alcanzada; se incluye el IC de
Clopper-Pearson del p verdadero y el menor p alcanzable 1/(B+1) para que se vea la resolución.
`generar(B, seed)` debe devolver un vector (B,) con el estadístico bajo el nulo EXACTO (nulo_fisico).

LOTTERY 5.0 (Fase 1) - revisión de validez:
  * Bilateral `lado="bi"`: p = min(1, 2·min(p_izq, p_der)) con la corrección (k+1)/(B+1) en cada cola. Es válido para nulas ASIMÉTRICAS
    (el criterio anterior |x - media| >= |obs - media| solo es exacto si la nula es simétrica; sigue disponible como `bi_simetrico`).
  * Parada: el protocolo por etapas usa réplicas independientes (válido, ver arriba) y se añade la parada secuencial de
    Besag-Clifford (`p_secuencial`): se detiene al acumular h excedencias; p = h/(n_simulaciones) si se alcanzó h, (k+1)/(B+1) si no.
  * Trazabilidad: el resultado devuelve semillas por etapa, B por etapa, simulaciones totales y el método de p.
  * Calibración empírica: `calibrar_p` simula estadísticos bajo el nulo y mide P(p <= alfa) con IC de Clopper-Pearson y KS contra U(0,1).
"""
import numpy as np
from scipy import stats


def p_mc(obs, nula, lado="der"):
    """p de Monte Carlo con corrección de resolución finita (k+1)/(B+1). Devuelve (p, k) con k = excedencias de la cola usada
    (en "bi": de la cola MENOR; el p ya incluye el factor 2 y se limita a 1)."""
    nula = np.asarray(nula, float)
    B = len(nula)
    if lado == "der":
        k = int((nula >= obs).sum())
    elif lado == "izq":
        k = int((nula <= obs).sum())
    elif lado == "bi":
        kd, ki = int((nula >= obs).sum()), int((nula <= obs).sum())
        k = min(kd, ki)
        return min(1.0, 2.0 * (k + 1.0) / (B + 1.0)), k
    elif lado == "bi_simetrico":
        c = nula.mean()
        k = int((np.abs(nula - c) >= abs(obs - c)).sum())
    else:
        raise ValueError(f"lado desconocido: {lado!r} (der|izq|bi|bi_simetrico)")
    return (k + 1.0) / (B + 1.0), k


def ic_clopper_pearson(k, B, alpha=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, B - k + 1)
    hi = 1.0 if k == B else stats.beta.ppf(1 - alpha / 2, k + 1, B - k)
    return float(lo), float(hi)


def _nula(generar, B, seed, lote):
    partes, hechos, i = [], 0, 0
    while hechos < B:
        b = min(lote, B - hechos)
        partes.append(np.asarray(generar(b, seed * 1_000_003 + i), float).ravel())
        hechos += b
        i += 1
    return np.concatenate(partes)


def p_adaptativo(obs, generar, lado="der", B_piloto=999, B_confirmacion=19999, B_extremo=199999,
                 umbral_piloto=0.10, umbral_confirmacion=0.001, seed=0, lote=5000, adaptativo=True):
    etapas = []
    plan = [("piloto", B_piloto)]
    if adaptativo:
        plan += [("confirmacion", B_confirmacion), ("extremo", B_extremo)]
    umbrales = {"piloto": umbral_piloto, "confirmacion": umbral_confirmacion}
    p = k = B = None
    nula = None
    sim_total = 0
    for i, (nombre, Bn) in enumerate(plan):
        sem = seed + 17 * (i + 1)
        nula = _nula(generar, Bn, sem, lote)
        p, k = p_mc(obs, nula, lado)
        B = len(nula)
        sim_total += B
        etapas.append({"etapa": nombre, "B": B, "p": p, "semilla": sem})
        if nombre in umbrales and p > umbrales[nombre]:
            break
    lo, hi = ic_clopper_pearson(k, B)
    if lado == "bi":                                    # el IC de la cola menor se duplica igual que el p
        lo, hi = min(1.0, 2 * lo), min(1.0, 2 * hi)
    p_min = (2.0 if lado == "bi" else 1.0) / (B + 1.0)
    return {"p": float(p), "B_usado": int(B), "etapa_final": etapas[-1]["etapa"], "etapas": etapas,
            "IC95_p": (lo, hi), "p_min_posible": min(1.0, p_min), "nula_media": float(np.mean(nula)),
            "lado": lado, "semilla": int(seed), "simulaciones_totales": int(sim_total),
            "metodo_p": "(k+1)/(B+1)" + (" x2 (cola menor)" if lado == "bi" else "") + ", réplicas independientes por etapa"}


def p_secuencial(obs, generar, lado="der", h=20, B_max=100000, seed=0, lote=1000):
    """
    Parada secuencial de Besag-Clifford (1991): simula hasta acumular h excedencias o B_max réplicas.
      alcanzó h excedencias en n réplicas  -> p = h / n      (válido: p es super-uniforme bajo H0)
      agotó B_max con k < h                -> p = (k + 1) / (B_max + 1)
    Ahorra simulaciones cuando no hay evidencia (p grande) sin sesgar el p. Para "bi" se duplica la cola menor.
    """
    if lado not in ("der", "izq", "bi"):
        raise ValueError("lado debe ser der|izq|bi")
    kd = ki = n = 0
    i = 0
    while n < B_max:
        b = min(lote, B_max - n)
        x = np.asarray(generar(b, seed * 1_000_003 + i), float).ravel()
        i += 1
        # cumsum vectorizado: permite saber en qué réplica exacta se alcanza h
        cd = np.cumsum(x >= obs)
        ci = np.cumsum(x <= obs)
        base_d, base_i = kd, ki
        if lado == "der":
            tot = base_d + cd
        elif lado == "izq":
            tot = base_i + ci
        else:
            tot = np.minimum(base_d + cd, base_i + ci)
        hit = np.where(tot >= h)[0]
        if len(hit):
            n_stop = n + int(hit[0]) + 1
            p = float(h) / n_stop
            return {"p": min(1.0, p * (2 if lado == "bi" else 1)), "n_simulaciones": int(n_stop), "excedencias": int(h),
                    "parada": "h_alcanzado", "semilla": int(seed), "lado": lado, "h": int(h)}
        kd, ki = base_d + int(cd[-1]), base_i + int(ci[-1])
        n += len(x)
    k = {"der": kd, "izq": ki, "bi": min(kd, ki)}[lado]
    p = (k + 1.0) / (n + 1.0)
    return {"p": min(1.0, p * (2 if lado == "bi" else 1)), "n_simulaciones": int(n), "excedencias": int(k),
            "parada": "B_max", "semilla": int(seed), "lado": lado, "h": int(h)}


def calibrar_p(generar, n_rep=400, B=199, lado="der", alfas=(0.01, 0.05, 0.10), seed=0, metodo="mc"):
    """
    Calibración empírica: n_rep veces, un estadístico observado se saca de la MISMA nula (generar(1, s)) y se calcula su p con una
    nula independiente de tamaño B. Si el procedimiento es válido, P(p <= a) <= a (exacto: P = floor(a(B+1))/(B+1) para nulas continuas).
    Devuelve por alfa: tasa empírica, IC95 de Clopper-Pearson, `calibrado` (el alfa nominal cae dentro del IC o la tasa es menor)
    y el KS del conjunto de p contra U(0,1) (informativo: con p discretos el KS es conservador).
    """
    ps = np.empty(n_rep)
    for r in range(n_rep):
        obs = float(np.asarray(generar(1, seed * 7919 + 2 * r), float).ravel()[0])
        if metodo == "secuencial":
            ps[r] = p_secuencial(obs, generar, lado, h=10, B_max=B, seed=seed * 7919 + 2 * r + 1)["p"]
        else:
            nula = np.asarray(generar(B, seed * 7919 + 2 * r + 1), float).ravel()
            ps[r] = p_mc(obs, nula, lado)[0]
    filas = []
    for a in alfas:
        k = int((ps <= a).sum())
        lo, hi = ic_clopper_pearson(k, n_rep)
        filas.append({"alfa": a, "tasa_empirica": k / n_rep, "IC95": (lo, hi), "k": k, "n_rep": n_rep,
                      "calibrado": bool(k / n_rep <= a or lo <= a <= hi)})
    ks = stats.kstest(ps, "uniform")
    return {"tabla": filas, "ks_estadistico": float(ks.statistic), "ks_p": float(ks.pvalue), "p": ps,
            "todos_calibrados": all(f["calibrado"] for f in filas)}
