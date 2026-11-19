#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_3_0.py - mide (no estima) tiempos, calibración y potencia de los módulos LOTTERY 3.0.
Uso:  python benchmark_3_0.py [--salida docs/benchmark_3_0.json]
Cada cifra de docs/MODEL_BENCHMARKS.md sale de este script en la máquina donde se ejecutó (el JSON guarda CPU/Python).
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

import games_spec as gs


def _t(f):
    t0 = time.time()
    r = f()
    return r, round(time.time() - t0, 2)


def _sesgado(N, seed, pesos, desde=0):
    d = gs.simular_sorteos("Chispazo", N, seed=seed).copy()
    rng = np.random.default_rng(seed + 7)
    w = np.ones(28)
    for k, f in pesos.items():
        w[k] = f
    w /= w.sum()
    cols = [f"n{i}" for i in range(1, 6)]
    for i in range(desde, N):
        d.loc[d.index[i], cols] = np.sort(rng.choice(np.arange(1, 29), 5, replace=False, p=w))
    return d


def main(salida):
    import signal_discovery as sd
    import evt_avanzado as ev
    import fisica_estadistica as fe
    import geometria_info as gi
    import espectral_wavelet as ew
    import tda_avanzado as ta
    import cambios_kernel as ck
    import bayes_jerarquico as bj
    import gnn_temporal as gt
    import modelos_conjunto as mc
    out = {"entorno": {"python": sys.version.split()[0], "plataforma": platform.platform(),
                       "cpus": os.cpu_count(), "torch": False}}
    try:
        import torch  # noqa: F401
        out["entorno"]["torch"] = True
    except Exception:
        pass
    B = 100
    out["tiempos_s"] = {}
    for juego, N in (("Chispazo", 1500), ("Melate", 1200)):
        d = gs.simular_sorteos(juego, N, seed=1)
        sp = gs.spec(juego)
        fila = {}
        fila["motor_hipotesis"] = _t(lambda: sd.SignalDiscoveryEngine(juego).correr(d, B=B, registrar=False))[1]
        fila["scan"] = _t(lambda: sd.correr_scan(d, juego, B=B))[1]
        fila["evt"] = _t(lambda: ev.correr_evt(d, juego, B=B))[1]
        fila["ising"] = _t(lambda: fe.prueba_ising(d, juego, B=B))[1]
        fila["geometria"] = _t(lambda: gi.prueba_geometrica(d, juego, B=B))[1]
        fila["wavelet"] = _t(lambda: ew.correr_wavelet(d, juego, B=B))[1]
        fila["tda_H0_H1"] = _t(lambda: ta.correr_tda_avanzado(d, juego, B=B))[1]
        fila["kernel_cpd"] = _t(lambda: ck.correr_kernel_cpd(d, juego, B=B))[1]
        fila["bayes_jerarquico"] = _t(lambda: bj.correr_bayes_jerarquico(d, juego, T=400))[1]
        fila["orquestador_completo_B100"] = _t(lambda: sd.correr_signal_discovery(
            d, juego, {"B": B, "B_modulos": B}))[1]
        out["tiempos_s"][f"{juego}_N{N}_B{B}"] = fila
    # calibración del motor bajo el nulo
    out["control_negativo_motor"] = {}
    for juego, N, reps in (("Chispazo", 1200, 120), ("Tris", 1500, 40), ("Melate", 1200, 40)):
        r, t = _t(lambda: sd.SignalDiscoveryEngine(juego).control_negativo(N, reps=reps, B=100, seed=50))
        out["control_negativo_motor"][juego] = {**r, "N": N, "segundos": t}
    # potencia del motor: sesgo sembrado en Chispazo N=1500, 20 réplicas por escenario
    out["potencia_motor"] = {}
    for nombre, pesos in (("1 número x1.5", {5: 1.5}), ("1 número x2.0", {5: 2.0}), ("2 números x2.2", {0: 2.2, 1: 2.2})):
        hits = 0
        for s in range(20):
            r = sd.SignalDiscoveryEngine("Chispazo").correr(_sesgado(1500, 300 + s, pesos), B=100, seed=s, registrar=False)
            hits += int(r["resumen"]["FWER_candidatas"] > 0)
        out["potencia_motor"][nombre] = {"reps": 20, "tasa_deteccion_FWER": hits / 20}
    # ventaja OOS: uniforme vs EWMA vs GNN sobre nulo y sobre un par que coocurre
    sp = gs.spec("Chispazo")
    p0 = np.full(sp.K, sp.p0)
    rng = np.random.default_rng(3)
    d0 = gs.simular_sorteos("Chispazo", 1500, seed=7)
    d1 = d0.copy()
    for i in range(1500):
        if rng.random() < 0.3:
            d1.loc[d1.index[i], [f"n{k}" for k in range(1, 6)]] = sorted(list(rng.choice(np.arange(3, 29), 3, replace=False)) + [1, 2])
    gt.registrar(torch_tambien=False)
    out["ventaja_oos_bits_por_sorteo"] = {}
    try:
        for nombre, d in (("nulo_uniforme", d0), ("par_coocurrente_30pct", d1)):
            Y = gs.indicadores(d, sp)
            wf, t = _t(lambda: mc.walk_forward_anidado(Y, p0, modelos=["Uniforme", "EWMA", "GNN_SAGE"], K_externo=3))
            fila = {"segundos": t}
            for j, m in enumerate(wf["nombres"]):
                if m == "Uniforme":
                    continue
                ig = mc.ganancia_informacion(wf["d"][:, j], B=500)
                dj = mc.ganancia_conjunta(wf["P"][m], wf["Y_test"], sp)
                igj = mc.ganancia_informacion(dj, B=500)
                fila[m] = {"IG_marginal": round(ig["IG_bits_por_sorteo"], 5), "IC95_marginal": [round(x, 5) for x in ig["IC95_bits"]],
                           "IG_conjunta": round(igj["IG_bits_por_sorteo"], 5), "IC95_conjunta": [round(x, 5) for x in igj["IC95_bits"]]}
            out["ventaja_oos_bits_por_sorteo"][nombre] = fila
    finally:
        gt.desregistrar()
    os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=os.path.join("docs", "benchmark_3_0.json"))
    main(ap.parse_args().salida)
