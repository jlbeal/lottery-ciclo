#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experimental_lab.py - LOTTERY 3.0: laboratorio OPCIONAL y aislado. No lo importa ningún módulo del flujo principal.

(a) Tómbola paramétrica: simulador físico ILUSTRATIVO (esferas en un tambor 2D con gravedad, rebotes y extracción por
    zona de salida). NO está calibrado con mediciones reales: sirve para estudiar la POTENCIA de las pruebas ante un
    sesgo mecánico conocido (p.ej., masa/rugosidad distinta de una esfera) y, cuando existan logs de máquinas, como
    esqueleto donde sustituir los parámetros por medidos.
(b) Referencia cuántica académica (PennyLane/Qiskit, importación perezosa): H^n + medición produce enteros uniformes; sirve
    de comparativa de mecanismo ideal, no de modelo de la lotería. Sin esas librerías, un simulador de vector de estado
    propio da la misma distribución.
"""
import importlib

import numpy as np


def disponible(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def simular_tombola(n_esferas=56, n_extraer=6, pasos=400, sesgo_esfera=None, intensidad=0.0, seed=0, radio=0.03,
                    paso_t=0.02):
    """
    Una extracción: devuelve los n_extraer números extraídos (1..n_esferas) ordenados. `sesgo_esfera` (índice 0-based) con
    `intensidad` ∈ [0,1] aumenta su rozamiento efectivo (se atasca más abajo, sale menos). Dinámica simplificada.
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-0.8, 0.8, (n_esferas, 2))
    vel = rng.normal(0, 0.5, (n_esferas, 2))
    vivas = np.ones(n_esferas, bool)
    sacadas = []
    fric = np.full(n_esferas, 0.995)
    if sesgo_esfera is not None:
        fric[sesgo_esfera] = 0.995 - 0.05 * intensidad
    for t in range(pasos):
        vel[:, 1] -= 0.4 * paso_t                               # gravedad
        vel += rng.normal(0, 0.15, vel.shape) * paso_t * 10     # aire agitando
        pos += vel * paso_t
        vel *= fric[:, None]
        for ax in (0, 1):                                        # paredes del tambor [-1,1]²
            lo, hi = pos[:, ax] < -1 + radio, pos[:, ax] > 1 - radio
            vel[lo | hi, ax] *= -0.9
            pos[lo, ax], pos[hi, ax] = -1 + radio, 1 - radio
        if t > pasos // 4 and t % max(1, (pasos // 4) // n_extraer) == 0 and len(sacadas) < n_extraer:
            cand = np.where(vivas)[0]
            j = cand[np.argmin(pos[cand, 1] ** 2 * 0 + (pos[cand, 0] ** 2 + (pos[cand, 1] - 1) ** 2))]   # la más cercana a la boca
            sacadas.append(j + 1)
            vivas[j] = False
            pos[j] = (5, 5)
            vel[j] = 0
    while len(sacadas) < n_extraer:
        j = np.where(vivas)[0][0]
        sacadas.append(j + 1)
        vivas[j] = False
    return sorted(sacadas)


def simular_historia_tombola(N, **kw):
    seed = kw.pop("seed", 0)
    return np.array([simular_tombola(seed=seed + i, **kw) for i in range(N)], int)


def qrng_enteros(n_valores, shots, seed=0, motor="auto"):
    """Enteros uniformes en [0, 2^q) con q=ceil(log2 n_valores) mediante H^q + medición; rechazo si ≥ n_valores."""
    q = int(np.ceil(np.log2(n_valores)))
    if motor in ("auto", "pennylane") and disponible("pennylane"):                      # pragma: no cover
        import pennylane as qml
        dev = qml.device("default.qubit", wires=q, shots=shots, seed=seed)

        @qml.qnode(dev)
        def circ():
            for w in range(q):
                qml.Hadamard(w)
            return qml.sample()
        m = np.asarray(circ())
        v = (m * (1 << np.arange(q - 1, -1, -1))).sum(1)
        motor_usado = "pennylane"
    else:
        rng = np.random.default_rng(seed)
        amp = np.full(1 << q, 1 / np.sqrt(1 << q))                                       # vector de estado de H^q|0>
        v = rng.choice(1 << q, size=shots, p=amp ** 2)
        motor_usado = "simulador_propio"
    return v[v < n_valores], motor_usado
