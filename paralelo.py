"""
paralelo.py — LOTTERY 5.0: reparto de tareas independientes entre núcleos de CPU (procesos).

Reglas: (1) con nucleos<=1 todo corre en serie y en el mismo proceso (comportamiento anterior, sin riesgo);
(2) el resultado NO depende del número de núcleos: cada tarea lleva su propia semilla y el orden de salida es el de entrada;
(3) contexto "spawn" (el único de Windows) para que lo probado aquí sea lo que corre allá; (4) cada proceso limita BLAS a 1 hilo
para no sobresuscribir la CPU (N procesos × M hilos).
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def nucleos_utiles(pedidos=None, reservar=1):
    """Núcleos a usar: lo pedido (acotado a [1, hilos lógicos−reservar]) o 1 si no se pide nada."""
    if not pedidos or int(pedidos) <= 1:
        return 1
    total = os.cpu_count() or 1
    return max(1, min(int(pedidos), max(1, total - reservar)))


def _init():
    os.environ["LOTTERY_EN_PARALELO"] = "1"      # los módulos internos evitan abrir sus propios procesos (n_jobs, cores de MCMC)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"


def mapear(fn, tareas, nucleos=1):
    """[fn(t) for t in tareas] en orden. `fn` debe ser una función de módulo (picklable) y cada tarea autocontenida."""
    tareas = list(tareas)
    n = nucleos_utiles(nucleos) if nucleos else 1
    if n <= 1 or len(tareas) <= 1:
        return [fn(t) for t in tareas]
    with ProcessPoolExecutor(max_workers=min(n, len(tareas)), mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        return list(ex.map(fn, tareas))


def iterar(fn, tareas, nucleos=1):
    """Como `mapear` pero entrega cada resultado EN ORDEN en cuanto está listo (para imprimir/guardar juego a juego)."""
    tareas = list(tareas)
    n = nucleos_utiles(nucleos) if nucleos else 1
    if n <= 1 or len(tareas) <= 1:
        for t in tareas:
            yield fn(t)
        return
    with ProcessPoolExecutor(max_workers=min(n, len(tareas)), mp_context=mp.get_context("spawn"), initializer=_init) as ex:
        yield from ex.map(fn, tareas)
