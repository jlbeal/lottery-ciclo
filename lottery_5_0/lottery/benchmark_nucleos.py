"""
benchmark_nucleos.py — mide EN TU PC cuánto acelera --nucleos y recomienda un valor.
Uso:  python benchmark_nucleos.py        (≈2-4 min; no lo corras mientras otro paso pesado usa la CPU)
Prueba la tarea que sí se beneficia: el laboratorio de falsos positivos (paso 19) con los 7 juegos repartidos en procesos.
La carga se calibra sola para que la corrida en serie dure ≥ ~20 s (si dura 1-2 s, arrancar procesos domina y no mide nada).
Comprueba que el resultado es idéntico y recomienda el valor con menor tiempo que aún tenga eficiencia >= 50 %.
"""
import argparse
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objetivo_s", type=float, default=20.0, help="duración mínima deseada de la corrida en serie")
    ap.add_argument("--candidatos", type=int, nargs="+", default=None)
    a = ap.parse_args()
    import pandas as pd
    import false_positive_lab as fl
    import games_spec as gs
    import paralelo
    juegos = tuple(gs.resumen_juegos()["juego"])
    total = os.cpu_count() or 1
    cand = a.candidatos or sorted({1, 2, 3, 4, 5, 6} | {total // 2 - 1} - {0})
    cand = [c for c in cand if c == 1 or c <= max(1, total - 1)]
    print(f"Hilos lógicos: {total}. Juegos: {len(juegos)}. Candidatos: {cand}")

    def correr(n, reps):
        t = time.perf_counter()
        r = fl.correr_laboratorio(juegos=juegos, N=500, reps=reps, B=19, seed=0, reps_aux=max(3, reps // 2), nucleos=n)
        return time.perf_counter() - t, r

    reps = 6
    seg, ref = correr(1, reps)
    while seg < a.objetivo_s and reps < 400:
        reps = min(400, int(reps * max(1.5, 1.1 * a.objetivo_s / max(seg, 0.1))))
        print(f"  calibrando: serie con reps={reps} ...", flush=True)
        seg, ref = correr(1, reps)
    t1, filas = seg, [(1, 1, seg, 1.0, 1.0)]
    print(f"  nucleos= 1: {seg:6.1f} s (reps={reps}, referencia)", flush=True)
    for n in [c for c in cand if c > 1]:
        s, r = correr(n, reps)
        for j in juegos:
            pd.testing.assert_frame_equal(ref["juegos"][j]["fpr"], r["juegos"][j]["fpr"])
        u = paralelo.nucleos_utiles(n)
        filas.append((n, u, s, t1 / s, t1 / s / u))
        print(f"  nucleos={n:>2}: {s:6.1f} s | aceleración x{t1 / s:4.2f} | eficiencia {100 * t1 / s / u:3.0f} %", flush=True)
    buenos = [f for f in filas if f[4] >= 0.5] or filas[:1]
    mejor = min(buenos, key=lambda f: f[2])
    print("\nResultado idéntico en todos los núcleos probados: SÍ")
    print(f"Recomendación para tu PC: --nucleos {mejor[0]}  (x{mejor[3]:.2f} más rápido que 1 núcleo)")
    print("Úsalo así:  .\\correr_todo.ps1 -Nucleos", mejor[0])
    print("Nota: con 7 juegos, más de 7 procesos no ayudan; el paso 9 (detección temporal) es corto y casi no se beneficia.")


if __name__ == "__main__":
    main()
