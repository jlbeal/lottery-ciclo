"""
paralelo_juegos.py — LOTTERY 5.0: trabajadores "un juego por proceso" para --signal_discovery, --forense_4_0 y --forense_tesis.

Cada trabajador hace EXACTAMENTE lo que hacía el bucle serial de lottery_master para un juego (misma semilla, mismos archivos),
y devuelve (juego, texto_stdout, texto_stderr, error). El texto se imprime en orden de juego desde el proceso principal; el
progreso interno se imprime con prefijo [juego] cuando corre en paralelo. Un error en un juego no detiene a los demás.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

import audit_db
import games_spec as gs


def _prog(j, prefijo):
    def f(fr, m):
        print(f"{prefijo}[{fr * 100:5.1f}%] {m}", flush=True)
    return f


def _fin(j, out, err, exc):
    return (j, "\n".join(out), "".join(err), None if exc is None else "".join(traceback.format_exception_only(type(exc), exc)).strip())


def signal_discovery_juego(args):
    j, cfg, scfg, prefijo = args
    out, err = [], []
    try:
        import signal_discovery as sdm
        carpeta = os.path.join(cfg["salida_dir"], "signal_discovery")
        os.makedirs(carpeta, exist_ok=True)
        run = audit_db.nuevo_run_id()
        r = sdm.correr_signal_discovery(gs.cargar_sorteos(j, cfg["data_dir"]), j, scfg, db=cfg["db"], run_id=run,
                                        seed=cfg["seed"], progreso=_prog(j, prefijo))
        r["hallazgos"].to_csv(os.path.join(carpeta, f"{j}_hallazgos.csv"), index=False)
        out.append(f"\n## {j}  (run {run})")
        for p in r["preguntas"]:
            out.append(f"  {p['n']}. {p['pregunta']}\n     [{p['estado']}] {p['veredicto']}")
        for w in r.get("advertencias", []):
            out.append(f"  AVISO: {w}")
        for e in r["errores"]:
            err.append(f"   [ERROR en {e['modulo']}] {e['error']}\n")
        return _fin(j, out, err, None)
    except Exception as e:
        return _fin(j, out, err, e)


def forense_4_0_juego(args):
    j, cfg, config_forense, perfil, hipotesis_lab, prefijo = args
    out, err = [], []
    try:
        import config_forense as cff
        import forense_investigacion as fin
        carpeta = os.path.join(cfg["salida_dir"], "forense_4_0")
        os.makedirs(carpeta, exist_ok=True)
        cfgf = cff.cargar_config_forense(config_forense, perfil)
        run = audit_db.nuevo_run_id()
        r = fin.investigar_y_guardar(gs.cargar_sorteos(j, cfg["data_dir"]), j, cfg=cfgf, db=cfg["db"], run_id=run,
                                     seed=cfg["seed"], hipotesis_lab=hipotesis_lab, progreso=_prog(j, prefijo))
        ruta = os.path.join(carpeta, f"{j}_{run}.md")
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(r["reporte_md"])
        with open(os.path.join(carpeta, f"{j}_{run}.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in fin.resumen_json(r).items() if k != "reporte_md"}, f, ensure_ascii=False, indent=1)
        out.append(f"\n## {j} (run {run}) nivel global: {r['nivel_global']}\n   informe: {ruta}")
        for e in r["errores"]:
            err.append(f"   [ERROR en {e['modulo']}] {e['error']}\n")
        return _fin(j, out, err, None)
    except Exception as e:
        return _fin(j, out, err, e)


def forense_tesis_juego(args):
    j, cfg, validos, prefijo = args
    out, err = [], []
    try:
        import forense_tesis as ft
        carpeta = os.path.join(cfg["salida_dir"], "forense_tesis")
        os.makedirs(carpeta, exist_ok=True)
        dpj = {x: gs.cargar_sorteos(x, cfg["data_dir"]) for x in validos}
        r = ft.correr_forense_tesis(dpj[j], j, cfg, draws_por_juego=dpj if len(validos) > 1 else None,
                                    progreso=_prog(j, prefijo), db=cfg["db"])
        r["bateria"].to_csv(os.path.join(carpeta, f"{j}_bateria.csv"), index=False)
        for nom, t in r["tablas"].items():
            t.to_csv(os.path.join(carpeta, f"{j}_{nom}.csv"), index=False)
        out.append(f"\n## {j}: {r['texto']}")
        out.append("   BY: " + r["clasificacion_BY"]["texto"])
        for e in r["errores"]:
            err.append(f"   [ERROR en {e['paso']}] {e['error']}\n")
        return _fin(j, out, err, None)
    except Exception as e:
        return _fin(j, out, err, e)


def ordenar_por_carga(juegos, cfg):
    """Juegos de mayor a menor número de sorteos (los más pesados primero): con un juego por proceso, lanzar primero los
    pesados evita que el último arranque tarde y alargue el total (en la corrida real el paso 8 tardó 9.9 h por esto)."""
    def n(j):
        try:
            return len(gs.cargar_sorteos(j, cfg["data_dir"]))
        except Exception:
            return 0
    return sorted(juegos, key=lambda j: -n(j))


def emitir(resultados):
    """Imprime los resultados que van llegando (en orden) y devuelve cuántos juegos fallaron."""
    fallos = 0
    for j, texto, err, exc in resultados:
        if texto:
            print(texto, flush=True)
        if err:
            sys.stderr.write(err)
        if exc:
            fallos += 1
            sys.stderr.write(f"   [FALLO en {j}] {exc}\n")
    return fallos
