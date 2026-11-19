"""
config_unificada.py — LOTTERY 5.0, Fase 6: UNA sola fuente de parámetros sobre los dos archivos existentes.

config.yaml (pipeline) y config_forensic.yaml (forense 4.0) repetían parámetros con el mismo significado (alpha, semilla,
dispositivo, q de FDR…). No se fusionan los archivos (compatibilidad hacia atrás): se declara un MAPA de parámetros
canónicos → rutas en cada archivo, se detectan conflictos, y se aplica un cambio en TODAS las rutas a la vez.
La huella `config_hash` (SHA-256 del JSON canónico de ambas configuraciones) identifica de forma única una corrida y es la
clave de la caché junto con el SHA-256 de los CSV.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

# parámetro canónico → [(archivo, ruta con puntos)]   archivo ∈ {"L": config.yaml, "F": config_forensic.yaml}
MAPA = {
    "alpha": [("L", "alpha"), ("L", "significancia.alpha_global"), ("L", "signal_discovery.alpha"), ("F", "forensic_statistics.alpha")],
    "seed": [("L", "seed"), ("F", "forensic_statistics.seed")],
    "dispositivo": [("L", "gpu_y_avanzado.dispositivo"), ("L", "nulo_fisico.dispositivo"), ("F", "forensic_statistics.dispositivo")],
    "fdr_q": [("L", "significancia.fdr_q"), ("F", "multiple_testing.q")],
}
RANGOS = {"alpha": (0.0, 1.0), "fdr_q": (0.0, 1.0)}
DISPOSITIVOS = ("auto", "cpu", "cuda", "gpu")
PRECISIONES = ("auto", "fp32", "fp16", "bf16", "fp64")


def _get(d, ruta):
    for k in ruta.split("."):
        if not isinstance(d, dict) or k not in d:
            return None, False
        d = d[k]
    return d, True


def _set(d, ruta, v):
    ks = ruta.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = v


def conflictos(cfg_l, cfg_f):
    """Parámetros canónicos con valores distintos entre sus rutas. [{parametro, valores:{ruta: valor}}]."""
    out = []
    for p, rutas in MAPA.items():
        vals = {}
        for arch, r in rutas:
            v, ok = _get(cfg_l if arch == "L" else cfg_f, r)
            if ok:
                vals[f"{arch}:{r}"] = v
        if len({json.dumps(v, sort_keys=True) for v in vals.values()}) > 1:
            out.append({"parametro": p, "valores": vals})
    return out


def aplicar_parametros(cfg_l, cfg_f, params):
    """Copias de ambas configuraciones con cada parámetro canónico escrito en TODAS sus rutas. Valida antes."""
    err = validar_parametros(params)
    if err:
        raise ValueError("; ".join(err))
    L, F = copy.deepcopy(cfg_l), copy.deepcopy(cfg_f)
    for p, v in params.items():
        if p in MAPA:
            for arch, r in MAPA[p]:
                _set(L if arch == "L" else F, r, v)
        elif p == "precision":
            _set(L, "gpu_y_avanzado.precision", v)
        else:
            raise ValueError(f"parámetro no unificado: {p!r} (válidos: {sorted(MAPA) + ['precision']})")
    return L, F


def validar_parametros(params):
    err = []
    for p, v in params.items():
        if p in RANGOS:
            lo, hi = RANGOS[p]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo < v < hi:
                err.append(f"{p}={v!r} fuera de ({lo}, {hi})")
        elif p == "seed":
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                err.append(f"seed={v!r} debe ser entero ≥ 0")
        elif p == "dispositivo" and v not in DISPOSITIVOS:
            err.append(f"dispositivo={v!r} no válido {DISPOSITIVOS}")
        elif p == "precision" and v not in PRECISIONES:
            err.append(f"precision={v!r} no válida {PRECISIONES}")
    return err


def validar_unificada(cfg_l, cfg_f):
    """Valida ambas configuraciones y su coherencia. Devuelve {ok, errores, conflictos}. No lanza."""
    import config_forense as cf
    err = []
    try:
        cf.validar(cfg_f)
    except cf.ErrorConfig as e:
        err.append(str(e))
    vals = {}
    for p, rutas in MAPA.items():
        arch, r = rutas[0]
        v, ok = _get(cfg_l if arch == "L" else cfg_f, r)
        if ok:
            vals[p] = v
    for p in ("precision",):
        v, ok = _get(cfg_l, "gpu_y_avanzado.precision")
        if ok:
            vals[p] = v
    err += validar_parametros(vals)
    for k in ("juegos", "data_dir", "db"):
        if k not in cfg_l:
            err.append(f"config.yaml sin '{k}'")
    cs = conflictos(cfg_l, cfg_f)
    return {"ok": not err and not cs, "errores": err, "conflictos": cs}


def config_hash(cfg_l, cfg_f=None):
    """SHA-256 del JSON canónico (claves ordenadas) de ambas configuraciones. Idéntico ⇔ misma configuración efectiva."""
    blob = json.dumps({"L": cfg_l, "F": cfg_f or {}}, sort_keys=True, default=str, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_archivo(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def sha256_csvs(data_dir, juegos):
    """{juego: sha256 del CSV del juego (nombre exacto según games_spec)}. Archivo ausente → None (no se inventa)."""
    import games_spec as gs
    out = {}
    for j in juegos:
        ruta = os.path.join(data_dir, gs.spec(j).archivo)
        out[j] = sha256_archivo(ruta) if os.path.exists(ruta) else None
    return out
