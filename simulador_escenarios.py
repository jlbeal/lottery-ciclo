#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simulador_escenarios.py - Los 13 escenarios sintéticos del prompt 4.0 con VERDAD CONOCIDA, para medir (no suponer) qué detecta el
sistema, con qué potencia y cuándo reconoce que los datos no permiten distinguir hipótesis.

Cada escenario genera datos con mecanismo conocido (nulo exacto + una perturbación) y un evaluador que aplica el detector que
corresponde. El resultado trae `esperado` (DETECTAR | NO_DETECTAR | NO_IDENTIFICABLE) y `cumple`. Los números de potencia y de
falsos positivos salen de repeticiones reales (`medir`), no de supuestos.
"""
import numpy as np
import pandas as pd

import games_spec as gs

ESCENARIOS = (
    "uniforme", "sesgo_leve_bola", "sesgo_fuerte_bola", "sesgo_posicion", "dependencia_pares", "cambio_regimen",
    "cambio_maquina", "cambio_conjunto", "alteracion_orden", "datos_duplicados", "datos_faltantes", "cambio_reglas",
    "anomalias_aleatorias",
)
ETIQUETA = {
    "uniforme": "Sorteos perfectamente uniformes", "sesgo_leve_bola": "Sesgo leve de una bola",
    "sesgo_fuerte_bola": "Sesgo fuerte de una bola", "sesgo_posicion": "Sesgo por posición",
    "dependencia_pares": "Dependencia entre pares", "cambio_regimen": "Cambio de régimen temporal",
    "cambio_maquina": "Cambio de máquina", "cambio_conjunto": "Cambio de conjunto de bolas",
    "alteracion_orden": "Alteración de orden de extracción", "datos_duplicados": "Datos duplicados",
    "datos_faltantes": "Datos faltantes", "cambio_reglas": "Cambio histórico de reglas",
    "anomalias_aleatorias": "Anomalías puramente aleatorias",
}
JUEGO_DEF = {"sesgo_posicion": "Tris", "cambio_reglas": "Melate"}
EFECTO = {"sesgo_leve_bola": 2.0, "sesgo_fuerte_bola": 6.0}   # multiplicador del peso de la bola (leve=2x, fuerte=6x)


def _cols(sp):
    return [f"n{i}" for i in range(1, sp.n + 1)]


def _base(juego, N, seed):
    return gs.simular_sorteos(juego, N, seed=seed).reset_index(drop=True).copy()


def _pesos(sp, bola, f):
    w = np.ones(sp.V)
    w[bola - sp.vmin] = f
    return w


def _sesgar(d, sp, idx, bola, f, rng):
    """Reescribe los sorteos `idx` con pesos de inclusión (Gumbel top-k, exacto) donde la bola pesa f veces más."""
    import fisica_estadistica as fe
    idx = np.asarray(idx)
    if len(idx) == 0:
        return d
    if sp.tipo == "subset":
        R = fe.simular_pl(sp, len(idx), _pesos(sp, bola, f), seed=int(rng.integers(2**31)))
        d.loc[d.index[idx], _cols(sp)] = np.sort(R + sp.vmin, axis=1)
    return d


def generar(escenario, juego=None, N=1500, seed=0, intensidad=None):
    """Devuelve dict: draws, juego, esperado, registros (maquina/conjunto), orden_real (df|None), verdad (descripción)."""
    juego = juego or JUEGO_DEF.get(escenario, "Chispazo")
    sp = gs.spec(juego)
    rng = np.random.default_rng(seed + 7919)
    out = {"escenario": escenario, "juego": sp.clave, "registros": {}, "orden_real": None, "verdad": "", "esperado": "NO_DETECTAR"}
    bola = max(sp.vmin + 3, sp.vmin)
    if escenario in ("uniforme", "anomalias_aleatorias"):
        d = _base(sp.clave, N, seed)
        out["verdad"] = "Nulo exacto sin perturbación."
    elif escenario in ("sesgo_leve_bola", "sesgo_fuerte_bola"):
        f = intensidad or EFECTO[escenario]
        d = _base(sp.clave, N, seed)
        d = _sesgar(d, sp, np.arange(N), bola, f, rng)
        out.update(verdad=f"La bola {bola} pesa {f}x desde el inicio.", esperado="DETECTAR")
    elif escenario == "sesgo_posicion":
        d = _base(sp.clave, N, seed)
        f = intensidad or 3.0
        pos = 0
        p = np.ones(sp.V)
        p[3 - sp.vmin if sp.vmin else 3] = f
        p /= p.sum()
        d[f"n{pos + 1}"] = rng.choice(np.arange(sp.vmin, sp.vmin + sp.V), size=N, p=p)
        out.update(verdad=f"En la posición 1 el dígito 3 pesa {f}x.", esperado="DETECTAR")
    elif escenario == "dependencia_pares":
        d = _base(sp.clave, N, seed)
        a, b = sp.vmin + 2, sp.vmin + 9
        q = intensidad or 0.30
        for i in range(N):
            if rng.random() < q:
                s = set(int(x) for x in d.loc[i, _cols(sp)])
                s |= {a, b}
                libres = [x for x in s if x not in (a, b)]
                while len(s) > sp.n:
                    s.remove(libres.pop(int(rng.integers(len(libres)))))
                d.loc[i, _cols(sp)] = sorted(s)
        out.update(verdad=f"Con prob. {q} el sorteo incluye juntas las bolas {a} y {b}.", esperado="DETECTAR")
    elif escenario == "cambio_regimen":
        d = _base(sp.clave, N, seed)
        f = intensidad or 4.0
        d = _sesgar(d, sp, np.arange(int(N * 0.6), N), bola, f, rng)
        out.update(verdad=f"Desde el 60% de la serie la bola {bola} pesa {f}x.", esperado="DETECTAR")
    elif escenario == "cambio_maquina":
        d = _base(sp.clave, N, seed)
        f = intensidad or 4.0
        d = _sesgar(d, sp, np.arange(N // 2, N), bola, f, rng)
        c0 = int(d["concurso"].min())
        out["registros"]["maquina"] = pd.DataFrame({"concurso_desde": [c0, c0 + N // 2], "concurso_hasta": [c0 + N // 2 - 1, c0 + N], "valor": ["M1", "M2"]})
        out.update(verdad=f"La máquina M2 (2.ª mitad) sesga la bola {bola}; M2 coincide con una época: no separable.", esperado="NO_IDENTIFICABLE")
    elif escenario == "cambio_conjunto":
        d = _base(sp.clave, N, seed)
        f = intensidad or 4.0
        bl = N // 8
        c0 = int(d["concurso"].min())
        filas = []
        for k in range(8):
            ini, fin = k * bl, (k + 1) * bl if k < 7 else N
            if k % 2 == 1:
                d = _sesgar(d, sp, np.arange(ini, fin), bola, f, rng)
            filas.append((c0 + ini, c0 + fin - 1, "B" if k % 2 else "A"))
        out["registros"]["conjunto"] = pd.DataFrame(filas, columns=["concurso_desde", "concurso_hasta", "valor"])
        out.update(verdad=f"El conjunto B (bloques alternos) sesga la bola {bola} {f}x; se alterna con A, así que es separable de la época.", esperado="DETECTAR")
    elif escenario == "alteracion_orden":
        import fisica_estadistica as fe
        d = _base(sp.clave, N, seed)
        w = _pesos(sp, bola, intensidad or 3.0)
        R = fe.simular_pl(sp, N, w, seed=seed + 11)
        d[_cols(sp)] = np.sort(R + sp.vmin, axis=1)
        out["orden_real"] = pd.DataFrame({"juego": sp.clave, "concurso": d["concurso"],
                                          "orden_salida": ["-".join(str(int(x) + sp.vmin) for x in r) for r in R]})
        out.update(verdad=f"Orden de extracción Plackett-Luce con la bola {bola} favorecida; el CSV publicado está ORDENADO (orden físico perdido).",
                   esperado="DETECTAR")
    elif escenario == "datos_duplicados":
        d = _base(sp.clave, N, seed)
        d = pd.concat([d, d.iloc[[int(N * 0.0067), int(N * 0.1333), int(N * 0.4667), int(N * 0.4667) + 1, int(N * 0.7333)]]]).sort_values("concurso", kind="stable").reset_index(drop=True)
        out.update(verdad="5 concursos duplicados.", esperado="DETECTAR")
    elif escenario == "datos_faltantes":
        d = _base(sp.clave, N, seed)
        a, b, c = int(N * 0.0133), int(N * 0.2), int(N * 0.6)
        d = d.drop(index=[a, a + 1, b, b + 1, b + 2, c]).reset_index(drop=True)
        out.update(verdad="6 concursos faltantes en 3 huecos.", esperado="DETECTAR")
    elif escenario == "cambio_reglas":
        mc = sp.min_concurso
        nprev = 300
        sub = gs.GameSpec(**{**sp.__dict__, "V": max(sp.n + 1, sp.V - 12)}) if False else None
        d = _base(sp.clave, N, seed)
        d["concurso"] = np.arange(mc - nprev, mc - nprev + N)
        rng2 = np.random.default_rng(seed + 5)
        for i in range(nprev):
            d.loc[i, _cols(sp)] = np.sort(rng2.choice(np.arange(sp.vmin, sp.vmin + sp.V - 12), sp.n, replace=False))
        out.update(verdad=f"Los primeros {nprev} sorteos son de un universo menor (anterior a la regla vigente).", esperado="DETECTAR")
    else:
        raise ValueError(f"escenario desconocido: {escenario}")
    out["draws"] = d
    return out


def _detectar_sesgo(draws, sp, B=200, seed=0, cfg_sd=None):
    import signal_discovery as sd
    cfg = {"B": B, "B_modulos": B, "evt": False, "bayes": False, "ising": False, "tda": False, "wavelet": False,
           "geometria": False, "kernel_cpd": False, "online": False, "conformal": False, "ventaja_oos": False, "estabilidad": False}
    cfg.update(cfg_sd or {})
    r = sd.correr_signal_discovery(draws, sp, cfg=cfg, seed=seed)
    t = r["hallazgos"]
    hits = t[(t["primaria"]) & (t["estado"].isin(["EXPLORATORIA_PENDIENTE", "INESTABLE", "CONFIRMADA_PROSPECTIVA"]))] if len(t) else t
    return bool(len(hits)), r, hits


def evaluar(esc, seed=0, B=200, cfg_sd=None):
    """Ejecuta el escenario y su evaluador; devuelve dict con detectado/cumple/evidencia."""
    import integridad_datos as idt
    import atribucion_sesgo as ab
    g = generar(esc, seed=seed)
    sp, d = gs.spec(g["juego"]), g["draws"]
    ev, detectado, nivel, extra = "", False, "NORMAL", {}
    if esc in ("uniforme", "anomalias_aleatorias", "sesgo_leve_bola", "sesgo_fuerte_bola", "sesgo_posicion", "dependencia_pares", "cambio_regimen"):
        detectado, r, hits = _detectar_sesgo(d, sp, B, seed, cfg_sd)
        ev = ", ".join(f"{a}:{b}" for a, b in zip(hits["modulo"], hits["prueba"])) if len(hits) else "ningún estadístico primario sobrevive a BH"
        n_nom = int(((r["hallazgos"]["primaria"]) & (r["hallazgos"]["p_mc"] < 0.05)).sum()) if len(r["hallazgos"]) else 0
        extra = {"n_primarios_p_crudo<0.05": n_nom}
    elif esc == "cambio_maquina":
        r = ab.atribuir(d, sp, {"B": 299, "min_sorteos_por_nivel": 30}, registros=g["registros"], seed=seed)
        noid = r["resumen"]["no_identificables"]
        detectado = "maquina" in noid
        conf = next((f["confundido_con"] for f in r["factores"] if f["factor"] == "maquina"), [])
        ev = f"máquina NO_IDENTIFICABLE (confundida con {conf})" if detectado else r["resumen"]["texto"]
        extra = {"atribuibles": r["resumen"]["atribuibles"]}
    elif esc == "cambio_conjunto":
        r = ab.atribuir(d, sp, {"B": 299, "min_sorteos_por_nivel": 30}, registros=g["registros"], seed=seed)
        detectado = "conjunto" in r["resumen"]["atribuibles"]
        ev = r["resumen"]["texto"]
    elif esc == "alteracion_orden":
        o = idt.diagnosticar_orden(d, sp)
        import forense_fisico as ff
        r = ff.prueba_orden_real(g["orden_real"], sp, B=60, seed=seed)
        res = r.get("resultado", ())
        lista = res[0] if isinstance(res, tuple) and res else (res if isinstance(res, list) else [])
        pl = [x for x in lista if x.get("prueba") == "plackett_luce_LRT"]
        pv = pl[0]["p_value"] if pl else None
        detectado = (not o["orden_fisico_disponible"]) and r["estado"] == "ANALIZADO" and pv is not None and pv < 0.05
        ev = (("CSV publicado ordenado → orden físico NO disponible; " if not o["orden_fisico_disponible"] else "") +
              (f"Plackett-Luce sobre orden real: p={pv:.3g}" if pv is not None else r["estado"]))
    elif esc in ("datos_duplicados", "datos_faltantes"):
        r = idt.diagnosticar_integridad(d, sp)
        detectado = (not r["ok"]) and (len(r["concursos_duplicados"]) > 0 if esc == "datos_duplicados" else r["n_faltantes"] > 0)
        ev = "; ".join(r["problemas"]) or "sin problemas"
    elif esc == "cambio_reglas":
        try:
            idt.segmentar_por_reglas(d, sp, politica="rechazar")
            detectado, ev = False, "no se detectó mezcla de reglas"
        except idt.ErrorReglas as e:
            detectado, ev = True, f"política 'rechazar' bloqueó la mezcla: {str(e)[:120]}"
    esp = g["esperado"]
    cumple = detectado if esp in ("DETECTAR", "NO_IDENTIFICABLE") else (not detectado)
    return {"escenario": esc, "etiqueta": ETIQUETA[esc], "juego": sp.clave, "N": len(d), "verdad": g["verdad"], "esperado": esp,
            "detectado": bool(detectado), "cumple": bool(cumple), "evidencia": ev, "extra": extra}


def medir(escenarios=None, reps=10, N=1500, B=200, seed=0, progreso=None, cfg_sd=None):
    """Repite cada escenario con semillas distintas y reporta la tasa de detección real (potencia o falso positivo)."""
    escenarios = escenarios or ESCENARIOS
    filas = []
    for i, e in enumerate(escenarios):
        hits = 0
        for r in range(reps):
            x = evaluar(e, seed=seed + 1000 * i + r, B=B, cfg_sd=cfg_sd)
            hits += x["detectado"]
        tasa = hits / reps
        from mc_adaptativo import ic_clopper_pearson
        lo, hi = ic_clopper_pearson(hits, reps)
        esp = generar(e, N=60, seed=0)["esperado"]
        filas.append({"escenario": e, "etiqueta": ETIQUETA[e], "esperado": esp, "reps": reps, "detecciones": hits,
                      "tasa": tasa, "IC95": (round(lo, 3), round(hi, 3)),
                      "tipo_tasa": "falso_positivo" if esp == "NO_DETECTAR" else "potencia"})
        if progreso:
            progreso((i + 1) / len(escenarios), ETIQUETA[e])
    return pd.DataFrame(filas)
