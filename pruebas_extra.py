#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pruebas_extra.py - Pruebas y diagnósticos adicionales (rachas, cortes por época, métodos de libros de texto).

  A. Rachas de Wald-Wolfowitz (WW) sobre (i) la serie de cada esfera/posición, (ii) la serie de la suma de cada sorteo
     contra su mediana. H0: sorteos independientes -> p-valor bilateral con corrección de continuidad; BH sobre las esferas.
  B. Cortes por época: (i) rango observado (¿aparecen/desaparecen valores tarde? probabilidad exacta de la ausencia),
     (ii) barrido del mejor punto de corte de la tabla 2 x K de frecuencias (chi2 máximo, p-valor por Monte Carlo del
     supremo, que ya corrige por probar todos los cortes), (iii) sugerencia de recorte.
  C. Métodos de ISLR / Practical Statistics / Applied Predictive Modeling / Predictive Analytics / The Signal and the Noise:
     bootstrap estacionario por bloques (IC de delta_ll), diagrama de confiabilidad + ECE, regla de 1 error estándar,
     filtros de varianza casi nula y correlación (dentro del remuestreo), curva de ganancia/lift por deciles y
     probabilidad de un falso hallazgo por "búsqueda vasta".
Todo es NumPy/SciPy; sin dependencias nuevas.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

import games_spec as gs


# ----------------------------------------------------------------------------------------------
# A. Rachas de Wald-Wolfowitz
# ----------------------------------------------------------------------------------------------
def ww_rachas(x):
    """
    x: vector booleano (o 0/1). Devuelve dict(n1, n2, rachas, esperadas, z, p). p bilateral con continuidad.
    NaN si n1 o n2 < 5 (la aproximación normal no es fiable).
    """
    x = np.asarray(x).astype(bool)
    n1 = int(x.sum())
    n2 = int(len(x) - n1)
    if n1 < 5 or n2 < 5:
        return {"n1": n1, "n2": n2, "rachas": np.nan, "esperadas": np.nan, "z": np.nan, "p": np.nan}
    r = 1 + int((x[1:] != x[:-1]).sum())
    n = n1 + n2
    mu = 2.0 * n1 * n2 / n + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n * n * (n - 1.0))
    d = r - mu
    z = (abs(d) - 0.5) / math.sqrt(var) * np.sign(d) if var > 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z)))
    return {"n1": n1, "n2": n2, "rachas": r, "esperadas": mu, "z": float(z), "p": min(1.0, p)}


def _bh(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    q = np.full(len(p), np.nan)
    if ok.any():
        pp = p[ok]
        m = len(pp)
        o = np.argsort(pp)
        qq = np.empty(m)
        qq[o] = np.minimum.accumulate((pp[o] * m / (np.arange(m) + 1))[::-1])[::-1]
        q[ok] = np.clip(qq, 0, 1)
    return q


def rachas_por_esfera(draws, sp, alpha=0.05):
    """WW sobre el indicador de cada esfera (subset) o de cada (posición, dígito) (posicional) + sobre la suma."""
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    filas = []
    for k in range(Y.shape[1]):
        r = ww_rachas(Y[:, k])
        if sp.tipo == "subset":
            etiqueta = f"esfera {k + sp.vmin}"
        else:
            etiqueta = f"pos {k // sp.V + 1} dígito {k % sp.V + sp.vmin}"
        filas.append({"serie": etiqueta, **r})
    vals = gs.valores(draws, sp)
    suma = vals.sum(1)
    med = np.median(suma)
    filas.append({"serie": "suma del sorteo > mediana", **ww_rachas(suma > med)})
    df = pd.DataFrame(filas)
    df["q_BH"] = _bh(df["p"].to_numpy())
    df["significativo"] = df["q_BH"] < alpha
    return df


# ----------------------------------------------------------------------------------------------
# B. Cortes por época
# ----------------------------------------------------------------------------------------------
def rango_observado(draws, sp, alpha=0.05):
    """
    Para cada valor v posible: índice de primera y de última aparición. Con sorteos justos la probabilidad de que v no
    haya salido en los primeros f sorteos es (1-p0)^f; si es minúscula, el valor 'entró' tarde (cambio de reglas).
    Idem para la última aparición (valor 'retirado'). Bonferroni sobre 2V.
    """
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    N, K = Y.shape
    p0 = sp.p0
    filas = []
    fechas = pd.to_datetime(draws["fecha"]).reset_index(drop=True) if "fecha" in draws else None
    for k in range(K):
        idx = np.flatnonzero(Y[:, k])
        if len(idx) == 0:
            filas.append({"valor": k, "primera": np.nan, "ultima": np.nan, "p_entrada_tardia": 0.0,
                          "p_salida_temprana": 0.0, "apariciones": 0})
            continue
        f, l = int(idx[0]), int(idx[-1])
        pe = float((1 - p0) ** f)                  # P(no verlo en f sorteos)
        ps = float((1 - p0) ** (N - 1 - l))
        filas.append({"valor": k, "primera": f, "ultima": l, "p_entrada_tardia": pe, "p_salida_temprana": ps,
                      "apariciones": int(len(idx)),
                      "fecha_primera": str(fechas[f])[:10] if fechas is not None else None,
                      "fecha_ultima": str(fechas[l])[:10] if fechas is not None else None})
    df = pd.DataFrame(filas)
    if sp.tipo == "subset":
        df["valor"] = df["valor"] + sp.vmin
    else:
        df["posicion"] = df["valor"] // sp.V + 1
        df["valor"] = df["valor"] % sp.V + sp.vmin
    m = 2 * K
    df["p_bonf_entrada"] = np.clip(df["p_entrada_tardia"] * m, 0, 1)
    df["p_bonf_salida"] = np.clip(df["p_salida_temprana"] * m, 0, 1)
    df["cambio_de_rango"] = (df["p_bonf_entrada"] < alpha) | (df["p_bonf_salida"] < alpha)
    return df


def _chi2_corte(cum, N, p_marg=None, trim=0.05):
    """chi2 de la tabla 2xK 'antes/después' para cada corte tau (vectorizado). cum:(N+1,K) acumulados."""
    t0, t1 = max(2, int(trim * N)), int((1 - trim) * N)
    taus = np.arange(t0, t1)
    a = cum[taus]                               # conteos antes (tau, K)
    tot = cum[N][None, :]
    b = tot - a
    na = taus[:, None].astype(float)
    nb = (N - taus)[:, None].astype(float)
    esp_a = na * tot / N
    esp_b = nb * tot / N
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(esp_a > 0, (a - esp_a) ** 2 / esp_a, 0.0) + np.where(esp_b > 0, (b - esp_b) ** 2 / esp_b, 0.0)
    return taus, c.sum(1)


def barrido_corte(Y, B=200, seed=0, trim=0.05, sp=None):
    """
    Máximo del chi2 sobre todos los cortes. p-valor por Monte Carlo del SUPREMO bajo sorteos justos (el barrido sobre
    todos los cortes ya está dentro del estadístico: no hace falta otra corrección). Devuelve (tau*, chi2*, p).
    """
    Y = np.asarray(Y, float)
    N, K = Y.shape
    cum = np.vstack([np.zeros((1, K)), np.cumsum(Y, 0)])
    taus, c = _chi2_corte(cum, N, trim=trim)
    j = int(np.argmax(c))
    obs = float(c[j])
    rng = np.random.default_rng(seed)
    mayores = 0
    for _ in range(int(B)):
        if sp is not None and sp.tipo == "posicional":
            idx = rng.integers(0, sp.V, size=(N, sp.n))
            Ys = np.zeros((N, K))
            for g in range(sp.n):
                Ys[np.arange(N), g * sp.V + idx[:, g]] = 1.0
        elif sp is not None:
            r = rng.random((N, sp.V))
            sel = np.argpartition(r, sp.n - 1, axis=1)[:, :sp.n]
            Ys = np.zeros((N, K))
            np.put_along_axis(Ys, sel, 1.0, axis=1)
        else:
            Ys = (rng.random((N, K)) < Y.mean(0)).astype(float)
        cs = np.vstack([np.zeros((1, K)), np.cumsum(Ys, 0)])
        mayores += int(_chi2_corte(cs, N, trim=trim)[1].max() >= obs)
    return int(taus[j]), obs, float((1 + mayores) / (1 + int(B)))


def cortes_epoca(draws, sp, B=200, seed=0, alpha=0.05, max_cortes=4, trim=0.05):
    """
    Detección binaria segmentada: busca el mejor corte; si es significativo, lo registra y repite dentro de cada tramo
    (hasta `max_cortes`). Devuelve DataFrame con índice, fecha, chi2, p y tamaño de cada tramo.
    """
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    fechas = pd.to_datetime(draws["fecha"]).reset_index(drop=True) if "fecha" in draws else None
    conc = draws["concurso"].to_numpy() if "concurso" in draws else None
    cortes, pendientes = [], [(0, len(Y))]
    filas = []
    while pendientes and len(cortes) < max_cortes:
        a, b = pendientes.pop(0)
        if b - a < 200:
            continue
        tau, chi, p = barrido_corte(Y[a:b], B=B, seed=seed + a, trim=max(trim, 20 / (b - a)), sp=sp)
        filas.append({"tramo_ini": a, "tramo_fin": b, "corte_idx": a + tau, "chi2_max": chi, "p_sup": p,
                      "fecha_corte": str(fechas[a + tau])[:10] if fechas is not None else None,
                      "concurso_corte": int(conc[a + tau]) if conc is not None else None,
                      "significativo": p < alpha})
        if p < alpha:
            cortes.append(a + tau)
            pendientes += [(a, a + tau), (a + tau, b)]
    df = pd.DataFrame(filas)
    return df


def verificar_epocas(draws, sp, B=200, seed=0, alpha=0.05):
    """Orquesta B: rango observado + cortes. `recomendacion` indica desde qué sorteo conviene analizar."""
    sp = gs.spec(sp)
    rng_df = rango_observado(draws, sp, alpha)
    cdf = cortes_epoca(draws, sp, B=B, seed=seed, alpha=alpha)
    sig = cdf[cdf["significativo"]] if len(cdf) else cdf
    rec = None
    if len(sig):
        ult = sig.sort_values("corte_idx").iloc[-1]
        rec = {"desde_idx": int(ult["corte_idx"]), "desde_fecha": ult["fecha_corte"], "desde_concurso": ult["concurso_corte"]}
    return {"rango": rng_df, "cortes": cdf, "cambios_de_rango": int(rng_df["cambio_de_rango"].sum()),
            "cortes_significativos": int(len(sig)), "recomendacion": rec}


# ----------------------------------------------------------------------------------------------
# C. Métodos de los libros
# ----------------------------------------------------------------------------------------------
def bootstrap_bloques(x, B=2000, bloque=None, seed=0, nivel=0.95):
    """
    Bootstrap ESTACIONARIO (Politis-Romano): bloques de longitud geométrica con media `bloque` (def. N^(1/3)).
    Devuelve (media, lo, hi). Respeta la dependencia serial que un bootstrap simple rompería.
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return float(x.mean()) if n else np.nan, np.nan, np.nan
    L = float(bloque or max(2.0, n ** (1 / 3)))
    rng = np.random.default_rng(seed)
    medias = np.empty(int(B))
    ar = np.arange(n)
    for b in range(int(B)):
        corte = rng.random(n) < 1.0 / L
        corte[0] = True
        nuevo = rng.integers(0, n, n)
        ult = np.maximum.accumulate(np.where(corte, ar, 0))
        idx = (nuevo[ult] + ar - ult) % n
        medias[b] = x[idx].mean()
    a = (1 - nivel) / 2
    return float(x.mean()), float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def confiabilidad_ece(P, Y, bins=10):
    """Diagrama de confiabilidad por cuantiles de P (todas las celdas) y ECE. P, Y: (N,K)."""
    p = np.asarray(P, float).ravel()
    y = np.asarray(Y, float).ravel()
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[-1] += 1e-12
    q = np.unique(q)
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    filas = []
    for b in range(len(q) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        pm, ym = float(p[m].mean()), float(y[m].mean())
        se = math.sqrt(max(pm * (1 - pm), 1e-12) / m.sum())
        filas.append({"bin": b, "n": int(m.sum()), "p_media": pm, "freq_obs": ym, "z": (ym - pm) / se})
    df = pd.DataFrame(filas)
    ece = float((df["n"] * (df["p_media"] - df["freq_obs"]).abs()).sum() / df["n"].sum()) if len(df) else np.nan
    return df, ece


def regla_un_error_estandar(scores, complejidad):
    """
    ISLR 'one-standard-error rule': entre los modelos con media dentro de 1 SE del mejor, elige el MÁS SIMPLE.
    scores: dict nombre -> array de delta_ll por sorteo (mayor = mejor). complejidad: dict nombre -> número.
    """
    medias = {k: float(np.mean(v)) for k, v in scores.items()}
    mejor = max(medias, key=medias.get)
    v = np.asarray(scores[mejor], float)
    se = v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 2 else 0.0
    umbral = medias[mejor] - se
    cand = [k for k, m in medias.items() if m >= umbral]
    elegido = min(cand, key=lambda k: complejidad.get(k, 1e9))
    return {"mejor": mejor, "elegido": elegido, "se": float(se), "umbral": float(umbral), "candidatos": cand}


def filtros_nzv_correlacion(X, nombres=None, razon_frec=95 / 5, pct_unicos=10.0, umbral_corr=0.9):
    """
    Applied Predictive Modeling cap. 3: elimina predictores de varianza casi nula y, entre pares con |r|>umbral, el de
    mayor correlación media absoluta. Devuelve (índices conservados, motivos). Hay que llamarlo DENTRO de cada
    remuestreo/ventana de entrenamiento (jamás con todo el historial), o se filtra información del futuro.
    """
    X = np.asarray(X, float)
    n, d = X.shape
    motivos = {}
    mantener = []
    for j in range(d):
        col = X[:, j]
        vals, cnt = np.unique(col, return_counts=True)
        if len(vals) <= 1:
            motivos[j] = "constante"
            continue
        ordc = np.sort(cnt)[::-1]
        razon = ordc[0] / max(ordc[1], 1)
        if (100.0 * len(vals) / n) < pct_unicos and razon > razon_frec:
            motivos[j] = "varianza casi nula"
            continue
        mantener.append(j)
    if len(mantener) > 1:
        C = np.abs(np.corrcoef(X[:, mantener], rowvar=False))
        np.fill_diagonal(C, 0.0)
        vivos = set(range(len(mantener)))
        while True:
            sub = sorted(vivos)
            Cs = C[np.ix_(sub, sub)]
            if Cs.size == 0 or Cs.max() <= umbral_corr:
                break
            i, k = np.unravel_index(np.argmax(Cs), Cs.shape)
            quitar = sub[i] if Cs[i].mean() >= Cs[k].mean() else sub[k]
            vivos.discard(quitar)
            motivos[mantener[quitar]] = f"correlación > {umbral_corr}"
        mantener = [mantener[i] for i in sorted(vivos)]
    return mantener, {(nombres[j] if nombres else j): m for j, m in motivos.items()}


def lift_deciles(P, Y, deciles=10, B=500, seed=0):
    """
    Curva de ganancia/lift (Siegel, Kuhn): ordena las celdas (sorteo x esfera) por la probabilidad predicha y compara
    la tasa observada de cada decil con la tasa base. Con un modelo sin información, lift = 1 en todos los deciles; el IC
    sale de permutar las etiquetas (B permutaciones), con lo que el 'lift' de un modelo ruidoso no se confunde con señal.
    """
    p = np.asarray(P, float).ravel()
    y = np.asarray(Y, float).ravel()
    base = y.mean()
    ordn = np.argsort(-p, kind="stable")
    ys = y[ordn]
    cortes = np.linspace(0, len(ys), deciles + 1).astype(int)
    obs = np.array([ys[cortes[i]:cortes[i + 1]].mean() / base for i in range(deciles)])
    rng = np.random.default_rng(seed)
    sim = np.empty((int(B), deciles))
    for b in range(int(B)):
        yp = rng.permutation(ys)
        sim[b] = [yp[cortes[i]:cortes[i + 1]].mean() / base for i in range(deciles)]
    lo, hi = np.quantile(sim, [0.025, 0.975], axis=0)
    return pd.DataFrame({"decil": np.arange(1, deciles + 1), "lift": obs, "ic_nulo_lo": lo, "ic_nulo_hi": hi,
                         "fuera_ic": (obs < lo) | (obs > hi)})


def busqueda_vasta(n_ensayos, alpha=0.05):
    """Probabilidad de que AL MENOS UNO de `n_ensayos` modelos sin información parezca significativo sin corregir."""
    return float(1.0 - (1.0 - alpha) ** int(n_ensayos))


def diagnostico_modelo(Ptest, Ytest, delta_ll_por_sorteo, n_ensayos, seed=0, B=1000):
    """Paquete para el mejor modelo: IC bootstrap por bloques de delta_ll, ECE, lift y riesgo de 'búsqueda vasta'."""
    m, lo, hi = bootstrap_bloques(delta_ll_por_sorteo, B=B, seed=seed)
    conf, ece = confiabilidad_ece(Ptest, Ytest)
    lift = lift_deciles(Ptest, Ytest, B=min(B, 300), seed=seed)
    return {"delta_ll_medio": m, "ic95_lo": lo, "ic95_hi": hi, "ic_incluye_cero": bool(lo <= 0 <= hi),
            "ece": ece, "confiabilidad": conf, "lift": lift,
            "prob_falso_hallazgo_sin_corregir": busqueda_vasta(n_ensayos),
            "n_ensayos": int(n_ensayos)}


# ----------------------------------------------------------------------------------------------
# Orquestador
# ----------------------------------------------------------------------------------------------
def pruebas_extra(draws, sp, B_cortes=200, seed=0, alpha=0.05, bt=None):
    """Ejecuta A, B y (si hay backtest) C. `bt` = resultado de backtest_modelos (con 'P_test' y 'eval')."""
    sp = gs.spec(sp)
    out = {"rachas": rachas_por_esfera(draws, sp, alpha), "epocas": verificar_epocas(draws, sp, B_cortes, seed, alpha)}
    if bt is not None and bt.get("P_test"):
        Y = gs.indicadores(draws, sp)[bt["start"]:]
        cand = [n for n in bt["P_test"] if n.split("#")[0] != "Uniforme" and n != "Ensamble_LBFGS"]
        if cand:
            ev = bt["eval"].loc[cand, "delta_ll"]
            mejor = ev.idxmax()
            P = bt["P_test"][mejor]
            d = gs.logloss_uniforme(sp) - gs.logloss_binario(P, Y)
            out["diagnostico"] = {"modelo": mejor, **diagnostico_modelo(P, Y, d, bt.get("n_ensayos", len(cand)), seed)}
    return out


def resumen_texto(r, alpha=0.05):
    rc = r["rachas"]
    partes = [f"Rachas WW: {int(rc['significativo'].sum())}/{int(rc['q_BH'].notna().sum())} series con q_BH<{alpha}"]
    e = r["epocas"]
    partes.append(f"Épocas: {e['cambios_de_rango']} valores con cambio de rango, {e['cortes_significativos']} cortes de "
                  f"frecuencia significativos" + (f" (analizar desde {e['recomendacion']['desde_fecha']})"
                                                  if e["recomendacion"] else ""))
    d = r.get("diagnostico")
    if d:
        partes.append(f"Mejor modelo {d['modelo']}: delta_ll {d['delta_ll_medio']:.2e} IC95 [{d['ic95_lo']:.2e}, "
                      f"{d['ic95_hi']:.2e}], ECE {d['ece']:.4f}")
    return " | ".join(partes)
