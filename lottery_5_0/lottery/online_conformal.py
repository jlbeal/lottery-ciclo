#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
online_conformal.py - LOTTERY 3.0: auditoría en streaming por sorteo nuevo + predicción conformal.

MonitorOnline: ADWIN y Page-Hinkley (de `river` si está instalado; si no, implementaciones nativas equivalentes) sobre series
estandarizadas por el NULO FÍSICO (suma, rango, nº de pares consecutivos). El umbral de Page-Hinkley se calibra por ARL_0 en
simulaciones nulas (`calibrar_ph`); ADWIN usa δ. Se actualiza sorteo a sorteo sin recalcular el histórico. Una alarma es
"evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos", no prueba de manipulación.

ConformalMarginal: conformal dividido (split) sobre el indicador de cada número; puntaje |y - p̂|; conjunto de predicción
{y∈{0,1}: |y-p̂|≤q̂} con cobertura marginal ≥ 1-α bajo intercambiabilidad (nulo i.i.d.). La cobertura empírica sobre el
bloque de prueba se reporta: si cae por debajo de 1-α - tolerancia, el supuesto de intercambiabilidad no se sostiene.
(`MAPIE` es opcional: esta ruta nativa no lo necesita; `disponible_mapie()` solo informa.)
"""
import importlib
import math

import numpy as np

import games_spec as gs


def disponible_river():
    try:
        importlib.import_module("river")
        return True
    except Exception:
        return False


def disponible_mapie():
    try:
        importlib.import_module("mapie")
        return True
    except Exception:
        return False


class ADWINNativo:
    """ADWIN simplificado (Bifet & Gavaldà 2007) con ventana acotada y corte exacto por Hoeffding-varianza."""

    def __init__(self, delta=0.002, max_ventana=600, min_sub=10):
        self.delta, self.maxw, self.min_sub = delta, max_ventana, min_sub
        self.v = []

    def update(self, x):
        self.v.append(float(x))
        if len(self.v) > self.maxw:
            self.v.pop(0)
        cambio = False
        while len(self.v) >= 2 * self.min_sub:
            a = np.asarray(self.v)
            n = len(a)
            cs = np.cumsum(a)
            s = np.arange(self.min_sub, n - self.min_sub + 1)
            n0, n1 = s, n - s
            m0, m1 = cs[s - 1] / n0, (cs[-1] - cs[s - 1]) / n1
            var = a.var() + 1e-12
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            dd = math.log(2.0 * math.log(n) / self.delta) if n > 2 else 1.0
            eps = np.sqrt(2.0 / m * var * dd) + 2.0 / (3.0 * m) * dd
            hit = np.abs(m0 - m1) > eps
            if hit.any():
                k = int(s[np.argmax(hit)])
                self.v = self.v[k:]                 # descarta la parte antigua
                cambio = True
            else:
                break
        return cambio


class PageHinkleyNativo:
    def __init__(self, delta=0.05, lam=30.0):
        self.delta, self.lam = delta, lam
        self.reset()

    def reset(self):
        self.n, self.mean, self.s_up, self.s_dn, self.m_up, self.m_dn = 0, 0.0, 0.0, 0.0, 0.0, 0.0

    def update(self, x):
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.s_up += x - self.mean - self.delta
        self.s_dn += self.mean - x - self.delta
        self.m_up, self.m_dn = min(self.m_up, self.s_up), min(self.m_dn, self.s_dn)
        if self.s_up - self.m_up > self.lam or self.s_dn - self.m_dn > self.lam:
            self.reset()
            return True
        return False


def _series_sorteo(vals):
    v = np.sort(np.asarray(vals, int), axis=1)
    return np.c_[v.sum(1), v[:, -1] - v[:, 0], (np.diff(v, axis=1) == 1).sum(1)].astype(float)


def calibrar_estandarizacion(sp, seed=0, n=20000, dispositivo="numpy"):
    import nulo_fisico as nf
    sp = gs.spec(sp)
    lot = np.asarray(nf.generar_lotes(sp, 1, n, seed=seed, dispositivo=dispositivo)[0])
    S = _series_sorteo(lot)
    return S.mean(0), S.std(0) + 1e-9


def calibrar_ph(sp, arl0=2000, delta=0.05, L=4000, B=40, seed=0, mu_sd=None):
    """Umbral λ de Page-Hinkley tal que, bajo el nulo, la longitud media entre falsas alarmas ≥ arl0 (aprox. por cuantil)."""
    rng = np.random.default_rng(seed)
    maxs = []
    for _ in range(B):
        x = rng.standard_normal(L)
        m, s_up, s_dn, mu, md, best = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for i, xi in enumerate(x, 1):
            m += (xi - m) / i
            s_up += xi - m - delta
            s_dn += m - xi - delta
            mu, md = min(mu, s_up), min(md, s_dn)
            best = max(best, s_up - mu, s_dn - md)
        maxs.append(best)
    q = 1 - L / arl0 if arl0 > L else 0.5
    return float(np.quantile(maxs, min(max(q, 0.5), 0.995)))


class MonitorOnline:
    """Un detector ADWIN y uno PH por serie. update(vals_del_sorteo) -> lista de alarmas [(serie, detector)]."""
    SERIES = ("suma", "rango", "pares_consecutivos")

    def __init__(self, sp, delta=0.002, ph_delta=0.05, ph_lambda=None, seed=0, usar_river=True):
        self.sp = gs.spec(sp)
        self.mu, self.sd = calibrar_estandarizacion(self.sp, seed)
        lam = ph_lambda if ph_lambda is not None else calibrar_ph(self.sp, delta=ph_delta, seed=seed)
        self.motor = "nativo"
        self.adwin, self.ph = {}, {}
        if usar_river and disponible_river():
            from river import drift
            for s in self.SERIES:
                self.adwin[s] = drift.ADWIN(delta=delta)
                self.ph[s] = drift.PageHinkley(delta=ph_delta, threshold=lam)
            self.motor = "river"
        else:
            for s in self.SERIES:
                self.adwin[s] = ADWINNativo(delta)
                self.ph[s] = PageHinkleyNativo(ph_delta, lam)
        self.lam, self.n, self.alarmas = lam, 0, []

    def update(self, vals):
        self.n += 1
        z = (_series_sorteo(np.asarray(vals).reshape(1, -1))[0] - self.mu) / self.sd
        out = []
        for s, zi in zip(self.SERIES, z):
            if self.motor == "river":
                self.adwin[s].update(zi)
                self.ph[s].update(zi)
                if self.adwin[s].drift_detected:
                    out.append((s, "ADWIN"))
                if self.ph[s].drift_detected:
                    out.append((s, "PageHinkley"))
            else:
                if self.adwin[s].update(zi):
                    out.append((s, "ADWIN"))
                if self.ph[s].update(zi):
                    out.append((s, "PageHinkley"))
        for a in out:
            self.alarmas.append((self.n,) + a)
        return out

    def correr(self, draws):
        vals = gs.valores(draws, self.sp)
        for r in vals:
            self.update(r)
        return self.alarmas


def tasa_falsas_alarmas(sp, N=1500, reps=20, seed=0):
    """Falsas alarmas por 1000 sorteos del monitor en historias del nulo físico (calibración a reportar)."""
    import nulo_fisico as nf
    sp = gs.spec(sp)
    lot = nf.generar_lotes(sp, reps, N, seed=seed + 1)
    tot = 0
    for b in range(reps):
        m = MonitorOnline(sp, seed=seed)
        for r in np.asarray(lot[b]):
            m.update(r)
        tot += len(m.alarmas)
    return tot / (reps * N) * 1000.0


# ---- Conformal -------------------------------------------------------------------------------------------------
class ConformalMarginal:
    def __init__(self, alpha=0.1):
        self.alpha, self.q = alpha, None

    def calibrar(self, P_cal, Y_cal):
        s = np.abs(np.asarray(Y_cal, float) - np.asarray(P_cal, float)).ravel()
        n = len(s)
        k = int(math.ceil((n + 1) * (1 - self.alpha)))
        self.q = float(np.sort(s)[min(k, n) - 1])
        return self

    def conjuntos(self, P):
        P = np.asarray(P, float)
        incl1 = np.abs(1 - P) <= self.q
        incl0 = np.abs(P) <= self.q
        return incl0, incl1

    def cobertura(self, P, Y):
        i0, i1 = self.conjuntos(P)
        Y = np.asarray(Y)
        cubre = np.where(Y > 0.5, i1, i0)
        return float(cubre.mean()), float((i0 & i1).mean())          # (cobertura empírica, fracción de conjuntos {0,1})


def correr_conformal(draws, sp, alpha=0.1, frac_cal=0.3, modelo="uniforme", seed=0):
    """Split-conformal con p̂ del modelo (por defecto, uniforme) sobre el último 60%: calibra en frac_cal, prueba en el resto."""
    sp = gs.spec(sp)
    Y = gs.indicadores(draws, sp)
    N = len(Y)
    a = int(N * 0.4)
    nc = int((N - a) * frac_cal)
    idx_cal, idx_te = np.arange(a, a + nc), np.arange(a + nc, N)
    p0 = np.full(Y.shape[1], sp.p0)
    P = np.tile(p0, (N, 1))
    c = ConformalMarginal(alpha).calibrar(P[idx_cal], Y[idx_cal])
    cob, frac_dos = c.cobertura(P[idx_te], Y[idx_te])
    return {"alpha": alpha, "q": c.q, "cobertura_empirica": cob, "objetivo": 1 - alpha, "fraccion_conjuntos_dobles": frac_dos,
            "n_cal": int(nc), "n_test": int(len(idx_te)), "mapie_disponible": disponible_mapie()}
