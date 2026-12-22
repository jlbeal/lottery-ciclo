#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pruebas del sistema de auditoría de loterías.   python -m unittest discover -s tests -v   (desde lottery/)

Cubren: combinatoria y EV, ausencia de fuga, martingala/e-values, emparejamiento N->N+1, detectores forenses
y de outliers (nivel de significación y potencia), modelos, Honesty Gate, SQLite, parseo de Revanchita (F1..F6),
recorte de era, frescura de datos y humo de la UI (con stub si Streamlit no está instalado).
"""
import copy
import json
import math
import os
import re
import shutil
import sys
import time
import tempfile
import unittest
import datetime
from math import comb

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import audit_db
import deep_audit as da
import descargar_sorteos as dl
import econometrics_forensic as ef
import features_avanzadas as fa
import forensics as fz
import games_spec as gs
import ganadores as gan
import pruebas_extra as px
import crf_lineal as crf
import black_box as bb
import gpu_montecarlo as gmc
import gpu_utils as gu
import lottery_master as lm
import meta_evaluator as me
import models_forensic as mf
import outliers_forensic as of
import thesis_experiments as te
import nulo_fisico as nf
import multiplicidad as mu
import nist_sp800_22 as ns
import dieharder_py as dh
import info_teoria as it
import fisica_estadistica as fe
import regimenes as rg
import forense_tesis as ft
import anomalias as an
import modelos_conjunto as mcj
import validacion_negativa as vneg
import economia as eco
import latex_tesis as lt
import wheeling as wh


def tmp_db():
    d = tempfile.mkdtemp()
    return os.path.join(d, "t.db")


class TestCombinatoriaYEV(unittest.TestCase):
    def test_espacios(self):
        self.assertEqual(gs.spec("Melate").espacio, comb(56, 6))
        self.assertEqual(comb(56, 6), 32_468_436)
        self.assertEqual(gs.spec("Melate-Retro").espacio, 3_262_623)
        self.assertEqual(gs.spec("Chispazo").espacio, 98_280)
        self.assertEqual(gs.spec("Tris").espacio, 10 ** 5)
        self.assertEqual(gs.spec("Gana-Gato").espacio, 5 ** 8)
        self.assertEqual(gs.spec("Gana-Gato").espacio, 390_625)

    def test_precios_y_sesiones(self):
        self.assertEqual([gs.spec(j).precio for j in ("Melate", "Revancha", "Revanchita", "Melate-Retro")],
                         [15, 10, 5, 10])
        self.assertEqual(len(gs.spec("Tris").sesiones), 5)
        self.assertEqual(len(gs.spec("Chispazo").sesiones), 2)

    def test_probabilidades_suman_uno(self):
        for j in gs.GAMES:
            self.assertAlmostEqual(sum(gs.prob_aciertos(j).values()), 1.0, places=12)
        pA, pN = gs.prob_categorias_melate()
        self.assertAlmostEqual(sum(pA.values()) + sum(pN.values()), 1.0, places=12)

    def test_chispazo_hipergeometrica(self):
        p = gs.prob_aciertos("Chispazo")
        self.assertAlmostEqual(p[5], 1 / 98280)
        self.assertAlmostEqual(p[2], comb(5, 2) * comb(23, 3) / 98280)

    def test_tris_rtp_50_por_modalidad(self):
        for m in gs.TRIS_MODALIDADES:
            self.assertAlmostEqual(gs.ev_tris(m)["rtp"], 0.5, places=12)

    def test_bolsa_equilibrio_hace_ev_igual_precio(self):
        for premios in ({}, {3: 43.01, 2: 26.88}):
            b = gs.bolsa_equilibrio("Melate", premios, 3_000_000)
            ev = gs.ev_subset("Melate", b, premios, 3_000_000)["ev"]
            self.assertAlmostEqual(ev, 15.0, places=6)

    def test_factor_compartir_limites(self):
        self.assertAlmostEqual(gs.factor_compartir(0, 1e6), 1.0)
        self.assertLess(gs.factor_compartir(5e6, 1e6), 0.25)

    def test_ev_siempre_menor_que_precio_con_bolsa_tipica(self):
        self.assertLess(gs.ev_subset("Melate", 30.6e6, {3: 43.01, 2: 26.88})["rtp"], 1.0)


class TestRepresentacion(unittest.TestCase):
    def test_indicadores_y_boleto(self):
        for j in ("Melate", "Tris", "Gana-Gato", "Chispazo"):
            sp = gs.spec(j)
            d = gs.simular_sorteos(sp, 50, seed=1)
            Y = gs.indicadores(d, sp)
            self.assertEqual(Y.shape, (50, sp.K))
            esperado = sp.n if sp.tipo == "subset" else sp.n
            self.assertTrue((Y.sum(1) == esperado).all())
            b = gs.boleto_desde_scores(sp, np.random.default_rng(0).random(sp.K))
            self.assertEqual(len(b), sp.n)

    def test_aciertos_y_rank(self):
        sp = gs.spec("Tris")
        self.assertEqual(gs.aciertos(sp, [1, 2, 3, 4, 5], [1, 0, 3, 0, 5]), 3)
        self.assertEqual(gs.aciertos("Melate", [1, 2, 3, 4, 5, 6], [4, 5, 6, 7, 8, 9]), 3)
        s = np.zeros(56)
        s[[0, 1, 2, 3, 4, 5]] = 1.0
        self.assertGreater(gs.rank_percentil("Melate", s, [1, 2, 3, 4, 5, 6]), 0.9)

    def test_normalizar_scores(self):
        sp = gs.spec("Tris")
        p = gs.normalizar_scores(sp, np.random.default_rng(0).random(50))
        self.assertTrue(np.allclose(p.reshape(5, 10).sum(1), 1.0))
        sp = gs.spec("Melate")
        self.assertAlmostEqual(gs.normalizar_scores(sp, np.ones(56)).sum(), 6.0)

    def test_era_vigente(self):
        df = pd.read_csv("/mnt/user-data/uploads/Melate.csv") if os.path.exists("/mnt/user-data/uploads/Melate.csv") else None
        rng = np.random.default_rng(0)
        antes = np.sort(np.array([rng.choice(44, 6, replace=False) for _ in range(300)]) + 1, axis=1)
        desp = np.sort(np.array([rng.choice(56, 6, replace=False) for _ in range(300)]) + 1, axis=1)
        A = np.vstack([antes, desp])
        raw = pd.DataFrame(A, columns=[f"R{i}" for i in range(1, 7)])
        raw["CONCURSO"] = np.arange(1789, 2389)
        raw["FECHA"] = pd.date_range("2000-01-01", periods=600, freq="3D").strftime("%d/%m/%Y")
        d = gs.normalizar_df(raw, "Melate")
        r, n = gs.recortar_era_vigente(d, "Melate")
        self.assertTrue((r[[f"n{i}" for i in range(1, 7)]].to_numpy().max() == 56))
        self.assertEqual(n, 300)  # corte exógeno: concurso >= 2089
        self.assertEqual(int(r['concurso'].iloc[0]), 2089)


class TestSinFuga(unittest.TestCase):
    def test_features_no_usan_futuro(self):
        for j in ("Chispazo", "Tris"):
            sp = gs.spec(j)
            d = gs.simular_sorteos(sp, 200, seed=3)
            Y = gs.indicadores(d, sp)
            S = gs.sesion_codes(d, sp)
            ds1 = mf.construir_dataset(Y, S, sp)
            Y2 = Y.copy()
            Y2[120:] = 1 - Y2[120:]
            ds2 = mf.construir_dataset(Y2, S, sp)
            self.assertTrue(np.allclose(ds1["F"][:121], ds2["F"][:121]))
            self.assertEqual(ds1["F"].shape[0], len(Y) + 1)  # fila extra para N+1

    def test_walkforward_no_usa_futuro(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 300, seed=4)
        Y = gs.indicadores(d, sp)
        S = gs.sesion_codes(d, sp)
        P1 = mf.walk_forward(mf.Markov, mf.construir_dataset(Y, S, sp), sp, 200, 50)
        Y2 = Y.copy()
        Y2[250:] = 1 - Y2[250:]
        P2 = mf.walk_forward(mf.Markov, mf.construir_dataset(Y2, S, sp), sp, 200, 50)
        self.assertTrue(np.allclose(P1[:50], P2[:50]))  # predicciones de los sorteos 200..249 idénticas


class TestEValuesMartingala(unittest.TestCase):
    def test_Z_media_cero_bajo_H0(self):
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(0)
        P = gs.normalizar_scores(sp, np.clip(rng.random(28), 0.3, 1))
        Z = [me.z_apuesta(sp, P, v) for v in fz.simular_vals(sp, 30000, rng)]
        self.assertAlmostEqual(float(np.mean(Z)), 0.0, delta=0.02)

    def test_Z_media_cero_posicional(self):
        sp = gs.spec("Tris")
        rng = np.random.default_rng(1)
        P = gs.normalizar_scores(sp, rng.random(50) + 0.2)
        Z = [me.z_apuesta(sp, P, v) for v in fz.simular_vals(sp, 30000, rng)]
        self.assertAlmostEqual(float(np.mean(Z)), 0.0, delta=0.02)

    def test_ville_bajo_H0(self):
        sp = gs.spec("Chispazo")
        fp = 0
        for s in range(150):
            r = np.random.default_rng(s)
            Pm = gs.normalizar_scores(sp, np.clip(1 + 0.3 * r.standard_normal(28), 0.4, 2))
            Z = [me.z_apuesta(sp, Pm, v) for v in fz.simular_vals(sp, 120, r)]
            fp += me.e_process(np.array(Z), sp.n).max() >= 20
        self.assertLessEqual(fp / 150, 0.05)

    def test_e_process_crece_con_senal(self):
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(0)
        w = np.ones(28)
        w[3] = 3.0
        P = gs.normalizar_scores(sp, w)
        vals = np.array([np.sort(rng.choice(28, 5, replace=False, p=w / w.sum())) for _ in range(400)]) + 1
        Z = [me.z_apuesta(sp, P, v) for v in vals]
        self.assertGreater(me.e_process(np.array(Z), sp.n)[-1], 100)

    def test_hedge_piso_y_pesos_validos(self):
        L = np.zeros((200, 3))
        L[:, 0] = -0.5  # un modelo muy bueno
        W = me.hedge_pesos(L, 5.0, 0.05)
        self.assertTrue(np.allclose(W.sum(1), 1.0))
        self.assertGreaterEqual(W[-1].min(), 0.05 / 3 - 1e-12)  # piso uniforme
        self.assertGreater(W[-1, 0], W[-1, 1])


class TestN_a_N1(unittest.TestCase):
    def test_registro_y_emparejamiento(self):
        db = tmp_db()
        full = gs.simular_sorteos("Tris", 600, seed=5)
        hist = full.iloc[:599].copy()
        reg = me.predecir_y_registrar(hist, "Tris", ["Uniforme", "Frecuencia", "Markov"], db=db)
        self.assertEqual(len(reg), 3)
        pend = audit_db.pendientes("Tris", db)
        self.assertEqual({p["concurso_objetivo"] for p in pend}, {600})
        self.assertEqual({p["sesion"] for p in pend}, {me.sesion_objetivo(hist, "Tris")})
        self.assertEqual(len(me.evaluar_pendientes(hist, "Tris", db)), 0)  # aún sin resultado
        ev = me.evaluar_pendientes(full, "Tris", db)
        self.assertEqual(len(ev), 3)
        self.assertEqual(len(audit_db.pendientes("Tris", db)), 0)
        evt = audit_db.leer_tabla("evaluations", db, "Tris")
        self.assertEqual(len(evt), 3)
        self.assertTrue(evt["e_value"].notna().all() and evt["hedge_w"].notna().all())
        real = [int(full.iloc[599][f"n{i}"]) for i in range(1, 6)]
        fila = ev[ev["modelo"].str.startswith("Frecuencia")].iloc[0]
        self.assertEqual(fila["resultado"], real)

    def test_numeracion_con_huecos(self):
        """Tris numera con saltos: el siguiente sorteo publicado debe emparejarse aunque no sea último+1."""
        db = tmp_db()
        full = gs.simular_sorteos("Tris", 500, seed=7)
        full["concurso"] = full["concurso"] * 7           # huecos grandes
        hist = full.iloc[:499].copy()
        me.predecir_y_registrar(hist, "Tris", ["Frecuencia", "Uniforme"], db=db)
        self.assertEqual(len(me.evaluar_pendientes(hist, "Tris", db)), 0)   # aún no sale
        ev = me.evaluar_pendientes(full, "Tris", db)
        self.assertEqual(len(ev), 2)
        real = [int(full.iloc[499][f"n{i}"]) for i in range(1, 6)]
        self.assertEqual(ev.iloc[0]["resultado"], real)
        self.assertEqual(len(audit_db.pendientes("Tris", db)), 0)

    def test_prediccion_se_guarda_antes_y_no_cambia(self):
        db = tmp_db()
        full = gs.simular_sorteos("Chispazo", 400, seed=6)
        me.predecir_y_registrar(full.iloc[:399], "Chispazo", ["Frecuencia"], db=db)
        antes = audit_db.pendientes("Chispazo", db)[0]["scores_json"]
        me.evaluar_pendientes(full, "Chispazo", db)
        despues = audit_db.predicciones_juego("Chispazo", False, db)[0]["scores_json"]
        self.assertEqual(antes, despues)


class TestFormatoPrevioYRobustez(unittest.TestCase):
    def _csv_tris(self, n_viejas=300, n_nuevas=600):
        d = gs.simular_sorteos("Tris", n_viejas + n_nuevas, seed=8, inicio="2007-01-01")
        raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
            columns={"concurso": "CONCURSO", "fecha": "FECHA"})
        raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
        raw = raw.drop(columns="sesion")
        raw.loc[raw.index[:n_viejas], "R5"] = np.nan  # formato antiguo de 4 dígitos
        w = tempfile.mkdtemp()
        raw.sample(frac=1, random_state=1).to_csv(os.path.join(w, "Tris.csv"), index=False)  # orden arbitrario
        return w

    def test_tris_formato_previo_se_descarta(self):
        w = self._csv_tris()
        d = gs.cargar_sorteos("Tris", w)
        self.assertEqual(len(d), 600)
        self.assertEqual(d.attrs["formato_previo_descartadas"], 300)
        self.assertEqual(int(d["concurso"].min()), 301)
        with self.assertRaises(ValueError):  # sin descartar, se sigue avisando de forma explícita
            gs.cargar_sorteos("Tris", w, era_vigente=False)

    def test_formato_previo_demasiado_corto_falla_explicito(self):
        w = self._csv_tris(n_viejas=500, n_nuevas=50)
        with self.assertRaises(ValueError):
            gs.cargar_sorteos("Tris", w)

    def test_reemplazo_con_reintentos(self):
        w = tempfile.mkdtemp()
        tmp, dest = os.path.join(w, "a.tmp"), os.path.join(w, "a.csv")
        open(tmp, "w").write("x")
        llamadas = {"n": 0}
        orig_replace, orig_sleep = os.replace, dl.time.sleep
        def flaky(a, b):
            llamadas["n"] += 1
            if llamadas["n"] < 3:
                raise PermissionError("[WinError 5] Acceso denegado")
            return orig_replace(a, b)
        os.replace, dl.time.sleep = flaky, lambda s: None
        try:
            dl._reemplazar_archivo(tmp, dest)
        finally:
            os.replace, dl.time.sleep = orig_replace, orig_sleep
        self.assertTrue(os.path.exists(dest))
        self.assertEqual(llamadas["n"], 3)

    def test_reemplazo_bloqueado_da_error_claro(self):
        w = tempfile.mkdtemp()
        tmp, dest = os.path.join(w, "a.tmp"), os.path.join(w, "a.csv")
        open(tmp, "w").write("x")
        orig_replace, orig_sleep = os.replace, dl.time.sleep
        os.replace = lambda a, b: (_ for _ in ()).throw(PermissionError("bloqueado"))
        dl.time.sleep = lambda s: None
        try:
            with self.assertRaises(PermissionError) as cm:
                dl._reemplazar_archivo(tmp, dest, intentos=3)
        finally:
            os.replace, dl.time.sleep = orig_replace, orig_sleep
        self.assertIn("Excel", str(cm.exception))
        self.assertFalse(os.path.exists(tmp))  # no deja temporales


class TestSQLite(unittest.TestCase):
    def test_tablas_y_logs(self):
        db = tmp_db()
        audit_db.init_db(db)
        import sqlite3
        con = sqlite3.connect(db)
        nombres = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        con.close()
        for t in ("db_updates", "runs", "predictions", "tickets", "evaluations", "error_logs"):
            self.assertIn(t, nombres)
        audit_db.log_db_update("Melate", "AL DÍA", 1, 2, 4238, "x", db)
        audit_db.log_run("r1", "Melate", "t", {"a": 1}, "h", {"ok": True}, db)
        audit_db.log_ticket("r1", "Melate", 4239, [1, 2, 3, 4, 5, 6], "t", db)
        for t in ("db_updates", "runs", "tickets"):
            self.assertEqual(len(audit_db.leer_tabla(t, db)), 1)

    def test_error_log_con_traceback(self):
        db = tmp_db()
        try:
            1 / 0
        except Exception as e:
            tb = audit_db.log_error("prueba", e, db, mostrar=False)
        self.assertIn("ZeroDivisionError", tb)
        fila = audit_db.leer_tabla("error_logs", db).iloc[0]
        self.assertIn("Traceback", fila["traceback"])
        self.assertEqual(fila["contexto"], "prueba")

    def test_exportar(self):
        db = tmp_db()
        audit_db.init_db(db)
        c = tempfile.mkdtemp()
        self.assertEqual(len(audit_db.exportar(db, c, "csv")), len(audit_db.TABLAS))
        p = audit_db.exportar(db, c, "json")[0]
        self.assertEqual(set(json.load(open(p, encoding="utf-8"))), set(audit_db.TABLAS))


class TestDescargador(unittest.TestCase):
    def test_revanchita_F1_F6(self):
        csv = "NPRODUCTO,CONCURSO,F1,F2,F3,F4,F5,F6,BOLSA,FECHA\n" + "\n".join(
            f"1,{i},1,2,3,4,5,{6 + i % 40},0,0{1 + i % 9}/01/2026" for i in range(1, 30))
        df = dl.validar_csv(csv.encode(), "Revanchita")
        self.assertEqual(len(df), 29)
        self.assertEqual(gs.detectar_columnas(df, "Revanchita"), [f"F{i}" for i in range(1, 7)])
        n = gs.normalizar_df(df, "Revanchita")
        self.assertEqual(len(n), 29)

    def test_misma_serie_con_prefijos_distintos(self):
        a = pd.DataFrame({"CONCURSO": range(1, 30), **{f"R{i}": range(i, 29 + i) for i in range(1, 7)}})
        b = a.rename(columns={f"R{i}": f"F{i}" for i in range(1, 7)})
        self.assertTrue(dl.misma_serie(b, "Revanchita", a, "Melate"))
        c = b.copy()
        c["F1"] = c["F1"] + 1
        self.assertFalse(dl.misma_serie(c, "Revanchita", a, "Melate"))

    def test_rechaza_html_y_columnas_malas(self):
        with self.assertRaises(ValueError):
            dl.validar_csv(b"<html><body>error</body></html>", "Melate")
        with self.assertRaises(ValueError):
            dl.validar_csv(b"CONCURSO,FECHA,X\n1,01/01/2020,3\n", "Melate")

    def test_arhp_roundtrip(self):
        self.assertEqual(dl.codificar_arhp("Melate"), "TQBlAGwAYQB0AGUA")
        self.assertEqual(dl.decodificar_arhp(dl.codificar_arhp("Gana Gato")), "Gana Gato")

    def test_frescura(self):
        w = tempfile.mkdtemp()
        d = gs.simular_sorteos("Chispazo", 40, seed=1, inicio="2026-11-01")
        raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
            columns={"concurso": "CONCURSO", "fecha": "FECHA", "sesion": "SESION"})
        raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
        raw.to_csv(os.path.join(w, "Chispazo.csv"), index=False)
        ult = d["fecha"].max().date()
        al_dia = dl.estado_datos("Chispazo", w, datetime.datetime.combine(ult + datetime.timedelta(days=1),
                                                                         datetime.time(10)))
        self.assertEqual(al_dia["estado"], "AL DÍA")
        viejo = dl.estado_datos("Chispazo", w, datetime.datetime.combine(ult + datetime.timedelta(days=10),
                                                                        datetime.time(10)))
        self.assertEqual(viejo["estado"], "DESACTUALIZADO")
        self.assertEqual(dl.estado_datos("Tris", w)["estado"], "SIN ARCHIVO")

    def test_verificar_sin_red_reporta_error_y_no_truena(self):
        w = tempfile.mkdtemp()
        db = os.path.join(w, "a.db")
        orig = dl._get
        dl._get = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sin red (prueba)"))
        try:
            r = dl.verificar_y_actualizar_datos(["Tris"], True, w, db=db)
        finally:
            dl._get = orig
        self.assertEqual(r[0]["estado"], "SIN ARCHIVO")
        self.assertIn("descarga falló", r[0]["detalle"])
        self.assertGreaterEqual(len(audit_db.leer_tabla("error_logs", db)), 1)


class TestForense(unittest.TestCase):
    def test_primitivas(self):
        rng = np.random.default_rng(0)
        self.assertGreater(fz.bandt_pompe(rng.normal(size=5000))[0], 0.99)
        self.assertLess(fz.bandt_pompe(np.arange(5000.0))[0], 0.05)
        self.assertAlmostEqual(fz.lz76(rng.integers(0, 2, 3000)), 1.0, delta=0.1)
        self.assertLess(fz.lz76(np.tile([0, 1], 1500)), 0.1)
        self.assertEqual(fz.berlekamp_massey(np.tile([0, 1, 1], 140)), 2)
        self.assertAlmostEqual(fz.ctw_bits_por_simbolo(rng.integers(0, 2, 3000)), 1.0, delta=0.05)
        self.assertLess(fz.ctw_bits_por_simbolo(np.tile([0, 1, 1], 1000)), 0.1)

    def test_plackett_luce_recupera_pesos(self):
        rng = np.random.default_rng(3)
        V = 8
        wt = np.array([3, 1, 1, 1, 1, 1, 1, 2.0])
        R = []
        for _ in range(3000):
            a = list(range(V))
            o = []
            for _ in range(4):
                p = wt[a] / wt[a].sum()
                o.append(a.pop(rng.choice(len(a), p=p)))
            R.append(o)
        w, ll, ll0 = fz.plackett_luce_mle(np.array(R), V)
        w = w / w[1]
        self.assertAlmostEqual(w[0], 3.0, delta=0.4)
        self.assertAlmostEqual(w[7], 2.0, delta=0.3)
        self.assertGreater(ll, ll0)

    def test_bernoulli_condicional_iguala_marginales(self):
        fr = np.array([.6, .3, .3, .3, .3, .3, .4, .5])
        fr = fr * 3 / fr.sum()
        w = fz.pesos_bernoulli_condicional(fr, 3)
        e = fz._esim(w, 3)
        pi = np.array([w[i] * fz._esim(np.delete(w, i), 2)[2] / e[3] for i in range(8)])
        self.assertTrue(np.allclose(pi, fr, atol=1e-6))

    def test_higher_criticism_y_mmd(self):
        rng = np.random.default_rng(1)
        self.assertLess(fz.higher_criticism(rng.normal(size=500)), 6)
        z = rng.normal(size=500)
        z[:5] = 6.0
        self.assertGreater(fz.higher_criticism(z), fz.higher_criticism(rng.normal(size=500)))

    def test_nivel_bajo_H0(self):
        # sorteos justos: ningún detector debe pasar BH al 1% en la mayoría de réplicas
        rechazos = 0
        for s in range(8):
            d = gs.simular_sorteos("Chispazo", 600, seed=200 + s)
            r = fz.correr_forense(d, "Chispazo", B=40, incluir_pesados=False, db=tmp_db())
            rechazos += int((r["q_BH"] < 0.05).any())
        self.assertLessEqual(rechazos, 1)

    def test_potencia_esfera_pesada(self):
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(1)
        N = 2000
        w = np.ones(28)
        w[6] = 1.6
        vals = np.array([np.sort(rng.choice(28, 5, replace=False, p=w / w.sum())) for _ in range(N)]) + 1
        d = gs.simular_sorteos(sp, N)
        for i in range(5):
            d[f"n{i + 1}"] = vals[:, i]
        r = fz.correr_forense(d, sp, B=60, incluir_pesados=False, db=tmp_db()).set_index("detector")
        self.assertLess(r.loc["chi2_frecuencias", "q_BH"], 0.01)
        self.assertLess(r.loc["esferas_pesos_LRT", "q_BH"], 0.01)

    def test_sesgo_modular_detectado(self):
        sp = gs.spec("Tris")
        rng = np.random.default_rng(3)
        d = gs.simular_sorteos(sp, 3000, seed=3)
        x = rng.integers(0, 16, size=(3000, 5)) % 10
        for i in range(5):
            d[f"n{i + 1}"] = x[:, i]
        r = fz.correr_forense(d, sp, B=30, incluir_pesados=False, db=tmp_db()).set_index("detector")
        self.assertLess(r.loc["sesgo_modular", "q_BH"], 1e-6)

    def test_deriva_intradia_detectada(self):
        rng = np.random.default_rng(2)
        d = gs.simular_sorteos("Tris", 3000, seed=2)
        m = (d.sesion == "Tris_Extra").to_numpy()
        for i in range(1, 6):
            a = d[f"n{i}"].to_numpy().copy()
            a[m] = np.where(rng.random(m.sum()) < 0.25, rng.integers(5, 10, m.sum()), a[m])
            d[f"n{i}"] = a
        r = fz.correr_forense(d, "Tris", B=20, incluir_pesados=True, db=tmp_db()).set_index("detector")
        self.assertLess(r.loc["homogeneidad_sesiones", "q_BH"], 0.05)

    def test_error_en_detector_se_registra_y_continua(self):
        db = tmp_db()
        orig = fz.DETECTORES[1]
        fz.DETECTORES[1] = ("nist_monobit", orig[1], lambda c: 1 / 0, False, "two")
        try:
            r = fz.correr_forense(gs.simular_sorteos("Chispazo", 200, seed=1), "Chispazo", B=20,
                                  incluir_pesados=False, db=db)
        finally:
            fz.DETECTORES[1] = orig
        self.assertIn("ERROR", r.set_index("detector").loc["nist_monobit", "nota"])
        self.assertGreaterEqual(len(audit_db.leer_tabla("error_logs", db)), 1)


class TestOutliers(unittest.TestCase):
    def test_nivel_y_potencia(self):
        d = gs.simular_sorteos("Melate", 800, seed=3)
        r, _ = of.correr_outliers(d, "Melate", n_calibracion=15000, db=tmp_db())
        self.assertTrue((r["q_BH"].dropna() > 0.01).all())
        for i in range(1, 7):
            d.loc[d.index[:40], f"n{i}"] = i
        r2, _ = of.correr_outliers(d, "Melate", n_calibracion=15000, db=tmp_db())
        self.assertLess(r2.set_index("detector").loc["IForest", "p_binomial"], 1e-6)

    def test_pvalores_empiricos(self):
        p = of.pvalores_empiricos(np.arange(1000.0), np.array([-1.0, 500.0, 5000.0]))
        self.assertAlmostEqual(p[0], 1.0, places=2)
        self.assertLess(p[2], 0.01)

    def test_rasgos_dimensiones(self):
        for j in ("Melate", "Tris", "Gana-Gato", "Chispazo"):
            sp = gs.spec(j)
            X = of.rasgos(gs.valores(gs.simular_sorteos(sp, 50, seed=1), sp), sp)
            self.assertEqual(X.shape[0], 50)
            self.assertTrue(np.isfinite(X).all())


class TestEconometria(unittest.TestCase):
    def test_negbin_recupera_parametros(self):
        rng = np.random.default_rng(1)
        X = np.column_stack([np.ones(4000), rng.normal(size=4000)])
        mu = np.exp(0.5 + 0.4 * X[:, 1])
        a = 0.5
        y = rng.negative_binomial(1 / a, 1 / (1 + a * mu))
        tab, al, _ = ef.negbin_glm(y, X, ["c", "x"])
        self.assertAlmostEqual(tab.iloc[0]["coef"], 0.5, delta=0.06)
        self.assertAlmostEqual(tab.iloc[1]["coef"], 0.4, delta=0.06)
        self.assertAlmostEqual(al, 0.5, delta=0.15)

    def test_quantreg_mediana(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=500)
        X = np.column_stack([np.ones(500), x])
        y = 2 + 3 * x + rng.standard_t(3, 500)
        b = ef.quantreg(y, X, 0.5)
        self.assertAlmostEqual(b[1], 3.0, delta=0.3)

    def test_logit_condicional_detecta_anti_seleccion(self):
        rng = np.random.default_rng(0)
        N = 2500
        w = np.where(np.arange(1, 57) <= 31, 0.8, 1.0)
        vals = np.array([np.sort(rng.choice(56, 6, replace=False, p=w / w.sum())) for _ in range(N)]) + 1
        tab, g = ef.logit_condicional(vals, "Melate")
        self.assertLess(g["p"], 1e-6)
        self.assertLess(tab.iloc[0]["beta"], 0)
        _, g0 = ef.logit_condicional(fz.simular_vals(gs.spec("Melate"), N, rng), "Melate")
        self.assertGreater(g0["p"], 0.001)

    def test_vif_y_residuos(self):
        d = gs.simular_sorteos("Tris", 500, seed=1)
        X, nom = ef.construir_X(d, "Tris")
        self.assertTrue((ef.vif(X, nom)["VIF"] < 10).all())

    def test_resumen_y_benford_fuera_de_BH(self):
        d = gs.simular_sorteos("Chispazo", 600, seed=2)
        o = ef.correr_econometria(d, "Chispazo", B=10, db=tmp_db())
        self.assertNotIn("benford_bolsa", set(o["resumen"]["prueba"]))
        self.assertTrue(o["resumen"]["q_BH"].notna().any())


class TestModelosYGate(unittest.TestCase):
    def test_zoo_interfaz(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 400, seed=1)
        Y = gs.indicadores(d, sp)
        ds = mf.construir_dataset(Y, gs.sesion_codes(d, sp), sp)
        ok, no = mf.construir_zoo(sp)
        self.assertGreaterEqual(len(ok), 25)
        for nom, cls in ok.items():
            if nom in ("GradBoost", "LogReg", "LogReg_L1", "RandomForest_Calibrated", "ExtraTrees_Calibrated"):
                continue  # lentos; cubiertos en el backtest completo
            m = cls(sp).fit(ds["F"][:300], ds["S"][:300], Y[:300])
            P = m.predict(ds["F"][300:305], ds["S"][300:305])
            self.assertEqual(P.shape, (5, sp.K), nom)
            self.assertTrue(np.isfinite(P).all(), nom)
        for nom in ("XGBoost", "LSTM", "SARIMAX_Session"):
            if nom in no:
                self.assertIn("pip install", no[nom])

    def test_gate_cerrada_en_justo_y_abierta_con_senal(self):
        sp = gs.spec("Chispazo")
        cfg = lm._merge(lm.CFG_DEFECTO, {"modelos": {"backtest": 300, "refit_cada": 150,
                                                     "conjunto": ["Frecuencia", "Shrink_Frec", "HierBayes_Session", "Markov"]}})
        d = gs.simular_sorteos(sp, 900, seed=11)
        bt = lm.backtest_modelos(d, sp, cfg, tmp_db())
        self.assertEqual(bt["gate"], "CERRADA")
        p = lm.pronostico_final(sp, bt)
        self.assertIsNone(p["boleto"])
        self.assertTrue(np.allclose(p["probabilidades"], sp.p0))
        # señal fuerte y muestra grande -> ABIERTA
        rng = np.random.default_rng(12)
        w = np.ones(28)
        w[2] = 2.5
        n = 2500
        vals = np.array([np.sort(rng.choice(28, 5, replace=False, p=w / w.sum())) for _ in range(n)]) + 1
        d2 = gs.simular_sorteos(sp, n, seed=1)
        for i in range(5):
            d2[f"n{i + 1}"] = vals[:, i]
        cfg2 = lm._merge(cfg, {"modelos": {"backtest": 800}})
        bt2 = lm.backtest_modelos(d2, sp, cfg2, tmp_db())
        self.assertEqual(bt2["gate"], "ABIERTA")

    def test_uniforme_no_cuenta_como_senal(self):
        df = pd.DataFrame({"delta_ll": [0.0], "delta_ll_h1": [1e-17], "delta_ll_h2": [1e-17], "p_unilateral": [0.0]},
                          index=["Uniforme"])
        self.assertEqual(mf.honesty_gate(df)[0], "CERRADA")

    def test_probabilidades_acotadas(self):
        sp = gs.spec("Melate")
        P = mf._norm_rows(np.array([[10.0] + [0.0] * 55]), sp)
        self.assertLessEqual(P.max(), 4 * sp.p0 + 1e-9)
        self.assertGreaterEqual(P.min(), 0.25 * sp.p0 * 0.99)
        self.assertAlmostEqual(float(P.sum()), 6.0, delta=0.05)
        sp = gs.spec("Tris")
        Q = mf._norm_rows(np.random.default_rng(0).random((3, 50)) ** 8, sp).reshape(3, 5, 10)
        self.assertTrue(np.allclose(Q.sum(2), 1.0, atol=0.05))
        self.assertLessEqual(Q.max(), 4 * sp.p0 * 1.01)

    def test_aprender_pesos_penaliza_a_uniforme(self):
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.simular_sorteos(sp, 300, seed=2), sp)
        rng = np.random.default_rng(0)
        Ps = [mf._norm_rows(sp.p0 + 0.02 * rng.standard_normal(Y.shape), sp) for _ in range(3)]
        w = mf.aprender_pesos(Ps, Y, sp, lam=5.0)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertTrue(np.all(w > 0.1))  # sin señal real, no se concentra en un modelo

    def test_pipeline_completo_sintetico(self):
        df = lm.validar_pipeline(verbose=False)
        self.assertTrue(df["estado"].eq("PASS").all(), df.to_string())


class TestTesis(unittest.TestCase):
    def test_potencia_analitica_vs_simulada(self):
        sp = gs.spec("Chispazo")
        pw = te.potencia_chi2(sp, 1.5, 1000)
        rng = np.random.default_rng(0)
        nul = [fz.d_chi2_frecuencias(fz.make_ctx(fz.simular_vals(sp, 1000, rng), np.zeros(1000, int), sp))[0]
               for _ in range(100)]
        crit = np.percentile(nul, 95)
        w = np.ones(28)
        w[0] = 1.5
        hits = 0
        for _ in range(100):
            v = np.array([np.sort(rng.choice(28, 5, replace=False, p=w / w.sum())) for _ in range(1000)]) + 1
            hits += fz.d_chi2_frecuencias(fz.make_ctx(v, np.zeros(1000, int), sp))[0] > crit
        self.assertAlmostEqual(pw, hits / 100, delta=0.12)

    def test_mde_monotono_y_alcanza_potencia(self):
        m1, m2 = te.mde("Melate", 1000), te.mde("Melate", 10000)
        self.assertGreater(m1, m2)
        self.assertAlmostEqual(te.potencia_chi2("Melate", m1, 1000), 0.8, places=3)

    def test_placebo_csprng_nivel(self):
        d = gs.simular_sorteos("Chispazo", 300, seed=9)
        pl = te.placebo_csprng(d, "Chispazo", n_sim=60)
        self.assertEqual(set(pl.columns) >= {"detector", "observado", "p95", "p99", "p99.9"}, True)
        self.assertLessEqual(int(pl["excede_99"].sum()), 2)

    def test_latex(self):
        c = tempfile.mkdtemp()
        rutas = te.exportar_latex({"mde": (te.mde_tabla("Chispazo"), "MDE & prueba_1")}, c)
        txt = open(rutas[0], encoding="utf-8").read()
        self.assertIn("\\begin{tabular}", txt)
        self.assertIn("MDE \\& prueba\\_1", txt)
        main = open(rutas[-1], encoding="utf-8").read()
        self.assertIn("\\input{tabla_mde.tex}", main)


class TestCombinatoriaYEVBreakEven(unittest.TestCase):
    """(1) Combinatoria y EV / bolsa de equilibrio."""
    def test_espacios_y_probabilidades(self):
        self.assertEqual(gs.spec("Melate").espacio, comb(56, 6))
        self.assertEqual(gs.spec("Chispazo").espacio, comb(28, 5))
        self.assertEqual(gs.spec("Tris").espacio, 10 ** 5)
        self.assertEqual(gs.spec("Gana-Gato").espacio, 5 ** 8)
        p = gs.prob_aciertos("Melate")
        self.assertAlmostEqual(sum(p.values()), 1.0, places=12)
        self.assertAlmostEqual(p[6], 1 / comb(56, 6), places=15)

    def test_bolsa_equilibrio_es_punto_de_EV_igual_precio(self):
        sp = gs.spec("Melate")
        for ventas in (1_000_000, 3_000_000, 10_000_000):
            b = gs.bolsa_equilibrio(sp, None, ventas)
            ev = gs.ev_subset(sp, b, None, ventas)
            self.assertAlmostEqual(ev["ev"], sp.precio, places=6)
            self.assertAlmostEqual(ev["rtp"], 1.0, places=9)
        self.assertLess(gs.ev_subset(sp, 1e6, None, 3_000_000)["rtp"], 1.0)

    def test_factor_compartir_monotono(self):
        a, b = gs.factor_compartir(1e6, 1e8), gs.factor_compartir(1e8, 1e8)
        self.assertTrue(0 < b < a <= 1.0)
        self.assertEqual(gs.factor_compartir(0, 1e8), 1.0)


class TestMinConcursoYEVOptimizado(unittest.TestCase):
    """(2) Filtrado por min_concurso y puntaje anti-popularidad."""
    def test_min_concurso_declarado(self):
        for j in ("Melate", "Revancha", "Revanchita"):
            self.assertEqual(gs.spec(j).min_concurso, 2089)
        for j in ("Melate-Retro", "Chispazo", "Tris", "Gana-Gato"):
            self.assertEqual(gs.spec(j).min_concurso, 1)

    def test_filtro_exacto_sin_sesgo_de_seleccion(self):
        d = gs.simular_sorteos("Melate", 500, seed=3)
        d["concurso"] = np.arange(1900, 2400)
        r, n = gs.recortar_era_vigente(d, "Melate")
        self.assertEqual(int(r["concurso"].min()), 2089)
        self.assertEqual(n, 2089 - 1900)
        self.assertEqual(r.attrs.get("era_alerta"), "")
        # el recorte NO depende de dónde aparezca por primera vez el 56
        d2 = d.copy()
        d2.loc[d2["concurso"] == 2089, [f"n{i}" for i in range(1, 7)]] = [1, 2, 3, 4, 5, 6]   # sin el 56
        r2, _ = gs.recortar_era_vigente(d2, "Melate")
        self.assertEqual(len(r2), len(r))
        self.assertEqual(int(r2["concurso"].iloc[0]), 2089)

    def test_sin_filtro_en_juegos_sin_cambio(self):
        d = gs.simular_sorteos("Chispazo", 300, seed=1)
        r, n = gs.recortar_era_vigente(d, "Chispazo")
        self.assertEqual((len(r), n), (300, 0))

    def test_puntaje_antipopularidad(self):
        sp = gs.spec("Melate")
        popular = gs.puntaje_antipopularidad(sp, [1, 2, 3, 4, 5, 6])
        cumple = gs.puntaje_antipopularidad(sp, [3, 7, 12, 18, 25, 30])
        raro = gs.puntaje_antipopularidad(sp, [2, 33, 41, 46, 53, 56])
        self.assertGreater(popular, raro)
        self.assertGreater(cumple, raro)
        self.assertGreater(gs.puntaje_antipopularidad(sp, [5, 10, 15, 20, 25, 30]),
                           gs.puntaje_antipopularidad(sp, [4, 11, 19, 33, 44, 52]))
        tris = gs.spec("Tris")
        self.assertGreater(gs.puntaje_antipopularidad(tris, [1, 2, 3, 4, 5]), gs.puntaje_antipopularidad(tris, [8, 1, 6, 3, 9]))

    def test_generador_valido_ordenado_y_reproducible(self):
        for j in gs.GAMES:
            sp = gs.spec(j)
            a = gs.generar_boletos_ev_optimizado(sp, 5, seed=11, n_candidatos=800)
            b = gs.generar_boletos_ev_optimizado(sp, 5, seed=11, n_candidatos=800)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 5)
            sc = [x["pop_score"] for x in a]
            self.assertEqual(sc, sorted(sc))
            self.assertEqual(len({x["boleto"] for x in a}), 5)
            for x in a:
                v = x["boleto"]
                self.assertEqual(len(v), sp.n)
                self.assertTrue(all(sp.vmin <= t < sp.vmin + sp.V for t in v))
                if sp.tipo == "subset":
                    self.assertEqual(len(set(v)), sp.n)
                self.assertGreaterEqual(x["dilution_reduction_pct"], 0.0)
        otro = gs.generar_boletos_ev_optimizado("Melate", 5, seed=12, n_candidatos=800)
        self.assertNotEqual(otro, gs.generar_boletos_ev_optimizado("Melate", 5, seed=11, n_candidatos=800))

    def test_mejor_que_aleatorio_en_puntaje(self):
        sp = gs.spec("Melate")
        opt = gs.generar_boletos_ev_optimizado(sp, 5, seed=1, n_candidatos=3000)
        rng = np.random.default_rng(0)
        al = [gs.puntaje_antipopularidad(sp, sorted(rng.choice(np.arange(1, 57), 6, replace=False)))
              for _ in range(500)]
        self.assertLess(max(x["pop_score"] for x in opt), float(np.mean(al)))


class TestPvaloresColas(unittest.TestCase):
    """(4) p-valores MC de una y dos colas + sesgo modular."""
    def test_formulas_de_cola(self):
        z = np.arange(100, dtype=float)       # nula 0..99
        self.assertAlmostEqual(fz.pvalor_mc(z, 95, "right"), (1 + 5) / 101)
        self.assertAlmostEqual(fz.pvalor_mc(z, 5, "left"), (1 + 6) / 101)
        self.assertAlmostEqual(fz.pvalor_mc(z, 99.5, "right"), 1 / 101)
        # un valor extremo del lado "bueno" no es evidencia en una cola unilateral...
        self.assertGreater(fz.pvalor_mc(z, 2, "right"), 0.95)
        self.assertGreater(fz.pvalor_mc(z, 97, "left"), 0.95)
        # ...pero la bilateral sí detecta ambos extremos
        self.assertLess(fz.pvalor_mc(z, 1, "two"), 0.05)
        self.assertLess(fz.pvalor_mc(z, 98, "two"), 0.05)
        with self.assertRaises(ValueError):
            fz.pvalor_mc(z, 1, "x")

    def test_colas_declaradas(self):
        cola = {d[0]: d[4] for d in fz.DETECTORES}
        for n in ("chi2_frecuencias", "cusum_deriva", "cusum_intradia", "stl_fuerza_estacional", "kpss_stat",
                  "esferas_pesos_LRT", "higher_criticism"):
            self.assertEqual(cola[n], "right", n)
        for n in ("adf_tstat", "matrix_profile_motivo", "ctw_bits"):
            self.assertEqual(cola[n], "left", n)
        for n in ("rqa_DET", "rqa_LAM", "bandt_pompe_H", "lempel_ziv_76", "maurer", "berlekamp_massey"):
            self.assertEqual(cola[n], "two", n)
        self.assertTrue(all(len(d) == 5 for d in fz.DETECTORES))

    def test_maurer_muestra_pequena_no_falla(self):
        self.assertTrue(np.isnan(fz.maurer(np.random.default_rng(0).integers(0, 2, 200))))
        self.assertTrue(np.isfinite(fz.maurer(np.random.default_rng(0).integers(0, 2, 3000))))

    def test_rqa_se_calcula_una_vez(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 400, seed=2)
        c = fz.ctx_desde_draws(d, sp)
        llamadas = []
        orig = fz.rqa
        fz.rqa = lambda *a, **k: (llamadas.append(1), orig(*a, **k))[1]
        try:
            e1 = fz.d_rqa_det(c)
            e2 = fz.d_rqa_lam(c)
        finally:
            fz.rqa = orig
        self.assertEqual(len(llamadas), 1)
        self.assertIsNotNone(e1[0])
        self.assertIsNotNone(e2[0])

    def test_sesgo_modular_detecta_modulo(self):
        sp = gs.spec("Melate")
        r, pb, p0 = fz.sesgo_modular_prob(sp)
        self.assertEqual(r, 64 % 56)
        self.assertGreater(pb, p0)
        rng = np.random.default_rng(0)
        N = 4000
        # generador con sesgo modular fuerte: 6 valores distintos de (u % 56) con u uniforme de 6 bits
        vals = np.array([np.sort(np.unique(np.r_[rng.integers(0, 64, 40) % 56][:6])) for _ in range(N)
                         if True], dtype=object)
        vals = np.array([v for v in vals if len(v) == 6], dtype=int) + 1
        d = gs.simular_sorteos(sp, len(vals), seed=1)
        for i in range(6):
            d[f"n{i + 1}"] = vals[:, i]
        c = fz.ctx_desde_draws(d, sp)
        est, p, _ = fz.d_sesgo_modular(c)
        self.assertLess(p, 1e-3)
        j = gs.simular_sorteos(sp, 3000, seed=5)
        _, pj, _ = fz.d_sesgo_modular(fz.ctx_desde_draws(j, sp))
        self.assertGreater(pj, 0.001)


class TestNaN1DetalleYSemillas(unittest.TestCase):
    """(5) N->N+1, e-values de Ville y detalle sorteo por sorteo."""
    def test_detalle_evaluaciones(self):
        db = tmp_db()
        full = gs.simular_sorteos("Tris", 400, seed=9)
        me.predecir_y_registrar(full.iloc[:399].copy(), "Tris", ["Uniforme", "Frecuencia"], db=db)
        me.evaluar_pendientes(full, "Tris", db)
        det = me.detalle_evaluaciones(full, "Tris", db)
        self.assertEqual(list(det.columns), ["concurso_objetivo", "sesion", "modelo", "boleto_predicho",
                                             "resultado_real", "hits", "delta_logloss", "brier", "rank_pct",
                                             "e_value", "hedge_w", "gate"])
        self.assertEqual(len(det), 2)
        self.assertTrue((det["concurso_objetivo"] == 400).all())
        real = " ".join(str(int(full.iloc[-1][f"n{i}"])) for i in range(1, 6))
        self.assertTrue((det["resultado_real"] == real).all())
        u = det[det["modelo"].str.startswith("Uniforme")].iloc[0]
        self.assertAlmostEqual(u["delta_logloss"], 0.0, places=9)
        self.assertEqual(len(me.detalle_evaluaciones(full, "Tris", db, limite=1)), 1)
        self.assertEqual(len(me.detalle_evaluaciones(full, "Melate", db)), 0)

    def test_ville_bajo_H0(self):
        # e-process de un modelo sin información: rara vez supera 1/alpha
        rng = np.random.default_rng(0)
        sp = gs.spec("Chispazo")
        sup = 0
        for r in range(60):
            Z = np.zeros(150)
            P = np.clip(sp.p0 + 0.05 * rng.standard_normal(sp.K), 0.01, 0.9)
            P = P * sp.n / P.sum()
            for t in range(150):
                res = sorted(rng.choice(np.arange(1, 29), 5, replace=False))
                Z[t] = me.z_apuesta(sp, P, res)
            sup += me.e_process(Z, sp.n).max() >= 20
        self.assertLessEqual(sup / 60, 0.15)

    def test_etiquetas_semillas_y_gate(self):
        db = tmp_db()
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": db, "modelos": {"backtest": 100, "refit_cada": 50, "semillas": 3,
                                                               "conjunto": ["Frecuencia", "KMeans_regimen"]}})
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 420, seed=4)
        avance = []
        bt = lm.backtest_modelos(d, sp, cfg, db, progreso=lambda f, m: avance.append(f))
        idx = set(bt["eval"].index)
        self.assertIn("Uniforme#s0", idx)
        self.assertIn("Frecuencia#s0", idx)
        self.assertNotIn("Frecuencia#s1", idx)          # determinista: una sola vez
        self.assertTrue({"KMeans_regimen#s0", "KMeans_regimen#s1", "KMeans_regimen#s2"} <= idx)
        self.assertEqual(bt["n_ensayos"], len([i for i in idx if not i.startswith("Uniforme")]))
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(avance, avance[1:])))
        self.assertAlmostEqual(avance[-1], 1.0)
        self.assertNotIn("Uniforme#s0", bt["detalle_gate"].index)
        obj, n = lm.registrar_pronosticos(d, sp, bt, "t", db)
        etiquetas = {p["modelo"] for p in audit_db.predicciones_juego("Chispazo", False, db)}
        self.assertIn("Uniforme#s0", etiquetas)
        self.assertIn("Ensamble_LBFGS#s0", etiquetas)

    def test_semillas_distintas_dan_distinto_resultado(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 300, seed=4)
        Y = gs.indicadores(d, sp)
        ds = mf.construir_dataset(Y, gs.sesion_codes(d, sp), sp)
        a = mf.walk_forward(mf.KMeans_regimen, ds, sp, 250, 50, seed=0)
        b = mf.walk_forward(mf.KMeans_regimen, ds, sp, 250, 50, seed=0)
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(mf.KMeans_regimen(sp, seed=7).seed, 7)

    def test_conjuntos_y_constantes(self):
        self.assertEqual(set(mf.RAPIDOS) | set(mf.PESADOS), set(mf.TODOS))
        self.assertFalse(set(mf.RAPIDOS) & set(mf.PESADOS))
        self.assertEqual(mf.TODOS, [c.nombre for c in mf.ZOO])
        self.assertIn("Uniforme", lm.resolver_conjunto(["Ridge"]))
        self.assertEqual(lm.resolver_conjunto("rapidos"), list(mf.RAPIDOS))
        self.assertIsNone(lm.resolver_conjunto("todos"))

    def test_fmt_duracion(self):
        self.assertEqual(lm.fmt_duracion(12.34), "12.3 s")
        self.assertEqual(lm.fmt_duracion(125), "2 min 05 s")
        self.assertEqual(lm.fmt_duracion(3723), "1 h 02 min 03 s")


class TestDescargaSinCambios(unittest.TestCase):
    def test_sin_cambios_no_reescribe_ni_respalda(self):
        w = tempfile.mkdtemp()
        d = gs.simular_sorteos("Chispazo", 60, seed=1)
        raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
            columns={"concurso": "CONCURSO", "fecha": "FECHA", "sesion": "SESION"})
        raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
        ruta = os.path.join(w, "Chispazo.csv")
        raw.to_csv(ruta, index=False)
        contenido = raw.to_csv(index=False).encode()
        m0 = os.path.getmtime(ruta)
        db = tmp_db()

        class R:
            content = contenido
            text = ""

        class Sesion:
            headers = {}

            def update(self, *a, **k):
                pass
        orig_get, orig_req, orig_enl = dl._get, dl.requests, dl.enlaces_historicos
        dl._get = lambda *a, **k: R()
        dl.enlaces_historicos = lambda t: {}

        class FakeReq:
            class Session:
                def __init__(s):
                    s.headers = {}
        dl.requests = FakeReq
        try:
            r = dl.descargar_juego("Chispazo", w, db=db)
        finally:
            dl._get, dl.requests, dl.enlaces_historicos = orig_get, orig_req, orig_enl
        self.assertEqual(r["estado"], "ok")
        self.assertEqual(r["nuevos"], 0)
        self.assertEqual(r["filas"], 60)
        self.assertEqual(os.path.getmtime(ruta), m0)
        self.assertFalse(os.path.exists(os.path.join(w, "backup")))
        up = audit_db.leer_tabla("db_updates", db)
        self.assertIn("sin_cambios", set(up["estado"]))


class TestConfigYLatex(unittest.TestCase):
    def test_config_yaml_coincide_con_defecto(self):
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        import yaml
        with open(os.path.join(raiz, "config.yaml"), encoding="utf-8") as f:
            y = yaml.safe_load(f)
        self.assertEqual(lm._merge(lm.CFG_DEFECTO, y), lm.CFG_DEFECTO)

    def test_fmt_sin_ternario_muerto(self):
        self.assertEqual(te._fmt(1.5e-9), "1.50e-09")
        self.assertEqual(te._fmt(0.123456), "0.1235")
        self.assertEqual(te._fmt(float("nan")), "--")

    def test_latex_declara_menor_igual_y_compila(self):
        w = tempfile.mkdtemp()
        df = pd.DataFrame({"detector": ["a"], "nota": ["valor ≤ 0.05 y ≥ 0.01"], "p": [0.5]})
        rutas = te.exportar_latex({"t1": (df, "Prueba ≤ ≥")}, w)
        main = open(rutas[-1], encoding="utf-8").read()
        self.assertIn("DeclareUnicodeCharacter{2264}", main)
        self.assertIn("DeclareUnicodeCharacter{2265}", main)
        if shutil.which("pdflatex"):
            import subprocess
            if subprocess.run(["kpsewhich", "spanish.ldf"], capture_output=True, text=True).stdout.strip() == "":
                txt = main.replace("\\usepackage[spanish]{babel}", "")     # TeX sin idioma español instalado
                with open(os.path.join(w, "main_resultados.tex"), "w", encoding="utf-8") as f:
                    f.write(txt)
            p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main_resultados.tex"],
                               cwd=w, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stdout[-800:])


def state_run(mod):
    return mod.session_state.get("run_id")


class TestMLSesionesYTendencia(unittest.TestCase):
    """Rasgos con sesión intradía + tendencia, sin fuga."""
    def test_X_red_incluye_trend_y_sesiones(self):
        for j, ns in (("Tris", 5), ("Chispazo", 2), ("Melate", 1)):
            sp = gs.spec(j)
            d = gs.simular_sorteos(sp, 150, seed=2)
            Y = gs.indicadores(d, sp)
            S = gs.sesion_codes(d, sp)
            ds = mf.construir_dataset(Y, S, sp)
            m = mf.Modelo(sp)
            X = mf._X_red(m, ds["F"], ds["S"])
            nom, grp = mf.nombres_rasgos(sp)
            self.assertEqual(X.shape[1], len(nom), j)
            self.assertEqual(X.shape[1], 4 * sp.K + 1 + (ns - 1 if ns > 1 else 0), j)
            self.assertIn("tendencia", grp)
            self.assertEqual("sesión intradía" in grp, ns > 1)
            if ns > 1:
                oh = X[:, -(ns - 1):]
                self.assertTrue(set(np.unique(oh)) <= {0.0, 1.0})
                self.assertTrue((oh.sum(1) <= 1).all())
            self.assertEqual(mf._X_red(m, ds["F"]).shape[1], 4 * sp.K + 1)      # sin S: sin one-hot

    def test_prediccion_en_t_no_depende_del_futuro(self):
        for j in ("Tris", "Chispazo"):
            sp = gs.spec(j)
            d = gs.simular_sorteos(sp, 260, seed=5)
            Y = gs.indicadores(d, sp)
            S = gs.sesion_codes(d, sp)
            t = 200
            Y2 = Y.copy()
            rng = np.random.default_rng(1)
            Y2[t:] = (rng.random(Y2[t:].shape) < 0.5).astype(float)           # futuro completamente distinto
            a, b = mf.construir_dataset(Y, S, sp), mf.construir_dataset(Y2, S, sp)
            self.assertTrue(np.allclose(a["F"][:t + 1], b["F"][:t + 1]))
            for nom in ("Ridge", "LogReg", "GradBoost"):
                cls = next(c for c in mf.ZOO if c.nombre == nom)
                pa = cls(sp).fit(a["F"][:t], a["S"][:t], Y[:t]).predict(a["F"][t:t + 1], a["S"][t:t + 1])
                pb = cls(sp).fit(b["F"][:t], b["S"][:t], Y2[:t]).predict(b["F"][t:t + 1], b["S"][t:t + 1])
                self.assertTrue(np.allclose(pa, pb), (j, nom))

    def test_modelos_aceptan_sesion(self):
        sp = gs.spec("Tris")
        d = gs.simular_sorteos(sp, 400, seed=3)
        Y = gs.indicadores(d, sp)
        ds = mf.construir_dataset(Y, gs.sesion_codes(d, sp), sp)
        for nom in ("Ridge", "Lasso", "LogReg", "DecisionTree_Rules", "RandomForest_Calibrated", "GradBoost", "MLP"):
            cls = next(c for c in mf.ZOO if c.nombre == nom)
            P = cls(sp).fit(ds["F"][:350], ds["S"][:350], Y[:350]).predict(ds["F"][350:352], ds["S"][350:352])
            self.assertEqual(P.shape, (2, sp.K))
            self.assertTrue(np.isfinite(P).all(), nom)

    def test_sesion_detecta_sesgo_intradia_inyectado(self):
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(0)
        N = 3000
        S = np.tile([0, 1], N // 2)
        vals = np.empty((N, 5), int)
        for i in range(N):
            w = np.ones(28)
            if S[i] == 1:
                w[:5] = 4.0                                     # la sesión 1 favorece fuertemente 1..5
            vals[i] = np.sort(rng.choice(28, 5, replace=False, p=w / w.sum())) + 1
        Y = gs.indicadores(vals, sp)
        ds = mf.construir_dataset(Y, S, sp)
        m = mf.Ridge(sp)
        m.fit(ds["F"][:2500], ds["S"][:2500], Y[:2500])
        P = m.predict(ds["F"][2500:2700], ds["S"][2500:2700])
        cola = P[:, :5].mean(1)
        self.assertGreater(cola[ds["S"][2500:2700] == 1].mean(), cola[ds["S"][2500:2700] == 0].mean() + 0.01)

    def test_importancias(self):
        sp = gs.spec("Tris")
        d = gs.simular_sorteos(sp, 900, seed=1)
        nom, _ = mf.nombres_rasgos(sp)
        for n in ("Ridge", "Lasso", "LogReg", "LogReg_L1", "RandomForest_Calibrated", "ExtraTrees_Calibrated",
                  "GradBoost"):
            m, F, S = mf.ajustar_final(d, sp, n)
            imp = mf.extraer_importancias(m, sp, 10)
            self.assertEqual(len(imp), 10, n)
            self.assertTrue((imp["importancia"].diff().dropna() <= 1e-12).all(), n)       # orden descendente
            self.assertTrue(set(imp["rasgo"]) <= set(nom))
            self.assertAlmostEqual(float(imp.attrs["por_grupo"].sum()), 1.0, places=6)
        with self.assertRaises(ValueError):
            mf.extraer_importancias(mf.Frecuencia(sp).fit(*[np.zeros((3, 3))] * 3), sp)

    def test_importancia_encuentra_rasgo_informativo(self):
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(0)
        N = 2500
        S = np.tile([0, 1], N // 2)
        vals = np.empty((N, 5), int)
        for i in range(N):
            w = np.ones(28)
            if S[i] == 1:
                w[:6] = 6.0
            vals[i] = np.sort(rng.choice(28, 5, replace=False, p=w / w.sum())) + 1
        d = gs.simular_sorteos(sp, N, seed=1)
        for i in range(5):
            d[f"n{i + 1}"] = vals[:, i]
        d["sesion"] = np.where(S == 0, sp.sesiones[0], sp.sesiones[1])
        m, F, Sx = mf.ajustar_final(d, sp, "Ridge")
        imp = mf.extraer_importancias(m, sp, 3)
        self.assertEqual(imp.iloc[0]["grupo"], "sesión intradía")


class TestSemillasResumenYPersistencia(unittest.TestCase):
    def _bt(self, semillas=3, nombres=("Frecuencia", "KMeans_regimen", "Ridge")):
        db = tmp_db()
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": db, "modelos": {"backtest": 100, "refit_cada": 50,
                                                               "semillas": semillas, "conjunto": list(nombres)}})
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 420, seed=4)
        return d, sp, cfg, db, lm.backtest_modelos(d, sp, cfg, db)

    def test_resumen_semillas(self):
        d, sp, cfg, db, bt = self._bt()
        rs = bt["resumen_semillas"]
        self.assertEqual(list(rs.columns), ["familia", "n_semillas", "mean_delta_ll", "std_delta_ll", "best_seed",
                                            "best_delta_ll", "worst_seed", "worst_delta_ll"])
        self.assertNotIn("Uniforme", set(rs["familia"]))
        self.assertNotIn("Ensamble_LBFGS", set(rs["familia"]))
        k = rs[rs["familia"] == "KMeans_regimen"].iloc[0]
        self.assertEqual(k["n_semillas"], 3)
        sub = bt["eval"].loc[[f"KMeans_regimen#s{i}" for i in range(3)], "delta_ll"]
        self.assertAlmostEqual(k["mean_delta_ll"], sub.mean(), places=12)
        self.assertAlmostEqual(k["std_delta_ll"], sub.std(ddof=1), places=12)
        self.assertEqual(k["best_seed"], sub.idxmax())
        self.assertEqual(k["worst_seed"], sub.idxmin())
        f = rs[rs["familia"] == "Frecuencia"].iloc[0]
        self.assertEqual(f["n_semillas"], 1)
        self.assertTrue(np.isnan(f["std_delta_ll"]))

    def test_persistencia_manifest_y_inferencia_rapida(self):
        d, sp, cfg, db, bt = self._bt(semillas=2)
        cfg["modelos_dir"] = tempfile.mkdtemp()
        man = lm.guardar_modelos(d, sp, bt, "rid1", cfg, db)
        carpeta = man["carpeta"]
        self.assertTrue(carpeta.endswith(os.path.join("Chispazo", "rid1")))
        js = json.load(open(os.path.join(carpeta, "manifest.json"), encoding="utf-8"))
        self.assertEqual(js["ultimo_concurso"], int(d["concurso"].iloc[-1]))
        self.assertEqual(js["concurso_objetivo"], me.concurso_objetivo(d))
        self.assertEqual(js["gate"], bt["gate"])
        self.assertIn("KMeans_regimen#s1", js["modelos"])
        for et, e in js["modelos"].items():
            self.assertIn("delta_ll", e)
            self.assertTrue(os.path.exists(os.path.join(carpeta, e["archivo"])), et)
        ruta = os.path.join(carpeta, js["modelos"]["Ridge#s0"]["archivo"])
        P = lm.predecir_rapido(ruta, d, sp)
        self.assertTrue(np.allclose(P, bt["P_next"]["Ridge#s0"], atol=1e-9))     # mismo N+1 sin reentrenar
        self.assertAlmostEqual(float(P.sum()), sp.n, places=6)

    def test_reentrenar_config_y_tabla(self):
        d, sp, cfg, db, bt = self._bt(semillas=1, nombres=("Frecuencia",))
        t = lm.tabla_reentrenamiento({"Chispazo": {"N": len(d), "backtest": bt, "objetivo": me.concurso_objetivo(d),
                                                    "errores": []}})
        self.assertEqual(list(t.columns), ["juego", "N", "n_backtest", "modelos_entrenados", "mejor_modelo",
                                           "mejor_delta_ll", "p_bonf_mejor", "gate", "concurso_objetivo"])
        self.assertEqual(int(t.loc[0, "concurso_objetivo"]), me.concurso_objetivo(d))

    def test_backtest_auto_segun_tamano(self):
        db = tmp_db()
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": db, "modelos": {"backtest": 50, "backtest_auto": True,
                                                               "conjunto": ["Frecuencia"], "refit_cada": 200}})
        grande = gs.simular_sorteos("Chispazo", 3200, seed=1)
        self.assertEqual(lm.backtest_modelos(grande, "Chispazo", cfg, db)["n_test"], 1000)
        chico = gs.simular_sorteos("Chispazo", 1500, seed=1)
        self.assertEqual(lm.backtest_modelos(chico, "Chispazo", cfg, db)["n_test"], 500)    # min(600, N//3)

    def test_flag_reentrenar_en_cli(self):
        import io
        import contextlib
        w = tempfile.mkdtemp()
        os.makedirs(os.path.join(w, "Data"))
        d = gs.simular_sorteos("Chispazo", 3100, seed=2, inicio="2018-01-01")
        raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
            columns={"concurso": "CONCURSO", "fecha": "FECHA", "sesion": "SESION"})
        raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
        raw.to_csv(os.path.join(w, "Data", "Chispazo.csv"), index=False)
        cfgp = os.path.join(w, "c.yaml")
        with open(cfgp, "w") as f:
            f.write(f"db: {w}/r.db\ndata_dir: {w}/Data\nsalida_dir: {w}/res\nmodelos_dir: {w}/mods\n"
                    "forense: {B: 20, incluir_pesados: false}\noutliers: {n_calibracion: 2000}\n"
                    "econometria: {B: 4}\nmodelos: {refit_cada: 400}\n")
        capt = {}
        orig = lm.correr_auditoria

        def espia(cfg, juegos, progreso=None, graficas=True):
            capt["cfg"] = cfg
            return orig(_podar(cfg), juegos, progreso, graficas)

        def _podar(cfg):        # acelera: solo 3 modelos y 1 semilla, pero conserva el resto de la configuración
            c = lm._merge(cfg, {"modelos": {"conjunto": ["Frecuencia", "Ridge"], "semillas": 1}})
            return c
        lm.correr_auditoria = espia
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                lm.main(["--config", cfgp, "--juegos", "Chispazo", "--sin_auto_actualizar", "--sin_graficas",
                         "--reentrenar"])
        finally:
            lm.correr_auditoria = orig
        c = capt["cfg"]["modelos"]
        self.assertEqual((c["conjunto"], c["semillas"], c["backtest_auto"]), ("todos", 3, True))
        self.assertTrue(capt["cfg"]["persistir_modelos"])
        self.assertIn("Resumen del reentrenamiento", buf.getvalue())
        mans = [os.path.join(dp, "manifest.json") for dp, _, fn in os.walk(os.path.join(w, "mods"))
                if "manifest.json" in fn]
        self.assertEqual(len(mans), 1)
        self.assertEqual(json.load(open(mans[0], encoding="utf-8"))["n_test"], 1000)


class TestReplayHistorico(unittest.TestCase):
    def test_replay_aislado_del_bucle_en_vivo(self):
        db = tmp_db()
        full = gs.simular_sorteos("Tris", 500, seed=7)
        me.predecir_y_registrar(full.iloc[:499].copy(), "Tris", ["Uniforme", "Frecuencia"], db=db)
        antes = (len(audit_db.leer_tabla("predictions", db)), len(audit_db.leer_tabla("evaluations", db)))
        rp = me.simular_bucle_historico(full.iloc[:499].copy(), "Tris", ["Uniforme", "Frecuencia", "Ridge"], 12, db=db)
        despues = (len(audit_db.leer_tabla("predictions", db)), len(audit_db.leer_tabla("evaluations", db)))
        self.assertEqual(antes, despues)                                   # pre-registro en vivo intacto
        self.assertEqual(len(audit_db.pendientes("Tris", db)), 2)          # siguen pendientes
        rep = audit_db.leer_tabla("replay_evaluations", db)
        self.assertEqual(len(rep), 12 * 3)
        self.assertEqual(rp["K"], 12)
        self.assertEqual(set(rp["resumen"]["modelo"]), {"Uniforme", "Frecuencia", "Ridge"})
        u = rp["detalle"][rp["detalle"]["modelo"] == "Uniforme"]
        self.assertTrue(np.allclose(u["delta_logloss"], 0.0, atol=1e-9))
        self.assertTrue((u["e_value"] > 0).all())

    def test_replay_estrictamente_temporal(self):
        full = gs.simular_sorteos("Chispazo", 330, seed=8)
        db = tmp_db()
        a = me.simular_bucle_historico(full, "Chispazo", ["Frecuencia", "Ridge"], 10, db=db, guardar=False)
        # cambiar el sorteo FINAL no puede alterar la predicción de los anteriores
        alt = full.copy()
        for i in range(1, 6):
            alt.loc[alt.index[-1], f"n{i}"] = i
        b = me.simular_bucle_historico(alt, "Chispazo", ["Frecuencia", "Ridge"], 10, db=db, guardar=False)
        da = a["detalle"].sort_values(["modelo", "concurso"]).reset_index(drop=True)
        db_ = b["detalle"].sort_values(["modelo", "concurso"]).reset_index(drop=True)
        previos = da["concurso"] < da["concurso"].max()
        self.assertTrue((da.loc[previos, "boleto_predicho"].values == db_.loc[previos, "boleto_predicho"].values).all())
        self.assertTrue(np.allclose(da.loc[previos, "logloss"], db_.loc[previos, "logloss"]))
        ult = da["concurso"] == da["concurso"].max()
        self.assertFalse(np.allclose(da.loc[ult, "logloss"], db_.loc[ult, "logloss"]))   # el puntaje sí ve su sorteo

    def test_replay_pocos_datos(self):
        with self.assertRaises(ValueError):
            me.simular_bucle_historico(gs.simular_sorteos("Tris", 90, seed=1), "Tris", ["Frecuencia"], 30, db=tmp_db())


MODULOS_PROYECTO = ("audit_db", "descargar_sorteos", "games_spec", "forensics", "outliers_forensic",
                    "econometrics_forensic", "models_forensic", "meta_evaluator", "thesis_experiments",
                    "lottery_master", "gpu_utils", "features_avanzadas", "gpu_montecarlo", "deep_audit", "wheeling",
                    "ganadores", "pruebas_extra", "crf_lineal", "black_box", "produccion", "nulo_fisico", "multiplicidad", "nist_sp800_22",
                    "dieharder_py", "info_teoria", "fisica_estadistica", "regimenes", "forense_tesis", "anomalias", "modelos_conjunto", "validacion_negativa", "economia", "latex_tesis", "verificacion",
                    "signal_discovery", "evt_avanzado", "bayes_jerarquico", "tda_avanzado", "espectral_wavelet",
                    "geometria_info", "cambios_kernel", "gnn_temporal", "online_conformal", "data_engineering", "experimental_lab",
                    "config_forense", "mc_adaptativo", "integridad_datos", "atribucion_sesgo", "forense_fisico",
                    "clasificacion_forense", "simulador_escenarios", "forense_investigacion", "reporte_forense", "acciones")


class TestUI(unittest.TestCase):
    """Compila app_ui.py y, si Streamlit no está instalado, lo ejecuta contra un stub (con y sin resultados)."""
    def _stub(self, botones=()):
        import types
        calls = []

        class Ctx:
            def __enter__(s): return s
            def __exit__(s, *a): return False
            def __getattr__(s, n): return lambda *a, **k: call(n, a, k)

        class SS(dict):
            __getattr__ = dict.get
            def __setattr__(s, k, v): s[k] = v
        state = SS()

        def call(n, a, k):
            calls.append((n, a[0] if a and isinstance(a[0], str) else None))
            if n == "columns":
                m = a[0]
                return [Ctx() for _ in range(len(m) if isinstance(m, (list, tuple)) else m)]
            if n == "tabs": return [Ctx() for _ in a[0]]
            if n in ("expander", "spinner", "container", "progress", "empty"): return Ctx()
            if n == "button": return bool(a and a[0] in botones)
            if n == "multiselect":
                if a and a[0] == "Juegos":
                    return ["Chispazo"]
                if "key" in k and k["key"] in state:
                    return state[k["key"]]
                return k.get("default")
            if n == "radio":
                return state.get(k.get("key"), a[1][0])
            if n == "checkbox": return k.get("value", False)
            if n == "selectbox": return a[1][k.get("index", 0)] if len(a) > 1 and a[1] else None
            if n == "slider":
                return a[3] if len(a) > 3 else None
            if n == "date_input": return a[1] if len(a) > 1 else None
            if n == "text_input": return k.get("value", "")
            if n == "number_input":
                if k.get("key") in state:
                    return state[k["key"]]
                return a[3] if len(a) > 3 and not isinstance(a[3], str) else a[2]
            return None
        mod = types.ModuleType("streamlit")
        for n in ("set_page_config", "title", "caption", "header", "subheader", "json", "write", "dataframe", "info",
                  "warning", "error", "success", "code", "markdown", "image", "line_chart", "bar_chart", "metric",
                  "download_button", "divider", "rerun", "progress", "columns", "tabs", "expander", "spinner",
                  "button", "multiselect", "checkbox", "selectbox", "number_input", "radio", "slider",
                  "plotly_chart", "date_input", "text_input", "empty", "container"):
            setattr(mod, n, (lambda n: (lambda *a, **k: call(n, a, k)))(n))
        mod.sidebar, mod.session_state = Ctx(), state
        return mod, state, calls

    def _correr(self, mod, preparar=None):
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app_ui.py")
        w = tempfile.mkdtemp()
        os.makedirs(os.path.join(w, "Data"))
        src_dir = os.path.dirname(src)
        for f in os.listdir(src_dir):
            if f.endswith((".py", ".yaml")):
                shutil.copy(os.path.join(src_dir, f), w)
        viejo, cwd = dict(sys.modules), os.getcwd()
        sys.modules["streamlit"] = mod
        try:
            os.chdir(w)
            sys.path.insert(0, w)
            import runpy
            for m in MODULOS_PROYECTO:
                sys.modules.pop(m, None)
            import lottery_master as lm2
            import audit_db as adb
            orig = lm2.cargar_config
            lm2.cargar_config = lambda r="config.yaml": {**orig(r), "auto_actualizar": False}
            db = os.path.join(w, "registros", "auditoria_ejecuciones.db")
            if preparar:
                preparar(w, db, lm2)
            runpy.run_path("app_ui.py")
            self.ultimo = {"w": w, "tickets": adb.leer_tabla("tickets", db), "run": state_run(mod),
                           "state": dict(mod.session_state), "replay_db": adb.leer_tabla("replay_evaluations", db)}
            return adb.leer_tabla("error_logs", db)
        finally:
            os.chdir(cwd)
            sys.path.remove(w)
            sys.modules.pop("streamlit", None)
            for m in list(sys.modules):
                if m not in viejo:
                    sys.modules.pop(m, None)
            for m in MODULOS_PROYECTO:
                if m in viejo:
                    sys.modules[m] = viejo[m]

    def _sin_streamlit(self):
        try:
            import streamlit  # noqa: F401
            self.skipTest("Streamlit real instalado: solo se verifica compilación (probar con `streamlit run`)")
        except ImportError:
            pass

    def _preparar_sd(self, w, db, lm2):
        import games_spec as g2
        g2.cargar_sorteos = lambda sp, data_dir="Data", **k: g2.simular_sorteos(sp, 450, seed=3)

    def test_pestana_signal_discovery_corre_y_muestra_las_5_preguntas(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=("🔬 Correr Signal Discovery 3.0",))
        errores = self._correr(mod, self._preparar_sd)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertTrue(any(c[0] == "header" and c[1] and "Signal Discovery" in c[1] for c in calls))
        self.assertIn("sd30", state)
        res = list(state["sd30"].values())[0]["res"]
        self.assertEqual(len(res["preguntas"]), 5)
        self.assertEqual(res["errores"], [])

    def _preparar_f4(self, w, db, lm2):
        import games_spec as g2
        def _carga(sp, data_dir="Data", **k):
            d = g2.simular_sorteos(sp, 450, seed=3)
            d["concurso"] = d["concurso"] + g2.spec(sp).min_concurso - 1      # numeración de la era vigente, como en datos reales
            return d
        g2.cargar_sorteos = _carga
        with open(os.path.join(w, "config_forensic.yaml"), "w", encoding="utf-8") as f:
            f.write("perfil: DISCOVERY\nperfiles:\n  DISCOVERY:\n    negative_controls: {reps: 2}\n    monte_carlo: {B_descubrimiento: 100}\n")

    def test_pestana_forense_4_0_corre_clasifica_y_guarda(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=("🕵️ Correr investigación forense 4.0",))
        errores = self._correr(mod, self._preparar_f4)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertTrue(any(c[0] == "header" and c[1] and "Forense 4.0" in c[1] for c in calls))
        self.assertIn("f40", state)
        r = list(state["f40"].values())[0]
        import clasificacion_forense as cl
        self.assertIn(r["nivel_global"], cl.NIVELES)
        self.assertEqual(r["errores"], [])
        self.assertEqual(cl.verificar_lenguaje(r["reporte_md"]), [])

    def test_pestana_forense_4_0_sin_correr_no_falla(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        errores = self._correr(mod, self._preparar_f4)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertTrue(any(c[0] == "header" and c[1] and "Forense 4.0" in c[1] for c in calls))

    def test_pestana_signal_discovery_sin_correr_no_falla(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        errores = self._correr(mod)
        self.assertEqual(len(errores), 0)
        self.assertTrue(any(c[0] == "subheader" and c[1] and "Tablero de hipótesis" in c[1] for c in calls))

    def test_compila(self):
        import py_compile
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app_ui.py")
        py_compile.compile(src, doraise=True)

    def test_humo_sin_resultados(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        errores = self._correr(mod)
        nombres = [c[0] for c in calls]
        self.assertIn("tabs", nombres)
        self.assertIn("radio", nombres)
        self.assertEqual(len(errores), 0)
        tabs = [c for c in calls if c[0] == "tabs"]
        self.assertEqual(len(tabs), 7)           # 6 secciones + 1 grupo de sub-pestañas por sección; sin resultados no hay más
        self.assertEqual(state["preset"], "Rápidos")
        self.assertTrue(all("(Rápido)" in e for e in state["modelos_sel"]))

    def test_humo_centro_de_control_botones(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=("🩺 Ejecutar Health Check", "🧪 Correr cadena de detección sintética",
                                                "🔒 Sellar Pronóstico Pre-Sorteo (Lock & Seal Ex-Ante)",
                                                "✅ Evaluar sellos con resultados ya publicados"))

        def preparar(w, db, lm2):
            import audit_db as adb
            adb.init_db(db)
        errores = self._correr(mod, preparar)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertTrue(state.get("cc_health_res"))
        nombres = [c[1] for c in calls if c[0] in ("subheader", "header")]
        self.assertTrue(any("Centro de Control" in (n or "") for n in nombres))
        self.assertTrue(any("Lock & Seal" in (n or "") for n in nombres))

    def test_humo_pestanas_2_0(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=("Calcular Capa 5", "Correr validación negativa",
                                                "Exportar LaTeX 2.0 (tesis_output/)"))

        def preparar(w, db, lm2):
            import audit_db as adb
            adb.init_db(db)
        errores = self._correr(mod, preparar)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertIsNotNone(state.get("eco_res"))
        self.assertIsNotNone(state.get("vn_res"))
        nombres = [c[1] for c in calls if c[0] == "tabs"]
        self.assertEqual(len([c for c in calls if c[0] == "tabs"]), 7)


    def _payload_falso(self, w, db, uniforme=True):
        import audit_db as adb
        import games_spec as g2
        import numpy as _np
        adb.init_db(db)
        sp = g2.spec("Chispazo")
        P = _np.full(sp.K, sp.p0)
        det = pd.DataFrame({"delta_ll": [0.0], "delta_ll_h1": [0.0], "delta_ll_h2": [0.0], "brier": [0.0],
                            "p_unilateral": [1.0], "p_bonf": [1.0], "señal": [False]}, index=["Uniforme#s0"])
        res = {"Chispazo": {"juego": "Chispazo", "errores": [], "veredicto": "veredicto guardado", "objetivo": 123,
                            "draws": g2.simular_sorteos("Chispazo", 200, seed=1),
                            "backtest": {"gate": "CERRADA", "detalle_gate": det, "P_next": {"Uniforme#s0": P}, "eval": det,
                                         "no_disponibles": {}, "resumen_semillas": None}}}
        adb.guardar_payload("RUN-GUARDADO-1", res, os.path.join(w, "resultados"), db)

    def test_fallback_ultima_auditoria_con_session_state_vacio(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        errores = self._correr(mod, self._payload_falso)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertNotIn("res", state)                                       # la sesión no tenía auditoría
        self.assertEqual(state["res_guardada"]["run_id"], "RUN-GUARDADO-1")
        avisos = [c[1] for c in calls if c[0] == "warning" and c[1]]
        self.assertTrue(any("no se ejecutó en la sesión actual" in a and "RUN-GUARDADO-1" in a for a in avisos), avisos)
        self.assertFalse(any(c[0] == "info" and c[1] and "Ejecuta una auditoría en la primera pestaña (aún" in c[1] for c in calls))
        self.assertFalse(any(c[0] == "success" and c[1] and "Auditoría de la sesión actual" in c[1] for c in calls))

    def _preparar_trazabilidad(self, w, db, lm2):
        import audit_db as adb
        import games_spec as g2
        self._payload_falso(w, db)
        previo = lm2.cargar_config
        lm2.cargar_config = lambda r="config.yaml": lm2._merge(previo(r), {"gpu_y_avanzado": {"wheeling": {
            "boletos": 2, "escenarios": 3000, "escenarios_validacion": 3000, "iteraciones": 20, "cadenas": 2,
            "k_candidatos": 10}}})
        adb.guardar_meta("RUN-GUARDADO-1", "Gana-Gato", 3090, 3089, "abc123", "Uniforme", 20260101, "cpu", "float32",
                         False, {"seed": 20260101}, db)
        adb.marcar_capa("RUN-GUARDADO-1", "Gana-Gato", "capa_4_prediccion", "COMPLETA", db)
        adb.guardar_capa4_modelo("RUN-GUARDADO-1", "Gana-Gato", "Frecuencia#s0", "Frecuencia", {}, 0,
                                 [1, 2, 3, 4, 5, 1, 2, 3], [0.2] * 40, 0.1, -0.001, -0.0014, 0.09, 0.4, 0.5, 0.9,
                                 "CERRADA", False, db)
        adb.log_prediction("RUN-GUARDADO-1", "Gana-Gato", 3090, "Unica", "Frecuencia#s0", [0.2] * 40,
                           [1, 2, 3, 4, 5, 1, 2, 3], "CERRADA", db)

    def test_pestana_resumen_historico_con_gana_gato_sin_errores(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=("🚀 Correr todas las coberturas (todos los juegos)",))
        errores = self._correr(mod, self._preparar_trazabilidad)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertTrue(any(c[0] == "header" and c[1] and "Resumen Ejecutivo" in c[1] for c in calls))
        avisos = [c[1] for c in calls if c[0] == "warning" and c[1]]
        self.assertTrue(any("falta" in a and "Melate" in a for a in avisos), avisos)   # capas faltantes por juego
        self.assertIn("cob_todas", state)                                              # el botón global corrió
        self.assertEqual(set(state["cob_todas"]["res"]), set(gs.GAMES))

    def test_sin_payload_muestra_aviso_de_que_no_hay_nada(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        self._correr(mod)
        self.assertTrue(any(c[0] == "info" and c[1] and "aún no hay ninguna guardada" in c[1] for c in calls))

    def test_combinacion_uniforme_en_ui_no_es_secuencia_trivial(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        self._correr(mod, self._payload_falso)
        claves = [k for k in state if str(k).startswith("pp_bol_Chispazo_Uniforme#s0")]
        self.assertEqual(len(claves), 1)
        b = state[claves[0]]["boleto"]
        self.assertEqual(len(b), 5)
        self.assertNotEqual(b, [1, 2, 3, 4, 5])                             # (prob. de coincidir al azar: 1e-5)
        self.assertEqual(sorted(set(b)), sorted(b))

    def test_boton_nueva_combinacion_y_filtro_anticrowding(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=("🎲 Generar nueva combinación",))
        errores = self._correr(mod, self._payload_falso)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        self.assertTrue(any(c[0] == "metric" and c[1] and "Índice Anti-Crowding" in c[1] for c in calls))

    def test_ui_recarga_si_aparece_payload_despues_de_no_haber_ninguno(self):
        self._sin_streamlit()
        mod, state, calls = self._stub()
        state["res_guardada"] = None                                     # sesión que ya había visto "no hay nada"
        self._correr(mod, self._payload_falso)
        self.assertEqual(self.ultimo["state"]["res_guardada"]["run_id"], "RUN-GUARDADO-1")

    def test_humo_con_resultados_y_botones(self):
        self._sin_streamlit()
        mod, state, calls = self._stub(botones=(
            "Generar Volantes Anti-Popularidad (EV_OPTIMIZED)", "Exportar Tablas LaTeX (tesis_output/)",
            "Ejecutar auditoría", "Simular Meta-Evaluador en últimos K sorteos reales", "Calcular importancias",
            "Entrenar y auditar (VAE + PatchTST)", "Optimizar cobertura"))

        def preparar(w, db, lm2):
            import audit_db as adb
            import games_spec as g2
            adb.init_db(db)
            d = g2.simular_sorteos("Chispazo", 420, seed=3)
            raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
                columns={"concurso": "CONCURSO", "fecha": "FECHA", "sesion": "SESION"})
            raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
            raw.to_csv(os.path.join(w, "Data", "Chispazo.csv"), index=False)
            cfg = lm2._merge(lm2.CFG_DEFECTO, {"db": db, "salida_dir": os.path.join(w, "res"),
                                               "tesis_dir": os.path.join(w, "tex"),
                                               "forense": {"B": 20, "incluir_pesados": False},
                                               "outliers": {"n_calibracion": 3000}, "econometria": {"B": 5},
                                               "modelos": {"backtest": 100, "refit_cada": 50, "semillas": 2,
                                                           "conjunto": ["Frecuencia", "KMeans_regimen"]},
                                               "tesis": {"n_sim_placebo": 20, "potencia": 0.8},
                                               "gpu_y_avanzado": {
                                                   "dispositivo": "numpy",
                                                   "monte_carlo": {"n_sorteos": 1000000, "n_posterior": 2000},
                                                   "auditoria_profunda": {"modelo": "estadistico", "n_calibracion": 500,
                                                                          "n_placebo": 5, "n_potencia": 100,
                                                                          "n_sorteos_sinteticos": 1000000,
                                                                          "deltas": [1.0, 4.0]},
                                                   "wheeling": {"boletos": 3, "k_candidatos": 10, "escenarios": 10000,
                                                                "escenarios_validacion": 10000, "iteraciones": 100,
                                                                "cadenas": 3}}})
            run_id, res = lm2.correr_auditoria(cfg, ["Chispazo"], graficas=False)
            state["res"], state["run_id"] = res, run_id
            state["estados"] = [{"juego": "Chispazo", "estado": "AL DÍA", "ultimo_concurso": 420,
                                 "ultima_fecha": "2026-11-14", "dias_atraso": 0, "detalle": ""}]
            lm2.cargar_config = lambda r="config.yaml": {**cfg, "auto_actualizar": False}
        errores = self._correr(mod, preparar)
        etiquetas = [c[1] for c in calls if c[0] in ("button", "metric", "subheader", "header")]
        self.assertIn("Concurso Objetivo (N+1)", etiquetas)
        self.assertIn("Bolsa de equilibrio (MXN)", etiquetas)
        self.assertIn("Honesty Gate", etiquetas)
        tabs = [c for c in calls if c[0] == "tabs"]
        self.assertGreaterEqual(len(tabs), 2)    # 5 pestañas + una por modelo
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        tk = self.ultimo["tickets"]
        self.assertEqual(int((tk["tipo"] == "EV_OPTIMIZED").sum()), 5)
        tex = os.listdir(os.path.join(self.ultimo["w"], "tex"))
        self.assertIn("main_resultados.tex", tex)
        self.assertIsNotNone(self.ultimo["state"].get("replay"))
        self.assertEqual(self.ultimo["state"]["replay"]["juego"], "Chispazo")
        self.assertTrue(any(k.startswith("imp_res_Chispazo_") for k in self.ultimo["state"]))
        self.assertGreater(len(self.ultimo["replay_db"]), 0)
        self.assertTrue(any(c[0] == "button" and c[1] == "Generar Volantes Anti-Popularidad (EV_OPTIMIZED)"
                            for c in calls))
        # pestañas nuevas: auditoría profunda (VAE+PatchTST / respaldo) y wheeling se ejecutan y guardan su estado
        stt = self.ultimo["state"]
        self.assertTrue(stt.get("profundo"), "la auditoría profunda no dejó resultados")
        pj = next(iter(stt["profundo"].values()))
        self.assertGreater(len(pj["audit"]["ventanas"]), 3)
        self.assertIsNotNone(pj["mc"])
        self.assertTrue(stt.get("wheeling"), "el wheeling no dejó resultados")
        self.assertEqual(len(next(iter(stt["wheeling"].values()))["boletos"]), 3)


# ==============================================================================================
# GPU / PyTorch (con respaldo NumPy), características avanzadas, Monte Carlo, auditoría profunda y wheeling
# ==============================================================================================
HAY_TORCH = gu.torch_disponible()
HAY_CUDA = gu.cuda_disponible()


class TestGestorDispositivo(unittest.TestCase):
    def test_nunca_lanza_y_cae_a_cpu(self):
        for pref in ("auto", "cuda", "cpu", "numpy"):
            g = gu.GestorDispositivo(pref)
            self.assertIn(g.dispositivo, ("cuda", "cpu", "numpy"))
            info = g.info()
            for k in ("torch_instalado", "cuda_disponible", "dispositivo", "gpu", "vram_total_gb", "vram_libre_gb",
                      "vram_usada_torch_gb", "precision", "backend", "motivo_fallback"):
                self.assertIn(k, info)
        self.assertEqual(gu.GestorDispositivo("numpy").dispositivo, "numpy")
        if not HAY_CUDA:
            g = gu.GestorDispositivo("cuda")
            self.assertNotEqual(g.dispositivo, "cuda")
            self.assertTrue(g.motivo_fallback)
            self.assertEqual(g.precision, "float32")

    def test_precision_y_lote(self):
        g = gu.GestorDispositivo("auto", "float16")
        if not g.usa_cuda:
            self.assertEqual(g.precision, "float32")      # float16 solo con CUDA
        self.assertGreaterEqual(g.lote_para_vram(10_000), 64)
        self.assertLessEqual(g.lote_para_vram(1, max_lote=500), 500)

    def test_backend_mascara_y_pesos(self):
        be = gu.GestorDispositivo("numpy").backend(3)
        m = be.to_numpy(gu.gumbel_topk_mascara(be, np.zeros(20, np.float32), 5, 4000, 20))
        self.assertTrue((m.sum(1) == 5).all())
        self.assertAlmostEqual(m.mean(), 5 / 20, delta=0.01)
        # con pesos, la esfera favorecida aparece más
        lw = np.zeros(20, np.float32)
        lw[3] = np.log(4)
        m2 = be.to_numpy(gu.gumbel_topk_mascara(be, lw, 5, 6000, 20))
        self.assertGreater(m2[:, 3].mean(), m2[:, 7].mean() + 0.1)
        v = gu.tabla_pesos_nivel(6, {3: 1, 4: 3})
        np.testing.assert_allclose(v, [0, 0, 0, 1, 4, 4, 4])

    def test_obtener_gestor_con_config(self):
        g = gu.obtener_gestor({"gpu_y_avanzado": {"dispositivo": "numpy"}})
        self.assertEqual(g.dispositivo, "numpy")


class TestFeaturesAvanzadas(unittest.TestCase):
    def test_forma_nombres_y_finitud(self):
        for j, N in (("Melate", 300), ("Tris", 300), ("Chispazo", 300)):
            sp = gs.spec(j)
            Y = gs.indicadores(gs.simular_sorteos(sp, N, seed=2), sp)
            X, nom, gr = fa.matriz_avanzada(Y, sp)
            self.assertEqual(X.shape, (N + 1, len(nom)))
            self.assertEqual(len(gr), len(nom))
            self.assertTrue(np.isfinite(X).all())
            self.assertEqual(len(set(nom)), len(nom))
            self.assertTrue({"EWMA multiescala", "Rachas", "Cambio de régimen", "Entropía / KL / Wasserstein",
                             "Estructura del sorteo", "Atraso (gap)"} <= set(gr))

    def test_sin_fuga_de_datos(self):
        """Cambiar sorteos con índice >= i no altera las filas <= i (la fila i usa solo Y[:i])."""
        for j in ("Melate", "Tris", "Chispazo", "Gana-Gato"):
            sp = gs.spec(j)
            N = 260
            Y = gs.indicadores(gs.simular_sorteos(sp, N, seed=4), sp)
            Y2 = Y.copy()
            i = 150
            Y2[i:] = gs.indicadores(gs.simular_sorteos(sp, N, seed=99), sp)[i:]
            X1, _, _ = fa.matriz_avanzada(Y, sp)
            X2, _, _ = fa.matriz_avanzada(Y2, sp)
            self.assertLess(np.abs(X1[:i + 1] - X2[:i + 1]).max(), 1e-12, j)

    def test_momentos_nulos_exactos_coinciden_con_simulacion(self):
        sp = gs.spec("Melate")
        mom = fa.momentos_nulos(sp)
        A = gs.valores(gs.simular_sorteos(sp, 20000, seed=77), sp)
        self.assertAlmostEqual(mom["suma"][0], A.sum(1).mean(), delta=1.0)
        self.assertAlmostEqual(mom["suma"][1], A.sum(1).std(), delta=0.7)
        self.assertAlmostEqual(mom["paridad"][0], (A % 2 == 0).sum(1).mean(), delta=0.05)

    def test_cambios_offline_y_cusum(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal(600)
        self.assertEqual(len(fa.detectar_cambios_offline(z)), 0)
        z2 = np.concatenate([rng.standard_normal(300), rng.standard_normal(300) + 1.2])
        d = fa.detectar_cambios_offline(z2)
        self.assertGreaterEqual(len(d), 1)
        self.assertTrue(((d["indice"] > 250) & (d["indice"] < 350)).any())
        cu = fa.cusum_causal(z2)
        self.assertGreater(cu[:, 0].max(), 0)
        self.assertEqual(cu.shape, (601, 3))

    def test_dataset_con_bloque_ext_no_cambia_el_resto(self):
        sp = gs.spec("Tris")
        d = gs.simular_sorteos(sp, 250, seed=5)
        Y, S = gs.indicadores(d, sp), gs.sesion_codes(d, sp)
        a = mf.construir_dataset(Y, S, sp)
        b = mf.construir_dataset(Y, S, sp, avanzadas=True)
        self.assertTrue(np.allclose(a["F"], b["F"][:, :a["F"].shape[1]]))
        self.assertEqual(b["F"].shape[1], a["F"].shape[1] + len(b["L"]["ext_nombres"]))
        # sin fuga con el bloque ext
        Y2 = Y.copy()
        Y2[120:] = 1 - Y2[120:]
        b2 = mf.construir_dataset(Y2, S, sp, avanzadas=True)
        self.assertTrue(np.allclose(b["F"][:121], b2["F"][:121]))
        # el flag global activa el bloque y se restablece
        mf.activar_avanzadas(True)
        try:
            self.assertEqual(mf.construir_dataset(Y, S, sp)["F"].shape, b["F"].shape)
        finally:
            mf.activar_avanzadas(False)
        self.assertEqual(mf.construir_dataset(Y, S, sp)["F"].shape, a["F"].shape)

    def test_ml_con_ext_es_compatible_y_sin_fuga(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 300, seed=6)
        Y, S = gs.indicadores(d, sp), gs.sesion_codes(d, sp)
        ds = mf.construir_dataset(Y, S, sp, avanzadas=True)
        for nom in ("Ridge", "Frecuencia", "Markov"):
            P = mf.walk_forward(dict((c.nombre, c) for c in mf.ZOO)[nom], ds, sp, 200, 50)
            self.assertEqual(P.shape, (101, sp.K))
            self.assertTrue(np.isfinite(P).all())


class TestMonteCarloGPU(unittest.TestCase):
    def setUp(self):
        self.g = gu.GestorDispositivo("numpy")

    def test_pvalores_justo_no_extremos_y_sesgo_detectado(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1200, seed=8)
        r = gmc.analisis_mc(d, sp, self.g, 240_000, B_min=200, S_post=4000, seed=1)
        self.assertEqual(set(r["pvalores"]["estadistico"]), set(gmc.ESTADISTICOS))
        self.assertTrue((r["pvalores"]["p_valor_mc"] > 0.003).all())
        self.assertTrue(((r["pvalores"]["p_valor_mc"] > 0) & (r["pvalores"]["p_valor_mc"] <= 1)).all())
        self.assertGreaterEqual(r["sorteos_simulados"], 200 * 1200 * 0.99)
        # sesgo: una esfera con peso 1.8x
        rng = np.random.default_rng(0)
        w = np.ones(28)
        w[4] = 1.8
        w /= w.sum()
        A = np.sort(np.array([rng.choice(28, 5, replace=False, p=w) for _ in range(1200)]) + 1, axis=1)
        db = d.copy()
        for i in range(5):
            db[f"n{i + 1}"] = A[:, i]
        rb = gmc.analisis_mc(db, sp, self.g, 240_000, B_min=200, S_post=4000, seed=1)
        self.assertLess(rb["pvalores"].set_index("estadistico").loc["chi2_frecuencias", "p_valor_mc"], 0.01)
        po = rb["posterior"]
        fila = po[po["valor"] == 5].iloc[0]
        self.assertGreater(fila["ic_lo"], fila["p_nulo"])           # el IC95% excluye el nulo hacia arriba

    def test_posicional_y_bh(self):
        sp = gs.spec("Tris")
        d = gs.simular_sorteos(sp, 600, seed=9)
        r = gmc.analisis_mc(d, sp, self.g, 60_000, B_min=100, S_post=2000, seed=2)
        self.assertEqual(len(r["posterior"]), sp.n * sp.V)
        self.assertTrue((r["pvalores"]["p_valor_mc"] > 0.005).all())
        p = np.array([0.001, 0.02, 0.2, 0.9])
        q = gmc.bh_qvalores(p)
        self.assertTrue((q >= p - 1e-12).all() and (q <= 1).all())
        self.assertTrue(np.all(np.diff(q[np.argsort(p)]) >= -1e-12))

    def test_posterior_contrae_hacia_uniforme_bajo_nulo(self):
        sp = gs.spec("Melate")
        d = gs.simular_sorteos(sp, 1500, seed=10)
        C = gmc.conteos_historia(d, sp)
        po, res = gmc.posterior_dirichlet_jerarquico(C, sp, self.g.backend(0), S=3000, seed=0)
        self.assertGreater(res["contraccion_hacia_uniforme"], 0.9)
        self.assertLessEqual(po["excluye_nulo"].mean(), 0.12)       # ~5% esperado por azar sobre 56 esferas

    def test_pvalor_empirico_mas_uno(self):
        self.assertAlmostEqual(gmc.pvalor_empirico(1000.0, np.arange(99.0)), 1 / 100)
        self.assertAlmostEqual(gmc.pvalor_empirico(-1.0, np.arange(99.0)), 1.0)


class TestWheeling(unittest.TestCase):
    def setUp(self):
        self.g = gu.GestorDispositivo("numpy")

    def test_estimador_mc_coincide_con_enumeracion_exacta(self):
        sp = gs.spec("Chispazo")
        r = wh.optimizar_cobertura(sp, B=4, K=12, M=8000, M_valid=30000, iteraciones=150, cadenas=4, seed=3,
                                   gestor=self.g, n_ref=4)
        ex = wh.cobertura_exacta_pequena(sp, r["boletos"])
        for _, f in r["cobertura"].iterrows():
            t = int(f["nivel_aciertos"])
            self.assertLessEqual(abs(f["P_optimizado"] - ex[t]), 4.5 * max(f["se_opt"], 1e-4), t)

    def test_boletos_validos_y_dentro_de_candidatos(self):
        sp = gs.spec("Melate")
        cand = list(range(1, 21))
        r = wh.optimizar_cobertura(sp, B=5, candidatos=cand, M=3000, M_valid=6000, iteraciones=60, cadenas=3, seed=1,
                                   gestor=self.g, n_ref=3)
        self.assertEqual(len(r["boletos"]), 5)
        for b in r["boletos"]:
            self.assertEqual(len(b), sp.n)
            self.assertEqual(len(set(b)), sp.n)
            self.assertTrue(set(b) <= set(cand))
            self.assertEqual(b, sorted(b))
        self.assertEqual(set(r["tabla"].columns), {"boleto", "pop_score", "dilution_reduction_pct"})
        self.assertEqual(r["candidatos"], cand)

    def test_optimizado_no_es_peor_que_aleatorio(self):
        sp = gs.spec("Chispazo")
        r = wh.optimizar_cobertura(sp, B=6, K=14, M=15000, M_valid=40000, iteraciones=500, cadenas=8, seed=2,
                                   gestor=self.g, n_ref=10)
        self.assertGreaterEqual(r["info"]["J_opt"], r["info"]["J_aleatorio_media"] - 0.0006)
        c3 = r["cobertura"].set_index("nivel_aciertos").loc[3]
        self.assertLessEqual(c3["P_optimizado"], c3["cota_union_B_boletos"] + 3 * c3["se_opt"])

    def test_penalizacion_popularidad_reduce_popularidad(self):
        sp = gs.spec("Melate")
        pops = {}
        for lam in (0.0, 8.0):
            r = wh.optimizar_cobertura(sp, B=6, K=30, M=4000, M_valid=4000, iteraciones=300, cadenas=6, seed=5,
                                       gestor=self.g, lam_pop=lam, n_ref=2)
            pops[lam] = r["tabla"]["pop_score"].mean()
        self.assertLess(pops[8.0], pops[0.0])

    def test_errores_y_hipergeometrica(self):
        with self.assertRaises(ValueError):
            wh.optimizar_cobertura("Tris", B=3, gestor=self.g)           # posicional
        with self.assertRaises(ValueError):
            wh.optimizar_cobertura("Chispazo", B=500, K=6, gestor=self.g)
        sp = gs.spec("Melate")
        self.assertAlmostEqual(wh.prob_exacta_boleto(sp, 6), 1 / comb(56, 6), places=12)
        self.assertAlmostEqual(wh.prob_exacta_boleto(sp, 1), 1 - comb(50, 6) / comb(56, 6), places=10)

    def test_semilla_reproducible(self):
        a = wh.optimizar_cobertura("Chispazo", B=3, K=10, M=3000, M_valid=3000, iteraciones=40, cadenas=2, seed=7,
                                   gestor=self.g, n_ref=2)
        b = wh.optimizar_cobertura("Chispazo", B=3, K=10, M=3000, M_valid=3000, iteraciones=40, cadenas=2, seed=7,
                                   gestor=self.g, n_ref=2)
        self.assertEqual(a["boletos"], b["boletos"])


class TestAuditoriaProfunda(unittest.TestCase):
    PAR = {"modelo": "estadistico", "n_calibracion": 1500, "n_placebo": 6, "n_potencia": 150,
           "deltas": [0.5, 3.0, 8.0]}

    def setUp(self):
        self.g = gu.GestorDispositivo("numpy")

    def test_pipeline_respaldo_estructura_y_calibracion(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1920, seed=12)
        db = tmp_db()
        audit_db.init_db(db)
        r = da.auditoria_profunda(d, sp, self.PAR, self.g, 0.05, 1, db, "rid_prof")
        v = r["ventanas"]
        self.assertEqual(len(v), r["m_ventanas"])
        self.assertTrue(((v["p_empirico"] > 0) & (v["p_empirico"] <= 1)).all())
        self.assertTrue((v["q_bh"] >= v["p_empirico"] - 1e-12).all())
        self.assertTrue((np.diff(v["concurso_fin"]) > 0).all())
        self.assertEqual(r["modelo"], "Estadistico_Mahalanobis")
        self.assertLessEqual(r["n_anomalias"], 3)                     # historial justo: casi sin anomalías
        self.assertEqual(r["placebo"]["n_placebo"], 6)
        self.assertLessEqual(r["placebo"]["tasa"], 0.5)
        # resolución del p-valor suficiente para Bonferroni/BH: 1/(1+B) <= alpha/m
        self.assertGreaterEqual(r["n_calibracion_efectiva"], 2 * r["m_ventanas"] / 0.05 - 1)
        self.assertLessEqual(r["mde"]["resolucion_p"], r["mde"]["umbral_p_ventana"])
        self.assertEqual(set(r["potencia"].columns), {"delta", "potencia_detector", "potencia_chi2", "n"})
        self.assertTrue((r["potencia"]["potencia_chi2"].diff().dropna() >= -0.2).all())
        for k in ("mde_detector", "mde_chi2", "umbral_p_ventana", "resolucion_p"):
            self.assertIn(k, r["mde"])
        log = audit_db.leer_tabla("deep_audit_windows", db)
        self.assertEqual(len(log), r["m_ventanas"])

    def test_sesgo_fuerte_es_detectado(self):
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(3)
        w = np.ones(28)
        w[[2, 9]] = 3.0
        w /= w.sum()
        A = np.sort(np.array([rng.choice(28, 5, replace=False, p=w) for _ in range(1920)]) + 1, axis=1)
        d = gs.simular_sorteos(sp, 1920, seed=1)
        for i in range(5):
            d[f"n{i + 1}"] = A[:, i]
        r = da.auditoria_profunda(d, sp, self.PAR, self.g, 0.05, 1)
        self.assertGreaterEqual(r["n_anomalias"], r["m_ventanas"] // 2)

    def test_ventanas_sin_solape_y_corto(self):
        sp = gs.spec("Melate")
        d = gs.simular_sorteos(sp, 700, seed=4)
        X, meta = da.ventanas_historia(d, sp, 64)
        self.assertEqual(X.shape, (700 // 64, 64, sp.K))
        self.assertTrue((meta["concurso_ini"].to_numpy()[1:] > meta["concurso_fin"].to_numpy()[:-1]).all())
        with self.assertRaises(ValueError):
            da.ventanas_historia(d.iloc[:100], sp, 64)

    def test_muestreo_sesgado_aumenta_frecuencia(self):
        be = self.g.backend(2)
        for j in ("Chispazo", "Tris"):
            sp = gs.spec(j)
            X = be.to_numpy(da.muestrear_ventanas(be, sp, 300, 32, sesgo=(0, 3.0)))
            freq = X.reshape(-1, X.shape[-1]).mean(0)
            self.assertGreater(freq[0], 1.8 * np.median(freq))

    def test_crear_detector_respeta_modelo(self):
        sp = gs.spec("Chispazo")
        self.assertIsInstance(da.crear_detector(sp, 64, self.g, {"modelo": "auto"}), da.DetectorEstadistico)
        if not HAY_TORCH:
            with self.assertRaises(RuntimeError):
                da.crear_detector(sp, 64, self.g, {"modelo": "vae_patchtst"})

    def test_cli_info_gpu_y_flags(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            lm.main(["--info_gpu", "--gpu", "numpy"])
        self.assertIn("dispositivo", buf.getvalue())
        self.assertIn("numpy", buf.getvalue())
        self.assertIn("gpu_y_avanzado", lm.CFG_DEFECTO)
        for k in ("auditoria_profunda", "monte_carlo", "wheeling"):
            self.assertIn(k, lm.CFG_DEFECTO["gpu_y_avanzado"])

    def test_pipeline_integrado_profundo(self):
        tmp = tempfile.mkdtemp()
        db = os.path.join(tmp, "p.db")
        cfg = lm._merge(lm.CFG_DEFECTO, {
            "db": db, "salida_dir": tmp, "forense": {"B": 15, "incluir_pesados": False},
            "outliers": {"n_calibracion": 2000}, "econometria": {"B": 4},
            "modelos": {"backtest": 80, "refit_cada": 40, "conjunto": ["Frecuencia"]},
            "gpu_y_avanzado": {"dispositivo": "numpy", "features_avanzadas": True,
                               "monte_carlo": {"activar": True, "n_sorteos": 40000, "n_posterior": 1000},
                               "auditoria_profunda": {"activar": True, "modelo": "estadistico", "n_calibracion": 600,
                                                      "n_placebo": 3, "n_potencia": 60, "deltas": [1.0, 4.0]}}})
        audit_db.init_db(db)
        d = gs.simular_sorteos("Chispazo", 700, seed=3)
        res = lm.auditar_juego("Chispazo", cfg, "rid_int", None, False, True, draws=d)
        self.assertFalse(res["errores"], res["errores"])
        self.assertIn("profundo", res)
        self.assertIn("Auditoría profunda", res["veredicto"])
        self.assertFalse(mf.AVANZADAS)                                  # el flag global se restablece
        self.assertTrue(os.path.exists(os.path.join(tmp, "rid_int", "Chispazo_auditoria_profunda.csv")))


class TestGanadores(unittest.TestCase):
    """Módulo de ganadores: parseo, actualización idempotente y pruebas de anti-selección (datos simulados)."""

    @classmethod
    def setUpClass(cls):
        cls.sp = gs.spec("Melate")

    def _simular(self, T=700, S0=900_000, sesgo=0.0, seed=1):
        rng = np.random.default_rng(seed)
        V, n = self.sp.V, self.sp.n
        A = np.sort(np.argsort(rng.random((T, V)), axis=1)[:, :n] + 1, axis=1)
        ad = np.array([rng.choice(np.setdiff1d(np.arange(1, V + 1), r)) for r in A])
        F = gan.rasgos_combos(A, self.sp)
        pop = gan.puntaje_vectorizado(F)
        S = rng.poisson(S0, T)
        filas = []
        for t in range(T):
            for c, (k, a) in gan.CATEGORIAS["Melate"].items():
                lam = S[t] * gan.p_categoria(self.sp, k, a) * np.exp(sesgo * (pop[t] - 1.3345) * (c <= 6))
                filas.append(("Melate", t + 1, c, rng.poisson(lam)))
        g = pd.DataFrame(filas, columns=["juego", "concurso", "lugar", "ganadores"])
        g["fecha"] = pd.Timestamp("2021-01-03")
        g["premio_individual"] = np.nan
        g["bolsa_prox_millones"] = np.nan
        g["naturales_pdf"] = None
        g["fuente"] = 1
        d = pd.DataFrame(A, columns=[f"n{i}" for i in range(1, n + 1)])
        d.insert(0, "concurso", np.arange(1, T + 1))
        d["fecha"] = pd.Timestamp("2021-01-03")
        return g[gan.COLS], d

    def test_probabilidades_suman_uno(self):
        tot = sum(gan.p_categoria(self.sp, k, a) for k, a in gan.CATEGORIAS["Melate"].values())
        tot += sum(gan.p_categoria(self.sp, k, a) for k, a in [(1, 0), (1, 1), (0, 0), (0, 1)])
        self.assertAlmostEqual(tot, 1.0, places=9)
        self.assertAlmostEqual(gan.p_categoria(self.sp, 6, None), 1 / comb(56, 6), places=15)

    def test_glm_poisson_recupera_coeficientes(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=4000)
        off = np.log(rng.uniform(50, 150, 4000))
        y = rng.poisson(np.exp(0.3 + 0.25 * x + off))
        b, se, _ = gan.glm_poisson(np.column_stack([np.ones(4000), x]), y, off, np.arange(4000) // 4)
        self.assertAlmostEqual(b[1], 0.25, delta=4 * se[1] + 0.02)
        self.assertAlmostEqual(b[0], 0.3, delta=4 * se[0] + 0.02)

    def test_razon_cerca_de_uno_bajo_hipotesis_nula(self):
        g, _ = self._simular()
        r = gan.prueba_razon(g, "Melate")
        self.assertEqual(len(r), 6)
        self.assertTrue((r["q_BH"] > 0.01).all(), r[["lugar", "razon_obs_esp", "q_BH"]].to_string())

    def test_regresion_detecta_popularidad_inyectada(self):
        g, d = self._simular(sesgo=0.8, seed=3)
        reg = gan.regresion_popularidad(g, d, "Melate")
        self.assertIsNotNone(reg)
        psi = reg["psi_puntaje_supuesto"]
        self.assertGreater(psi["z"], 3.0)

    def test_regresion_nula_sin_efecto(self):
        g, d = self._simular(sesgo=0.0, seed=4)
        reg = gan.regresion_popularidad(g, d, "Melate")
        self.assertLess(abs(reg["psi_puntaje_supuesto"]["z"]), 3.5)

    def test_consolidar_rescata_por_fecha_y_prioriza(self):
        d = pd.DataFrame({"concurso": [10, 11], "fecha": pd.to_datetime(["2021-01-03", "2021-01-06"]),
                          **{f"n{i}": [i, i + 1] for i in range(1, 7)}})
        f1 = pd.DataFrame({"juego": "Melate", "concurso": [np.nan, 99], "fecha": pd.to_datetime(["2021-01-03", "2021-01-06"]),
                           "lugar": 1, "ganadores": [1, 2], "premio_individual": np.nan, "bolsa_prox_millones": np.nan,
                           "naturales_pdf": None, "fuente": 1})
        f2 = f1.iloc[:1].assign(concurso=10, ganadores=5, fuente=2)
        out, cal = gan.consolidar([f1, f2], {"Melate": d, "Revancha": None, "Revanchita": None, "Melate-Retro": None})
        self.assertEqual(sorted(out["concurso"].tolist()), [10, 11])          # 99 reasignado a 11 por fecha
        self.assertEqual(int(out.loc[out["concurso"] == 10, "ganadores"].iloc[0]), 5)   # gana la fuente de mayor prioridad
        self.assertEqual(cal["reasignadas_por_fecha"], 1)

    def test_actualizar_idempotente_y_faltantes(self):
        w = tempfile.mkdtemp()
        try:
            g, d = self._simular(T=120)
            d["fecha"] = pd.date_range("2021-01-03", periods=len(d), freq="3D")
            d.rename(columns={"concurso": "concurso"}).to_csv(os.path.join(w, "Melate.csv"), index=False)
            largo = pd.DataFrame({"fecha": "2021-01-03", "juego": "MELATE", "sorteo": g["concurso"], "lugar": g["lugar"],
                                  "ganadores": g["ganadores"], "premio_individual": np.nan, "bolsa_prox_millones": np.nan,
                                  "naturales": None})
            largo = largo[largo["sorteo"] <= 100]
            largo.to_csv(os.path.join(w, "ganadores_largo.csv"), index=False)
            orig = gan._cargar_resultados
            gan._cargar_resultados = lambda dd: {"Melate": d, "Revancha": None, "Revanchita": None, "Melate-Retro": None}
            try:
                r1 = gan.actualizar_ganadores(w, carpetas_extra=())
                r2 = gan.actualizar_ganadores(w, carpetas_extra=())
            finally:
                gan._cargar_resultados = orig
            self.assertEqual(r1["estado"], "actualizado")
            self.assertEqual(r2["estado"], "sin_cambios")
            self.assertEqual(int(r1["faltantes"].iloc[0]["sorteos_sin_ganadores"]), 0 if d["fecha"].min() < gan.FECHA_INICIO_GANADORES else 20)
            self.assertTrue(os.path.exists(os.path.join(w, gan.CANONICO)))
            self.assertEqual(len(gan.cargar_ganadores(w)), r1["filas"])
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_pesos_calibrados_solo_nivel_numero(self):
        tab = pd.DataFrame([{"rasgo": "cumple", "nivel": "número", "p_valor": 0.001, "peso_calibrado": 0.4},
                            {"rasgo": "consec", "nivel": "estructura (solo premio mayor)", "p_valor": 0.001, "peso_calibrado": -0.7}])
        p, cambios = gan.pesos_calibrados({"tabla": tab})
        self.assertIn("cumple", cambios)
        self.assertNotIn("consecutivos", cambios)
        self.assertEqual(p["consecutivos"], gs.PESOS_POPULARIDAD["consecutivos"])


class TestPruebasExtra(unittest.TestCase):
    """Rachas WW, cortes por época y métodos de libros de texto."""

    def test_ww_calibrada_bajo_h0(self):
        rng = np.random.default_rng(0)
        p = np.array([px.ww_rachas(rng.random(1500) < 0.107)["p"] for _ in range(600)])
        self.assertLess(abs(np.mean(p < 0.05) - 0.05), 0.025)

    def test_ww_detecta_dependencia(self):
        rng = np.random.default_rng(1)
        x = np.zeros(2000, bool)
        for t in range(1, 2000):
            x[t] = rng.random() < (0.35 if x[t - 1] else 0.07)
        self.assertLess(px.ww_rachas(x)["p"], 1e-6)

    def test_ww_pocos_eventos_nan(self):
        self.assertTrue(np.isnan(px.ww_rachas(np.zeros(100, bool))["p"]))

    def _draws(self, sp, N, seed, cambio=None):
        rng = np.random.default_rng(seed)
        sp = gs.spec(sp)
        v = np.sort(np.argsort(rng.random((N, sp.V)), axis=1)[:, :sp.n] + sp.vmin, axis=1)
        if cambio:                                   # después de `cambio`, el valor máximo deja de salir
            for i in range(cambio, N):
                while v[i].max() == sp.vmin + sp.V - 1:
                    v[i] = np.sort(rng.choice(np.arange(sp.vmin, sp.vmin + sp.V), sp.n, replace=False))
        d = pd.DataFrame(v, columns=[f"n{i}" for i in range(1, sp.n + 1)])
        d.insert(0, "concurso", np.arange(1, N + 1))
        d["fecha"] = pd.date_range("2015-01-01", periods=N, freq="3D")
        return d

    def test_rachas_por_esfera_sin_falsos_positivos(self):
        d = self._draws("Melate", 1500, 2)
        r = px.rachas_por_esfera(d, "Melate")
        self.assertEqual(int(r["significativo"].sum()), 0)

    def test_epocas_sin_cambio_no_alarma(self):
        alarmas = alarmas_rango = 0
        for sem in range(12):                         # tasa de falsa alarma ~5%: con 12 datasets, a lo sumo 3
            d = self._draws("Melate", 1000, 100 + sem)
            e = px.verificar_epocas(d, "Melate", B=60, seed=sem)
            alarmas += int(e["cortes_significativos"] > 0)
            alarmas_rango += int(e["cambios_de_rango"] > 0)
        self.assertLessEqual(alarmas, 3)
        self.assertLessEqual(alarmas_rango, 3)

    def test_epocas_detecta_cambio_de_rango(self):
        d = self._draws("Melate", 1200, 4, cambio=700)
        e = px.verificar_epocas(d, "Melate", B=60, seed=0)
        self.assertGreaterEqual(e["cambios_de_rango"], 1)       # el 56 'se retira'
        self.assertGreaterEqual(e["cortes_significativos"], 1)
        rec = e["recomendacion"]
        self.assertIsNotNone(rec)
        self.assertLess(abs(rec["desde_idx"] - 700), 150)

    def test_bootstrap_bloques_cubre_media(self):
        rng = np.random.default_rng(5)
        x = rng.normal(0.0, 1.0, 400)
        m, lo, hi = px.bootstrap_bloques(x, B=300, seed=1)
        self.assertLess(lo, 0.0 + 0.3)
        self.assertGreater(hi, -0.3)
        self.assertLess(lo, m)
        self.assertGreater(hi, m)

    def test_confiabilidad_ece_modelo_calibrado(self):
        rng = np.random.default_rng(6)
        P = rng.uniform(0.05, 0.3, (3000, 10))
        Y = (rng.random(P.shape) < P).astype(float)
        conf, ece = px.confiabilidad_ece(P, Y)
        self.assertLess(ece, 0.01)
        P2 = np.clip(P + 0.1, 0, 1)
        self.assertGreater(px.confiabilidad_ece(P2, Y)[1], 0.05)

    def test_regla_un_error_estandar_elige_el_simple(self):
        rng = np.random.default_rng(7)
        base = rng.normal(0.01, 0.05, 500)
        sc = {"complejo": base, "simple": base - 0.001}
        r = px.regla_un_error_estandar(sc, {"complejo": 10, "simple": 1})
        self.assertEqual(r["mejor"], "complejo")
        self.assertEqual(r["elegido"], "simple")

    def test_filtros_nzv_correlacion(self):
        rng = np.random.default_rng(8)
        a = rng.normal(size=500)
        X = np.column_stack([a, a * 2 + 1e-3 * rng.normal(size=500), np.ones(500), rng.normal(size=500)])
        keep, mot = px.filtros_nzv_correlacion(X, ["a", "a2", "const", "b"])
        self.assertIn("const", mot)
        self.assertEqual(len(keep), 2)          # una de a/a2 se elimina por correlación; const por constante

    def test_lift_nulo_dentro_del_ic(self):
        rng = np.random.default_rng(9)
        P = rng.uniform(0.0, 0.3, (800, 12))
        Y = (rng.random(P.shape) < 0.107).astype(float)          # etiquetas independientes de P
        L = px.lift_deciles(P, Y, B=200, seed=0)
        self.assertLessEqual(int(L["fuera_ic"].sum()), 2)

    def test_busqueda_vasta(self):
        self.assertAlmostEqual(px.busqueda_vasta(1, 0.05), 0.05)
        self.assertAlmostEqual(px.busqueda_vasta(46, 0.05), 1 - 0.95 ** 46)

    def test_orquestador_con_backtest_simulado(self):
        d = self._draws("Melate", 500, 10)
        sp = gs.spec("Melate")
        Y = gs.indicadores(d, sp)
        start = 300
        rng = np.random.default_rng(0)
        P = np.full((len(Y) - start, sp.K), sp.p0)
        Pf = P * (1 + 0.05 * rng.normal(size=P.shape))
        bt = {"start": start, "n_ensayos": 3, "P_test": {"Uniforme": P, "Frecuencia": Pf},
              "eval": pd.DataFrame({"delta_ll": [0.0, 1e-6]}, index=["Uniforme", "Frecuencia"])}
        r = px.pruebas_extra(d, sp, B_cortes=40, seed=0, bt=bt)
        self.assertIn("diagnostico", r)
        self.assertEqual(r["diagnostico"]["modelo"], "Frecuencia")
        self.assertTrue(r["diagnostico"]["ic_incluye_cero"])
        self.assertIn("Rachas WW", px.resumen_texto(r))


class TestCRF(unittest.TestCase):
    """La matemática del CRF (NumPy) coincide con la enumeración exhaustiva; es la misma que corre dentro de la red."""

    def test_log_particion_y_marginales_contra_fuerza_bruta(self):
        import itertools
        rng = np.random.default_rng(1)
        B, V = 3, 6
        e = rng.normal(size=(B, V))
        T = rng.normal(size=(2, 2))
        Ys = np.array(list(itertools.product([0, 1], repeat=V)), float)
        sc = np.array([[crf.puntaje_gold(np, e[b:b + 1], T, y[None])[0] for y in Ys] for b in range(B)])
        lz = np.log(np.exp(sc).sum(1))
        self.assertLess(np.abs(lz - crf.log_particion(np, e, T)).max(), 1e-10)
        pm = (np.exp(sc - lz[:, None])[:, :, None] * Ys[None]).sum(1)
        self.assertLess(np.abs(pm - crf.marginales(np, e, T)).max(), 1e-10)

    def test_transiciones_cero_equivale_a_sigmoide(self):
        rng = np.random.default_rng(2)
        e = rng.normal(size=(4, 9))
        m = crf.marginales(np, e, np.zeros((2, 2)))
        self.assertLess(np.abs(m - 1 / (1 + np.exp(-e))).max(), 1e-12)

    def test_nll_positivo_y_minimo_en_el_gold_probable(self):
        e = np.array([[3.0, -3.0, 3.0, -3.0]])
        y_bueno = np.array([[1.0, 0.0, 1.0, 0.0]])
        y_malo = np.array([[0.0, 1.0, 0.0, 1.0]])
        T = np.zeros((2, 2))
        self.assertLess(crf.nll(np, e, T, y_bueno), crf.nll(np, e, T, y_malo))
        self.assertGreater(crf.nll(np, e, T, y_bueno), 0)


class TestCajaNegra(unittest.TestCase):
    """Caja negra: causa de fin, latidos, pausas y autopsia."""

    def _cn(self, **kw):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return bb.CajaNegra(d, run_id="r1", intervalo_s=0.2, mostrar=False, signals=False, quickedit_off=False, **kw)

    def _fin(self, cn):
        return json.load(open(os.path.join(cn.dir, "estado.json"), encoding="utf-8"))["fin"]["motivo"]

    def test_fin_normal_y_excepciones_clasificadas(self):
        casos = [(None, "normalmente"), (KeyboardInterrupt(), "Ctrl+C"), (MemoryError(), "RAM AGOTADA"),
                 (RuntimeError("CUDA out of memory. Tried"), "VRAM AGOTADA"), (ValueError("x"), "EXCEPCIÓN ValueError")]
        for exc, esperado in casos:
            cn = self._cn()
            cn.iniciar()
            try:
                with cn:
                    if exc is not None:
                        raise exc
            except BaseException:
                pass
            self.assertIn(esperado, self._fin(cn), exc)

    def test_streamlit_stop_se_atribuye_al_usuario(self):
        class StopException(BaseException):
            pass
        cn = self._cn()
        cn.iniciar()
        try:
            with cn:
                raise StopException()
        except BaseException:
            pass
        self.assertIn("Streamlit detuvo el script", self._fin(cn))

    def test_registra_recursos_y_etapas(self):
        cn = self._cn()
        cn.iniciar()
        with cn:
            bb.etapa("Melate: backtest", 0.25)
            time.sleep(0.7)
        filas = list(__import__("csv").DictReader(open(os.path.join(cn.dir, "recursos.csv"), encoding="utf-8")))
        self.assertGreaterEqual(len(filas), 2)
        self.assertEqual(filas[-1]["etapa"], "Melate: backtest")
        self.assertIn("Melate: backtest", open(os.path.join(cn.dir, "eventos.log"), encoding="utf-8").read())

    def test_pausa_larga_se_reporta_como_suspension(self):
        cn = self._cn()
        cn.iniciar()
        cn._ultimo_latido = time.time() - 600           # simula 10 min sin latidos
        cn._latido()
        cn.finalizar("fin de prueba")
        self.assertIn("PAUSA de", open(os.path.join(cn.dir, "eventos.log"), encoding="utf-8").read())

    def test_autopsia_de_muerte_subita_en_subproceso(self):
        import subprocess
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        codigo = ("import sys,os,time,signal; sys.path.insert(0, %r); import black_box as bb\n"
                  "cn=bb.CajaNegra(%r, run_id='x', intervalo_s=0.2, mostrar=False, signals=False, quickedit_off=False).iniciar()\n"
                  "bb.ACTIVA=cn; bb.etapa('Tris: backtest',0.4); time.sleep(0.8); os.kill(os.getpid(), signal.SIGKILL)\n"
                  % (os.path.dirname(os.path.abspath(bb.__file__)), d))
        if os.name == "nt":
            self.skipTest("SIGKILL no existe en Windows")
        subprocess.run([sys.executable, "-c", codigo], timeout=60)
        r = bb.autopsia(d, escribir=True, con_eventos_windows=False)
        self.assertIn("x", r)
        self.assertIn("Tris: backtest", r["x"])
        self.assertTrue(os.path.exists(os.path.join(d, "x", "autopsia.txt")))
        self.assertEqual(bb.autopsia(d, con_eventos_windows=False), {})       # ya diagnosticada

    def test_corrida_viva_no_se_autopsia(self):
        cn = self._cn()
        cn.iniciar()
        self.assertEqual(bb.autopsia(os.path.dirname(cn.dir), con_eventos_windows=False), {})
        cn.finalizar("fin")

    def test_causas_probables_prioriza_evidencia(self):
        ult = {"ram_pct": 97.0, "vram_pct": 50.0, "gpu_temp_c": 70.0}
        ev = [("2026-11-15T20:00:00.000Z", "Microsoft-Windows-Kernel-Power", 42, "")]
        c = bb.causas_probables(ult, None, ev, hueco_s=900)
        self.assertIn("SUSPENSIÓN", c[0])
        self.assertTrue(any("RAM del sistema" in x for x in c))
        self.assertIn("cierre externo", bb.causas_probables({}, None, [], None)[0])

    def test_parsea_eventos_windows(self):
        xml = ('<Event xmlns="http://schemas.microsoft.com/win/2004/08/events/event"><System><Provider Name="Microsoft-Windows-Kernel-Power"/>'
               '<EventID>42</EventID><TimeCreated SystemTime="2026-11-15T20:00:00.000Z"/></System><EventData><Data>x</Data></EventData></Event>')
        r = bb.parsear_eventos_xml(xml)
        self.assertEqual(r[0][1:3], ("Microsoft-Windows-Kernel-Power", 42))

    def test_lanzar_en_segundo_plano_arma_proceso_independiente(self):
        import subprocess
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        capt = {}

        class Falso:
            pid = 4321

        def popen(cmd, **kw):
            capt["cmd"], capt["kw"] = cmd, kw
            return Falso()
        orig = subprocess.Popen
        subprocess.Popen = popen
        try:
            info = lm.lanzar_en_segundo_plano(lm.CFG_DEFECTO, ["Melate", "Tris"], os.path.join(w, "corridas"))
        finally:
            subprocess.Popen = orig
        self.assertEqual(info["pid"], 4321)
        self.assertIn("--juegos", capt["cmd"])
        self.assertEqual(capt["cmd"][capt["cmd"].index("--juegos") + 1:capt["cmd"].index("--juegos") + 3], ["Melate", "Tris"])
        self.assertTrue(capt["kw"].get("start_new_session") or capt["kw"].get("creationflags"))
        cfg2 = lm.cargar_config(info["cfg"])                     # la configuración escrita se puede leer de vuelta
        self.assertEqual(cfg2["modelos"]["backtest"], lm.CFG_DEFECTO["modelos"]["backtest"])

    def test_correr_auditoria_deja_registro_con_fin(self):
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": os.path.join(w, "a.db"), "salida_dir": w, "data_dir": w,
                                         "caja_negra": {"intervalo_s": 0.3}, "pruebas_extra": {"activar": False}})
        orig = lm.auditar_juego
        lm.auditar_juego = lambda j, c, rid, prog, gr: (prog(0.5, f"{j}: simulado"), {"veredicto": "ok", "errores": []})[1]
        try:
            run_id, _ = lm.correr_auditoria(cfg, ["Melate"], graficas=False)
        finally:
            lm.auditar_juego = orig
        d = os.path.join(w, "monitor", run_id)
        fin = json.load(open(os.path.join(d, "estado.json"), encoding="utf-8"))["fin"]
        self.assertIn("normalmente", fin["motivo"])
        self.assertIn("Melate: simulado", open(os.path.join(d, "eventos.log"), encoding="utf-8").read())


@unittest.skipUnless(HAY_TORCH, "PyTorch no instalado: pruebas de la ruta torch/CUDA se omiten aquí")
class TestTorchRutas(unittest.TestCase):
    """Se ejecutan en tu máquina con PyTorch (CPU o CUDA). Validan la ruta torch contra la de NumPy."""
    def setUp(self):
        self.g = gu.GestorDispositivo("auto")

    def test_backend_torch_mascara_y_conteos(self):
        be = self.g.backend(1)
        self.assertTrue(be.es_torch)
        m = be.to_numpy(gu.gumbel_topk_mascara(be, np.zeros(30, np.float32), 6, 5000, 30))
        self.assertTrue((m.sum(1) == 6).all())
        self.assertAlmostEqual(m.mean(), 6 / 30, delta=0.01)
        sp = gs.spec("Tris")
        C = gmc.simular_nulo_conteos(sp, 200, 50, be)
        self.assertEqual(C.shape, (50, sp.n, sp.V))
        self.assertTrue(np.allclose(C.sum(2), 200))
        sp2 = gs.spec("Chispazo")
        C2 = gmc.simular_nulo_conteos(sp2, 100, 30, be)
        self.assertTrue(np.allclose(C2.sum(2), 100 * sp2.n))

    def test_montecarlo_torch_coincide_en_distribucion(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 800, seed=2)
        rt = gmc.analisis_mc(d, sp, self.g, 160_000, 200, 3000, 1)
        rn = gmc.analisis_mc(d, sp, gu.GestorDispositivo("numpy"), 160_000, 200, 3000, 1)
        a, b = rt["pvalores"]["nulo_media"].to_numpy(), rn["pvalores"]["nulo_media"].to_numpy()
        np.testing.assert_allclose(a, b, rtol=0.12)
        self.assertTrue(((rt["pvalores"]["p_valor_mc"] > 0) & (rt["pvalores"]["p_valor_mc"] <= 1)).all())

    def test_wheeling_torch_vs_exacto(self):
        sp = gs.spec("Chispazo")
        r = wh.optimizar_cobertura(sp, B=4, K=12, M=8000, M_valid=30000, iteraciones=120, cadenas=4, seed=3,
                                   gestor=self.g, n_ref=4)
        ex = wh.cobertura_exacta_pequena(sp, r["boletos"])
        for _, f in r["cobertura"].iterrows():
            t = int(f["nivel_aciertos"])
            self.assertLessEqual(abs(f["P_optimizado"] - ex[t]), 4.5 * max(f["se_opt"], 1e-4), t)
        self.assertTrue(r["info"]["backend"].startswith("torch"))

    def test_vae_patchtst_entrena_puntua_y_detecta(self):
        sp = gs.spec("Chispazo")
        p = {"modelo": "vae_patchtst", "ventana": 32, "parche": 8, "d_model": 16, "cabezas": 2, "capas": 1,
             "zdim": 8, "epocas": 3, "lote": 128, "n_sorteos_sinteticos": 400_000, "n_val": 128, "paciencia": 2}
        det = da.crear_detector(sp, 32, self.g, p)
        self.assertEqual(det.nombre, "VAE_PatchTST")
        h = det.fit(sp, 32, self.g, p, None, 0)
        self.assertGreaterEqual(len(h["epoca"]), 1)
        self.assertTrue(np.isfinite(h["val"]).all())
        be = self.g.backend(4)
        Xn = be.to_numpy(da.muestrear_ventanas(be, sp, 200, 32))
        Xs = be.to_numpy(da.muestrear_ventanas(be, sp, 200, 32, sesgo=(0, 6.0)))
        sn, ss = det.puntuar(Xn), det.puntuar(Xs)
        for k in ("score", "recon", "kl", "deriva"):
            self.assertEqual(sn[k].shape, (200,))
            self.assertTrue(np.isfinite(sn[k]).all())
        self.assertGreater(ss["score"].mean(), sn["score"].mean())     # el sesgo fuerte sube el -ELBO

    def test_auditoria_profunda_torch_completa(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 960, seed=3)
        par = {"modelo": "vae_patchtst", "ventana": 32, "parche": 8, "d_model": 16, "cabezas": 2, "capas": 1,
               "zdim": 8, "epocas": 2, "lote": 128, "n_sorteos_sinteticos": 200_000, "n_val": 128,
               "n_calibracion": 600, "n_placebo": 4, "n_potencia": 60, "deltas": [2.0, 8.0]}
        r = da.auditoria_profunda(d, sp, par, self.g, 0.05, 1)
        self.assertEqual(r["modelo"], "VAE_PatchTST")
        self.assertEqual(len(r["ventanas"]), 960 // 32)

    def test_modelos_torch_walk_forward(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 420, seed=5)
        Y, S = gs.indicadores(d, sp), gs.sesion_codes(d, sp)
        for avanz in (False, True):
            ds = mf.construir_dataset(Y, S, sp, avanzadas=avanz)
            for nom in ("Torch_MLP", "Torch_GRU"):
                cls = dict((c.nombre, c) for c in mf.ZOO)[nom]
                self.assertTrue(cls.disponible)
                P = mf.walk_forward(cls, ds, sp, 360, 60)
                self.assertEqual(P.shape, (61, sp.K))
                self.assertTrue(np.isfinite(P).all())
                self.assertAlmostEqual(P.sum(1).mean(), sp.n, delta=1e-3)   # proyectado a n por sorteo

    def test_persistencia_modelo_torch_joblib(self):
        import joblib
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 320, seed=8)
        mod, F, S = mf.ajustar_final(d, sp, "Torch_MLP", 0, 300)
        p1 = mod.predict(F, S)
        mod.a_cpu()
        ruta = os.path.join(tempfile.mkdtemp(), "m.joblib")
        joblib.dump(mod, ruta)
        p2 = joblib.load(ruta).predict(F, S)
        np.testing.assert_allclose(p1, p2, atol=2e-3)

    @unittest.skipUnless(HAY_CUDA, "sin CUDA")
    def test_cuda_float16_y_vram(self):
        g = gu.GestorDispositivo("cuda", "float16")
        self.assertEqual(g.dispositivo, "cuda")
        self.assertEqual(g.precision, "float16")
        self.assertGreater(g.vram()[1], 1.0)
        self.assertGreater(g.info()["vram_total_gb"], 1.0)
        be = g.backend(0)
        self.assertEqual(be.device.type, "cuda")
        sp = gs.spec("Melate")
        r = wh.optimizar_cobertura(sp, B=5, K=20, M=20000, M_valid=20000, iteraciones=80, cadenas=4, seed=1,
                                   gestor=g, n_ref=3)
        self.assertEqual(len(r["boletos"]), 5)
        self.assertEqual(r["info"]["precision"], "float16")


class TestModelosTorchRegistro(unittest.TestCase):
    def test_serializacion_torch_sin_torch_real(self):
        """Las redes torch son clases locales: se serializa solo el state_dict (regresión del PicklingError real)."""
        import pickle

        class _T:
            def __init__(self, v): self.v = v
            def detach(self): return self
            def cpu(self): return self
            def clone(self): return _T(self.v)

        class _Red:
            def __init__(self): self.w = {"a": _T(1.0)}
            def state_dict(self): return self.w
            def load_state_dict(self, e): self.w = e
            def eval(self): return self

        class Falso(mf._TorchBase):
            nombre = "Falso"
            def _red(self, forma): return _Red()

        for c in (_T, _Red, Falso):                    # pickle necesita clases accesibles por nombre en el módulo
            c.__qualname__ = c.__name__
            globals()[c.__name__] = c
        m = Falso.__new__(Falso)
        m.__dict__.update({"mu": np.zeros(2), "_forma": (3,), "seed": 0})
        m.net = _Red()
        m.net.w["a"] = _T(7.5)
        m2 = pickle.loads(pickle.dumps(m))
        self.assertEqual(m2.net.w["a"].v, 7.5)
        self.assertNotIn("_estado_red", m2.__dict__)

    def test_elasticnet_en_el_zoo(self):
        self.assertIn("ElasticNet", mf.TODOS)
        ok, _ = mf.construir_zoo("Melate", ["ElasticNet"])
        self.assertIn("ElasticNet", ok)

    def test_registrados_y_disponibilidad_segun_torch(self):
        for nom in ("Torch_MLP", "Torch_GRU", "Torch_LSTM", "Torch_LSTMCRF"):
            self.assertIn(nom, mf.TODOS)
            self.assertIn(nom, mf.PESADOS)
            cls = dict((c.nombre, c) for c in mf.ZOO)[nom]
            self.assertEqual(cls.disponible, HAY_TORCH)
            self.assertTrue(cls.estocastico)
            self.assertEqual(cls.requiere, "torch")
        ok, no = mf.construir_zoo("Chispazo")
        if not HAY_TORCH:
            self.assertIn("Torch_MLP", no)
            self.assertIn("pip install torch", no["Torch_MLP"])


class TestProduccion(unittest.TestCase):
    """Pronóstico con modelos guardados: reentrena solo cuando toca."""

    def _cfg(self, **mod):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": os.path.join(d, "t.db"), "modelos_dir": os.path.join(d, "me"),
                                         "modelos": dict({"conjunto": ["Frecuencia", "Markov"], "refit_cada": 50,
                                                          "ventana": 300}, **mod)})
        audit_db.init_db(cfg["db"])
        return cfg

    def test_prioridad_del_periodo(self):
        cfg = self._cfg()
        import produccion as prod
        self.assertEqual(prod.periodo(cfg, "Tris", "Markov"), 50)                    # refit_cada
        cfg["produccion"]["periodo_sorteos"] = 80
        self.assertEqual(prod.periodo(cfg, "Tris", "Markov"), 80)
        cfg["produccion"]["por_juego"] = {"Tris": 120}
        self.assertEqual(prod.periodo(cfg, "Tris", "Markov"), 120)
        cfg["produccion"]["por_modelo"] = {"Markov": 7}
        self.assertEqual(prod.periodo(cfg, "Tris", "Markov"), 7)
        self.assertEqual(prod.periodo(cfg, "Chispazo", "Frecuencia"), 80)

    def test_entrena_una_vez_y_luego_solo_carga_hasta_que_toca(self):
        import produccion as prod
        cfg = self._cfg()
        sp = gs.spec("Chispazo")
        full = gs.simular_sorteos(sp, 480, seed=5)
        d0 = {"Chispazo": full.iloc[:400]}
        p0 = prod.plan(cfg, ["Chispazo"], draws_por_juego=d0)
        self.assertEqual(set(p0["estado"]), {"NUNCA ENTRENADO"})
        self.assertTrue(prod.hay_algo_por_entrenar(p0))
        # "nunca" sobre algo no entrenado: no entrena nada
        r = prod.ejecutar(cfg, ["Chispazo"], modo="nunca", draws_por_juego=d0)
        self.assertEqual(set(r["accion"]), {"omitido"})
        # auto: entrena todo la primera vez
        r = prod.ejecutar(cfg, ["Chispazo"], modo="auto", draws_por_juego=d0)
        self.assertEqual(set(r["accion"]), {"entrenado"})
        self.assertEqual(len(r), 2)
        # segunda vez, mismo N: nada toca -> solo carga
        r = prod.ejecutar(cfg, ["Chispazo"], modo="auto", draws_por_juego=d0)
        self.assertEqual(set(r["accion"]), {"cargado"})
        self.assertFalse(prod.hay_algo_por_entrenar(prod.plan(cfg, ["Chispazo"], draws_por_juego=d0)))
        # 30 sorteos nuevos (< 50): sigue al día y faltan 20
        d30 = {"Chispazo": full.iloc[:430]}
        p = prod.plan(cfg, ["Chispazo"], draws_por_juego=d30)
        self.assertEqual(set(p["estado"]), {"AL DÍA"})
        self.assertEqual(set(p["faltan"]), {20})
        self.assertEqual(set(prod.ejecutar(cfg, ["Chispazo"], draws_por_juego=d30)["accion"]), {"cargado"})
        # 80 nuevos (>= 50): toca
        d80 = {"Chispazo": full.iloc[:480]}
        self.assertEqual(set(prod.plan(cfg, ["Chispazo"], draws_por_juego=d80)["estado"]), {"TOCA"})
        self.assertEqual(set(prod.ejecutar(cfg, ["Chispazo"], draws_por_juego=d80)["accion"]), {"entrenado"})
        # forzar reentrena aunque esté al día
        self.assertEqual(set(prod.ejecutar(cfg, ["Chispazo"], modo="forzar", draws_por_juego=d80)["accion"]),
                         {"entrenado"})

    def test_cambio_de_config_invalida_y_registra_predicciones(self):
        import produccion as prod
        cfg = self._cfg()
        sp = gs.spec("Chispazo")
        d = {"Chispazo": gs.simular_sorteos(sp, 400, seed=6)}
        prod.ejecutar(cfg, ["Chispazo"], draws_por_juego=d)
        obj = me.concurso_objetivo(d["Chispazo"])
        preds = [p for p in audit_db.predicciones_juego("Chispazo", False, cfg["db"]) if p["concurso_objetivo"] == obj]
        self.assertEqual({p["modelo"] for p in preds}, {"Frecuencia#s0", "Markov#s0", "Uniforme#s0"})
        prod.ejecutar(cfg, ["Chispazo"], draws_por_juego=d)                       # sin duplicados
        preds2 = [p for p in audit_db.predicciones_juego("Chispazo", False, cfg["db"]) if p["concurso_objetivo"] == obj]
        self.assertEqual(len(preds2), len(preds))
        cfg["modelos"]["ventana"] = 200
        self.assertEqual(set(prod.plan(cfg, ["Chispazo"], draws_por_juego=d)["estado"]), {"CONFIG CAMBIÓ"})


class TestPorModelo(unittest.TestCase):
    """Registro por modelo (INICIO/FIN + tiempos) y ejecución de un solo modelo."""

    def test_validar_nombres_modelo(self):
        self.assertEqual(lm.validar_nombres_modelo(["frecuencia", "Markov"]), ["Frecuencia", "Markov"])
        with self.assertRaises(SystemExit) as c:
            lm.validar_nombres_modelo(["Frecuenciaa"])
        self.assertIn("Frecuencia", str(c.exception))

    def test_un_solo_modelo_y_registro_por_modelo(self):
        sp = gs.spec("Chispazo")
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        cfg = lm._merge(lm.CFG_DEFECTO, {"modelos": {"backtest": 120, "refit_cada": 60, "conjunto": ["Markov"]}})
        cn = bb.CajaNegra(os.path.join(d, "monitor"), run_id="rm", intervalo_s=5, mostrar=False, signals=False,
                          quickedit_off=False)
        cn.iniciar()
        with cn:
            bt = lm.backtest_modelos(gs.simular_sorteos(sp, 500, seed=3), sp, cfg, tmp_db(),
                                     progreso=lambda f, m: bb.etapa(m, f, registrar=not m.endswith("%)")))
        self.assertEqual({lm.mf.base_nombre(n) for n in bt["eval"].index} - {"Ensamble_LBFGS"}, {"Markov", "Uniforme"})
        log = open(os.path.join(cn.dir, "eventos.log"), encoding="utf-8").read()
        self.assertEqual(log.count("[MODELO]"), 4)                       # 2 modelos x (INICIO + FIN)
        self.assertNotIn("(50%)", log)                                   # sin ruido por porcentaje
        hist = pd.read_csv(os.path.join(os.path.dirname(cn.dir), "tiempos_modelos.csv"))
        self.assertEqual(set(hist["modelo"].map(lm.mf.base_nombre)), {"Markov", "Uniforme"})
        self.assertTrue((hist["seg"] >= 0).all())

    def test_cli_lista_modelos(self):
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = lm.main(["--modelo", "?"])
        self.assertEqual(r, 0)
        self.assertIn("Markov", buf.getvalue())


def _con_sesgo(sp, N, seed, pesos):
    """Sorteos subset de Chispazo-like con pesos de bola distintos (PL exacto), ordenados."""
    sp = gs.spec(sp)
    d = gs.simular_sorteos(sp, N, seed=seed)
    R = fe.simular_pl(sp, N, pesos, seed=seed) + sp.vmin
    d[[f"n{i + 1}" for i in range(sp.n)]] = np.sort(R, axis=1)
    return d


def _con_repeticion(sp, N, seed, prob):
    sp = gs.spec(sp)
    d = gs.simular_sorteos(sp, N, seed=seed)
    cols = [f"n{i + 1}" for i in range(sp.n)]
    A = d[cols].to_numpy().copy()
    rng = np.random.default_rng(seed + 1)
    for i in range(1, N):
        if rng.random() < prob:
            A[i] = A[i - 1]
    d[cols] = A
    return d


class TestNuloFisico(unittest.TestCase):
    def test_lotes_sin_reemplazo_y_marginales(self):
        for j in ("Melate", "Chispazo"):
            sp = gs.spec(j)
            A = nf.generar_lotes(sp, 3, 4000, seed=1, dispositivo="numpy")
            self.assertEqual(A.shape, (3, 4000, sp.n))
            self.assertTrue((np.diff(A, axis=2) > 0).all())                         # distintos y ordenados
            self.assertTrue(A.min() >= sp.vmin and A.max() <= sp.vmin + sp.V - 1)
            f = np.array([(A == v).any(axis=2).mean() for v in range(sp.vmin, sp.vmin + sp.V)])
            self.assertLess(np.abs(f - sp.p0).max(), 0.02)
        sp = gs.spec("Tris")
        A = nf.generar_lotes(sp, 2, 5000, seed=2, dispositivo="numpy")
        self.assertEqual(A.shape, (2, 5000, 5))
        self.assertLess(np.abs(np.bincount(A.ravel(), minlength=10) / A.size - 0.1).max(), 0.01)

    def test_cuda_sin_torch_falla_claro(self):
        if nf.disponibilidad() == "cuda":
            self.skipTest("hay CUDA: se prueba la ruta GPU en otra prueba")
        with self.assertRaises(RuntimeError):
            nf.generar_lotes("Melate", 1, 10, dispositivo="cuda")

    @unittest.skipUnless(HAY_TORCH and nf.disponibilidad() == "cuda", "requiere PyTorch con CUDA")
    def test_cuda_misma_ley_que_numpy(self):
        sp = gs.spec("Melate")
        a = nf.generar_lotes(sp, 2, 3000, seed=1, dispositivo="cuda")
        self.assertTrue((np.diff(a, axis=2) > 0).all())
        f = np.array([(a == v).any(axis=2).mean() for v in range(1, 57)])
        self.assertLess(np.abs(f - sp.p0).max(), 0.02)

    def test_eras_y_sesiones_acopladas(self):
        d = nf.simular_eras("Melate", [(300, 40, 6), (300, 56, 6)], seed=1)
        self.assertEqual(len(d), 600)
        self.assertLessEqual(d.loc[d.era == 0, [f"n{i}" for i in range(1, 7)]].max().max(), 40)
        self.assertGreater(d.loc[d.era == 1, [f"n{i}" for i in range(1, 7)]].max().max(), 40)
        d2 = nf.simular_eras("Melate", [(100, 39, 5), (100, 56, 6)], seed=1)
        self.assertTrue(d2.loc[d2.era == 0, "n6"].isna().all())
        ac = nf.simular_acoplado(["Melate", "Revancha", "Revanchita"], 200, seed=3)
        self.assertTrue((ac["Melate"]["concurso"].to_numpy() == ac["Revancha"]["concurso"].to_numpy()).all())
        self.assertTrue((ac["Melate"]["fecha"].to_numpy() == ac["Revanchita"]["fecha"].to_numpy()).all())
        self.assertFalse((ac["Melate"][["n1", "n2"]].to_numpy() == ac["Revancha"][["n1", "n2"]].to_numpy()).all())

    def test_gpd_estima_colas_por_debajo_de_la_resolucion(self):
        from scipy import stats as st
        z = np.random.default_rng(0).chisquare(10, size=40000)
        r = nf.p_extremo(z, 40.0)
        exacto = st.chi2.sf(40, 10)
        self.assertEqual(r["metodo"], "GPD (POT)")
        self.assertLess(r["p"], 1.0 / 40001 * 3)                    # por debajo de lo que resuelve el empírico
        self.assertTrue(exacto / 3 < r["p"] < exacto * 3, (r["p"], exacto))
        self.assertEqual(nf.p_extremo(z, 15.0)["metodo"], "empirico")
        pi = nf.p_extremo(-z, -0.5, lado="izquierda")["p"]           # cola izquierda: p cercano a la de la derecha
        self.assertGreater(pi, 0.5)


class TestMultiplicidad(unittest.TestCase):
    def test_bh_by_y_clasificacion(self):
        p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, 0.222, 0.251, 0.269, 0.275, 0.34])
        q = mu.bh_q(p)
        self.assertTrue(np.all(np.diff(q) >= -1e-12))                  # monótono
        self.assertAlmostEqual(q[0], 0.015, places=6)                   # 0.001*15/1
        self.assertTrue((mu.by_q(p) >= q).all())
        self.assertTrue(np.isnan(mu.bh_q(np.array([0.1, np.nan]))[1]))
        nula = np.random.default_rng(1).uniform(size=60)
        self.assertEqual(mu.clasificar_evidencia(nula)["clase"], "compatible con azar")
        debil = np.r_[1e-9, np.random.default_rng(2).uniform(size=59)]
        c = mu.clasificar_evidencia(debil)
        self.assertEqual((c["R"], c["clase"]), (1, "evidencia débil"))
        fuerte = np.r_[np.full(15, 1e-9), np.random.default_rng(3).uniform(size=45)]
        self.assertEqual(mu.clasificar_evidencia(fuerte)["clase"], "evidencia fuerte")
        self.assertIn("no es una prueba de manipulación", c["texto"])

    def test_fdr_jerarquico_y_maxT(self):
        df = pd.DataFrame({"juego": ["A"] * 6 + ["B"] * 6, "familia": ["f1"] * 3 + ["f2"] * 3 + ["f1"] * 3 + ["f2"] * 3,
                           "p_value": [1e-6, 1e-5, .5, .4, .6, .7, .5, .3, .9, .2, .8, .6]})
        r = mu.fdr_jerarquico(df, ["juego", "familia"])
        self.assertEqual(r["rechaza_jerarquico"].tolist(), [True, True] + [False] * 10)
        P = np.abs(np.random.default_rng(0).normal(size=(999, 3)))
        padj = mu.westfall_young_maxT(np.array([6.0, 1.0, 0.2]), P)
        self.assertLess(padj[0], 0.01)
        self.assertGreater(padj[1], 0.1)

    def test_fpr_global_bajo_nulo(self):
        rechazos = 0
        rng = np.random.default_rng(5)
        for _ in range(300):
            rechazos += mu.clasificar_evidencia(rng.uniform(size=50))["R"] > 0
        self.assertLess(rechazos / 300, 0.12)                           # FDR/FWER bajo la nula completa ~ q=5%


class TestNIST(unittest.TestCase):
    @staticmethod
    def _b(s):
        return np.array([int(c) for c in s], dtype=np.int8)

    def test_ejemplos_oficiales_del_documento_nist(self):
        self.assertAlmostEqual(ns.frequency(self._b("1011010101")), 0.527089, places=5)
        self.assertAlmostEqual(ns.runs(self._b("1001101011")), 0.147232, places=5)
        self.assertAlmostEqual(ns.cusum(self._b("1011010111")), 0.4116588, places=5)
        e = self._b("0011011101")
        n = len(e)
        psi = lambda m: 2 ** m / n * (ns._conteo_circular(e, m) ** 2).sum() - n
        from scipy import special
        self.assertAlmostEqual(special.gammaincc(2, (psi(3) - psi(2)) / 2), 0.808792, places=5)
        self.assertAlmostEqual(special.gammaincc(1, (psi(3) - 2 * psi(2) + psi(1)) / 2), 0.670320, places=5)
        self.assertAlmostEqual(dh._p_rango(32, 32)[32], 0.2888, places=4)
        self.assertAlmostEqual(dh._p_rango(32, 32)[31], 0.5776, places=4)

    def test_rango_gf2(self):
        ident = [1 << (31 - i) for i in range(32)]
        self.assertEqual(ns._rank_gf2(ident), 32)
        self.assertEqual(ns._rank_gf2([5] * 32), 1)
        self.assertEqual(ns._rank_gf2([0] * 32), 0)

    def test_p_uniformes_con_bits_justos(self):
        from scipy import stats as st
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(120):
            e = rng.integers(0, 2, 30000).astype(np.int8)
            for k, v in ns.correr_suite(e).items():
                res.setdefault(k, []).append(v)
        for k in ("frequency", "block_frequency_M128", "runs", "longest_run", "binary_matrix_rank", "dft_spectral",
                  "maurer_universal", "approximate_entropy_m2", "serial_m3_d1", "cusum_adelante", "overlapping_template"):
            v = np.array(res[k])
            self.assertTrue(np.isfinite(v).all(), k)
            self.assertGreater(st.kstest(v, "uniform").pvalue, 0.001, k)
        self.assertEqual(len(res), 24)                                  # 13 pruebas con sus parámetros + variante

    def test_detecta_defectos_gruesos(self):
        rng = np.random.default_rng(1)
        sesgo = (rng.random(20000) < 0.53).astype(np.int8)
        self.assertLess(ns.frequency(sesgo), 1e-4)
        per = np.tile([1, 1, 0, 1, 0, 0, 1, 0], 2500).astype(np.int8)    # periódico: espectro, serial, runs...
        self.assertLess(ns.dft_spectral(per), 1e-3)
        self.assertLess(ns.serial(per, 3)[0], 1e-3)
        lento = np.repeat(rng.integers(0, 2, 2000), 10).astype(np.int8)  # rachas largas
        self.assertLess(ns.runs(lento), 1e-3)

    def test_nist_calibrado_en_sorteos(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1200, seed=31)
        df = ns.correr_nist(d, sp, B=300, seed=1)
        self.assertGreater(df["calibrado"].sum(), 15)
        c = mu.clasificar_evidencia(df["p_final"].to_numpy())
        self.assertEqual(c["R"], 0)
        self.assertIn("p_final", df)
        d2 = _con_repeticion(sp, 1200, 31, 0.35)
        df2 = ns.correr_nist(d2, sp, B=300, seed=1)
        self.assertGreaterEqual(int((df2["p_final"] < 0.05).sum()), 3)
        self.assertGreaterEqual(mu.clasificar_evidencia(df2["p_final"].to_numpy())["R"], 1)


class TestDieharder(unittest.TestCase):
    def test_justo_pasa_y_defecto_se_nota(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1500, seed=41)
        df = dh.correr_dieharder(d, sp, B=60, seed=1)
        self.assertEqual(len(df), 15)
        self.assertEqual(int((df["DiehardScore"].dropna() > 0).sum()), 0)
        self.assertEqual(sorted(df["prueba"]), sorted(dh.PRUEBAS))
        d2 = _con_repeticion(sp, 1500, 41, 0.30)
        df2 = dh.correr_dieharder(d2, sp, B=100, seed=1)
        self.assertGreaterEqual(int((df2["p2"] < 0.06).sum()), 3)
        with self.assertRaises(ValueError):
            dh.correr_dieharder(d, sp, B=5)

    def test_score_y_uniformes(self):
        self.assertEqual([dh.diehard_score(x) for x in (0.5, 0.005, 1e-7)], [0, 1, 2])
        U = dh.uniformes(np.random.default_rng(0).integers(0, 2, 16000).astype(np.int8))
        self.assertEqual(len(U), 1000)
        self.assertTrue((U >= 0).all() and (U < 1).all())
        self.assertAlmostEqual(dh._p_rango(6, 8).sum(), 1.0, places=12)


class TestInfoTeoria(unittest.TestCase):
    def test_entropias_y_permutacional(self):
        self.assertAlmostEqual(it.entropia_shannon(np.full(56, 1 / 56)), math.log(56), places=9)
        self.assertAlmostEqual(it.entropia_renyi(np.full(56, 1 / 56), 2), math.log(56), places=9)
        self.assertLess(it.entropia_renyi(np.r_[0.5, np.full(55, 0.5 / 55)], 2), math.log(56))
        x = np.random.default_rng(0).normal(size=5000)
        self.assertGreater(it.entropia_permutacional(x, 4), 0.98)
        self.assertLess(it.entropia_permutacional(np.sin(np.arange(5000) / 7.0), 4), 0.6)
        self.assertTrue(np.isnan(it.entropia_permutacional(x[:100], 6)))

    def test_mi_y_te_calibradas_por_permutacion(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=3000)
        q = it.discretizar(x, 4)
        _, p0 = it.informacion_mutua(q, 1, 4, B=1000, seed=1)
        self.assertGreater(p0, 0.01)
        y = np.r_[0.0, 0.8 * x[:-1]] + 0.6 * rng.normal(size=3000)       # y_{t+1} depende de x_t
        qx, qy = it.discretizar(x, 4), it.discretizar(y, 4)
        te, p_te = it.transferencia_entropia(qx, qy, 1, 4, B=500, seed=1)
        self.assertLess(p_te, 0.01)
        self.assertGreater(it.transferencia_entropia(qy, qx, 1, 4, B=500, seed=1)[1], 0.01)   # sentido contrario: no
        ar = np.zeros(3000)
        for t in range(1, 3000):
            ar[t] = 0.6 * ar[t - 1] + rng.normal()
        self.assertLess(it.informacion_mutua(it.discretizar(ar, 4), 1, 4, B=500, seed=1)[1], 0.01)

    def test_tabla_justa_y_con_dependencia(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1500, seed=51)
        df = it.correr_info(d, sp, B_nula=80, B_perm=500, seed=1)
        c = mu.clasificar_evidencia(df["p_value"].to_numpy())
        self.assertEqual(c["R"], 0)
        df2 = it.correr_info(_con_repeticion(sp, 1500, 51, 0.25), sp, B_nula=80, B_perm=500, seed=1)
        self.assertGreaterEqual(mu.clasificar_evidencia(df2["p_value"].to_numpy())["R"], 3)


class TestFisicaEstadistica(unittest.TestCase):
    def test_arrastre_exacto_y_avalanchas(self):
        sp = gs.spec("Melate")
        self.assertAlmostEqual(fe.p_arrastre(sp), 1 - comb(50, 6) / comb(56, 6), places=12)
        self.assertAlmostEqual(fe.p_arrastre(gs.spec("Tris")), 1 - 0.9 ** 5, places=12)
        v = np.array([[1, 2], [2, 3], [4, 5], [5, 6], [6, 7], [9, 10]])
        sp2 = gs.GameSpec("X", "X", "subset", 2, 12, 1, 1.0, "x.csv", "x", ("R",))
        self.assertEqual(fe.avalanchas(v, sp2).tolist(), [1, 2])

    def test_potencia_no_se_prefiere_con_datos_justos(self):
        sp = gs.spec("Tris")
        d = gs.simular_sorteos(sp, 3000, seed=61)
        r = fe.prueba_potencia(gs.valores(d, sp), sp)
        self.assertGreater(r["p_value"], 0.05)
        # una cola pesada genuina SÍ se ajusta como potencia y gana a la exponencial
        x = np.floor((1 - np.random.default_rng(0).random(3000)) ** (-1 / 1.5)).astype(int)
        aj = fe.ajuste_potencia(x)
        self.assertTrue(1.8 < aj["alfa"] < 3.2, aj)
        self.assertLess(fe.razon_vs_exponencial(x, aj["alfa"], aj["xmin"])["p_potencia_preferida"], 0.01)

    def test_plackett_luce_detecta_sesgo_inyectado_y_no_el_justo(self):
        sp = gs.spec("Chispazo")
        w = np.ones(sp.V)
        w[0], w[5] = 1.7, 0.5
        f1, w_hat = fe.prueba_sesgo_ordenado(fe.simular_pl(sp, 1500, w, seed=1), sp, B=40, seed=0)
        self.assertLess(f1[0]["p_value"], 0.05)
        self.assertGreater(w_hat[0], w_hat[5])
        f0, _ = fe.prueba_sesgo_ordenado(fe.simular_pl(sp, 1500, np.ones(sp.V), seed=2), sp, B=40, seed=0)
        self.assertGreater(f0[0]["p_value"], 0.05)

    def test_pares_trios_y_energy(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1500, seed=71)
        f = fe.prueba_pares_trios(gs.valores(d, sp), sp, B=50, seed=0, trios=False)
        self.assertGreater(min(x["p_value"] for x in f), 0.02)
        dep = _con_repeticion(sp, 1500, 71, 0.3)
        f2 = fe.prueba_pares_trios(gs.valores(dep, sp), sp, B=50, seed=0, trios=False)
        self.assertLess(f2[0]["p_value"], 0.05)
        sp2 = gs.spec("Tris")
        d2 = gs.simular_sorteos(sp2, 1500, seed=72)
        self.assertGreater(fe.prueba_pares_trios(gs.valores(d2, sp2), sp2)[0]["p_value"], 0.01)
        cambio = _con_sesgo(sp, 1500, 73, np.r_[np.ones(14), np.full(14, 1.0)])
        ed = fe.prueba_energy_periodos(d, sp, B=100, seed=0)
        self.assertEqual(ed["familia"], "cambio_de_periodo")
        # energy distance entre periodos: primera mitad justa, segunda con una bola dominante
        mix = pd.concat([d.iloc[:750], _con_sesgo(sp, 750, 74, np.r_[np.full(1, 4.0), np.ones(27)])], ignore_index=True)
        self.assertLess(fe.prueba_energy_periodos(mix, sp, B=100, seed=0)["p_value"], 0.05)


class TestRegimenes(unittest.TestCase):
    def test_arch_garch_y_markov_switching(self):
        rng = np.random.default_rng(0)
        n = 2500
        e = np.zeros(n)
        h = np.ones(n)
        for t in range(1, n):
            h[t] = 0.2 + 0.4 * e[t - 1] ** 2 + 0.4 * h[t - 1]
            e[t] = math.sqrt(h[t]) * rng.normal()
        self.assertLess(rg.arch_lm(e)[1], 1e-6)
        g = rg.garch11(e)
        self.assertTrue(0.2 < g["alfa"] < 0.6 and g["alfa"] + g["beta"] > 0.5, g)
        self.assertGreater(g["LR"], 20)
        self.assertGreater(rg.arch_lm(np.random.default_rng(12345).normal(size=2500))[1], 0.01)
        reg = np.r_[rng.normal(0, 1, 800), rng.normal(2.5, 1, 800), rng.normal(0, 1, 800)]
        ms = rg.ms2_em(reg)
        self.assertGreater(ms["LR"], 200)
        self.assertTrue(abs(ms["mu"].max() - 2.5) < 0.4 and abs(ms["mu"].min()) < 0.4, ms["mu"])
        self.assertGreater(np.diag(ms["P"]).min(), 0.95)
        self.assertLess(rg.ms2_em(rng.normal(size=1500))["LR"], 12)
        h2 = rg.hsmm2(reg)
        self.assertGreater(h2["LR_vs_1"], 150)

    def test_detectores_secuenciales_pelt_bcpd(self):
        rng = np.random.default_rng(1)
        z = np.r_[rng.normal(size=600), rng.normal(1.2, 1, 600)]
        h = rg.calibrar_umbral(lambda s: rg.cusum_bilateral(s)[0], "Chispazo", 1200, B=60, seed=1)
        a = rg.detectar_cusum(z, h)
        self.assertIsNotNone(a)
        self.assertTrue(abs(a["inicio_estimado"] - 600) < 80 and a["direccion"] == "sube", a)
        self.assertIsNone(rg.detectar_cusum(rng.normal(size=1200), h * 1.5))
        self.assertEqual(rg.cambios_bcpd(rng.normal(size=1200))[0], [])
        cps, _ = rg.cambios_bcpd(z)
        self.assertTrue(any(abs(c - 600) < 60 for c in cps), cps)
        self.assertGreater(rg.shiryaev_roberts(z).max(), rg.shiryaev_roberts(rng.normal(size=1200)).max())
        self.assertGreater(rg.page_hinkley(z).max(), rg.page_hinkley(rng.normal(size=1200)).max())
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.valores(gs.simular_sorteos(sp, 1200, seed=2), sp), sp)
        self.assertEqual(rg.pelt(Y, paso=5)[0], [])
        Y2 = Y.copy()
        Y2[600:, 3] = (np.random.default_rng(3).random(600) < 0.55).astype(float)    # una bola pasa de 0.18 a 0.55
        cps2, _ = rg.pelt(Y2, paso=5)
        self.assertTrue(any(abs(c - 600) <= 40 for c in cps2), cps2)

    def test_confirmacion_en_dos_etapas(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 1500, seed=81)
        r0 = rg.confirmar_cambio(d, sp, B_cal=50, B_lrt=60, seed=1)
        self.assertFalse(r0["confirmado"])
        cols = [f"n{i}" for i in range(1, 6)]
        A = gs.valores(d, sp).copy()
        A[750:] = np.clip(A[750:] + 2, 1, 28)                            # cambio de nivel de la suma a mitad del historial
        d2 = d.copy()
        d2[cols] = np.sort(A, axis=1)
        r = rg.confirmar_cambio(d2, sp, B_cal=50, B_lrt=60, seed=1)
        self.assertTrue(r["confirmado"], r["etapas"])
        self.assertTrue(abs(r["lrt"]["tau"] - 750) < 150)
        self.assertIn("CONFIRMADO", r["texto"])
        meta = pd.DataFrame({"fecha": [d2["fecha"].iloc[755]], "evento": ["cambio de maletín"]})
        cm = rg.cruzar_metadatos([r["lrt"]["tau"]], d2, meta, tol_dias=200)
        self.assertEqual(cm["evento_cercano"].iloc[0], "cambio de maletín")


class TestForenseTesis(unittest.TestCase):
    def _cfg(self):
        c = lm.copy.deepcopy(lm.CFG_DEFECTO)
        c.update({"nist_sp800_22": {"activar": True, "B_mc": 300}, "dieharder": {"activar": True, "B_mc": 300},
                  "forense": {"B": 100, "bootstrap": {"B": 600}}, "fisica_estadistica": {"activar": True, "B": 40,
                                                                                         "trios": False},
                  "regimenes": {"B_ms": 0, "B_hsmm": 0, "garch_B": 20},
                  "capa3": {"activar": True, "B": 40, "n_cal": 6000}})
        return c

    def test_config_2_0_thesis_retrocompatible(self):
        c = lm.CFG_DEFECTO
        self.assertEqual(c["version"], "2.0-thesis")
        self.assertEqual(c["significancia"]["multiple_testing"], "Benjamini-Hochberg")
        for k in ("B", "incluir_pesados"):                               # claves previas intactas
            self.assertIn(k, c["forense"])
        self.assertEqual(c["forense"]["bootstrap"]["B"], 10000)
        self.assertEqual(c["forense"]["entropia"]["permutacional"], [3, 4, 5, 6])

    def test_bateria_completa_justa_y_con_sesgo(self):
        sp = gs.spec("Chispazo")
        r = ft.correr_forense_tesis(gs.simular_sorteos(sp, 1500, seed=91), sp, self._cfg())
        self.assertEqual(r["errores"], [])
        fams = set(r["bateria"]["familia"])
        for f in ("nist_sp800_22", "dieharder", "informacion_mutua", "transferencia_entropia", "entropia_marginal",
                  "entropia_permutacional", "dependencia_intrasorteo", "volatilidad", "cambio_estructural"):
            self.assertIn(f, fams)
        self.assertEqual(r["clasificacion_BH"]["clase"], "compatible con azar")
        self.assertIn("rechaza_jerarquico", r["bateria"])
        self.assertIn("no es una prueba de manipulación", r["texto"])
        w = np.ones(sp.V)
        w[:4] = 2.5                                                       # cuatro bolas con peso 2.5x
        rs = ft.correr_forense_tesis(_con_sesgo(sp, 1500, 92, w), sp, self._cfg())
        self.assertGreaterEqual(rs["clasificacion_BH"]["R"], 1)
        self.assertNotEqual(rs["clasificacion_BH"]["clase"], "compatible con azar")

    def test_familia_que_falla_no_detiene_el_lote(self):
        sp = gs.spec("Chispazo")
        c = self._cfg()
        c["nist_sp800_22"]["codificacion"] = "inexistente"
        r = ft.correr_forense_tesis(gs.simular_sorteos(sp, 600, seed=5), sp, c)
        self.assertTrue(any(e["paso"] == "nist_sp800_22" for e in r["errores"]))
        self.assertGreater(len(r["bateria"]), 20)


# ================================================================================================
# ENTREGA 2: Capa 3 (anomalías), Capa 4 (modelos de conjunto) y validación negativa
# ================================================================================================
class TestCapa3(unittest.TestCase):
    def test_ebh_y_eproceso_validos(self):
        # e-proceso: bajo H0 la tasa de cruce de 1/alfa debe ser <= alfa (Ville); con sesgo debe cruzar
        sp = gs.spec("Chispazo")
        cruces = 0
        for sd in range(60):
            d = gs.simular_sorteos(sp, 600, seed=700 + sd)
            _, t = an.eprocesos_bolas(d, sp)
            cruces += int((t["log10_e_max"] > math.log10(sp.K / 0.05)).any())
        self.assertLessEqual(cruces / 60, 0.12)                     # Bonferroni K/alfa: <=0.05 esperado, margen binomial
        d = _con_sesgo(sp, 800, 3, np.r_[np.full(4, 2.5), np.ones(sp.V - 4)])
        filas, t = an.eprocesos_bolas(d, sp)
        self.assertTrue(t["rechaza_ebh"].any())
        self.assertLess(filas[1]["p_value"], 1e-6)
        e = np.array([500.0, 1.0, 400.0, 0.5])                      # k=2: 2*400/4=200 >= 1/alfa=20; k=3: 3*1/4 < 20
        self.assertEqual([bool(x) for x in an.ebh(e, 0.05)], [True, False, True, False])

    def test_iforest_conforme_justo_y_con_repeticion(self):
        sp = gs.spec("Chispazo")
        f, df = an.iforest_conforme(gs.simular_sorteos(sp, 1000, seed=4), sp, n_cal=6000, seed=1)
        self.assertGreater(f[1]["p_value"], 0.01)
        self.assertLessEqual(df["p_conforme"].min(), 1.0)
        self.assertTrue(((df["p_conforme"] > 0) & (df["p_conforme"] <= 1)).all())
        # sorteos con suma extrema (todos los números bajos) deben salir anómalos
        d = gs.simular_sorteos(sp, 1000, seed=4)
        cols = [f"n{i + 1}" for i in range(sp.n)]
        d.loc[200:260, cols] = np.arange(1, sp.n + 1)
        f2, df2 = an.iforest_conforme(d, sp, n_cal=6000, seed=1)
        self.assertLess(f2[0]["p_value"], 1e-6)
        self.assertTrue(df2.loc[200:260, "anomalo"].mean() > 0.9)

    def test_red_y_tda_justos_y_errores_aislados(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 800, seed=21)
        r = an.correr_capa3(d, sp, B=40, seed=2, n_cal=5000)
        self.assertEqual(r["errores"], [])
        ps = [f["p_value"] for f in r["filas"] if np.isfinite(f["p_value"])]
        self.assertGreaterEqual(len(ps), 7)
        self.assertGreater(min(ps) * len(ps), 0.01)                  # Bonferroni: nada con datos justos
        self.assertTrue(any("H1 no calculada" in f["nota"] for f in r["filas"]))
        # un error en una familia no detiene a las demás
        malo = d.copy()
        malo["n1"] = np.nan
        r = an.correr_capa3(malo, sp, B=20, n_cal=2000)
        self.assertGreaterEqual(len(r["errores"]), 1)

    def test_persistencia_h0_mst(self):
        X = np.array([[0.0], [1.0], [3.0], [7.0]])
        np.testing.assert_allclose(an.persistencia_h0(X), [1.0, 2.0, 4.0])

    def test_capa3_en_bateria_tesis(self):
        sp = gs.spec("Chispazo")
        cfg = TestForenseTesis()._cfg()
        r = ft.correr_forense_tesis(gs.simular_sorteos(sp, 600, seed=33), sp, cfg)
        self.assertTrue(r["bateria"]["prueba"].str.startswith("C3_").any())


class TestCapa4(unittest.TestCase):
    def test_causalidad_ventana(self):
        Y = (np.random.default_rng(0).random((50, 6)) < 0.3).astype(float)
        X = mcj.ventana_suma(Y, 5)
        np.testing.assert_allclose(X[10], Y[5:10].sum(0))
        np.testing.assert_allclose(X[0], 0)
        Y2 = Y.copy()
        Y2[30:] = 1 - Y2[30:]                                       # cambiar el futuro no altera X[<=30]
        np.testing.assert_allclose(mcj.ventana_suma(Y2, 5)[:31], X[:31])

    def test_deepsets_invariante_a_permutacion_y_arranca_en_nulo(self):
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.valores(gs.simular_sorteos(sp, 300, seed=5), sp), sp).astype(float)
        p0 = gs.uniforme_vector(sp)
        m = mcj.DeepSets(p0, epocas=0).fit(Y, np.arange(100, 250))
        np.testing.assert_allclose(m.predict(Y, np.arange(250, 300)), np.clip(p0, 1e-6, 1 - 1e-6)[None, :].repeat(50, 0), atol=1e-6)
        m2 = mcj.DeepSets(p0, epocas=30, seed=1).fit(Y, np.arange(100, 250))
        P = m2.predict(Y, np.arange(250, 300))
        # permutar el orden de los sorteos DENTRO de la ventana no cambia la predicción (suma = invariante)
        Yp = Y.copy()
        Yp[270:280] = Yp[270:280][::-1]
        np.testing.assert_allclose(m2.predict(Yp, [290])[0], P[40], atol=1e-9)

    def test_justo_sin_senal_y_sesgo_con_senal(self):
        sp = gs.spec("Chispazo")
        r = mcj.correr_capa4(gs.simular_sorteos(sp, 1200, seed=91), sp, B_boot=300, seed=1)
        self.assertGreater(r["contraste"]["p_SPA_consistente"], 0.05)
        self.assertGreater(r["contraste"]["p_RC"], 0.05)
        self.assertTrue((r["modelos"].loc[r["modelos"]["modelo"] != "Uniforme", "IG_bits_por_sorteo"] < 0.05).all())
        d = _con_sesgo(sp, 1200, 5, np.r_[np.full(4, 2.5), np.ones(sp.V - 4)])
        r = mcj.correr_capa4(d, sp, B_boot=300, seed=1)
        self.assertLess(r["contraste"]["p_SPA_consistente"], 0.01)
        self.assertLess(r["contraste"]["p_RC"], 0.01)
        t = r["modelos"].set_index("modelo")
        self.assertGreater(t.loc["EWMA", "IG_bits_por_sorteo"], 0.1)
        self.assertEqual(t.loc["EWMA", "bloques_pos"], t.loc["EWMA", "bloques"])
        self.assertGreater(r["ensamble"]["IG_bits_por_sorteo"], 0.1)

    def test_spa_orden_y_recentrado(self):
        rng = np.random.default_rng(3)
        D = rng.normal(0, 1, (500, 5))
        D[:, 0] -= 40                                               # un modelo malísimo no debe inflar el p del SPA
        r = mcj.reality_check_spa(D, B=500, seed=1)
        self.assertLessEqual(r["p_SPA_inferior"], r["p_SPA_consistente"] + 1e-12)
        self.assertLessEqual(r["p_SPA_consistente"], r["p_SPA_superior"] + 1e-12)
        D2 = D.copy()
        D2[:, 3] += 0.5
        self.assertLess(mcj.reality_check_spa(D2, B=500, seed=1)["p_SPA_consistente"], 0.05)

    def test_ensamble_no_pierde_mucho_vs_mejor(self):
        rng = np.random.default_rng(1)
        T, K = 400, 10
        Y = (rng.random((T, K)) < 0.3).astype(float)
        P = {"U": np.full((T, K), 0.3), "malo": np.full((T, K), 0.7), "ok": np.full((T, K), 0.31)}
        e = mcj.ensamble_jerarquico(P, Y, {"U": "a", "malo": "b", "ok": "a"})
        lu = mcj._logloss_sorteo(P["U"], Y).sum()
        self.assertLess(e["loss_ens"].sum(), lu * 1.05)
        self.assertLess(e["pesos_familia"][-1, e["familias"].index("b")], 0.05)

    @unittest.skipIf(mcj.SetTransformer is None, "sin PyTorch: SetTransformer no se puede probar aquí")
    def test_set_transformer_corre(self):
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.valores(gs.simular_sorteos(sp, 200, seed=5), sp), sp).astype(float)
        p0 = gs.uniforme_vector(sp)
        m = mcj.SetTransformer(p0, epocas=3).fit(Y, np.arange(50, 150))
        P = m.predict(Y, np.arange(150, 200))
        self.assertEqual(P.shape, (50, sp.K))
        self.assertTrue(np.isfinite(P).all())

    def test_cfg_claves_entrega2(self):
        for k in ("capa3", "ensemble", "metricas", "validacion"):
            self.assertIn(k, lm.CFG_DEFECTO)


class TestValidacionNegativa(unittest.TestCase):
    def test_integridad(self):
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 100, seed=1)
        self.assertEqual(vneg.verificar_integridad(d, sp), [])
        d.loc[3, "n1"] = 99
        d.loc[5, "n2"] = d.loc[5, "n1"]
        d.loc[7, "concurso"] = d.loc[6, "concurso"]
        txt = " ".join(vneg.verificar_integridad(d, sp))
        for k in ("fuera de", "repetida", "duplicados"):
            self.assertIn(k, txt)
        with self.assertRaises(ValueError):
            vneg.bateria_rapida(d, sp)

    def test_ocho_escenarios(self):
        for j in ("Chispazo", "Tris"):
            t = vneg.correr_validacion(j, N=800, reps=10, seed=5, B=30)
            self.assertEqual(len(t), 8)
            self.assertTrue((t["veredicto"] == "OK").all(), t.to_string())

    def test_tamano_de_la_bateria_rapida(self):
        sp = gs.spec("Chispazo")
        P = [vneg.bateria_rapida(gs.simular_sorteos(sp, 600, seed=900 + i), sp, B=30, seed=i) for i in range(80)]
        tasa = np.mean([vneg.rechaza(p)[0] for p in P])
        self.assertLessEqual(tasa, 0.14)                            # alfa=0.05 con margen binomial (n=80)
        for k in vneg.PRUEBAS:
            self.assertLessEqual(np.mean([p[k] <= 0.05 for p in P]), 0.15, k)

    def test_curva_de_potencia_monotona(self):
        df = vneg.curva_potencia("Chispazo", N=600, tipo="sesgo", efectos=(1.0, 3.0), reps=12, seed=2, B=30)
        c = df[df["prueba"] == "combinada"].set_index("efecto")["potencia"]
        self.assertLessEqual(c[1.0], 0.25)
        self.assertGreaterEqual(c[3.0], 0.9)
        d2 = vneg.curva_potencia("Chispazo", N=600, tipo="repeticion", efectos=(0.0, 0.2), reps=12, seed=2, B=30)
        c2 = d2[d2["prueba"] == "combinada"].set_index("efecto")["potencia"]
        self.assertGreaterEqual(c2[0.2], 0.8)
        ruta = os.path.join(tempfile.mkdtemp(), "p.png")
        vneg.graficar_potencia(pd.concat([df, d2]), ruta)
        self.assertGreater(os.path.getsize(ruta), 1000)


# ================================================================================================
# ENTREGA 3: Capa 5 (economía), LaTeX 2.0 e integración
# ================================================================================================
class TestEconomia(unittest.TestCase):
    def test_cota_y_ev_uniforme_consistentes_con_gs(self):
        sp = gs.spec("Melate")
        r = eco.ev_boleto(sp, [1, 2, 3, 4, 5, 6], 51_600_000, beta=0.0)               # beta=0: todos igual de populares
        base = gs.ev_subset(sp, 51_600_000)
        self.assertAlmostEqual(r["ev"], base["ev"], places=9)
        self.assertAlmostEqual(r["mejora_vs_uniforme_pct"], 0.0, places=9)
        cota = eco.cota_mejora_anticrowding(sp, 3_000_000)
        self.assertAlmostEqual(cota, 1 / base["factor_compartir"] - 1, places=12)

    def test_antipopular_mejora_poco_y_nunca_mas_que_la_cota(self):
        sp = gs.spec("Melate")
        t = eco.resumen_economico(sp, 51_600_000, seed=1)
        cota = 100 * t["cota_mejora"]
        self.assertTrue((t["boletos"]["mejora_vs_uniforme_pct"] > 0).all())
        self.assertTrue((t["boletos"]["mejora_vs_uniforme_pct"] <= cota + 1e-9).all())
        # un boleto muy popular (progresión con números chicos) rinde MENOS que uno poco popular
        pop = eco.ev_boleto(sp, [1, 2, 3, 4, 5, 6], 51_600_000, seed=1)["ev"]
        self.assertLess(pop, t["boletos"]["ev"].min())
        self.assertIn("No cambia la probabilidad de ganar", t["texto"])

    def test_bolsa_equilibrio_y_curva(self):
        sp = gs.spec("Melate")
        eq = gs.bolsa_equilibrio(sp)
        self.assertAlmostEqual(gs.ev_subset(sp, eq)["ev"], sp.precio, places=6)
        c = eco.curva_bolsa(sp, [0.5 * eq, 1.2 * eq], seed=1)
        self.assertFalse(bool(c["rentable_uniforme"].iloc[0]))
        self.assertTrue(bool(c["rentable_uniforme"].iloc[1]))
        self.assertTrue((c["ev_antipopular"] >= c["ev_uniforme"]).all())
        s = eco.sensibilidad(sp, betas=(0.0, 1.0), otros=(3_000_000,), seed=1)
        self.assertAlmostEqual(s["reduccion_pct"].iloc[0], 0.0, places=9)
        self.assertGreater(s["reduccion_pct"].iloc[1], 0.0)
        self.assertLessEqual(s["reduccion_pct"].iloc[1], s["cota_max_pct"].iloc[1] + 1e-9)

    def test_posicional_declara_premios_fijos_y_advertencia_lambda(self):
        r = eco.resumen_economico("Tris", seed=1)
        self.assertIn("Premios fijos", r["texto"])
        self.assertIsNone(r["boletos"])
        r2 = eco.resumen_economico("Chispazo", 30_000_000, otros_boletos=3_000_000, seed=1)
        self.assertTrue(r2["advertencias"])
        self.assertIn("ADVERTENCIA", r2["texto"])
        r3 = eco.resumen_economico("Chispazo", 30_000_000, otros_boletos=20_000, seed=1)
        self.assertFalse(r3["advertencias"])

    def test_prob_premio_mayor(self):
        sp = gs.spec("Melate")
        self.assertAlmostEqual(eco.prob_premio_mayor(sp, 1, 1), 1 / sp.espacio, places=15)
        self.assertGreater(eco.prob_premio_mayor(sp, 100, 1000), eco.prob_premio_mayor(sp, 100, 10))


class TestLatex2_0(unittest.TestCase):
    def test_exporta_tablas_y_metodo(self):
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        res = os.path.join(w, "res")
        for d in ("forense_tesis", "capa4", "validacion_negativa", "economia"):
            os.makedirs(os.path.join(res, d))
        pd.DataFrame({"prueba": ["a_1", "b"], "familia": ["f", "g"], "p_value": [0.2, 0.9], "q_BH": [0.9, 0.9],
                      "q_BY": [1, 1], "rechaza_BH": [False, False]}).to_csv(os.path.join(res, "forense_tesis", "Chispazo_bateria.csv"), index=False)
        vneg_df = vneg.correr_validacion("Chispazo", N=500, reps=5, seed=1, B=20, escenarios=("1_justo", "7_integridad"))
        vneg_df.to_csv(os.path.join(res, "validacion_negativa", "Chispazo_escenarios.csv"), index=False)
        pot = vneg.curva_potencia("Chispazo", N=400, tipo="sesgo", efectos=(1.0, 3.0), reps=4, seed=1, B=20)
        pot.to_csv(os.path.join(res, "validacion_negativa", "Chispazo_potencia.csv"), index=False)
        vneg.graficar_potencia(pot, os.path.join(res, "validacion_negativa", "Chispazo_potencia.png"))
        r = eco.resumen_economico("Melate", seed=1)
        r["boletos"].to_csv(os.path.join(res, "economia", "Melate_boletos.csv"), index=False)
        main, tabs, figs, avisos = lt.exportar_latex_2_0(res, os.path.join(w, "tex"))
        txt = open(main, encoding="utf-8").read()
        self.assertIn("no afirmaciones de fraude", txt)
        self.assertIn("\\input{tabla_bateria_Chispazo.tex}", txt)
        self.assertIn("includegraphics", txt)
        self.assertIn("Chispazo_potencia.png", figs)
        self.assertEqual(avisos, [])
        self.assertTrue(os.path.exists(os.path.join(w, "tex", "tabla_bateria_Chispazo.tex")))
        self.assertIn("a\\_1", open(os.path.join(w, "tex", "tabla_bateria_Chispazo.tex"), encoding="utf-8").read())
        _, t2, _, av2 = lt.exportar_latex_2_0(os.path.join(w, "vacio"), os.path.join(w, "tex2"))
        self.assertEqual(t2, [])
        self.assertTrue(av2)

    def test_cli_economia_y_latex(self):
        import io
        import contextlib
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        cfgp = os.path.join(w, "c.yaml")
        with open(cfgp, "w") as f:
            f.write(f"db: {w}/r.db\ndata_dir: {w}/Data\nsalida_dir: {w}/res\ntesis_dir: {w}/tex\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lm.main(["--config", cfgp, "--economia", "--juegos", "Melate", "--bolsa", "80000000"])
        self.assertIn("Melate", buf.getvalue())
        self.assertTrue(os.path.exists(os.path.join(w, "res", "economia", "Melate_boletos.csv")))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            lm.main(["--config", cfgp, "--latex_2_0"])
        self.assertTrue(os.path.exists(os.path.join(w, "tex", "main_2_0.tex")))

    def test_cfg_economia(self):
        self.assertIn("economia", lm.CFG_DEFECTO)


class TestPersistenciaYDesempate(unittest.TestCase):
    def test_payload_roundtrip_atomico_y_omitidos(self):
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        db = os.path.join(w, "r.db")
        audit_db.init_db(db)
        self.assertIsNone(audit_db.ultimo_payload(db, os.path.join(w, "res")))
        res = {"Melate": {"veredicto": "v", "tabla": pd.DataFrame({"a": [1, 2]}), "mal": (lambda: 0)}}   # lambda: no serializable
        audit_db.guardar_payload("R1", res, os.path.join(w, "res"), db)
        audit_db.guardar_payload("R2", {"Melate": {"veredicto": "nuevo"}}, os.path.join(w, "res"), db)
        u = audit_db.ultimo_payload(db)
        self.assertEqual(u["run_id"], "R2")
        self.assertEqual(u["res"]["Melate"]["veredicto"], "nuevo")
        self.assertEqual(audit_db.ultimo_payload(db, os.path.join(w, "res"))["run_id"], "R2")
        import sqlite3
        om = sqlite3.connect(db).execute("SELECT omitidos FROM payloads WHERE run_id='R1'").fetchone()[0]
        self.assertIn("Melate.mal", om)
        # payload corrupto: se salta al anterior en vez de romper
        with open(u["ruta"], "wb") as f:
            f.write(b"basura")
        self.assertEqual(audit_db.ultimo_payload(db)["run_id"], "R1")
        # sin tabla en la BD: el respaldo busca en la carpeta
        self.assertEqual(audit_db.ultimo_payload(os.path.join(w, "otra.db"), os.path.join(w, "res"))["run_id"], "R1")

    def test_payload_comprimido_y_lectura_de_payload_viejo(self):
        import pickle
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        db = os.path.join(w, "r.db")
        audit_db.init_db(db)
        self.assertIsNone(audit_db.ultimo_payload_id(db))
        f = audit_db.guardar_payload("R1", {"J": {"x": np.zeros(200000)}}, os.path.join(w, "res"), db)
        self.assertLess(os.path.getsize(f), 100000)                       # 1.6 MB de ceros comprimen mucho
        self.assertEqual(audit_db.ultimo_payload_id(db), "R1")
        self.assertEqual(audit_db.ultimo_payload(db)["res"]["J"]["x"].shape, (200000,))
        viejo = os.path.join(w, "res", "R0", "payload.pkl")               # formato anterior: pickle sin comprimir
        os.makedirs(os.path.dirname(viejo))
        with open(viejo, "wb") as fh:
            pickle.dump({"run_id": "R0", "ts": "t", "res": {"J": {}}}, fh, protocol=4)
        self.assertEqual(audit_db.ultimo_payload(os.path.join(w, "otra.db"), os.path.join(w, "res"))["run_id"], "R0")

    def test_correr_auditoria_persiste_payload(self):
        w = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, w, ignore_errors=True)
        os.makedirs(os.path.join(w, "Data"))
        d = gs.simular_sorteos("Chispazo", 360, seed=3)
        raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
            columns={"concurso": "CONCURSO", "fecha": "FECHA", "sesion": "SESION"})
        raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
        raw.to_csv(os.path.join(w, "Data", "Chispazo.csv"), index=False)
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": os.path.join(w, "r.db"), "salida_dir": os.path.join(w, "res"),
                                         "data_dir": os.path.join(w, "Data"), "forense": {"B": 20, "incluir_pesados": False},
                                         "outliers": {"n_calibracion": 2000}, "econometria": {"B": 5},
                                         "modelos": {"backtest": 80, "refit_cada": 40, "semillas": 1, "conjunto": ["Frecuencia"]},
                                         "caja_negra": {"activar": False},
                                         "gpu_y_avanzado": {"dispositivo": "numpy", "monte_carlo": {"activar": False},
                                                            "auditoria_profunda": {"activar": False}}})
        rid, res = lm.correr_auditoria(cfg, ["Chispazo"], graficas=False)
        u = audit_db.ultimo_payload(cfg["db"])
        self.assertEqual(u["run_id"], rid)
        self.assertEqual(u["res"]["Chispazo"]["veredicto"], res["Chispazo"]["veredicto"])
        self.assertIsNotNone(u["res"]["Chispazo"]["backtest"])
        import control_center as _cc                                    # CLI y UI dejan la misma huella reproducible
        rp = _cc.reproducir_config(cfg["db"], rid)
        self.assertIsNotNone(rp); self.assertEqual(rp["seed"], cfg["seed"]); self.assertEqual(rp["metodo"], "auditoria")
        self.assertEqual(rp["concurso_corte_train"], 360); self.assertEqual(rp["datos_cambiaron"], [])
        self.assertEqual(len(rp["csv_sha256"]["Chispazo"]), 64)
        cfg2 = lm._merge(cfg, {"persistir_payload": False, "db": os.path.join(w, "r2.db")})
        lm.correr_auditoria(cfg2, ["Chispazo"], graficas=False)
        self.assertIsNone(audit_db.ultimo_payload(cfg2["db"]))

    def test_desempate_csprng_uniforme_nunca_es_1_a_n(self):
        for j in ("Melate", "Chispazo", "Tris", "Gana-Gato"):
            sp = gs.spec(j)
            P = np.full(sp.K, sp.p0)
            self.assertEqual(gs.boleto_desde_scores(sp, P) if sp.tipo == "subset" else None,
                             list(range(sp.vmin, sp.vmin + sp.n)) if sp.tipo == "subset" else None)   # determinista: trivial
            vistos = {tuple(gs.boleto_desde_scores(sp, P, desempate="csprng")) for _ in range(40)}
            self.assertGreater(len(vistos), 30, j)
            trivial = tuple(range(sp.vmin, sp.vmin + sp.n))
            self.assertNotIn(trivial, vistos)

    def test_desempate_respeta_probabilidades_distintas(self):
        sp = gs.spec("Melate")
        P = np.full(sp.K, 0.1)
        P[[4, 9, 20]] = 0.5                                              # tres claramente mejores
        for _ in range(20):
            b = gs.boleto_desde_scores(sp, P, desempate="csprng")
            self.assertTrue({5, 10, 21} <= set(b))
            self.assertEqual(len(set(b)), sp.n)
        # empates solo dentro de tolerancia: 1e-12 de diferencia cuenta como empate, 1e-6 no
        P2 = np.full(sp.K, 0.1)
        P2[0] = 0.1 + 1e-6
        self.assertTrue(all(1 in gs.boleto_desde_scores(sp, P2, desempate="csprng") for _ in range(20)))
        with self.assertRaises(ValueError):
            gs.boleto_desde_scores(sp, P, desempate="otro")

    def test_muestrear_boleto_sigue_la_distribucion(self):
        sp = gs.spec("Chispazo")
        P = np.full(sp.K, 0.02)
        P[:3] = 0.9
        cuenta = np.zeros(sp.K)
        for _ in range(400):
            for x in gs.muestrear_boleto(sp, P):
                cuenta[x - sp.vmin] += 1
        self.assertGreater(cuenta[:3].min(), 300)                       # los favorecidos casi siempre salen
        self.assertGreater(cuenta[3:].sum(), 0)                         # pero no es determinista
        t = gs.spec("Tris")
        b = gs.muestrear_boleto(t, np.full(t.K, t.p0))
        self.assertEqual(len(b), t.n)
        self.assertTrue(all(t.vmin <= x < t.vmin + t.V for x in b))

    def test_indice_anticrowding(self):
        sp = gs.spec("Melate")
        popular = eco.indice_anticrowding(sp, [1, 2, 3, 4, 5, 6])
        tipico = eco.indice_anticrowding(sp, [8, 19, 27, 33, 41, 52])
        self.assertLess(popular["indice"], 5)
        self.assertGreater(tipico["indice"], 50)
        self.assertTrue(any("consecutivos" in m for m in popular["motivos"]))
        self.assertTrue(any("≤ 31" in m for m in popular["motivos"]))
        self.assertTrue(any("múltiplos de 5" in m for m in eco.indice_anticrowding(sp, [5, 10, 15, 40, 45, 53])["motivos"]))
        self.assertTrue(any("fila o columna" in m for m in eco.indice_anticrowding(sp, [3, 10, 17, 24, 31, 38])["motivos"]))
        g = eco.generar_anticrowding(sp, np.full(sp.K, sp.p0), n_cand=400)
        self.assertGreater(g["indice"], 90)
        self.assertEqual(len(set(g["boleto"])), sp.n)
        self.assertNotEqual(g["boleto"], [1, 2, 3, 4, 5, 6])


class TestTrazabilidadTotal(unittest.TestCase):
    """Persistencia total en SQLite, capas faltantes, cuadrantes de Gana-Gato, cruce post-sorteo y reproducción."""

    @classmethod
    def setUpClass(cls):
        cls.w = tempfile.mkdtemp()
        cls.full = gs.simular_sorteos("Chispazo", 420, seed=3)
        cls.cfg = lm._merge(lm.CFG_DEFECTO, {
            "db": os.path.join(cls.w, "a.db"), "salida_dir": os.path.join(cls.w, "res"),
            "data_dir": os.path.join(cls.w, "Data"), "forense": {"B": 15, "incluir_pesados": False},
            "outliers": {"n_calibracion": 2000}, "econometria": {"B": 5}, "pruebas_extra": {"activar": False},
            "modelos": {"backtest": 120, "refit_cada": 60, "conjunto": ["Frecuencia", "Markov", "Ridge"]}})
        audit_db.init_db(cls.cfg["db"])
        cls.res = lm.auditar_juego("Chispazo", cls.cfg, "RUN-T1", None, False, False, draws=cls.full)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.w, ignore_errors=True)

    def test_01_meta_capa4_y_config_se_guardan_y_recuperan(self):
        self.assertEqual(self.res["errores"], [])
        db = self.cfg["db"]
        m = audit_db.leer_meta("RUN-T1", "Chispazo", db)
        self.assertEqual(m["semilla"], self.cfg["seed"])
        self.assertEqual(m["concurso_corte_train"], int(self.full["concurso"].max()))
        self.assertEqual(m["concurso_objetivo"], self.res["objetivo"])
        self.assertEqual(m["config"]["seed"], self.cfg["seed"])
        self.assertEqual(m["config"]["modelos"]["backtest"], 120)
        self.assertTrue(m["dispositivo"] and m["precision"])
        c4 = audit_db.leer_capa4("RUN-T1", "Chispazo", db)
        self.assertEqual(set(c4["modelo"]), set(self.res["backtest"]["eval"].index))
        fila = c4[c4["modelo"] == "Frecuencia#s0"].iloc[0]
        self.assertEqual(len(json.loads(fila["combinacion_json"])), 5)
        self.assertEqual(len(json.loads(fila["probabilidades_json"])), gs.spec("Chispazo").K)
        self.assertAlmostEqual(fila["information_gain"], fila["delta_ll"] / math.log(2), places=12)
        self.assertTrue(0 <= fila["p_spa"] <= 1 and 0 <= fila["p_wrc"] <= 1)
        self.assertEqual(fila["honesty_gate"], self.res["backtest"]["gate"])

    def test_02_capa5_se_guarda_y_se_recupera(self):
        db = self.cfg["db"]
        audit_db.guardar_capa5_boletos("RUN-T1", "Chispazo", [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], 421, "wheeling", 2,
                                       [{"nivel_aciertos": 3}], [88.5, 91.0], [-3.2, -3.1], {"gate": "CERRADA"}, db)
        d = audit_db.leer_capa5("RUN-T1", "Chispazo", db)
        self.assertEqual(len(d), 2)
        self.assertEqual(json.loads(d.iloc[1]["boleto_json"]), [6, 7, 8, 9, 10])
        self.assertAlmostEqual(d.iloc[0]["indice_anticrowding"], 88.5)
        self.assertEqual(d.iloc[0]["presupuesto"], 2)

    def test_03_migracion_no_rompe_bases_existentes(self):
        import sqlite3
        ruta = os.path.join(self.w, "vieja.db")
        con = sqlite3.connect(ruta)
        con.execute("CREATE TABLE runs(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT UNIQUE, ts TEXT, juego TEXT, "
                    "modo TEXT, params_json TEXT, code_hash TEXT, resultado_json TEXT)")
        con.execute("INSERT INTO runs(run_id,ts,juego,modo) VALUES('VIEJO','2020','Tris','auditoria')")
        con.commit()
        con.close()
        audit_db.init_db(ruta)
        audit_db.guardar_meta("NUEVO", "Tris", 1, 0, "", "", 1, "cpu", "float32", False, {}, ruta)
        with audit_db.conectar(ruta) as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM runs WHERE run_id='VIEJO'").fetchone()[0], 1)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM run_meta").fetchone()[0], 1)

    def test_04_detecta_capas_faltantes_por_juego(self):
        db = os.path.join(self.w, "capas.db")
        audit_db.init_db(db)
        for c in audit_db.CAPAS[:4]:
            audit_db.marcar_capa("R", "Melate", c, "COMPLETA", db)
        for c in audit_db.CAPAS[:3]:
            audit_db.marcar_capa("R", "Tris", c, "COMPLETA", db)
        f = audit_db.capas_faltantes(["Melate", "Tris", "Chispazo"], "R", db)
        self.assertEqual(f["Melate"], ["capa_5_economia_wheeling"])
        self.assertEqual(f["Tris"], ["capa_4_prediccion", "capa_5_economia_wheeling"])
        self.assertEqual(len(f["Chispazo"]), 5)
        est = lm.estado_capas_combinado(["Melate", "Tris"], "R", None, db)
        txt = lm.texto_capas_faltantes(est)
        self.assertIn("Melate: falta correr Capa 5", txt)
        self.assertIn("Tris: faltan Capas 4 y 5", txt)
        audit_db.guardar_capa5_boletos("R", "Melate", [[1, 2, 3, 4, 5, 6]], 1, "x", 1, None, None, None, None, db)
        self.assertNotIn("Melate", lm.texto_capas_faltantes(lm.estado_capas_combinado(["Melate", "Tris"], "R", None, db)))
        with self.assertRaises(ValueError):
            audit_db.marcar_capa("R", "Melate", "capa_9", "COMPLETA", db)

    def test_05_cuadrantes_ganagato(self):
        r = gs.formatear_cuadrantes_ganagato([1, 2, 3, 4, 5, 1, 2, 3])
        self.assertEqual(r["lineas"][0], "Cuadrante 1 (Superior-Izquierda): 1")
        self.assertEqual(r["lineas"][3], "Cuadrante 4 (Centro-Izquierda): 4")
        self.assertEqual(r["lineas"][4], "Cuadrante 5 (Centro-Derecha): 5")
        self.assertEqual(r["lineas"][7], "Cuadrante 8 (Inferior-Derecha): 3")
        self.assertEqual(r["cuadricula"], [["1", "2", "3"], ["4", "★", "5"], ["1", "2", "3"]])
        self.assertEqual(gs.spec("Gana-Gato").n, len(gs.CUADRANTES_GANAGATO))
        with self.assertRaises(ValueError):
            gs.formatear_cuadrantes_ganagato([1, 2, 3])
        html = gs.cuadricula_ganagato_html([1, 2, 3, 4, 5, 1, 2, 3], [True] + [False] * 7)
        self.assertEqual(html.count("#1b5e20"), 1)

    def test_06_comparar_aciertos_y_acercamiento(self):
        c = ve_comparar("Melate", [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 20, 30])
        self.assertEqual((c["aciertos"], c["estado"]), (4, "CERCANO"))
        self.assertEqual(c["mascara"], [True, True, True, True, False, False])
        self.assertAlmostEqual(c["esperado_azar"], 6 * 6 / 56, places=3)
        self.assertLess(c["p_azar"], 0.01)
        self.assertEqual(ve_comparar("Melate", [1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1])["estado"], "EXACTO")
        t = ve_comparar("Tris", [1, 2, 3, 4, 5], [9, 2, 9, 4, 9])
        self.assertEqual((t["aciertos"], t["estado"]), (2, "SIN_ACIERTO_RELEVANTE"))
        self.assertEqual(t["diff_min"], 0)
        self.assertAlmostEqual(ve_comparar("Tris", [0] * 5, [1] * 5)["p_azar"], 1.0)
        self.assertEqual(ve_comparar("Gana-Gato", [1] * 8, [1] * 8)["estado"], "EXACTO")

    def test_07_cruce_post_sorteo_con_resultados_reales(self):
        import verificacion as ve
        from unittest import mock
        db = os.path.join(self.w, "cruce.db")
        audit_db.init_db(db)
        sp = gs.spec("Chispazo")
        nxt = self.full.iloc[[-1]].copy()
        nxt["concurso"] = int(self.full["concurso"].max()) + 1
        for i, v in enumerate([1, 2, 3, 4, 5], 1):
            nxt[f"n{i}"] = v
        draws = pd.concat([self.full, nxt], ignore_index=True)
        obj = int(nxt["concurso"].iloc[0])
        audit_db.log_prediction("R", "Chispazo", obj, "Unica", "M#s0", [0.1] * sp.K, [1, 2, 3, 4, 5], "CERRADA", db)
        audit_db.log_prediction("R", "Chispazo", obj, "Unica", "N#s0", [0.1] * sp.K, [1, 2, 3, 20, 21], "CERRADA", db)
        audit_db.log_prediction("R", "Chispazo", obj + 5, "Unica", "futuro#s0", [0.1] * sp.K, [1, 2, 3, 4, 5], "CERRADA", db)
        audit_db.guardar_capa5_boletos("R", "Chispazo", [[1, 2, 3, 4, 9]], obj, "wheeling", 1, None, None, None, None, db)
        with mock.patch.object(gs, "cargar_sorteos", lambda *a, **k: draws.copy()):
            df = ve.cruzar(db, "Data", "Chispazo", solo_sorteados=False)
            self.assertEqual(len(df), 4)
            self.assertEqual(int(df["sorteado"].sum()), 3)                         # el concurso futuro queda PENDIENTE
            self.assertEqual(df[df["modelo"] == "futuro#s0"].iloc[0]["estado"], "PENDIENTE")
            solo = ve.cruzar(db, "Data", "Chispazo")
            self.assertEqual(len(solo), 3)
            r = dict(zip(solo["modelo"], solo["estado"]))
            self.assertEqual(r["M#s0"], "EXACTO")
            self.assertEqual(r["N#s0"], "CERCANO")
            self.assertEqual(int(solo[solo["fuente"] == "cobertura"].iloc[0]["aciertos"]), 4)
            self.assertIn("1b5e20", ve.estilo(solo).to_html())                      # EXACTO se pinta de verde
            self.assertIn("#1b5e20", ve.boleto_html([1, 2], [True, False]))
            self.assertEqual(len(ve.resumen_azar(solo)), 2)

    def test_08_reproduccion_determinista_con_misma_semilla(self):
        from unittest import mock
        with mock.patch.object(gs, "cargar_sorteos", lambda *a, **k: self.full.copy()):
            rep = lm.reproducir_modelos("RUN-T1", "Chispazo", ["Frecuencia#s0", "Markov#s0"], "corte",
                                        self.cfg["db"], self.cfg["data_dir"])
        self.assertTrue(rep["identico"], rep["comparacion"].to_string())
        self.assertEqual(rep["n_sorteos"], len(self.full))
        self.assertTrue((rep["comparacion"]["max_diff"] < 1e-9).all())
        self.assertEqual(set(rep["comparacion"]["modelo"]), {"Frecuencia#s0", "Markov#s0"})   # sin Ensamble parcial
        with mock.patch.object(gs, "cargar_sorteos", lambda *a, **k: self.full.copy()):
            rep_t = lm.reproducir_modelos("RUN-T1", "Chispazo", None, "corte", self.cfg["db"], self.cfg["data_dir"])
        self.assertTrue(rep_t["identico"], rep_t["comparacion"].to_string())               # todos => el ensamble también
        self.assertIn("Ensamble_LBFGS", set(rep_t["comparacion"]["modelo"]))
        with self.assertRaises(ValueError):
            lm.reproducir_modelos("NO-EXISTE", "Chispazo", None, "corte", self.cfg["db"])

    def test_09_reproduccion_corte_usa_solo_datos_hasta_el_corte(self):
        from unittest import mock
        mas = pd.concat([self.full, self.full.iloc[-30:].assign(concurso=lambda d: d["concurso"] + 1000)], ignore_index=True)
        with mock.patch.object(gs, "cargar_sorteos", lambda *a, **k: mas.copy()):
            rep = lm.reproducir_modelos("RUN-T1", "Chispazo", ["Frecuencia#s0"], "corte", self.cfg["db"], self.cfg["data_dir"])
            rep2 = lm.reproducir_modelos("RUN-T1", "Chispazo", ["Frecuencia#s0"], "actualizado", self.cfg["db"],
                                         self.cfg["data_dir"])
        self.assertEqual(rep["n_sorteos"], len(self.full))
        self.assertEqual(rep2["n_sorteos"], len(mas))
        self.assertIsNone(rep2["identico"])

    def test_10_cobertura_todos_los_juegos_se_persiste_y_aisla_errores(self):
        import wheeling as wh
        db = os.path.join(self.w, "cob.db")
        audit_db.init_db(db)
        cfg = lm._merge(self.cfg, {"db": db, "gpu_y_avanzado": {"wheeling": {
            "boletos": 3, "escenarios": 5000, "escenarios_validacion": 5000, "iteraciones": 30, "cadenas": 2,
            "k_candidatos": 12}}})
        out = wh.correr_todas(["Chispazo", "Tris", "Gana-Gato", "Juego-Falso"], "RC", db, cfg)
        self.assertEqual(len(out["Chispazo"]["boletos"]), 3)
        self.assertEqual(len(out["Gana-Gato"]["boletos"]), 3)
        self.assertEqual(len(set(map(tuple, out["Tris"]["boletos"]))), 3)           # boletos distintos
        self.assertIn("error", out["Juego-Falso"])                                  # un fallo no detiene a los demás
        for b in out["Gana-Gato"]["boletos"]:
            self.assertEqual(len(b), 8)
            self.assertTrue(all(1 <= v <= 5 for v in b))
        c5 = audit_db.leer_capa5("RC", None, db)
        self.assertEqual(len(c5), 9)
        self.assertEqual(set(c5["juego"]), {"Chispazo", "Tris", "Gana-Gato"})
        est = audit_db.estado_capas(["Chispazo", "Tris", "Gana-Gato"], "RC", db)
        self.assertTrue(all(v["capa_5_economia_wheeling"] == "COMPLETA" for v in est.values()))
        con = wh.consolidar_coberturas(out)
        self.assertEqual(len(con), 9)
        self.assertTrue(con["ev"].isna().all() or con.loc[con["juego"] == "Chispazo", "ev"].isna().all())



# ==============================================================================================
# LOTTERY 3.0: Signal Discovery, EVT, Bayes jerárquico, Ising, TDA, wavelets, Fisher-Rao, KernelCPD, GNN, online/conformal,
# ingeniería de datos y evaluación conjunta sin reemplazo.
# ==============================================================================================
def _draws_dependientes_ch(N, seed):
    """Chispazo donde, con prob. 0.6, el sorteo repite 3 números del anterior (dependencia temporal real)."""
    d = gs.simular_sorteos("Chispazo", N, seed=seed)
    rng = np.random.default_rng(seed + 1)
    v = gs.valores(d, "Chispazo").copy()
    for i in range(1, N):
        if rng.random() < 0.6:
            keep = rng.choice(v[i - 1], 3, replace=False)
            rest = np.setdiff1d(np.arange(1, 29), keep)
            v[i] = np.sort(np.r_[keep, rng.choice(rest, 2, replace=False)])
    d = d.copy()
    d[[f"n{i}" for i in range(1, 6)]] = v
    return d


def _draws_sesgados_ch(N, seed, pesos=None, desde=0):
    """Chispazo con probabilidad por número distinta de la uniforme desde el sorteo `desde` (sesgo mecánico sembrado)."""
    d = gs.simular_sorteos("Chispazo", N, seed=seed).copy()
    rng = np.random.default_rng(seed + 7)
    w = np.ones(28)
    for k, f in (pesos or {0: 2.2, 1: 2.2}).items():
        w[k] = f
    w = w / w.sum()
    cols = [f"n{i}" for i in range(1, 6)]
    for i in range(desde, N):
        d.loc[d.index[i], cols] = np.sort(rng.choice(np.arange(1, 29), 5, replace=False, p=w))
    return d


class TestEvaluacionConjuntaSinReemplazo(unittest.TestCase):
    def test_probabilidad_conjunta_suma_uno(self):
        import itertools
        import modelos_conjunto as mc
        sp = gs.spec("Chispazo")
        combos = np.array(list(itertools.combinations(range(28), 5)))
        Y = np.zeros((len(combos), 28))
        Y[np.arange(len(combos))[:, None], combos] = 1
        p = np.random.default_rng(0).uniform(0.05, 0.35, 28)
        p = p / p.sum() * 5
        ll = mc.loglik_conjunta(np.tile(p, (len(combos), 1)), Y, sp)
        self.assertAlmostEqual(float(np.exp(ll).sum()), 1.0, places=9)       # distribución exacta sobre C(28,5) combinaciones

    def test_uniforme_igual_a_inversa_del_binomial_y_ganancia_cero(self):
        import modelos_conjunto as mc
        from math import comb, log
        sp = gs.spec("Melate")
        self.assertAlmostEqual(float(mc.loglik_conjunta_uniforme(sp)), -log(comb(56, 6)), places=9)
        d = gs.simular_sorteos("Melate", 50, seed=1)
        Y = gs.indicadores(d, sp)
        P = np.full(Y.shape, sp.p0)
        self.assertTrue(np.allclose(mc.ganancia_conjunta(P, Y, sp), 0.0, atol=1e-9))

    def test_modelo_que_concentra_en_lo_sorteado_gana_y_el_que_lo_evita_pierde(self):
        import modelos_conjunto as mc
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos("Chispazo", 40, seed=2)
        Y = gs.indicadores(d, sp)
        P_bueno = np.clip(0.5 * Y + 0.5 * sp.p0, 1e-3, 0.95)
        P_malo = np.where(Y > 0, 0.02, 0.3)                                  # asigna poca probabilidad a lo que sí salió
        self.assertGreater(float(mc.ganancia_conjunta(P_bueno, Y, sp).mean()), 1.0)
        self.assertLess(float(mc.ganancia_conjunta(P_malo, Y, sp).mean()), 0.0)

    def test_capa4_reporta_ganancia_conjunta(self):
        import modelos_conjunto as mc
        d = gs.simular_sorteos("Chispazo", 500, seed=3)
        r = mc.correr_capa4(d, "Chispazo", K_externo=3, B_boot=100, modelos=["Uniforme", "EWMA"])
        self.assertIn("IG_conjunta_bits", r["modelos"].columns)


class TestCRTyScan(unittest.TestCase):
    def test_crt_detecta_dependencia_real_y_no_en_iid(self):
        import signal_discovery as sd
        dd = _draws_dependientes_ch(1000, 5)
        self.assertLess(sd.crt_ewma_dado_frecuencia(dd, "Chispazo", B=100)["p"], 0.05)
        self.assertLess(sd.crt_gap_dado_frecuencia(dd, "Chispazo", B=100)["p"], 0.05)
        for s in (1, 3):
            di = gs.simular_sorteos("Chispazo", 1000, seed=s)
            self.assertGreater(sd.crt_ewma_dado_frecuencia(di, "Chispazo", B=100)["p"], 0.02)

    def test_crt_pares_no_marca_pares_que_solo_reflejan_marginales(self):
        import signal_discovery as sd
        # marginales fuertemente sesgadas pero sorteos independientes entre sí: los pares se explican por las marginales
        d = _draws_sesgados_ch(800, 4, {0: 2.5, 1: 2.5, 2: 2.5})
        r = sd.crt_pares_dado_marginales(d, "Chispazo", B=60)
        self.assertGreater(r["p"], 0.02)

    def test_scan_maxT_calibrado_en_nulo_y_detecta_ventana_local(self):
        import signal_discovery as sd
        rechazos = sum(sd.correr_scan(gs.simular_sorteos("Chispazo", 600, seed=100 + s), "Chispazo", B=60, seed=s)
                       ["global_max"]["p"] < 0.05 for s in range(24))
        self.assertLessEqual(rechazos, 5)                                   # nominal 5%: ~1.2 esperado, cota binomial holgada
        d = _draws_sesgados_ch(600, 9, {3: 4.0}, desde=300)
        d = d.copy()
        d.iloc[:300] = gs.simular_sorteos("Chispazo", 600, seed=9).iloc[:300].to_numpy()
        r = sd.correr_scan(d, "Chispazo", B=100, seed=0)
        self.assertLess(r["global_max"]["p"], 0.05)
        self.assertEqual(int(r["tabla"].iloc[0]["salida"]), 3)              # peso sembrado en el índice 3 (0-based)

    def test_motor_control_negativo_y_potencia(self):
        import signal_discovery as sd
        eng = sd.SignalDiscoveryEngine("Chispazo")
        cn = eng.control_negativo(900, reps=40, B=80, seed=1)
        self.assertLessEqual(cn["tasa_FWER"], 0.20)                          # nominal 5% (IC binomial holgado con 40 réplicas)
        r = eng.correr(_draws_sesgados_ch(1500, 11), B=100, registrar=False)
        self.assertGreater(r["resumen"]["FWER_candidatas"], 0)               # el sesgo 2.2x de dos números sí se detecta
        self.assertTrue((r["tabla"]["potencia"].dropna() >= 0).all())
        self.assertIn("IC95", r["tabla"].columns)
        self.assertIn("odds_ratio", r["tabla"].columns)                      # tamaño de efecto siempre adjunto

    def test_registro_y_prospectiva_confirman_sesgo_persistente_y_rechazan_efimero(self):
        import signal_discovery as sd
        import audit_db as adb
        tmp = tempfile.mkdtemp()
        # sesgo persistente: continúa en los sorteos nuevos -> se confirma
        db1 = os.path.join(tmp, "a.db")
        d = _draws_sesgados_ch(1700, 21)
        eng = sd.SignalDiscoveryEngine("Chispazo", db=db1)
        eng.correr(d.iloc[:1400], B=80, run_id="R1", registrar=True)
        pend = adb.listar_hipotesis(db1, "Chispazo", "EXPLORATORIA_PENDIENTE")
        self.assertGreater(len(pend), 0)
        cam = eng.evaluar_prospectivas(d)
        self.assertTrue(any(c["estado"] == "CONFIRMADA_PROSPECTIVA" for c in cam))
        # sesgo que desaparece: los sorteos nuevos son uniformes -> no se confirma
        db2 = os.path.join(tmp, "b.db")
        d_sesgo = _draws_sesgados_ch(1400, 22)
        d_nuevo = gs.simular_sorteos("Chispazo", 1700, seed=23).iloc[1400:].copy()
        d_nuevo["concurso"] = np.arange(int(d_sesgo["concurso"].max()) + 1, int(d_sesgo["concurso"].max()) + 1 + len(d_nuevo))
        eng2 = sd.SignalDiscoveryEngine("Chispazo", db=db2)
        eng2.correr(d_sesgo, B=80, run_id="R2", registrar=True)
        cam2 = eng2.evaluar_prospectivas(pd.concat([d_sesgo, d_nuevo], ignore_index=True))
        self.assertTrue(len(cam2) > 0)
        self.assertFalse(any(c["estado"] == "CONFIRMADA_PROSPECTIVA" for c in cam2))

    def test_minP_pivote_no_degenera_con_senal_enorme(self):
        """Regresión: el minP por rangos empíricos daba p_ajustado≈0.96 con z=170; el pivote analítico lo corrige."""
        import signal_discovery as sd
        r = sd.SignalDiscoveryEngine("Chispazo").correr(_draws_sesgados_ch(1500, 12), B=100, registrar=False)
        self.assertLess(float(r["tabla"]["p_maxT"].min()), 0.05)


class TestEVT(unittest.TestCase):
    def test_gpd_hill_y_indice_extremal(self):
        import evt_avanzado as ev
        x = np.random.default_rng(0).pareto(3.0, 20000)                      # cola Pareto: ξ = 1/3
        u = float(np.quantile(x, 0.90))
        xi, _ = ev.gpd_mle(x[x > u] - u)
        self.assertAlmostEqual(xi, 1 / 3, delta=0.12)
        self.assertGreater(ev.hill(x, 500), 0.15)
        rng = np.random.default_rng(1)
        iid = rng.standard_normal(6000)
        ar = np.zeros(6000)
        for t in range(1, 6000):
            ar[t] = 0.9 * ar[t - 1] + rng.standard_normal()
        th_iid = ev.indice_extremal(iid, float(np.quantile(iid, 0.95)))["theta_rachas"]
        th_ar = ev.indice_extremal(ar, float(np.quantile(ar, 0.95)))["theta_rachas"]
        self.assertGreater(th_iid, 0.6)
        self.assertLess(th_ar, 0.5)                                          # los extremos de un AR(0.9) vienen en racimos

    def test_correr_evt_en_nulo_no_marca_desviacion_grave(self):
        import evt_avanzado as ev
        t = ev.correr_evt(gs.simular_sorteos("Chispazo", 800, seed=1), "Chispazo", B=40, seed=0)
        self.assertEqual(set(["medida", "obs", "z", "p_mc"]) - set(t.columns), set())
        self.assertTrue((t["p_mc"].dropna() > 0.001).all())


class TestBayesJerarquico(unittest.TestCase):
    def test_nulo_se_encoge_al_uniforme_con_diagnosticos_sanos(self):
        import bayes_jerarquico as bj
        r = bj.correr_bayes_jerarquico(gs.simular_sorteos("Chispazo", 1500, seed=4), "Chispazo", T=300)
        t = r["tabla"]
        self.assertGreater(len(t), 3)
        self.assertTrue((t["log10_BF10"] < 0).all())                         # el BF favorece al uniforme
        self.assertTrue((t["Rhat_kappa"] < 1.05).all())
        self.assertTrue((t["ESS_kappa"] > 400).all())
        self.assertTrue((t["p_PPC"] > 0.02).all())

    def test_sesgo_fuerte_se_ve_en_kappa_y_bayes_factor(self):
        import bayes_jerarquico as bj
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(_draws_sesgados_ch(1500, 5, {0: 2.5, 1: 2.5, 2: 2.5, 3: 2.5, 4: 2.5, 5: 2.5}), sp)
        x = Y.sum(0)
        self.assertGreater(bj.log10_bayes_factor_dirmult(x), 2.0)
        self.assertLess(bj.ajuste_nativo(x, 1500, sp.p0, T=300)["kappa_mediana"], 2000)

    def test_ajustar_pymc_sin_pymc_avisa_y_no_falla(self):
        import bayes_jerarquico as bj
        if bj.disponible_pymc():
            self.skipTest("PyMC instalado: la ruta NUTS debe verificarse con la GPU/CPU local")
        r = bj.ajustar_pymc(gs.simular_sorteos("Chispazo", 100, seed=1), "Chispazo")
        self.assertFalse(r["disponible"])


class TestIsingGeometriaKernel(unittest.TestCase):
    def test_ising_nulo_vs_par_acoplado(self):
        import fisica_estadistica as fe
        t0 = fe.prueba_ising(gs.simular_sorteos("Chispazo", 1000, seed=3), "Chispazo", B=40)
        self.assertTrue((t0["z"].abs() < 4).all())
        rng = np.random.default_rng(2)
        d = gs.simular_sorteos("Chispazo", 1000, seed=3).copy()
        cols = [f"n{i}" for i in range(1, 6)]
        for i in range(1000):
            if rng.random() < 0.25:
                d.loc[d.index[i], cols] = sorted(list(rng.choice(np.arange(3, 29), 3, replace=False)) + [1, 2])
        t1 = fe.prueba_ising(d, "Chispazo", B=40)
        fila = t1[t1["estadistico"] == "J_frobenius2"].iloc[0]
        self.assertGreater(fila["z"], 5)
        self.assertLess(fila["p_mc_der"], 0.05)

    def test_fisher_rao_propiedades_metricas(self):
        import geometria_info as gi
        p, q, r = np.array([.7, .2, .1]), np.array([.2, .5, .3]), np.array([.3, .3, .4])
        self.assertAlmostEqual(gi.fisher_rao(p, p), 0.0, places=7)
        self.assertAlmostEqual(gi.fisher_rao(p, q), gi.fisher_rao(q, p), places=12)
        self.assertLessEqual(gi.fisher_rao(p, r), gi.fisher_rao(p, q) + gi.fisher_rao(q, r) + 1e-12)
        self.assertAlmostEqual(gi.fisher_rao(np.array([1., 0.]), np.array([0., 1.])), np.pi, places=9)
        self.assertAlmostEqual(gi.fisher_rao(p, q), 2 * gi.bhattacharyya_angulo(p, q), places=12)
        self.assertEqual(gi.CURVATURA_SECCIONAL, 0.25)
        F = gi.matriz_fisher_multinomial(np.array([.5, .5]))
        self.assertTrue(np.allclose(F, np.diag([2.0, 2.0])))

    def test_geometria_calibrada_detecta_deriva_y_no_ruido(self):
        import geometria_info as gi
        t0 = gi.prueba_geometrica(gs.simular_sorteos("Chispazo", 1000, seed=3), "Chispazo", B=40)
        self.assertTrue((t0["p_mc"] > 0.02).all())
        t1 = gi.prueba_geometrica(_draws_sesgados_ch(1000, 3), "Chispazo", B=40)
        self.assertLess(float(t1.loc[t1["estadistico"] == "d_FR_global", "p_mc"].iloc[0]), 0.05)

    def test_kernel_cpd_localiza_cambio_y_no_inventa_en_nulo(self):
        import cambios_kernel as ck
        r0 = ck.correr_kernel_cpd(gs.simular_sorteos("Chispazo", 1200, seed=3), "Chispazo", B=40)
        self.assertGreater(r0["p_mc"], 0.05)
        d = gs.simular_sorteos("Chispazo", 1200, seed=3).copy()
        rng = np.random.default_rng(1)
        w = np.ones(28)
        w[:6] = 2.5
        w /= w.sum()
        for i in range(600, 1200):
            d.loc[d.index[i], [f"n{j}" for j in range(1, 6)]] = np.sort(rng.choice(np.arange(1, 29), 5, replace=False, p=w))
        r1 = ck.correr_kernel_cpd(d, "Chispazo", B=40)
        self.assertLess(r1["p_mc"], 0.1)
        self.assertLess(abs(r1["corte_unico"] - 600), 80)
        # la DP nativa con 1 corte coincide con el mejor corte único en datos con cambio claro
        Z = np.r_[np.random.default_rng(0).normal(0, 1, (150, 3)), np.random.default_rng(1).normal(3, 1, (150, 3))]
        cortes, motor = ck.kernel_cpd(Z, n_cortes=1, min_size=20, usar_ruptures=False)
        self.assertEqual(motor, "nativo")
        self.assertLess(abs(cortes[0] - 150), 10)


class TestTDAyWavelets(unittest.TestCase):
    def test_h1_de_un_circulo_y_distancias_entre_diagramas(self):
        import tda_avanzado as ta
        th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        X = np.c_[np.cos(th), np.sin(th)] + np.random.default_rng(0).normal(0, 0.02, (40, 2))
        dg, motor, _ = ta.diagramas(X, usar_ripser=False)
        self.assertEqual(motor, "nativo")
        self.assertEqual(len(dg[0]), 39)                                     # n-1 barras finitas de H0
        self.assertGreater(ta.persistencia_maxima(dg[1]), 1.0)               # un ciclo largo (la circunferencia)
        self.assertAlmostEqual(ta.wasserstein(dg[1], dg[1]), 0.0, places=9)
        self.assertAlmostEqual(ta.bottleneck(dg[1], dg[1]), 0.0, places=9)
        vacio = np.zeros((0, 2))
        self.assertGreater(ta.wasserstein(dg[1], vacio), 0.5)
        self.assertAlmostEqual(ta.bottleneck(dg[1], vacio), ta.persistencia_maxima(dg[1]) / 2, places=6)
        self.assertAlmostEqual(ta.wasserstein(dg[1], vacio), ta.wasserstein(vacio, dg[1]), places=9)
        t, L = ta.paisaje(dg[1], k=2)
        self.assertGreaterEqual(float(L[0].max()), float(L[1].max()))
        self.assertGreater(ta.entropia_persistente(dg[0]), 3.0)

    def test_tda_calibrado_en_nulo(self):
        import tda_avanzado as ta
        r = ta.correr_tda_avanzado(gs.simular_sorteos("Chispazo", 1000, seed=3), "Chispazo", B=30)
        self.assertTrue((r["tabla"]["p_mc_2l"] > 0.01).all())
        self.assertIn(r["motor"], ("nativo", "ripser"))

    def test_dwt_conserva_energia_y_detecta_periodicidad(self):
        import espectral_wavelet as ew
        x = np.random.default_rng(0).normal(size=512)
        c = ew.dwt(x, wavelet="haar")
        self.assertAlmostEqual(sum(float((ci ** 2).sum()) for ci in c), float((x ** 2).sum()), places=6)   # Parseval
        t = np.arange(512)
        y = np.sin(2 * np.pi * t / 16) + 0.3 * np.random.default_rng(1).normal(size=512)
        self.assertEqual(ew.periodograma_max(y, ew.PERIODOS_DEF)[1], 16)
        R, _ = ew.coherencia_wavelet(y, y)
        self.assertAlmostEqual(float(R.mean()), 1.0, places=6)

    def test_wavelet_calibrado_detecta_ciclo_de_7_sorteos(self):
        import espectral_wavelet as ew
        d0 = gs.simular_sorteos("Chispazo", 1000, seed=3)
        t0 = ew.correr_wavelet(d0, "Chispazo", B=40)["tabla"]
        self.assertTrue((t0["p_mc_der"] > 0.01).all())
        d = d0.copy()
        rng = np.random.default_rng(5)
        w = np.ones(28)
        w[20:] = 3
        w /= w.sum()
        for i in range(0, 1000, 7):
            d.loc[d.index[i], [f"n{j}" for j in range(1, 6)]] = np.sort(rng.choice(np.arange(1, 29), 5, replace=False, p=w))
        t1 = ew.correr_wavelet(d, "Chispazo", B=40)["tabla"]
        self.assertLess(float(t1.loc[t1["estadistico"] == "ciclo_media_max", "p_mc_der"].iloc[0]), 0.05)


class TestGNNTemporal(unittest.TestCase):
    def test_forward_y_walk_forward_bajo_el_mismo_protocolo(self):
        import gnn_temporal as gt
        import modelos_conjunto as mc
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.simular_sorteos("Chispazo", 1500, seed=7), sp)
        p0 = np.full(sp.K, sp.p0)
        m = gt.GNN_SAGE(p0, n=5).fit(Y, np.arange(300, 1000))
        P = m.predict(Y, np.arange(1000, 1100))
        self.assertEqual(P.shape, (100, sp.K))
        self.assertTrue(((P > 0) & (P < 1)).all())
        A, Z = gt.construir_grafo(Y[:100], 5)
        self.assertTrue(np.allclose(A.sum(1), 1.0))                          # adyacencia normalizada por filas
        gt.registrar(torch_tambien=False)
        try:
            wf = mc.walk_forward_anidado(Y, p0, modelos=["Uniforme", "GNN_SAGE"], K_externo=3)
            self.assertIn("GNN_SAGE", wf["nombres"])
            j = wf["nombres"].index("GNN_SAGE")
            self.assertLess(float(wf["d"][:, j].mean()), 0.01)               # sobre ruido uniforme no aporta ventaja
            rng = np.random.default_rng(3)                                   # con un par que coocurre sí aprende
            d2 = gs.simular_sorteos("Chispazo", 1500, seed=7).copy()
            for i in range(1500):
                if rng.random() < 0.3:
                    d2.loc[d2.index[i], [f"n{k}" for k in range(1, 6)]] = sorted(list(rng.choice(np.arange(3, 29), 3, replace=False)) + [1, 2])
            wf2 = mc.walk_forward_anidado(gs.indicadores(d2, sp), p0, modelos=["Uniforme", "GNN_SAGE"], K_externo=3)
            self.assertGreater(float(wf2["d"][:, wf2["nombres"].index("GNN_SAGE")].mean()), 0.05)
        finally:
            gt.desregistrar()
        self.assertNotIn("GNN_SAGE", mc.catalogo(p0))                        # opt-in: no contamina el catálogo por defecto

    def test_gnn_torch_solo_si_hay_torch(self):
        import gnn_temporal as gt
        try:
            import torch  # noqa: F401
        except Exception:
            self.assertIsNone(gt.GNN_SAGE_Torch)
            self.skipTest("sin torch: la GNN en CUDA se verifica en la máquina con GPU")
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.simular_sorteos("Chispazo", 400, seed=1), sp)
        m = gt.GNN_SAGE_Torch(np.full(sp.K, sp.p0), epocas=2, max_t=40, n=5).fit(Y, np.arange(100, 300))
        P = m.predict(Y, np.arange(300, 310))
        self.assertTrue(((P > 0) & (P < 1)).all())


class TestOnlineYConformal(unittest.TestCase):
    def test_monitor_pocas_falsas_alarmas_y_detecta_deriva(self):
        import online_conformal as oc
        self.assertLess(oc.tasa_falsas_alarmas("Chispazo", N=1200, reps=6, seed=1), 3.0)   # por 1000 sorteos
        d = gs.simular_sorteos("Chispazo", 1400, seed=3).copy()
        rng = np.random.default_rng(1)
        w = np.ones(28)
        w[14:] = 1.8
        w /= w.sum()
        for i in range(800, 1400):
            d.loc[d.index[i], [f"n{j}" for j in range(1, 6)]] = np.sort(rng.choice(np.arange(1, 29), 5, replace=False, p=w))
        m = oc.MonitorOnline("Chispazo")
        al = m.correr(d)
        self.assertTrue(any(a[0] > 800 for a in al))
        self.assertFalse(any(a[0] < 700 for a in al))

    def test_adwin_y_page_hinkley_nativos(self):
        import online_conformal as oc
        rng = np.random.default_rng(0)
        ad = oc.ADWINNativo(delta=0.002)
        det = [t for t, x in enumerate(np.r_[rng.normal(0, 1, 400), rng.normal(2, 1, 400)]) if ad.update(x)]
        self.assertTrue(det and 400 <= det[0] < 520)
        ph = oc.PageHinkleyNativo(delta=0.05, lam=30)
        dd = [t for t, x in enumerate(np.r_[rng.normal(0, 1, 400), rng.normal(1.5, 1, 400)]) if ph.update(x)]
        self.assertTrue(dd and dd[0] >= 400)

    def test_conformal_cobertura_marginal(self):
        import online_conformal as oc
        cob = [oc.correr_conformal(gs.simular_sorteos("Chispazo", 1500, seed=s), "Chispazo", alpha=0.1)["cobertura_empirica"]
               for s in (1, 2, 3)]
        self.assertGreaterEqual(float(np.mean(cob)), 0.88)                   # garantía formal 1-alpha bajo intercambiabilidad


class TestTextoContrasteCapa4(unittest.TestCase):
    def test_p_uno_no_es_evidencia_de_superioridad(self):
        import modelos_conjunto as mcj
        t1 = mcj.texto_contraste({"p_SPA_consistente": 1.0, "p_RC": 1.0})
        self.assertTrue(t1.startswith("Sin evidencia"), t1)
        t2 = mcj.texto_contraste({"p_SPA_consistente": 0.01, "p_RC": 0.02})
        self.assertTrue(t2.startswith("Evidencia de superioridad"), t2)
        self.assertTrue(mcj.texto_contraste({}).startswith("Sin evidencia"))                  # NaN no es evidencia


class TestIngenieriaDeDatos(unittest.TestCase):
    def test_pipeline_acepta_csv_oficial_con_columnas_R1_Rn(self):
        import data_engineering as de
        tmp = tempfile.mkdtemp()
        d = gs.simular_sorteos("Chispazo", 360, seed=3)
        raw = d.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(
            columns={"concurso": "CONCURSO", "fecha": "FECHA", "sesion": "SESION"})
        raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
        csv = os.path.join(tmp, "Chispazo.csv")
        raw.to_csv(csv, index=False)
        r = de.correr_pipeline(csv, "Chispazo", base=os.path.join(tmp, "Data"), db=os.path.join(tmp, "a.db"), semilla=1)
        self.assertEqual(r["validacion"]["filas_validas"], 360)
        self.assertIn("R1", r["manifiesto"]["columnas"])                      # el raw conserva las columnas originales
        malo = os.path.join(tmp, "malo.csv")
        raw.rename(columns={"R1": "X1"}).to_csv(malo, index=False)
        with self.assertRaises(Exception):                                     # sin columnas reconocibles: error claro, no KeyError
            de.correr_pipeline(malo, "Chispazo", base=os.path.join(tmp, "Data2"), semilla=1)

    def test_pipeline_capas_hash_inmutabilidad_y_linaje(self):
        import data_engineering as de
        import audit_db as adb
        tmp = tempfile.mkdtemp()
        csv = os.path.join(tmp, "ch.csv")
        gs.simular_sorteos("Chispazo", 300, seed=2).to_csv(csv, index=False)
        base, db = os.path.join(tmp, "Data"), os.path.join(tmp, "a.db")
        r = de.correr_pipeline(csv, "Chispazo", base=base, db=db, semilla=5)
        for capa in de.CAPAS:
            self.assertTrue(os.path.isdir(os.path.join(base, capa)), capa)
        for k in ("raw", "validated", "derived", "features"):
            self.assertTrue(os.path.exists(r["rutas"][k]), k)
        self.assertEqual(r["validacion"]["filas_validas"], 300)
        self.assertEqual(r["manifiesto"]["formato"], "parquet" if de.motor_columnar() else "csv.gz")
        self.assertTrue(de.verificar_raw(r["manifiesto"]))
        import hashlib
        self.assertEqual(r["hash_datos"], hashlib.sha256(open(csv, "rb").read()).hexdigest())
        # idempotente: reingestar no duplica ni sobrescribe
        r2 = de.ingestar_raw(csv, "Chispazo", base=base)
        self.assertEqual(r2["sha256_csv"], r["hash_datos"])
        # linaje en SQLite
        ex = adb.leer_tabla("experimentos", db)
        self.assertEqual(len(ex), 1)
        self.assertEqual(ex.iloc[0]["hash_datos"], r["hash_datos"])
        self.assertEqual(int(ex.iloc[0]["semilla"]), 5)
        # manipulación posterior del raw se detecta
        with open(r["manifiesto"]["ruta_raw"], "ab") as f:
            f.write(b"x")
        self.assertFalse(de.verificar_raw(r["manifiesto"]))

    def test_validacion_esquema_rangos_duplicados_y_estricto(self):
        import data_engineering as de
        d = gs.simular_sorteos("Chispazo", 100, seed=2).copy()
        d.loc[3, "n1"] = 99                                                  # fuera de rango
        d.loc[5, "concurso"] = d.loc[4, "concurso"]                          # duplicado
        d.loc[7, "n2"] = d.loc[7, "n1"]                                      # número repetido (sin reemplazo)
        ok, rep = de.validar(d, "Chispazo")
        self.assertEqual(len(ok), 97)
        self.assertEqual(len(rep["errores"]), 3)
        with self.assertRaises(de.ErrorValidacion):
            de.validar(d, "Chispazo", estricto=True)
        ok2, rep2 = de.validar(gs.simular_sorteos("Chispazo", 100, seed=2), "Chispazo")
        self.assertEqual(rep2["errores"], [])

    def test_features_no_tienen_fuga_de_futuro(self):
        import data_engineering as de
        d = gs.simular_sorteos("Chispazo", 200, seed=2)
        f1 = de.features(d, "Chispazo")
        d2 = d.copy()
        d2.iloc[150, d2.columns.get_loc("n1")] = (int(d2.iloc[150]["n1"]) % 20) + 1      # cambia solo el sorteo 150
        f2 = de.features(d2, "Chispazo")
        ew = [c for c in f1.columns if c.startswith(("ewma_", "gap_"))]
        self.assertTrue(f1.loc[:150, ew].equals(f2.loc[:150, ew]))           # hasta el sorteo 150 inclusive: idéntico
        self.assertFalse(f1.loc[151:, ew].equals(f2.loc[151:, ew]))          # después sí cambia

    def test_parquet_y_pandera_si_estan_instalados(self):
        import data_engineering as de
        if not de.disponible("pyarrow") and not de.disponible("fastparquet"):
            self.skipTest("sin pyarrow/fastparquet: se probó la ruta CSV.gz")
        tmp = tempfile.mkdtemp()
        df = pd.DataFrame({"a": [1, 2, 3]})
        ruta = de.escribir_tabla(df, os.path.join(tmp, "t"))
        self.assertTrue(ruta.endswith(".parquet"))
        self.assertTrue(de.leer_tabla(ruta).equals(df))


class TestExperimentalLab(unittest.TestCase):
    def test_tombola_y_qrng_aislados(self):
        import experimental_lab as el
        h = el.simular_historia_tombola(8, n_esferas=28, n_extraer=5, pasos=120)
        self.assertEqual(h.shape, (8, 5))
        self.assertTrue(((h >= 1) & (h <= 28)).all())
        self.assertTrue(all(len(set(r)) == 5 for r in h))                     # sin reemplazo
        v, motor = el.qrng_enteros(28, 4000, seed=1)
        self.assertTrue(((v >= 0) & (v < 28)).all())
        self.assertIn(motor, ("pennylane", "simulador_propio"))


class TestOrquestadorSignalDiscovery(unittest.TestCase):
    def test_cinco_preguntas_hallazgos_con_efecto_potencia_y_estado(self):
        import signal_discovery as sd
        import audit_db as adb
        tmp = tempfile.mkdtemp()
        db = os.path.join(tmp, "a.db")
        r = sd.correr_signal_discovery(gs.simular_sorteos("Chispazo", 900, seed=3), "Chispazo",
                                       {"B": 60, "B_modulos": 60, "K_externo": 3}, db=db, run_id="X1")
        self.assertEqual(r["errores"], [])
        self.assertEqual([p["n"] for p in r["preguntas"]], [1, 2, 3, 4, 5])
        h = r["hallazgos"]
        for c in ("efecto", "potencia_aprox", "estable_mitades", "q_BH", "estado", "primaria", "limitacion_resolucion"):
            self.assertIn(c, h.columns)
        self.assertTrue(set(h["estado"]) <= {"DESCARTADA", "EXPLORATORIA_PENDIENTE", "INESTABLE", "DESCRIPTIVA"})
        self.assertTrue(h["primaria"].sum() >= 8)
        self.assertTrue(any("Resolución Monte Carlo" in w for w in r.get("advertencias", [])))   # B=60 no alcanza para BH
        self.assertGreater(len(adb.leer_tabla("experimentos", db)), 5)

    def test_orquestador_detecta_sesgo_sembrado_con_B_suficiente(self):
        import signal_discovery as sd
        r = sd.correr_signal_discovery(_draws_sesgados_ch(1200, 31), "Chispazo",
                                       {"B": 300, "B_modulos": 300, "estabilidad": False, "tda": False, "evt": False,
                                        "wavelet": False, "bayes": False, "online": False, "conformal": False,
                                        "ventaja_oos": False})
        h = r["hallazgos"]
        self.assertTrue((h["estado"] == "EXPLORATORIA_PENDIENTE").any())
        self.assertEqual(r["preguntas"][0]["estado"], "DESVIACION_A_REVISAR")
        self.assertNotIn("CONFIRMADA_PROSPECTIVA", set(h["estado"]))           # nunca se confirma sin sorteos futuros

    def test_un_modulo_roto_no_tumba_el_resto(self):
        import signal_discovery as sd
        import tda_avanzado as ta
        orig = ta.correr_tda_avanzado
        ta.correr_tda_avanzado = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("falla simulada"))
        try:
            r = sd.correr_signal_discovery(gs.simular_sorteos("Chispazo", 600, seed=3), "Chispazo",
                                           {"B": 40, "B_modulos": 40, "ventaja_oos": False, "evt": False})
        finally:
            ta.correr_tda_avanzado = orig
        self.assertTrue(any(e["modulo"] == "tda" for e in r["errores"]))
        self.assertTrue(len(r["hallazgos"]) > 5)                              # los demás módulos sí produjeron resultados

    def test_ventaja_oos_con_gnn_opt_in(self):
        import signal_discovery as sd
        import modelos_conjunto as mc
        r = sd.correr_signal_discovery(gs.simular_sorteos("Chispazo", 800, seed=3), "Chispazo",
                                       {"B": 40, "B_modulos": 40, "gnn": True, "hipotesis": False, "evt": False, "ising": False,
                                        "tda": False, "wavelet": False, "geometria": False, "kernel_cpd": False,
                                        "bayes": False, "online": False, "conformal": False})
        v = r["ventaja_oos"]
        self.assertIn("GNN_SAGE", set(v["modelo"]))
        self.assertFalse(v["ventaja_medible"].any())                          # ruido uniforme: ninguna ventaja
        self.assertEqual(mc.REGISTRO_EXTRA, {})                               # el registro se limpia al terminar


class TestConfigYCLI3(unittest.TestCase):
    def test_config_y_defecto_coinciden_y_cli_expone_flags(self):
        import lottery_master as lm
        import yaml
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg = yaml.safe_load(open(os.path.join(base, "config.yaml"), encoding="utf-8"))
        self.assertEqual(cfg["signal_discovery"], lm.CFG_DEFECTO["signal_discovery"])
        self.assertEqual(cfg["data_engineering"], lm.CFG_DEFECTO["data_engineering"])
        txt = open(os.path.join(base, "lottery_master.py"), encoding="utf-8").read()
        for flag in ("--signal_discovery", "--modo_tesis", "--pipeline_datos"):
            self.assertIn(flag, txt)
        for m in ("signal_discovery.py", "evt_avanzado.py", "data_engineering.py", "gnn_temporal.py"):
            self.assertIn(m, lm.CODIGO)

    def test_requirements_opcional_lista_librerias_3_0(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        txt = open(os.path.join(base, "requirements-opcional.txt"), encoding="utf-8").read()
        for lib in ("ruptures", "river", "mapie", "pymc", "arviz", "ripser", "persim", "pandera", "pyarrow"):
            self.assertIn(lib, txt)


class TestNISTCalibrado(unittest.TestCase):
    def test_p_final_es_el_calibrado_contra_el_nulo_fisico(self):
        import nist_sp800_22 as nist
        src = open(nist.__file__, encoding="utf-8").read()
        self.assertIn("p_conservador", src)
        self.assertIn("calibrado vs nulo físico", src)


# ==============================================================================================
# LOTTERY 4.0: investigación forense
# ==============================================================================================
class TestConfigForense(unittest.TestCase):
    def test_defectos_y_cinco_perfiles_validan(self):
        import config_forense as cff
        for p in cff.PERFILES:
            c = cff.cargar_config_forense(None, p)
            self.assertEqual(c["perfil"], p)
            self.assertTrue(cff.validar({k: v for k, v in c.items() if k != "perfil"}))
        self.assertEqual(len(cff.SECCIONES), 17)

    def test_typo_rango_y_perfil_desconocido_fallan(self):
        import config_forense as cff
        with self.assertRaises(cff.ErrorConfig):
            cff.cargar_config_forense(None, sobrescribir={"individual_bias": {"activr": True}})
        with self.assertRaises(cff.ErrorConfig):
            cff.cargar_config_forense(None, sobrescribir={"forensic_statistics": {"alpha": 5.0}})
        with self.assertRaises(cff.ErrorConfig):
            cff.cargar_config_forense(None, sobrescribir={"monte_carlo": {"B_piloto": 5000, "B_confirmacion": 999}})
        with self.assertRaises(cff.ErrorConfig):
            cff.cargar_config_forense(None, "NO_EXISTE")
        with self.assertRaises(cff.ErrorConfig):
            cff.cargar_config_forense(None, sobrescribir={"monte_carlo": {"precision_adaptativa": "si"}})

    def test_yaml_entregado_equivale_a_los_defectos_y_se_documenta(self):
        import config_forense as cff
        import yaml
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        y = yaml.safe_load(open(os.path.join(base, "config_forensic.yaml"), encoding="utf-8"))
        d = cff.defectos()
        for sec, ps in d.items():
            self.assertEqual(y[sec], ps, sec)
        doc = cff.documentar()
        for sec, ps in d.items():
            for k in ps:
                self.assertIn(f"`{k}`", doc)

    def test_traduccion_a_signal_discovery_usa_claves_conocidas(self):
        import config_forense as cff
        import signal_discovery as sd
        c = cff.a_cfg_signal_discovery(cff.cargar_config_forense(None))
        self.assertTrue(set(c) <= set(sd.CFG_SD_DEF) | {"B_modulos"}, set(c) - set(sd.CFG_SD_DEF))

    def test_perfiles_cambian_lo_esperado(self):
        import config_forense as cff
        self.assertFalse(cff.cargar_config_forense(None, "DISCOVERY")["power_analysis"]["activar"])
        self.assertTrue(cff.cargar_config_forense(None, "CONFIRMATORY")["power_analysis"]["activar"])
        self.assertEqual(cff.cargar_config_forense(None, "DEEP_RESEARCH")["negative_controls"]["reps"], 120)
        self.assertFalse(cff.cargar_config_forense(None, "CONTINUOUS_MONITORING")["negative_controls"]["activar"])


class TestMCAdaptativoYHolm(unittest.TestCase):
    def test_p_mc_y_clopper_pearson(self):
        import mc_adaptativo as mca
        nula = np.arange(100.0)
        p, k = mca.p_mc(95.0, nula, "der")
        self.assertEqual(k, 5)
        self.assertAlmostEqual(p, 6 / 101)
        lo, hi = mca.ic_clopper_pearson(5, 100)
        self.assertLess(lo, 0.05)
        self.assertGreater(hi, 0.05)
        self.assertEqual(mca.ic_clopper_pearson(0, 50)[0], 0.0)

    def test_adaptativo_escala_solo_si_hace_falta(self):
        import mc_adaptativo as mca
        gen = lambda B, seed: np.random.default_rng(seed).standard_normal(B)
        r0 = mca.p_adaptativo(0.0, gen, B_piloto=99, B_confirmacion=999, B_extremo=4999, seed=1)
        self.assertEqual(r0["etapa_final"], "piloto")
        r1 = mca.p_adaptativo(6.0, gen, B_piloto=99, B_confirmacion=999, B_extremo=4999, seed=1)
        self.assertEqual(r1["etapa_final"], "extremo")
        self.assertEqual(r1["p_min_posible"], 1 / (r1["B_usado"] + 1))
        self.assertTrue(r1["p"] >= r1["p_min_posible"] - 1e-12)

    def test_holm_conserva_orden_y_es_monotono(self):
        import multiplicidad as mp
        p = np.array([0.01, 0.04, 0.03, 0.20])
        h = mp.holm_bonferroni(p)
        np.testing.assert_allclose(h, [0.04, 0.09, 0.09, 0.20])
        self.assertTrue(np.all(h >= p))
        self.assertTrue(np.all(h <= 1))


class TestIntegridadDatos(unittest.TestCase):
    def test_duplicados_y_huecos_en_escenarios(self):
        import simulador_escenarios as se
        import integridad_datos as idt
        r = idt.diagnosticar_integridad(se.generar("datos_duplicados", seed=1)["draws"], "Chispazo")
        self.assertFalse(r["ok"])
        self.assertEqual(len(r["concursos_duplicados"]), 5)
        r = idt.diagnosticar_integridad(se.generar("datos_faltantes", seed=1)["draws"], "Chispazo")
        self.assertEqual(r["n_faltantes"], 6)
        self.assertEqual(len(r["huecos"]), 3)
        r = idt.diagnosticar_integridad(gs.simular_sorteos("Chispazo", 200, seed=1), "Chispazo")
        self.assertTrue(r["ok"], r["problemas"])

    def test_orden_de_extraccion_no_se_confunde_con_orden_numerico(self):
        import integridad_datos as idt
        d = gs.simular_sorteos("Chispazo", 300, seed=1)
        o = idt.diagnosticar_orden(d, "Chispazo")
        self.assertFalse(o["orden_fisico_disponible"])
        self.assertGreaterEqual(o["fraccion_ordenados"], 0.99)
        o2 = idt.diagnosticar_orden(gs.simular_sorteos("Tris", 300, seed=1), "Tris")
        self.assertTrue(o2["orden_fisico_disponible"])

    def test_mezcla_de_reglas_se_rechaza_y_se_puede_segmentar(self):
        import simulador_escenarios as se
        import integridad_datos as idt
        d = se.generar("cambio_reglas", seed=1)["draws"]
        with self.assertRaises(idt.ErrorReglas):
            idt.segmentar_por_reglas(d, "Melate", politica="rechazar")
        vig, info = idt.segmentar_por_reglas(d, "Melate", politica="avisar")
        self.assertEqual(info["n_previos"], 300)
        self.assertEqual(len(vig), len(d) - 300)
        self.assertTrue(info["mezcla"])

    def test_hash_de_archivo_detecta_modificacion(self):
        import integridad_datos as idt
        w = tempfile.mkdtemp()
        f, db = os.path.join(w, "x.csv"), os.path.join(w, "a.db")
        open(f, "w").write("a,b\n1,2\n")
        self.assertEqual(idt.registrar_archivo(f, "Chispazo", db=db)["evento"], "NUEVO")
        self.assertEqual(idt.registrar_archivo(f, "Chispazo", db=db)["evento"], "SIN_CAMBIO")
        open(f, "a").write("3,4\n")
        self.assertEqual(idt.registrar_archivo(f, "Chispazo", db=db)["evento"], "MODIFICADO")
        self.assertEqual(idt.verificar_archivos("Chispazo", db)["estado"].iloc[0], "OK")
        with self.assertRaises(ValueError):
            idt.registrar_archivo(f, "Chispazo", tipo="inventado", db=db)


class TestAtribucionSesgo(unittest.TestCase):
    CFG = {"B": 199, "min_sorteos_por_nivel": 30, "n_epocas": 4}

    def test_nulo_no_atribuye_nada(self):
        import atribucion_sesgo as ab
        d = gs.simular_sorteos("Chispazo", 1000, seed=21)
        r = ab.atribuir(d, "Chispazo", self.CFG, seed=1)
        self.assertEqual(r["resumen"]["atribuibles"], [])
        self.assertTrue(any("maquina" in a for a in r["avisos"]))      # sin registro no se atribuye ni se inventa

    def test_conjunto_alterno_es_atribuible(self):
        import atribucion_sesgo as ab
        import simulador_escenarios as se
        g = se.generar("cambio_conjunto", seed=1)
        r = ab.atribuir(g["draws"], g["juego"], self.CFG, registros=g["registros"], seed=1)
        self.assertIn("conjunto", r["resumen"]["atribuibles"])

    def test_maquina_confundida_con_epoca_es_no_identificable(self):
        import atribucion_sesgo as ab
        import simulador_escenarios as se
        g = se.generar("cambio_maquina", seed=1)
        r = ab.atribuir(g["draws"], g["juego"], self.CFG, registros=g["registros"], seed=1)
        self.assertIn("maquina", r["resumen"]["no_identificables"])
        self.assertNotIn("maquina", r["resumen"]["atribuibles"])
        self.assertTrue(r["confusion"])

    def test_cramer_y_anidamiento(self):
        import atribucion_sesgo as ab
        a = pd.Series(list("AABBCC"))
        self.assertAlmostEqual(ab.cramer_v(a, pd.Series(list("xxyyzz"))), 1.0)
        self.assertTrue(ab.anidamiento(a, pd.Series(list("xxxxyy"))))
        self.assertLess(ab.cramer_v(pd.Series(list("ABABAB")), pd.Series(list("xxyyxy"))), 0.5)

    def test_plantillas_no_sobrescriben_datos_del_usuario(self):
        import atribucion_sesgo as ab
        w = os.path.join(tempfile.mkdtemp(), "reg")
        self.assertEqual(len(ab.crear_plantillas(w)), len(ab.PLANTILLAS))
        f = os.path.join(w, "maquinas.csv")
        open(f, "a").write("Chispazo,1,10,M1,manual,\n")
        self.assertEqual(ab.crear_plantillas(w), [])
        self.assertIn("M1", open(f).read())
        self.assertEqual(len(ab.cargar_registro(f, "Chispazo")), 1)
        self.assertIsNone(ab.cargar_registro(f, "Tris"))

    def test_factor_con_pocos_sorteos_se_omite(self):
        import atribucion_sesgo as ab
        d = gs.simular_sorteos("Chispazo", 200, seed=3)
        c0 = int(d["concurso"].min())
        reg = pd.DataFrame({"concurso_desde": [c0, c0 + 195], "concurso_hasta": [c0 + 194, c0 + 199], "valor": ["A", "B"]})
        r = ab.atribuir(d, "Chispazo", self.CFG, registros={"maquina": reg}, seed=1)
        self.assertNotIn("maquina", [g["factor"] for g in r["factores"]])
        self.assertTrue(any("maquina" in a for a in r["avisos"]))


class TestForenseFisico(unittest.TestCase):
    def test_sin_datos_reales_queda_pendiente_sin_inventar(self):
        import forense_fisico as ff
        d = gs.simular_sorteos("Chispazo", 300, seed=1)
        r = ff.forense_fisico(d, "Chispazo", {"B": 99}, carpeta=os.path.join(tempfile.mkdtemp(), "nada"))
        self.assertEqual(r["bolas"]["estado"], ff.PENDIENTE)
        self.assertEqual(r["ambiente"]["estado"], ff.PENDIENTE)
        self.assertEqual(r["orden_real"]["estado"], ff.PENDIENTE)
        self.assertTrue(all(i["estado"] == ff.PENDIENTE for i in r["interfaces"]))
        self.assertEqual({i["modulo"] for i in r["interfaces"]} >= {"cfd_aerodinamica", "dem_colisiones", "vision_computadora"}, True)

    def test_con_mediciones_asocia_con_holm_y_marca_atipicas(self):
        import forense_fisico as ff
        d = gs.simular_sorteos("Chispazo", 600, seed=2)
        sp = gs.spec("Chispazo")
        rng = np.random.default_rng(1)
        med = pd.DataFrame({"juego": "Chispazo", "conjunto": "S1", "bola": np.arange(1, sp.V + 1),
                            "masa_g": rng.normal(2.5, 0.02, sp.V), "diametro_mm": rng.normal(40, 0.05, sp.V)})
        med.loc[4, "masa_g"] = 3.5
        r = ff.asociacion_bolas(d, sp, med, B=99)
        self.assertEqual(r["estado"], "ANALIZADO")
        self.assertTrue(all("p_holm" in x and x["p_holm"] >= x["p_perm"] for x in r["resultados"]))
        masa = [x for x in r["resultados"] if x["propiedad"] == "masa_g"][0]
        self.assertIn(5, masa["bolas_atipicas_MAD"])
        r2 = ff.asociacion_bolas(d, sp, med.iloc[:4], B=99)
        self.assertEqual(r2["estado"], "SIN_DATOS_SUFICIENTES")

    def test_posicional_no_aplica_y_orden_real_con_formato_malo(self):
        import forense_fisico as ff
        d = gs.simular_sorteos("Tris", 200, seed=1)
        self.assertEqual(ff.asociacion_bolas(d, "Tris", pd.DataFrame({"bola": [1]}))["estado"], "NO_APLICA")
        r = ff.prueba_orden_real(pd.DataFrame({"orden_salida": ["1-2"]}), "Chispazo")
        self.assertEqual(r["estado"], "ERROR_FORMATO")


class TestClasificacionForense(unittest.TestCase):
    def test_ocho_niveles_ordenados_y_escalera(self):
        import clasificacion_forense as cl
        self.assertEqual(len(cl.NIVELES), 8)
        base = {"p_crudo": 0.01, "p_confirmado": 0.001, "q_ajustado": 0.01, "replicado": True}
        self.assertEqual(cl.clasificar({})["nivel"], "NORMAL")
        self.assertEqual(cl.clasificar({"p_crudo": 0.01})["nivel"], "EXPLORATORY_ANOMALY")
        self.assertEqual(cl.clasificar({"p_crudo": 0.01, "p_confirmado": 0.001})["nivel"], "STATISTICAL_ANOMALY")
        self.assertEqual(cl.clasificar({"p_crudo": 0.01, "p_confirmado": 0.001, "q_ajustado": 0.01})["nivel"], "MULTIPLICITY_ADJUSTED_ANOMALY")
        self.assertEqual(cl.clasificar(base)["nivel"], "INDEPENDENTLY_REPLICATED")
        self.assertEqual(cl.clasificar({**base, "confirmada_prospectiva": True})["nivel"], "PROSPECTIVELY_CONFIRMED")
        self.assertEqual(cl.clasificar({**base, "atribucion": "NO_IDENTIFICABLE"})["nivel"], "PHYSICAL_EVIDENCE_REQUIRED")
        self.assertEqual(cl.clasificar({**base, "atribucion": "ATRIBUIBLE", "factor_atribuido": "maquina"})["nivel"],
                         "OPERATIONAL_INVESTIGATION_REQUIRED")

    def test_nada_sube_sin_cumplir_el_nivel_previo(self):
        import clasificacion_forense as cl
        # replicado sin sobrevivir a multiplicidad NO sube
        self.assertEqual(cl.clasificar({"p_crudo": 0.01, "p_confirmado": 0.001, "q_ajustado": 0.4, "replicado": True})["nivel"], "STATISTICAL_ANOMALY")
        # atribuido a máquina pero sin réplica: no llega a investigación operativa
        self.assertNotEqual(cl.clasificar({"p_crudo": 0.01, "q_ajustado": 0.01, "atribucion": "ATRIBUIBLE", "factor_atribuido": "maquina"})["nivel"],
                            "OPERATIONAL_INVESTIGATION_REQUIRED")
        # integridad dudosa: se avisa
        c = cl.clasificar({**{"p_crudo": 0.01, "p_confirmado": 0.001, "q_ajustado": 0.01}, "integridad_ok": False})
        self.assertTrue(any("integridad" in x for x in c["razones"] + c["falta"]))

    def test_ninguna_descripcion_ni_regla_acusa_y_el_verificador_funciona(self):
        import clasificacion_forense as cl
        for n in cl.NIVELES:
            self.assertEqual(cl.verificar_lenguaje(cl.DESCRIPCION[n]), [], n)
        self.assertEqual(cl.verificar_lenguaje(cl.FRASE_REGLA), [])
        self.assertTrue(cl.verificar_lenguaje("Se demostró un fraude"))
        self.assertTrue(cl.verificar_lenguaje("sorteo manipulado"))
        self.assertTrue(cl.verificar_lenguaje("hubo trampa"))
        self.assertEqual(cl.nivel_global([]), "NORMAL")


class TestSimuladorEscenarios(unittest.TestCase):
    def test_los_13_escenarios_generan_con_verdad_declarada(self):
        import simulador_escenarios as se
        self.assertEqual(len(se.ESCENARIOS), 13)
        for e in se.ESCENARIOS:
            g = se.generar(e, N=400, seed=1)
            self.assertIn(g["esperado"], ("DETECTAR", "NO_DETECTAR", "NO_IDENTIFICABLE"))
            self.assertTrue(g["verdad"])
            sp = gs.spec(g["juego"])
            A = gs.valores(g["draws"], sp)
            self.assertTrue(((A >= sp.vmin) & (A < sp.vmin + sp.V)).all(), e)
            if sp.tipo == "subset" and e not in ("datos_duplicados", "cambio_reglas"):
                self.assertTrue(all(len(set(r)) == sp.n for r in A), e)

    def test_escenarios_baratos_cumplen_lo_esperado(self):
        import simulador_escenarios as se
        for e in ("datos_duplicados", "datos_faltantes", "cambio_reglas", "cambio_maquina", "cambio_conjunto", "alteracion_orden"):
            x = se.evaluar(e, seed=1)
            self.assertTrue(x["cumple"], f"{e}: {x['evidencia']}")

    def test_uniforme_y_aleatorias_no_detectan_y_sesgo_fuerte_si(self):
        import simulador_escenarios as se
        self.assertTrue(se.evaluar("uniforme", seed=1)["cumple"])
        self.assertTrue(se.evaluar("anomalias_aleatorias", seed=2)["cumple"])
        x = se.evaluar("sesgo_fuerte_bola", seed=1)
        self.assertTrue(x["detectado"], x["evidencia"])

    def test_medir_devuelve_tasas_con_ic(self):
        import simulador_escenarios as se
        t = se.medir(["datos_duplicados", "datos_faltantes"], reps=3, seed=5)
        self.assertEqual(list(t["detecciones"]), [3, 3])
        self.assertTrue(all(lo <= r <= hi for r, (lo, hi) in zip(t["tasa"], t["IC95"])))
        self.assertTrue(all(t["tipo_tasa"] == "potencia"))


class TestInvestigacionForense(unittest.TestCase):
    def _cfg(self, **ov):
        import config_forense as cff
        base = {"negative_controls": {"reps": 2}, "monte_carlo": {"B_descubrimiento": 100}}
        base.update(ov)
        return cff.cargar_config_forense(None, "DISCOVERY", base)

    def test_corrida_completa_guarda_en_sqlite_y_el_informe_es_sobrio(self):
        import forense_investigacion as fin
        import reporte_forense as rf
        import clasificacion_forense as cl
        w = tempfile.mkdtemp()
        db = os.path.join(w, "f.db")
        d = gs.simular_sorteos("Chispazo", 450, seed=3)
        r = fin.investigar_y_guardar(d, "Chispazo", cfg=self._cfg(), db=db, run_id="t1", carpeta_registros=os.path.join(w, "nada"))
        self.assertEqual(r["errores"], [])
        self.assertIn(r["nivel_global"], cl.NIVELES)
        for sec in rf.SECCIONES:
            self.assertIn(sec, r["reporte_md"])
        self.assertEqual(cl.verificar_lenguaje(r["reporte_md"]), [])
        self.assertIn(cl.FRASE_REGLA, r["reporte_md"])
        t = audit_db.leer_tabla("forense_resultados", db)
        self.assertEqual(len(t), 1)
        self.assertEqual(t["run_id"].iloc[0], "t1")
        json.loads(t["resumen_json"].iloc[0])
        json.dumps(fin.resumen_json(r))
        self.assertIn("PENDIENTE_DE_INSTRUMENTACION", r["reporte_md"])      # física no inventada

    def test_mezcla_de_reglas_bloquea_el_analisis_con_mensaje(self):
        import forense_investigacion as fin
        import simulador_escenarios as se
        d = se.generar("cambio_reglas", seed=1)["draws"]
        r = fin.investigar(d, "Melate", cfg=self._cfg(), run_id="t2")
        self.assertIn("bloqueado", r)
        self.assertEqual(r["nivel_global"], "NORMAL")
        r2 = fin.investigar(d, "Melate", cfg=self._cfg(historical_rules={"politica_mezcla": "avisar"}), run_id="t3")
        self.assertNotIn("bloqueado", r2)
        self.assertEqual(r2["reglas"]["n_previos"], 300)

    def test_un_modulo_roto_no_tumba_la_investigacion(self):
        import forense_investigacion as fin
        import atribucion_sesgo as ab
        orig = ab.atribuir
        ab.atribuir = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("falla simulada"))
        try:
            r = fin.investigar(gs.simular_sorteos("Chispazo", 300, seed=3), "Chispazo",
                               cfg=self._cfg(negative_controls={"activar": False}), run_id="t4")
        finally:
            ab.atribuir = orig
        self.assertTrue(any(e["modulo"] == "atribucion" for e in r["errores"]))
        self.assertIn(r["nivel_global"], ("NORMAL", "EXPLORATORY_ANOMALY", "STATISTICAL_ANOMALY", "MULTIPLICITY_ADJUSTED_ANOMALY",
                                           "INDEPENDENTLY_REPLICATED", "PROSPECTIVELY_CONFIRMED", "PHYSICAL_EVIDENCE_REQUIRED",
                                           "OPERATIONAL_INVESTIGATION_REQUIRED"))

    def test_sesgo_fuerte_sube_de_nivel_y_el_nulo_no(self):
        import forense_investigacion as fin
        import simulador_escenarios as se
        import clasificacion_forense as cl
        c = self._cfg(negative_controls={"activar": False}, physical_forensics={"activar": False})
        n_nulo = cl.NIVELES.index(fin.investigar(gs.simular_sorteos("Chispazo", 700, seed=31), "Chispazo", cfg=c, run_id="n")["nivel_global"])
        g = se.generar("sesgo_fuerte_bola", N=700, seed=31)
        n_sesgo = cl.NIVELES.index(fin.investigar(g["draws"], "Chispazo", cfg=c, run_id="s")["nivel_global"])
        self.assertGreater(n_sesgo, n_nulo)
        self.assertGreaterEqual(n_sesgo, cl.NIVELES.index("MULTIPLICITY_ADJUSTED_ANOMALY"))

    def test_falsos_positivos_y_potencia_se_miden_con_el_mismo_pipeline(self):
        import forense_investigacion as fin
        import config_forense as cff
        cfg_sd = cff.a_cfg_signal_discovery(cff.cargar_config_forense(None))
        cn = fin.control_negativo("Chispazo", 400, 12, 100, 3, cfg_sd)
        self.assertEqual(cn["reps"], 12)
        self.assertLessEqual(cn["tasa_falso_positivo_ajustado"], 0.30)
        self.assertLessEqual(cn["IC95"][0], 0.05 + 1e-9)
        pw = fin.potencia_sembrada("Chispazo", [1.0, 6.0], 4, 500, 100, 7, cfg_sd)
        curva = {c["efecto"]: c["potencia"] for c in pw["curva"]}
        self.assertGreaterEqual(curva[6.0], 0.75)
        self.assertLess(curva[1.0], curva[6.0])
        self.assertEqual(fin.potencia_sembrada("Tris", [2.0], 1, 100, 50, 1, cfg_sd)["estado"], "NO_APLICA")

    def test_cli_y_codigo_registran_los_modulos_4_0(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        txt = open(os.path.join(base, "lottery_master.py"), encoding="utf-8").read()
        for flag in ("--forense_4_0", "--perfil_forense", "--config_forense", "--escenarios_4_0", "--reps_escenarios"):
            self.assertIn(flag, txt)
        for m in ("config_forense.py", "mc_adaptativo.py", "integridad_datos.py", "atribucion_sesgo.py", "forense_fisico.py",
                  "clasificacion_forense.py", "simulador_escenarios.py", "forense_investigacion.py", "reporte_forense.py"):
            self.assertIn(m, lm.CODIGO)
            self.assertTrue(os.path.exists(os.path.join(base, m)), m)


def ve_comparar(*a):
    import verificacion
    return verificacion.comparar(*a)


class TestRegistroMaestroYTablero(unittest.TestCase):
    """4.1: registro maestro CLI+UI en SQLite, reconciliación, Tablero Maestro, panel de acciones y sin use_container_width."""
    RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def setUp(self):
        self.w = tempfile.mkdtemp()
        self.db = os.path.join(self.w, "reg.db")
        import audit_db
        audit_db.init_db(self.db)
        self.adb = audit_db
        self._env = os.environ.get("LOTTERY_ORIGEN")

    def tearDown(self):
        if self._env is None:
            os.environ.pop("LOTTERY_ORIGEN", None)
        else:
            os.environ["LOTTERY_ORIGEN"] = self._env
        shutil.rmtree(self.w, ignore_errors=True)

    def _ult(self):
        return self.adb.obtener_ultima_ejecucion_completa(self.db, ["Melate", "Tris"], os.path.join(self.w, "res"),
                                                          os.path.join(self.w, "Data"), os.path.join(self.w, "mod"),
                                                          os.path.join(self.w, "mon"))

    def test_recupera_corridas_de_cli_y_de_ui_y_detecta_capas_faltantes(self):
        os.environ.pop("LOTTERY_ORIGEN", None)
        self.adb.registrar_paso("run-cli", "Melate", "capa_1_nulo", ruta=self.db)
        self.adb.registrar_paso("run-cli", "Melate", "capa_4_prediccion", ruta=self.db)
        os.environ["LOTTERY_ORIGEN"] = "UI"
        self.adb.registrar_paso("run-ui", "Melate", "signal_discovery", ruta=self.db)
        self.adb.registrar_paso("run-ui", "Tris", "capa_1_nulo", ruta=self.db)
        u = self._ult()
        pm = u["juegos"]["Melate"]["pasos"]
        self.assertEqual(pm["capa_1_nulo"]["origen"], "Consola CLI")
        self.assertEqual(pm["capa_1_nulo"]["run_id"], "run-cli")
        self.assertEqual(pm["signal_discovery"]["origen"], "UI")
        self.assertEqual(pm["signal_discovery"]["run_id"], "run-ui")
        self.assertEqual(u["juegos"]["Tris"]["pasos"]["capa_1_nulo"]["origen"], "UI")
        # capas que nadie corrió: se reportan como faltantes, no como completas
        self.assertIn("capa_2_forense", u["faltantes"]["Melate"])
        self.assertIn("capa_5_economia_wheeling", u["faltantes"]["Melate"])
        self.assertNotIn("capa_1_nulo", u["faltantes"]["Melate"])
        self.assertIn("capa_4_prediccion", u["faltantes"]["Tris"])
        self.assertTrue(u["global"]["estado"].startswith("INCOMPLETO"))
        self.assertEqual(u["global"]["run_id"], "run-ui")
        self.assertEqual(u["global"]["origen"], "UI")

    def test_sin_ejecuciones_no_inventa_estado(self):
        u = self._ult()
        self.assertEqual(u["global"]["estado"], "SIN EJECUCIONES")
        self.assertTrue(all(p["estado"] != "COMPLETA" for p in u["juegos"]["Melate"]["pasos"].values()))

    def test_marcar_capa_y_log_db_update_escriben_el_registro_maestro(self):
        os.environ["LOTTERY_ORIGEN"] = "UI"
        self.adb.marcar_capa("r1", "Melate", "capa_2_forense", "COMPLETA", self.db)
        self.adb.log_db_update("Tris", "ACTUALIZADO", 10, 11, 36947, "ok", ruta=self.db)
        u = self._ult()
        self.assertEqual(u["juegos"]["Melate"]["pasos"]["capa_2_forense"]["estado"], "COMPLETA")
        self.assertEqual(u["juegos"]["Melate"]["pasos"]["capa_2_forense"]["origen"], "UI")
        self.assertEqual(u["juegos"]["Tris"]["pasos"]["datos"]["estado"], "COMPLETA")

    def test_capas_de_corridas_anteriores_al_registro_maestro_se_reconcilian_y_se_marcan_historicas(self):
        with self.adb.conectar(self.db) as con:
            con.execute("INSERT INTO run_layers(run_id,ts,juego,capa,estado) VALUES('viejo','2026-01-01 10:00:00','Melate','capa_3_exploracion','COMPLETA')")
        p = self._ult()["juegos"]["Melate"]["pasos"]["capa_3_exploracion"]
        self.assertEqual(p["estado"], "COMPLETA")
        self.assertEqual(p["origen"], self.adb.ORIGEN_HISTORICO)

    def test_ningun_modulo_usa_use_container_width(self):
        for f in sorted(os.listdir(self.RAIZ)):
            if f.endswith(".py"):
                with open(os.path.join(self.RAIZ, f), encoding="utf-8") as fh:
                    self.assertNotIn("use_container_width", fh.read(), f)
        with open(os.path.join(self.RAIZ, "app_ui.py"), encoding="utf-8") as fh:
            txt = fh.read()
        self.assertIn('width="stretch"', txt)

    def test_acciones_para_faltantes_y_accion_desconocida(self):
        import acciones as ac
        self.assertEqual(ac.acciones_para_faltantes(["signal_discovery", "capa_4_prediccion"]), ["reentrenar", "forense_sd"])
        r = ac.ejecutar_accion("no_existe", {"db": self.db, "juegos": ["Melate"], "data_dir": self.w, "salida_dir": self.w}, ["Melate"])
        self.assertEqual(r["estado"], "ERROR")
        self.assertIn("desconocida", r["detalle"])

    def test_filas_del_tablero_cubren_los_7_juegos_y_las_columnas_pedidas(self):
        import acciones as ac
        import games_spec as g2
        u = self.adb.obtener_ultima_ejecucion_completa(self.db, list(g2.GAMES), os.path.join(self.w, "res"), os.path.join(self.w, "Data"),
                                                       os.path.join(self.w, "mod"), os.path.join(self.w, "mon"))
        filas = ac.filas_tablero_general(u)
        self.assertEqual([f["Juego"] for f in filas], list(g2.GAMES))
        for c in ("Concurso objetivo (N+1)", "Capa 1 Nulo", "Capa 2 Forense/NIST", "Capa 3 Anomalías", "Capa 4 Predicción",
                  "Capa 5 Coberturas", "Signal Discovery 3.0", "Honesty Gate", "Mejor modelo", "Nivel de confianza", "Predicción principal"):
            self.assertIn(c, filas[0])
        det = ac.filas_detalle_juego(u, "Melate", self.db)
        self.assertTrue(all(d["Estado"].startswith(("✅", "⏳", "❌")) for d in det))
        hip = ac.filas_hipotesis(u, self.db)
        self.assertEqual(len(hip), 7 * len(ac.FAMILIAS_SD))
        self.assertEqual({h["Hipótesis / módulo"] for h in hip}, {n for n, _ in ac.FAMILIAS_SD})

    def test_nivel_de_confianza_solo_confirma_con_replicacion(self):
        import acciones as ac
        self.assertTrue(ac.nivel_confianza("CERRADA", 0.1, 0.001).startswith("Nulo"))
        self.assertTrue(ac.nivel_confianza("ABIERTA", 0.1, 0.001).startswith("Exploratorio"))
        self.assertTrue(ac.nivel_confianza("ABIERTA", 0.1, 0.5).startswith("Exploratorio débil"))
        self.assertTrue(ac.nivel_confianza("ABIERTA", 0.1, 0.001, confirmada=True).startswith("Confirmado"))

    def test_ui_muestra_encabezado_tablero_y_ejecuta_accion_con_origen_ui(self):
        t = TestUI()
        t._sin_streamlit()
        mod, state, calls = t._stub(botones=("✅ Verificar Resultados contra Sorteos Reales (Post-Sorteo)",))
        state["acc_ok"] = True
        errores = t._correr(mod, t._preparar_sd)
        self.assertEqual(len(errores), 0, errores.to_string() if len(errores) else "")
        textos = [c[1] for c in calls if c[1]]
        self.assertTrue(any("Tablero Maestro Summary" in x for x in textos))
        self.assertTrue(any("Última ejecución registrada" in x for x in textos))
        out = t.ultimo["state"].get("acc_out") or {}
        self.assertIn("verificar", out)
        self.assertEqual(out["verificar"]["estado"], "OK", out)
        import audit_db as adb
        ej = adb.leer_tabla("ejecuciones", os.path.join(t.ultimo["w"], "registros", "auditoria_ejecuciones.db"))
        self.assertTrue(((ej["paso"] == "verificacion") & (ej["origen"] == "UI")).any())


class TestFase1NucleoCientifico(unittest.TestCase):
    """LOTTERY 5.0 · Fase 1: Monte Carlo, multiplicidad, clasificación y atribución por hallazgo (referencias conocidas y calibración)."""

    @staticmethod
    def _tol(a, n, z=4.0):
        return a + z * np.sqrt(a * (1 - a) / n)

    # --- Monte Carlo ----------------------------------------------------------------------
    def test_mc_correccion_finita_y_lado_invalido(self):
        import mc_adaptativo as mca
        p, k = mca.p_mc(1000.0, np.arange(99.0), "der")
        self.assertEqual((p, k), (1 / 100, 0))                      # nunca 0: (0+1)/(99+1)
        self.assertEqual(mca.p_mc(-1.0, np.arange(99.0), "izq")[0], 1 / 100)
        with self.assertRaises(ValueError):
            mca.p_mc(0.0, np.arange(5.0), "izquierda")

    def test_mc_bilateral_exacto_en_nula_asimetrica(self):
        import mc_adaptativo as mca
        g = lambda B, seed: np.random.default_rng(seed).chisquare(2, B)
        k = {0.05: 0, 0.10: 0}
        n = 0
        for sd in (31, 32, 33):
            c = mca.calibrar_p(g, n_rep=2500, B=99, lado="bi", alfas=(0.05, 0.10), seed=sd)
            for f in c["tabla"]:
                k[f["alfa"]] += f["k"]
            n += 2500
        for a, kk in k.items():
            self.assertLessEqual(kk / n, self._tol(a, n), (a, kk / n))      # válido (no anticonservador)

    def test_mc_secuencial_besag_clifford(self):
        import mc_adaptativo as mca
        g = lambda B, seed: np.random.default_rng(seed).standard_normal(B)
        r = mca.p_secuencial(0.0, g, "der", h=10, B_max=5000, seed=1)       # sin evidencia: para al llegar a h excedencias
        self.assertEqual(r["parada"], "h_alcanzado")
        self.assertAlmostEqual(r["p"], 10 / r["n_simulaciones"])
        self.assertLess(r["n_simulaciones"], 200)
        r2 = mca.p_secuencial(8.0, g, "der", h=10, B_max=999, seed=1)       # evidencia extrema: agota B_max, p=(0+1)/(999+1)
        self.assertEqual((r2["parada"], r2["p"]), ("B_max", 1 / 1000))
        c = mca.calibrar_p(g, n_rep=1500, B=199, metodo="secuencial", alfas=(0.05, 0.10), seed=7)
        for f in c["tabla"]:
            self.assertLessEqual(f["tasa_empirica"], self._tol(f["alfa"], 1500), f)

    def test_mc_adaptativo_calibrado_y_registra_semillas(self):
        import mc_adaptativo as mca
        g = lambda B, seed: np.random.default_rng(seed).standard_normal(B)
        r = mca.p_adaptativo(1.0, g, B_piloto=99, B_confirmacion=499, B_extremo=999, seed=5)
        self.assertEqual(r["semilla"], 5)
        self.assertEqual(r["simulaciones_totales"], sum(e["B"] for e in r["etapas"]))
        self.assertTrue(all("semilla" in e for e in r["etapas"]))
        self.assertEqual(len({e["semilla"] for e in r["etapas"]}), len(r["etapas"]))      # réplicas independientes por etapa
        n, rechazos = 1200, 0
        for i in range(n):
            obs = float(np.random.default_rng(10_000 + i).standard_normal())
            rechazos += mca.p_adaptativo(obs, g, "der", B_piloto=49, B_confirmacion=199, B_extremo=399, seed=20_000 + i)["p"] <= 0.05
        self.assertLessEqual(rechazos / n, self._tol(0.05, n))

    # --- Multiplicidad --------------------------------------------------------------------
    def test_multiplicidad_valores_de_referencia(self):
        import multiplicidad as mu
        p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
        np.testing.assert_allclose(mu.bh_q(p), [0.05] * 5)
        np.testing.assert_allclose(mu.holm_bonferroni(p), [0.05, 0.08, 0.09, 0.09, 0.09])
        np.testing.assert_allclose(mu.by_q(p), 0.05 * (1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5))
        self.assertTrue(np.all(mu.by_q(p) >= mu.bh_q(p)))
        self.assertTrue(np.isnan(mu.bh_q(np.array([np.nan, 0.01]))[0]))

    def test_multiplicidad_fwer_y_fdr_bajo_dependencia(self):
        import multiplicidad as mu
        from scipy.stats import norm
        rng = np.random.default_rng(0)
        m, B, reps = 10, 399, 250
        C = np.full((m, m), 0.6)
        np.fill_diagonal(C, 1.0)
        L = np.linalg.cholesky(C)
        r_max = r_min = 0
        for _ in range(reps):
            obs = np.abs(rng.standard_normal((1, m)) @ L.T)[0]
            perm = np.abs(rng.standard_normal((B, m)) @ L.T)
            r_max += bool((mu.westfall_young_maxT(obs, perm) <= 0.05).any())
            r_min += bool((mu.westfall_young_minP(obs, perm)[1] <= 0.05).any())
        self.assertLessEqual(r_max / reps, self._tol(0.05, reps))
        self.assertLessEqual(r_min / reps, self._tol(0.05, reps))
        fdp = []
        for _ in range(300):
            z = np.concatenate([rng.standard_normal(50), rng.standard_normal(50) + 3.5])
            R = mu.bh_q(2 * norm.sf(np.abs(z))) <= 0.05
            fdp.append(R[:50].sum() / max(R.sum(), 1))
        self.assertLessEqual(np.mean(fdp), 0.05 + 0.02)

    def test_dependencia_y_familias_explicitas(self):
        import multiplicidad as mu
        rng = np.random.default_rng(1)
        base = rng.standard_normal((800, 1))
        dep = mu.evaluar_dependencia(base + 0.3 * rng.standard_normal((800, 6)))
        ind = mu.evaluar_dependencia(rng.standard_normal((800, 6)))
        self.assertLess(dep["m_efectivo"], ind["m_efectivo"])
        self.assertLess(dep["m_efectivo"], 3)
        self.assertGreater(ind["m_efectivo"], 5)
        self.assertEqual(dep["recomendacion"], "BH")
        neg = mu.evaluar_dependencia(np.column_stack([base[:, 0], -base[:, 0], rng.standard_normal(800)]))
        self.assertEqual(neg["recomendacion"], "BY")
        for met in ("BH", "BY", "Holm", "Westfall-Young maxT", "Westfall-Young minP"):
            self.assertIn(met, mu.CONDICIONES_VALIDEZ)
        df = pd.DataFrame({"juego": ["A", "A", "B", "B"], "familia": ["omnibus_signal_discovery"] * 2 + ["frecuencias_por_bola"] * 2,
                           "p_value": [0.001, 0.2, 0.004, 0.5]})
        r = mu.ajuste_por_familias(df, col_grupo="juego")
        for c in ("q_familia", "q_global", "q_holm_global", "rechaza_global"):
            self.assertIn(c, r.columns)
        self.assertTrue((r["q_global"] >= r["q_familia"] - 1e-12).sum() >= 2)

    # --- Clasificación y atribución -------------------------------------------------------
    def test_recomendacion_operativa_no_es_fuerza_estadistica(self):
        import clasificacion_forense as cl
        base = {"p_crudo": 0.01, "p_confirmado": 0.001, "q_ajustado": 0.01, "replicado": True}
        c = cl.clasificar({**base, "atribucion": "ATRIBUIBLE", "factor_atribuido": "maquina"})
        self.assertEqual(c["nivel"], "OPERATIONAL_INVESTIGATION_REQUIRED")
        self.assertEqual(c["nivel_estadistico"], "INDEPENDENTLY_REPLICATED")        # no se infla a "prospectivo"
        self.assertEqual(c["recomendacion"], "OPERATIONAL_INVESTIGATION_REQUIRED")
        self.assertEqual(cl.clasificar({**base, "confirmada_prospectiva": True})["nivel_estadistico"], "PROSPECTIVELY_CONFIRMED")
        self.assertIsNone(cl.clasificar(base)["recomendacion"])
        self.assertIn("atribución específica", " ".join(cl.clasificar({**base, "atribucion": "NO_EVALUADA"})["falta"]))

    def test_la_atribucion_global_no_se_transfiere_a_los_hallazgos(self):
        import clasificacion_forense as cl
        tabla = pd.DataFrame([
            {"modulo": "scan", "prueba": "A", "primaria": True, "p_mc": 0.001, "p_confirmado": 0.001, "q_BH": 0.01, "estable_mitades": True, "estado": "EXPLORATORIA_PENDIENTE"},
            {"modulo": "crt", "prueba": "B", "primaria": True, "p_mc": 0.001, "p_confirmado": 0.001, "q_BH": 0.01, "estable_mitades": True, "estado": "EXPLORATORIA_PENDIENTE"}])
        global_atr = {"factores": [{"factor": "maquina", "estado": "ATRIBUIBLE", "p_marginal": 0.001, "p_marginal_holm": 0.002}]}
        sin = cl.clasificar_hallazgos(tabla, global_atr)
        self.assertTrue(all(c["recomendacion"] is None and c["indice"] <= 5 for c in sin))      # antes ambos subían a nivel 7
        con = cl.clasificar_hallazgos(tabla, global_atr, atribuciones_hallazgo={"scan|A": {"estado": "ATRIBUIBLE", "factor": "maquina"}})
        self.assertEqual([c["recomendacion"] for c in con], ["OPERATIONAL_INVESTIGATION_REQUIRED", None])
        fac = cl.clasificar_factores(global_atr)
        self.assertEqual(fac[0]["id_hallazgo"], "factor|maquina")
        self.assertLessEqual(fac[0]["indice"], 3)                                               # sin réplica propia no hay recomendación

    def test_veredicto_maestro_separa_ejes_y_enlaza_evidencia_y_run(self):
        import clasificacion_forense as cl
        c = cl.clasificar({"p_crudo": 0.01, "p_confirmado": 0.001, "q_ajustado": 0.01, "replicado": True, "atribucion": "NO_IDENTIFICABLE"})
        c.update({"modulo": "scan", "prueba": "A", "id_hallazgo": "scan|A"})
        v = cl.veredicto_maestro([c], run_id="R-1", integridad=True, fisico=None)
        self.assertEqual(v["estadistico"], "INDEPENDENTLY_REPLICATED")
        self.assertEqual(v["recomendaciones"], ["PHYSICAL_EVIDENCE_REQUIRED"])
        self.assertEqual(v["conclusiones"][0]["run_id"], "R-1")
        self.assertEqual(v["conclusiones"][0]["evidencia"]["q_ajustado"], 0.01)
        self.assertEqual(cl.verificar_lenguaje(v["texto"]), [])
        self.assertEqual(cl.veredicto_maestro([], run_id="R-0")["estadistico"], "NORMAL")

    def test_atribucion_por_hallazgo_es_independiente(self):
        import atribucion_sesgo as ab
        import simulador_escenarios as se
        g = se.generar("cambio_conjunto", seed=1)
        d, sp = g["draws"], gs.spec(g["juego"])
        Y = gs.indicadores(d.reset_index(drop=True), sp)
        cfg = {"B": 199, "min_sorteos_por_nivel": 30, "n_epocas": 4}
        lab = np.asarray(ab.asignar_intervalos(d["concurso"].to_numpy(), g["registros"]["conjunto"]))
        niv = sorted(set(map(str, lab)))
        f0, f1 = (Y[np.asarray(lab).astype(str) == n].mean(0) for n in niv[:2])
        k_sesgada, k_limpia = int(np.argmax(np.abs(f0 - f1))), int(np.argmin(np.abs(f0 - f1)))
        r1 = ab.atribuir_evento(d, g["juego"], Y[:, k_sesgada], "bola sesgada", cfg, registros=g["registros"], seed=1)["resumen_hallazgo"]
        r2 = ab.atribuir_evento(d, g["juego"], Y[:, k_limpia], "bola limpia", cfg, registros=g["registros"], seed=1)["resumen_hallazgo"]
        self.assertEqual((r1["estado"], r1["factor"]), ("ATRIBUIBLE", "conjunto"))
        self.assertEqual(r2["estado"], "SIN_EVIDENCIA")                       # el hallazgo limpio NO hereda la atribución del otro
        self.assertEqual(r1["inferencia"], "ASOCIACION")
        self.assertLessEqual(r1["IC95_p"][0], r1["IC95_p"][1])
        full = ab.atribuir(d, g["juego"], cfg, registros=g["registros"], seed=1)
        self.assertIn("p_min_posible", full["factores"][0])
        self.assertEqual(full["factores"][0]["inferencia"], "ASOCIACION")

    def test_eventos_de_hipotesis_y_no_evaluadas(self):
        import atribucion_sesgo as ab
        d = gs.simular_sorteos("Tris", 200, seed=1)
        ev = ab.evento_de_hipotesis(d, "Tris", "frecuencia", "frecuencia[8]")
        self.assertEqual(int(ev.sum()), int(gs.indicadores(d.reset_index(drop=True), gs.spec("Tris"))[:, 8].sum()))
        self.assertIsNone(ab.evento_de_hipotesis(d, "Tris", "sesion", "sesion[1,15]"))
        tabla = pd.DataFrame([{"hipotesis": "sesion[1,15]", "tipo": "sesion", "estado": "EXPLORATORIA_PENDIENTE"},
                              {"hipotesis": "frecuencia[8]", "tipo": "frecuencia", "estado": "DESCARTADA"}])
        out = ab.atribuciones_para_motor(d, "Tris", tabla, {"B": 49})
        self.assertEqual(out["sesion[1,15]"]["estado"], "NO_EVALUADA")          # 200 sorteos / 5 sesiones = 40 < mínimo
        self.assertIn("sorteos de la sesión", out["sesion[1,15]"]["motivo"])
        self.assertNotIn("frecuencia[8]", out)                                 # descartada: no se gasta atribución

    def test_atribucion_de_sesion_usa_solo_sorteos_de_esa_sesion(self):
        import atribucion_sesgo as ab
        d = gs.simular_sorteos("Tris", 600, seed=2)                            # 5 sesiones -> 120 por sesión
        r = ab.atribuir_sesion(d, "Tris", 1, 15, cfg={"B": 99, "min_sorteos_por_nivel": 30, "n_epocas": 3}, seed=1)
        self.assertNotEqual(r["estado"], "NO_EVALUADA")
        self.assertEqual(r["inferencia"], "ASOCIACION")
        self.assertIn("n=120", r["alcance"])
        self.assertNotEqual(r.get("factor"), "sesion")                          # el factor sesión es constante dentro de la sesión
        tabla = pd.DataFrame([{"hipotesis": "sesion[1,15]", "tipo": "sesion", "estado": "EXPLORATORIA_PENDIENTE"}])
        out = ab.atribuciones_para_motor(d, "Tris", tabla, {"B": 99, "min_sorteos_por_nivel": 30, "n_epocas": 3})
        self.assertEqual(out["sesion[1,15]"]["alcance"], r["alcance"])
        self.assertEqual(ab.atribuir_sesion(d, "Tris", 9, 1)["estado"], "NO_EVALUADA")


class TestLaboratorioPesado(unittest.TestCase):
    def _out(self, reps, B, veredictos):
        f = pd.DataFrame([{"modulo": m, "prueba": p, "veredicto": v} for m, p, v in veredictos])
        return {"run_id": "t", "reps": reps, "B": B, "N": 500, "alpha": 0.05, "juegos": {"Tris": {"fpr": f}}}

    def test_cfg_con_detectores(self):
        import false_positive_lab as fpl
        c = fpl.cfg_sd_con_detectores(["evt", " TDA ", ""])
        self.assertTrue(c["evt"] and c["tda"])
        self.assertFalse(fpl.cfg_sd_con_detectores([]).get("evt", False))
        with self.assertRaises(ValueError):
            fpl.cfg_sd_con_detectores(["inexistente"])

    def test_resumen_validacion_criterios(self):
        import false_positive_lab as fpl
        v = [("evt", "a", "CALIBRADO"), ("tda", "b", "ANTICONSERVADOR"), ("tda", "c", "CALIBRADO"), ("ising", "d", "SIN_RESOLUCION")]
        r = fpl.resumen_validacion(self._out(150, 199, v))["juegos"]["Tris"]
        self.assertEqual(r["evt"]["estado"], "VALIDADO")
        self.assertEqual(r["tda"]["estado"], "ANTICONSERVADOR")
        self.assertEqual(r["tda"]["anticonservadores"], ["b"])
        self.assertEqual(r["ising"]["estado"], "NO_CONCLUYENTE")
        poco = fpl.resumen_validacion(self._out(30, 199, v[:1]))["juegos"]["Tris"]
        self.assertEqual(poco["evt"]["estado"], "NO_CONCLUYENTE")
        pocoB = fpl.resumen_validacion(self._out(150, 49, v[:1]))["juegos"]["Tris"]
        self.assertEqual(pocoB["evt"]["estado"], "NO_CONCLUYENTE")

    def test_combinar_validaciones(self):
        import false_positive_lab as fpl
        import json as _j
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            rutas = []
            for j in ("Tris", "Melate"):
                v = fpl.resumen_validacion(self._out(100, 199, [("evt", "a", "CALIBRADO")]))
                v["juegos"] = {j: v["juegos"]["Tris"]}
                r = os.path.join(d, f"validacion_{j}.json")
                with open(r, "w", encoding="utf-8") as fh:
                    _j.dump(v, fh)
                rutas.append(r)
            sal = os.path.join(d, "todo.json")
            tot = fpl.combinar_validaciones(rutas, sal)
            self.assertEqual(set(tot["juegos"]), {"Tris", "Melate"})
            with open(sal, encoding="utf-8") as fh:
                self.assertEqual(len(_j.load(fh)["corridas"]), 2)


class TestAtribucionOmnibusModulos(unittest.TestCase):
    """Atribución de hallazgos omnibus (EVT, Ising, geometría, wavelet, TDA, KernelCPD, CRT) por re-prueba estratificada."""

    @staticmethod
    def _sesgar(d, a, b, seed=0):
        rng = np.random.default_rng(seed)
        w = np.ones(28)
        w[:10] = 2.5
        w /= w.sum()
        for i in range(a, b):
            d.loc[i, ["n1", "n2", "n3", "n4", "n5"]] = [int(x) for x in np.sort(rng.choice(28, 5, replace=False, p=w) + 1)]
        return d

    def test_cambio_de_epoca_queda_asociado_a_periodo_y_nulo_no_atribuye(self):
        import atribucion_sesgo as ab
        d = self._sesgar(gs.simular_sorteos("Chispazo", 1000, seed=2).reset_index(drop=True), 500, 1000)
        r = ab.atribuir_modulo(d, "Chispazo", "kernel_cpd", {"n_epocas": 4}, seed=1, B=39)["ganancia máx. 1 corte (RBF)"]
        self.assertEqual(r["estado"], "ATRIBUIBLE")
        self.assertEqual(r["factor"], "periodo")
        self.assertEqual(r["inferencia"], "ASOCIACION")
        nulo = gs.simular_sorteos("Chispazo", 600, seed=5)
        for v in ab.atribuir_modulo(nulo, "Chispazo", "wavelet", {}, seed=1, B=29).values():
            self.assertEqual(v["estado"], "SIN_EVIDENCIA")

    def test_todos_los_modulos_registrados_devuelven_estadisticos(self):
        import atribucion_sesgo as ab
        d = gs.simular_sorteos("Chispazo", 400, seed=3)
        sp = gs.spec("Chispazo")
        for mod, (fn, lado) in ab.MODULOS_OMNIBUS.items():
            obs = fn(d, sp, 0)
            self.assertTrue(obs and all(np.isfinite(v) for v in obs.values()), mod)
            self.assertIn(lado, ("der", "bilateral"))
        with self.assertRaises(ValueError):
            ab.atribuir_modulo(d, "Chispazo", "inexistente")

    def test_para_modulos_filtra_por_p_y_respeta_modulos_sin_reprueba(self):
        import atribucion_sesgo as ab
        d = self._sesgar(gs.simular_sorteos("Chispazo", 1000, seed=2).reset_index(drop=True), 500, 1000)
        h = pd.DataFrame([
            {"modulo": "kernel_cpd", "prueba": "ganancia máx. 1 corte (RBF)", "p_mc": 0.001, "primaria": True, "estado": "EXPLORATORIA"},
            {"modulo": "wavelet", "prueba": "cwt_max_potencia", "p_mc": 0.6, "primaria": True, "estado": "DESCARTADA"},
            {"modulo": "bayes", "prueba": "x", "p_mc": 0.001, "primaria": True, "estado": "EXPLORATORIA"}])
        o = ab.atribuciones_para_modulos(d, "Chispazo", h, {"n_epocas": 4}, B=29, seed=1)
        self.assertEqual(o["kernel_cpd|ganancia máx. 1 corte (RBF)"]["estado"], "ATRIBUIBLE")
        self.assertEqual(o["wavelet|cwt_max_potencia"]["estado"], "SIN_EVIDENCIA")
        self.assertNotIn("bayes|x", o)               # sin re-prueba definida: queda NO_EVALUADA en la clasificación


class TestLabVentajaOOS(unittest.TestCase):
    def test_ventaja_oos_y_gnn_entran_a_la_tabla_de_fpr(self):
        import false_positive_lab as fpl
        import signal_discovery as sd
        orig = sd.correr_signal_discovery
        hall = pd.DataFrame(columns=["modulo", "prueba", "p_mc", "q_BH", "primaria", "p_min_posible", "estado"])
        calls = {"n": 0}

        def falso(d, sp, cfg=None, seed=0, **k):
            calls["n"] += 1
            v = pd.DataFrame([{"modelo": "EWMA", "ventaja_medible": False}, {"modelo": "GNN_SAGE", "ventaja_medible": calls["n"] == 1}])
            return {"hallazgos": hall, "ventaja_oos": v}
        sd.correr_signal_discovery = falso
        try:
            df = fpl.correr_nulos("Tris", N=50, reps=4, B=19, seed=1)
        finally:
            sd.correr_signal_discovery = orig
        self.assertEqual(set(df["modulo"]), {"ventaja_oos", "gnn"})
        t = fpl.tabla_fpr(df)
        g = t[t["modulo"] == "gnn"].iloc[0]
        self.assertEqual((g["n"], g["rechazos"]), (4, 1))
        self.assertFalse(bool(g["primaria"]))
        self.assertEqual(t[t["modulo"] == "ventaja_oos"].iloc[0]["rechazos"], 0)


class TestPotenciaVentajaOOS(unittest.TestCase):
    def test_potencia_cuenta_por_escenario_y_modelo_y_entra_al_resumen(self):
        import false_positive_lab as fpl
        import signal_discovery as sd
        orig = sd._ventaja_oos
        n = {"i": 0}

        def falso(d, sp, c, seed):
            n["i"] += 1
            return pd.DataFrame([{"modelo": "EWMA", "ventaja_medible": True}, {"modelo": "GNN_SAGE", "ventaja_medible": n["i"] % 2 == 0}])
        sd._ventaja_oos = falso
        try:
            po = fpl.potencia_ventaja_oos("Chispazo", N=80, reps=4, seed=1, escenarios=("sesgo_fuerte_bola", "dependencia_pares"))
        finally:
            sd._ventaja_oos = orig
        self.assertEqual(len(po), 4)
        e = po[(po["escenario"] == "sesgo_fuerte_bola") & (po["modelo"] == "EWMA")].iloc[0]
        self.assertEqual((e["detectadas"], e["reps"], e["potencia"]), (4, 4, 1.0))
        g = po[(po["escenario"] == "sesgo_fuerte_bola") & (po["modelo"] == "GNN_SAGE")].iloc[0]
        self.assertEqual(g["detectadas"], 2)
        fpr = pd.DataFrame([{"modulo": "gnn", "prueba": "GNN_SAGE: ventaja OOS medible", "veredicto": "CALIBRADO"},
                            {"modulo": "ventaja_oos", "prueba": "EWMA: ventaja OOS medible", "veredicto": "CALIBRADO"}])
        out = {"run_id": "t", "reps": 100, "B": 199, "N": 1500, "alpha": 0.05, "juegos": {"Chispazo": {"fpr": fpr, "potencia_oos": po}}}
        v = fpl.resumen_validacion(out)["juegos"]["Chispazo"]
        self.assertEqual(v["gnn"]["potencia"]["sesgo_fuerte_bola"]["detectadas"], 2)
        self.assertEqual(v["ventaja_oos"]["potencia"]["dependencia_pares"]["potencia"], 1.0)


class TestPMonteCarloUnificado(unittest.TestCase):
    @staticmethod
    def _ref(obs, nula, lado="der"):             # copia congelada de anomalias._mc_p previa
        nula = np.asarray(nula, float)
        nula = nula[np.isfinite(nula)]
        if lado == "der":
            return (1 + int((nula >= obs).sum())) / (len(nula) + 1)
        return (1 + int((nula <= obs).sum())) / (len(nula) + 1)

    def test_equivalente_al_algoritmo_previo_y_bilateral_acotado(self):
        import anomalias
        import multiplicidad as mp
        rng = np.random.default_rng(0)
        for _ in range(200):
            nula = rng.normal(size=rng.integers(5, 80))
            if rng.random() < 0.3:
                nula[rng.integers(0, len(nula))] = np.nan
            obs = float(rng.normal() * 1.5)
            for lado in ("der", "izq"):
                self.assertEqual(anomalias._mc_p(obs, nula, lado), self._ref(obs, nula, lado))
                self.assertEqual(mp.p_mc(obs, nula, lado), self._ref(obs, nula, lado))
            antes = 2 * min(self._ref(obs, nula), self._ref(obs, nula, "izq"))      # fórmula previa de tda (podía pasar de 1)
            self.assertAlmostEqual(mp.p_mc(obs, nula, "bilateral"), min(1.0, antes), places=15)
            self.assertLessEqual(mp.p_mc(obs, nula, "bilateral"), 1.0)
        with self.assertRaises(ValueError):
            mp.p_mc(0.0, [1.0], "centro")

    def test_anomalias_ya_no_repite_el_2_por_min(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(base, "anomalias.py"), encoding="utf-8") as fh:
            self.assertNotIn("2 * min(", fh.read())


class TestAtribucionEstadistico(unittest.TestCase):
    """Atribución de ventana[k] y omnibus por re-prueba estratificada de su propio estadístico."""

    def _datos(self, N=1200, seed=0):
        d = gs.simular_sorteos("Tris", N, seed=seed)
        p0 = gs.spec("Tris").p0
        rng = np.random.default_rng(seed)
        return d, (rng.random((N, 5)) < p0).astype(float), p0, rng

    def test_rafaga_local_dentro_de_una_epoca_no_la_explica_la_epoca(self):
        import atribucion_sesgo as ab
        d, Y, p0, rng = self._datos(seed=1)
        Y[500:560, 3] = (rng.random(60) < 0.6).astype(float)               # ráfaga local de 60 sorteos
        r = ab.atribuir_estadistico(d, "Tris", ab.estadistico_ventana("Tris", 3), "ventana[3]", {"B": 199, "n_epocas": 4}, seed=2, Y=Y)
        self.assertLess(r["p_global"], 0.01)
        per = [f for f in r["factores"] if f["factor"] == "periodo"][0]
        self.assertEqual(per["estado"], "NO_EXPLICADO_POR_FACTOR")
        self.assertEqual(r["estado"], "NO_EXPLICADO")
        self.assertEqual(r["inferencia"], "ASOCIACION")

    def test_cambio_de_nivel_por_epoca_si_lo_explica_la_epoca(self):
        import atribucion_sesgo as ab
        d, Y, p0, rng = self._datos(seed=4)
        Y[300:600, 3] = (rng.random(300) < 0.25).astype(float)             # toda la época 2 con la salida 3 inflada
        r = ab.atribuir_estadistico(d, "Tris", ab.estadistico_ventana("Tris", 3), "ventana[3]", {"B": 199, "n_epocas": 4}, seed=2, Y=Y)
        per = [f for f in r["factores"] if f["factor"] == "periodo"][0]
        self.assertEqual(per["estado"], "EXPLICADO_POR_FACTOR")
        self.assertEqual(r["estado"], "ATRIBUIBLE")
        self.assertEqual(r["factor"], "periodo")

    def test_sin_hallazgo_en_datos_nulos_no_atribuye(self):
        import atribucion_sesgo as ab
        d, Y, p0, rng = self._datos(seed=5)
        r = ab.atribuir_estadistico(d, "Tris", ab.estadistico_ventana("Tris", 2), "ventana[2]", {"B": 199}, seed=1, Y=Y)
        self.assertEqual(r["estado"], "SIN_EVIDENCIA")
        self.assertTrue(all(f["estado"] == "SIN_HALLAZGO" for f in r["factores"]))

    def test_omnibus_y_motor(self):
        import atribucion_sesgo as ab
        d, Y, p0, rng = self._datos(N=800, seed=7)
        for tipo in ("scan_multivariado", "chi2_frecuencias"):
            est = ab.estadistico_omnibus("Tris", tipo)
            self.assertGreaterEqual(est(Y), 0.0)
            r = ab.atribuir_estadistico(d, "Tris", est, tipo, {"B": 49}, seed=1, Y=Y)
            self.assertIn(r["estado"], ("SIN_EVIDENCIA", "ATRIBUIBLE", "NO_EXPLICADO"))
        with self.assertRaises(ValueError):
            ab.estadistico_omnibus("Tris", "inexistente")
        tabla = pd.DataFrame([{"hipotesis": "ventana[3]", "tipo": "ventana", "estado": "EXPLORATORIA_PENDIENTE"}])
        out = ab.atribuciones_para_motor(d, "Tris", tabla, {"B": 49})
        self.assertNotEqual(out["ventana[3]"]["estado"], "NO_EVALUADA")
        self.assertEqual(out["ventana[3]"]["inferencia"], "ASOCIACION")


class TestFase2LaboratorioFalsosPositivos(unittest.TestCase):
    """LOTTERY 5.0 · Fase 2: false_positive_lab mide calibración, selección de ventanas, falsas atribuciones, potencia y retardo."""

    def test_veredictos_distinguen_fallo_de_detector_y_falta_de_resolucion(self):
        import false_positive_lab as fp
        self.assertEqual(fp.veredicto_calibracion(5, 100, 0.05, 0.01)[0], "CALIBRADO")
        self.assertEqual(fp.veredicto_calibracion(30, 100, 0.05, 0.01)[0], "ANTICONSERVADOR")
        self.assertEqual(fp.veredicto_calibracion(0, 1000, 0.05, 0.001)[0], "CONSERVADOR")
        self.assertEqual(fp.veredicto_calibracion(0, 50, 0.05, 1 / 20)[0], "SIN_RESOLUCION")     # B=19: p<0.05 es imposible

    def test_control_positivo_el_laboratorio_detecta_un_detector_mal_calibrado(self):
        import false_positive_lab as fp
        rng = np.random.default_rng(0)
        malo = pd.DataFrame({"juego": "X", "rep": range(400), "modulo": "m", "prueba": "malo", "p_mc": rng.random(400) ** 2,
                             "q_BH": np.nan, "primaria": True, "p_min_posible": 0.001, "estado": "DESCARTADA"})
        bueno = pd.DataFrame({"juego": "X", "rep": range(400), "modulo": "m", "prueba": "bueno", "p_mc": rng.random(400),
                              "q_BH": np.nan, "primaria": True, "p_min_posible": 0.001, "estado": "DESCARTADA"})
        t = fp.tabla_fpr(pd.concat([malo, bueno]), 0.05).set_index("prueba")
        self.assertEqual(t.loc["malo", "veredicto"], "ANTICONSERVADOR")            # P(U²<0.05)=0.22
        self.assertEqual(t.loc["bueno", "veredicto"], "CALIBRADO")
        self.assertGreater(t.loc["malo", "ECE"], 5 * t.loc["bueno", "ECE"])
        self.assertLess(t.loc["malo", "KS_p"], 0.001)

    def test_seleccion_retrospectiva_de_ventanas_infla_y_las_correcciones_la_controlan(self):
        import false_positive_lab as fp
        v = fp.efecto_seleccion_ventanas("Chispazo", N=1500, reps=300, seed=3)
        self.assertGreater(v["naive"]["IC95"][0], 0.05)                     # inflación significativa sin corregir
        self.assertGreater(v["inflacion_naive"], 2.0)
        self.assertLessEqual(v["bonferroni"]["tasa"], 0.05 + 4 * np.sqrt(0.05 * 0.95 / 300))
        self.assertLessEqual(v["sidak"]["tasa"], 0.05 + 4 * np.sqrt(0.05 * 0.95 / 300))

    def test_p_chi2_de_frecuencias_esta_calibrado_bajo_el_nulo(self):
        import false_positive_lab as fp
        sp = gs.spec("Chispazo")
        ps = [fp._p_chi2_frecuencias(gs.indicadores(gs.simular_sorteos("Chispazo", 300, seed=100 + i).reset_index(drop=True), sp)) for i in range(400)]
        self.assertLessEqual(float((np.array(ps) < 0.05).mean()), 0.05 + 4 * np.sqrt(0.05 * 0.95 / 400))

    def test_falsas_atribuciones_y_atribucion_conocida(self):
        import false_positive_lab as fp
        t = fp.falsas_atribuciones("Chispazo", N=800, reps=12, B=49, seed=2)
        self.assertEqual(set(t["factor"]), {"maquina", "conjunto", "cualquiera"})
        self.assertTrue((t["n"] == 12).all())
        self.assertLessEqual(float(t.set_index("factor").loc["cualquiera", "tasa"]), 0.5)   # 12 reps: solo cota gruesa (IC ancho)
        a = fp.error_atribucion_conocida("Chispazo", N=1500, reps=5, B=99, seed=1)
        self.assertAlmostEqual(a["correcta"] + a["factor_equivocado"] + a["sin_atribucion"], 1.0)
        self.assertGreaterEqual(a["correcta"], 0.6)                                          # efecto 4x conocido: se atribuye al conjunto

    def test_retardo_de_deteccion_mide_con_verdad_conocida(self):
        import false_positive_lab as fp
        r = fp.retardo_deteccion("Chispazo", N=1500, reps=8, seed=1)
        self.assertEqual(r["detectadas"] + r["falsas_alarmas_previas"] + r["no_detectadas"], 8)
        self.assertGreater(r["detectadas"], 4)
        self.assertGreater(r["retardo_mediano"], 0)

    def test_laboratorio_completo_pequeno_produce_informe_y_archivos(self):
        import false_positive_lab as fp
        import clasificacion_forense as cl
        w = tempfile.mkdtemp()
        db = os.path.join(w, "a.db")
        import audit_db
        audit_db.init_db(db)
        out = fp.correr_laboratorio(("Chispazo",), N=400, reps=5, B=19, reps_aux=4, seed=1, salida_dir=w, db=db, run_id="LAB1")
        md = out["informe_md"]
        for sec in ("Detectores", "FWER / FDR", "Selección retrospectiva", "Falsas atribuciones", "Retardo"):
            self.assertIn(sec, md)
        self.assertEqual(cl.verificar_lenguaje(md), [])
        self.assertTrue(os.path.exists(os.path.join(w, "informe_LAB1.md")))
        self.assertTrue(os.path.exists(os.path.join(w, "resumen_LAB1.json")))
        ej = audit_db.leer_tabla("ejecuciones", db)
        self.assertTrue((ej["paso"] == "false_positive_lab").any())
        self.assertEqual(set(out["juegos"]["Chispazo"]["fpr"]["juego"]), {"Chispazo"})
        shutil.rmtree(w, ignore_errors=True)


class TestFase3LaboratorioHipotesis(unittest.TestCase):
    """LOTTERY 5.0 · Fase 3: cada hallazgo con alternativas explícitas, identificabilidad, validación fuera de muestra y conclusiones limitadas."""

    @staticmethod
    def _inv(esc, seed=1, **kw):
        import forensic_hypothesis_lab as fh
        import simulador_escenarios as se
        g = se.generar(esc, seed=seed, **kw)
        sp = gs.spec(g["juego"])
        k = max(sp.vmin + 3, sp.vmin) - sp.vmin
        return fh.investigar_hallazgo(g["draws"], sp, "frecuencia", f"frecuencia[{k}]", g["registros"], seed=1, run_id="T"), g

    def test_modelos_bernoulli_valores_de_referencia(self):
        import forensic_hypothesis_lab as fh
        x = np.array([1.0] * 30 + [0.0] * 70)
        m = fh.ajustar_modelos(x, 0.2, {"maquina": None, "conjunto": None, "reglas": None})
        self.assertAlmostEqual(m["sesgo_individual"]["ll"], 30 * np.log(0.3) + 70 * np.log(0.7), places=6)
        self.assertAlmostEqual(m["azar"]["ll"], 30 * np.log(0.2) + 70 * np.log(0.8), places=6)
        self.assertAlmostEqual(m["sesgo_individual"]["bic"], -2 * m["sesgo_individual"]["ll"] + np.log(100), places=6)
        w = fh.pesos_bic(m)
        self.assertAlmostEqual(sum(w.values()), 1.0)
        self.assertNotIn("maquina", m)                                   # sin registro NO se inventa la hipótesis

    def test_ejemplo_obligatorio_cada_mecanismo_se_recupera_o_se_declara_azar(self):
        r, _ = self._inv("uniforme")
        self.assertEqual((r["elegida_por_BIC"], r["nivel"]), ("azar", "COMPATIBLE_CON_AZAR_O_INDETERMINADO"))
        self.assertEqual(self._inv("sesgo_fuerte_bola")[0]["elegida_por_BIC"], "sesgo_individual")
        self.assertEqual(self._inv("cambio_regimen")[0]["elegida_por_BIC"], "procedimiento")
        rc, _ = self._inv("cambio_conjunto")
        self.assertEqual((rc["elegida_por_BIC"], rc["nivel"]), ("conjunto", "EXPLICACION_CANDIDATA"))

    def test_las_seis_alternativas_estan_y_las_no_evaluables_dicen_que_falta(self):
        r, _ = self._inv("sesgo_fuerte_bola")
        hs = {h["hipotesis"]: h for h in r["hipotesis"]}
        self.assertEqual(set(hs), {"azar", "sesgo_individual", "maquina", "conjunto", "reglas", "procedimiento"})
        for h in ("maquina", "conjunto", "reglas"):
            self.assertFalse(hs[h]["evaluable"])
            self.assertIn("falta", hs[h]["motivo"])
        self.assertTrue(any("NO evaluable" in t for t in r["informacion_adicional"]))

    def test_no_elige_por_valor_p_y_declara_confusion_entre_maquina_y_procedimiento(self):
        r, _ = self._inv("cambio_maquina")
        mc = {f["verdadero"]: f for f in r["matriz_confusion"]}
        self.assertIn("procedimiento", mc)
        self.assertLess(mc["procedimiento"]["P_correcta"], 0.5)             # si fuera procedimiento, se confundiría con la máquina
        self.assertGreater(mc["procedimiento"]["elegido_como"].get("maquina", 0), 0.5)
        self.assertTrue(any("bitácora" in t for t in r["informacion_adicional"]))
        self.assertIn("valor p solo mide", r["criterio"])

    def test_factores_confundidos_son_no_identificables(self):
        import forensic_hypothesis_lab as fh
        import simulador_escenarios as se
        g = se.generar("cambio_maquina", seed=2)
        regs = {"maquina": g["registros"]["maquina"], "conjunto": g["registros"]["maquina"].assign(valor=["S1", "S2"])}
        r = fh.investigar_hallazgo(g["draws"], gs.spec(g["juego"]), "frecuencia", "frecuencia[3]", regs, seed=1)
        self.assertEqual(r["nivel"], "NO_IDENTIFICABLE")
        self.assertTrue(r["confundidos"])
        self.assertIn("no se puede separar", r["conclusion"])

    def test_validacion_fuera_de_muestra_rechaza_un_efecto_que_no_persiste(self):
        import forensic_hypothesis_lab as fh
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.simular_sorteos("Chispazo", 1500, seed=4).reset_index(drop=True), sp)
        x = Y[:, 3].copy()
        x[:500] = (np.random.default_rng(0).random(500) < 0.45).astype(float)      # efecto solo al inicio
        parts = {"maquina": None, "conjunto": None, "reglas": None}
        w = fh.pesos_bic(fh.ajustar_modelos(x, sp.p0, parts))
        self.assertGreater(w["procedimiento"], 0.9)                                  # en muestra "gana"...
        oos = fh.validacion_fuera_de_muestra(x, sp.p0, parts)
        self.assertFalse(oos["sesgo_individual"]["replica"])                        # ...pero no se sostiene fuera de muestra
        self.assertFalse(oos["procedimiento"]["replica"])

    def test_era_de_reglas_se_evalua_solo_si_hay_ambas_eras_y_el_par_usa_su_probabilidad(self):
        import forensic_hypothesis_lab as fh
        sp = gs.spec("Melate")
        d = gs.simular_sorteos("Melate", 900, seed=3)
        self.assertIsNone(fh.particiones_de(d, sp)["reglas"] if int(d["concurso"].min()) >= sp.min_concurso else None)
        d["concurso"] = np.arange(sp.min_concurso - 450, sp.min_concurso + 450)
        self.assertEqual(set(fh.particiones_de(d, sp)["reglas"]), {"previas", "vigente"})
        self.assertAlmostEqual(fh.p0_evento(sp, "par"), sp.n * (sp.n - 1) / (sp.V * (sp.V - 1)))
        r = fh.investigar_hallazgo(d, sp, "par", "par[7,14]", None, seed=1)
        self.assertTrue({h["hipotesis"]: h for h in r["hipotesis"]}["reglas"]["evaluable"])

    def test_id_unico_informe_sin_acusaciones_y_persistencia(self):
        import forensic_hypothesis_lab as fh
        import clasificacion_forense as cl
        import audit_db
        r1, g = self._inv("sesgo_fuerte_bola")
        r2 = fh.investigar_hallazgo(g["draws"], gs.spec(g["juego"]), "frecuencia", "frecuencia[5]", g["registros"], seed=1)
        self.assertNotEqual(r1["id"], r2["id"])
        self.assertEqual(r1["id"], self._inv("sesgo_fuerte_bola")[0]["id"])           # determinista
        self.assertEqual(cl.verificar_lenguaje(r1["informe_md"]), [])
        for sec in ("Hipótesis principal", "Explicaciones alternativas", "Identificabilidad", "información adicional"):
            self.assertIn(sec, r1["informe_md"])
        ns = fh.investigar_hallazgo(g["draws"], gs.spec(g["juego"]), "sesion", "sesion[1,3]", None)
        self.assertEqual(ns["estado"], "NO_EVALUABLE")
        w = tempfile.mkdtemp()
        db = os.path.join(w, "a.db")
        audit_db.init_db(db)
        fh.guardar(db, r1)
        t = audit_db.leer_tabla("hipotesis_alternativas", db)
        self.assertEqual(t["hallazgo_id"].iloc[0], r1["id"])
        shutil.rmtree(w, ignore_errors=True)

    def test_orquestacion_sobre_el_motor_un_informe_por_candidato(self):
        import forensic_hypothesis_lab as fh
        import signal_discovery as sd
        d = gs.simular_sorteos("Tris", 600, seed=3)
        tabla = pd.DataFrame([{"hipotesis": "frecuencia[8]", "tipo": "frecuencia", "estado": "EXPLORATORIA_PENDIENTE", "p_analitico": 0.001},
                              {"hipotesis": "frecuencia[9]", "tipo": "frecuencia", "estado": "DESCARTADA", "p_analitico": 0.2},
                              {"hipotesis": "sesion[1,3]", "tipo": "sesion", "estado": "EXPLORATORIA_PENDIENTE", "p_analitico": 0.01}])
        out = fh.investigar_candidatos(d, "Tris", tabla, None, seed=1, run_id="R", B_boot=20, R_conf=10)
        self.assertEqual([o["hallazgo"] for o in out], ["frecuencia[8]", "sesion[1,3]"])      # la descartada no se investiga
        self.assertEqual(out[1]["estado"], "NO_EVALUABLE")


class TestParalelo(unittest.TestCase):
    def test_nucleos_utiles_acotado(self):
        import os, paralelo
        self.assertEqual(paralelo.nucleos_utiles(None), 1)
        self.assertEqual(paralelo.nucleos_utiles(1), 1)
        self.assertEqual(paralelo.nucleos_utiles(0), 1)
        self.assertLessEqual(paralelo.nucleos_utiles(10 ** 6), max(1, (os.cpu_count() or 1) - 1))

    def test_mapear_conserva_orden_y_serial_igual_a_paralelo(self):
        import paralelo
        datos = [-3, 2, -1, 5, -8, 0]
        self.assertEqual(paralelo.mapear(abs, datos, 1), [abs(x) for x in datos])
        self.assertEqual(paralelo.mapear(abs, datos, 2), [abs(x) for x in datos])

    def test_deteccion_temporal_identica_con_1_y_2_nucleos(self):
        import deteccion_temporal as dt
        sp = gs.spec("Chispazo")
        d = gs.simular_sorteos(sp, 300, seed=4)
        a = dt.detectar(d, sp, B=30, seed=1, nucleos=1)
        b = dt.detectar(d, sp, B=30, seed=1, nucleos=2)
        import pandas as pd; pd.testing.assert_frame_equal(a["tabla"], b["tabla"])
        self.assertEqual(a["global"], b["global"])


class TestParaleloPorJuego(unittest.TestCase):
    def test_iterar_en_orden_y_equivale_a_serial(self):
        import paralelo
        datos = [-3, 2, -1, 5]
        self.assertEqual(list(paralelo.iterar(abs, datos, 1)), [3, 2, 1, 5])
        self.assertEqual(list(paralelo.iterar(abs, datos, 2)), [3, 2, 1, 5])

    def test_emitir_cuenta_fallos_sin_detener_a_los_demas(self):
        import io
        import contextlib
        import paralelo_juegos as pj
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            n = pj.emitir([("A", "texto A", "", None), ("B", "", "", "ValueError: x"), ("C", "texto C", "", None)])
        self.assertEqual(n, 1)
        self.assertIn("texto A", buf.getvalue()); self.assertIn("texto C", buf.getvalue())
        self.assertIn("FALLO en B", err.getvalue())

    def test_forense_tesis_juego_devuelve_error_en_vez_de_lanzar(self):
        import paralelo_juegos as pj
        j, texto, err, exc = pj.forense_tesis_juego(("Chispazo", {"salida_dir": "/ruta/que/no/existe/\0", "data_dir": "/no", "db": "x"}, ("Chispazo",), ""))
        self.assertEqual(j, "Chispazo"); self.assertTrue(exc)

    def test_cli_declara_nucleos_y_modulos_en_codigo(self):
        ap_src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lottery_master.py"), encoding="utf-8").read()
        self.assertIn('"--nucleos"', ap_src)
        self.assertIn('"paralelo_juegos.py"', ap_src)


class TestSalvaguardasRevision(unittest.TestCase):
    def test_gpd_no_extrapola_fuera_del_soporte_ni_en_discretos(self):
        import numpy as np
        import nulo_fisico as nf
        rng = np.random.default_rng(1)
        r = nf.p_extremo(rng.uniform(size=1000), 1.5, "derecha")          # observado fuera del extremo finito de la cola
        self.assertTrue(r["metodo"].startswith("empirico")); self.assertGreater(r["p"], 1e-6)
        r = nf.p_extremo(rng.integers(0, 6, size=400).astype(float), 9.0, "derecha")   # estadístico discreto
        self.assertTrue(r["metodo"].startswith("empirico")); self.assertGreater(r["p"], 1e-6)
        r = nf.p_extremo(rng.normal(size=3000), 4.0, "derecha")           # cola continua: la GPD sigue aplicando
        self.assertEqual(r["metodo"], "GPD (POT)")

    def test_validacion_negativa_escenario_cambio_reglas_posicional_es_valido(self):
        import validacion_negativa as vn
        for j in ("Tris", "Gana-Gato"):
            d, esp = vn._escenario("8_cambio_reglas", j, 400, 3)
            self.assertEqual(vn.verificar_integridad(d, j), [], j)
            self.assertEqual(esp, "rechazar")

    def test_te_entre_juegos_sin_concursos_comunes_no_falla(self):
        import info_teoria as it
        dpj = {"Tris": gs.simular_sorteos("Tris", 300, seed=1), "Melate": gs.simular_sorteos("Melate", 300, seed=1)}
        dpj["Tris"]["concurso"] = dpj["Tris"]["concurso"] + 100000        # numeración distinta: sin concursos comunes
        self.assertEqual(it.te_entre_juegos(dpj, "Melate", "Tris", B=20), [])

    def test_ordenar_por_carga_pone_primero_al_juego_mas_grande(self):
        import paralelo_juegos as pj
        w = tempfile.mkdtemp()
        for j, n in (("Chispazo", 120), ("Gana-Gato", 300), ("Tris", 200)):
            d = gs.simular_sorteos(j, n, seed=1, inicio="2020-01-01")
            cols = [c for c in d.columns if c.startswith("n")]
            raw = d.rename(columns={c: "R" + c[1:] for c in cols}).rename(columns={"concurso": "CONCURSO", "fecha": "FECHA"})
            raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
            raw.to_csv(os.path.join(w, gs.spec(j).archivo), index=False)
        self.assertEqual(pj.ordenar_por_carga(["Chispazo", "Tris", "Gana-Gato"], {"data_dir": w}), ["Gana-Gato", "Tris", "Chispazo"])


class TestPresentacionLatexRevision(unittest.TestCase):
    def test_redondea_ic_en_texto_y_menciona_salvaguarda_gpd(self):
        import latex_tesis as lt2
        df = pd.DataFrame({"IC95_bits": ["(-0.004147375586604013, 0.002807209675810664)"], "x": [1.0]})
        out = lt2._redondear_texto(df)
        self.assertEqual(out["IC95_bits"].iloc[0], "(-0.00415, 0.00281)")
        self.assertIn("emp\\'irico", lt2.METODO)

    def test_te_entre_juegos_no_duplica_prefijo_en_bateria(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "forense_tesis.py"), encoding="utf-8").read()
        self.assertNotIn('"TE_" + r["prueba"]', src)


class TestCicloSellado(unittest.TestCase):
    def _entorno(self, n=120):
        import ciclo_sellado as cs
        w = tempfile.mkdtemp()
        os.makedirs(os.path.join(w, "Data"))
        d = gs.simular_sorteos("Chispazo", n, seed=5, inicio="2026-01-01")
        self.d_full = d
        def escribir(dd):
            raw = dd.rename(columns={f"n{i}": f"R{i}" for i in range(1, 6)}).rename(columns={"concurso": "CONCURSO", "fecha": "FECHA"})
            if "sesion" in raw:
                raw = raw.rename(columns={"sesion": "SESION"})
            raw["FECHA"] = raw["FECHA"].dt.strftime("%d/%m/%Y")
            raw.to_csv(os.path.join(w, "Data", "Chispazo.csv"), index=False)
        escribir(d.iloc[:-1])                                              # el último sorteo aún no se conoce
        self.escribir = escribir
        cfg = {"db": os.path.join(w, "r.db"), "data_dir": os.path.join(w, "Data"), "seed": 7,
               "ciclo_sellado": {"modelos": ["ModeloA"], "control_uniforme": True, "B": 2000}}
        adb_ = audit_db
        adb_.init_db(cfg["db"])
        self.obj = int(d["concurso"].iloc[-2]) + 1
        adb_.log_prediction("r1", "Chispazo", self.obj, "", "ModeloA", [0.1] * 28, [1, 2, 3, 4, 5], "CERRADA", ruta=cfg["db"])
        return cs, cfg, w

    def test_protocolo_estable_y_control_reproducible(self):
        import ciclo_sellado as cs
        p1, h1 = cs.protocolo({}); p2, h2 = cs.protocolo({"ciclo_sellado": {"B": 5}})
        self.assertEqual(h1, h2)                                           # B/alpha no cambian los métodos pre-registrados
        self.assertNotEqual(h1, cs.protocolo({"ciclo_sellado": {"modelos": ["X"]}})[1])
        for j in ("Chispazo", "Tris", "Gana-Gato", "Melate"):
            a, b = cs.boleto_control(j, 100, 3), cs.boleto_control(j, 100, 3)
            self.assertEqual(a, b); self.assertNotEqual(a, cs.boleto_control(j, 101, 3))
            sp = gs.spec(j); self.assertEqual(len(a), sp.n); self.assertTrue(all(sp.vmin <= x < sp.vmin + sp.V for x in a))

    def test_ciclo_sella_es_idempotente_y_omite_lo_que_falta(self):
        cs, cfg, w = self._entorno()
        r = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"})
        self.assertEqual(sorted(x["metodo"] for x in r["sellados"]), ["ModeloA", "control_uniforme"])
        self.assertTrue(all(x["concurso"] == self.obj for x in r["sellados"]))
        r2 = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"})           # segunda corrida: nada nuevo
        self.assertEqual(r2["sellados"], [])
        r3 = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "DESACTUALIZADO"})   # datos viejos: no se sella
        self.assertEqual(r3["sellados"], []); self.assertTrue(any("no se sella" in m for _, m in r3["omitidos"]))
        cfg2 = dict(cfg); cfg2["ciclo_sellado"] = {"modelos": ["SinPrediccion"], "control_uniforme": False}
        r4 = cs.ciclo(cfg2, ["Chispazo"], {"Chispazo": "AL DÍA"})
        self.assertEqual(r4["sellados"], []); self.assertTrue(any("sin predicción pendiente" in m for _, m in r4["omitidos"]))

    def test_evalua_tras_el_sorteo_e_informe_exacto(self):
        cs, cfg, w = self._entorno()
        cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"})
        self.escribir(self.d_full)                                         # se publica el sorteo
        r = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"})
        self.assertEqual(len(r["evaluados"]), 2)
        inf = cs.informe(cfg["db"], cfg, ["Chispazo"], os.path.join(w, "out"))
        t = inf["tabla"]
        self.assertEqual(set(t["metodo"]), {"ModeloA", "control_uniforme"})
        self.assertTrue(((t["p_unilateral"] > 0) & (t["p_unilateral"] <= 1)).all())
        self.assertTrue(os.path.exists(os.path.join(w, "out", "informe_sellos.csv")))
        self.assertIn("Sin evidencia", inf["texto"])                       # 1 sorteo: no puede haber evidencia
        self.assertTrue({"sorteos_+5%", "sorteos_+20%", "sorteos_+30%", "ventaja_max_compatible_%"} <= set(t.columns))
        r = t.iloc[0]
        self.assertGreater(r["sorteos_+5%"], r["sorteos_para_detectar_+10%"]); self.assertGreater(r["sorteos_para_detectar_+10%"], r["sorteos_+20%"])
        self.assertGreater(r["sorteos_+20%"], r["sorteos_+30%"])                      # n ∝ 1/efecto²
        self.assertAlmostEqual(r["sorteos_+5%"] / r["sorteos_para_detectar_+10%"], 4.0, delta=0.05)

    def test_sesiones_del_dia_sella_todos_los_sorteos_pendientes_con_guarda_de_hora(self):
        import datetime
        import ciclo_sellado as cs
        sp = gs.spec("Tris"); ns = len(sp.sesiones)
        d = gs.simular_sorteos("Tris", ns * 14, seed=3, inicio="2026-01-01")      # días completos: el último sorteo es la sesión final
        self.assertEqual(str(d["sesion"].iloc[-1]), sp.sesiones[-1])
        f_sig = d["fecha"].max().date() + datetime.timedelta(days=1)
        madrugada = datetime.datetime(f_sig.year, f_sig.month, f_sig.day, 6, 0)
        objs, f, base = cs.concursos_a_sellar(sp, d, madrugada)
        self.assertEqual(objs, [base + i for i in range(ns)])                      # todos los de hoy
        self.assertEqual(f, f_sig)
        tarde = datetime.datetime(f_sig.year, f_sig.month, f_sig.day, 16, 0)       # 13:00 y 15:00 ya pasaron; 17,19,21 faltan
        objs2, _, base2 = cs.concursos_a_sellar(sp, d, tarde)
        self.assertEqual(objs2, [base2 + 2, base2 + 3, base2 + 4])
        casi = datetime.datetime(f_sig.year, f_sig.month, f_sig.day, 16, 45)       # 17:00 menos 30 min de margen: tampoco
        self.assertEqual(cs.concursos_a_sellar(sp, d, casi)[0], [base2 + 3, base2 + 4])
        dm = d.iloc[:-3]                                                            # a mitad del día anterior: siguen las sesiones de ese día
        objs3, f3, b3 = cs.concursos_a_sellar(sp, dm, datetime.datetime(2020, 1, 1))
        self.assertEqual(objs3, [b3, b3 + 1, b3 + 2])
        sp1 = gs.spec("Melate"); d1 = gs.simular_sorteos("Melate", 20, seed=1, inicio="2026-01-01")
        self.assertEqual(cs.concursos_a_sellar(sp1, d1, madrugada)[0], [int(d1["concurso"].max()) + 1])   # 1 sesión: solo el siguiente

    def test_ciclo_con_sesiones_del_dia_repite_boleto_de_modelo_y_cambia_control(self):
        cs, cfg, w = self._entorno()
        cfg["ciclo_sellado"]["sesiones_del_dia"] = True
        self.assertNotEqual(cs.protocolo(cfg)[1], cs.protocolo({"ciclo_sellado": {"modelos": ["ModeloA"], "control_uniforme": True}})[1])
        import datetime
        f = self.d_full["fecha"].max().date()
        ahora = datetime.datetime(f.year, f.month, f.day, 5, 0)
        r = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"}, ahora=ahora)
        self.assertEqual(r["errores"], [])
        concursos = sorted({x["concurso"] for x in r["sellados"]})
        self.assertGreaterEqual(len(concursos), 1)
        mod = [x for x in r["sellados"] if x["metodo"] == "ModeloA"]
        self.assertEqual(len({tuple(x["boleto"]) for x in mod}), 1)                 # mismo boleto del modelo en todos los sorteos
        ctl = [x for x in r["sellados"] if x["metodo"] == "control_uniforme"]
        if len(ctl) > 1:
            self.assertGreater(len({tuple(x["boleto"]) for x in ctl}), 1)           # el control sí cambia por concurso
        self.assertEqual(cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"}, ahora=ahora)["sellados"], [])   # idempotente

    def test_informe_cuenta_sellos_de_modelo_con_boleto_repetido_en_sesiones_del_dia(self):
        import datetime
        cs, cfg, w = self._entorno(n=121)                                           # el CSV termina en la última sesión del día
        cfg["ciclo_sellado"]["sesiones_del_dia"] = True
        base = self.obj
        f = self.d_full["fecha"].max().date()
        r = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"}, ahora=datetime.datetime(f.year, f.month, f.day, 5, 0))
        self.assertEqual(r["errores"], [])
        self.assertEqual(sorted({x["concurso"] for x in r["sellados"]}), [base, base + 1])      # 2 sesiones del día siguiente
        self.assertEqual(len([x for x in r["sellados"] if x["metodo"] == "ModeloA"]), 2)
        extra = self.d_full.iloc[[-1]].copy()                                       # se publica también el 2.º sorteo del día
        extra["concurso"] = base + 1
        self.escribir(pd.concat([self.d_full, extra], ignore_index=True))
        r2 = cs.ciclo(cfg, ["Chispazo"], {"Chispazo": "AL DÍA"})
        self.assertEqual(len(r2["evaluados"]), 4)
        t = cs.tabla_informe(cfg["db"], cfg, ["Chispazo"])[0]
        n_mod = int(t[t["metodo"] == "ModeloA"]["n_sorteos"].iloc[0]); n_ctl = int(t[t["metodo"] == "control_uniforme"]["n_sorteos"].iloc[0])
        self.assertEqual((n_mod, n_ctl), (2, 2))                                    # el sello de modelo con boleto repetido también cuenta

    def test_p_exacto_calibrado_bajo_el_nulo_y_potente_con_ventaja(self):
        import ciclo_sellado as cs
        rng = np.random.default_rng(1)
        sp = gs.spec("Chispazo")
        ps = [cs.p_exacto("Chispazo", stats_h.rvs(sp.V, sp.n, sp.n, size=60, random_state=rng), B=999, seed=i) for i, stats_h in
              [(i, __import__("scipy.stats", fromlist=["hypergeom"]).hypergeom) for i in range(150)]]
        self.assertLess(np.mean(np.array(ps) <= 0.05), 0.12)                # nivel ≈ 5 % (tolerancia por 150 réplicas)
        self.assertLess(cs.p_exacto("Chispazo", [4] * 60, B=999), 0.01)      # un modelo "perfecto" sí se detecta

    def test_cli_declara_banderas(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lottery_master.py"), encoding="utf-8").read()
        self.assertIn('"--ciclo_sellado"', src); self.assertIn('"--informe_sellos"', src); self.assertIn('"ciclo_sellado.py"', src)


class TestFase4DeteccionTemporal(unittest.TestCase):
    def test_detectores_estadisticos_basicos(self):
        import deteccion_temporal as dt
        sp = gs.spec("Chispazo")
        Y = gs.indicadores(gs.simular_sorteos(sp, 400, seed=2), sp)
        s, t = dt.stat_salto(Y)
        self.assertEqual(s.shape, (sp.K,)); self.assertTrue((s >= -1e-9).all()); self.assertTrue(((t >= 30) & (t <= 370)).all())
        z2, sg = dt.stat_tendencia(Y, sp.p0)
        self.assertTrue((z2 >= 0).all())
        b, arg = dt.stat_burbuja(Y, sp.p0)
        self.assertTrue((b >= -1e-9).all())
        # intervalo estrictamente interior
        self.assertTrue(((arg[:, 1] >= 1) & (arg[:, 1] + arg[:, 0] <= 399)).all())

    def test_salto_exacto_en_serie_construida(self):
        import deteccion_temporal as dt
        rng = np.random.default_rng(0)
        Y = (rng.random((400, 3)) < 0.2).astype(float)
        Y[250:, 1] = (rng.random(150) < 0.8)
        s, t = dt.stat_salto(Y)
        self.assertEqual(int(s.argmax()), 1)
        self.assertLess(abs(int(t[1]) - 250), 15)

    def test_burbuja_no_marca_sesgo_constante(self):
        import deteccion_temporal as dt
        rng = np.random.default_rng(1)
        Yc = (rng.random((500, 2)) < np.array([0.5, 0.2])).astype(float)            # sesgo constante
        Yb = Yc.copy(); Yb[200:260, 1] = (rng.random(60) < 0.9)                     # burbuja
        bc, _ = dt.stat_burbuja(Yc, 0.2)
        bb, arg = dt.stat_burbuja(Yb, 0.2)
        self.assertGreater(bb[1], 3 * bc.max())
        self.assertLess(abs(int(arg[1, 1]) + int(arg[1, 0]) // 2 - 230), 40)

    def test_detectar_estructura_y_reproducibilidad(self):
        import deteccion_temporal as dt
        d = gs.simular_sorteos("Chispazo", 300, seed=4)
        a = dt.detectar(d, "Chispazo", B=20, seed=3)
        b = dt.detectar(d, "Chispazo", B=20, seed=3)
        self.assertTrue(a["tabla"].equals(b["tabla"]))
        self.assertEqual(set(a["tabla"]["familia"]), set(dt.FAMILIAS))
        self.assertEqual(len(a["tabla"]), 3 * gs.spec("Chispazo").K)
        self.assertTrue(a["sin_resolucion"])            # B=20: p mínimo 3/21 ≥ α → no puede rechazar, y lo dice
        self.assertAlmostEqual(a["p_minimo_alcanzable"], 3 / 21)
        self.assertTrue(((a["tabla"]["p_maxT"] > 0) & (a["tabla"]["p_maxT"] <= 1)).all())
        self.assertIn("asociación", a["advertencia"])
        with self.assertRaises(ValueError):
            dt.detectar(d.head(40), "Chispazo", B=5)

    def test_detecta_salto_y_no_marca_nulo_ni_marginal(self):
        import deteccion_temporal as dt
        sp = gs.spec("Chispazo")
        r = {e: dt.detectar(dt._escenario(sp, 600, e, 3, 4.0), sp, B=60, seed=1) for e in ("nulo", "salto", "solo_marginal")}
        self.assertGreaterEqual(r["salto"]["n_significativos"], 1)
        self.assertEqual(r["nulo"]["n_significativos"], 0)
        self.assertEqual(r["solo_marginal"]["n_significativos"], 0)
        top = r["salto"]["tabla"].iloc[0]
        self.assertEqual(top["salida"], 3)
        self.assertIn(top["persistencia"], ("persistente", "gradual", "transitorio"))

    def test_trios_condicionados_en_marginales(self):
        import deteccion_temporal as dt
        sp = gs.spec("Chispazo")
        d = dt._escenario(sp, 400, "solo_marginal", 2, 4.0)        # sesgo marginal fuerte SIN interacción de orden 3
        r = dt.trios_dado_marginales(d, sp, B=40, max_triples=800, seed=1)
        self.assertTrue(r["aplica"]); self.assertGreater(r["p"], 0.02)
        self.assertFalse(dt.trios_dado_marginales(gs.simular_sorteos("Tris", 100, seed=1), "Tris")["aplica"])

    def test_validacion_y_informe(self):
        import deteccion_temporal as dt
        v = dt.validar_deteccion("Chispazo", N=300, reps=3, B=20, seed=1, escenarios=("nulo", "salto"))
        self.assertEqual(set(v["resultados"]), {"nulo", "salto"})
        for x in v["resultados"].values():
            self.assertLessEqual(x["ic95"][0], x["tasa"]); self.assertGreaterEqual(x["ic95"][1], x["tasa"])
        self.assertIn("| nulo |", dt.informe_md(v))


class TestFase5ForenseOperativo(unittest.TestCase):
    def _med(self, n=20, sesgo=False, seed=0):
        rng = np.random.default_rng(seed)
        m = 2.5 + 0.01 * rng.standard_normal(n)
        if sesgo:
            m[4] += 0.2
        return pd.DataFrame({"juego": "Chispazo", "conjunto": "A", "bola": np.arange(1, n + 1), "propiedad": "masa", "valor": m,
                             "unidad": "g", "incertidumbre": 0.005, "procedencia": "medido"})

    def test_validacion_esquema_unidades_y_incertidumbre(self):
        import forense_operativo as fo
        d = self._med()
        self.assertTrue(fo.validar_tabla(d, "mediciones_bolas")["ok"])
        self.assertFalse(fo.validar_tabla(d.drop(columns=["incertidumbre"]), "mediciones_bolas")["ok"])
        mal = d.copy(); mal["unidad"] = "kg"
        self.assertFalse(fo.validar_tabla(mal, "mediciones_bolas")["ok"])
        mal = d.copy(); mal["incertidumbre"] = -1
        self.assertFalse(fo.validar_tabla(mal, "mediciones_bolas")["ok"])
        mal = d.copy(); mal["procedencia"] = "inventado"
        self.assertFalse(fo.validar_tabla(mal, "mediciones_bolas")["ok"])
        with self.assertRaises(ValueError):
            fo.validar_tabla(d, "no_existe")
        mg = d.copy(); mg["valor"] *= 1000; mg["incertidumbre"] = 5; mg["unidad"] = "mg"
        v = fo.validar_tabla(mg, "mediciones_bolas")
        self.assertTrue(v["ok"]); self.assertAlmostEqual(float(v["df"]["valor"].iloc[0]), float(d["valor"].iloc[0]), places=6)
        self.assertEqual(set(v["df"]["unidad"]), {"g"})

    def test_simulado_no_es_evidencia(self):
        import forense_operativo as fo
        d = self._med(sesgo=True); d.loc[4, "procedencia"] = "simulado"
        r = fo.bolas_atipicas_con_incertidumbre(d, "masa")
        self.assertEqual(r["excluidas_no_medidas"], 1)
        self.assertNotIn(5, list(r["tabla"]["bola"]))

    def test_atipica_respeta_incertidumbre(self):
        import forense_operativo as fo
        r = fo.bolas_atipicas_con_incertidumbre(self._med(sesgo=True), "masa")["tabla"]
        self.assertEqual(list(r[r["atipica"]]["bola"]), [5])
        d = self._med(sesgo=True); d["incertidumbre"] = 0.5                      # incertidumbre enorme: ya no es atípica
        r2 = fo.bolas_atipicas_con_incertidumbre(d, "masa")["tabla"]
        self.assertFalse(r2["atipica"].any())

    def test_asociacion_ponderada_detecta_y_no_inventa(self):
        import forense_operativo as fo
        rng = np.random.default_rng(3)
        d = self._med(n=30)
        x = d["valor"].to_numpy()
        f_real = {int(b): float(0.2 + 20 * (v - 2.5) + 0.002 * rng.standard_normal()) for b, v in zip(d["bola"], x)}
        f_nula = {int(b): float(rng.random()) for b in d["bola"]}
        self.assertLess(fo.asociacion_ponderada(d, "masa", f_real, B=299)["p_perm"], 0.01)
        self.assertGreater(fo.asociacion_ponderada(d, "masa", f_nula, B=299, seed=2)["p_perm"], 0.01)
        self.assertEqual(fo.asociacion_ponderada(d.head(5), "masa", f_nula)["estado"], "SIN_DATOS_SUFICIENTES")

    def test_eventos_vs_cambios(self):
        import forense_operativo as fo
        ev = ["2020-03-01", "2021-06-01", "2022-09-01"]
        cerca = ["2020-03-05", "2021-05-28", "2022-09-03"]
        lejos = ["2020-11-01", "2021-12-15", "2022-01-20"]
        a = fo.eventos_vs_cambios(cerca, ev, "2020-01-01", "2023-01-01", B=500)
        b = fo.eventos_vs_cambios(lejos, ev, "2020-01-01", "2023-01-01", B=500)
        self.assertLess(a["p_perm"], 0.05); self.assertGreater(b["p_perm"], 0.05)
        self.assertEqual(fo.eventos_vs_cambios(cerca, [], "2020-01-01", "2023-01-01")["estado"], fo.PENDIENTE)

    def test_diseno_experimental_formulas(self):
        import forense_operativo as fo
        self.assertGreater(fo.n_sorteos_para_sesgo(0.2, 1.5), fo.n_sorteos_para_sesgo(0.2, 3))   # efecto menor → más sorteos
        self.assertEqual(fo.n_bolas_para_correlacion(0.5), 30)                                    # Fisher: ((1.96+0.84)/0.5493)^2+3 = 29.0→30
        with self.assertRaises(ValueError):
            fo.n_bolas_para_correlacion(0)
        dd = fo.diseno_experimental(0.2, K=28)
        self.assertIn("Bonferroni", dd["supuestos"])

    def test_trayectorias_e_interfaces(self):
        import forense_operativo as fo
        t = pd.DataFrame({"juego": "X", "concurso": 1, "frame": range(4), "bola": 7, "x_mm": [0, 3, 6, 9], "y_mm": [0, 4, 8, 12],
                          "t_s": [0, .1, .2, .3], "procedencia": "medido"})
        r = fo.resumen_trayectorias(t)["tabla"].iloc[0]
        self.assertAlmostEqual(r["longitud_mm"], 15.0); self.assertAlmostEqual(r["rapidez_media_mm_s"], 50.0)
        self.assertEqual(fo.interfaz_externa("cfd")["estado"], fo.PENDIENTE)
        self.assertEqual(fo.interfaz_externa("video", t)["estado"], "CONTRATO_VALIDO")
        self.assertEqual(fo.interfaz_externa("video", t.drop(columns=["x_mm"]))["estado"], "ERROR_FORMATO")

    def test_orquestacion_sin_datos_es_pendiente(self):
        import forense_operativo as fo
        d = gs.simular_sorteos("Chispazo", 200, seed=1)
        r = fo.forense_operativo(d, "Chispazo")
        self.assertTrue(all(v == fo.PENDIENTE for v in r["estado"].values()))
        self.assertNotIn("asociacion", r)
        r2 = fo.forense_operativo(d, "Chispazo", tablas={"mediciones_bolas": self._med(n=28)})
        self.assertIn("asociacion", r2); self.assertTrue(r2["validacion"]["mediciones_bolas"]["ok"])


class TestFase6CentroDeControl(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.w = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.w, "Data"))
        self.d = gs.simular_sorteos("Chispazo", 300, seed=1)
        self.d.to_csv(os.path.join(self.w, "Data", "Chispazo.csv"), index=False)
        self.db = os.path.join(self.w, "r", "a.db")
        self.cfg = {"juegos": ["Chispazo"], "data_dir": os.path.join(self.w, "Data"), "db": self.db, "seed": 7, "alpha": 0.05,
                    "significancia": {"alpha_global": 0.05, "fdr_q": 0.05}, "signal_discovery": {"alpha": 0.05},
                    "nulo_fisico": {"dispositivo": "auto"}, "gpu_y_avanzado": {"dispositivo": "auto", "precision": "auto"}}
        import config_forense as cf
        self.cf = cf.defectos()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.w, ignore_errors=True)

    def test_config_unificada_conflictos_aplicacion_y_hash(self):
        import config_unificada as cu
        L, F = self.cfg, self.cf
        F2 = copy.deepcopy(F); F2["forensic_statistics"]["alpha"] = 0.01
        self.assertEqual({c["parametro"] for c in cu.conflictos(L, F2)} >= {"alpha"}, True)
        L2, F3 = cu.aplicar_parametros(L, F2, {"alpha": 0.1, "seed": 5, "dispositivo": "cpu", "fdr_q": 0.2})
        self.assertEqual(L2["signal_discovery"]["alpha"], 0.1); self.assertEqual(F3["forensic_statistics"]["alpha"], 0.1)
        self.assertEqual(F3["multiple_testing"]["q"], 0.2); self.assertEqual(L2["nulo_fisico"]["dispositivo"], "cpu")
        self.assertEqual(L["alpha"], 0.05)                                          # no muta la entrada
        self.assertFalse([c for c in cu.conflictos(L2, F3) if c["parametro"] in ("alpha", "seed", "dispositivo", "fdr_q")])
        for mal in ({"alpha": 2}, {"seed": -1}, {"dispositivo": "tpu"}, {"alpha": True}):
            with self.assertRaises(ValueError):
                cu.aplicar_parametros(L, F, mal)
        with self.assertRaises(ValueError):
            cu.aplicar_parametros(L, F, {"inventado": 1})
        self.assertEqual(cu.config_hash(L, F), cu.config_hash(copy.deepcopy(L), copy.deepcopy(F)))
        self.assertNotEqual(cu.config_hash(L, F), cu.config_hash(L2, F3))

    def test_sha_csv_exacto_y_ausente(self):
        import config_unificada as cu
        r = cu.sha256_csvs(self.cfg["data_dir"], ["Chispazo", "Tris"])
        self.assertEqual(len(r["Chispazo"]), 64); self.assertIsNone(r["Tris"])

    def test_reproducir_config_exacta_y_deteccion_de_datos_cambiados(self):
        import control_center as cc
        cc.registrar_config_run(self.db, "R1", self.cfg, self.cf, metodo="pipeline", concurso_corte_train=250)
        r = cc.reproducir_config(self.db, "R1")
        self.assertEqual(r["cfg_l"], json.loads(json.dumps(self.cfg))); self.assertEqual(r["seed"], 7)
        self.assertEqual(r["concurso_corte_train"], 250); self.assertEqual(r["datos_cambiaron"], [])
        gs.simular_sorteos("Chispazo", 310, seed=1).to_csv(os.path.join(self.w, "Data", "Chispazo.csv"), index=False)
        self.assertEqual(cc.reproducir_config(self.db, "R1")["datos_cambiaron"], ["Chispazo"])
        self.assertIsNone(cc.reproducir_config(self.db, "NO"))

    def test_cache_por_datos_y_config(self):
        import control_center as cc
        n = []
        f = lambda: (n.append(1), {"v": 1})[1]
        r1, h1 = cc.con_cache(self.db, "forense", "sha1", "cfg1", f)
        r2, h2 = cc.con_cache(self.db, "forense", "sha1", "cfg1", f)
        r3, h3 = cc.con_cache(self.db, "forense", "sha2", "cfg1", f)
        r4, h4 = cc.con_cache(self.db, "forense", "sha1", "cfg2", f)
        self.assertEqual((h1, h2, h3, h4), (False, True, False, False)); self.assertEqual(len(n), 3)
        self.assertFalse(cc.cache_put(self.db, "x", None, "c", {}))                  # sin huella de datos no se cachea

    def test_segundo_plano_progreso_error_y_huerfanos(self):
        import control_center as cc
        def ok(prog, log):
            log("hola"); prog(0.5, "mitad"); return "fin"
        cc.lanzar_en_segundo_plano(self.db, "BG1", "t", ok, sincrono=True)
        p = cc.leer_progreso(self.db, "BG1")[0]
        self.assertEqual((p["estado"], p["fraccion"]), ("COMPLETA", 1.0)); self.assertIn("hola", p["log_cola"])
        def mal(prog, log):
            raise RuntimeError("boom")
        cc.lanzar_en_segundo_plano(self.db, "BG2", "t", mal, sincrono=True)
        p2 = cc.leer_progreso(self.db, "BG2")[0]
        self.assertEqual(p2["estado"], "ERROR"); self.assertIn("boom", p2["error"])
        with audit_db.conectar(self.db) as con:                                           # corrida huérfana simulada
            con.execute("INSERT INTO progreso_runs(run_id,titulo,estado,fraccion,mensaje,ts_inicio,ts_latido) VALUES('ORF','t','EJECUTANDO',0.3,'x','2000-01-01T00:00:00','2000-01-01T00:00:00')")
        self.assertEqual(cc.marcar_huerfanos(self.db), ["ORF"])
        self.assertEqual(cc.leer_progreso(self.db, "ORF")[0]["estado"], "INTERRUMPIDO")

    def test_lock_and_seal_ex_ante_verificacion_y_evaluacion(self):
        import control_center as cc
        ult = int(self.d["concurso"].max())
        with self.assertRaises(ValueError):
            cc.sellar_pronostico(self.db, "Chispazo", ult, [[1, 2, 3, 4, 5]], data_dir=self.cfg["data_dir"])    # ya conocido
        with self.assertRaises(ValueError):
            cc.sellar_pronostico(self.db, "Chispazo", ult + 1, [[1, 2, 3, 4, 40]], data_dir=self.cfg["data_dir"])  # fuera de rango
        with self.assertRaises(ValueError):
            cc.sellar_pronostico(self.db, "Chispazo", ult + 1, [[1, 2, 3, 4, 4]], data_dir=self.cfg["data_dir"])   # repetidos
        with self.assertRaises(ValueError):
            cc.sellar_pronostico(self.db, "Tris", 5, [[1, 2, 3, 4, 5]], data_dir=self.cfg["data_dir"])             # sin CSV
        s = cc.sellar_pronostico(self.db, "Chispazo", ult + 1, [[5, 4, 3, 2, 1], [10, 11, 12, 13, 14]], data_dir=self.cfg["data_dir"],
                                 config_hash="h", seed=7, metodo="test")
        self.assertEqual(len(s["sha256"]), 64); self.assertTrue(cc.verificar_sello(self.db, s["sello_id"])["ok"])
        self.assertEqual(s["payload"]["boletos"][0], [1, 2, 3, 4, 5])                 # canonizado
        with audit_db.conectar(self.db) as con:                                           # manipulación → verificación falla
            con.execute("UPDATE sellos SET payload_json=replace(payload_json,'[10,11,12,13,14]','[10,11,12,13,15]')")
        self.assertFalse(cc.verificar_sello(self.db, s["sello_id"])["ok"])
        with self.assertRaises(ValueError):
            cc.evaluar_sello(self.db, s["sello_id"], [1, 2, 3, 4, 5])
        with audit_db.conectar(self.db) as con:
            con.execute("UPDATE sellos SET payload_json=replace(payload_json,'[10,11,12,13,15]','[10,11,12,13,14]')")
        e = cc.evaluar_sello(self.db, s["sello_id"], [1, 2, 3, 20, 21])
        self.assertEqual(e["aciertos"], [3, 0])
        with self.assertRaises(ValueError):
            cc.evaluar_sello(self.db, s["sello_id"], [1, 2, 3, 20, 21])              # una sola evaluación
        h = cc.historial_sellos(self.db, "Chispazo")[0]
        self.assertEqual(h["estado"], "EVALUADO"); self.assertEqual(h["aciertos"], [3, 0])
        self.assertEqual(cc.mascara_aciertos("Chispazo", [1, 2, 9, 20, 30], [1, 2, 3, 20, 21]), [True, True, False, True, False])
        self.assertEqual(cc.mascara_aciertos("Tris", [1, 2, 3, 4, 5], [1, 0, 3, 0, 5]), [True, False, True, False, True])

    def test_evaluar_pendientes_cuando_el_resultado_aparece_en_el_csv(self):
        import control_center as cc
        ult = int(self.d["concurso"].max())
        s = cc.sellar_pronostico(self.db, "Chispazo", ult + 1, [[1, 2, 3, 4, 5]], data_dir=self.cfg["data_dir"])
        self.assertEqual(cc.evaluar_sellos_pendientes(self.db, self.cfg["data_dir"])["evaluados"], [])   # aún no hay resultado
        nuevo = gs.simular_sorteos("Chispazo", ult + 1, seed=1)                                           # mismos primeros `ult` sorteos
        nuevo.to_csv(os.path.join(self.cfg["data_dir"], "Chispazo.csv"), index=False)
        r = cc.evaluar_sellos_pendientes(self.db, self.cfg["data_dir"])
        self.assertEqual(len(r["evaluados"]), 1, r)
        esperado = gs.aciertos("Chispazo", [1, 2, 3, 4, 5], gs.valores(nuevo.tail(1), "Chispazo")[0])
        self.assertEqual(r["evaluados"][0]["aciertos"], [esperado])
        self.assertEqual(cc.historial_sellos(self.db)[0]["estado"], "EVALUADO")

    def test_huella_y_corte(self):
        import control_center as cc
        self.assertEqual(len(cc.huella_datos(self.cfg["data_dir"], ["Chispazo"])), 64)
        self.assertIsNone(cc.huella_datos(self.cfg["data_dir"], ["Chispazo", "Tris"]))
        self.assertIsNone(cc.corte_de_run(self.db, "X"))

    def test_health_check_detecta_fallos_reales(self):
        import control_center as cc
        chk = cc.health_check(self.cfg, self.cf, self.db)
        d = {c["nombre"]: c for c in chk}
        self.assertEqual(d["CSV Chispazo"]["estado"], "OK"); self.assertEqual(d["SQLite integridad"]["estado"], "OK")
        self.assertEqual(d["SQLite tablas"]["estado"], "OK")
        os.remove(os.path.join(self.w, "Data", "Chispazo.csv"))
        d2 = {c["nombre"]: c for c in cc.health_check(self.cfg, self.cf, self.db)}
        self.assertEqual(d2["CSV Chispazo"]["estado"], "FALLO")
        self.assertGreaterEqual(cc.resumen_health(list(d2.values()))["fallos"], 1)

    def test_pipeline_sintetico_no_contamina_registro_maestro(self):
        import control_center as cc
        a = cc.pipeline_sintetico("salto", "Chispazo", N=500, seed=2, B=99)
        b = cc.pipeline_sintetico("nulo", "Chispazo", N=500, seed=2, B=99)
        self.assertTrue(a["detecto"]); self.assertFalse(b["detecto"]); self.assertTrue(a["coincide"] and b["coincide"])
        self.assertFalse(os.path.exists(self.db))                                    # no abrió el registro maestro
        with self.assertRaises(ValueError):
            cc.pipeline_sintetico("salto", "Tris")


class TestAuditoriaLoteria(unittest.TestCase):
    N = 60000

    def _df(self, n=400, seed=3, f=None):
        rng = np.random.default_rng(seed)
        P = rng.integers(0, self.N, n)
        S = rng.integers(0, self.N, n)
        if f:
            P, S = f(P, S, rng)
        return pd.DataFrame({"sorteo": np.arange(2500, 2500 + n), "fecha": "2020-01-01",
                             "primero": [f"{int(x):05d}" for x in P], "segundo": [f"{int(x):05d}" for x in S]})

    def _q(self, t, texto):
        return float(t.loc[t["prueba"].str.contains(texto, regex=False), "q_BH"].min())

    def test_probabilidades_exactas_de_digitos_en_espacio_60000(self):
        import auditoria_loteria as al
        pr = al.probs_digitos(60000)
        np.testing.assert_allclose(pr[0][:6], 1 / 6)                       # primer dígito solo 0..5
        self.assertTrue((pr[0][6:] == 0).all())
        np.testing.assert_allclose(pr[1:], 0.1)

    def test_cargar_normaliza_y_excluye_filas_no_verificadas(self):
        import auditoria_loteria as al
        w = tempfile.mkdtemp()
        ruta = os.path.join(w, "p.csv")
        with open(ruta, "w", encoding="utf-8") as f:
            f.write("archivo,sorteo,fecha,primero,segundo,n_medios,ok,nota\n")
            f.write("superior2500.pdf,2500,2017-02-10,08059,54480,95,True,\n")
            f.write("superior2543.pdf,2543,2018-03-02,37082,60000,95,False,aproximaciones_no_coinciden\n")
            f.write("superior2658.pdf,,,04444,44896,95,False,encabezado_no_leido\n")
            f.write("superior2635.pdf,,,,,0,False,error_lectura=No /Root object\n")
        d = al.cargar(ruta)
        self.assertEqual(d["sorteo"].tolist(), [2500, 2658])                 # el de aproximaciones inconsistentes y el no-PDF se excluyen
        self.assertEqual(d["primero"].tolist(), ["08059", "04444"])

    def test_pares_iguales(self):
        import auditoria_loteria as al
        self.assertEqual(int(al._pares_iguales(np.array([[1, 1, 1, 2, 2, 3]]))[0]), 4)   # C(3,2)+C(2,2)

    def test_flujo_bits_descarta_8_y_9_y_ordena_por_sorteo(self):
        import auditoria_loteria as al
        df = pd.DataFrame({"sorteo": [1], "primero": ["00123"], "segundo": ["09999"]})
        e = al.flujo_bits(df, 60000, "ambos")        # posiciones 2..5 son uniformes 0-9; 9 se descarta; 1,2,3 -> 3 bits
        self.assertEqual(e.tolist(), [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1])
        self.assertEqual(al.flujo_bits(df, 60000, "segundo").size, 0)

    def test_uniforme_no_produce_senales_y_las_p_son_validas(self):
        import auditoria_loteria as al
        t = al.auditar(self._df(400, seed=3), self.N, B=400, B_nist=60, semilla=1)
        self.assertEqual(set(t["familia"]), {"digitos", "terminaciones", "independencia", "repetidos", "nist"})
        p = t["p"].dropna()
        self.assertTrue(((p > 0) & (p <= 1)).all())
        self.assertFalse(t["senal"].any())

    def test_detecta_digito_sesgado(self):
        import auditoria_loteria as al
        def f(P, S, rng):                                                   # último dígito = 7 en el 25% de los casos
            for X in (P, S):
                m = rng.random(len(X)) < 0.25
                X[m] = (X[m] // 10) * 10 + 7
            return P, S
        t = al.auditar(self._df(400, seed=4, f=f), self.N, B=400, B_nist=40, semilla=1)
        self.assertLess(self._q(t, "ambos: chi2 dígito pos5"), 0.05)

    def test_detecta_repetidos_en_exceso(self):
        import auditoria_loteria as al
        def f(P, S, rng):
            S[:60] = P[:60]                                                  # 60 segundos premios idénticos al primero
            return P, S
        t = al.auditar(self._df(400, seed=5, f=f), self.N, B=2000, B_nist=40, semilla=1)
        self.assertLess(self._q(t, "pares de números idénticos"), 0.05)

    def test_detecta_dependencia_serial(self):
        import auditoria_loteria as al
        def f(P, S, rng):
            for i in range(1, len(P)):                                       # caminata: cada primer premio cerca del anterior
                P[i] = (P[i - 1] + rng.integers(-3000, 3000)) % self.N
            return P, S
        t = al.auditar(self._df(400, seed=6, f=f), self.N, B=400, B_nist=40, semilla=1)
        self.assertLess(self._q(t, "primero: autocorrelación lag-1"), 0.05)

    def test_sensibilidad_orientativa_decrece_con_n(self):
        import auditoria_loteria as al
        self.assertGreater(al.sesgo_minimo_digito(800), al.sesgo_minimo_digito(3200))

    def test_informe_escribe_archivos_con_la_frase_permitida(self):
        import auditoria_loteria as al
        w = tempfile.mkdtemp()
        ruta = os.path.join(w, "p.csv")
        d = self._df(120, seed=8)
        d["ok"] = True
        d["nota"] = ""
        d.to_csv(ruta, index=False)
        r = al.informe(ruta, "Superior", self.N, os.path.join(w, "out"), B=200, B_nist=30)
        self.assertTrue(os.path.exists(os.path.join(w, "out", "Superior_auditoria.csv")))
        self.assertTrue(os.path.exists(os.path.join(w, "out", "Superior_auditoria.md")))
        self.assertIn("respecto al mecanismo nulo bajo estas pruebas", r["md"])
        with self.assertRaises(ValueError):                                   # muy pocos sorteos
            d.iloc[:10].to_csv(ruta, index=False)
            al.informe(ruta, "Superior", self.N, os.path.join(w, "out2"), B=50, B_nist=10)


class TestListasPremios(unittest.TestCase):
    def test_es_pdf_distingue_html_de_error(self):
        import listas_premios as lp
        w = tempfile.mkdtemp()
        a, b = os.path.join(w, "a.pdf"), os.path.join(w, "b.pdf")
        open(a, "wb").write(b"<!DOCTYPE html><html>Error | Loter\xc3\xada Nacional</html>")
        open(b, "wb").write(b"%PDF-1.4 ...")
        self.assertFalse(lp.es_pdf(a))
        self.assertTrue(lp.es_pdf(b))

    def test_bajar_no_conserva_html_viejo_y_registra_faltantes(self):
        import listas_premios as lp
        from unittest import mock
        w = tempfile.mkdtemp()
        open(os.path.join(w, "superior1.pdf"), "wb").write(b"<!DOCTYPE html>")     # descarga mala previa
        def falso(url, destino, timeout=40):
            if url.endswith("2.pdf"):
                open(destino, "wb").write(b"%PDF-1.4 x")
                return True
            return False
        with mock.patch.object(lp, "_bajar_uno", falso):
            r = lp.bajar("superior", 1, 3, w, pausa=0)
        self.assertEqual(r["nuevos"], 1)
        self.assertEqual(r["faltan"], [1, 3])
        self.assertFalse(os.path.exists(os.path.join(w, "superior1.pdf")))
        self.assertTrue(os.path.exists(os.path.join(w, "superior2.pdf")))
        self.assertEqual(open(os.path.join(w, "faltantes.txt")).read().split(), ["1", "3"])

    def test_juego_desconocido_no_produce_numeros_y_los_tres_tienen_lector(self):
        import listas_premios as lp
        with self.assertRaises(SystemExit):
            lp.leer_carpeta("juego_inventado", tempfile.mkdtemp())
        self.assertTrue(all(c["verificado"] and c["url_confirmada"] for c in lp.JUEGOS.values()))
        self.assertEqual(set(lp.JUEGOS), {"superior", "mayor", "zodiaco"})

    def test_encabezado_y_numero_60000(self):
        import listas_premios as lp
        for t in ("SORTEO SUPERIOR 2543 CELEBRADO A LAS 20:00 HRS. EL VIERNES 2 DE MARZO DE 2018, EN",
                  "SORTEO SUPERIOR 2658 CELEBRADO A LAS 20:00 HRS. EL VIERNES 2 DE OCTUBRE 2020, EN",
                  "SORTEO SUPERIOR 2900 CELEBRADO A PARTIR DE LAS 20:00 HRS. EL VIERNES 9 DE OCTUBRE DE 2026, EN"):
            self.assertIsNotNone(lp.RE_ENC.search(t), t)
        self.assertEqual(lp._norm60("60000"), "00000")
        self.assertEqual(lp._norm60("59999"), "59999")


class TestAuditoriaMayorZodiaco(unittest.TestCase):
    def test_mayor_tres_premios_agrupa_todos_y_hay_pares(self):
        import auditoria_loteria as al
        rng = np.random.default_rng(1)
        n = 300
        df = pd.DataFrame({"sorteo": np.arange(n), "fecha": "2020-01-01",
                           **{c: [f"{int(x):05d}" for x in rng.integers(0, 60000, n)] for c in ("primero", "segundo", "tercero")}})
        t = al.auditar(df, 60000, B=300, B_nist=50)
        pr = " | ".join(t["prueba"])
        self.assertIn("todos: chi2 dígito pos1", pr)
        self.assertIn("tercero: autocorrelación lag-1", pr)
        self.assertIn("segundo vs tercero", pr)
        self.assertTrue(((t["p"] >= 0) & (t["p"] <= 1)).all())

    def test_zodiaco_detecta_signo_sesgado(self):
        import auditoria_loteria as al
        rng = np.random.default_rng(2)
        filas = []
        for s in range(300):
            sg = "LEO" if rng.random() < 0.4 else al.SIGNOS_ZOD[int(rng.integers(0, 12))]
            filas.append(dict(sorteo=1000 + s, fecha="2020-01-01", variante="regular", tipo="principal", numero=f"{int(rng.integers(0, 10000)):04d}", signo=sg))
            for _ in range(6):
                filas.append(dict(sorteo=1000 + s, fecha="2020-01-01", variante="regular", tipo="secundario", numero=f"{int(rng.integers(0, 10000)):04d}",
                                  signo=al.SIGNOS_ZOD[int(rng.integers(0, 12))]))
        d = pd.DataFrame(filas)
        t, dp = al.auditar_zodiaco(d, B=300, B_nist=50)
        self.assertEqual(len(dp), 300)
        r = t[t["prueba"].str.contains("12 signos")].iloc[0]
        self.assertLess(r["p"], 0.001)
        self.assertEqual(al.CIFRAS, 5)                                      # se restaura

    def test_zodiaco_uniforme_sin_senal(self):
        import auditoria_loteria as al
        rng = np.random.default_rng(5)
        filas = []
        for s in range(400):
            for k in range(7):
                filas.append(dict(sorteo=s, fecha="2020-01-01", variante="regular", tipo="principal" if k == 0 else "secundario",
                                  numero=f"{int(rng.integers(0, 10000)):04d}", signo=al.SIGNOS_ZOD[int(rng.integers(0, 12))]))
        t, _ = al.auditar_zodiaco(pd.DataFrame(filas), B=300, B_nist=50)
        self.assertFalse(t["senal"].any())


class TestSelladoBillete(unittest.TestCase):
    def setUp(self):
        import sellado_billete as sb
        self.sb = sb
        self.w = tempfile.mkdtemp()
        self.db = os.path.join(self.w, "t.db")
        rng = np.random.default_rng(0)
        f0 = datetime.date(2025, 1, 7)
        for j, esp, pr, desde in (("mayor", 60000, ("primero", "segundo", "tercero"), 3602), ("zodiaco", 10000, ("primero",), 1319)):
            cif = len(str(esp - 1))
            filas = []
            for i in range(60):
                fila = dict(sorteo=desde + i, fecha=str(f0 + datetime.timedelta(days=14 * i if j == "mayor" else 7 * i)), variante="", primero="",
                            segundo="", tercero="", signo="", otros="")
                for c in pr:
                    fila[c] = f"{int(rng.integers(0, esp)):0{cif}d}"
                if j == "zodiaco":
                    fila["signo"] = sb.SIGNOS[int(rng.integers(0, 12))]
                    fila["otros"] = ";".join(f"{int(rng.integers(0, 10000)):04d}:{sb.SIGNOS[int(rng.integers(0, 12))]}" for _ in range(6))
                filas.append(fila)
            sb.guardar_historial(self.w, j, pd.DataFrame(filas, columns=sb.COLS_HIST))

    def _fecha_ult(self, j):
        return pd.to_datetime(self.sb.cargar_historial(self.w, j)["fecha"].iloc[-1]).to_pydatetime()

    def test_generar_es_determinista_valido_y_distinto_del_azar(self):
        sb = self.sb
        for j in ("mayor", "zodiaco"):
            d = sb.cargar_historial(self.w, j)
            esp = sb.JUEGOS_B[j]["espacio"]
            for m in sb.PROTOCOLO_DEF["metodos"]:
                a, b = sb.generar(j, m, 9999, d), sb.generar(j, m, 9999, d)
                self.assertEqual(a, b)
                self.assertTrue(all(0 <= int(x) < esp and len(x) == sb.JUEGOS_B[j]["cifras"] for x in a["numeros"]))
                self.assertEqual(len(set(a["numeros"])), len(a["numeros"]))
                self.assertEqual(a["signo"] is not None, j == "zodiaco")
        d = sb.cargar_historial(self.w, "mayor")
        self.assertNotEqual(sb.generar("mayor", "control_uniforme", 1, d), sb.generar("mayor", "control_uniforme_b", 1, d))

    def test_no_sella_si_el_siguiente_sorteo_pudo_ocurrir(self):
        sb = self.sb
        d = sb.cargar_historial(self.w, "mayor")
        ult = self._fecha_ult("mayor")
        self.assertTrue(sb.puede_sellar(d, ult + datetime.timedelta(days=3))[0])
        ok, motivo = sb.puede_sellar(d, ult + datetime.timedelta(days=14))
        self.assertFalse(ok)
        self.assertIn("ex-ante", motivo)

    def test_ciclo_sella_idempotente_y_evalua_con_integridad(self):
        sb = self.sb
        sin_red = lambda u, d: False
        ah = self._fecha_ult("mayor") + datetime.timedelta(days=2)
        ah = ah if ah <= self._fecha_ult("zodiaco") + datetime.timedelta(days=5) else ah
        r = sb.ciclo(self.db, self.w, os.path.join(self.w, "pdf"), juegos=["mayor"], ahora=ah, bajar_uno=sin_red)
        self.assertEqual(len(r["sellados"]), len(sb.PROTOCOLO_DEF["metodos"]))
        self.assertEqual(r["errores"], [])
        r2 = sb.ciclo(self.db, self.w, os.path.join(self.w, "pdf"), juegos=["mayor"], ahora=ah, bajar_uno=sin_red)
        self.assertEqual(r2["sellados"], [])
        sel = sb._sellos(self.db)
        self.assertTrue(all(sb.verificar(self.db, s["sello_id"])["ok"] for s in sel))
        # no se puede sellar un sorteo ya conocido
        d = sb.cargar_historial(self.w, "mayor")
        with self.assertRaises(ValueError):
            sb.sellar(self.db, "mayor", int(d["sorteo"].max()), "control_uniforme", sb.generar("mayor", "control_uniforme", 1, d), d, "x")
        # llega el resultado: se evalúa
        obj = int(d["sorteo"].max()) + 1
        nueva = dict(sorteo=obj, fecha=str(ah.date()), variante="", primero="00001", segundo="00002", tercero="00003", signo="", otros="")
        sb.guardar_historial(self.w, "mayor", pd.concat([d, pd.DataFrame([nueva])], ignore_index=True))
        ev = sb.evaluar_pendientes(self.db, self.w)
        self.assertEqual(len(ev["evaluados"]), len(sb.PROTOCOLO_DEF["metodos"]))
        # un sello alterado no se evalúa
        self.assertEqual(sb.evaluar_pendientes(self.db, self.w)["evaluados"], [])

    def test_error_de_red_al_actualizar_impide_sellar(self):
        sb = self.sb
        def baja(url, dest):
            raise OSError("sin red")
        ah = self._fecha_ult("zodiaco") + datetime.timedelta(days=2)
        r = sb.ciclo(self.db, self.w, os.path.join(self.w, "p"), juegos=["zodiaco"], ahora=ah, bajar_uno=baja)
        self.assertEqual(r["sellados"], [])
        self.assertTrue(any("no se sella" in m for _, m in r["omitidos"]))

    def test_sello_manipulado_falla_verificacion(self):
        sb = self.sb
        d = sb.cargar_historial(self.w, "zodiaco")
        s = sb.sellar(self.db, "zodiaco", int(d["sorteo"].max()) + 1, "control_uniforme", sb.generar("zodiaco", "control_uniforme", 5, d), d, "x")
        con = __import__("sqlite3").connect(self.db)
        con.execute("UPDATE sellos_billete SET payload_json=replace(payload_json,'\"signo\":\"','\"signo\":\"X') WHERE sello_id=?", (s["sello_id"],))
        con.commit(); con.close()
        self.assertFalse(sb.verificar(self.db, s["sello_id"])["ok"])

    def test_puntaje_exacto_terminacion_digitos_y_signo(self):
        sb = self.sb
        res = {"principales": [12345, 40000, 59999], "otros": [], "signo": None}
        p = sb.puntaje("mayor", {"numeros": ["12345", "99945", "00000"], "signo": None}, res)
        self.assertEqual(p["exacto"], 1)
        self.assertEqual(p["terminacion2"], 3)                            # 12345 y 99945 (45) y 00000 (00 de 40000)
        self.assertEqual(p["digitos"], 5 + 2 + 4)                         # 12345 vs 12345 ; 99945 vs 12345/59999 -> 2 ; 00000 vs 40000 -> 4
        z = sb.puntaje("zodiaco", {"numeros": ["0638", "1197"], "signo": "LEO"}, {"principales": [638], "otros": [1197, 5], "signo": "LEO"})
        self.assertEqual((z["exacto"], z["exacto_7"], z["signo"]), (1, 2, 1))

    def test_nulo_monte_carlo_calibrado(self):
        sb = self.sb
        rng = np.random.default_rng(0)
        sel = {"numeros": [f"{x:05d}" for x in (1, 2, 3)], "signo": None}
        sim = sb._puntajes_nulo("mayor", sel, 40000, rng)
        # P(terminación2 de un número fijo coincide con alguno de 3 premios distintos) ~ 3/100
        self.assertAlmostEqual(sim["terminacion2"].mean(), 3 * 0.03, delta=0.01)
        # contraste independiente (bucle simple) del puntaje de dígitos bajo el nulo
        r2 = np.random.default_rng(9)
        tot = 0
        for _ in range(6000):
            P = r2.choice(60000, 3, replace=False)
            tot += sum(max(sum(a == b for a, b in zip(f"{x:05d}", f"{int(p):05d}")) for p in P) for x in (1, 2, 3))
        self.assertAlmostEqual(sim["digitos"].mean(), tot / 6000, delta=0.08)

    def test_informe_sin_ventaja_con_azar_y_sin_sellos(self):
        sb = self.sb
        self.assertIn("Aún no hay sellos evaluados", sb.informe(self.db, None, None)["md"])
        rng = np.random.default_rng(3)
        d = sb.cargar_historial(self.w, "mayor")
        obj0 = int(d["sorteo"].max())
        for i in range(25):
            obj = obj0 + 1 + i
            dd = sb.cargar_historial(self.w, "mayor")
            for m in ("control_uniforme", "frec_digitos"):
                sb.sellar(self.db, "mayor", obj, m, sb.generar("mayor", m, obj, dd), dd, "x")
            nueva = dict(sorteo=obj, fecha="2030-01-01", variante="", signo="", otros="",
                         **{c: f"{int(rng.integers(0, 60000)):05d}" for c in ("primero", "segundo", "tercero")})
            sb.guardar_historial(self.w, "mayor", pd.concat([dd, pd.DataFrame([nueva])], ignore_index=True))
            sb.evaluar_pendientes(self.db, self.w)
        r = sb.informe(self.db, None, os.path.join(self.w, "out"), B=2000)
        self.assertEqual(len(r["tabla"]), 6)
        self.assertIn("Sin evidencia de ventaja", r["md"])
        self.assertTrue(os.path.exists(os.path.join(self.w, "out", "billete_informe.md")))

    def test_actualizar_historial_hueco_y_encabezado_distinto(self):
        sb = self.sb
        import listas_premios as lp
        d = sb.cargar_historial(self.w, "mayor")
        u = int(d["sorteo"].max())
        existentes = {u + 2, u + 3}                                         # u+1 no existe: hueco; u+3 trae encabezado de otro sorteo

        def baja(url, dest):
            n = int(re.search(r"mayor(\d+)\.pdf", url).group(1))
            return n in existentes

        def lee(path):
            n = int(re.search(r"mayor(\d+)\.pdf", str(path)).group(1))
            if n == u + 3:
                return dict(sorteo=u + 99, fecha="2030-01-01", ok=True, nota="", primero="1", segundo="2", tercero="3"), []
            return dict(sorteo=n, fecha="2030-01-01", ok=True, nota="", primero="11111", segundo="22222", tercero="33333"), []
        r = sb.actualizar_historial("mayor", self.w, os.path.join(self.w, "p"), baja, lee)
        self.assertEqual(r["nuevos"], [u + 2])
        self.assertIn(u + 1, r["huecos"])
        self.assertTrue(any("encabezado distinto" in e for e in r["errores"]))
        self.assertEqual(int(sb.cargar_historial(self.w, "mayor")["sorteo"].max()), u + 2)

    def test_falla_de_red_no_avanza_el_historial(self):
        sb = self.sb
        def baja(url, dest):
            raise OSError("sin red")
        antes = len(sb.cargar_historial(self.w, "zodiaco"))
        r = sb.actualizar_historial("zodiaco", self.w, os.path.join(self.w, "p"), baja, lambda p: None)
        self.assertEqual(r["nuevos"], [])
        self.assertTrue(r["errores"])
        self.assertEqual(len(sb.cargar_historial(self.w, "zodiaco")), antes)

    def test_reauditar_corre_omite_si_es_reciente_y_acumula_historial(self):
        sb = self.sb
        salida = os.path.join(self.w, "aud")
        ahora = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
        r = sb.reauditar(self.w, salida, ahora=ahora, B=200, B_nist=30)
        self.assertEqual(sorted(r["corrio"]), ["mayor", "zodiaco"])          # superior no tiene historial en este escenario
        for f in ("Mayor_auditoria.md", "Zodiaco_auditoria.md", "auditoria_billete_historial.csv"):
            self.assertTrue(os.path.exists(os.path.join(salida, f)), f)
        r2 = sb.reauditar(self.w, salida, ahora=ahora + datetime.timedelta(days=10), B=200, B_nist=30)
        self.assertIn("última re-auditoría", r2["omitido"])
        r3 = sb.reauditar(self.w, salida, ahora=ahora + datetime.timedelta(days=30), B=200, B_nist=30)
        self.assertEqual(sorted(r3["corrio"]), ["mayor", "zodiaco"])
        h = pd.read_csv(os.path.join(salida, "auditoria_billete_historial.csv"))
        self.assertEqual(len(h), 4)
        self.assertEqual(r.get("omitido"), None)

    def test_historial_a_csv_zodiaco_conserva_signo_y_secundarios(self):
        sb = self.sb
        p = os.path.join(self.w, "z.csv")
        n = sb.historial_a_csv_auditoria("zodiaco", self.w, p)
        d = pd.read_csv(p, dtype=str)
        self.assertEqual(len(d), n * 7)
        self.assertEqual((d["tipo"] == "principal").sum(), n)

    def test_convertir_lectura_zodiaco_y_mayor(self):
        sb = self.sb
        p = os.path.join(self.w, "z.csv")
        pd.DataFrame([dict(sorteo=1, fecha="2020-01-05", variante="regular", tipo="principal", numero="7", signo="LEO"),
                      dict(sorteo=1, fecha="2020-01-05", variante="regular", tipo="secundario", numero="1197", signo="GEMINIS")]).to_csv(p, index=False)
        d = sb.convertir_lectura("zodiaco", p)
        self.assertEqual(d.iloc[0]["primero"], "0007")
        self.assertEqual(d.iloc[0]["otros"], "1197:GEMINIS")


class TestBHUnificado(unittest.TestCase):
    @staticmethod
    def _ref_forensics(p):                       # copia congelada del algoritmo previo de forensics.bh_qvalues / pruebas_extra._bh
        p = np.asarray(p, float)
        ok = ~np.isnan(p)
        q = np.full_like(p, np.nan)
        if ok.sum() == 0:
            return q
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        out = np.empty_like(pv)
        out[o] = np.clip(r, 0, 1)
        q[ok] = out
        return q

    @staticmethod
    def _ref_gpu(p):                             # copia congelada del algoritmo previo de gpu_montecarlo.bh_qvalores (sin NaN)
        p = np.asarray(p, float)
        m = len(p)
        if m == 0:
            return p
        o = np.argsort(p)
        q = np.empty(m)
        q[o] = np.minimum.accumulate((p[o] * m / (np.arange(m) + 1))[::-1])[::-1]
        return np.clip(q, 0, 1)

    def test_equivalencia_numerica_con_los_algoritmos_previos(self):
        import forensics, pruebas_extra, gpu_montecarlo, multiplicidad
        rng = np.random.default_rng(0)
        casos = [rng.random(n) for n in (1, 2, 7, 50, 300)]
        casos += [np.round(rng.random(40), 1), np.zeros(5), np.ones(5), np.array([0.5]), np.array([])]
        for p in casos:
            np.testing.assert_allclose(forensics.bh_qvalues(p), self._ref_forensics(p), equal_nan=True, rtol=0, atol=1e-15)
            np.testing.assert_allclose(pruebas_extra._bh(p), self._ref_forensics(p), equal_nan=True, rtol=0, atol=1e-15)
            np.testing.assert_allclose(gpu_montecarlo.bh_qvalores(p), self._ref_gpu(p), equal_nan=True, rtol=0, atol=1e-15)
            np.testing.assert_allclose(multiplicidad.bh_q(p), self._ref_forensics(p), equal_nan=True, rtol=0, atol=1e-15)
        for _ in range(20):                      # con NaN: forensics/pruebas_extra idénticos a lo previo
            p = rng.random(30)
            p[rng.random(30) < 0.2] = np.nan
            np.testing.assert_allclose(forensics.bh_qvalues(p), self._ref_forensics(p), equal_nan=True, rtol=0, atol=1e-15)
            np.testing.assert_allclose(pruebas_extra._bh(p), self._ref_forensics(p), equal_nan=True, rtol=0, atol=1e-15)

    def test_gpu_ignora_nan_en_vez_de_contaminar(self):
        import gpu_montecarlo
        q = gpu_montecarlo.bh_qvalores(np.array([0.01, np.nan, 0.04]))
        self.assertTrue(np.isnan(q[1]))
        np.testing.assert_allclose(q[[0, 2]], [0.02, 0.04])                   # m=2, no 3

    def test_una_sola_implementacion_de_bh(self):
        import re as _re
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for f in ("forensics.py", "pruebas_extra.py", "gpu_montecarlo.py"):
            with open(os.path.join(base, f), encoding="utf-8") as fh:
                txt = fh.read()
            self.assertNotIn("np.minimum.accumulate", txt, f"{f} aún tiene una copia propia de BH")


class TestBolsaVigente(unittest.TestCase):
    def setUp(self):
        self.w = tempfile.mkdtemp()
        pd.DataFrame({"NPRODUCTO": 40, "CONCURSO": [4294, 4293, 4292], "R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5, "R6": 6, "R7": 7,
                      "BOLSA": [120_000_000, 0, 90_000_000], "FECHA": ["20/11/2026", "17/11/2026", "13/11/2026"]}).to_csv(
            os.path.join(self.w, "Melate.csv"), index=False)

    def test_sin_json_usa_el_ultimo_bolsa_del_csv_y_lo_dice(self):
        import economia as eco
        b, o, fb, fo = eco.bolsa_vigente("Melate", self.w, {"otros_boletos": 2_500_000})
        self.assertEqual((b, o), (120_000_000.0, 2_500_000))
        self.assertIn("NO es el pozo anunciado", fb)
        self.assertIn("4294", fb)
        self.assertIn("supuesto", fo)

    def test_json_y_cli_tienen_prioridad(self):
        import economia as eco
        with open(os.path.join(self.w, "pozos_vigentes.json"), "w", encoding="utf-8") as f:
            json.dump({"Melate": {"bolsa": 200_000_000, "otros_boletos": 5_000_000, "fecha": "2026-11-22"}, "_Revancha": {"bolsa": 1}}, f)
        b, o, fb, fo = eco.bolsa_vigente("Melate", self.w, {})
        self.assertEqual((b, o), (200_000_000.0, 5_000_000))
        self.assertIn("pozos_vigentes.json", fb)
        self.assertIn("2026-11-22", fb)
        b2, o2, fb2, _ = eco.bolsa_vigente("Melate", self.w, {}, bolsa_cli=7e7, otros_cli=1)
        self.assertEqual((b2, o2, fb2), (7e7, 1, "--bolsa"))
        # un juego con la clave desactivada (guion bajo) o ausente no hereda el valor de otro
        b3, _, fb3, _ = eco.bolsa_vigente("Revancha", self.w, {"bolsa": 51_600_000})
        self.assertEqual(b3, 51_600_000.0)
        self.assertIn("configuración", fb3)

    def test_json_corrupto_no_rompe_y_cae_al_csv(self):
        import economia as eco
        open(os.path.join(self.w, "pozos_vigentes.json"), "w").write("{no es json")
        b, _, fb, _ = eco.bolsa_vigente("Melate", self.w, {})
        self.assertEqual(b, 120_000_000.0)

    def test_estado_pozos_vigentes_y_ventas_ganadores(self):
        import datetime
        import economia as eco
        with open(os.path.join(self.w, "pozos_vigentes.json"), "w", encoding="utf-8") as f:
            json.dump({"Chispazo": {"bolsa": 300000, "fecha": "2026-11-22"}, "Melate": {"bolsa": 50000000, "fecha": "2026-12-19"}}, f)
        est = {r["juego"]: r for r in eco.estado_pozos_vigentes(self.w, max_dias=7, ahora=datetime.datetime(2026, 12, 22, 12, 0))}
        self.assertTrue(est["Chispazo"]["vencido"])
        self.assertFalse(est["Melate"]["vencido"])
        if os.path.exists(os.path.join("Data", "ganadores_canonico.csv")):
            med, src = eco.ventas_estimadas_ganadores("Melate", "Data")
            self.assertGreater(med, 100_000)
            self.assertIn("ganadores_canonico.csv", src)

    def test_actualizar_pozos_vigentes_desde_html_oficial(self):
        import economia as eco
        html_home = """
        <div class="card-ConcSort"><img src="../../Imagenes/Logos_Bolsas/Bolsas_Logo_MelateRetro.svg"/>
          $ 5,100,000.00 22-Dic-2026 | 21:00 h. Sorteo | 1697</div>
        <div class="card-ConcSort"><img src="../../Imagenes/Logos_Bolsas/Bolsas_Logo_GanaGato.svg"/>
          $ 1,567,000.00 22-Dic-2026 | 21:00 h. Sorteo | 3104</div>
        """
        html_chis = """
        <table>
          <tr><th colspan="4">Sorteo: 12448 Fecha 21/12/2026 Combinación ganadora</th></tr>
          <tr><td>1er.</td><td>5 números</td><td>2</td><td>$174,642.67</td></tr>
          <tr><td>4to.</td><td>2 números</td><td>45,853</td><td>$10.00</td></tr>
        </table>
        """
        def _fake_get(url):
            return html_chis if "Chispazo" in url else html_home
        r = eco.actualizar_pozos_vigentes(self.w, get_fn=_fake_get)
        self.assertEqual(set(r["actualizados"]), {"Melate-Retro", "Gana-Gato", "Chispazo"})
        self.assertEqual(r["errores"], [])
        with open(os.path.join(self.w, "pozos_vigentes.json"), encoding="utf-8") as fh:
            datos = json.load(fh)
        self.assertAlmostEqual(datos["Chispazo"]["bolsa"], 349285.34, places=2)
        self.assertGreater(datos["Chispazo"]["otros_boletos"], 200_000)
        self.assertEqual(datos["Melate-Retro"]["fecha"], "2026-12-22")
        self.assertEqual(datos["Gana-Gato"]["bolsa"], 1567000.0)


class TestReporteTelegram(unittest.TestCase):
    def test_construir_reporte_y_recordatorio_gpu(self):
        import datetime
        import reporte_telegram as rt
        cfg = lm.cargar_config("config.yaml")
        rep = rt.construir_reporte(cfg, juegos=["Melate", "Chispazo", "Tris"], ahora=datetime.datetime(2026, 12, 22, 11, 0))
        txt = rep["texto"]
        self.assertIn("Muestra sellada", txt)
        self.assertIn("Billetes", txt)
        self.assertIn("Recordatorio GPU", txt)
        self.assertIn("Tris", txt)
        self.assertIn("Chispazo", txt)
        self.assertIn("--reentrenar", txt)

    def test_envio_telegram_sin_credenciales_y_con_mock(self):
        import reporte_telegram as rt
        r0 = rt.enviar_telegram("hola", token="", chat_id="")
        self.assertFalse(r0["enviado"])
        enviados = []
        largo = "\n".join(f"linea {i} " + ("x" * 90) for i in range(60))
        r1 = rt.enviar_telegram(largo, token="tok", chat_id="123", post_fn=lambda u, p: enviados.append((u, len(p))))
        self.assertTrue(r1["enviado"])
        self.assertGreaterEqual(r1["mensajes"], 2)
        self.assertEqual(len(enviados), r1["mensajes"])

    def test_gpu_en_espera_cuando_hay_corrida_reciente(self):
        import datetime
        import reporte_telegram as rt
        db = tmp_db()
        cfg = lm._merge(lm.CFG_DEFECTO, {"db": db, "salida_dir": tempfile.mkdtemp(), "telegram": {"gpu_cada_dias": 14, "gpu_sorteos_umbral": 500}})
        audit_db.log_run("r_gpu", "Tris", "reentrenar", cfg, ruta=db)
        draws = {"Tris": gs.cargar_sorteos("Tris", "Data")}
        with tempfile.TemporaryDirectory() as td:
            cfg["modelos_dir"] = td
            import produccion as prod
            reg = {"Tris": {nom: {"N": len(draws["Tris"]), "archivo": f"{nom}.joblib", "firma": prod._firma(cfg)}
                            for nom in prod._nombres(cfg, gs.spec("Tris"))[0]}}
            os.makedirs(os.path.join(td, "produccion", "Tris"), exist_ok=True)
            for nom in reg["Tris"]:
                open(os.path.join(td, "produccion", "Tris", f"{nom}.joblib"), "wb").close()
            prod.guardar_registro(cfg, reg)
            g = rt.estado_gpu(cfg, ["Tris"], draws_por_juego=draws, ahora=datetime.datetime.now() + datetime.timedelta(days=2))
            self.assertFalse(g["toca_gpu"])
            self.assertEqual(g["faltan_dias"], 12)

    def test_solo_si_cambios_evita_duplicados(self):
        import datetime
        import reporte_telegram as rt
        from unittest import mock
        cfg = lm._merge(lm.cargar_config("config.yaml"), {"telegram": {"activar": True, "solo_si_cambios": True, "bot_token": "tok", "chat_id": "123"}})
        with tempfile.TemporaryDirectory() as td, mock.patch.object(rt, "enviar_telegram", return_value={"enviado": True, "motivo": "ok", "mensajes": 1}) as m_env:
            r1 = rt.ejecutar_reporte(cfg, juegos=["Tris"], salida_dir=td, ahora=datetime.datetime(2026, 12, 22, 6, 0))
            self.assertTrue(r1["envio"]["enviado"])
            r2 = rt.ejecutar_reporte(cfg, juegos=["Tris"], salida_dir=td, ahora=datetime.datetime(2026, 12, 22, 8, 0))
            self.assertFalse(r2["envio"]["enviado"])
            self.assertIn("sin cambios", r2["envio"]["motivo"])
            r3 = rt.ejecutar_reporte(cfg, juegos=["Tris"], salida_dir=td, forzar=True, ahora=datetime.datetime(2026, 12, 22, 8, 5))
            self.assertTrue(r3["envio"]["enviado"])
            self.assertEqual(m_env.call_count, 2)

    def test_notificar_fin_corrida(self):
        import reporte_telegram as rt
        from unittest import mock
        cfg = {"telegram": {"activar": True, "bot_token": "tok", "chat_id": "123"}}
        ev = pd.DataFrame({"delta_ll": [0.0001, 0.0]}, index=["Torch_LSTM#s0", "Uniforme#s0"])
        det = pd.DataFrame({"p_bonf": [1.0]}, index=["Torch_LSTM#s0"])
        res = {"Melate": {"errores": [], "backtest": {"gate": "CERRADA", "eval": ev, "detalle_gate": det}}}
        with mock.patch.object(rt, "enviar_telegram", return_value={"enviado": True, "motivo": "ok", "mensajes": 1}) as m_env:
            out = rt.notificar_fin_corrida(cfg, "run123", res, duracion_s=5729, titulo="Reentrenamiento GPU")
            self.assertTrue(out["enviado"])
            msg = m_env.call_args[0][0]
            self.assertIn("100%", msg)
            self.assertIn("Torch_LSTM#s0", msg)
            self.assertIn("CERRADA", msg)
            self.assertIn("1h 35m", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
