#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app_ui.py - Interfaz Streamlit del sistema de auditoría de loterías.

Lanzar:   python -m streamlit run app_ui.py

Arriba: banner de salud de datos (7 juegos, AL DÍA / DESACTUALIZADO, botón "Forzar Actualización de CSVs") y, al
abrir, evaluación automática de las predicciones N->N+1 pendientes cuyo sorteo ya salió.
Pestañas: 1) Configurar y Ejecutar  2) Resultados, Gráficas y Volantes  3) Predicciones Posibles
          4) Meta-Evaluador N->N+1  5) Historial de Corridas y Logs (exportación CSV/JSON).
Todo error se muestra en pantalla con su traceback completo (y queda en la tabla error_logs).
"""
import json
import os
import secrets
import tempfile
import time

import numpy as np
import pandas as pd
import streamlit as st

import acciones as acc
import audit_db
import config_forense as cfg_forense_mod
import config_unificada as cu
import control_center as cc
import economia as eco_mod
import deep_audit as da
import descargar_sorteos as dl
import games_spec as gs
import ganadores as gan_mod
import pruebas_extra as px
import produccion as prod
import black_box as bb
import gpu_montecarlo as gmc
import gpu_utils as gu
import lottery_master as lm
import meta_evaluator as me
import models_forensic as mf
import verificacion as ve
import wheeling as wh

try:
    import plotly.graph_objects as go
except Exception:          # plotly es opcional: sin él se usan los gráficos nativos de Streamlit
    go = None

st.set_page_config(page_title="Auditoría de loterías", layout="wide")


# ----------------------------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------------------------
def mostrar_error(contexto, exc, db):
    """Traceback completo en pantalla + stderr + error_logs. Nunca se traga la excepción."""
    tb = audit_db.log_error(contexto, exc, db)
    st.error(f"{contexto}: {type(exc).__name__}: {exc}")
    with st.expander("Ver traceback completo"):
        st.code(tb)


def seguro(contexto, _db, f, *a, **k):
    try:
        return f(*a, **k)
    except Exception as e:
        mostrar_error(contexto, e, _db)
        return None


def df_a_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def mostrar_boleto(juego, bol, mascara=None):
    """Muestra un boleto. Gana-Gato: texto con cuadrantes + mini-cuadrícula 3x3 (verde = casilla acertada)."""
    try:
        gg = juego == "Gana-Gato" and len(bol) == len(gs.CUADRANTES_GANAGATO)
    except Exception:
        gg = False
    if gg:
        cu = gs.formatear_cuadrantes_ganagato(bol)
        ca, cb = st.columns([3, 1])
        ca.markdown("\n".join(f"- {l}" for l in cu["lineas"]))
        cb.markdown(gs.cuadricula_ganagato_html(bol, mascara), unsafe_allow_html=True)
    else:
        st.code(" ".join(map(str, bol)))


def banner_salud(estados):
    """Una tarjeta por juego con su estado."""
    cols = st.columns(len(estados))
    for c, e in zip(cols, estados):
        txt = f"**{e['juego']}**\n\n{e['estado']}"
        if e.get("ultimo_concurso"):
            txt += f"\n\nconcurso {e['ultimo_concurso']} ({e['ultima_fecha']})"
        if e.get("dias_atraso"):
            txt += f"\n\natraso: {e['dias_atraso']} d"
        if e["estado"] == "AL DÍA":
            c.success(txt)
        elif e["estado"] == "DESACTUALIZADO":
            c.warning(txt)
        else:
            c.error(txt)
        if e.get("detalle"):
            with c.expander("detalle"):
                st.code(e["detalle"])


def etiqueta_modelo(nombre):
    """'X (Rápido)', 'X (Pesado)' o 'X (Pesado - requiere xgboost)' según categoría y disponibilidad."""
    cls = next((c for c in mf.ZOO if c.nombre == nombre), None)
    cat = mf.categoria(nombre)
    if cls is not None and not cls.disponible:
        return f"{nombre} ({cat} - requiere {cls.requiere})"
    return f"{nombre} ({cat})"


def nombres_disponibles():
    return [c.nombre for c in mf.ZOO if c.disponible]


def preset_etiquetas(preset):
    if preset == "Rápidos":
        return [etiqueta_modelo(n) for n in mf.RAPIDOS]
    if preset == "Todos":
        return [etiqueta_modelo(n) for n in mf.TODOS if n in nombres_disponibles()]
    return None


ETQ2NOM = {etiqueta_modelo(n): n for n in mf.TODOS}


def _cambio_preset():
    p = st.session_state.get("preset", "Rápidos")
    et = preset_etiquetas(p)
    if et is not None:                      # "Personalizado" conserva la selección actual
        st.session_state["modelos_sel"] = et
        st.session_state["semillas"] = 1 if p == "Rápidos" else 3


def _cambio_modelos():
    sel = set(st.session_state.get("modelos_sel", []))
    for p in ("Rápidos", "Todos"):
        if sel == set(preset_etiquetas(p)):
            st.session_state["preset"] = p
            return
    st.session_state["preset"] = "Personalizado"


def evaluar_pendientes_auto(juegos, data_dir, db):
    """Evalúa las predicciones pendientes de los juegos con CSV local. Devuelve {juego: n_evaluadas}."""
    out = {}
    for j in juegos:
        ruta = os.path.join(data_dir, gs.spec(j).archivo)
        if not os.path.exists(ruta) or not audit_db.pendientes(j, db):
            continue
        d = seguro(f"auto_evaluar:{j}", db, gs.cargar_sorteos, j, data_dir)
        if d is None:
            continue
        ev = seguro(f"auto_evaluar:{j}", db, me.evaluar_pendientes, d, j, db)
        out[j] = 0 if ev is None else len(ev)
    return out


# ----------------------------------------------------------------------------------------------
# Estado de sesión y configuración
# ----------------------------------------------------------------------------------------------
cfg_base = lm.cargar_config("config.yaml")
DB = cfg_base["db"]
os.environ["LOTTERY_ORIGEN"] = "UI"          # todo lo que se registre desde aquí (y sus procesos hijos) queda con origen UI
audit_db.init_db(DB)

if "preset" not in st.session_state:
    st.session_state["preset"] = "Rápidos"
if "semillas" not in st.session_state:
    st.session_state["semillas"] = int(cfg_base["modelos"].get("semillas", 1))
if "modelos_sel" not in st.session_state:
    st.session_state["modelos_sel"] = preset_etiquetas("Rápidos")

st.sidebar.header("Parámetros")
juegos_sel = st.sidebar.multiselect("Juegos", list(gs.GAMES), default=cfg_base["juegos"])
rapido = st.sidebar.checkbox("Modo rápido (sin detectores pesados)", value=True)
st.sidebar.radio("Conjunto de modelos", ["Rápidos", "Todos", "Personalizado"], key="preset",
                 on_change=_cambio_preset)
st.sidebar.multiselect("Modelos a ejecutar", list(ETQ2NOM), key="modelos_sel", on_change=_cambio_modelos)
with st.sidebar.expander("Ver catálogo: Rápidos vs. Todos"):
    st.markdown("**Rápidos** (" + str(len(mf.RAPIDOS)) + "): " + ", ".join(mf.RAPIDOS))
    st.markdown("**Pesados** (" + str(len(mf.PESADOS)) + "): "
                + ", ".join(f"{n} (requiere {c.requiere})" if (c := next(x for x in mf.ZOO if x.nombre == n)).requiere
                          else n for n in mf.PESADOS))
    st.caption("Los modelos Pesados con dependencia opcional (xgboost, tensorflow) se omiten si no están "
               "instalados; la etiqueta indica qué paquete falta. Uniforme siempre se incluye como referencia.")
semillas = st.sidebar.number_input("Número de semillas", 1, 10, step=1, key="semillas",
                                   help="Repeticiones por modelo estocástico; Rápidos=1, Todos=3")
st.sidebar.subheader("GPU / PyTorch")
_gcfg = cfg_base.get("gpu_y_avanzado", {})
_opc_disp = ["auto", "cuda", "cpu", "numpy"]
disp_sel = st.sidebar.selectbox("Dispositivo", _opc_disp, index=_opc_disp.index(str(_gcfg.get("dispositivo", "auto")))
                                if str(_gcfg.get("dispositivo", "auto")) in _opc_disp else 0, key="gpu_dispositivo")
_opc_prec = ["auto", "float16", "float32"]
prec_sel = st.sidebar.selectbox("Precisión", _opc_prec, index=_opc_prec.index(str(_gcfg.get("precision", "auto")))
                                if str(_gcfg.get("precision", "auto")) in _opc_prec else 0, key="gpu_precision")
feat_av = st.sidebar.checkbox("Características avanzadas (EWMA, gaps, KL/Wasserstein, CUSUM)",
                              value=bool(_gcfg.get("features_avanzadas", False)),
                              help="Agrega un bloque sin fuga a F; lo usa Torch_MLP. Cambia las entradas del modelo.")
GESTOR = gu.GestorDispositivo(disp_sel, prec_sel, int(cfg_base.get("seed", 0)), float(_gcfg.get("fraccion_vram", 0.6)))
_gi = GESTOR.info()
if _gi["cuda_disponible"] and GESTOR.usa_cuda:
    st.sidebar.success(f"GPU: {_gi['gpu']} (cc {_gi['capacidad']})")
    _tot, _lib, _uso = _gi["vram_total_gb"], _gi["vram_libre_gb"], _gi["vram_usada_torch_gb"]
    st.sidebar.progress(min(1.0, max(0.0, 1.0 - _lib / _tot)) if _tot else 0.0,
                        text=f"VRAM: {_tot - _lib:.1f}/{_tot:.1f} GB en uso (torch: {_uso:.2f} GB)")
    st.sidebar.caption(f"torch {_gi['torch_version']} · CUDA {_gi['cuda_version']} · {_gi['precision']}")
else:
    st.sidebar.warning("Sin GPU CUDA activa: " + (_gi["motivo_fallback"] or "se usa CPU") +
                       f" (backend: {_gi['backend']})")
    if not _gi["torch_instalado"]:
        st.sidebar.caption("Instala PyTorch con CUDA (ver README/requirements-gpu.txt).")
persistir = st.sidebar.checkbox("Guardar modelos entrenados (modelos_entrenados/)",
                                value=bool(cfg_base.get("persistir_modelos", False)))
backtest = st.sidebar.number_input("Sorteos de backtest", 100, 3000, int(cfg_base["modelos"]["backtest"]), 50)
Bmc = st.sidebar.number_input("Simulaciones Monte Carlo (B)", 20, 1000, int(cfg_base["forense"]["B"]), 20)
ncal = st.sidebar.number_input("Sorteos de calibración (outliers)", 5000, 200000,
                               int(cfg_base["outliers"]["n_calibracion"]), 5000)
alpha = st.sidebar.number_input("alpha", 0.001, 0.2, float(cfg_base["alpha"]), 0.005, format="%.3f")
auto = st.sidebar.checkbox("Auto-actualizar CSVs al abrir", value=bool(cfg_base["auto_actualizar"]))

modelos_elegidos = [ETQ2NOM[e] for e in st.session_state.get("modelos_sel", []) if e in ETQ2NOM]
modelos_elegidos = [n for n in modelos_elegidos if n in nombres_disponibles()]
if "Uniforme" not in modelos_elegidos:
    modelos_elegidos.append("Uniforme")

cfg = lm._merge(cfg_base, {
    "forense": {"B": int(Bmc), "incluir_pesados": not rapido},
    "outliers": {"n_calibracion": int(ncal)}, "alpha": float(alpha),
    "persistir_modelos": bool(persistir),
    "gpu_y_avanzado": {"dispositivo": disp_sel, "precision": prec_sel, "features_avanzadas": bool(feat_av)},
    "modelos": {"backtest": int(backtest), "conjunto": modelos_elegidos, "semillas": int(semillas)}})

st.title("Auditoría forense de loterías mexicanas")
st.caption("Hipótesis: esfera mecánica sesgada, deriva intradía/operador, fallas de PRNG y anti-selección financiera. "
           "La ausencia de rechazo NO prueba equidad: ver potencia (MDE) en la pestaña de resultados.")

# ---- banner de salud --------------------------------------------------------------------------
if "estados" not in st.session_state:
    with st.spinner("Verificando frescura de los CSV..."):
        st.session_state["estados"] = seguro("verificar_datos", DB, dl.verificar_y_actualizar_datos,
                                             juegos_sel or None, auto, cfg["data_dir"], db=DB) or []
estados = st.session_state["estados"]
if estados:
    banner_salud(estados)
c1, c2 = st.columns([1, 4])
if c1.button("Forzar Actualización de CSVs"):
    with st.spinner("Descargando..."):
        st.session_state["estados"] = seguro("forzar_actualizacion", DB, dl.verificar_y_actualizar_datos,
                                             juegos_sel or None, True, cfg["data_dir"], db=DB) or []
    st.session_state["auto_eval"] = None        # fuerza re-evaluar pendientes con los datos nuevos
    st.rerun()
if any(e["estado"] != "AL DÍA" for e in estados):
    c2.info("Hay CSV desactualizados o ausentes: los juegos sin datos se omiten en la auditoría. "
            "Si la descarga falla, revisa el traceback en 'detalle' y en la pestaña de Logs.")

# ---- evaluación automática N -> N+1 al abrir (y tras actualizar CSVs) -----------------------------
if st.session_state.get("auto_eval") is None:
    with st.spinner("Evaluando predicciones pendientes con los datos locales..."):
        st.session_state["auto_eval"] = evaluar_pendientes_auto(list(gs.GAMES), cfg["data_dir"], DB)
_ae = st.session_state.get("auto_eval") or {}
if _ae and sum(_ae.values()) > 0:
    st.success("Evaluación automática N→N+1: " + "; ".join(f"{j}: {n} predicciones evaluadas"
                                                         for j, n in _ae.items() if n))
elif _ae is not None:
    st.caption("Evaluación automática N→N+1: no había predicciones pendientes con sorteo ya publicado.")

# ----------------------------------------------------------------------------------------------
# Resultados activos: sesión actual, o la última auditoría guardada (payload en disco ligado al run_id)
# ----------------------------------------------------------------------------------------------
def _cargar_ultima_guardada(forzar=False):
    """Carga (una vez por sesión) la última auditoría guardada. NO se cachea el 'no hay nada': si aparece un payload
    nuevo (otra sesión, CLI, segundo plano) se recarga solo."""
    actual = st.session_state.get("res_guardada")
    nuevo_id = audit_db.ultimo_payload_id(DB)
    if forzar or actual is None or (nuevo_id and actual.get("run_id") != nuevo_id):
        with st.spinner("Cargando la última auditoría guardada…"):
            st.session_state["res_guardada"] = seguro("ultima_auditoria", DB, audit_db.ultimo_payload, DB, cfg["salida_dir"])
    return st.session_state.get("res_guardada")


def resultados_activos():
    """-> (res, run_id, origen, fecha). origen: 'sesion' | 'guardada' | None."""
    rs = st.session_state.get("res")
    if rs:
        return rs, st.session_state.get("run_id"), "sesion", None
    g = _cargar_ultima_guardada()
    if g and g.get("res"):
        return g["res"], g.get("run_id"), "guardada", g.get("ts")
    return None, None, None, None


RES, RUN_ACTIVO, ORIGEN_RES, FECHA_RES = resultados_activos()


def _insumos_coberturas(juegos):
    """Probabilidades, Honesty Gate y concurso objetivo más recientes por juego (resultados activos o SQLite)."""
    probs, gates, objs = {}, {}, {}
    for j in juegos:
        r = (RES or {}).get(j) or {}
        bt = r.get("backtest")
        if bt is not None and r.get("pronostico"):
            probs[j] = np.asarray(r["pronostico"]["probabilidades"], float)
            gates[j] = bt.get("gate", "CERRADA")
            objs[j] = r.get("objetivo")
        else:
            gp = audit_db.predicciones_juego(j, False, DB)
            gates[j] = gp[-1]["gate"] if gp else "CERRADA"
            objs[j] = gp[-1]["concurso_objetivo"] if gp else None
    return probs, gates, objs


def correr_todas_coberturas(juegos=None, run_id=None):
    """Botón global: coberturas de todos los juegos, con barra de progreso, persistidas en la Capa 5 del run_id."""
    juegos = juegos or list(gs.GAMES)
    rid = run_id or RUN_ACTIVO or audit_db.ultimo_run_id(DB) or ("manual-" + audit_db.nuevo_run_id())
    probs, gates, objs = _insumos_coberturas(juegos)
    barra = st.progress(0.0, text="Coberturas...")
    out = wh.correr_todas(juegos, rid, DB, cfg, probs, gates, objs, GESTOR,
                          lambda fr, msg: barra.progress(min(1.0, float(fr)), text=msg))
    barra.progress(1.0, text="Coberturas completadas")
    st.session_state["cob_todas"] = {"run_id": rid, "res": out}
    return out


def zip_coberturas(out):
    """ZIP en memoria: un CSV por juego + consolidado (los juegos con error se listan en errores.txt)."""
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for j, r in out.items():
            if "tabla" in r:
                z.writestr(f"{j}_cobertura.csv", r["tabla"].to_csv(index=False))
        z.writestr("todos_los_volantes.csv", wh.consolidar_coberturas(out).to_csv(index=False))
        err = [f"{j}: {r['error']}" for j, r in out.items() if "error" in r]
        if err:
            z.writestr("errores.txt", "\n".join(err))
    return buf.getvalue()


def mostrar_resultado_coberturas():
    cob = st.session_state.get("cob_todas")
    if not cob:
        return
    out = cob["res"]
    st.success(f"Coberturas guardadas en la Capa 5 del run_id {cob['run_id']}")
    for j, r in out.items():
        if "error" in r:
            st.error(f"{j}: {r['error']}")
            continue
        with st.expander(f"{j} · {len(r['boletos'])} boletos · {r['metodo']}"):
            st.dataframe(r["tabla"])
            if j == "Gana-Gato":
                for b in r["boletos"][:6]:
                    mostrar_boleto(j, b)
    st.download_button("Descargar todos los volantes (ZIP)", zip_coberturas(out), file_name="coberturas_todos_los_juegos.zip",
                       mime="application/zip", key="dl_cob_zip")
    st.download_button("Descargar consolidado (CSV)", df_a_csv_bytes(wh.consolidar_coberturas(out)),
                       file_name="coberturas_consolidado.csv", mime="text/csv", key="dl_cob_csv")


# ----------------------------------------------------------------------------------------------
# Registro maestro (CLI + UI): encabezado fijo arriba de toda la app y navegación entre pestañas
# ----------------------------------------------------------------------------------------------
TAB_TABLERO = "📊 Tablero Maestro Summary (Por Juego y Por Paso)"
TAB_CONTROL = "🎛️ Centro de Control 5.0"


def estado_maestro():
    """Último estado REAL por juego y paso (SQLite + archivos), de CUALQUIER origen (CLI o UI)."""
    try:
        return audit_db.obtener_ultima_ejecucion_completa(DB, list(gs.GAMES), cfg["salida_dir"], cfg["data_dir"])
    except Exception as e:
        mostrar_error("obtener_ultima_ejecucion_completa", e, DB)
        return None


ULT = estado_maestro()
_g = (ULT or {}).get("global") or {}
st.markdown("#### 🧭 Última ejecución registrada")
h1, h2, h3, h4, h5, h6 = st.columns(6)
h1.metric("Último run_id", str(_g.get("run_id") or "—"))
h2.metric("Fecha y hora", str(_g.get("ts") or "—")[:19])
h3.metric("Origen", str(_g.get("origen") or "—"))
h4.metric("Último concurso en CSV", str(_g.get("ultimo_concurso_csv") or "—"))
h5.metric("Estado global", str(_g.get("estado") or "—"))
if h6.button("🔄 Refrescar estado", key="hdr_refrescar"):
    st.rerun()
if ULT and _g.get("estado") not in (None, "COMPLETO", "SIN EJECUCIONES"):
    st.caption("Lo que falta por juego está en la pestaña «" + TAB_TABLERO + "»: cada paso pendiente tiene su botón para correrlo.")
_nav = st.session_state.get("_nav")
if _nav:
    st.info(f"🔎 Navegación desde el tablero → abre la pestaña **{_nav['tab']}** · juego: **{_nav.get('juego') or '—'}** · "
            f"modelo/paso: **{_nav.get('modelo') or '—'}**")
    if st.button("Quitar aviso", key="nav_quitar"):
        st.session_state["_nav"] = None
        st.rerun()


def _opciones_validas(clave):
    """Opciones de los selectores de juego de cada pestaña (para no fijar un valor que el selector no ofrece)."""
    _ok = [e["juego"] for e in estados if e["estado"] in ("AL DÍA", "DESACTUALIZADO")]
    return {"f2_juego": [j for j in juegos_sel if j in _ok], "c4_juego": [j for j in juegos_sel if j in _ok],
            "sd_juego": _ok or list(gs.GAMES), "f4_juego": _ok or list(gs.GAMES), "r7_juego": list(gs.GAMES),
            "pp_juego": juegos_sel or list(gs.GAMES), "wh_juego": [j for j in gs.GAMES if gs.spec(j).tipo == "subset"]}.get(clave, [])


def _ir_a(paso, juego, modelo=None):
    """on_click: guarda destino y filtro de juego (solo si el selector lo ofrece). El salto de pestaña lo hace el JS de abajo."""
    tab, clave = acc.DESTINO_PASO.get(paso, (None, None))
    if clave and juego in _opciones_validas(clave):
        st.session_state[clave] = juego
    st.session_state["_nav"] = {"tab": tab, "juego": juego, "modelo": modelo or acc.ETIQUETA_PASO.get(paso, paso)}
    st.session_state["_nav_js"] = tab


def _saltar_pestana():
    """Streamlit no tiene API para cambiar de pestaña por código: se simula el clic en la pestaña con un script mínimo.
    Si el navegador lo bloquea, el aviso azul de arriba indica a qué pestaña ir (la selección de juego sí queda hecha)."""
    destino = st.session_state.pop("_nav_js", None)
    if not destino:
        return
    try:
        import streamlit.components.v1 as components
        components.html("<script>const t=%s;const d=window.parent.document;"
                        "for(const b of d.querySelectorAll('button[role=tab]')){"
                        "if(b.innerText.trim()===t){b.click();break;}}</script>" % json.dumps(destino), height=0)
    except Exception:
        pass


def _correr_en_panel(acciones, juegos, titulo):
    """Ejecuta una o varias acciones con barra de progreso y log visibles en tiempo real; deja el log en sesión y en disco."""
    barra = st.progress(0.0, text=titulo)
    caja = st.empty()
    lineas = []
    t0 = time.perf_counter()

    def log(t):
        lineas.append(f"[{time.strftime('%H:%M:%S')}] {t}")
        caja.code("\n".join(lineas[-80:]))

    def prog(fr, msg):
        fr = min(1.0, max(0.0, float(fr)))
        barra.progress(fr, text=f"[{fr * 100:5.1f}% | {lm.fmt_duracion(time.perf_counter() - t0)}] {msg}")
    ctx = {"coberturas": lambda js, rid=None: correr_todas_coberturas(js, rid)}
    if len(acciones) == 1:
        out = {acciones[0]: acc.ejecutar_accion(acciones[0], cfg, juegos, prog, log, ctx)}
    else:
        out = acc.ejecutar_pipeline(cfg, juegos, tuple(acciones), prog, log, ctx)
    rr = out.get("reentrenar")
    if rr and rr["estado"] == "OK" and rr.get("run_id"):
        st.session_state["run_id"], st.session_state["res"] = rr["run_id"], rr["res"]
    ac = out.get("actualizar_csvs")
    if ac and ac["estado"] == "OK" and ac.get("res"):
        st.session_state["estados"] = ac["res"]
        st.session_state["auto_eval"] = None
    barra.progress(1.0, text=f"Terminado en {lm.fmt_duracion(time.perf_counter() - t0)}")
    st.session_state["acc_log"] = lineas
    st.session_state["acc_out"] = {a: {k: v for k, v in x.items() if k != "res"} for a, x in out.items()}
    try:
        os.makedirs("registros", exist_ok=True)
        with open(os.path.join("registros", "ui_acciones.log"), "a", encoding="utf-8") as f:
            f.write("\n".join(lineas) + "\n")
    except OSError:
        pass
    return out


def _pedir_correr(acciones, juegos, titulo):
    st.session_state["_pedido"] = {"acciones": list(acciones), "juegos": list(juegos), "titulo": titulo}


secT, secCC, sec1, sec2, sec3, sec4, sec5, sec6, sec7, sec8, sec9 = st.tabs([
    TAB_TABLERO, TAB_CONTROL,
    "1. Configurar y Ejecutar", "2. Resultados y Volantes", "3. Predicciones y Pronóstico",
    "4. Forense 2.0", "5. Evaluación Predictiva", "6. Economía +EV y Wheeling", "📋 Resumen e Histórico", "🔬 Signal Discovery 3.0", "🕵️ Investigación Forense 4.0"])
with secT:
    st.header(TAB_TABLERO)
    st.caption("Una sola vista del ÚLTIMO estado real de cada juego y cada paso, venga de la consola (CLI) o de esta interfaz: "
               "sale del registro maestro `ejecuciones` en SQLite reconciliado con las tablas de capas y los archivos de "
               "`resultados/`, `modelos_entrenados/` y `monitor/`. *Evidencia de desviación respecto al mecanismo nulo bajo "
               "estas pruebas y periodos* nunca equivale a manipulación.")
    _panel = st.container()            # el progreso y el log de CUALQUIER botón de esta pestaña aparecen aquí, arriba

    def _lanzar(acciones, juegos, titulo):
        with _panel:
            _correr_en_panel(acciones, juegos, titulo)
        st.session_state["_refrescar_tablero"] = True

    # ---- A. Panel de acciones completas --------------------------------------------------------------
    st.subheader("⚡ Panel de Acciones Completas (Ejecutar Todo desde el Navegador)")
    _jsel_acc = st.multiselect("Juegos sobre los que actuar", list(gs.GAMES), default=list(juegos_sel or gs.GAMES), key="acc_juegos")
    st.checkbox("Entiendo que reentrenar y el pipeline completo pueden tardar mucho (horas con todos los modelos)", key="acc_ok")
    _ok_acc = bool(st.session_state.get("acc_ok"))
    _jacc = list(_jsel_acc or [])
    if st.button("⚡ Ejecutar Pipeline Completo (Actualizar CSVs + Reentrenar + Capas 1–5 + Signal Discovery 3.0)", type="primary",
                 disabled=not (_ok_acc and _jacc), key="acc_pipeline"):
        _lanzar(acc.PIPELINE, _jacc, "Pipeline completo")
    st.caption("Equivale a `--actualizar` + `--reentrenar` (Capas 1–4) + `--signal_discovery` + `--forense_4_0` + coberturas de todos "
               "los juegos + `--evaluar`. Un paso que falla no detiene a los demás: queda en rojo en el log.")
    _ca = st.columns(5)
    for _col, (_a, _etq) in zip(_ca, acc.ACCIONES):
        _necesita_ok = _a in ("reentrenar", "forense_sd")
        if _col.button(_etq, key=f"acc_{_a}", width="stretch", disabled=(not _jacc) or (_necesita_ok and not _ok_acc)):
            _lanzar([_a], _jacc, _etq)
    if st.session_state.get("acc_log"):
        with st.expander("Último log de ejecución desde el navegador", expanded=False):
            st.code("\n".join(st.session_state["acc_log"][-200:]))
            st.write(st.session_state.get("acc_out"))
    st.divider()

    if ULT is None:
        st.error("No se pudo leer el registro maestro (ver traceback arriba).")
    else:
        _juegos_t = list(gs.GAMES)
        # ---- B. Tabla general por juego -----------------------------------------------------------------
        st.subheader("1. Tabla general por juego (7 juegos)")
        _filas_g = acc.filas_tablero_general(ULT, _juegos_t)
        st.dataframe(pd.DataFrame(_filas_g), width="stretch", hide_index=True)
        st.caption("«Concurso objetivo (N+1)» es el siguiente sorteo real tras el último concurso del CSV. «Nulo/Uniforme» = la Honesty "
                   "Gate está CERRADA: ningún modelo superó al azar tras corregir multiplicidad. «Datos nuevos sin reentrenar» = el CSV "
                   "tiene sorteos posteriores al corte con el que se entrenó.")
        st.markdown("**Acciones por juego**")
        for _f in _filas_g:
            _j = _f["Juego"]
            _fal = ULT["juegos"][_j].get("faltantes", [])
            c_a, c_b, c_c = st.columns([2, 2, 3])
            c_a.write(f"**{_j}** · N+1 = {_f['Concurso objetivo (N+1)']}")
            c_b.button("🔍 Ver detalle en su pestaña", key=f"tm_ver_{_j}", on_click=_ir_a, args=("capa_4_prediccion", _j, _f["Mejor modelo"]))
            _acc_f = acc.acciones_para_faltantes(_fal)
            if _acc_f:
                if c_c.button(f"▶️ Correr lo que falta ({', '.join(dict(acc.ACCIONES)[a].split(' ', 1)[1] for a in _acc_f)})"[:90],
                              key=f"tm_falta_{_j}", disabled=not _ok_acc):
                    _lanzar(_acc_f, [_j], f"Completar {_j}")
            else:
                c_c.caption("✅ Nada pendiente")

        # ---- C. Detalle por juego (modelos y pasos) -----------------------------------------------------
        st.subheader("2. Detalle de modelos y pasos por juego")
        _jd = st.selectbox("Juego", _juegos_t, key="tm_juego")
        _det = acc.filas_detalle_juego(ULT, _jd, DB, cfg["alpha"])
        _pasos_orden = []
        for _r in _det:
            if _r["_paso"] not in _pasos_orden:
                _pasos_orden.append(_r["_paso"])
        for _p in _pasos_orden:
            _bloque = [_r for _r in _det if _r["_paso"] == _p]
            _estado_b = _bloque[0]["Estado"]
            with st.expander(f"{acc.ETIQUETA_PASO[_p]} · {_estado_b} · {len(_bloque)} fila(s)", expanded=(_p == "capa_4_prediccion")):
                st.dataframe(pd.DataFrame([{k: v for k, v in _r.items() if k != "_paso"} for _r in _bloque]), width="stretch", hide_index=True)
                b1, b2 = st.columns(2)
                b1.button("🔍 Ver detalle en su pestaña", key=f"tm_det_{_jd}_{_p}", on_click=_ir_a, args=(_p, _jd, None))
                _ac = acc.accion_para_paso(_p)
                if _ac and b2.button("▶️ Correr / Re-ejecutar este paso", key=f"tm_run_{_jd}_{_p}", disabled=(_ac in ("reentrenar", "forense_sd") and not _ok_acc)):
                    _lanzar([_ac], [_jd], f"{acc.ETIQUETA_PASO[_p]} · {_jd}")
                elif not _ac:
                    b2.caption("Este paso no tiene acción propia (se completa con otro).")
        st.caption("Para reentrenar o correr forense/Signal Discovery marca primero la casilla de confirmación del panel de arriba.")

        # ---- D. Signal Discovery 3.0 e investigación forense -------------------------------------------
        st.subheader("3. Signal Discovery 3.0 e Investigación Forense (hipótesis por juego)")
        st.dataframe(pd.DataFrame(acc.filas_hipotesis(ULT, DB, _juegos_t)), width="stretch", hide_index=True)
        st.caption("DESCARTADA / sin candidatos = el módulo corrió y ningún candidato sobrevivió a la corrección BH/MaxT (el motor no "
                   "guarda las descartadas una por una). EXPLORATORIA = pasó el filtro pero aún no se replica en sorteos posteriores. "
                   "CONFIRMADA solo existe con replicación prospectiva.")
        d1, d2 = st.columns(2)
        d1.button("🔍 Ver Signal Discovery 3.0", key="tm_sd_ver", on_click=_ir_a, args=("signal_discovery", _jd, "Signal Discovery 3.0"))
        d2.button("🔍 Ver Investigación Forense 4.0", key="tm_f4_ver", on_click=_ir_a, args=("forense_4_0", _jd, "Forense 4.0"))
    if st.session_state.pop("_refrescar_tablero", None):
        st.info("Terminó la acción. Pulsa «🔄 Refrescar estado» arriba para recargar el encabezado y las tablas con lo recién registrado.")

_saltar_pestana()
with sec1:
    st.header("1. Configurar y Ejecutar")
    tab1, tab5 = st.tabs(["Configurar y ejecutar", "Historial de corridas y logs"])
with sec2:
    st.header("2. Resultados, Gráficas y Volantes")
    tab2, = st.tabs(["Resultados, gráficas y volantes"])
with sec3:
    st.header("3. Predicciones Posibles y Pronóstico Diario")
    tab3, tab_prod, tab4 = st.tabs(["Predicciones posibles", "Pronóstico diario (modelos guardados)", "Meta-Evaluador N→N+1"])
with sec4:
    st.header("4. Auditoría Forense 2.0 (Capas 1–3: Nulo, NIST/Dieharder, Régimen, VAE)")
    tab_f2, tab_prof, tab_vn = st.tabs(["Batería 2.0 (Capas 1-3)", "Auditoría profunda (VAE + PatchTST)",
                                        "Validación negativa y potencia"])
with sec5:
    st.header("5. Evaluación Predictiva (Capa 4: Conjuntos, SPA/WRC, Calibración)")
    tab_c4, tab_ext = st.tabs(["Conjuntos, SPA/WRC (Capa 4)", "Rachas, épocas y calibración"])
with sec6:
    st.header("6. Economía +EV, Ganadores y Wheeling (Capa 5)")
    tab_eco, tab_gan, tab_wh = st.tabs(["Economía +EV (Capa 5)", "Ganadores y coganadores", "Optimizador de cobertura (Wheeling)"])

# ----------------------------------------------------------------------------------------------
# Tab 1
# ----------------------------------------------------------------------------------------------
with tab1:
    st.subheader("Configuración efectiva")
    st.json({k: cfg[k] for k in ("forense", "outliers", "modelos", "alpha", "seed")})
    validos = [e["juego"] for e in estados if e["estado"] in ("AL DÍA", "DESACTUALIZADO")
               and e["juego"] in juegos_sel]
    st.write("Juegos con datos utilizables:", validos or "ninguno")
    st.caption("Recomendado para corridas largas: «Ejecutar en segundo plano» corre en un proceso aparte y NO se detiene "
               "si recargas, cierras o duermes la pestaña del navegador. «Ejecutar auditoría» depende de la pestaña abierta.")
    if st.button("Ejecutar en segundo plano (no depende del navegador)", disabled=not validos, key="bg_run"):
        try:
            info_bg = lm.lanzar_en_segundo_plano(cfg, validos, os.path.join(os.path.dirname(os.path.abspath(DB)), "corridas"))
            st.session_state["bg_info"] = info_bg
        except Exception as e:
            mostrar_error("lanzar_en_segundo_plano", e, DB)
    bg = st.session_state.get("bg_info")
    if bg:
        st.success(f"Corrida en segundo plano (PID {bg['pid']}). Log: {bg['log']}. Ya puedes cerrar el navegador; "
                   f"el avance está en el panel «Caja negra» y en ese log.")
        if st.button("Actualizar avance", key="bg_ref"):
            pass
        try:
            st.code(open(bg["log"], encoding="utf-8", errors="replace").read()[-3000:] or "(sin salida todavía)")
        except OSError:
            pass
    if st.button("Ejecutar auditoría", type="primary", disabled=not validos):
        t_inicio = time.perf_counter()
        barra = st.progress(0.0, text="[  0.0% | Tiempo transcurrido: 0.0 s] Iniciando...")

        def prog(fr, msg):
            fr = min(1.0, max(0.0, float(fr)))
            barra.progress(fr, text=f"[{fr * 100:5.1f}% | Tiempo transcurrido: "
                                    f"{lm.fmt_duracion(time.perf_counter() - t_inicio)}] {msg}")
        try:
            run_id, res = lm.correr_auditoria(cfg, validos, progreso=prog)
            seg = time.perf_counter() - t_inicio
            st.session_state["run_id"], st.session_state["res"] = run_id, res
            st.session_state["duracion_sec"] = seg
            RES, RUN_ACTIVO, ORIGEN_RES, FECHA_RES = resultados_activos()      # esta misma pasada ya muestra lo nuevo
            barra.progress(1.0, text=f"Completado en {lm.fmt_duracion(seg)}")
            st.success(f"Corrida {run_id} terminada en {lm.fmt_duracion(seg)} ({seg:.1f} s)")
            for j, r in res.items():
                for e in r["errores"]:
                    st.error(f"{j} / {e['paso']}: {e['error']}")
                    with st.expander(f"Traceback {j}/{e['paso']}"):
                        st.code(e["traceback"])
        except Exception as e:
            mostrar_error("correr_auditoria", e, DB)
    if st.session_state.get("duracion_sec") is not None and st.session_state.get("run_id"):
        st.caption(f"Última corrida: {st.session_state['run_id']} en "
                   f"{lm.fmt_duracion(st.session_state['duracion_sec'])}")
    if st.button("Validar pipeline (datos sintéticos)"):
        df = seguro("validar_pipeline", DB, lm.validar_pipeline, False)
        if df is not None:
            st.dataframe(df)
    with st.expander("Caja negra: recursos y causa de fin de las corridas"):
        carp = os.path.join(os.path.dirname(os.path.abspath(DB)), "monitor")
        runs = sorted(os.listdir(carp), reverse=True) if os.path.isdir(carp) else []
        if not runs:
            st.info("Aún no hay corridas registradas en la caja negra.")
        else:
            sel = st.selectbox("Corrida", runs, key="bb_run")
            d_run = os.path.join(carp, sel)
            try:
                est = json.load(open(os.path.join(d_run, "estado.json"), encoding="utf-8"))
            except Exception:
                est = {}
            if est.get("fin"):
                st.success(f"Fin registrado: {est['fin']['motivo']} · etapa: {est['fin']['etapa']} · "
                           f"{est['fin']['duracion_s']:.0f} s")
            elif bb._sigue_viva(d_run):
                st.info("La corrida sigue en ejecución (último latido reciente).")
            else:
                st.error("La corrida NO registró su fin (muerte súbita).")
                if st.button("Hacer autopsia", key="bb_aut"):
                    st.code(bb.autopsia_corrida(d_run) or "sin información")
            ruta_csv = os.path.join(d_run, "recursos.csv")
            if os.path.exists(ruta_csv):
                dfr = pd.read_csv(ruta_csv)
                cols = [c for c in ("cpu_pct", "ram_pct", "gpu_uso_pct", "vram_pct", "gpu_temp_c") if c in dfr and dfr[c].notna().any()]
                if cols:
                    st.line_chart(dfr.set_index("t_s")[cols])
                st.dataframe(dfr.tail(20), width="stretch")
            ruta_ev = os.path.join(d_run, "eventos.log")
            if os.path.exists(ruta_ev):
                st.code(open(ruta_ev, encoding="utf-8", errors="replace").read()[-4000:])

# ----------------------------------------------------------------------------------------------
# Tab 2
# ----------------------------------------------------------------------------------------------
with tab2:
    res = RES
    if ORIGEN_RES == "sesion":
        st.success(f"✅ Auditoría de la sesión actual (run_id: {RUN_ACTIVO})")
    elif ORIGEN_RES == "guardada":
        st.warning(f"⚠️ Esta auditoría no se ejecutó en la sesión actual; se muestran los resultados de la última auditoría "
                   f"almacenada (`run_id: {RUN_ACTIVO}`, fecha: `{FECHA_RES}`). Ejecuta una nueva auditoría en la primera "
                   f"pestaña para actualizar con los sorteos más recientes.")
        if st.button("Recargar última auditoría guardada", key="recargar_guardada"):
            _cargar_ultima_guardada(forzar=True)
            st.rerun()
    if not res:
        st.info("Ejecuta una auditoría en la primera pestaña (aún no hay ninguna guardada).")
    else:
        for j, r in res.items():
            st.header(j)
            st.write(r.get("veredicto", ""))
            sp = gs.spec(j)
            if r.get("draws") is not None and r["draws"].attrs.get("era_alerta"):
                st.warning(r["draws"].attrs["era_alerta"])
            if r.get("pronostico"):
                p = r["pronostico"]
                st.markdown(f"**Pronóstico N+1 (concurso {r.get('objetivo')}):** {p['origen']}")
                if p["boleto"]:
                    mostrar_boleto(j, p["boleto"])
            col_a, col_b = st.columns(2)
            if r.get("forense") is not None:
                col_a.subheader("Forense")
                col_a.dataframe(r["forense"][["detector", "pilar", "estadistico", "p_value", "q_BH", "nota"]])
            if r.get("outliers") is not None:
                col_b.subheader("Outliers (calibrados con sorteos justos)")
                col_b.dataframe(r["outliers"])
            if r.get("econometria"):
                st.subheader("Econometría / anti-selección")
                st.dataframe(r["econometria"]["resumen"])
                for clave, titulo in (("logit_condicional", "Logit condicional (covariables de popularidad)"),
                                      ("negbin", "Binomial negativa NB2 (ganadores por sorteo)"),
                                      ("cuantilica", "Regresión cuantílica"),
                                      ("vif", "VIF (colinealidad)"),
                                      ("residuos", "Diagnóstico de residuos")):
                    sub = r["econometria"].get(clave)
                    if sub is None:
                        continue
                    with st.expander(titulo):
                        if isinstance(sub, pd.DataFrame):
                            st.dataframe(sub)
                        else:
                            st.write(sub)
            if r.get("backtest") is not None:
                bt = r["backtest"]
                st.subheader(f"Backtest walk-forward — Honesty Gate: {bt['gate']}")
                st.dataframe(bt["detalle_gate"][["delta_ll", "delta_ll_h1", "delta_ll_h2", "p_unilateral", "p_bonf",
                                                  "señal"]])
                rs = bt.get("resumen_semillas")
                if rs is not None and len(rs):
                    st.subheader("Resumen por Familia de Modelos (Media ± Desv. Est. entre semillas)")
                    vista = rs.assign(**{"Δ log-loss (media ± sd)": [
                        f"{m:+.5f} ± {sd:.5f}" if sd == sd else f"{m:+.5f} (1 semilla)"
                        for m, sd in zip(rs["mean_delta_ll"], rs["std_delta_ll"])]})
                    st.dataframe(vista[["familia", "n_semillas", "Δ log-loss (media ± sd)", "best_seed", "worst_seed"]])
                    st.caption("La varianza entre semillas es ruido de entrenamiento: reportar solo la mejor semilla "
                               "sería sesgo de supervivencia; la Honesty Gate corrige por TODOS los ensayos.")
                    with st.expander("Métricas individuales por semilla (Modelo#sK)"):
                        st.dataframe(bt["eval"])
                if r.get("manifest"):
                    st.info(f"Modelos guardados en {r['manifest'].get('carpeta')}")
                if bt["no_disponibles"]:
                    st.warning("Modelos no disponibles: " + "; ".join(f"{k} ({v})" for k, v in
                                                                    bt["no_disponibles"].items()))
            for nombre, ruta in (r.get("graficas") or {}).items():
                if os.path.exists(ruta):
                    st.image(ruta, caption=nombre)

            # ---- EV / RTP en vivo (solo juegos subset: premio mayor parimutuel) -------------------------
            if sp.tipo == "subset":
                st.subheader("EV / RTP del premio mayor (en vivo)")
                ca, cb = st.columns(2)
                bolsa = ca.number_input("Bolsa actual MXN", 0.0, 5.0e9, 30_000_000.0, 1_000_000.0, key=f"bolsa_{j}")
                ventas = cb.number_input("Boletos vendidos estimados", 0, 200_000_000, 3_000_000, 100_000,
                                         key=f"ventas_{j}")
                ev = seguro(f"ev_subset:{j}", DB, gs.ev_subset, sp, float(bolsa), None, int(ventas))
                be = seguro(f"bolsa_equilibrio:{j}", DB, gs.bolsa_equilibrio, sp, None, int(ventas))
                if ev is not None:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("EV por boleto (MXN)", f"{ev['ev']:.2f}")
                    m2.metric("RTP", f"{ev['rtp'] * 100:.1f}%")
                    m3.metric("Factor de reparto E[1/(1+X)]", f"{ev['factor_compartir']:.3f}")
                    if be is not None:
                        m4.metric("Bolsa de equilibrio (MXN)", f"{be:,.0f}")
                st.caption("Solo el premio mayor; los premios menores no se incluyen. EV es un supuesto aritmético "
                           "con la bolsa y las ventas que escribes, no un pronóstico.")

            # ---- Volantes ------------------------------------------------------------------------------
            st.subheader("Volantes")
            obj = r.get("objetivo")
            if obj:
                tk = audit_db.leer_tabla("tickets", DB, j)
                tk = tk[tk["concurso_objetivo"] == obj]
                st.dataframe(tk)
                if j == "Gana-Gato" and len(tk):
                    with st.expander("Gana-Gato: cuadrantes de cada volante"):
                        for _, fila_tk in tk.tail(12).iterrows():
                            st.caption(f"{fila_tk['tipo']} · {fila_tk['ts']}")
                            mostrar_boleto(j, json.loads(fila_tk["ticket_json"]))
                cbtn1, cbtn2 = st.columns(2)
                if cbtn1.button(f"Generar boleto de control (CSPRNG) para {j}", key=f"ctl_{j}"):
                    rs = secrets.SystemRandom()
                    if sp.tipo == "subset":
                        b = sorted(rs.sample(range(sp.vmin, sp.vmin + sp.V), sp.n))
                    else:
                        b = [rs.randrange(sp.vmin, sp.vmin + sp.V) for _ in range(sp.n)]
                    seguro("log_ticket", DB, audit_db.log_ticket, RUN_ACTIVO or "manual", j, obj, b,
                           "control_csprng", DB)
                    mostrar_boleto(j, b)
                if cbtn2.button("Generar Volantes Anti-Popularidad (EV_OPTIMIZED)", key=f"evo_{j}"):
                    vol = seguro(f"ev_optimizado:{j}", DB, gs.generar_boletos_ev_optimizado, sp, 5, None)
                    if vol:
                        for v in vol:
                            seguro("log_ticket", DB, audit_db.log_ticket, RUN_ACTIVO or "manual", j,
                                   obj, list(v["boleto"]), "EV_OPTIMIZED", DB)
                        st.dataframe(pd.DataFrame([{"boleto": " ".join(map(str, v["boleto"])),
                                                    "pop_score": v["pop_score"],
                                                    "reduccion_dilucion_%": v["dilution_reduction_pct"]}
                                                   for v in vol]))
                        st.caption("Todos los boletos tienen la MISMA probabilidad de ganar. Solo reducen el reparto "
                                   "esperado del premio parimutuel si otros jugadores eligen números populares; los "
                                   "pesos de penalización son supuestos no calibrados y en Tris (momios fijos) no "
                                   "cambian el valor esperado.")
            st.divider()
        if st.button("Exportar Tablas LaTeX (tesis_output/)", key="tex_export"):
            rutas = seguro("exportar_tesis", DB, lm.exportar_tesis, cfg, res)
            if rutas:
                st.success(f"{len(rutas)} archivos .tex escritos")
                st.code("\n".join(rutas))

# ----------------------------------------------------------------------------------------------
# Tab 3: Predicciones Posibles
# ----------------------------------------------------------------------------------------------
def _tabla_marginal(sp, P):
    P = np.asarray(P, float)
    filas = []
    if sp.tipo == "subset":
        for k in range(sp.K):
            filas.append({"Número": sp.vmin + k, "Probabilidad Modelo (%)": 100 * P[k], "p0 (%)": 100 * sp.p0,
                          "Lift": P[k] / sp.p0})
    else:
        for pos in range(sp.n):
            for dg in range(sp.V):
                filas.append({"Posición-Dígito": f"P{pos + 1}-{sp.vmin + dg}",
                              "Probabilidad Modelo (%)": 100 * P[pos * sp.V + dg], "p0 (%)": 100 * sp.p0,
                              "Lift": P[pos * sp.V + dg] / sp.p0})
    return pd.DataFrame(filas).sort_values("Probabilidad Modelo (%)", ascending=False).reset_index(drop=True)


_ancho_rejilla = int(cfg.get("economia", {}).get("ancho_rejilla", eco_mod.ANCHO_REJILLA))
_pesos_json = os.path.join(cfg["data_dir"], "pesos_popularidad.json")
if os.path.exists(_pesos_json) and not st.session_state.get("_pesos_aplicados"):
    try:                                           # pesos calibrados con ganadores.py (si existen) alimentan el índice
        gan_mod.aplicar_pesos_popularidad(json.load(open(_pesos_json, encoding="utf-8")))
        st.session_state["_pesos_aplicados"] = True
    except Exception as e:
        mostrar_error("pesos_popularidad", e, DB)


def _nueva_combinacion(sp, P, anti, modo):
    """modo 'desempate': mejor combinación del modelo con empates por CSPRNG; 'muestreo': muestra nueva bajo el modelo."""
    if anti:
        r = eco_mod.generar_anticrowding(sp, P, ancho=_ancho_rejilla)
        return {"boleto": r["boleto"], "anti": True}
    if modo == "muestreo":
        return {"boleto": gs.muestrear_boleto(sp, P), "anti": False}
    return {"boleto": gs.boleto_desde_scores(sp, P, desempate="csprng"), "anti": False}


with tab3:
    j_pp = st.selectbox("Juego a inspeccionar", juegos_sel or list(gs.GAMES), key="pp_juego")
    if j_pp:
        sp_pp = gs.spec(j_pp)
        res_pp = (RES or {}).get(j_pp) or {}
        bt_pp = res_pp.get("backtest")
        P_dic, evdf, gate_pp, obj_pp, ses_pp, origen_pp = {}, None, None, None, None, ""
        if bt_pp is not None:
            P_dic = dict(bt_pp["P_next"])
            evdf = bt_pp["detalle_gate"]
            gate_pp = bt_pp["gate"]
            obj_pp = res_pp.get("objetivo")
            ses_pp = me.sesion_objetivo(res_pp["draws"], sp_pp) if res_pp.get("draws") is not None else None
            origen_pp = "corrida actual" if ORIGEN_RES == "sesion" else f"última auditoría guardada (run_id {RUN_ACTIVO})"
        else:
            guardadas = audit_db.predicciones_juego(j_pp, False, DB)
            if guardadas:
                ult = max(g["concurso_objetivo"] for g in guardadas)
                for g in guardadas:
                    if g["concurso_objetivo"] == ult:
                        P_dic[g["modelo"]] = np.array(json.loads(g["scores_json"]), float)
                        gate_pp, ses_pp = g["gate"], g["sesion"]
                obj_pp = ult
                origen_pp = "últimas predicciones almacenadas (SQLite)"
        if not P_dic:
            st.info(f"Aún no hay predicciones para {j_pp}. Ejecuta una auditoría en la primera pestaña.")
        else:
            b1, b2, b3 = st.columns(3)
            b1.metric("Concurso Objetivo (N+1)", str(obj_pp))
            b2.metric("Sesión Objetivo", str(ses_pp))
            b3.metric("Honesty Gate", "ABIERTA" if gate_pp == "ABIERTA" else "CERRADA")
            st.caption(f"Fuente: {origen_pp}.")
            if gate_pp != "ABIERTA":
                st.warning("Honesty Gate CERRADA: ningún modelo superó al azar tras corregir por ensayos múltiples. "
                           "Las combinaciones por modelo son EXPLORATORIAS; la recomendación oficial es 100% "
                           "Uniforme (cualquier combinación tiene la misma probabilidad de ganar).")
            else:
                st.success("Honesty Gate ABIERTA: al menos un modelo mostró señal robusta (ver métricas). "
                           "Confirma con el Meta-Evaluador N→N+1 antes de confiar en ella.")
            etiquetas_m = sorted(P_dic, key=lambda x: (mf.base_nombre(x) != "Uniforme", x == "Ensamble_LBFGS", x))
            sub_tabs = st.tabs(etiquetas_m)
            for tb, et in zip(sub_tabs, etiquetas_m):
                with tb:
                    P = np.asarray(P_dic[et], float)
                    clave_bol = f"pp_bol_{j_pp}_{et}_{obj_pp}"
                    anti = st.checkbox("Aplicar filtro Anti-Crowding (evitar combinaciones populares)", key=f"anti_{j_pp}_{et}")
                    actual = st.session_state.get(clave_bol)
                    if actual is None or actual["anti"] != bool(anti):
                        actual = _nueva_combinacion(sp_pp, P, bool(anti), "desempate")
                        st.session_state[clave_bol] = actual
                    if st.button("🎲 Generar nueva combinación", key=f"nuevo_{j_pp}_{et}"):
                        actual = _nueva_combinacion(sp_pp, P, bool(anti), "muestreo")
                        st.session_state[clave_bol] = actual
                    bol = actual["boleto"]
                    st.markdown(f"**Combinación sugerida ({et}):**")
                    mostrar_boleto(j_pp, bol)
                    ac = eco_mod.indice_anticrowding(sp_pp, bol, _ancho_rejilla)
                    mi1, mi2 = st.columns(2)
                    mi1.metric("Índice Anti-Crowding (100 = nada popular)", f"{ac['indice']:.1f}")
                    mi2.metric("Puntaje de popularidad", f"{ac['pop_score']:.2f}")
                    if ac["motivos"]:
                        st.caption("Patrones populares: " + "; ".join(ac["motivos"]))
                    st.caption("Si varios números tienen la misma probabilidad (p. ej. Uniforme) el empate se rompe con "
                               "CSPRNG, nunca por orden de índice. El filtro solo reduce el reparto esperado del premio "
                               "mayor si otros eligen patrones populares; no cambia la probabilidad de ganar.")
                    if sp_pp.tipo == "posicional":
                        st.write(pd.DataFrame({
                            "Posición": [f"P{i + 1}" for i in range(sp_pp.n)], "Dígito": bol,
                            "Prob. (%)": [100 * P[i * sp_pp.V + (bol[i] - sp_pp.vmin)] for i in range(sp_pp.n)],
                            "p0 (%)": [100 * sp_pp.p0] * sp_pp.n}))
                    if evdf is not None and et in evdf.index:
                        m = evdf.loc[et]
                        cols_m = [c for c in ("delta_ll", "delta_ll_h1", "delta_ll_h2", "brier", "p_unilateral",
                                              "p_bonf", "señal") if c in evdf.columns]
                        st.markdown("**Métricas fuera de muestra (backtest):**")
                        st.dataframe(pd.DataFrame([m[cols_m]]))
                    elif evdf is not None and mf.base_nombre(et) == "Uniforme":
                        st.caption("Uniforme es la referencia: Δ log-loss = 0 por construcción.")
                    elif evdf is None:
                        st.caption("Métricas disponibles al ejecutar una auditoría en esta sesión.")
                    base_m = mf.base_nombre(et)
                    if base_m in mf.IMPORTANCIAS_SOPORTADAS and res_pp.get("draws") is not None:
                        with st.expander("Importancia de variables / pesos del modelo"):
                            sem = int(et.split("#s")[1]) if "#s" in et else 0
                            if st.button("Calcular importancias", key=f"imp_{j_pp}_{et}"):
                                mod_f = seguro(f"importancias:{et}", DB, mf.ajustar_final, res_pp["draws"], sp_pp,
                                               base_m, sem, int(cfg["modelos"]["ventana"]))
                                if mod_f is not None:
                                    imp = seguro(f"importancias:{et}", DB, mf.extraer_importancias, mod_f[0], sp_pp, 15)
                                    if imp is not None:
                                        st.session_state[f"imp_res_{j_pp}_{et}"] = (imp, imp.attrs.get("por_grupo"))
                            hecho = st.session_state.get(f"imp_res_{j_pp}_{et}")
                            if hecho is not None:
                                st.markdown("**Rasgos con mayor peso para el Concurso N+1:**")
                                st.dataframe(hecho[0])
                                st.markdown("**Por grupo (frecuencias recientes, atraso, sesión intradía, ...):**")
                                st.dataframe(hecho[1])
                            st.caption("Importancia ≠ capacidad predictiva: con la Honesty Gate CERRADA estos pesos "
                                       "describen qué rasgo usó el modelo para ajustar ruido, no una señal.")
                    elif base_m in mf.IMPORTANCIAS_SOPORTADAS:
                        with st.expander("Importancia de variables / pesos del modelo"):
                            st.caption("Ejecuta una auditoría en esta sesión para poder ajustar el modelo y "
                                       "extraer sus pesos.")
                    tabla = _tabla_marginal(sp_pp, P)
                    st.dataframe(tabla)
                    clave = "Número" if sp_pp.tipo == "subset" else "Posición-Dígito"
                    st.bar_chart(tabla.set_index(clave)["Probabilidad Modelo (%)"])

# ----------------------------------------------------------------------------------------------
# Tab 4: Meta-evaluador
# ----------------------------------------------------------------------------------------------
with tab4:
    j3 = st.selectbox("Juego", juegos_sel or list(gs.GAMES), key="meta_juego")
    ruta3 = os.path.join(cfg["data_dir"], gs.spec(j3).archivo) if j3 else None
    if j3 and not os.path.exists(ruta3):
        st.info(f"No hay datos de {j3} ({ruta3}). Usa 'Forzar Actualización de CSVs' o copia el CSV a {cfg['data_dir']}/.")
        d3 = None
    else:
        d3 = seguro("cargar_meta", DB, gs.cargar_sorteos, j3, cfg["data_dir"]) if j3 else None
    pend = audit_db.pendientes(j3, DB) if j3 else []
    st.write(f"Predicciones pendientes: **{len(pend)}**")
    if pend:
        st.dataframe(pd.DataFrame(pend)[["id", "modelo", "concurso_objetivo", "sesion", "gate", "ts"]])
    if st.button("Evaluar pendientes ahora", disabled=d3 is None):
        ev = seguro("evaluar_pendientes", DB, me.evaluar_pendientes, d3, j3, DB)
        if ev is not None:
            st.success(f"{len(ev)} predicciones evaluadas")
            st.dataframe(ev)
    st.subheader("Replay histórico (retrospectivo, NO pre-registrado)")
    k_replay = st.number_input("Últimos K sorteos reales", 10, 100, 30, 5, key="k_replay")
    if st.button("Simular Meta-Evaluador en últimos K sorteos reales", disabled=d3 is None):
        barra_r = st.progress(0.0, text="Replay...")
        rp = seguro("replay_historico", DB, me.simular_bucle_historico, d3, j3, None, int(k_replay),
                    int(cfg["modelos"]["ventana"]), DB, 5.0, 0.05, float(cfg["alpha"]), True, None,
                    lambda f, m: barra_r.progress(min(1.0, float(f)), text=m))
        if rp is not None:
            st.session_state["replay"] = {"juego": j3, **rp}
    rp = st.session_state.get("replay")
    if rp and rp.get("juego") == j3:
        st.caption(f"Replay {rp['run_id']}: para cada sorteo t el modelo se entrenó SOLO con sorteos anteriores. "
                   "Se guarda en la tabla aparte replay_evaluations; las predicciones en vivo N→N+1 no se tocan. "
                   "Es evidencia retrospectiva: no sustituye al pre-registro.")
        st.dataframe(rp["resumen"])
        st.markdown("**E-value (martingala de Ville) por sorteo**")
        st.line_chart(rp["e_values"])
        st.markdown("**Pesos Hedge por sorteo**")
        st.line_chart(rp["hedge"])
        with st.expander("Detalle del replay (sorteo por sorteo)"):
            st.dataframe(rp["detalle"])
    if d3 is not None:
        rep = seguro("reporte_meta", DB, me.reporte_meta, d3, j3, DB, cfg["alpha"])
        if rep is not None and len(rep):
            st.subheader("Reporte por modelo (e-values, Hedge, log-loss vs uniforme)")
            st.dataframe(rep)
            ev = audit_db.leer_tabla("evaluations", DB, j3)
            if len(ev):
                piv = ev.pivot_table(index="concurso_objetivo", columns="modelo", values="e_value")
                st.line_chart(piv)
                st.caption("Trayectoria del e-value: bajo H0 (sorteo justo) supera 20 con prob. ≤ 5% (Ville).")
                piv2 = ev.pivot_table(index="concurso_objetivo", columns="modelo", values="hedge_w")
                st.line_chart(piv2)
            st.subheader("Detalle sorteo por sorteo")
            det = seguro("detalle_evaluaciones", DB, me.detalle_evaluaciones, d3, j3, DB, 200)
            if det is not None and len(det):
                opciones = ["(todos los modelos)"] + sorted(det["modelo"].unique())
                filtro = st.selectbox("Filtrar por modelo", opciones, key="det_modelo")
                if filtro != opciones[0]:
                    det = det[det["modelo"] == filtro]
                st.dataframe(det)
        else:
            st.info("Aún no hay predicciones evaluadas. Ejecuta una auditoría y, cuando salga el siguiente sorteo, "
                    "actualiza los CSV y pulsa 'Evaluar pendientes ahora'.")


# ----------------------------------------------------------------------------------------------
# Tab 6: Auditoría profunda (VAE + PatchTST) y Monte Carlo masivo
# ----------------------------------------------------------------------------------------------
def _linea_plotly(x, series, titulo, ytitulo, umbral=None, marcas=None):
    """Gráfica interactiva (Plotly) con umbral y anomalías marcadas; sin plotly cae a st.line_chart."""
    if go is None:
        st.line_chart(pd.DataFrame({k: np.asarray(v) for k, v in series.items()}, index=list(x)))
        return
    fig = go.Figure()
    for nom, y in series.items():
        fig.add_trace(go.Scatter(x=list(x), y=list(y), mode="lines+markers", name=nom))
    if umbral is not None:
        fig.add_hline(y=umbral, line_dash="dash", annotation_text="umbral Bonferroni")
    if marcas is not None and len(marcas[0]):
        fig.add_trace(go.Scatter(x=list(marcas[0]), y=list(marcas[1]), mode="markers", name="anomalía (q_BH<α)",
                                 marker=dict(size=12, symbol="x", color="red")))
    fig.update_layout(title=titulo, xaxis_title="concurso (fin de ventana)", yaxis_title=ytitulo,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


with tab_prof:
    st.subheader("Auditoría profunda de anomalías (VAE + PatchTST) y Monte Carlo masivo")
    st.caption("El detector se entrena SOLO con sorteos sintéticos CSPRNG (hipótesis nula): el historial real nunca "
               "se usa para ajustar. Umbrales calibrados por placebo + FDR (BH) y potencia (MDE) frente al chi-cuadrado. "
               "Sin PyTorch usa un detector estadístico de respaldo con el mismo pipeline.")
    jp = st.selectbox("Juego", [j for j in gs.GAMES if os.path.exists(os.path.join(cfg["data_dir"],
                                                                                  gs.spec(j).archivo))] or list(gs.GAMES),
                      key="prof_juego")
    pp0 = cfg["gpu_y_avanzado"].get("auditoria_profunda", {}) if isinstance(cfg.get("gpu_y_avanzado"), dict) else {}
    with st.expander("Parámetros del detector"):
        cA, cB, cC = st.columns(3)
        v_win = cA.number_input("Ventana (sorteos)", 16, 256, int(pp0.get("ventana", 64)), 8, key="prof_win")
        v_epo = cB.number_input("Épocas", 1, 200, int(pp0.get("epocas", 12)), 1, key="prof_epo")
        v_sint = cC.number_input("Sorteos sintéticos de entrenamiento (millones)", 1, 200,
                                 max(1, int(pp0.get("n_sorteos_sinteticos", 20_000_000) // 1_000_000)), 1,
                                 key="prof_sint")
        v_cal = cA.number_input("Ventanas de calibración", 500, 50000, int(pp0.get("n_calibracion", 5000)), 500,
                                key="prof_cal")
        v_pla = cB.number_input("Historiales placebo", 5, 200, int(pp0.get("n_placebo", 20)), 5, key="prof_pla")
        v_pot = cC.number_input("Ventanas por δ (potencia)", 100, 5000, int(pp0.get("n_potencia", 400)), 100,
                                key="prof_pot")
        v_mc = cA.number_input("Sorteos Monte Carlo por pasada (millones)", 1, 50,
                               max(1, int(cfg["gpu_y_avanzado"].get("monte_carlo", {}).get("n_sorteos", 2_000_000)
                                          // 1_000_000)), 1, key="prof_mc")
    if st.button("Entrenar y auditar (VAE + PatchTST)", type="primary", key="btn_prof"):
        dp = seguro("cargar_profundo", DB, gs.cargar_sorteos, jp, cfg["data_dir"])
        if dp is not None:
            t0p = time.perf_counter()
            barra_p = st.progress(0.0, text="Entrenando detector nulo...")

            def prog_p(fr):
                barra_p.progress(min(1.0, max(0.0, float(fr))), text=f"{fr * 100:5.1f}% · "
                                 f"{lm.fmt_duracion(time.perf_counter() - t0p)}")
            params_p = {**pp0, "ventana": int(v_win), "epocas": int(v_epo), "n_sorteos_sinteticos": int(v_sint) * 1_000_000,
                        "n_calibracion": int(v_cal), "n_placebo": int(v_pla), "n_potencia": int(v_pot)}
            params_p.pop("activar", None)
            rid_p = audit_db.nuevo_run_id()
            audit_db.log_run(rid_p, jp, "auditoria_profunda", params_p, "", None, DB)
            rp = seguro("auditoria_profunda", DB, da.auditoria_profunda, dp, jp, params_p, GESTOR, cfg["alpha"],
                        int(cfg["seed"]), DB, rid_p, prog_p)
            rm = seguro("montecarlo_gpu", DB, gmc.analisis_mc, dp, jp, GESTOR, int(v_mc) * 1_000_000, 200, 200_000,
                        int(cfg["seed"]), cfg["alpha"])
            if rp is not None:
                st.session_state.setdefault("profundo", {})[jp] = {"audit": rp, "mc": rm, "run_id": rid_p}
                barra_p.progress(1.0, text=f"Completado en {lm.fmt_duracion(time.perf_counter() - t0p)}")
    pr = st.session_state.get("profundo", {}).get(jp)
    if pr:
        rp, rm = pr["audit"], pr["mc"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Modelo / backend", rp["modelo"], rp["backend"])
        m2.metric("Ventanas anómalas (q_BH<α)", f"{rp['n_anomalias']} / {rp['m_ventanas']}")
        pl = rp["placebo"]
        m3.metric("Falsos positivos (placebo)", f"{pl['historiales_con_rechazo']}/{pl['n_placebo']}",
                  f"IC95% [{pl['ic95_lo']:.2f}, {pl['ic95_hi']:.2f}]")
        m4.metric("MDE detector / χ²", f"{rp['mde']['mde_detector']:.2f} / {rp['mde']['mde_chi2']:.2f}",
                  "δ: sesgo relativo de una esfera en toda la ventana")
        v = rp["ventanas"]
        an = v[v["anomalia"]]
        _linea_plotly(v["concurso_fin"], {"-ELBO / score": v["score"]}, "Error de reconstrucción + β·KL por ventana",
                      "score", rp["umbral_bonferroni"], (an["concurso_fin"], an["score"]))
        _linea_plotly(v["concurso_fin"], {"deriva latente (Mahalanobis²)": v["deriva"]},
                      "Deriva latente respecto al centroide nulo", "Mahalanobis²")
        h = rp["historial_entrenamiento"]
        if h.get("val") and not all(np.isnan(h["val"])):
            st.caption(f"Entrenamiento: {h['parada']} · {h.get('sorteos_sinteticos_vistos', 0):,} sorteos sintéticos vistos")
            st.line_chart(pd.DataFrame({"train": h["train"], "val_nula": h["val"]}, index=h["epoca"]))
        st.markdown("**Curva de potencia (detector vs chi-cuadrado clásico)**")
        st.dataframe(rp["potencia"])
        st.caption("Un detector neuronal no supera a la prueba óptima; se reporta junto al χ² para dimensionar lo que "
                   "realmente puede detectar. 'nan' en el MDE = no alcanzó 80% de potencia en la rejilla de δ.")
        st.dataframe(v)
        st.download_button("Descargar ventanas (CSV)", df_a_csv_bytes(v), file_name=f"{jp}_auditoria_profunda.csv",
                           mime="text/csv", key="dl_prof")
        st.caption(rp["nota"])
        if rm is not None:
            st.markdown("**Monte Carlo masivo: p-valores empíricos exactos + posterior Dirichlet-Multinomial jerárquico**")
            st.caption(f"{rm['sorteos_simulados']:,} sorteos simulados en {rm['tiempo_s']} s ({rm['backend']}); "
                       f"contracción posterior hacia el uniforme = {rm['resumen_posterior']['contraccion_hacia_uniforme']:.4f}")
            st.dataframe(rm["pvalores"])
            po = rm["posterior"]
            if go is not None:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=po["valor"], y=po["post_media"], mode="markers", name="media posterior",
                                         error_y=dict(type="data", symmetric=False,
                                                      array=(po["ic_hi"] - po["post_media"]).to_numpy(),
                                                      arrayminus=(po["post_media"] - po["ic_lo"]).to_numpy())))
                fig.add_hline(y=float(po["p_nulo"].iloc[0]), line_dash="dash", annotation_text="nulo (uniforme)")
                fig.update_layout(title="Probabilidad por esfera: media posterior e IC95%", xaxis_title="valor",
                                  yaxis_title="P(aparecer)", margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, width="stretch")
            else:
                st.line_chart(po.set_index("valor")[["post_media", "ic_lo", "ic_hi"]])
            st.caption("Con 56 esferas se espera ~5% de intervalos que excluyen el nulo por azar: no es evidencia de "
                       "sesgo sin corrección por multiplicidad (usa los p-valores MC de arriba).")

# ----------------------------------------------------------------------------------------------
# Tab 7: Optimizador de cobertura (wheeling)
# ----------------------------------------------------------------------------------------------
with tab_wh:
    st.subheader("Optimizador de cobertura (wheeling) por recocido simulado en GPU")
    st.warning("Con sorteos justos TODO boleto tiene la misma probabilidad de cada premio y el valor esperado del "
               "conjunto no cambia: el wheeling solo reparte la cobertura entre niveles (3, 4, 5 aciertos) con menos "
               "solapamiento, y la penalización de popularidad solo reduce el reparto esperado de un premio compartido.")
    st.markdown("#### Todos los juegos a la vez")
    st.caption("Subconjunto (Melate, Revancha, Revanchita, Melate-Retro, Chispazo): wheeling por recocido simulado. "
               "Posicionales (Tris, Gana-Gato): no existe wheeling; se generan boletos distintos por muestreo CSPRNG con "
               "filtro Anti-Crowding. Con la Honesty Gate CERRADA se usa distribución uniforme.")
    if st.button("🚀 Correr todas las coberturas para todos los juegos", type="primary", key="btn_cob_todas"):
        correr_todas_coberturas()
    mostrar_resultado_coberturas()
    st.divider()
    sub_juegos = [j for j in gs.GAMES if gs.spec(j).tipo == "subset"]
    jw = st.selectbox("Juego", sub_juegos, key="wh_juego")
    spw = gs.spec(jw)
    ww = cfg_base["gpu_y_avanzado"].get("wheeling", {})
    w1, w2, w3 = st.columns(3)
    kw = w1.number_input("K candidatos", spw.n, spw.V, min(spw.V, max(spw.n, int(ww.get("k_candidatos", 20)))), 1,
                         key="wh_k")
    bw = w2.number_input("Presupuesto B (boletos)", 1, 200, int(ww.get("boletos", 10)), 1, key="wh_b")
    lam = w3.slider("Penalización de popularidad λ", 0.0, 5.0, float(ww.get("lam_popularidad", 0.5)), 0.1, key="wh_lam")
    w4, w5, w6 = st.columns(3)
    mw = w4.number_input("Escenarios en VRAM (M)", 10_000, 5_000_000, int(ww.get("escenarios", 200000)), 10_000,
                         key="wh_m")
    itw = w5.number_input("Iteraciones", 100, 50_000, int(ww.get("iteraciones", 3000)), 100, key="wh_it")
    chw = w6.number_input("Cadenas paralelas", 1, 256, int(ww.get("cadenas", 32)), 1, key="wh_ch")
    fuente = st.radio("Ponderación de los números", ["Uniforme (hipótesis nula)", "Posterior Monte Carlo (pestaña anterior)"],
                      key="wh_fuente", horizontal=True)
    pesos_w = None
    if fuente.startswith("Posterior"):
        prm = st.session_state.get("profundo", {}).get(jw)
        if prm and prm.get("mc") is not None:
            pesos_w = prm["mc"]["posterior"]["post_media"].to_numpy()
        else:
            st.info("Aún no hay posterior para este juego: ejecuta la pestaña 'Auditoría Profunda'. Se usa uniforme.")
    if st.button("Optimizar cobertura", type="primary", key="btn_wh"):
        t0w = time.perf_counter()
        barra_w = st.progress(0.0, text="Recociendo...")
        rw = seguro("wheeling", DB, wh.optimizar_cobertura, jw, int(bw), int(kw), None, pesos_w, GESTOR, int(mw),
                    int(ww.get("escenarios_validacion", 400000)), int(itw), int(chw),
                    {int(k): float(v) for k, v in ww.get("pesos_nivel", {}).items()} or None, float(lam),
                    float(ww.get("T0", 0.002)), float(ww.get("T1", 0.00002)), 20, int(cfg["seed"]),
                    lambda fr: barra_w.progress(min(1.0, float(fr)), text=f"{fr * 100:5.1f}% · "
                                                f"{lm.fmt_duracion(time.perf_counter() - t0w)}"))
        if rw is not None:
            st.session_state.setdefault("wheeling", {})[jw] = rw
            try:                                   # cada cobertura queda en la Capa 5 del run_id activo
                _ia = [eco_mod.indice_anticrowding(spw, b)["indice"] for b in rw["boletos"]]
                _rid = RUN_ACTIVO or audit_db.ultimo_run_id(DB) or ("manual-" + audit_db.nuevo_run_id())
                wh.persistir_cobertura(_rid, {"juego": jw, "boletos": rw["boletos"], "metodo": "wheeling manual",
                                              "info": rw["info"], "gate": "N/A", "wheeling": rw,
                                              "tabla": pd.DataFrame({"indice_anticrowding": _ia,
                                                                     "ev": [float("nan")] * len(_ia)})}, DB,
                                       None, int(bw))
            except Exception as e_p:
                mostrar_error("persistir_cobertura", e_p, DB)
            barra_w.progress(1.0, text=f"Completado en {lm.fmt_duracion(time.perf_counter() - t0w)}")
    rw = st.session_state.get("wheeling", {}).get(jw)
    if rw:
        inf = rw["info"]
        st.caption(f"{inf['backend']} · {inf['precision']} · {inf['cadenas']} cadenas × {inf['iteraciones']} iter · "
                   f"M={inf['M']:,} (validación en {inf['M_valid']:,} escenarios frescos) · {inf['tiempo_s']} s")
        st.markdown("**Boletos generados**")
        st.dataframe(rw["tabla"])
        st.download_button("Descargar boletos (CSV)", df_a_csv_bytes(rw["tabla"]), file_name=f"{jw}_wheeling.csv",
                           mime="text/csv", key="dl_wheeling")
        st.markdown("**Cobertura validada: optimizado vs. conjuntos aleatorios de referencia**")
        st.dataframe(rw["cobertura"])
        st.caption("P_optimizado se mide en escenarios NUEVOS (sin sesgo de optimización) con su error estándar. "
                   "Para ≥5-6 aciertos la simulación casi no tiene eventos: usa la columna exacta de un boleto y la "
                   "cota de unión.")
        if len(rw["historial"]):
            st.line_chart(rw["historial"].set_index("iter")[["J_mejor"]])

# ----------------------------------------------------------------------------------------------
# Tab 5 (historial y logs; se muestra al final)
# ----------------------------------------------------------------------------------------------
# Tab 8: Ganadores y coganadores (prueba de anti-selección con datos reales)
# ----------------------------------------------------------------------------------------------
with tab_gan:
    st.subheader("Ganadores y coganadores: prueba de anti-selección con datos reales")
    st.info("Con sorteos justos, el número esperado de ganadores de cada categoría es (boletos vendidos × p de la "
            "categoría) sin importar qué números jueguen las personas. Un operador que evitara combinaciones "
            "populares produciría MENOS ganadores de lo esperado en las categorías altas. Los boletos vendidos se "
            "estiman con las categorías bajas del mismo sorteo (cota conservadora).")
    g1, g2 = st.columns(2)
    if g1.button("Actualizar archivos de ganadores", key="gan_upd"):
        inf = seguro("actualizar_ganadores", DB, gan_mod.actualizar_ganadores, cfg["data_dir"], db=DB)
        if inf is not None:
            st.session_state["gan_inf"] = {k: v for k, v in inf.items() if k != "canonico"}
    if g2.button("Probar hipótesis de anti-selección", type="primary", key="gan_run"):
        st.session_state["gan_res"] = seguro("analizar_coganadores", DB, gan_mod.analizar_coganadores, cfg["data_dir"],
                                             None, cfg["alpha"], DB)
    inf = st.session_state.get("gan_inf")
    if inf:
        st.write(f"Estado: **{inf['estado']}** · {inf['filas']} filas · fuentes: {', '.join(inf['fuentes']) or 'ninguna'}")
        st.json(inf["calidad"])
        st.markdown("**Sorteos de resultados sin datos de ganadores** (lo que falta por cargar):")
        st.dataframe(inf["faltantes"], width="stretch")
        st.dataframe(inf["validacion"], width="stretch")
    res = st.session_state.get("gan_res")
    if res:
        st.success(res["veredicto"])
        st.markdown("**Prueba A: ganadores observados / esperados por categoría**")
        st.dataframe(res["razon"], width="stretch")
        st.markdown("**Prueba B: calibración de popularidad (Poisson con offset, errores robustos por sorteo)**")
        for j, r in res["regresion"].items():
            if r is not None:
                st.markdown(f"*{j}*")
                st.dataframe(r["tabla"], width="stretch")
        st.markdown("**Prueba D: ¿los sorteos son menos populares que el azar?**")
        st.dataframe(res["popularidad"], width="stretch")
        st.markdown("**Verificación del mapeo de categorías** (las ventas implícitas deben coincidir entre categorías)")
        st.dataframe(res["mapeo"], width="stretch")
        if res["cambios_pesos"]:
            st.write("Pesos de popularidad calibrados:", res["pesos_calibrados"])
            if st.button("Aplicar pesos calibrados (EV_OPTIMIZED y wheeling)", key="gan_apply"):
                gan_mod.aplicar_pesos_popularidad(res["pesos_calibrados"])
                gan_mod.guardar_pesos(res["pesos_calibrados"], os.path.join(cfg["data_dir"], "pesos_popularidad.json"))
                st.success("Aplicados en esta sesión y guardados en Data/pesos_popularidad.json")
        st.download_button("Descargar razones (CSV)", df_a_csv_bytes(res["razon"]), "ganadores_razon.csv", "text/csv")

# ----------------------------------------------------------------------------------------------
# Tab 9: Rachas, épocas y calibración
# ----------------------------------------------------------------------------------------------
with tab_ext:
    st.subheader("Rachas de Wald-Wolfowitz, cortes por época y calibración")
    st.caption("Rachas: ¿hay dependencia serial en alguna esfera? Épocas: ¿cambió el rango o las frecuencias a lo largo "
               "del tiempo (cambio de reglas)? Calibración/lift/IC: ¿el mejor modelo realmente supera al azar?")
    je = st.selectbox("Juego", list(gs.GAMES), key="ext_juego")
    be = st.number_input("B (simulaciones Monte Carlo del barrido de cortes)", 50, 2000, int(cfg["pruebas_extra"]["B_cortes"]), 50, key="ext_B")
    if st.button("Calcular rachas y épocas", key="ext_run"):
        de = seguro("cargar_extra", DB, gs.cargar_sorteos, je, cfg["data_dir"])
        if de is not None:
            st.session_state["ext_res"] = (je, seguro("pruebas_extra", DB, px.pruebas_extra, de, je, int(be), cfg["seed"], cfg["alpha"]))
    pr = (RES or {}).get(je, {}).get("extra") if RES else None
    ex = st.session_state.get("ext_res")
    ex = ex[1] if ex and ex[0] == je else pr
    if ex:
        st.success(px.resumen_texto(ex, cfg["alpha"]))
        st.markdown("**Rachas de Wald-Wolfowitz** (una fila por esfera/posición y una para la suma)")
        st.dataframe(ex["rachas"], width="stretch")
        st.markdown("**Cortes de frecuencia por época** (se corrige por probar todos los cortes)")
        st.dataframe(ex["epocas"]["cortes"], width="stretch")
        st.markdown("**Rango observado** (valores que entran tarde o se retiran = cambio de reglas)")
        st.dataframe(ex["epocas"]["rango"], width="stretch")
        d_ = ex.get("diagnostico")
        if d_:
            st.markdown(f"**Mejor modelo: {d_['modelo']}** · delta_ll {d_['delta_ll_medio']:.2e} · IC95 por bloques "
                        f"[{d_['ic95_lo']:.2e}, {d_['ic95_hi']:.2e}] · ECE {d_['ece']:.4f} · prob. de falso hallazgo sin "
                        f"corregir con {d_['n_ensayos']} ensayos: {100 * d_['prob_falso_hallazgo_sin_corregir']:.0f}%")
            st.dataframe(d_["confiabilidad"], width="stretch")
            st.dataframe(d_["lift"], width="stretch")

# ----------------------------------------------------------------------------------------------
# Pronóstico diario con modelos guardados: reentrena SOLO lo que ya cumplió su periodo
# ----------------------------------------------------------------------------------------------
def _dlg_forzar():
    st.warning("Todos los modelos seleccionados están al día: aún no cumplen el periodo para reentrenar. "
               "Reentrenarlos ahora gasta tiempo y no aporta información nueva. ¿Reentrenar de todos modos?")
    c1, c2 = st.columns(2)
    if c1.button("Sí, reentrenar todo", key="prod_si"):
        st.session_state["prod_accion"] = "forzar"
        st.session_state["prod_pregunta"] = False
        st.rerun()
    if c2.button("No, solo pronosticar con los guardados", key="prod_no"):
        st.session_state["prod_accion"] = "nunca"
        st.session_state["prod_pregunta"] = False
        st.rerun()


if hasattr(st, "dialog"):
    _dlg_forzar = st.dialog("¿Reentrenar de todos modos?")(_dlg_forzar)

with tab_prod:
    st.subheader("Pronóstico diario con modelos guardados")
    st.caption("Cada modelo se entrena una vez y se guarda. Al pedir «Entrenar / pronosticar» solo se reentrena el que ya "
               "cumplió su periodo (por defecto, el mismo número de sorteos con que se validó en el backtest); los demás "
               "se cargan y solo predicen el sorteo siguiente, que queda registrado para el Meta-Evaluador. "
               "La auditoría (backtest) es aparte y siempre reentrena por diseño.")
    juegos_prod = [j for j in juegos_sel if j in [e["juego"] for e in estados
                                                  if e["estado"] in ("AL DÍA", "DESACTUALIZADO")]]
    df_plan = seguro("plan_produccion", DB, prod.plan, cfg, juegos_prod) if juegos_prod else None
    if df_plan is None or not len(df_plan):
        st.info("Sin juegos con datos utilizables o sin modelos disponibles en la selección actual.")
    else:
        st.dataframe(df_plan, width="stretch")
        n_toca = int((df_plan["estado"] != "AL DÍA").sum())
        st.write(f"**{n_toca}** de {len(df_plan)} modelos tocan reentrenamiento; el resto se carga y predice.")
        if st.button("Entrenar / pronosticar", key="prod_go"):
            if n_toca == 0:
                st.session_state["prod_pregunta"] = True
            else:
                st.session_state["prod_accion"] = "auto"
        if hasattr(st, "dialog"):
            if st.session_state.pop("prod_pregunta", False):      # se abre una vez; cerrar con la X = no hacer nada
                _dlg_forzar()
        elif st.session_state.get("prod_pregunta"):               # Streamlit antiguo: aviso en la página
            _dlg_forzar()
        accion = st.session_state.pop("prod_accion", None)
        if accion:
            try:
                with st.spinner("Entrenando lo que toca y pronosticando…"):
                    res_prod = prod.ejecutar(cfg, juegos_prod, modo=accion)
                st.session_state["prod_resultado"] = res_prod
            except Exception as e:
                mostrar_error("produccion", e, DB)
        rp = st.session_state.get("prod_resultado")
        if rp is not None:
            st.success("Acciones: " + ", ".join(f"{k}: {v}" for k, v in rp["accion"].value_counts().items()))
            st.dataframe(rp.drop(columns=["objetivo"]), width="stretch")

# ----------------------------------------------------------------------------------------------
# 2.0-thesis: Capas 1-3, Capa 4, validación negativa y Capa 5
# ----------------------------------------------------------------------------------------------
_listos = [e["juego"] for e in estados if e["estado"] in ("AL DÍA", "DESACTUALIZADO")]
_listos = [j for j in juegos_sel if j in _listos]
with tab_f2:
    st.subheader("Batería forense 2.0 (NIST, Dieharder escalado, información, física, regímenes, anomalías)")
    st.caption("Todos los p-valores se calibran contra el nulo físico exacto y se corrigen con BH/BY sobre toda la batería. "
               "El resultado es evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos, "
               "no una afirmación de fraude. Tarda varios minutos por juego.")
    if not _listos:
        st.info("Sin juegos con datos utilizables en la selección actual.")
    else:
        j_f2 = st.selectbox("Juego", _listos, key="f2_juego")
        if st.button("Correr batería 2.0", key="f2_go"):
            try:
                import forense_tesis as ft
                with st.spinner("Corriendo la batería…"):
                    st.session_state["f2_res"] = ft.correr_forense_tesis(gs.cargar_sorteos(j_f2, cfg["data_dir"]), j_f2, cfg, db=DB)
            except Exception as e:
                mostrar_error("forense_tesis", e, DB)
        r_f2 = st.session_state.get("f2_res")
        if r_f2:
            st.write(f"**{r_f2['juego']}**: {r_f2['texto']}")
            st.caption("Robustez (BY): " + r_f2["clasificacion_BY"]["texto"])
            st.dataframe(r_f2["bateria"].sort_values("p_value").head(40), width="stretch")
            if len(r_f2["excluidas"]):
                st.caption(f"{len(r_f2['excluidas'])} pruebas sin p válido quedaron fuera de m (ver tabla).")
                st.dataframe(r_f2["excluidas"], width="stretch")
            for e in r_f2["errores"]:
                st.warning(f"{e['paso']}: {e['error']}")
with tab_c4:
    st.subheader("Modelos de conjunto, walk-forward anidado y contrastes de superioridad")
    st.caption("DeepSets/EWMA frente al azar con validación anidada; Reality Check de White y SPA de Hansen sobre todos los "
               "candidatos; ensamble jerárquico BMA + Hedge. SetTransformer solo con PyTorch.")
    if not _listos:
        st.info("Sin juegos con datos utilizables en la selección actual.")
    else:
        j_c4 = st.selectbox("Juego", _listos, key="c4_juego")
        if st.button("Correr Capa 4", key="c4_go"):
            try:
                import modelos_conjunto as mcj
                ec = cfg.get("ensemble", {})
                with st.spinner("Walk-forward anidado…"):
                    st.session_state["c4_res"] = mcj.correr_capa4(gs.cargar_sorteos(j_c4, cfg["data_dir"]), j_c4,
                                                                   int(ec.get("K_externo", 5)), float(ec.get("min_train", 0.4)),
                                                                   int(ec.get("B_boot", 1000)), cfg.get("seed", 0), ec.get("modelos"))
            except Exception as e:
                mostrar_error("capa4", e, DB)
        r_c4 = st.session_state.get("c4_res")
        if r_c4:
            st.write(r_c4["texto"])
            st.dataframe(r_c4["modelos"], width="stretch")
            st.json({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in r_c4["contraste"].items()})
            st.json({k: str(v) for k, v in r_c4["ensamble"].items()})
with tab_vn:
    st.subheader("Validación negativa y curvas de potencia")
    st.caption("Ocho escenarios con mecanismo CONOCIDO (justo, sesgo, deriva, repetición, etiquetas permutadas, placebo "
               "temporal, integridad, cambio de reglas). No necesita datos reales.")
    j_vn = st.selectbox("Juego simulado", list(gs.GAMES), key="vn_juego")
    reps_vn = st.number_input("Réplicas por escenario", 5, 100, 20, key="vn_reps")
    if st.button("Correr validación negativa", key="vn_go"):
        try:
            import validacion_negativa as vneg
            vc = cfg.get("validacion", {})
            with st.spinner("Simulando escenarios…"):
                st.session_state["vn_res"] = vneg.correr_validacion(j_vn, int(vc.get("N", 1000)), int(reps_vn), cfg.get("seed", 0),
                                                                     float(vc.get("alfa", 0.05)), int(vc.get("B", 40)))
        except Exception as e:
            mostrar_error("validacion_negativa", e, DB)
    if st.session_state.get("vn_res") is not None:
        st.dataframe(st.session_state["vn_res"], width="stretch")
    if st.button("Calcular curvas de potencia", key="vn_pot"):
        try:
            import validacion_negativa as vneg
            vc = cfg.get("validacion", {})
            with st.spinner("Curvas de potencia…"):
                cur = pd.concat([vneg.curva_potencia(j_vn, int(vc.get("N", 1000)), tp, reps=int(vc.get("curvas", {}).get("reps", 30)),
                                                      seed=cfg.get("seed", 0), B=int(vc.get("B", 40)))
                                 for tp in ("sesgo", "deriva", "repeticion")])
                st.session_state["vn_pot"] = cur
                st.session_state["vn_png"] = vneg.graficar_potencia(cur, os.path.join(tempfile.gettempdir(), f"potencia_{j_vn}.png"))
        except Exception as e:
            mostrar_error("curvas_potencia", e, DB)
    if st.session_state.get("vn_png"):
        st.image(st.session_state["vn_png"])
        st.dataframe(st.session_state["vn_pot"], width="stretch")
with tab_eco:
    st.subheader("Capa 5: valor esperado y anti-aglomeración")
    st.caption("Elegir un boleto poco popular NO aumenta la probabilidad de ganar: solo reduce el reparto esperado del premio "
               "mayor, y esa mejora tiene una cota teórica. El modelo de popularidad es un supuesto; ajusta los boletos de "
               "los demás con las ventas reales del sorteo.")
    ce = cfg.get("economia", {})
    j_eco = st.selectbox("Juego", list(gs.GAMES), key="eco_juego")
    bolsa_eco = st.number_input("Premio mayor (MXN)", 0.0, 1e12, float(ce.get("bolsa", 51_600_000)), key="eco_bolsa")
    otros_eco = st.number_input("Boletos de los demás (supuesto)", 0, 10**9, int(ce.get("otros_boletos", 3_000_000)), key="eco_otros")
    if st.button("Calcular Capa 5", key="eco_go"):
        try:
            import economia as eco
            st.session_state["eco_res"] = eco.resumen_economico(j_eco, bolsa_eco, None, int(otros_eco), ce.get("beta"),
                                                                float(ce.get("impuesto", 0.0)), int(ce.get("n_boletos", 5)),
                                                                cfg.get("seed", 0))
        except Exception as e:
            mostrar_error("economia", e, DB)
    r_eco = st.session_state.get("eco_res")
    if r_eco:
        st.write(r_eco["texto"])
        for k in ("boletos", "curva", "sensibilidad"):
            if r_eco.get(k) is not None:
                st.caption(k)
                st.dataframe(r_eco[k], width="stretch")
    st.divider()
    if st.button("Exportar LaTeX 2.0 (tesis_output/)", key="tex20"):
        try:
            import latex_tesis as lt
            main_tex, tabs_tex, figs_tex, avisos_tex = lt.exportar_latex_2_0(cfg["salida_dir"], cfg["tesis_dir"])
            st.success(f"{main_tex}: {len(tabs_tex)} tablas, {len(figs_tex)} figuras")
            for av in avisos_tex:
                st.warning(av)
        except Exception as e:
            mostrar_error("latex_2_0", e, DB)

# ----------------------------------------------------------------------------------------------
with tab5:
    st.subheader("Historial")
    for t in audit_db.TABLAS:
        df = seguro(f"leer_{t}", DB, audit_db.leer_tabla, t, DB, None, 500)
        if df is None:
            continue
        with st.expander(f"{t} ({len(df)} filas)", expanded=(t == "error_logs" and len(df) > 0)):
            st.dataframe(df)
            st.download_button(f"Descargar {t}.csv", df_a_csv_bytes(df), file_name=f"{t}.csv", mime="text/csv",
                               key=f"dl_{t}")
    todo = {t: audit_db.leer_tabla(t, DB).to_dict("records") for t in audit_db.TABLAS}
    st.download_button("Descargar todo (JSON)", json.dumps(todo, default=str, ensure_ascii=False, indent=1),
                       file_name="auditoria_export.json", mime="application/json", key="dl_json")


# ----------------------------------------------------------------------------------------------
# 7. Resumen ejecutivo, histórico y verificación post-sorteo
# ----------------------------------------------------------------------------------------------
with sec7:
    st.header("📋 Resumen Ejecutivo, Histórico y Verificación Post-Sorteo")
    st.caption("Todo lo que se muestra aquí sale de SQLite (registros/auditoria_ejecuciones.db) o de la última auditoría "
               "guardada: sobrevive a cerrar el navegador.")
    _juegos7 = list(gs.GAMES)
    _rid7 = (RUN_ACTIVO or audit_db.ultimo_run_id(DB)
             or next((((ULT or {}).get("juegos", {}).get(j, {}).get("run_meta") or {}).get("run_id") for j in _juegos7
                      if ((ULT or {}).get("juegos", {}).get(j, {}).get("run_meta") or {}).get("run_id")), None)
             or ((ULT or {}).get("global") or {}).get("run_id"))
    _hay7 = bool(_rid7) or (ULT is not None and (ULT["global"].get("estado") != "SIN EJECUCIONES"))

    # ---- 1. Estado de la última ejecución y capas faltantes --------------------------------------------
    st.subheader("1. Estado de la última ejecución y capas faltantes")
    if not _hay7:
        st.info("Todavía no hay ninguna ejecución registrada. Ve a «1. Configurar y Ejecutar».")
    else:
        # cada juego con SU última corrida (CLI o UI), no con un único run_id: así se ven también las corridas hechas en consola
        _metas = [audit_db.leer_meta((((ULT or {}).get("juegos", {}).get(j, {}).get("run_meta")) or {}).get("run_id") or _rid7, j, DB)
                  for j in _juegos7]
        _metas = [m for m in _metas if m]
        k1, k2, k3 = st.columns(3)
        _g7 = (ULT or {}).get("global") or {}
        k1.metric("Último run_id", str(_g7.get("run_id") or _rid7 or "—"))
        k2.metric("Fecha", str(_g7.get("ts") or (_metas[0]["ts"] if _metas else (FECHA_RES or "—")))[:19])
        k3.metric("Origen", str(_g7.get("origen") or ("sesión actual" if ORIGEN_RES == "sesion" else "guardada")))
        if _metas:
            st.dataframe(pd.DataFrame([{"juego": m["juego"], "concurso_objetivo": m["concurso_objetivo"],
                                         "corte_train": m["concurso_corte_train"], "semilla": m["semilla"],
                                         "dispositivo": m["dispositivo"], "precisión": m["precision"],
                                         "avanzadas": m["caracteristicas_avanzadas"],
                                         "método principal": m["metodo_principal"],
                                         "csv_sha256": (m["csv_sha256"] or "")[:12]} for m in _metas]))
        else:
            st.caption("Esta corrida es anterior a la trazabilidad total: no tiene metadatos de reproducibilidad "
                       "(semilla, hash del CSV, configuración). Las corridas nuevas sí los guardan.")
        _c4 = audit_db.leer_capa4(_rid7, None, DB)
        _pr = [p for j in _juegos7 for p in audit_db.predicciones_juego(j, False, DB) if p["run_id"] == _rid7]
        st.write(f"Modelos guardados en Capa 4: **{len(_c4)}** · predicciones registradas N→N+1: **{len(_pr)}**")

        _est7 = {j: {c: ("COMPLETA" if ULT["juegos"][j]["pasos"][c]["estado"] == "COMPLETA" else "PENDIENTE") for c in audit_db.CAPAS}
                 for j in _juegos7} if ULT else lm.estado_capas_combinado(_juegos7, _rid7, RES, DB, cfg["salida_dir"])
        _mat = pd.DataFrame({j: {c: ("✅" if e == "COMPLETA" else "⚠️") for c, e in v.items()} for j, v in _est7.items()}).T
        _mat.columns = ["Capa 1 Nulo", "Capa 2 Forense", "Capa 3 Exploración", "Capa 4 Predicción", "Capa 5 Economía/Wheeling"]
        st.markdown("**Matriz de completitud (Capas 1 a 5 × 7 juegos)**")
        st.dataframe(_mat)
        _txt = lm.texto_capas_faltantes(_est7)
        if _txt:
            st.warning(_txt)
            _ok_comp = st.checkbox("Entiendo que completar capas 1-4 corre una auditoría y puede tardar", key="r7_ok")
            if st.button("▶️ Completar capas faltantes", key="r7_completar"):
                _f14 = [j for j, v in _est7.items() if any(v[c] != "COMPLETA" for c in audit_db.CAPAS[:4])]
                _f5 = [j for j, v in _est7.items() if v["capa_5_economia_wheeling"] != "COMPLETA"]
                if _f14 and not _ok_comp:
                    st.error("Marca la casilla de confirmación para correr la auditoría de las capas 1-4.")
                else:
                    _rid_nuevo = _rid7
                    if _f14:
                        _b7 = st.progress(0.0, text="Auditoría de capas faltantes...")
                        _r7 = seguro("completar_capas", DB, lm.correr_auditoria, cfg, _f14,
                                     lambda fr, msg: _b7.progress(min(1.0, float(fr)), text=msg), True)
                        if _r7:
                            _rid_nuevo, _res_nuevo = _r7
                            st.session_state["res"], st.session_state["run_id"] = _res_nuevo, _rid_nuevo
                    if _f5:
                        correr_todas_coberturas(_f5, _rid_nuevo)
                    st.rerun()
        else:
            st.success("Las 5 capas están completas para los 7 juegos.")
        if st.button("🚀 Correr todas las coberturas (todos los juegos)", key="r7_cob"):
            correr_todas_coberturas(None, _rid7)
        mostrar_resultado_coberturas()

    # ---- 2. Tabla comparativa de modelos --------------------------------------------------------------
    st.subheader("2. Modelos ejecutados (comparativa)")
    _j7 = st.selectbox("Juego", _juegos7, key="r7_juego")
    _spj = gs.spec(_j7)
    _c4j = audit_db.leer_capa4(_rid7, _j7, DB) if _rid7 else pd.DataFrame()
    if len(_c4j):
        _t = _c4j[["modelo", "familia", "semilla", "combinacion_json", "delta_ll", "information_gain", "brier",
                   "p_spa", "p_wrc", "estabilidad_binom", "honesty_gate"]].copy()
        _t["combinación"] = _t["combinacion_json"].map(lambda x: " ".join(map(str, json.loads(x))) if x else "")
        if _j7 == "Gana-Gato":
            _t["cuadrantes"] = _t["combinacion_json"].map(
                lambda x: gs.formatear_cuadrantes_ganagato(json.loads(x))["texto"] if x else "")
        _t = _t.drop(columns=["combinacion_json"]).rename(columns={"honesty_gate": "validación (Honesty Gate)"})
        st.dataframe(_t)
        st.caption("Delta_LL > 0 = mejor que el azar (nats por indicador). Information_Gain = Delta_LL / ln 2 (bits). p_SPA y "
                   "p_WRC son contrastes CONJUNTOS de toda la familia de modelos (el mismo valor en cada fila). "
                   "Honesty Gate CERRADA = ningún modelo superó al azar tras corregir por pruebas múltiples.")
        _fila = st.selectbox("Ver una combinación", list(_c4j["modelo"]), key="r7_ver_modelo")
        _cj = _c4j[_c4j["modelo"] == _fila].iloc[0]["combinacion_json"]
        if _cj:
            mostrar_boleto(_j7, json.loads(_cj))
    else:
        st.info("No hay modelos de Capa 4 guardados en SQLite para este juego y corrida (corridas anteriores a la "
                "trazabilidad total no los tienen). Ejecuta una auditoría nueva.")

    # ---- 3. Refresh + histórico post-sorteo -------------------------------------------------------------
    st.subheader("3. Histórico y verificación contra resultados oficiales")
    if st.button("🔄 Refresh / Verificar contra CSVs Actualizados", key="r7_refresh"):
        with st.spinner("Actualizando CSVs y cruzando predicciones..."):
            st.session_state["estados"] = seguro("refresh_verificar", DB, dl.verificar_y_actualizar_datos, None, True,
                                                 cfg["data_dir"], db=DB) or []
            st.session_state["auto_eval"] = None
            st.session_state["hist7"] = seguro("cruzar", DB, ve.cruzar, DB, cfg["data_dir"], None, None, None, False)
    h = st.session_state.get("hist7")
    if h is None:
        h = seguro("cruzar", DB, ve.cruzar, DB, cfg["data_dir"], None, None, None, False)
    if h is None or not len(h):
        st.info("Aún no hay predicciones guardadas para cruzar.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        fj = f1.multiselect("Juego", sorted(h["juego"].unique()), key="r7_fj")
        fr = f2.multiselect("run_id", sorted(h["run_id"].unique()), key="r7_fr")
        fm = f3.text_input("Modelo contiene", key="r7_fm")
        fs = f4.checkbox("Solo concursos ya sorteados", True, key="r7_fs")
        hh = h.copy()
        if fj:
            hh = hh[hh["juego"].isin(fj)]
        if fr:
            hh = hh[hh["run_id"].isin(fr)]
        if fm:
            hh = hh[hh["modelo"].astype(str).str.contains(fm, case=False)]
        if fs:
            hh = hh[hh["sorteado"]]
        fechas = pd.to_datetime(hh["ts"], errors="coerce")
        if fechas.notna().any():
            rango = st.date_input("Fecha de la predicción", (fechas.min().date(), fechas.max().date()), key="r7_fd")
            if isinstance(rango, (tuple, list)) and len(rango) == 2:
                hh = hh[(fechas >= pd.Timestamp(rango[0])) & (fechas < pd.Timestamp(rango[1]) + pd.Timedelta(days=1))]
        st.write(f"{len(hh)} filas · {int(hh['sorteado'].sum())} ya sorteadas")
        if len(hh):
            st.dataframe(ve.estilo(hh.drop(columns=["ts"])))
            st.caption("Verde = acierto exacto; amarillo = acercamiento (≥60% de aciertos sin ser exacto). p_azar = "
                       "probabilidad de acertar tanto o más por puro azar: con cientos de boletos algunos aciertan "
                       "'de sobra' sin que eso sea evidencia de nada.")
            rz = ve.resumen_azar(hh)
            if len(rz):
                st.markdown("**Observado vs esperado por azar**")
                st.dataframe(rz)
            dest = hh[hh["estado"].isin(["EXACTO", "CERCANO"])].head(25)
            if len(dest):
                with st.expander(f"Números acertados resaltados ({len(dest)} destacados)"):
                    for _, fila_d in dest.iterrows():
                        bol_d = [int(x) for x in fila_d["boleto"].split()]
                        st.caption(f"{fila_d['juego']} · {fila_d['fuente']} · {fila_d['modelo']} · concurso "
                                   f"{fila_d['concurso']} · {int(fila_d['aciertos'])}/{int(fila_d['de'])} · real: {fila_d['real']}")
                        if fila_d["juego"] == "Gana-Gato":
                            mostrar_boleto("Gana-Gato", bol_d, fila_d["mascara"])
                        else:
                            st.markdown(ve.boleto_html(bol_d, fila_d["mascara"]), unsafe_allow_html=True)
            st.download_button("Descargar histórico (CSV)", df_a_csv_bytes(hh.drop(columns=["mascara"])),
                               file_name="historico_post_sorteo.csv", mime="text/csv", key="dl_hist7")

    # ---- 4. Reproducir / re-ejecutar --------------------------------------------------------------------
    st.subheader("4. Reproducir / re-ejecutar una configuración")
    _runs = []
    try:
        _runs = [r for r in audit_db.leer_tabla("run_meta", DB)["run_id"].drop_duplicates().tolist()[::-1]]
    except Exception:
        pass
    if not _runs:
        st.info("Aún no hay corridas con metadatos de reproducibilidad. Se guardan automáticamente en cada auditoría nueva.")
    else:
        rr1, rr2 = st.columns(2)
        _rr = rr1.selectbox("run_id", _runs, key="r7_rep_run")
        _jr = [j for j in _juegos7 if audit_db.leer_meta(_rr, j, DB)]
        _jj = rr2.selectbox("Juego", _jr, key="r7_rep_juego") if _jr else None
        if _jj:
            _c4r = audit_db.leer_capa4(_rr, _jj, DB)
            _mods = [m for m in _c4r["modelo"] if not str(m).startswith(("Uniforme", "Ensamble"))]
            _sel = st.multiselect("Modelo(s)", _mods, default=_mods[:1], key="r7_rep_modelos")
            _modo = st.radio("Datos", ["Corte histórico exacto (verifica determinismo)",
                                       "Datos actualizados (¿persiste el patrón fuera de muestra?)"], key="r7_rep_modo")
            _mt = audit_db.leer_meta(_rr, _jj, DB)
            with st.expander("Configuración que se cargará"):
                st.json({k: v for k, v in _mt.items() if k != "config"})
                st.json(_mt["config"])
            if st.button("🔁 Re-ejecutar modelo(s) con esta configuración y semilla", key="r7_rep_btn") and _sel:
                _barra = st.progress(0.0, text="Re-ejecutando...")
                rep7 = seguro("reproducir", DB, lm.reproducir_modelos, _rr, _jj, _sel,
                              "corte" if _modo.startswith("Corte") else "actualizado", DB, cfg["data_dir"],
                              lambda fr, msg: _barra.progress(min(1.0, float(fr)), text=msg))
                if rep7:
                    _barra.progress(1.0, text="Listo")
                    st.write(f"Sorteos usados: {rep7['n_sorteos']} (corte guardado: #{_mt['concurso_corte_train']})")
                    st.dataframe(rep7["comparacion"])
                    if rep7["identico"] is True:
                        st.success("Reproducción exacta: las probabilidades coinciden con las guardadas (max_diff < 1e-9).")
                    elif rep7["identico"] is False:
                        st.warning("Las probabilidades difieren de las guardadas. El determinismo solo se garantiza en el "
                                   "mismo dispositivo y precisión; revisa dispositivo/precisión de la corrida original.")
                    else:
                        st.info("Con datos actualizados la comparación muestra cuánto cambia el Delta_LL al añadir sorteos nuevos.")


# ----------------------------------------------------------------------------------------------
# 8. Signal Discovery 3.0: las 5 preguntas científicas, tablero de hipótesis y data lake
# ----------------------------------------------------------------------------------------------
_ICONO_SD = {"COMPATIBLE": "🟢", "SIN_SESGO_PERSISTENTE": "🟢", "NINGUNA_SOBREVIVE": "🟢", "SIN_HIPOTESIS_PENDIENTES": "⚪",
             "SIN_VENTAJA": "🟢", "DESVIACION_A_REVISAR": "🟡", "CANDIDATOS": "🟡", "ALGUNAS_SOBREVIVEN": "🟡",
             "PENDIENTE_DE_FUTURO": "⏳", "VENTAJA_A_VALIDAR": "🟡"}
_MODOS_SD = {"Rápido · exploratorio (B=60)": 60, "Estándar (B=300)": 300, "Tesis (B=700)": 700}
_MODULOS_SD = [("hipotesis", "Motor de hipótesis (CRT + scan MaxT)"), ("evt", "Valores extremos (EVT)"),
               ("bayes", "Bayes jerárquico"), ("ising", "Ising / máxima entropía"), ("tda", "Topología (TDA H0/H1)"),
               ("wavelet", "Wavelets y ciclos"), ("geometria", "Geometría de Fisher-Rao"), ("kernel_cpd", "Cambios de régimen (KernelCPD)"),
               ("online", "Monitor online (ADWIN/Page-Hinkley)"), ("conformal", "Conformal"), ("ventaja_oos", "Ventaja fuera de muestra")]

with sec8:
    st.header("🔬 Signal Discovery 3.0")
    st.info("Este panel intenta **refutar** cada candidato: lo compara con el mecanismo nulo físico exacto, corrige por "
            "multiplicidad, lo prueba en un tramo que no se usó para descubrirlo y solo lo llama «confirmado» si se repite "
            "en sorteos posteriores. Un resultado verde NO prueba que el sorteo sea perfecto, y uno amarillo NO prueba "
            "manipulación: es *evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos*.")
    _validos8 = [e["juego"] for e in (estados or []) if e["estado"] in ("AL DÍA", "DESACTUALIZADO")] or list(gs.GAMES)
    c1, c2, c3 = st.columns(3)
    with c1:
        _j8 = st.selectbox("Juego", _validos8, key="sd_juego")
    with c2:
        _m8 = st.radio("Profundidad", list(_MODOS_SD), key="sd_modo")
    with c3:
        _gnn8 = st.checkbox("Incluir GNN (GraphSAGE) en la ventaja fuera de muestra", value=False, key="sd_gnn")
    st.caption("Tiempo aproximado por juego: Rápido ≈ 15 s · Estándar ≈ 40 s · Tesis ≈ 100 s (CPU). Con B pequeño el menor p-valor "
               "posible es 1/(B+1): el modo Rápido sirve para explorar, no para declarar significancia tras corrección múltiple.")
    with st.expander("Módulos a ejecutar (todos activados por defecto)"):
        _sel8 = {k: st.checkbox(t, value=True, key=f"sd_mod_{k}") for k, t in _MODULOS_SD}
    if st.button("🔬 Correr Signal Discovery 3.0", disabled=not _j8, key="sd_run"):
        import signal_discovery as sd_mod
        _B8 = _MODOS_SD.get(_m8, 300)
        _cfg8 = {**cfg.get("signal_discovery", {}), **_sel8, "B": _B8, "B_modulos": _B8, "gnn": bool(_gnn8)}
        _barra8 = st.progress(0.0)
        try:
            _d8 = gs.cargar_sorteos(_j8, cfg["data_dir"])
            _rid8 = audit_db.nuevo_run_id()
            _r8 = sd_mod.correr_signal_discovery(_d8, _j8, _cfg8, db=DB, run_id=_rid8, seed=cfg["seed"],
                                                 progreso=lambda f, m: _barra8.progress(min(max(f, 0.0), 1.0)))
            st.session_state.setdefault("sd30", {})[_j8] = {"res": _r8, "draws": _d8, "run_id": _rid8}
        except Exception as e:
            mostrar_error(f"signal_discovery:{_j8}", e, DB)
    _guard8 = (st.session_state.get("sd30") or {}).get(_j8)
    if not _guard8:
        st.caption("Aún no hay una corrida de Signal Discovery en esta sesión para este juego. Abajo se muestra el tablero "
                   "guardado en SQLite, si existe.")
    else:
        _r8, _d8 = _guard8["res"], _guard8["draws"]
        st.subheader(f"Las 5 preguntas científicas · {_j8} · run {_guard8['run_id']}")
        for _p8 in _r8["preguntas"]:
            st.markdown(f"**{_ICONO_SD.get(_p8['estado'], '⚪')} {_p8['n']}. {_p8['pregunta']}**")
            st.write(_p8["veredicto"])
        for _w8 in _r8.get("advertencias", []):
            st.warning(_w8)
        for _e8 in _r8.get("errores", []):
            st.error(f"Módulo {_e8['modulo']}: {_e8['error']}")
        _h8 = _r8.get("hallazgos")
        if _h8 is not None and len(_h8):
            st.subheader("Hallazgos por módulo (primarios deciden; los descriptivos solo informan)")
            _prim8 = _h8[_h8["primaria"]][["modulo", "prueba", "efecto", "p_mc", "q_BH", "potencia_aprox",
                                          "estable_mitades", "estado"]]
            st.dataframe(_prim8)
            with st.expander("Todos los estadísticos (incluye descriptivos)"):
                st.dataframe(_h8)
            st.download_button("Descargar hallazgos (CSV)", df_a_csv_bytes(_h8), file_name=f"{_j8}_signal_discovery.csv",
                               mime="text/csv", key="sd_dl")
        # ---- visualizaciones clave ----
        _sp8 = gs.spec(_j8)
        with st.expander("📈 Visualizaciones (deriva geométrica, wavelets, topología, Bayes, alarmas)"):
            try:
                import geometria_info as gi_mod
                _dg8 = gi_mod.deriva_geometrica(_d8, _sp8, ventana=min(200, max(40, len(_d8) // 6)),
                                                paso=max(10, len(_d8) // 60))
                st.caption("Distancia de Fisher-Rao de cada ventana al reparto uniforme (el ruido de muestreo ya produce un nivel "
                           "base positivo: compáralo con el nulo en la tabla).")
                st.line_chart(_dg8.set_index("inicio")[["d_FR_uniforme"]])
            except Exception as e:
                st.caption(f"deriva geométrica no disponible: {e}")
            try:
                import espectral_wavelet as ew_mod
                _en8 = ew_mod.energia_por_escala((gs.valores(_d8, _sp8).sum(1)).astype(float))
                st.caption("Energía de la serie de sumas por escala wavelet (Haar): 0 = escala más lenta; última = más fina.")
                st.bar_chart(pd.DataFrame({"energía": _en8}))
            except Exception as e:
                st.caption(f"wavelets no disponibles: {e}")
            _tda8 = (_r8.get("crudo") or {}).get("tda")
            if _tda8 and len(_tda8["diagramas"].get(1, [])):
                import tda_avanzado as ta_mod
                _t8, _l8 = ta_mod.paisaje(_tda8["diagramas"][1], k=3)
                st.caption("Paisajes de persistencia H1 (λ1..λ3) de la nube de ventanas observada.")
                st.line_chart(pd.DataFrame(_l8.T, index=_t8, columns=["λ1", "λ2", "λ3"]))
            _bay8 = (_r8.get("crudo") or {}).get("bayes")
            if _bay8:
                st.caption("Bayes jerárquico: κ mediana grande y log10 BF10 < 0 = encogimiento total hacia el uniforme.")
                st.dataframe(_bay8["tabla"])
            _on8 = (_r8.get("crudo") or {}).get("online")
            if _on8:
                st.write(f"Monitor online ({_on8['motor']}): {_on8['n_alarmas']} alarmas · umbral Page-Hinkley {_on8['umbral_PH']:.1f}")
                if _on8["alarmas"]:
                    st.dataframe(pd.DataFrame(_on8["alarmas"], columns=["sorteo", "serie", "detector"]))
            _cf8 = (_r8.get("crudo") or {}).get("conformal")
            if _cf8:
                st.write(f"Conformal 1-α={_cf8['objetivo']:.0%}: cobertura empírica {_cf8['cobertura_empirica']:.1%}; "
                         f"conjuntos {{0,1}} (no informativos): {_cf8['fraccion_conjuntos_dobles']:.0%}")
            _vo8 = _r8.get("ventaja_oos")
            if _vo8 is not None and len(_vo8):
                st.write("Ventaja fuera de muestra frente a la selección uniforme (bits/sorteo; marginal y conjunta sin reemplazo):")
                st.dataframe(_vo8)
        with st.expander("⏱ Tiempos por módulo"):
            st.json(_r8["tiempos"])
    # ---- tablero persistente de hipótesis ----
    st.subheader("Tablero de hipótesis (SQLite)")
    _hip8 = audit_db.listar_hipotesis(DB, _j8, None) if _j8 else []
    if len(_hip8):
        _cols8 = [c for c in ("id", "descripcion", "tipo", "estadistico", "p_ajustado", "estabilidad", "estado",
                              "concurso_registro") if c in _hip8.columns]
        k1, k2, k3, k4 = st.columns(4)
        _n8 = _hip8["estado"].value_counts().to_dict()
        k1.metric("Descartadas", int(_n8.get("DESCARTADA", 0)))
        k2.metric("Exploratorias pendientes", int(_n8.get("EXPLORATORIA_PENDIENTE", 0)))
        k3.metric("Inestables", int(_n8.get("INESTABLE", 0)))
        k4.metric("Confirmadas prospectivas", int(_n8.get("CONFIRMADA_PROSPECTIVA", 0)))
        _t8a, _t8b, _t8c = st.tabs(["Exploratorias pendientes", "Confirmadas prospectivas", "Descartadas e inestables"])
        with _t8a:
            st.dataframe(_hip8[_hip8["estado"] == "EXPLORATORIA_PENDIENTE"][_cols8])
            st.caption("Quedan registradas con el último concurso; solo cambian de estado con sorteos POSTERIORES.")
        with _t8b:
            _cf = _hip8[_hip8["estado"] == "CONFIRMADA_PROSPECTIVA"][_cols8]
            st.dataframe(_cf)
            if not len(_cf):
                st.caption("Ninguna hipótesis se ha confirmado prospectivamente todavía.")
        with _t8c:
            st.dataframe(_hip8[_hip8["estado"].isin(["DESCARTADA", "INESTABLE"])][_cols8])
        if st.button("🔁 Reevaluar pendientes con los sorteos nuevos", key="sd_prosp"):
            import signal_discovery as sd_mod2
            _cam8 = seguro("prospectivas", DB, lambda: sd_mod2.SignalDiscoveryEngine(_j8, db=DB).evaluar_prospectivas(
                gs.cargar_sorteos(_j8, cfg["data_dir"])))
            st.write(_cam8 if _cam8 else "Sin cambios: no hay suficientes sorteos posteriores (≥100) a los registros.")
    else:
        st.caption("Sin hipótesis registradas para este juego.")
    # ---- data lake ----
    with st.expander("📦 Ingeniería de datos: data lake de 6 capas y linaje"):
        st.caption("01 raw inmutable (hash SHA-256) → 02 validado → 03 derivado → 04 features → 05 predicciones → 06 resultados "
                   "observados. El linaje (hash, reglas, semilla, configuración, métricas) queda en SQLite.")
        if st.button("📦 Ejecutar pipeline de datos para este juego", disabled=not _j8, key="sd_de"):
            import data_engineering as de_mod
            _csv8 = os.path.join(cfg["data_dir"], gs.spec(_j8).archivo)
            if not os.path.exists(_csv8):
                st.warning(f"No existe {_csv8}: descarga/actualiza los CSV primero.")
            else:
                _rde = seguro("data_engineering", DB, lambda: de_mod.correr_pipeline(
                    _csv8, _j8, base=cfg.get("data_engineering", {}).get("base", cfg["data_dir"]), db=DB, semilla=cfg["seed"],
                    version_reglas=cfg.get("data_engineering", {}).get("version_reglas", de_mod.VERSION_REGLAS_DEF)))
                if _rde:
                    st.success(f"{_rde['validacion']['filas_validas']}/{_rde['validacion']['filas_entrada']} filas válidas · "
                               f"sha256 {_rde['hash_datos'][:16]}… · formato {_rde['manifiesto']['formato']} · "
                               f"validador {_rde['validacion']['motor']}")
                    for _er in _rde["validacion"]["errores"]:
                        st.warning(_er)
                    st.json(_rde["rutas"])
        _exp8 = audit_db.leer_tabla("experimentos", DB)
        if len(_exp8):
            st.write("Últimos experimentos registrados (linaje):")
            st.dataframe(_exp8.tail(15))



# ----------------------------------------------------------------------------------------------
# Tab 9: Investigación forense 4.0
# ----------------------------------------------------------------------------------------------
_ICONO_NIVEL = {"NORMAL": "🟢", "EXPLORATORY_ANOMALY": "🟡", "STATISTICAL_ANOMALY": "🟡", "MULTIPLICITY_ADJUSTED_ANOMALY": "🟠",
                "INDEPENDENTLY_REPLICATED": "🟠", "PROSPECTIVELY_CONFIRMED": "🔴", "PHYSICAL_EVIDENCE_REQUIRED": "🔵",
                "OPERATIONAL_INVESTIGATION_REQUIRED": "🔵"}
_PERFILES_F4 = {"DISCOVERY": "Descubrimiento (rápido, B bajo, sin potencia)",
                "CONFIRMATORY": "Confirmatorio (B mayor, confirmación independiente, potencia)",
                "PHYSICAL_FORENSICS": "Forense físico (usa registros y mediciones reales)",
                "DEEP_RESEARCH": "Investigación profunda (todo activado, 120 controles negativos)",
                "CONTINUOUS_MONITORING": "Monitoreo continuo (solo lo ligero y online)"}
with sec9:
    st.header("🕵️ Investigación Forense 4.0")
    st.info("Este panel encadena integridad de datos, descubrimiento, confirmación independiente, atribución a factores y forense físico, "
            "y clasifica en 8 niveles de evidencia. **No clasifica ningún sorteo como manipulado ni fraudulento**: una anomalía estadística no "
            "constituye por sí sola evidencia de fraude. Lo que reporta es *evidencia de desviación respecto al mecanismo nulo bajo estas "
            "pruebas y periodos*, y qué datos faltan para ir más lejos.")
    _validos9 = [e["juego"] for e in (estados or []) if e["estado"] in ("AL DÍA", "DESACTUALIZADO")] or list(gs.GAMES)
    import config_forense as cff
    c1, c2 = st.columns(2)
    with c1:
        _j9 = st.selectbox("Juego", _validos9, key="f4_juego")
    with c2:
        _p9 = st.selectbox("Perfil", list(_PERFILES_F4), key="f4_perfil")
    st.caption(_PERFILES_F4.get(_p9, ""))
    st.caption("Tiempo medido en CPU (800 sorteos, B=150): descubrimiento ≈ 16 s; cada historial de control negativo ≈ 16 s adicionales. "
               "Con la GPU el simulador nulo es más rápido; los módulos de descubrimiento corren en CPU.")
    with st.expander("Parámetros efectivos (config_forensic.yaml) y ajustes de esta corrida"):
        try:
            _cf9 = cff.cargar_config_forense(cfg.get("forense_4_0", {}).get("config", "config_forensic.yaml"), _p9)
        except Exception as e:
            _cf9 = None
            mostrar_error("config_forensic.yaml", e, DB)
        _reps9 = st.number_input("Réplicas de control negativo (0 = omitir)", 0, 500, int(_cf9["negative_controls"]["reps"]) if _cf9 else 40,
                                 key="f4_reps")
        _B9 = st.number_input("B de descubrimiento (mín. recomendado ≈ 12/α = 240)", 40, 20000,
                              int(_cf9["monte_carlo"]["B_descubrimiento"]) if _cf9 else 300, key="f4_B")
        if _cf9:
            st.json({k: v for k, v in _cf9.items() if k in ("perfil", "monte_carlo", "multiple_testing", "bias_attribution",
                                                             "physical_forensics", "negative_controls", "power_analysis")})
    with st.expander("Registros de máquinas, conjuntos de bolas, mediciones y ambiente (datos REALES que aporta el usuario)"):
        import atribucion_sesgo as ab_mod
        _dir9 = "registros_forense"
        for _n9 in ab_mod.PLANTILLAS:
            _r9 = os.path.join(_dir9, _n9)
            st.write(("✅ " if os.path.exists(_r9) and os.path.getsize(_r9) > 120 else "⚪ ") + _r9)
        st.caption("Sin estos archivos el sistema NO atribuye a máquina/conjunto/operador ni analiza mediciones: lo declara como "
                   "PENDIENTE_DE_INSTRUMENTACION. Nunca se inventan datos.")
        if st.button("Crear plantillas CSV vacías", key="f4_plant"):
            _cr9 = seguro("plantillas_forense", DB, lambda: ab_mod.crear_plantillas(_dir9))
            st.write(_cr9 if _cr9 else "Las plantillas ya existen; no se sobrescribió nada.")
    if st.button("🕵️ Correr investigación forense 4.0", disabled=not _j9, key="f4_run"):
        _barra9 = st.progress(0.0)
        try:
            import forense_investigacion as fin_mod
            _d9 = gs.cargar_sorteos(_j9, cfg["data_dir"])
            _rid9 = audit_db.nuevo_run_id()
            _ov9 = {"negative_controls": {"reps": max(1, int(_reps9)), "activar": int(_reps9) > 0}, "monte_carlo": {"B_descubrimiento": int(_B9)}}
            _cfg9 = cff.cargar_config_forense(cfg.get("forense_4_0", {}).get("config", "config_forensic.yaml"), _p9, _ov9)
            _r9 = fin_mod.investigar_y_guardar(_d9, _j9, cfg=_cfg9, db=DB, run_id=_rid9, seed=cfg["seed"],
                                               progreso=lambda f, m: _barra9.progress(min(max(f, 0.0), 1.0)))
            st.session_state.setdefault("f40", {})[_j9] = _r9
        except Exception as e:
            mostrar_error(f"forense_4_0:{_j9}", e, DB)
    _g9 = (st.session_state.get("f40") or {}).get(_j9)
    if not _g9:
        st.caption("Aún no hay una investigación en esta sesión para este juego. Abajo se muestran las guardadas en SQLite.")
    else:
        st.subheader(f"{_ICONO_NIVEL.get(_g9['nivel_global'], '⚪')} Nivel global: {_g9['nivel_global']} · run {_g9['run_id']}")
        import clasificacion_forense as cl_mod
        st.write(cl_mod.DESCRIPCION[_g9["nivel_global"]])
        if _g9.get("bloqueado"):
            st.error(_g9["bloqueado"])
        for _w9 in _g9.get("advertencias", []):
            st.warning(_w9)
        for _e9 in _g9.get("errores", []):
            st.error(f"Módulo {_e9['modulo']}: {_e9['error']}")
        _ta, _tb, _tc, _td, _te, _tf, _tg = st.tabs(["Clasificación", "Integridad y orden", "Hallazgos", "Atribución a factores",
                                                      "Forense físico", "Controles y potencia", "Informe"])
        with _ta:
            if _g9["clasificacion"]:
                st.dataframe(pd.DataFrame([{"nivel": c["nivel"], "módulo": c["modulo"], "prueba": c["prueba"],
                                            "razones": "; ".join(c["razones"]), "falta para avanzar": "; ".join(c["falta"])}
                                           for c in sorted(_g9["clasificacion"], key=lambda c: -c["indice"])]))
            else:
                st.caption("Sin estadísticos primarios clasificables.")
        with _tb:
            _i9 = _g9.get("integridad") or {}
            st.write("Integridad:", "✅ sin problemas" if _i9.get("ok") else "⚠ " + "; ".join(_i9.get("problemas", ["sin diagnóstico"])))
            _o9 = _g9.get("orden") or {}
            if _o9:
                st.write(_o9.get("texto", ""))
            if _g9.get("reglas"):
                st.json({k: v for k, v in _g9["reglas"].items() if k != "advertencias"})
        with _tc:
            _h9 = (_g9.get("descubrimiento") or {}).get("hallazgos")
            if _h9 is not None and len(_h9):
                st.dataframe(_h9[_h9["primaria"]][[c for c in ("modulo", "prueba", "efecto", "p_mc", "p_confirmado", "q_BH", "estado")
                                                    if c in _h9.columns]])
                st.download_button("Descargar hallazgos (CSV)", df_a_csv_bytes(_h9), file_name=f"{_j9}_forense_4_0.csv",
                                   mime="text/csv", key="f4_dl_h")
            else:
                st.caption("Sin hallazgos.")
            st.write(_g9.get("confirmacion", {}))
        with _td:
            _a9 = _g9.get("atribucion")
            if _a9:
                st.write(_a9["resumen"]["texto"])
                st.dataframe(pd.DataFrame([{k: g[k] for k in ("factor", "n", "chi2", "gl", "p_marginal", "p_marginal_holm", "estado")}
                                           for g in _a9["factores"]]))
                for _g_ in _a9["factores"]:
                    st.caption(f"{_g_['factor']}: {_g_['nota']}")
                for _av9 in _a9["avisos"]:
                    st.caption(f"⚪ {_av9}")
            else:
                st.caption("Atribución desactivada o sin factores analizables.")
        with _te:
            _f9 = _g9.get("fisico")
            if _f9 and _f9.get("activo"):
                st.write({k: v["estado"] for k, v in _f9["disponibilidad"].items()})
                for _k9 in ("bolas", "ambiente", "orden_real"):
                    st.write(_k9, _f9[_k9].get("estado"))
                st.caption("CFD, DEM, visión por computadora y audio: interfaces definidas, estado PENDIENTE_DE_INSTRUMENTACION.")
            else:
                st.caption("Forense físico desactivado en este perfil.")
        with _tf:
            _cn9 = _g9.get("control_negativo")
            if _cn9:
                st.metric("Falso positivo ajustado (historiales nulos)", f"{_cn9['tasa_falso_positivo_ajustado']:.3f}")
                st.caption(f"IC95 {_cn9['IC95']} sobre {_cn9['reps']} historiales; nominal α={_cn9['alpha']}. {_cn9['nota']}")
            _pw9 = _g9.get("potencia")
            if _pw9 and _pw9.get("curva"):
                st.dataframe(pd.DataFrame(_pw9["curva"]))
            elif _pw9:
                st.caption(_pw9.get("motivo", ""))
            if not _cn9 and not _pw9:
                st.caption("No ejecutados en este perfil/ajuste.")
        with _tg:
            st.markdown(_g9["reporte_md"])
            st.download_button("Descargar informe (Markdown)", _g9["reporte_md"].encode("utf-8"), file_name=f"{_j9}_{_g9['run_id']}_forense.md",
                               mime="text/markdown", key="f4_dl_md")
    with st.expander("🧪 Escenarios sintéticos con verdad conocida (13)"):
        st.caption("Cada escenario siembra un mecanismo conocido y verifica que el sistema lo detecte, o que reconozca que no es identificable. "
                   "Una réplica por escenario es solo un chequeo de humo; la potencia real requiere varias réplicas (`--escenarios_4_0`).")
        if st.button("Correr los 13 escenarios (1 réplica)", key="f4_esc"):
            import simulador_escenarios as se_mod
            _bar9 = st.progress(0.0)
            _fil9 = []
            for _i9, _e9n in enumerate(se_mod.ESCENARIOS):
                _x9 = seguro(f"escenario:{_e9n}", DB, lambda e=_e9n: se_mod.evaluar(e, seed=cfg["seed"]))
                if _x9:
                    _fil9.append({k: _x9[k] for k in ("etiqueta", "juego", "esperado", "detectado", "cumple", "evidencia")})
                _bar9.progress((_i9 + 1) / len(se_mod.ESCENARIOS))
            st.session_state["f4_esc_res"] = pd.DataFrame(_fil9)
        _er9 = st.session_state.get("f4_esc_res")
        if _er9 is not None and len(_er9):
            st.dataframe(_er9)
    st.subheader("Investigaciones guardadas (SQLite)")
    _fr9 = audit_db.leer_tabla("forense_resultados", DB)
    if len(_fr9):
        st.dataframe(_fr9[[c for c in ("run_id", "ts", "juego", "perfil") if c in _fr9.columns]].tail(15))
    else:
        st.caption("Aún no hay investigaciones guardadas.")


# ----------------------------------------------------------------------------------------------
# Centro de Control 5.0: parámetros unificados, segundo plano, sellado ex-ante, histórico, sintético y Health Check
# ----------------------------------------------------------------------------------------------
def _boleto_html(bol, mascara=None):
    """Boleto como fichas; verde = acierto tras el sorteo (mascara booleana por posición)."""
    fichas = []
    for i, x in enumerate(bol):
        ok = bool(mascara[i]) if mascara is not None else None
        bg = "#2e7d32" if ok else ("#9e9e9e" if ok is False else "#37474f")
        fichas.append(f"<span style='background:{bg};color:#fff;padding:2px 8px;margin:1px;border-radius:10px;font-family:monospace'>{x}</span>")
    return "".join(fichas)


def _cfg_forense_actual():
    try:
        return cfg_forense_mod.cargar_config_forense("config_forensic.yaml")
    except Exception as e:
        mostrar_error("cargar config_forensic.yaml", e, DB)
        return None


with secCC:
    st.header(TAB_CONTROL)
    st.caption("Todo lo que antes exigía la consola, desde aquí: parámetros únicos para ambos archivos de configuración, corridas en "
               "segundo plano con progreso persistente, sellado ex-ante, histórico con aciertos y repetición exacta. "
               "*Evidencia de desviación respecto al mecanismo nulo bajo estas pruebas y periodos* nunca equivale a manipulación.")
    _cf_f = _cfg_forense_actual()
    _jcc = st.multiselect("Juegos", list(gs.GAMES), default=list(juegos_sel or gs.GAMES), key="cc_juegos")

    # ---- 1. Health Check ---------------------------------------------------------------------------
    st.subheader("1 · Health Check")
    if st.button("🩺 Ejecutar Health Check", key="cc_health"):
        st.session_state["cc_health_res"] = cc.health_check(cfg, _cf_f, DB, _jcc or None)
    _hc = st.session_state.get("cc_health_res")
    if _hc:
        _rs = cc.resumen_health(_hc)
        (st.error if _rs["fallos"] else st.warning if _rs["advertencias"] else st.success)(
            f"OK: {_rs['ok']} · Advertencias: {_rs['advertencias']} · Fallos: {_rs['fallos']}")
        st.dataframe(pd.DataFrame(_hc))

    # ---- 2. Parámetros unificados ------------------------------------------------------------------
    st.subheader("2 · Parámetros unificados (config.yaml + config_forensic.yaml)")
    if _cf_f is not None:
        _conf = cu.conflictos(cfg, _cf_f)
        if _conf:
            st.warning("Parámetros con valores distintos entre archivos (se unifican al aplicar): " +
                       "; ".join(f"{c['parametro']}" for c in _conf))
        else:
            st.caption("Sin conflictos entre ambos archivos para alpha, semilla, dispositivo y q de FDR.")
    u1, u2, u3 = st.columns(3)
    _p_alpha = u1.number_input("alpha (nivel de significancia)", 0.001, 0.2, float(cfg["alpha"]), 0.005, format="%.3f", key="cc_alpha")
    _p_q = u2.number_input("q de FDR (BH/BY)", 0.001, 0.3, float(cfg.get("significancia", {}).get("fdr_q", 0.05)), 0.005, format="%.3f", key="cc_q")
    _p_seed = u3.number_input("Semilla maestra", 0, 2 ** 31 - 1, int(cfg["seed"]), 1, key="cc_seed")
    u4, u5, u6 = st.columns(3)
    _p_disp = u4.selectbox("Dispositivo", ["auto", "cuda", "cpu"], index=0, key="cc_disp")
    _p_prec = u5.selectbox("Precisión", ["auto", "fp32", "fp16"], index=0, key="cc_prec")
    _p_B = u6.number_input("Iteraciones Monte Carlo (B forense)", 20, 20000, int(cfg["forense"]["B"]), 20, key="cc_B")
    w1, w2, w3 = st.columns(3)
    _p_wb = w1.number_input("Presupuesto wheeling (boletos)", 1, 200, int(cfg.get("gpu_y_avanzado", {}).get("wheeling", {}).get("boletos", 10)), 1, key="cc_wb")
    _p_sdB = w2.number_input("B de Signal Discovery", 20, 5000, int(cfg.get("signal_discovery", {}).get("B", 200)), 20, key="cc_sdB")
    _p_bt = w3.number_input("Sorteos de backtest", 100, 3000, int(cfg["modelos"]["backtest"]), 50, key="cc_bt")
    _params_u = {"alpha": float(_p_alpha), "fdr_q": float(_p_q), "seed": int(_p_seed), "dispositivo": _p_disp, "precision": _p_prec}
    try:
        _cfg_run, _cf_run = cu.aplicar_parametros(cfg, _cf_f or {}, _params_u)
        _cfg_run = lm._merge(_cfg_run, {"forense": {"B": int(_p_B)}, "signal_discovery": {"B": int(_p_sdB)},
                                        "modelos": {"backtest": int(_p_bt)}, "gpu_y_avanzado": {"wheeling": {"boletos": int(_p_wb)}}})
        _hash_run = cu.config_hash(_cfg_run, _cf_run)
        st.caption(f"Huella de configuración efectiva: `{_hash_run[:16]}…` · modelos elegidos en la barra lateral: "
                   f"{len(_cfg_run['modelos']['conjunto']) if isinstance(_cfg_run['modelos']['conjunto'], list) else _cfg_run['modelos']['conjunto']}")
    except ValueError as e:
        st.error(f"Parámetros inválidos: {e}")
        _cfg_run = _cf_run = _hash_run = None

    # ---- 3. Ejecución en segundo plano ---------------------------------------------------------------
    st.subheader("3 · Ejecutar en segundo plano (con progreso persistente)")
    _huella = cc.huella_datos(cfg["data_dir"], _jcc) if _jcc else None
    _acc_sel = list(acc.PIPELINE)
    st.caption("Pasos del pipeline completo: " + " → ".join(dict(acc.ACCIONES).get(a, a) for a in _acc_sel))
    _usar_cache = st.checkbox("Reutilizar resultado en caché si datos (SHA-256) y configuración no cambiaron", value=True, key="cc_cache")
    _ok_cc = st.checkbox("Entiendo que el pipeline completo puede tardar horas; seguirá corriendo si cambio de pestaña", key="cc_ok")

    def _ctx_bg(cfg_x):
        return {"coberturas": lambda js, rid=None: wh.correr_todas(
            js, rid or audit_db.ultimo_run_id(DB) or ("manual-" + audit_db.nuevo_run_id()), DB, cfg_x,
            *_insumos_coberturas(js), GESTOR, lambda fr, msg: None)}

    def _lanzar_bg(cfg_l, cfg_f, juegos, titulo, nota=""):
        rid_bg = "BG-" + audit_db.nuevo_run_id()
        acc_pasos_bg = list(_acc_sel)
        hash_x = cu.config_hash(cfg_l, cfg_f)
        huella_x = cc.huella_datos(cfg_l["data_dir"], juegos)

        def tarea(prog, log):
            out = acc.ejecutar_pipeline(cfg_l, juegos, tuple(acc_pasos_bg), prog, log, _ctx_bg(cfg_l))
            rid = (out.get("reentrenar") or {}).get("run_id")
            if rid:
                cc.registrar_config_run(DB, rid, cfg_l, cfg_f, juegos, metodo="pipeline",
                                        concurso_corte_train=cc.corte_de_run(DB, rid), nota=nota, origen="UI")
            res = {a: x["estado"] for a, x in out.items()}
            if huella_x:
                cc.cache_put(DB, "pipeline:" + ",".join(sorted(juegos)), huella_x, hash_x, {"run_id": rid, "estados": res})
            return res
        cc.lanzar_en_segundo_plano(DB, rid_bg, titulo, tarea)
        return rid_bg

    if st.button("🚀 Ejecutar pipeline completo en segundo plano", key="cc_run", disabled=not (_ok_cc and _cfg_run and _jcc)):
        _hit = cc.cache_get(DB, "pipeline:" + ",".join(sorted(_jcc)), _huella, _hash_run) if (_usar_cache and _huella) else None
        if _hit:
            st.success(f"Caché: datos y configuración idénticos a la corrida {_hit['resumen'].get('run_id')} ({_hit['ts']}). No se recalcula.")
        else:
            st.session_state["cc_ultimo_bg"] = _lanzar_bg(_cfg_run, _cf_run, list(_jcc), "Pipeline completo (Centro de Control)")
            st.info(f"Corrida lanzada: {st.session_state['cc_ultimo_bg']}")
    cc.marcar_huerfanos(DB)
    st.button("🔄 Actualizar progreso", key="cc_refresh")
    _prog = cc.leer_progreso(DB, limite=8)
    for _r in _prog:
        st.progress(float(_r["fraccion"] or 0.0), text=f"{_r['run_id']} · {_r['estado']} · {_r['mensaje'] or ''}")
        if _r["estado"] == "ERROR":
            st.error((_r["error"] or "")[-600:])
    if not _prog:
        st.caption("Aún no hay corridas en segundo plano registradas.")

    # ---- 4. Lock & Seal ------------------------------------------------------------------------------
    st.subheader("4 · Sellar Pronóstico Pre-Sorteo (Lock & Seal Ex-Ante)")
    st.caption("Se calcula SHA-256 del pronóstico + marca de tiempo UTC + huellas de datos y configuración. Se rechaza sellar un concurso "
               "que ya está en el CSV. La hora es la del equipo: para valor probatorio externo, publica el hash en un servicio de "
               "sellado de tiempo o repositorio público.")
    _js = st.selectbox("Juego a sellar", list(gs.GAMES), index=0, key="cc_sel_juego")
    _ult = cc.ultimo_concurso_csv(cfg["data_dir"], _js)
    _obj = st.number_input("Concurso objetivo", 1, 10 ** 7, int((_ult or 0) + 1), 1, key="cc_sel_obj")
    _fuente = st.selectbox("Origen de los boletos", ["Última predicción principal", "Última cobertura (Capa 5)", "Manual"], index=0, key="cc_sel_fuente")
    _manual = st.text_input("Boletos manuales (números separados por espacio; boletos separados por ;)", value="", key="cc_sel_manual") if _fuente == "Manual" else ""
    if st.button("🔒 Sellar Pronóstico Pre-Sorteo (Lock & Seal Ex-Ante)", key="cc_sellar"):
        try:
            if _fuente == "Manual":
                _bol = [[int(x) for x in t.split()] for t in _manual.split(";") if t.strip()]
            elif _fuente == "Última cobertura (Capa 5)":
                _c5 = audit_db.leer_capa5(None, _js, DB)
                _bol = [json.loads(x) for x in _c5["boleto_json"]] if len(_c5) else []
                if len(_c5):
                    _bol = [json.loads(x) for x in _c5[_c5["run_id"] == _c5["run_id"].iloc[-1]]["boleto_json"]]
            else:
                _um = audit_db.obtener_ultima_ejecucion_completa(DB, [_js], cfg["salida_dir"], cfg["data_dir"])
                _pp = (_um.get("juegos", {}).get(_js, {}) or {}).get("prediccion_principal")
                _bol = [_pp] if _pp else []
                if not _bol:                                     # respaldo: predicción de producción pendiente para ese concurso
                    for _pr in reversed(audit_db.predicciones_juego(_js, False, DB)):
                        if _pr["concurso_objetivo"] == int(_obj) and _pr["estado"] == "pendiente" and _pr.get("ticket_json"):
                            _tk = json.loads(_pr["ticket_json"])
                            if isinstance(_tk, list) and _tk and isinstance(_tk[0], list):
                                _bol = _tk
                            elif isinstance(_tk, list) and _tk:
                                _bol = [_tk]
                            break
            if not _bol:
                st.error(f"{_js} no tiene boletos en «{_fuente}»: su paso «Capa 4 · Predicción» aún no se ha corrido para ese juego. "
                         f"Corre «Reentrenar» para {_js} (Tablero Maestro), genera su cobertura, o elige «Manual».")
            else:
                _s = cc.sellar_pronostico(DB, _js, int(_obj), _bol, cfg["data_dir"], config_hash=_hash_run or "", seed=int(cfg["seed"]),
                                          metodo=_fuente, run_id=str(audit_db.ultimo_run_id(DB) or ""))
                st.success(f"Sellado {_s['sello_id']} · UTC {_s['ts_utc']}")
                st.code(_s["sha256"])
        except Exception as e:
            st.error(f"No se selló: {e}")
    if st.button("✅ Evaluar sellos con resultados ya publicados", key="cc_eval_sellos"):
        _ev = cc.evaluar_sellos_pendientes(DB, cfg["data_dir"])
        st.info(f"Evaluados: {len(_ev['evaluados'])}" + (f" · errores: {_ev['errores']}" if _ev["errores"] else ""))

    # ---- 5. Histórico: sellos con aciertos en verde + repetición exacta ----------------------------------
    st.subheader("5 · Histórico de pronósticos sellados (aciertos en verde) y repetición exacta")
    _hist = cc.historial_sellos(DB)
    if not _hist:
        st.caption("Aún no hay pronósticos sellados.")
    for _h in _hist[:30]:
        _tit = f"{_h['juego']} · concurso {_h['concurso_objetivo']} · {_h['estado']} · {_h['sello_id']}"
        with st.expander(_tit):
            st.caption(f"UTC {_h['ts_utc']} · método {_h['metodo']} · run {_h['run_id']} · SHA-256 `{_h['sha256']}`")
            _vv = cc.verificar_sello(DB, _h["sello_id"])
            (st.success if _vv["ok"] else st.error)("Integridad del sello: " + ("verificada" if _vv["ok"] else "NO coincide el hash"))
            for _i, _b in enumerate(_h["boletos"]):
                _m = cc.mascara_aciertos(_h["juego"], _b, _h["resultado"]) if _h["resultado"] else None
                if _h["juego"] == "Gana-Gato":
                    mostrar_boleto("Gana-Gato", _b, _m)
                else:
                    st.markdown(_boleto_html(_b, _m) + (f" &nbsp; **{_h['aciertos'][_i]} aciertos**" if _h["aciertos"] else ""), unsafe_allow_html=True)
            if _h["resultado"]:
                st.caption("Resultado oficial: " + " ".join(map(str, _h["resultado"])))
    _runs_cfg = audit_db.leer_tabla("config_runs", DB)
    if len(_runs_cfg):
        st.dataframe(_runs_cfg[["run_id", "ts", "origen", "juegos", "metodo", "seed", "config_hash", "concurso_corte_train"]].tail(15))
        _rid_rep = st.selectbox("Corrida a repetir", list(_runs_cfg["run_id"][::-1]), index=0, key="cc_rep_sel")
        if st.button("🔁 Repetir con configuración y semilla exactas", key="cc_rep"):
            _rp = cc.reproducir_config(DB, _rid_rep)
            if _rp is None:
                st.error("Corrida no encontrada.")
            else:
                if _rp["datos_cambiaron"]:
                    st.warning("Los CSV de " + ", ".join(_rp["datos_cambiaron"]) + " cambiaron desde esa corrida: misma configuración y semilla, "
                               "pero datos distintos (se reportará como repetición, no como reproducción bit a bit).")
                st.session_state["cc_ultimo_bg"] = _lanzar_bg(_rp["cfg_l"], _rp["cfg_f"], _rp["juegos"], f"Repetición de {_rid_rep}",
                                                              nota=f"repetición exacta de {_rid_rep}")
                st.info(f"Repetición lanzada: {st.session_state['cc_ultimo_bg']}")
    else:
        st.caption("Aún no hay corridas con configuración registrada desde el Centro de Control.")

    # ---- 6. Modo sintético --------------------------------------------------------------------------
    st.subheader("6 · Modo sintético (verdad conocida; no toca datos reales ni el Tablero)")
    _es = st.selectbox("Escenario", ["salto", "deriva", "burbuja", "solo_marginal", "nulo"], index=0, key="cc_sint_esc")
    _Bs = st.number_input("B (Monte Carlo)", 20, 2000, 99, 10, key="cc_sint_B")
    if st.button("🧪 Correr cadena de detección sintética", key="cc_sint"):
        try:
            _rs = cc.pipeline_sintetico(_es, "Chispazo", N=600, seed=int(_p_seed), B=int(_Bs), alpha=float(_p_alpha))
            (st.success if _rs["coincide"] else st.warning)(
                f"Esperado detectar: {_rs['esperado_detectar']} · Detectó: {_rs['detecto']} · coincide: {_rs['coincide']}")
            if _rs["sin_resolucion"]:
                st.warning(f"B={_rs['B']} no alcanza resolución: p mínimo {_rs['p_minimo_alcanzable']:.3f} ≥ alpha. Sube B.")
            st.json(_rs)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")

    # ---- 7. Coberturas ------------------------------------------------------------------------------
    st.subheader("7 · Coberturas (wheeling) de todos los juegos")
    st.caption("Gana-Gato se muestra con su mapeo de cuadrantes 1..8 y mini-cuadrícula 3×3; Tris y Gana-Gato (posicionales) usan "
               "boletos distintos por muestreo, no wheeling.")
    if st.button("🎯 Generar todas las coberturas (7 juegos)", key="cc_cob"):
        correr_todas_coberturas(list(gs.GAMES))
    mostrar_resultado_coberturas()

# ----------------------------------------------------------------------------------------------
# Barra lateral: estado global (se dibuja al final para reflejar lo ocurrido en esta misma pasada)
# ----------------------------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Estado global")
    if ORIGEN_RES == "sesion":
        st.success(f"Sesión actual · run_id {RUN_ACTIVO}")
    elif ORIGEN_RES == "guardada":
        st.warning(f"Última auditoría guardada · run_id {RUN_ACTIVO}")
        st.caption(f"Fecha: {FECHA_RES}")
    else:
        st.info("Sin auditoría cargada")
    for e in estados or []:
        gate = None
        bt_e = ((RES or {}).get(e["juego"]) or {}).get("backtest")
        if bt_e is not None:
            gate = bt_e.get("gate")
        else:
            gp = audit_db.predicciones_juego(e["juego"], False, DB)
            gate = gp[-1]["gate"] if gp else None
        st.caption(f"**{e['juego']}** · último sorteo: {e.get('ultima_fecha') or '—'} "
                   f"(#{e.get('ultimo_concurso') or '—'}) · Honesty Gate: "
                   f"{'ABIERTA' if gate == 'ABIERTA' else ('CERRADA' if gate else 'sin datos')}")
