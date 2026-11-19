#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
black_box.py - "Caja negra" de las corridas largas: registra POR QUÉ terminó (o murió) una corrida y cuánto usaba de
CPU, RAM, GPU, VRAM, temperatura, etc. justo antes.

Qué deja, en monitor/<run_id>/:
  eventos.log   texto legible, un evento por línea (inicio, etapas, advertencias, causa de fin). Se vacía a disco en
                cada línea (flush + fsync), así que sobrevive a un corte de energía.
  recursos.csv  una fila cada `intervalo_s` segundos: CPU, RAM, swap, RAM/hilos del proceso, GPU (uso, VRAM, temperatura,
                potencia, motivos de limitación), disco libre, etapa y avance.
  estado.json   último latido + estado de la corrida ('fin' ausente = murió sin avisar).
  fatal.txt     volcado de Python (faulthandler) si el proceso se estrella por una falla nativa (CUDA, DLL, segfault).
  autopsia.txt  diagnóstico de las corridas que no registraron su fin (muerte súbita): últimos recursos, eventos de
                Windows (suspensión, reinicio, cierre de sesión, reinicio del driver de la GPU, memoria agotada) y causas
                probables ordenadas.
Motivos de fin que distingue: terminó bien, Ctrl+C, SIGTERM/SIGBREAK, ventana de consola cerrada / cierre de sesión /
apagado (Windows), excepción (con traza), RAM agotada, VRAM agotada, Streamlit detuvo el script (recarga, widget tocado,
pestaña cerrada o perdida) y salida sin finalizar. Pausas largas entre latidos = suspensión/hibernación o proceso
congelado (p. ej. un clic en la consola de Windows con "Modo de edición rápida").
Límites honestos: un `kill -9`/Administrador de tareas, un apagón o una pantalla azul no dejan ejecutar código: ahí solo
queda la autopsia de la corrida siguiente (último latido + registro de eventos de Windows). La temperatura de CPU en
Windows no está disponible sin LibreHardwareMonitor/HWiNFO: aquí se registra la de la GPU.
"""
import atexit
import csv
import faulthandler
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone

try:
    import psutil
except Exception:                                                     # pragma: no cover
    psutil = None

ACTIVA = None                         # caja negra en uso (para etapa() desde cualquier módulo)
UMBRALES_DEFECTO = {"ram_pct": 92.0, "vram_pct": 95.0, "temp_gpu": 83.0, "disco_libre_gb": 2.0}
COLUMNAS = ["ts", "t_s", "cpu_pct", "ram_pct", "ram_usada_gb", "swap_pct", "proc_rss_gb", "proc_hilos", "proc_cpu_pct",
            "gpu_uso_pct", "vram_usada_mb", "vram_total_mb", "vram_pct", "gpu_temp_c", "gpu_potencia_w",
            "gpu_limitacion", "disco_libre_gb", "sesion_streamlit", "etapa", "avance_pct"]
EXC_STREAMLIT = ("StopException", "RerunException", "ScriptControlException", "ScriptRunnerStopped")


def _ahora():
    return datetime.now().isoformat(timespec="seconds")


def _atomico(ruta, texto):
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(texto)
    os.replace(tmp, ruta)


# ----------------------------------------------------------------------------------------------
# Sensores
# ----------------------------------------------------------------------------------------------
def _nvidia_smi():
    """(uso%, vram_usada_MB, vram_total_MB, temp_C, potencia_W, limitación) o None si no hay nvidia-smi."""
    consultas = ["temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks_throttle_reasons.active",
                 "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks_event_reasons.active",
                 "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw"]
    for q in consultas:
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=6)
        except Exception:
            return None
        if r.returncode == 0 and r.stdout.strip():
            p = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]

            def f(i):
                try:
                    return float(p[i])
                except Exception:
                    return None
            lim = p[5] if len(p) > 5 else ""
            return f(1), f(2), f(3), f(0), f(4), lim
    return None


def _limitacion_texto(hexa):
    """Máscara de motivos de limitación de la GPU (clocks_throttle_reasons.active) -> texto."""
    try:
        v = int(str(hexa), 16)
    except Exception:
        return str(hexa or "")
    nombres = {0x1: "GPU inactiva", 0x2: "relojes por aplicación", 0x4: "límite de potencia (SW)",
               0x8: "TÉRMICA por hardware", 0x20: "límite de potencia SW", 0x40: "TÉRMICA por software",
               0x80: "freno de potencia"}
    act = [n for b, n in nombres.items() if v & b and b not in (0x1, 0x2)]
    return "; ".join(act)


def muestrear(sesion_activa=None):
    """Una lectura de todos los sensores disponibles (dict con las claves de COLUMNAS; None si no se pudo leer)."""
    m = {k: None for k in COLUMNAS}
    if psutil is not None:
        try:
            m["cpu_pct"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            m["ram_pct"], m["ram_usada_gb"] = vm.percent, round((vm.total - vm.available) / 2 ** 30, 2)
            m["swap_pct"] = psutil.swap_memory().percent
            p = psutil.Process()
            m["proc_rss_gb"] = round(p.memory_info().rss / 2 ** 30, 3)
            m["proc_hilos"] = p.num_threads()
            m["proc_cpu_pct"] = p.cpu_percent(interval=None)
            m["disco_libre_gb"] = round(psutil.disk_usage(os.path.abspath(os.sep)).free / 2 ** 30, 1)
        except Exception:
            pass
    g = _nvidia_smi()
    if g:
        uso, usada, total, temp, pot, lim = g
        m.update({"gpu_uso_pct": uso, "vram_usada_mb": usada, "vram_total_mb": total, "gpu_temp_c": temp,
                  "gpu_potencia_w": pot, "gpu_limitacion": _limitacion_texto(lim)})
        if usada is not None and total:
            m["vram_pct"] = round(100.0 * usada / total, 1)
    m["sesion_streamlit"] = sesion_activa
    return m


def desactivar_quickedit():
    """Windows: el 'Modo de edición rápida' PAUSA el proceso al hacer clic en la consola hasta pulsar Enter. Lo apaga."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)                           # STD_INPUT_HANDLE
        modo = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(modo)):
            return False
        nuevo = (modo.value & ~0x0040) | 0x0080          # sin ENABLE_QUICK_EDIT_MODE, con ENABLE_EXTENDED_FLAGS
        return bool(k.SetConsoleMode(h, nuevo))
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------
# Caja negra
# ----------------------------------------------------------------------------------------------
class CajaNegra:
    def __init__(self, carpeta="monitor", run_id=None, intervalo_s=30.0, umbrales=None, mostrar=True,
                 signals=True, quickedit_off=True):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(carpeta, self.run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.intervalo = float(intervalo_s)
        self.umbrales = {**UMBRALES_DEFECTO, **(umbrales or {})}
        self.mostrar = mostrar
        self.usar_signals = signals
        self.quickedit_off = quickedit_off
        self.t0 = time.time()
        self.etapa_actual, self.avance = "", None
        self.finalizada = False
        self._lock = threading.RLock()
        self._parar = threading.Event()
        self._hilo = None
        self._ultimo_latido = time.time()
        self._avisos = {}
        self._ctx_sid = None
        self._csv = None
        self._fatal = None
        self._previos = {}                 # ganchos que se restauran al finalizar
        self._cb_consola = None

    # ---- eventos -------------------------------------------------------------------------------
    def evento(self, nivel, texto):
        linea = f"{_ahora()} [{nivel}] {texto}"
        with self._lock:
            try:
                with open(os.path.join(self.dir, "eventos.log"), "a", encoding="utf-8") as f:
                    f.write(linea + "\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError:
                        pass
            except OSError:
                pass
        if self.mostrar and nivel in ("AVISO", "FIN", "ERROR"):
            print(f"[caja negra] {linea}", flush=True)

    def etapa(self, nombre, avance=None, registrar=True):
        """registrar=False actualiza estado.json (etapa/avance) sin escribir una línea en eventos.log."""
        self.etapa_actual = nombre
        if avance is not None:
            self.avance = round(100 * float(avance), 1)
        if registrar:
            self.evento("ETAPA", f"{nombre}" + (f" ({self.avance}%)" if self.avance is not None else ""))

    # ---- arranque / latido ----------------------------------------------------------------------
    def iniciar(self, contexto=None):
        meta = {"run_id": self.run_id, "inicio": _ahora(), "pid": os.getpid(), "python": sys.version.split()[0],
                "so": platform.platform(), "equipo": platform.node(), "cwd": os.getcwd(), "argv": sys.argv,
                "streamlit": "streamlit" in sys.modules, "hilo_principal": threading.current_thread() is threading.main_thread(),
                "psutil": psutil is not None, "contexto": contexto or {}}
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            c = get_script_run_ctx()
            self._ctx_sid = getattr(c, "session_id", None)
            meta["streamlit_session"] = self._ctx_sid
        except Exception:
            pass
        _atomico(os.path.join(self.dir, "meta.json"), json.dumps(meta, indent=1, default=str))
        self.evento("INICIO", f"pid={os.getpid()} python={meta['python']} {meta['so']} streamlit={meta['streamlit']}"
                              f" hilo_principal={meta['hilo_principal']}")
        if self.quickedit_off and desactivar_quickedit():
            self.evento("INFO", "Modo de edición rápida de la consola desactivado (un clic ya no pausa el proceso)")
        try:
            self._fatal = open(os.path.join(self.dir, "fatal.txt"), "w")
            faulthandler.enable(file=self._fatal, all_threads=True)
        except Exception:
            self._fatal = None
        self._csv = open(os.path.join(self.dir, "recursos.csv"), "w", newline="", encoding="utf-8")
        csv.writer(self._csv).writerow(COLUMNAS)
        self._csv.flush()
        self._instalar_ganchos()
        if psutil is not None:
            psutil.cpu_percent(interval=None)
        self._latido()
        self._hilo = threading.Thread(target=self._bucle, name="caja-negra", daemon=True)
        self._hilo.start()
        return self

    def _sesion_activa(self):
        if not self._ctx_sid:
            return None
        try:
            from streamlit.runtime import get_instance
            return bool(get_instance().is_active_session(self._ctx_sid))
        except Exception:
            return None

    def _bucle(self):
        while not self._parar.wait(self.intervalo):
            try:
                self._latido()
            except Exception as e:                                 # pragma: no cover
                self.evento("ERROR", f"fallo del latido: {type(e).__name__}: {e}")

    def _latido(self):
        ahora = time.time()
        hueco = ahora - self._ultimo_latido
        if hueco > 3 * self.intervalo + 5 and self._ultimo_latido != self.t0:
            self.evento("AVISO", f"PAUSA de {hueco:.0f} s sin latidos (esperado cada {self.intervalo:.0f} s): el equipo "
                                 f"pasó a suspensión/hibernación o el proceso estuvo congelado (clic en la consola de Windows, "
                                 f"ventana minimizada con ahorro de energía, disco/antivirus bloqueando)")
        self._ultimo_latido = ahora
        sid = self._sesion_activa()
        m = muestrear(sid)
        m["ts"], m["t_s"] = _ahora(), round(ahora - self.t0, 1)
        m["etapa"], m["avance_pct"] = self.etapa_actual, self.avance
        if self._csv is not None:
            csv.writer(self._csv).writerow([m.get(c) for c in COLUMNAS])
            self._csv.flush()
        _atomico(os.path.join(self.dir, "estado.json"), json.dumps({"ultimo_latido": m, "fin": None}, default=str))
        self._avisar(m)

    def _avisar(self, m):
        u = self.umbrales
        reglas = [("ram", m.get("ram_pct"), u["ram_pct"], ">=", "RAM del sistema al {v:.0f}%: riesgo de que Windows cierre procesos"),
                  ("vram", m.get("vram_pct"), u["vram_pct"], ">=", "VRAM al {v:.0f}%: riesgo de 'CUDA out of memory'"),
                  ("temp", m.get("gpu_temp_c"), u["temp_gpu"], ">=", "GPU a {v:.0f} °C: riesgo de limitación térmica"),
                  ("disco", m.get("disco_libre_gb"), u["disco_libre_gb"], "<=", "Disco con solo {v:.1f} GB libres")]
        for clave, v, lim, op, msg in reglas:
            if v is None:
                continue
            mal = v >= lim if op == ">=" else v <= lim
            if mal and time.time() - self._avisos.get(clave, 0) > 300:
                self._avisos[clave] = time.time()
                self.evento("AVISO", msg.format(v=v))
        if m.get("gpu_limitacion"):
            if time.time() - self._avisos.get("lim", 0) > 300:
                self._avisos["lim"] = time.time()
                self.evento("AVISO", f"GPU limitada por: {m['gpu_limitacion']}")
        if m.get("sesion_streamlit") is False and not self._avisos.get("sesion"):
            self._avisos["sesion"] = time.time()
            self.evento("AVISO", "La sesión del navegador (Streamlit) ya NO está activa: se cerró/recargó/perdió la pestaña; "
                                 "el script se detendrá en la siguiente actualización de la interfaz")

    # ---- ganchos de salida ------------------------------------------------------------------------
    def _instalar_ganchos(self):
        atexit.register(self._al_salir)
        previa = sys.excepthook
        self._previos["excepthook"] = (sys.excepthook, None)

        def eh(tipo, val, tb):
            if not self.finalizada:
                self.finalizar(*self._clasificar(val))
            previa(tipo, val, tb)
        sys.excepthook = eh
        self._previos["eh"] = eh
        prev_hilo = getattr(threading, "excepthook", None)
        if prev_hilo:
            self._previos["threading"] = prev_hilo
            def th(args):
                self.evento("ERROR", f"excepción no capturada en el hilo {getattr(args.thread, 'name', '?')}: "
                                     f"{args.exc_type.__name__}: {args.exc_value}")
                prev_hilo(args)
            threading.excepthook = th
            self._previos["th"] = th
        if not self.usar_signals:
            return
        for nombre, motivo in (("SIGINT", "Ctrl+C (el usuario interrumpió)"), ("SIGTERM", "SIGTERM (cierre pedido por el sistema o un proceso)"),
                               ("SIGBREAK", "Ctrl+Break / cierre de la ventana de consola"), ("SIGHUP", "SIGHUP (terminal cerrada)")):
            sig = getattr(signal, nombre, None)
            if sig is None:
                continue
            try:
                anterior = signal.getsignal(sig)

                def h(num, marco, motivo=motivo, anterior=anterior):
                    self.finalizar(motivo, "señal recibida")
                    if callable(anterior):
                        anterior(num, marco)
                    elif anterior == signal.SIG_DFL:
                        signal.signal(num, signal.SIG_DFL)
                        os.kill(os.getpid(), num)
                signal.signal(sig, h)
                self._previos.setdefault("signals", []).append((sig, anterior))
            except (ValueError, OSError):
                pass                      # no es el hilo principal (p. ej. dentro de Streamlit): no se pueden instalar
        if os.name == "nt":
            self._consola_windows()

    def _consola_windows(self):
        try:
            import ctypes
            from ctypes import wintypes
            nombres = {0: "Ctrl+C en la consola", 1: "Ctrl+Break en la consola", 2: "se CERRÓ la ventana de la consola",
                       5: "cierre de sesión de Windows", 6: "apagado de Windows"}
            Handler = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

            def cb(ev):
                if ev in nombres:
                    self.finalizar(nombres[ev], f"evento de consola {ev}")
                return False
            self._cb_consola = Handler(cb)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(self._cb_consola, True)
        except Exception:
            pass

    def _desinstalar(self):
        """Restaura los ganchos para que corridas sucesivas en el mismo proceso no los acumulen."""
        try:
            atexit.unregister(self._al_salir)
        except Exception:
            pass
        try:
            if sys.excepthook is self._previos.get("eh"):
                sys.excepthook = self._previos["excepthook"][0]
            if threading.excepthook is self._previos.get("th"):
                threading.excepthook = self._previos["threading"]
        except Exception:
            pass
        for sig, anterior in self._previos.get("signals", []):
            try:
                if signal.getsignal(sig) is not None:
                    signal.signal(sig, anterior)
            except (ValueError, OSError):
                pass
        if self._cb_consola is not None and os.name == "nt":
            try:
                import ctypes
                ctypes.windll.kernel32.SetConsoleCtrlHandler(self._cb_consola, False)
            except Exception:
                pass
        try:
            faulthandler.disable()
            if self._fatal:
                self._fatal.close()
        except Exception:
            pass

    def _al_salir(self):
        if not self.finalizada:
            self.finalizar("el intérprete terminó sin registrar el motivo (sys.exit, os._exit o cierre abrupto)", "atexit")

    @staticmethod
    def _clasificar(exc):
        """Excepción -> (motivo legible, detalle)."""
        if exc is None:
            return "terminó normalmente", ""
        nombre = type(exc).__name__
        texto = f"{nombre}: {exc}"
        if isinstance(exc, KeyboardInterrupt):
            return "Ctrl+C (el usuario interrumpió)", ""
        if isinstance(exc, MemoryError):
            return "RAM AGOTADA (MemoryError)", texto
        if "out of memory" in str(exc).lower() and "cuda" in str(exc).lower():
            return "VRAM AGOTADA (CUDA out of memory)", texto
        if nombre in EXC_STREAMLIT or type(exc).__module__.startswith("streamlit"):
            return ("Streamlit detuvo el script: el usuario recargó la página, tocó un widget, cerró la pestaña "
                    "o la sesión se perdió"), texto
        if isinstance(exc, SystemExit):
            return f"sys.exit({exc.code})", ""
        return f"EXCEPCIÓN {nombre}", "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2500:]

    # ---- fin --------------------------------------------------------------------------------------
    def finalizar(self, motivo, detalle=""):
        with self._lock:
            if self.finalizada:
                return
            self.finalizada = True
        self._parar.set()
        try:
            m = muestrear(self._sesion_activa())
        except Exception:
            m = {}
        resumen = (f"CPU {m.get('cpu_pct')}% · RAM {m.get('ram_pct')}% · VRAM {m.get('vram_pct')}% · "
                   f"GPU {m.get('gpu_temp_c')} °C · disco libre {m.get('disco_libre_gb')} GB")
        self.evento("FIN", f"{motivo} | etapa: {self.etapa_actual or '-'} | duración {time.time() - self.t0:.0f} s | {resumen}"
                           + (f"\n{detalle}" if detalle else ""))
        try:
            _atomico(os.path.join(self.dir, "estado.json"), json.dumps(
                {"ultimo_latido": m, "fin": {"ts": _ahora(), "motivo": motivo, "etapa": self.etapa_actual,
                                             "duracion_s": round(time.time() - self.t0, 1)}}, default=str))
        except OSError:
            pass
        try:
            if self._csv:
                self._csv.flush()
                self._csv.close()
        except Exception:
            pass
        self._desinstalar()

    def __enter__(self):
        global ACTIVA
        ACTIVA = self
        return self

    def __exit__(self, tipo, val, tb):
        global ACTIVA
        self.finalizar(*self._clasificar(val))
        ACTIVA = None
        return False                                   # nunca traga la excepción


def etapa(nombre, avance=None, registrar=True):
    """Registra la etapa actual en la caja negra activa (no hace nada si no hay)."""
    if ACTIVA is not None:
        try:
            ACTIVA.etapa(nombre, avance, registrar)
        except Exception:
            pass


def evento(nivel, texto):
    """Escribe un evento en la caja negra activa (no hace nada si no hay)."""
    if ACTIVA is not None:
        try:
            ACTIVA.evento(nivel, texto)
        except Exception:
            pass


def registrar_tiempo(juego, etiqueta, seg, estado="ok", n_test=None, detalle=""):
    """Historial acumulado de cuánto tarda cada modelo: <carpeta monitor>/tiempos_modelos.csv (una fila por modelo y
    corrida). Sirve para estimar duraciones futuras. No hace nada sin caja negra activa."""
    if ACTIVA is None:
        return
    try:
        ruta = os.path.join(os.path.dirname(ACTIVA.dir), "tiempos_modelos.csv")
        nuevo = not os.path.exists(ruta)
        with open(ruta, "a", encoding="utf-8", newline="") as f:
            if nuevo:
                f.write("fecha,run_id,juego,modelo,seg,estado,n_test,detalle\n")
            f.write(",".join(str(x).replace(",", ";") for x in
                             (_ahora(), ACTIVA.run_id, juego, etiqueta, round(float(seg), 1), estado,
                              n_test if n_test is not None else "", detalle)) + "\n")
    except Exception:
        pass


def desde_cfg(cfg, run_id=None):
    c = cfg.get("caja_negra", {}) or {}
    if not c.get("activar", True):
        return None
    carpeta = c.get("carpeta") or os.path.join(os.path.dirname(os.path.abspath(cfg.get("db", "x.db"))), "monitor")
    return CajaNegra(carpeta=carpeta, run_id=run_id, intervalo_s=c.get("intervalo_s", 30),
                     umbrales={"ram_pct": c.get("umbral_ram_pct", 92), "vram_pct": c.get("umbral_vram_pct", 95),
                               "temp_gpu": c.get("umbral_temp_gpu", 83)}, quickedit_off=c.get("quickedit_off", True))


# ----------------------------------------------------------------------------------------------
# Autopsia de corridas que murieron sin registrar su fin
# ----------------------------------------------------------------------------------------------
PROVEEDORES_EVENTOS = {
    ("Microsoft-Windows-Kernel-Power", 41): ("fuerte", "REINICIO INESPERADO del equipo (apagón, congelamiento, pantalla azul, sobrecalentamiento)"),
    ("Microsoft-Windows-Kernel-Power", 42): ("fuerte", "el equipo ENTRÓ EN SUSPENSIÓN"),
    ("Microsoft-Windows-Kernel-Power", 506): ("fuerte", "suspensión moderna (Modern Standby): el equipo 'durmió' con la pantalla apagada"),
    ("Microsoft-Windows-Kernel-Power", 107): ("media", "el equipo reanudó de la suspensión"),
    ("User32", 1074): ("fuerte", "apagado/reinicio/cierre de sesión iniciado por el usuario o por Windows Update"),
    ("EventLog", 6008): ("fuerte", "apagado anterior inesperado"),
    ("Display", 4101): ("fuerte", "el driver de la GPU dejó de responder y se REINICIÓ (TDR)"),
    ("nvlddmkm", 13): ("fuerte", "error de la GPU NVIDIA (driver)"),
    ("nvlddmkm", 14): ("fuerte", "error de la GPU NVIDIA (driver)"),
    ("Microsoft-Windows-Resource-Exhaustion-Detector", 2004): ("fuerte", "Windows detectó MEMORIA VIRTUAL AGOTADA y cerró programas"),
    ("Application Error", 1000): ("fuerte", "falla de una aplicación (¿python.exe?): módulo defectuoso en el mensaje"),
    ("Windows Error Reporting", 1001): ("media", "informe de errores de Windows"),
    ("Application Hang", 1002): ("fuerte", "una aplicación dejó de responder y se cerró"),
}


def _utc(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def parsear_eventos_xml(xml_texto):
    """Lista de (hora_local_iso, proveedor, id, mensaje) a partir de la salida XML de `wevtutil qe /f:xml`."""
    import re
    import xml.etree.ElementTree as ET
    out = []
    for bloque in re.findall(r"<Event .*?</Event>", xml_texto, flags=re.S):
        try:
            r = ET.fromstring(bloque)
            ns = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}
            sysx = r.find("e:System", ns)
            prov = sysx.find("e:Provider", ns).get("Name")
            eid = int(sysx.find("e:EventID", ns).text)
            t = sysx.find("e:TimeCreated", ns).get("SystemTime")
            datos = " ".join((d.text or "") for d in r.iter("{http://schemas.microsoft.com/win/2004/08/events/event}Data"))
            out.append((t, prov, eid, datos[:300]))
        except Exception:
            continue
    return out


def eventos_windows(desde, hasta):
    """Eventos relevantes del registro de Windows entre dos datetimes (solo en Windows; si no, lista vacía)."""
    if os.name != "nt":
        return []
    d, h = _utc(desde.astimezone()), _utc(hasta.astimezone())
    res = []
    for canal in ("System", "Application"):
        q = f"*[System[TimeCreated[@SystemTime>='{d}' and @SystemTime<='{h}']]]"
        try:
            r = subprocess.run(["wevtutil", "qe", canal, f"/q:{q}", "/f:xml", "/c:400", "/rd:false"],
                               capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace")
        except Exception:
            continue
        for t, prov, eid, dat in parsear_eventos_xml(r.stdout or ""):
            clave = (prov, eid)
            if clave in PROVEEDORES_EVENTOS and (canal == "System" or "python" in dat.lower() or "streamlit" in dat.lower()):
                res.append((t, prov, eid, dat))
    return sorted(res)


def causas_probables(ultimo, umbrales=None, eventos=None, hueco_s=None):
    """Ordena causas probables de una muerte súbita a partir del último latido, eventos de Windows y huecos."""
    u = {**UMBRALES_DEFECTO, **(umbrales or {})}
    c = []
    for t, prov, eid, dat in (eventos or []):
        nivel, txt = PROVEEDORES_EVENTOS[(prov, eid)]
        c.append((0 if nivel == "fuerte" else 2, f"[{t}] {txt} (evento {prov} {eid})"))
    g = lambda k: (ultimo or {}).get(k)
    if g("ram_pct") is not None and g("ram_pct") >= u["ram_pct"]:
        c.append((1, f"RAM del sistema al {g('ram_pct')}% en el último latido: probable cierre por falta de memoria"))
    if g("swap_pct") is not None and g("swap_pct") >= 90:
        c.append((1, f"archivo de paginación al {g('swap_pct')}%"))
    if g("vram_pct") is not None and g("vram_pct") >= 97:
        c.append((1, f"VRAM al {g('vram_pct')}% en el último latido: probable 'CUDA out of memory'"))
    if g("gpu_temp_c") is not None and g("gpu_temp_c") >= 88:
        c.append((1, f"GPU a {g('gpu_temp_c')} °C: probable apagado/limitación térmica"))
    if g("gpu_limitacion"):
        c.append((2, f"la GPU estaba limitada por: {g('gpu_limitacion')}"))
    if g("disco_libre_gb") is not None and g("disco_libre_gb") <= u["disco_libre_gb"]:
        c.append((1, f"disco casi lleno ({g('disco_libre_gb')} GB libres)"))
    if g("sesion_streamlit") is False:
        c.append((0, "la sesión del navegador (Streamlit) ya estaba inactiva: la pestaña se cerró/recargó/perdió"))
    if hueco_s and hueco_s > 120:
        c.append((2, f"hubo un hueco de {hueco_s:.0f} s sin latidos antes de morir (suspensión o congelamiento)"))
    c.sort(key=lambda x: x[0])
    if not c:
        c.append((3, "sin evidencia de recursos ni de eventos de Windows: cierre externo (Administrador de tareas, cierre de "
                     "la ventana, recarga de Streamlit sin sesión viva). Ejecuta desde PowerShell, no desde Streamlit"))
    return [t for _, t in c]


def _sigue_viva(dir_run, max_edad_s=900):
    """¿La corrida sigue ejecutándose? (PID existente y último latido reciente)."""
    try:
        meta = json.load(open(os.path.join(dir_run, "meta.json"), encoding="utf-8"))
        edad = time.time() - os.path.getmtime(os.path.join(dir_run, "estado.json"))
        return bool(psutil and psutil.pid_exists(int(meta["pid"])) and edad < max_edad_s)
    except Exception:
        return False


def autopsia_corrida(dir_run, con_eventos_windows=True):
    """Texto de autopsia de UNA corrida (o None si terminó registrando su fin)."""
    ruta = os.path.join(dir_run, "estado.json")
    if not os.path.exists(ruta):
        return None
    try:
        est = json.load(open(ruta, encoding="utf-8"))
    except Exception:
        return None
    if est.get("fin"):
        return None
    if _sigue_viva(dir_run):
        return None
    ult = est.get("ultimo_latido") or {}
    try:
        t_ult = datetime.fromisoformat(ult.get("ts")).astimezone()
    except Exception:
        t_ult = datetime.fromtimestamp(os.path.getmtime(ruta)).astimezone()
    ev = eventos_windows(t_ult - timedelta(minutes=2), datetime.now().astimezone()) if con_eventos_windows else []
    hueco = None
    try:
        filas = list(csv.DictReader(open(os.path.join(dir_run, "recursos.csv"), encoding="utf-8")))
        if len(filas) >= 2:
            hueco = float(filas[-1]["t_s"]) - float(filas[-2]["t_s"])
    except Exception:
        pass
    fatal = ""
    rf = os.path.join(dir_run, "fatal.txt")
    if os.path.exists(rf) and os.path.getsize(rf) > 0:
        fatal = "\nVOLCADO DE FALLA NATIVA (fatal.txt):\n" + open(rf, encoding="utf-8", errors="replace").read()[-2000:]
    lineas = [f"AUTOPSIA de {os.path.basename(dir_run)}: la corrida NO registró su fin (muerte súbita).",
              f"Último latido: {ult.get('ts')} · etapa: {ult.get('etapa')} · avance: {ult.get('avance_pct')}%",
              f"Recursos: CPU {ult.get('cpu_pct')}% · RAM {ult.get('ram_pct')}% ({ult.get('ram_usada_gb')} GB) · proceso "
              f"{ult.get('proc_rss_gb')} GB · GPU {ult.get('gpu_uso_pct')}% · VRAM {ult.get('vram_usada_mb')}/{ult.get('vram_total_mb')} MB "
              f"· {ult.get('gpu_temp_c')} °C · {ult.get('gpu_potencia_w')} W · disco libre {ult.get('disco_libre_gb')} GB",
              "Causas probables (de más a menos fuerte):"]
    lineas += [f"  {i + 1}. {t}" for i, t in enumerate(causas_probables(ult, None, ev, hueco))]
    return "\n".join(lineas) + fatal


def autopsia(carpeta="monitor", escribir=True, con_eventos_windows=True):
    """Autopsia de todas las corridas sin fin registrado. Devuelve {run_id: texto}."""
    out = {}
    if not os.path.isdir(carpeta):
        return out
    for r in sorted(os.listdir(carpeta)):
        d = os.path.join(carpeta, r)
        if not os.path.isdir(d):
            continue
        ya = os.path.join(d, "autopsia.txt")
        if os.path.exists(ya):
            continue
        t = autopsia_corrida(d, con_eventos_windows)
        if t:
            out[r] = t
            if escribir:
                _atomico(ya, t)
    return out
