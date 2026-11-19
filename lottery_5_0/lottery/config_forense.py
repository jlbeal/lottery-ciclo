#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config_forense.py - Carga, validación y documentación de config_forensic.yaml (LOTTERY 4.0).

Todo parámetro se puede cambiar desde el YAML sin tocar código. ESQUEMA define, por sección y parámetro: valor por defecto,
tipo, restricción, descripción y justificación del valor. `cargar_config_forense(ruta, perfil)` = defaults ⊕ YAML ⊕ perfil,
y valida TODO (claves desconocidas = error: evita typos silenciosos). `documentar()` genera la tabla de parámetros.
Los 5 perfiles solo cambian lo que cambia el modo de trabajo; el resto sale de los defaults.
"""
import copy
import os

PERFILES = ("DISCOVERY", "CONFIRMATORY", "PHYSICAL_FORENSICS", "DEEP_RESEARCH", "CONTINUOUS_MONITORING")


class ErrorConfig(ValueError):
    pass


# (default, tipo, restricción, descripción, justificación)
E = {
    "data_integrity": {
        "hash_sha256": (True, "bool", None, "Calcular SHA-256 de cada archivo de datos", "Detecta alteraciones posteriores"),
        "registrar_fuente": (True, "bool", None, "Guardar fuente y fecha de adquisición en SQLite", "Trazabilidad (OBJ06)"),
        "detectar_duplicados": (True, "bool", None, "Buscar concursos duplicados", "Un duplicado sesga frecuencias"),
        "detectar_faltantes": (True, "bool", None, "Buscar huecos en la numeración de concursos", "Un hueco puede ocultar sorteos"),
        "tolerancia_hueco_concursos": (0, "int", (0, 1000), "Huecos de hasta N concursos que no se reportan", "0 = estricto"),
        "separar_reconstruidos": (True, "bool", None, "Marcar datos reconstruidos y no mezclarlos con oficiales", "Regla del prompt"),
        "carpeta_evidencia": ("evidencia", "str", None, "Carpeta de evidencia audiovisual/documental original", "No se modifica nunca"),
        "exigir_hash_evidencia": (True, "bool", None, "Exigir hash para registrar evidencia", "Cadena de custodia"),
    },
    "historical_rules": {
        "archivo_reglas": ("", "str", None, "YAML con versiones de reglas aportadas por el usuario (opcional)", "El proyecto no inventa fechas"),
        "politica_mezcla": ("rechazar", "enum", ("rechazar", "avisar", "permitir"), "Qué hacer si hay sorteos de reglas previas",
                            "Mezclar universos invalida las pruebas: por defecto se rechaza"),
        "umbral_cambio_universo": (1e-9, "float", (0.0, 0.1), "P por debajo de la cual se infiere un universo menor previo", "Mismo criterio que games_spec"),
    },
    "forensic_statistics": {
        "alpha": (0.05, "float", (0.0001, 0.2), "Nivel de significancia", "Convención; la corrección múltiple lo protege"),
        "seed": (20260101, "int", (0, 2**31 - 1), "Semilla maestra", "Reproducibilidad"),
        "dispositivo": ("auto", "enum", ("auto", "cuda", "cpu", "numpy"), "Dispositivo del simulador nulo", "auto usa CUDA si existe"),
        "solo_estadisticos_primarios": (True, "bool", None, "Solo los estadísticos pre-especificados deciden", "Evita pescar entre decenas de pruebas"),
    },
    "individual_bias": {
        "activar": (True, "bool", None, "Sesgo por número/bola/posición (H01, H02)", "OBJ01"),
        "ventanas": ([15, 30, 60, 100], "list_int", (2, 5000), "Ventanas del scan temporal", "Escalas de desgaste transitorio"),
        "frac_descubrimiento": (0.6, "float", (0.3, 0.9), "Fracción inicial para descubrir; el resto es holdout", "Separar exploración y confirmación"),
        "bayes_jerarquico": (True, "bool", None, "Modelo Beta-Binomial jerárquico con encogimiento", "Regulariza hacia el uniforme"),
    },
    "pair_triple_analysis": {
        "activar": (True, "bool", None, "Dependencias entre pares/tríos (H03)", "OBJ02"),
        "trios": (True, "bool", None, "Incluir tríos", "Más costoso; activar en profundidad"),
        "trades_por_sorteo": (5, "int", (1, 100), "Intercambios curveball por sorteo (CRT de pares)", "Mezcla suficiente a márgenes fijos"),
    },
    "temporal_forensics": {
        "activar": (True, "bool", None, "Cambios de régimen y deriva (H04, H05)", "OBJ03"),
        "kernel_cpd": (True, "bool", None, "KernelCPD calibrado contra el nulo", "Cambios sin cambio de media"),
        "evt": (True, "bool", None, "Valores extremos (EVT)", "Colas e índice extremal"),
        "ising": (True, "bool", None, "Máxima entropía por pares (Ising)", "Interacciones globales"),
        "tda": (True, "bool", None, "Topología H0/H1", "Estructura de nube de ventanas"),
        "wavelet": (True, "bool", None, "Wavelets y ciclos", "Periodicidad ligada a calendario"),
        "geometria": (True, "bool", None, "Deriva Fisher-Rao", "Distancia en el símplex"),
        "monitoreo_online": (False, "bool", None, "ADWIN/Page-Hinkley por sorteo nuevo", "Útil solo en monitoreo continuo"),
        "tolerancia_sorteos": (150, "int", (1, 5000), "Coincidencia máxima entre detectores para confirmar un cambio", "Heredado de forense.change_detection"),
    },
    "extraction_order": {
        "politica": ("auto", "enum", ("auto", "deshabilitar", "exigir_archivo"), "auto detecta si hay orden físico real",
                     "Los CSV oficiales suelen traer números ordenados"),
        "archivo_orden": ("", "str", None, "CSV con el orden físico real de salida (opcional)", "Solo así se habilitan Plackett-Luce/Bradley-Terry"),
    },
    "physical_forensics": {
        "activar": (True, "bool", None, "Analizar mediciones físicas si existen", "OBJ04"),
        "archivo_mediciones": ("registros_forense/mediciones_bolas.csv", "str", None, "Mediciones por bola (masa, diámetro...)", "No se inventan: sin archivo = PENDIENTE_DE_INSTRUMENTACION"),
        "archivo_ambiente": ("registros_forense/ambiente.csv", "str", None, "Temperatura, humedad, presión... por concurso", "Condiciones ambientales"),
        "min_bolas_medidas": (8, "int", (3, 1000), "Mínimo de bolas con medición para asociar propiedades", "Con menos no hay potencia"),
        "B": (999, "int", (99, 200000), "Permutaciones de las pruebas de asociación", "p=(k+1)/(B+1)"),
    },
    "machine_registry": {
        "archivo": ("registros_forense/maquinas.csv", "str", None, "Intervalos concurso→máquina", "Sin registro no se atribuye a máquina"),
    },
    "ball_set_registry": {
        "archivo": ("registros_forense/conjuntos_bolas.csv", "str", None, "Intervalos concurso→conjunto de bolas", "Sin registro no se atribuye a conjunto"),
        "archivo_operadores": ("registros_forense/operadores.csv", "str", None, "Intervalos concurso→operador/procedimiento", "Factor operativo (H10)"),
    },
    "bias_attribution": {
        "activar": (True, "bool", None, "Atribución de anomalías a factores", "OBJ07"),
        "factores": (["sesion", "periodo", "dia_semana", "maquina", "conjunto", "operador"], "list_str", None,
                     "Factores candidatos (los sin datos se omiten con aviso)", "Lista del prompt"),
        "min_sorteos_por_nivel": (30, "int", (5, 100000), "Niveles con menos sorteos se omiten", "Evita chi² degenerado"),
        "B": (999, "int", (99, 200000), "Permutaciones (estratificadas para el efecto condicional)", "p=(k+1)/(B+1)"),
        "rechazar_confundidos": (True, "bool", None, "No atribuir si los factores no se pueden separar", "Regla crítica del prompt"),
        "max_cramer_v_confusion": (0.95, "float", (0.5, 1.0), "V de Cramér entre factores a partir de la cual se declaran confundidos", "V≈1 = un factor determina al otro"),
        "n_epocas": (4, "int", (2, 50), "Épocas históricas (tramos cronológicos) como factor", "Periodo histórico"),
    },
    "monte_carlo": {
        "B_piloto": (999, "int", (99, 10**7), "Réplicas del piloto", "Prompt: 999"),
        "B_confirmacion": (19999, "int", (999, 10**7), "Réplicas independientes de confirmación", "Prompt: 19999"),
        "B_extremo": (199999, "int", (999, 10**8), "Réplicas para casos extremos", "Prompt: 199999"),
        "umbral_piloto": (0.10, "float", (0.0, 1.0), "p del piloto por debajo del cual se confirma", "Ahorra cómputo sin perder candidatos"),
        "umbral_confirmacion": (0.001, "float", (0.0, 1.0), "p de la confirmación por debajo del cual se pasa a extremo", "Resolución 5e-6"),
        "precision_adaptativa": (True, "bool", None, "Activar el protocolo adaptativo", "Precisión donde importa"),
        "B_descubrimiento": (300, "int", (40, 100000), "B de los módulos de descubrimiento (motor, scan, módulos)", "Mínimo ≈ 12/α para BH sobre primarias"),
    },
    "multiple_testing": {
        "metodo_principal": ("BH", "enum", ("BH", "BY", "Holm", "WestfallYoung"), "Método que decide el estado", "BH controla FDR; Holm/WY el FWER"),
        "q": (0.05, "float", (0.0001, 0.5), "Nivel de FDR/FWER", "Convención"),
        "correccion_jerarquica": (True, "bool", None, "Corrección por familias de hipótesis", "Prompt: jerárquica"),
    },
    "negative_controls": {
        "activar": (True, "bool", None, "Correr el motor sobre historiales nulos", "Mide el falso positivo real"),
        "reps": (40, "int", (1, 5000), "Historiales nulos", "Con 40 el IC es amplio; 120 en profundidad"),
        "tolerancia_fwer": (0.15, "float", (0.0, 1.0), "Tasa FWER observada que dispara aviso", "Nominal 0.05 + holgura binomial"),
    },
    "power_analysis": {
        "activar": (False, "bool", None, "Medir potencia con sesgos sembrados", "Costoso; activar en confirmación/profundidad"),
        "efectos": ([1.25, 1.5, 2.0], "list_float", (1.0, 50.0), "Multiplicadores de probabilidad de una bola", "Leve, moderado, fuerte"),
        "reps": (20, "int", (3, 2000), "Réplicas por efecto", "Error binomial ≈ 0.1"),
        "potencia_objetivo": (0.8, "float", (0.5, 0.999), "Potencia deseada", "Convención"),
    },
    "draw_integrity": {
        "registrar_cadena_custodia": (True, "bool", None, "Registrar eventos de evidencia en SQLite", "OBJ06"),
        "exigir_evidencia_audiovisual": (False, "bool", None, "Marcar como incompleto si falta evidencia de un sorteo auditado", "No hay video por defecto"),
        "cruzar_fuentes": (False, "bool", None, "Comparar contra una segunda fuente si se aporta", "OBJ06"),
    },
    "reporting": {
        "carpeta": ("resultados/forense_4_0", "str", None, "Dónde se guardan los informes", "Reproducibles"),
        "formatos": (["md", "json"], "list_str", None, "Formatos de salida", "md legible, json máquina"),
        "incluir_limitaciones": (True, "bool", None, "Sección de limitaciones y datos necesarios", "Obligatoria"),
        "prohibir_lenguaje_fraude": (True, "bool", None, "Bloquear afirmaciones de fraude/manipulación", "Regla crítica"),
    },
}

SECCIONES = tuple(E)

_PERFIL = {
    "DISCOVERY": {"monte_carlo": {"precision_adaptativa": False, "B_descubrimiento": 300},
                  "negative_controls": {"reps": 40}, "power_analysis": {"activar": False},
                  "physical_forensics": {"activar": False}},
    "CONFIRMATORY": {"monte_carlo": {"precision_adaptativa": True, "B_descubrimiento": 700},
                     "negative_controls": {"reps": 80}, "power_analysis": {"activar": True},
                     "physical_forensics": {"activar": False}},
    "PHYSICAL_FORENSICS": {"monte_carlo": {"precision_adaptativa": True, "B_descubrimiento": 700},
                           "physical_forensics": {"activar": True}, "bias_attribution": {"activar": True},
                           "draw_integrity": {"exigir_evidencia_audiovisual": True}},
    "DEEP_RESEARCH": {"monte_carlo": {"precision_adaptativa": True, "B_descubrimiento": 700},
                      "negative_controls": {"reps": 120}, "power_analysis": {"activar": True, "reps": 30},
                      "pair_triple_analysis": {"trios": True}, "physical_forensics": {"activar": True},
                      "temporal_forensics": {"monitoreo_online": True}},
    "CONTINUOUS_MONITORING": {"monte_carlo": {"precision_adaptativa": False, "B_descubrimiento": 300},
                              "temporal_forensics": {"monitoreo_online": True, "tda": False, "kernel_cpd": False},
                              "negative_controls": {"activar": False}, "power_analysis": {"activar": False},
                              "physical_forensics": {"activar": False}},
}


def defectos():
    return {s: {k: copy.deepcopy(v[0]) for k, v in ps.items()} for s, ps in E.items()}


def _chk(sec, k, val, spec, err):
    d, tipo, rest = spec[0], spec[1], spec[2]
    ruta = f"{sec}.{k}"
    ok = True
    if tipo == "bool":
        ok = isinstance(val, bool)
    elif tipo == "int":
        ok = isinstance(val, int) and not isinstance(val, bool)
    elif tipo == "float":
        ok = isinstance(val, (int, float)) and not isinstance(val, bool)
    elif tipo == "str":
        ok = isinstance(val, str)
    elif tipo == "enum":
        ok = val in rest
        if not ok:
            err.append(f"{ruta}={val!r}: debe ser uno de {list(rest)}")
            return
    elif tipo in ("list_int", "list_float", "list_str"):
        ok = isinstance(val, list) and all(isinstance(x, (int, float, str)) and not isinstance(x, bool) for x in val)
        if ok and tipo == "list_int":
            ok = all(isinstance(x, int) for x in val)
        if ok and tipo == "list_str":
            ok = all(isinstance(x, str) for x in val)
    if not ok:
        err.append(f"{ruta}={val!r}: tipo inválido (se espera {tipo})")
        return
    if rest and tipo in ("int", "float") and not (rest[0] <= val <= rest[1]):
        err.append(f"{ruta}={val}: fuera de rango {rest}")
    if rest and tipo in ("list_int", "list_float") and not all(rest[0] <= x <= rest[1] for x in val):
        err.append(f"{ruta}={val}: elementos fuera de rango {rest}")


def validar(cfg):
    err = []
    for s in cfg:
        if s not in E and s not in ("perfil",):
            err.append(f"sección desconocida: {s}")
    for s, ps in E.items():
        sec = cfg.get(s, {})
        for k in sec:
            if k not in ps:
                err.append(f"{s}.{k}: parámetro desconocido (¿typo?)")
        for k, spec in ps.items():
            if k in sec:
                _chk(s, k, sec[k], spec, err)
    mc = cfg.get("monte_carlo", {})
    if mc and not (mc["B_piloto"] <= mc["B_confirmacion"] <= mc["B_extremo"]):
        err.append("monte_carlo: se exige B_piloto ≤ B_confirmacion ≤ B_extremo")
    if err:
        raise ErrorConfig("config_forensic.yaml inválido:\n  - " + "\n  - ".join(err))
    return True


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def cargar_config_forense(ruta="config_forensic.yaml", perfil=None, sobrescribir=None):
    """defaults ⊕ YAML ⊕ perfil ⊕ sobrescribir. `perfil` por argumento > 'perfil' del YAML > DISCOVERY."""
    y = {}
    if ruta and os.path.exists(ruta):
        import yaml
        with open(ruta, encoding="utf-8") as f:
            y = yaml.safe_load(f) or {}
    perfil = perfil or y.get("perfil") or "DISCOVERY"
    if perfil not in PERFILES:
        raise ErrorConfig(f"perfil {perfil!r} desconocido; usa {list(PERFILES)}")
    perfiles_yaml = y.pop("perfiles", None) or {}
    for p in perfiles_yaml:
        if p not in PERFILES:
            raise ErrorConfig(f"perfiles.{p}: perfil desconocido; usa {list(PERFILES)}")
    y.pop("perfil", None)
    cfg = _merge(defectos(), y)
    cfg = _merge(cfg, _merge(_PERFIL[perfil], perfiles_yaml.get(perfil)))
    cfg = _merge(cfg, sobrescribir)
    validar(cfg)
    cfg["perfil"] = perfil
    return cfg


def a_cfg_signal_discovery(cf):
    """Traduce la config forense a la clave `signal_discovery` del motor 3.0."""
    t, ib, B = cf["temporal_forensics"], cf["individual_bias"], cf["monte_carlo"]["B_descubrimiento"]
    return {"activar": True, "B": B, "B_modulos": B, "alpha": cf["forensic_statistics"]["alpha"],
            "ventanas": list(ib["ventanas"]), "evt": t["evt"], "bayes": ib["bayes_jerarquico"], "ising": t["ising"],
            "tda": t["tda"], "wavelet": t["wavelet"], "geometria": t["geometria"], "kernel_cpd": t["kernel_cpd"],
            "gnn": cf["perfil"] == "DEEP_RESEARCH", "online": t["monitoreo_online"], "conformal": True,
            "hipotesis": ib["activar"] or cf["pair_triple_analysis"]["activar"], "ventaja_oos": True, "K_externo": 3,
            "estabilidad": True}


def documentar():
    """Tabla Markdown con todos los parámetros (sección, nombre, defecto, descripción, justificación)."""
    L = ["| Sección | Parámetro | Defecto | Descripción | Justificación |", "|---|---|---|---|---|"]
    for s, ps in E.items():
        for k, (d, t, r, desc, just) in ps.items():
            L.append(f"| `{s}` | `{k}` | `{d}` | {desc} | {just} |")
    return "\n".join(L)


def yaml_por_defecto():
    """Genera el texto de config_forensic.yaml con comentarios (descripción + justificación) y todos los defaults."""
    import yaml
    L = ["# config_forensic.yaml - LOTTERY 4.0 (todos los parámetros; cámbialos aquí, no en el código)",
         "# Perfiles: " + ", ".join(PERFILES) + "  (el perfil ajusta B, potencia, físico y monitoreo; ver `perfiles:` al final)",
         "perfil: DISCOVERY", ""]
    for s, ps in E.items():
        L.append(f"{s}:")
        for k, (d, t, r, desc, just) in ps.items():
            L.append(f"  # {desc}. Por qué: {just}")
            L.append("  " + yaml.safe_dump({k: d}, default_flow_style=True, allow_unicode=True, width=200).strip().strip("{}").strip()
                     if isinstance(d, (list, dict)) else "  " + yaml.safe_dump({k: d}, allow_unicode=True).strip())
        L.append("")
    L.append("# Sobrescrituras por perfil (opcional; las de fábrica están en config_forense.py)")
    L.append("perfiles: {}")
    return "\n".join(L) + "\n"
