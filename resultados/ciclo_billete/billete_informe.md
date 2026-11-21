# Ciclo sellado de billetes (Superior, Mayor, Zodiaco)

- Protocolo `24e0f36ff977`: métodos ['control_uniforme', 'control_uniforme_b', 'frec_digitos', 'frio_digitos', 'repite_ultimo'], 10 números por método y sorteo. Estados de sellos: {'SELLADO': 10}.
- Prueba: Monte Carlo exacto bajo el nulo (azar uniforme, sin reposición entre premios); BH entre métodos (los controles aparte).
- No concluir antes de ~100 sorteos por juego: con 10 números por sorteo el acierto exacto esperado es ~0.0002 por premio y sorteo en Mayor/Superior, así que las métricas parciales (terminación, dígitos) son las que tienen alguna potencia.

Aún no hay sellos evaluados.
