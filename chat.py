# -*- coding: utf-8 -*-
"""
chat.py — Agente conversacional de análisis estadístico.
Responde en español, sugiere caminos de análisis según el perfil y los
resultados obtenidos, y puede ejecutar análisis a demanda.

Modos:
  - LLM (si hay OPENAI_API_KEY / DEEPSEEK_API_KEY configurada)
  - Reglas (offline): asistente basado en heurísticas, sin API.
"""
import json
import os
import re
from typing import Dict, Any, List

import pandas as pd

# ---------------------------------------------------------------------------
# Contexto del agente: describe datos + resultados para el LLM
# ---------------------------------------------------------------------------

def construir_contexto(df: pd.DataFrame, perfil: str, resultados: Dict[str, Any]) -> str:
    """Contexto para el LLM. DELEGA en config_segura.sanitizar_para_llm para
    garantizar que nunca se envíen filas de datos crudos."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from config_segura import sanitizar_para_llm
    return sanitizar_para_llm(df, resultados, perfil)


# ---------------------------------------------------------------------------
# Motor de reglas (offline)
# ---------------------------------------------------------------------------

SUGERENCIAS_BASICO = [
    "Revisa la sección de normalidad: si una variable clave no sigue distribución normal, considera transformaciones (log) o pruebas no paramétricas.",
    "Compara las frecuencias de tus categóricas — si alguna categoría tiene <10 observaciones, considera agruparla.",
    "Si tienes 2+ variables numéricas, mira la matriz de Pearson para detectar colinealidad antes de modelar.",
]
SUGERENCIAS_AVANZADO = [
    "Ejecuta comparaciones de 2 grupos si tienes una variable categórica binaria (ej. sexo, tratamiento).",
    "Si tienes un grupo de 3+ niveles, usa ANOVA 1 vía y reporta eta² como tamaño del efecto.",
    "La regresión lineal múltiple te da el efecto ajustado de cada predictor — revisa la tabla de coeficientes.",
    "Para variables categóricas asociadas, el chi-cuadrado confirma independencia; reporta el valor exacto de p.",
]
SUGERENCIAS_SUPER = [
    "Con un outcome binario, la regresión logística te da OR con IC95% — es el método más reportado en publicaciones de heridas (~20%).",
    "Si tienes tiempo hasta evento (follow-up) y evento binario, el modelo de Cox te da HR ajustados — estándar en la literatura.",
    "El meta-análisis de efecto fijo combina tus comparaciones en un SMD pooled — ideal para sección de Resultados.",
    "Si tienes muchas variables correlacionadas, PCA las resume y evita multicolinealidad en tus modelos.",
    "K-means te ayuda a explorar subgrupos de pacientes; valida el k con el criterio del codo.",
]


def sugerir_camino(perfil: str, resultados: Dict[str, Any]) -> List[str]:
    """Sugerencias offline basadas en heurísticas sobre los resultados."""
    sugs: List[str] = []
    if perfil == "basico":
        sugs = list(SUGERENCIAS_BASICO)
        if resultados.get("corr_pearson") is not None:
            cm = resultados["corr_pearson"].abs()
            strong = [(i, j) for i in cm.index for j in cm.columns
                      if i < j and cm.loc[i, j] > 0.7]
            if strong:
                sugs.insert(0, f"Detecté correlaciones fuertes (|r|>0.7): {strong[:3]}. "
                               "Considera colapsar esas variables o elegir una sola.")
    elif perfil == "avanzado":
        sugs = list(SUGERENCIAS_AVANZADO)
        pr = resultados.get("pruebas")
        if pr is not None and len(pr):
            sig = pr[pr["p_raw"].astype(float) < 0.05]
            if len(sig):
                top = sig.iloc[0]
                sugs.insert(0, f"Tu hallazgo más fuerte: {top['test']} en {top['variable']} "
                               f"(p={top['p']}, stat={top['stat']}). "
                               "Considera ajustarlo por confusores con regresión lineal.")
    else:
        sugs = list(SUGERENCIAS_SUPER)
        modelos = resultados.get("modelos") or {}
        if modelos.get("logistica"):
            sugs.insert(0, "Tu regresión logística ya reporta OR con IC95% y AUC — "
                           "lista para la sección de Resultados.")
        if modelos.get("supervivencia"):
            sugs.insert(0, "Tienes análisis de supervivencia listo — reporta la mediana "
                           "y considera un modelo de Cox si necesitas ajustar.")
    return sugs


def interpretar_resultados(perfil: str, resultados: Dict[str, Any]) -> str:
    """Genera un párrafo de interpretación automática (modo offline)."""
    partes = []
    if perfil == "basico":
        partes.append("Análisis descriptivo completado. Se calcularon estadísticos "
                      "de tendencia central y dispersión para todas las variables numéricas.")
        norm = resultados.get("normalidad") or {}
        no_norm = [c for c, v in norm.items() if v.get("normal") is False]
        if no_norm:
            partes.append(f"Las variables {', '.join(no_norm[:3])} no siguen distribución "
                          "normal (Shapiro-Wilk p<0.05), lo que sugiere usar pruebas "
                          "no paramétricas o transformaciones.")
        else:
            partes.append("Todas las variables numéricas mostraron distribución normal, "
                          "lo que permite usar pruebas paramétricas.")
    elif perfil == "avanzado":
        pr = resultados.get("pruebas")
        if pr is not None and len(pr):
            sig = pr[pr["p_raw"].astype(float) < 0.05]
            partes.append(f"Se ejecutaron {len(pr)} pruebas inferenciales, de las cuales "
                          f"{len(sig)} mostraron significancia estadística (p<0.05).")
            if len(sig):
                top = sig.sort_values("p_raw").iloc[0]
                partes.append(f"El hallazgo más relevante fue {top['test']} para "
                              f"{top['variable']} (p={top['p']}).")
        else:
            partes.append("No se encontraron comparaciones válidas; verifica que tengas "
                          "variables numéricas y grupos con suficientes datos.")
        rg = resultados.get("regresion")
        if rg:
            partes.append(f"El modelo de regresión lineal explicó el {rg['r2']*100:.1f}% "
                          f"de la varianza (R² ajustado={rg['r2_adj']}, p global={rg['f_p']}).")
    else:
        partes.append("Modelado avanzado completado.")
        modelos = resultados.get("modelos") or {}
        if modelos.get("logistica"):
            m = modelos["logistica"]
            auc_txt = ("buena discriminación" if m["auc"] >= 0.8
                       else "discriminación aceptable" if m["auc"] >= 0.7
                       else "discriminación limitada")
            partes.append(f"La regresión logística para {m['outcome']} alcanzó un "
                          f"AUC de {m['auc']} ({auc_txt}) con {m['n']} observaciones; "
                          f"los OR con IC95% en la tabla indican la fuerza y dirección "
                          f"de cada predictor ajustado por los demás.")
        if modelos.get("cox"):
            m = modelos["cox"]
            partes.append(f"El modelo de Cox estimó hazard ratios ajustados para "
                          f"{len(m['predictores'])} predictores (n={m['n']}); "
                          f"HR>1 = mayor riesgo del evento, HR<1 = protector.")
        if modelos.get("supervivencia"):
            m = modelos["supervivencia"]
            partes.append(f"La mediana de supervivencia fue {m['mediana_supervivencia']} "
                          f"unidades de {m['time']}.")
        if modelos.get("meta"):
            m = modelos["meta"]
            direccion = ("a favor del primer nivel" if m["smd_pooled"] > 0
                         else "a favor del segundo nivel" if m["smd_pooled"] < 0
                         else "sin diferencia clara")
            partes.append(f"El meta-análisis combinó {m['k_estudios']} comparaciones en "
                          f"un SMD pooled de {m['smd_pooled']} (IC95% {m['ic95'][0]} a "
                          f"{m['ic95'][1]}, p={m['p']}) — {direccion}. "
                          f"Por convención, |SMD|≈0.2 pequeño, 0.5 mediano, 0.8 grande.")
        if modelos.get("pca"):
            partes.append(f"El PCA explicó {modelos['pca']['varianza_acumulada']*100:.1f}% "
                          "de la varianza total — las cargas indican qué variables "
                          "definen cada componente.")
        if modelos.get("clusters"):
            m = modelos["clusters"]
            partes.append(f"El clustering identificó {m['k']} grupos de pacientes "
                          f"(n={m['n']}); revisa los centroides para nombrar cada grupo "
                          f"por su perfil clínico dominante.")
    return " ".join(partes)


# ---------------------------------------------------------------------------
# Motor LLM (OpenAI-compatible)
# ---------------------------------------------------------------------------

def _llm_disponible() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY"))


def _llm_base_url() -> str:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "https://api.deepseek.com/v1"
    return os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")


def _llm_model() -> str:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def responder_llm(mensaje: str, contexto: str, historial: List[Dict[str, str]]) -> str:
    """Consulta un LLM OpenAI-compatible con el contexto del análisis."""
    import urllib.request

    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    msgs = [{"role": "system",
             "content": (
                 "Eres un bioestadístico experto en publicaciones médicas. "
                 "Hablas español. Ayudas a interpretar resultados estadísticos, "
                 "sugieres el siguiente análisis y explicas conceptos con claridad. "
                 "Contexto actual del análisis:\n" + contexto
             )}]
    msgs += historial[-8:]
    msgs.append({"role": "user", "content": mensaje})

    body = json.dumps({
        "model": _llm_model(),
        "messages": msgs,
        "temperature": 0.4,
        "max_tokens": 900,
    }).encode()

    req = urllib.request.Request(
        _llm_base_url() + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.load(r)
            return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return (f"[LLM no disponible: {e}]\n\n"
                "Revisa las sugerencias automáticas en la pestaña de análisis "
                "o pregunta '¿qué sugieres?' para el modo offline.")


def perfil_actual(resultados: Dict[str, Any]) -> str:
    return resultados.get("perfil", "basico")


resultados_contexto: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Fachada del chat
# ---------------------------------------------------------------------------

def responder(mensaje: str, df: pd.DataFrame, perfil: str,
              resultados: Dict[str, Any], historial: List[Dict[str, str]]) -> str:
    """Responde al usuario: usa LLM si está disponible, si no, reglas."""
    global resultados_contexto
    resultados_contexto = resultados

    # Comandos directos por palabras clave
    ml = mensaje.lower()
    if re.search(r"\b(qu[eé] (es|son|hace)|explica|interpreta)\b.*\b(p|valor|signific)", ml):
        pr = resultados.get("pruebas")
        if pr is not None and len(pr):
            sig = pr[pr["p_raw"].astype(float) < 0.05]
            if len(sig):
                top = sig.sort_values("p_raw").iloc[0]
                return (f"El resultado más notable es {top['test']} en {top['variable']} "
                        f"(estadístico={top['stat']}, p={top['p']}).\n\n"
                        f"Interpretación: como p<0.05, rechazamos la hipótesis nula — "
                        f"existe diferencia estadísticamente significativa entre los grupos "
                        f"({top['nivel_1']} vs {top['nivel_2']}). El tamaño del efecto "
                        f"{'(d de Cohen=' + str(top['d_cohen']) + ')' if top.get('d_cohen') else '(eta²=' + str(top.get('eta2')) + ')'} "
                        f"cuantifica la magnitud: 0.2 pequeño, 0.5 mediano, 0.8 grande.")
            return "No hay pruebas significativas (p<0.05) todavía. Sube al perfil Avanzado o revisa tus datos."
        return "Ejecuta primero el análisis para tener resultados que interpretar."
    if re.search(r"\b(qu[eé] sugieres|siguiente|qu[eé] hago|camino|recomienda)\b", ml):
        sugs = sugerir_camino(perfil, resultados)
        return "Mis recomendaciones para tu siguiente paso:\n\n" + "\n".join(
            f"• {s}" for s in sugs)
    if re.search(r"\b(regresi[oó]n|modelo)\b", ml):
        rg = resultados.get("regresion")
        if rg:
            return (f"Tu modelo de regresión lineal usa {rg['target']} como dependiente "
                    f"con {len(rg['predictores'])} predictores: R²={rg['r2']}, "
                    f"R² ajustado={rg['r2_adj']}, p global={rg['f_p']}, n={rg['n']}.\n"
                    f"Revisa la tabla de coeficientes para los IC95% de cada predictor.")
        return "Este perfil no incluye regresión. Cambia a Avanzado o Súper Avanzado."
    if re.search(r"\b(normal|distribuci[oó]n)\b", ml):
        norm = resultados.get("normalidad") or {}
        if norm:
            lineas = [f"• {c}: p={v['p']:.3f} → {'normal' if v['normal'] else 'NO normal'}"
                      for c, v in norm.items()]
            return "Test de normalidad (Shapiro-Wilk):\n" + "\n".join(lineas)
        return "No hay variables numéricas suficientes para normalidad."

    # Respuesta general
    if _llm_disponible():
        contexto = construir_contexto(df, perfil, resultados)
        return responder_llm(mensaje, contexto, historial)
    return (interpretar_resultados(perfil, resultados) + "\n\n"
            + "Tip: pregunta '¿qué sugieres?', 'explica la p de X' o '¿qué modelo puedo usar?'")
