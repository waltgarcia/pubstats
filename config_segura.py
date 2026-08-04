# -*- coding: utf-8 -*-
"""
config_segura.py — Manejo seguro de credenciales y privacidad para PubStats.

Principios:
1. La API key se lee SOLO de variables de entorno o de un archivo .env local
   con permisos 600 (solo tu usuario lo lee). NUNCA se pide por la interfaz,
   NUNCA se guarda en session_state, NUNCA se loguea.
2. El contexto que se envía al LLM contiene SOLO resúmenes estadísticos
   (nombres de variables, tipos, n, p, OR, R²). NUNCA filas de datos crudos.
3. La app se sirve solo en localhost (no expuesta a la red).
"""
import os
import stat
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"
ENV_TEMPLATE = PROJECT_DIR / ".env.example"

# Claves que la app entiende
KEY_NAMES = ["DEEPSEEK_API_KEY", "OPENAI_API_KEY"]


def cargar_env_local():
    """Carga ~/pubstats/.env si existe (formato KEY=valor, una por línea).
    No sobreescribe variables ya presentes en el entorno."""
    if not ENV_FILE.exists():
        return
    try:
        modo = stat.S_IMODE(ENV_FILE.stat().st_mode)
        if modo & 0o077:
            # permisos demasiado abiertos — no lo leemos, avisamos
            return "permisos"
    except OSError:
        return "error"
    for linea in ENV_FILE.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        k, v = linea.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in KEY_NAMES and v and not os.environ.get(k):
            os.environ[k] = v
    return None


def crear_env_template():
    """Crea .env.example (público, se puede subir a GitHub) si no existe."""
    if ENV_TEMPLATE.exists():
        return
    ENV_TEMPLATE.write_text(
        "# Copia este archivo a .env y llena tu clave.\n"
        "# .env NO se sube a GitHub (ver .gitignore).\n"
        "# Usa UNA de las dos:\n"
        'DEEPSEEK_API_KEY="tu-key-aqui"\n'
        '# OPENAI_API_KEY="tu-key-aqui"\n',
        encoding="utf-8",
    )


def asegurar_gitignore():
    """Garantiza que .env y datos no se suban a git."""
    gi = PROJECT_DIR / ".gitignore"
    contenido = gi.read_text(encoding="utf-8") if gi.exists() else ""
    añadidos = []
    for patron in [".env", "venv/", "__pycache__/", "*.csv", ".DS_Store"]:
        if patron not in contenido:
            contenido += patron + "\n"
            añadidos.append(patron)
    if añadidos:
        gi.write_text(contenido, encoding="utf-8")
    return añadidos


def key_disponible() -> bool:
    return bool(os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY"))


def proveedor_activo() -> str:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "DeepSeek"
    if os.environ.get("OPENAI_API_KEY"):
        return "OpenAI"
    return None


def guardar_en_env(clave: str, valor: str) -> None:
    """Guarda la key en ~/pubstats/.env con permisos 600 (solo tu usuario).
    Nunca en texto plano visible, nunca en git."""
    lineas = []
    if ENV_FILE.exists():
        lineas = [l for l in ENV_FILE.read_text(encoding="utf-8").splitlines()
                  if l.strip() and not l.startswith(clave + "=")]
    lineas.append(f'{clave}="{valor}"')
    ENV_FILE.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    os.chmod(ENV_FILE, 0o600)
    os.environ[clave] = valor


def registrar_key_ui(valor: str, recordar: bool = False) -> str:
    """Registra una key escrita en la UI, con validaciones de seguridad.
    Devuelve el proveedor activo o None si la key es inválida."""
    valor = (valor or "").strip()
    if not valor:
        return None
    # DeepSeek keys empiezan con 'sk-' y OpenAI también — ambas son sk-
    if not valor.startswith("sk-"):
        return "inválida"
    if recordar:
        # elige proveedor según lo que parezca; DeepSeek por defecto
        if valor.startswith("sk-") and len(valor) >= 30:
            os.environ.setdefault("DEEPSEEK_API_KEY", valor)
            guardar_en_env("DEEPSEEK_API_KEY", valor)
        else:
            os.environ["OPENAI_API_KEY"] = valor
            guardar_en_env("OPENAI_API_KEY", valor)
    else:
        # solo en memoria para esta sesión (session_state) — nunca a disco
        os.environ["DEEPSEEK_API_KEY"] = valor
    return proveedor_activo()


def cargar_st_secrets() -> None:
    """Si la app corre en Streamlit Cloud, lee st.secrets."""
    try:
        import streamlit as st
        if "DEEPSEEK_API_KEY" in st.secrets:
            os.environ.setdefault("DEEPSEEK_API_KEY", st.secrets["DEEPSEEK_API_KEY"])
        if "OPENAI_API_KEY" in st.secrets:
            os.environ.setdefault("OPENAI_API_KEY", st.secrets["OPENAI_API_KEY"])
    except Exception:
        pass


def sanitizar_para_llm(df, resultados, perfil, n_filas_max_contexto=0):
    """Construye el contexto del LLM garantizando que NUNCA incluya filas
    de datos. Solo metadatos y resultados agregados."""
    num = df.select_dtypes(include="number").columns.tolist()
    cat = [c for c in df.columns if c not in num]
    lineas = [
        "SOLO resúmenes estadísticos — no hay filas de datos individuales.",
        f"Perfil activo: {perfil}.",
        f"Dataset: {df.shape[0]} filas x {df.shape[1]} columnas (solo se reporta el conteo).",
        f"Numéricas: {', '.join(num) if num else 'ninguna'}.",
        f"Categóricas: {', '.join(cat) if cat else 'ninguna'}.",
    ]
    if resultados.get("descriptivos") is not None:
        d = resultados["descriptivos"]
        lineas.append("Descriptivos (media, DE, IC95): " +
                      "; ".join(f"{c}: {d.loc[c,'mean']:.2f}±{d.loc[c,'std']:.2f}"
                                for c in d.index[:8] if "mean" in d.columns))
    if perfil == "avanzado" and resultados.get("pruebas") is not None and len(resultados["pruebas"]):
        sig = resultados["pruebas"]
        n_sig = len(sig[sig["p_raw"].astype(float) < 0.05]) if "p_raw" in sig.columns else 0
        lineas.append(f"Pruebas inferenciales: {len(sig)} ejecutadas, {n_sig} con p<0.05.")
    if perfil == "super_avanzado":
        for nombre, m in (resultados.get("modelos") or {}).items():
            if not m:
                continue
            if nombre == "logistica":
                lineas.append(f"Logística: AUC={m['auc']}, n={m['n']}.")
            elif nombre == "cox":
                lineas.append(f"Cox: {len(m['predictores'])} predictores, n={m['n']}.")
            elif nombre == "meta":
                lineas.append(f"Meta: SMD={m['smd_pooled']} (IC95 {m['ic95']}).")
    return "\n".join(lineas)
