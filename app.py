# -*- coding: utf-8 -*-
"""
app.py — Plataforma web de análisis estadístico para publicaciones.
3 perfiles: Básico, Avanzado, Súper Avanzado.
Sube un CSV, elige perfil, analiza y conversa con el asistente.

Ejecutar:  streamlit run app.py
"""
import os
import io
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import perfiles
import chat

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PubStats — Análisis estadístico para publicaciones",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem;}
    .perfil-card {border-left: 4px solid #D6007A; padding: 0.5rem 1rem;
                  background: #fafafa; border-radius: 4px; margin-bottom: 0.5rem;}
    .stButton button {border-radius: 8px;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Estado de sesión
# ---------------------------------------------------------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "resultados" not in st.session_state:
    st.session_state.resultados = None
if "perfil" not in st.session_state:
    st.session_state.perfil = "basico"
if "historial" not in st.session_state:
    st.session_state.historial = []
if "ultimo_analisis" not in st.session_state:
    st.session_state.ultimo_analisis = ""


# ---------------------------------------------------------------------------
# Sidebar: perfil + carga
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 PubStats")
    st.caption("Análisis estadístico para publicaciones")

    perfil = st.radio(
        "Perfil de análisis",
        ["basico", "avanzado", "super_avanzado"],
        format_func=lambda p: {
            "basico": "1 · Básico (descriptivo)",
            "avanzado": "2 · Avanzado (inferencial)",
            "super_avanzado": "3 · Súper Avanzado (modelos)",
        }[p],
    )
    st.session_state.perfil = perfil
    info = perfiles.perfil_info(perfil)
    st.markdown(f"**{info['nombre']}**")
    st.markdown(f"*{info['desc']}*")
    with st.expander("Qué incluye"):
        for item in info["incluye"]:
            st.markdown(f"- {item}")

    st.divider()
    st.subheader("📁 Datos")
    archivo = st.file_uploader("Sube tu CSV", type=["csv", "tsv"],
                               help="UTF-8 recomendado. La primera fila debe ser encabezados.")
    if archivo:
        try:
            sep = "\t" if archivo.name.endswith(".tsv") else None
            df = pd.read_csv(archivo, sep=sep or ",")
            # intentar auto-detectar separador si falla la coma
            if df.shape[1] == 1:
                archivo.seek(0)
                df = pd.read_csv(archivo, sep=";")
            st.session_state.df = df
            st.success(f"✅ {df.shape[0]} filas × {df.shape[1]} columnas")
        except Exception as e:
            st.error(f"Error al leer el CSV: {e}")

    with st.expander("🔐 API para chat inteligente"):
        try:
            import sys, os
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import config_segura
            config_segura.cargar_env_local()
            config_segura.cargar_st_secrets()

            if config_segura.key_disponible():
                st.success(f"{config_segura.proveedor_activo()} conectado ✓")
            else:
                st.warning("Sin API — el análisis funciona igual (modo offline). "
                           "Agrega tu key para el chat con IA.")

            st.markdown("**¿Cómo funciona tu key aquí?**")
            st.markdown("- Si la pegas sin marcar 'recordar', **solo vive en tu sesión** (memoria) — no se guarda en disco")
            st.markdown("- Si marcas 'recordar', se guarda en `.env` local con permisos solo para ti (chmod 600), **nunca en git**")
            st.markdown("- El chat con IA solo recibe **resúmenes estadísticos**, jamás filas de tus datos")

            clave = st.text_input(
                "Tu API key (DeepSeek u OpenAI)",
                type="password",
                placeholder="sk-...",
                help="Se envía solo a tu máquina local y al proveedor elegido. No se muestra en pantalla.",
            )
            recordar = st.checkbox("Recordar en .env de esta máquina", value=False)
            if clave:
                prov = config_segura.registrar_key_ui(clave, recordar)
                if prov == "inválida":
                    st.error("La key debe empezar con 'sk-'")
                elif prov:
                    st.success(f"{prov} conectado ✓")
                    st.rerun()
        except Exception:
            st.warning("Sin API — modo offline activo")

    st.divider()
    st.caption("Hecho para publicaciones médicas · v1.0")


# ---------------------------------------------------------------------------
# Cuerpo principal
# ---------------------------------------------------------------------------
st.title("📊 PubStats — Análisis estadístico para publicaciones")

if st.session_state.df is None:
    st.info("👈 Sube un archivo CSV en el panel izquierdo para comenzar.")
    st.markdown("""
    ### Cómo funciona
    1. **Sube tu CSV** (una fila por observación, encabezados en la primera fila)
    2. **Elige el perfil**: Básico (descriptivo) → Avanzado (inferencial) → Súper Avanzado (modelos)
    3. **Ejecuta el análisis** y revisa tablas, interpretaciones y gráficas
    4. **Conversa con el asistente** para decidir el siguiente paso

    > El perfil **Súper Avanzado** incluye todo lo del anterior. Empieza en Básico
    > para explorar y sube de nivel cuando quieras inferencia o modelado.
    """)
    st.stop()

df = st.session_state.df
tab_datos, tab_analisis, tab_graficas, tab_reporte, tab_chat = st.tabs(
    ["🗂️ Datos", "📈 Análisis", "📉 Gráficas", "📄 Reporte", "💬 Asistente"]
)

# ---------------------------------------------------------------------------
# Tab 1 — Datos
# ---------------------------------------------------------------------------
with tab_datos:
    st.subheader("Vista de datos")
    st.dataframe(df.head(200), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    c1.metric("Filas", df.shape[0])
    c2.metric("Columnas", df.shape[1])
    c3.metric("Valores faltantes", int(df.isna().sum().sum()))

    st.markdown(f"**Numéricas ({len(num_cols)}):** {', '.join(num_cols) if num_cols else '—'}")
    st.markdown(f"**Categóricas ({len(cat_cols)}):** {', '.join(cat_cols) if cat_cols else '—'}")

    with st.expander("Estadísticas rápidas por columna"):
        st.dataframe(df.describe(include="all").T, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 2 — Análisis
# ---------------------------------------------------------------------------
with tab_analisis:
    st.subheader(f"Análisis · {info['nombre']}")
    if st.button("▶️ Ejecutar análisis", type="primary", use_container_width=True):
        with st.spinner("Analizando datos..."):
            try:
                st.session_state.resultados = perfiles.analizar(df, perfil)
                st.session_state.ultimo_analisis = "ok"
                st.success("Análisis completado")
            except Exception as e:
                st.session_state.ultimo_analisis = f"error: {e}"
                st.error(f"Error en el análisis: {e}")

    resultados = st.session_state.resultados
    if not resultados:
        st.info("Pulsa **▶️ Ejecutar análisis** para generar los resultados.")
    else:
        # ---- Interpretación automática ----
        st.markdown("### 🧠 Interpretación automática")
        st.info(chat.interpretar_resultados(perfil, resultados))

        # ---- Descriptivos ----
        if resultados.get("descriptivos") is not None:
            st.markdown("### 📋 Estadística descriptiva")
            st.dataframe(resultados["descriptivos"], use_container_width=True)

        # ---- Frecuencias ----
        if resultados.get("frecuencias"):
            st.markdown("### 🔢 Frecuencias de categóricas")
            for col, tabla in resultados["frecuencias"].items():
                with st.expander(f"{col}"):
                    st.dataframe(tabla, use_container_width=True)

        # ---- Normalidad ----
        if resultados.get("normalidad"):
            st.markdown("### 🧪 Normalidad (Shapiro-Wilk)")
            norm_df = pd.DataFrame([
                {"Variable": c, "W": round(v["stat"], 4) if v["stat"] == v["stat"] else None,
                 "p": v["p"] if v["p"] == v["p"] else None,
                 "Distribución": "Normal" if v["normal"] else ("No normal" if v["normal"] is False else "—")}
                for c, v in resultados["normalidad"].items()
            ])
            st.dataframe(norm_df, use_container_width=True)

        # ---- Correlaciones ----
        if resultados.get("corr_pearson") is not None:
            st.markdown("### 🔗 Correlación de Pearson")
            st.dataframe(resultados["corr_pearson"].round(3), use_container_width=True)
        if resultados.get("corr_spearman") is not None:
            st.markdown("### 🔗 Correlación de Spearman")
            st.dataframe(resultados["corr_spearman"].round(3), use_container_width=True)

        # ---- Pruebas inferenciales ----
        if resultados.get("pruebas") is not None:
            st.markdown("### ⚖️ Pruebas inferenciales")
            pr = resultados["pruebas"].copy()
            pr = pr.drop(columns=["p_raw"], errors="ignore")
            # pyarrow no mezcla strings con números — forzar a string las columnas mixtas
            for col in ["media_1", "media_2", "stat", "d_cohen", "eta2"]:
                if col in pr.columns:
                    pr[col] = pr[col].astype(str)
            st.dataframe(pr, use_container_width=True)

        # ---- Regresión lineal ----
        if resultados.get("regresion"):
            st.markdown("### 📐 Regresión lineal múltiple")
            rg = resultados["regresion"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("R²", rg["r2"])
            m2.metric("R² ajustado", rg["r2_adj"])
            m3.metric("n", rg["n"])
            m4.metric("p global", rg["f_p"])
            st.markdown(f"**Dependiente:** {rg['target']} · **Predictores:** {', '.join(rg['predictores'])}")
            st.dataframe(rg["tabla"], use_container_width=True)

        # ---- Modelos súper avanzados ----
        if resultados.get("modelos"):
            st.markdown("### 🧬 Modelos avanzados")
            modelos = resultados["modelos"]
            if modelos.get("logistica"):
                st.markdown("#### Regresión logística")
                lg = modelos["logistica"]
                a1, a2, a3 = st.columns(3)
                a1.metric("Outcome", lg["outcome"])
                a2.metric("AUC-ROC", lg["auc"])
                a3.metric("n", lg["n"])
                st.dataframe(lg["tabla"], use_container_width=True)
            if modelos.get("supervivencia"):
                st.markdown("#### Análisis de supervivencia (Kaplan-Meier)")
                sv = modelos["supervivencia"]
                if sv.get("error"):
                    st.warning(sv["error"])
                else:
                    st.write(f"Tiempo: **{sv['time']}** · Evento: **{sv['evento']}** · "
                             f"n={sv['n']} · Mediana de supervivencia: "
                             f"**{sv['mediana_supervivencia']}**")
            if modelos.get("cox"):
                st.markdown("#### Modelo de Cox (riesgos proporcionales)")
                cx = modelos["cox"]
                if cx.get("error"):
                    st.warning(cx["error"])
                else:
                    st.write(f"Tiempo: **{cx['time']}** · Evento: **{cx['evento']}** · "
                             f"n={cx['n']} · Predictores: {', '.join(cx['predictores'])}")
                    st.dataframe(cx["tabla"], use_container_width=True)
            if modelos.get("meta"):
                st.markdown("#### Meta-análisis (SMD efecto fijo)")
                mt = modelos["meta"]
                st.write(f"k={mt['k_estudios']} comparaciones · SMD pooled=**{mt['smd_pooled']}** "
                         f"(IC95% {mt['ic95'][0]} a {mt['ic95'][1]}) · Z={mt['z']} · p={mt['p']}")
                with st.expander("Ver estudios incluidos"):
                    st.dataframe(mt["tabla"], use_container_width=True)
            if modelos.get("pca"):
                st.markdown("#### PCA")
                pc = modelos["pca"]
                st.write(f"Varianza explicada: {pc['varianza_explicada']} · "
                         f"Acumulada: **{pc['varianza_acumulada']*100:.1f}%**")
                st.dataframe(pc["cargas"], use_container_width=True)
            if modelos.get("clusters"):
                st.markdown("#### Clustering K-means")
                cl = modelos["clusters"]
                st.write(f"k={cl['k']} · n={cl['n']} · inercia={cl['inercia']}")
                st.write(f"Distribución: {cl['n_por_cluster']}")
                st.dataframe(cl["centroides"], use_container_width=True)
                if cl.get("grafica"):
                    import graficas
                    st.plotly_chart(graficas.kmeans_dinamico(cl),
                                    use_container_width=True)
                    g = cl["grafica"]
                    st.info(f"**Interpretación:** cada punto es una observación en el plano "
                            f"({g['x']} × {g['y']}). Los colores son los {cl['k']} grupos "
                            f"automáticos. Observa qué grupo concentra los valores más altos "
                            f"de cada variable en la tabla de centroides.")

# ---------------------------------------------------------------------------
# Tab 3 — Gráficas dinámicas (Plotly)
# ---------------------------------------------------------------------------
with tab_graficas:
    st.subheader("Gráficas dinámicas (interactivas)")
    st.caption("Haz zoom, pasa el cursor sobre los puntos y explora con las "
               "herramientas de la esquina superior derecha.")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    if not num_cols:
        st.warning("Se necesitan variables numéricas para gráficas.")
    else:
        try:
            import graficas

            # --- Histograma ---
            st.markdown("### 📊 Histograma")
            c1, c2 = st.columns([2, 1])
            hist_col = c1.selectbox("Variable", num_cols, key="hist_col")
            st.plotly_chart(graficas.histograma_dinamico(df, hist_col),
                            use_container_width=True)

            # --- Boxplot ---
            st.markdown("### 📦 Boxplot")
            c3, c4 = st.columns([2, 1])
            box_col = c3.selectbox("Variable numérica", num_cols, key="box_num")
            box_cat = c4.selectbox("Agrupar por (opcional)", ["(sin agrupar)"] + cat_cols,
                                   key="box_cat")
            st.plotly_chart(
                graficas.boxplot_dinamico(df, box_col,
                                          None if box_cat == "(sin agrupar)" else box_cat),
                use_container_width=True)

            # --- Matriz de correlación ---
            if len(num_cols) >= 2:
                st.markdown("### 🔗 Matriz de correlación")
                st.plotly_chart(graficas.matriz_correlacion(df, num_cols),
                                use_container_width=True)

            # --- Scatter matrix ---
            if 2 <= len(num_cols) <= 6:
                st.markdown("### 🔬 Relaciones entre variables")
                st.plotly_chart(graficas.scatter_pairs_dinamico(df, num_cols),
                                use_container_width=True)

            # --- Curva de supervivencia (si aplica) ---
            time_cols = [c for c in num_cols if any(k in c.lower()
                         for k in ["time", "tiempo", "dias", "days", "meses",
                                   "months", "follow", "segui"])]
            if time_cols and cat_cols:
                st.markdown("### ⏳ Curva de supervivencia")
                c5, c6 = st.columns(2)
                tcol = c5.selectbox("Tiempo", time_cols, key="surv_time")
                ecol = c6.selectbox("Evento", cat_cols, key="surv_ev")
                fig_km = graficas.curva_kaplan_meier(df, tcol, ecol)
                if fig_km is not None:
                    st.plotly_chart(fig_km, use_container_width=True)
                else:
                    st.info("No se pudo generar la curva — revisa las columnas de tiempo/evento.")
        except Exception as e:
            st.error(f"No se pudieron generar las gráficas: {e}")

# ---------------------------------------------------------------------------
# Tab 4 — Reporte
# ---------------------------------------------------------------------------
with tab_reporte:
    st.subheader("📄 Reporte para publicación")
    if not st.session_state.resultados:
        st.info("Ejecuta el análisis primero para generar el reporte.")
    else:
        titulo = st.text_input("Título del reporte", "Análisis estadístico")
        autores = st.text_input("Autores", "")

        reporte_md = f"""# {titulo}

**Perfil:** {info['nombre']}  
**Dataset:** {df.shape[0]} observaciones × {df.shape[1]} variables  
**Autores:** {autores if autores else '—'}

## Métodos

Se realizó un análisis estadístico con el perfil **{info['nombre']}**.
{chat.interpretar_resultados(perfil, st.session_state.resultados)}

## Resultados

### Estadística descriptiva

{st.session_state.resultados.get('descriptivos', pd.DataFrame()).to_markdown() if st.session_state.resultados.get('descriptivos') is not None else ''}

"""
        if st.session_state.resultados.get("pruebas") is not None:
            reporte_md += "\n### Pruebas inferenciales\n\n" + \
                st.session_state.resultados["pruebas"].drop(columns=["p_raw"], errors="ignore").to_markdown()

        if st.session_state.resultados.get("regresion"):
            rg = st.session_state.resultados["regresion"]
            reporte_md += f"\n### Regresión lineal\n\nR² = {rg['r2']}, R² adj = {rg['r2_adj']}, n = {rg['n']}\n\n" + rg["tabla"].to_markdown()

        st.markdown(reporte_md)
        c_pdf, c_md = st.columns(2)
        with c_md:
            st.download_button(
                "⬇️ Descargar reporte (.md)", reporte_md,
                file_name="reporte_estadistico.md", mime="text/markdown",
            )
        with c_pdf:
            try:
                import reporte_pdf
                pdf_bytes = reporte_pdf.generar_pdf(
                    titulo, autores, df, perfil, st.session_state.resultados)
                st.download_button(
                    "📄 Descargar reporte (.pdf)", pdf_bytes,
                    file_name="reporte_estadistico.pdf", mime="application/pdf",
                    type="primary",
                )
            except Exception as e:
                st.error(f"No se pudo generar el PDF: {e}")

# ---------------------------------------------------------------------------
# Tab 5 — Asistente conversacional
# ---------------------------------------------------------------------------
with tab_chat:
    st.subheader("💬 Asistente de análisis")

    st.caption("Pregúntale cosas como: *¿qué sugieres?*, *explica la p de edad*, *¿qué modelo puedo usar?*, *interpreta la regresión*.")

    for msg in st.session_state.historial:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Escribe tu pregunta sobre el análisis...")
    if prompt:
        st.session_state.historial.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                respuesta = chat.responder(
                    prompt, df, perfil,
                    st.session_state.resultados or {},
                    st.session_state.historial,
                )
            st.markdown(respuesta)
        st.session_state.historial.append({"role": "assistant", "content": respuesta})

    if st.session_state.historial and st.button("🧹 Limpiar conversación"):
        st.session_state.historial = []
        st.rerun()
