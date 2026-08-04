# -*- coding: utf-8 -*-
"""
graficas.py — Gráficas dinámicas (interactivas) con Plotly para PubStats.
Zoom, pan, hover con valores y tooltips. Integración con st.plotly_chart.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLOR_PALETA = px.colors.qualitative.Set2


def histograma_dinamico(df: pd.DataFrame, col: str, color: str = "#D6007A"):
    """Histograma interactivo con densidad KDE."""
    d = df[col].dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=d, nbinsx=min(30, max(8, int(np.sqrt(len(d))))),
        marker_color=color, opacity=0.85, name="Frecuencia",
        hovertemplate="%{x}: %{y} obs<extra></extra>",
    ))
    fig.update_layout(
        title=f"Distribución de {col}",
        xaxis_title=col, yaxis_title="Frecuencia",
        template="plotly_white", height=380, margin=dict(t=50, b=40),
        hovermode="x",
    )
    return fig


def boxplot_dinamico(df: pd.DataFrame, num: str, cat: str = None):
    """Boxplot interactivo; agrupado por categoría si se indica."""
    if cat and cat in df.columns:
        d = df[[num, cat]].dropna()
        fig = px.box(d, x=cat, y=num, color=cat,
                     color_discrete_sequence=COLOR_PALETA,
                     title=f"{num} por {cat}")
    else:
        d = df[num].dropna()
        fig = go.Figure()
        fig.add_trace(go.Box(
            y=d, name=num, marker_color="#D6007A",
            boxmean=True, hovertemplate="%{y}<extra></extra>",
        ))
        fig.update_layout(title=f"Boxplot de {num}", yaxis_title=num,
                          template="plotly_white", height=380)
        return fig
    fig.update_layout(template="plotly_white", height=400,
                      margin=dict(t=50, b=40), showlegend=False)
    return fig


def matriz_correlacion(df: pd.DataFrame, cols: list):
    """Mapa de calor interactivo de correlaciones (Pearson)."""
    corr = df[cols].corr(method="pearson")
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        zmin=-1, zmax=1, colorscale="RdBu_r",
        text=np.round(corr.values, 2), texttemplate="%{text}",
        hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        colorbar=dict(title="r"),
    ))
    fig.update_layout(title="Matriz de correlación (interactiva)",
                      template="plotly_white", height=520,
                      margin=dict(t=50, b=60))
    fig.update_xaxes(tickangle=45)
    return fig


def kmeans_dinamico(clusters: dict):
    """Scatter interactivo de los clusters K-means (2 primeras numéricas)."""
    g = clusters["grafica"]
    df = g["df"]
    x, y = g["x"], g["y"]
    fig = px.scatter(
        df, x=x, y=y, color="cluster",
        color_discrete_sequence=COLOR_PALETA,
        title=f"Clusters K-means (k={clusters['k']}) — {x} vs {y}",
        labels={"cluster": "Cluster"},
        hover_data={"cluster_int": False},
    )
    fig.update_traces(marker=dict(size=9, opacity=0.75,
                                  line=dict(width=0.5, color="white")))
    fig.update_layout(template="plotly_white", height=480,
                      margin=dict(t=55, b=40))
    return fig


def scatter_pairs_dinamico(df: pd.DataFrame, cols: list):
    """Scatter plot matriz (pairplot) interactivo con las numéricas."""
    if len(cols) < 2 or len(cols) > 6:
        return None
    d = df[cols].dropna().sample(min(len(df), 500), random_state=42)
    fig = px.scatter_matrix(
        d, dimensions=cols, color_discrete_sequence=COLOR_PALETA,
        title="Relaciones entre variables (interactivo)",
    )
    fig.update_layout(template="plotly_white", height=650,
                      margin=dict(t=55, b=40))
    fig.update_traces(diagonal_visible=False)
    return fig


def curva_kaplan_meier(df: pd.DataFrame, tcol: str, evcol: str):
    """Curva de supervivencia interactiva (Kaplan-Meier) por grupos."""
    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        return None
    d = df[[tcol, evcol]].dropna()
    niveles = d[evcol].unique()
    fig = go.Figure()
    for lv in niveles:
        sub = d[d[evcol] == lv]
        y = (sub[evcol] == lv).astype(int)  # evento = presente en este grupo
        kmf = KaplanMeierFitter()
        kmf.fit(sub[tcol], event_observed=y)
        fig.add_trace(go.Scatter(
            x=kmf.survival_function_.index,
            y=kmf.survival_function_.values.flatten(),
            mode="lines", name=str(lv),
            hovertemplate="t=%{x}: S(t)=%{y:.3f}<extra></extra>",
        ))
    fig.update_layout(title="Curva de supervivencia (Kaplan-Meier)",
                      xaxis_title=tcol, yaxis_title="Probabilidad de supervivencia",
                      template="plotly_white", height=420,
                      margin=dict(t=50, b=40))
    return fig
