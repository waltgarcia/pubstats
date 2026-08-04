# -*- coding: utf-8 -*-
"""
reporte_pdf.py — Genera el reporte estadístico en PDF (formato publicación)
usando reportlab. Convierte los resultados del análisis en un documento
estructurado: portada, métodos, resultados con tablas.

Uso desde app.py:
    import reporte_pdf
    pdf_bytes = reporte_pdf.generar_pdf(titulo, autores, df, perfil, resultados)
    st.download_button("PDF", pdf_bytes, "reporte.pdf", "application/pdf")
"""
import io
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable,
)

import chat

MAGENTA = colors.HexColor("#D6007A")
GRIS = colors.HexColor("#444444")


def _estilos():
    ss = getSampleStyleSheet()
    estilos = {
        "titulo": ParagraphStyle("Titulo", parent=ss["Title"], fontSize=20,
                                 textColor=MAGENTA, spaceAfter=4, alignment=TA_CENTER),
        "subtitulo": ParagraphStyle("Sub", parent=ss["Italic"], fontSize=11,
                                    textColor=GRIS, alignment=TA_CENTER, spaceAfter=18),
        "h1": ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15,
                             textColor=MAGENTA, spaceBefore=14, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12,
                             textColor=GRIS, spaceBefore=10, spaceAfter=4),
        "cuerpo": ParagraphStyle("Cuerpo", parent=ss["BodyText"], fontSize=9.5,
                                 leading=13, alignment=TA_JUSTIFY, spaceAfter=6),
        "nota": ParagraphStyle("Nota", parent=ss["BodyText"], fontSize=8.5,
                               textColor=GRIS, alignment=TA_JUSTIFY),
        "celda": ParagraphStyle("Celda", fontSize=8, leading=10),
        "celda_head": ParagraphStyle("CeldaHead", fontSize=8, leading=10,
                                     textColor=colors.white, fontName="Helvetica-Bold"),
    }
    return estilos


def _tabla(df, estilos):
    """Convierte un DataFrame a tabla reportlab (con escape de texto)."""
    if df is None or len(df) == 0:
        return []
    def esc(v):
        if v is None:
            return ""
        s = str(v)
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    head = [Paragraph(esc(c), estilos["celda_head"]) for c in df.columns]
    filas = [head]
    for _, r in df.iterrows():
        filas.append([Paragraph(esc(r[c]), estilos["celda"]) for c in df.columns])

    # ancho usable de la página: letter (8.5in) - márgenes 0.8in*2 = 6.9in = 496.8pt
    ncols = len(df.columns)
    padding = 2 if ncols >= 10 else (3 if ncols >= 7 else 4)
    usable_pt = 496.8
    ancho_min_pt = 26 if ncols >= 10 else 36
    ancho_total = max(usable_pt, ancho_min_pt * ncols)
    ancho_col = ancho_total / ncols
    tabla = Table(filas, colWidths=[ancho_col] * ncols, repeatRows=1)
    tabla.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), MAGENTA),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7F7F7")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), padding),
        ("RIGHTPADDING", (0, 0), (-1, -1), padding),
    ]))
    return [tabla, Spacer(1, 8)]


def generar_pdf(titulo: str, autores: str, df, perfil: str, resultados) -> bytes:
    """Genera el PDF completo del reporte. Devuelve bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title=titulo, author=autores or "PubStats")
    est = _estilos()
    info = __import__("perfiles").perfil_info(perfil)
    historia = []

    # ---- Portada ----
    historia.append(Paragraph("PUBSTATS", ParagraphStyle(
        "Logo", parent=est["titulo"], fontSize=26, spaceAfter=2)))
    historia.append(Paragraph("Análisis estadístico para publicaciones",
                              est["subtitulo"]))
    historia.append(Spacer(1, 20))
    historia.append(Paragraph(titulo, est["titulo"]))
    if autores:
        historia.append(Paragraph(autores, est["subtitulo"]))
    historia.append(Spacer(1, 12))
    historia.append(HRFlowable(width="100%", thickness=1.2, color=MAGENTA))
    historia.append(Spacer(1, 12))
    historia.append(Paragraph(f"<b>Perfil:</b> {info['nombre']}", est["cuerpo"]))
    historia.append(Paragraph(
        f"<b>Dataset:</b> {df.shape[0]} observaciones × {df.shape[1]} variables",
        est["cuerpo"]))
    historia.append(Paragraph(
        f"<b>Fecha de generación:</b> "
        f"{__import__('datetime').datetime.now().strftime('%d/%m/%Y %H:%M')}",
        est["cuerpo"]))
    historia.append(PageBreak())

    # ---- Métodos ----
    historia.append(Paragraph("Métodos", est["h1"]))
    historia.append(Paragraph(
        "Se realizó un análisis estadístico con el perfil "
        f"<b>{info['nombre']}</b>. {info['desc']}", est["cuerpo"]))
    historia.append(Paragraph("Análisis incluidos:", est["h2"]))
    for item in info["incluye"]:
        historia.append(Paragraph(f"• {item}", est["cuerpo"]))
    historia.append(Paragraph("Los valores de p<0.05 se consideraron "
                              "estadísticamente significativos. Todos los "
                              "intervalos se reportan al 95% de confianza.",
                              est["nota"]))

    # ---- Resultados ----
    historia.append(Paragraph("Resultados", est["h1"]))

    # Interpretación automática
    historia.append(Paragraph("Interpretación", est["h2"]))
    historia.append(Paragraph(chat.interpretar_resultados(perfil, resultados),
                              est["cuerpo"]))

    # Descriptivos
    if resultados.get("descriptivos") is not None:
        historia.append(Paragraph("Estadística descriptiva", est["h2"]))
        historia.extend(_tabla(resultados["descriptivos"].round(3), est))

    # Frecuencias
    if resultados.get("frecuencias"):
        for col, tabla in list(resultados["frecuencias"].items())[:5]:
            historia.append(Paragraph(f"Frecuencias: {col}", est["h2"]))
            historia.extend(_tabla(tabla.round(2), est))

    # Pruebas
    if resultados.get("pruebas") is not None:
        historia.append(Paragraph("Pruebas inferenciales", est["h2"]))
        pr = resultados["pruebas"].drop(columns=["p_raw"], errors="ignore")
        historia.extend(_tabla(pr, est))

    # Regresión
    if resultados.get("regresion"):
        rg = resultados["regresion"]
        historia.append(Paragraph("Regresión lineal", est["h2"]))
        historia.append(Paragraph(
            f"Dependiente: {rg['target']} · R²={rg['r2']} · R² adj={rg['r2_adj']} "
            f"· p global={rg['f_p']} · n={rg['n']}", est["cuerpo"]))
        historia.extend(_tabla(rg["tabla"], est))

    # Modelos
    if resultados.get("modelos"):
        modelos = resultados["modelos"]
        if modelos.get("logistica"):
            historia.append(Paragraph("Regresión logística", est["h2"]))
            lg = modelos["logistica"]
            historia.append(Paragraph(
                f"Outcome: {lg['outcome']} · AUC-ROC: {lg['auc']} · n: {lg['n']}",
                est["cuerpo"]))
            historia.extend(_tabla(lg["tabla"], est))
        if modelos.get("cox"):
            historia.append(Paragraph("Modelo de Cox", est["h2"]))
            cx = modelos["cox"]
            historia.append(Paragraph(
                f"Tiempo: {cx['time']} · Evento: {cx['evento']} · n: {cx['n']}",
                est["cuerpo"]))
            historia.extend(_tabla(cx["tabla"], est))
        if modelos.get("supervivencia") and not modelos["supervivencia"].get("error"):
            sv = modelos["supervivencia"]
            historia.append(Paragraph("Análisis de supervivencia", est["h2"]))
            historia.append(Paragraph(
                f"Mediana de supervivencia: {sv['mediana_supervivencia']} "
                f"unidades de {sv['time']} · n: {sv['n']}", est["cuerpo"]))
        if modelos.get("meta"):
            historia.append(Paragraph("Meta-análisis (SMD efecto fijo)", est["h2"]))
            mt = modelos["meta"]
            historia.append(Paragraph(
                f"SMD pooled: {mt['smd_pooled']} (IC95% {mt['ic95'][0]} a "
                f"{mt['ic95'][1]}) · Z={mt['z']} · p={mt['p']} · "
                f"k={mt['k_estudios']} comparaciones", est["cuerpo"]))
            historia.extend(_tabla(mt["tabla"], est))
        if modelos.get("pca"):
            pc = modelos["pca"]
            historia.append(Paragraph("PCA", est["h2"]))
            historia.append(Paragraph(
                f"Varianza acumulada: {pc['varianza_acumulada']*100:.1f}%",
                est["cuerpo"]))
            historia.extend(_tabla(pc["cargas"], est))
        if modelos.get("clusters"):
            cl = modelos["clusters"]
            historia.append(Paragraph("Clustering K-means", est["h2"]))
            historia.append(Paragraph(
                f"k={cl['k']} · n={cl['n']} · inercia={cl['inercia']} · "
                f"distribución: {cl['n_por_cluster']}", est["cuerpo"]))
            historia.extend(_tabla(cl["centroides"], est))

    # ---- Pie ----
    historia.append(Spacer(1, 20))
    historia.append(HRFlowable(width="100%", thickness=0.6, color=GRIS))
    historia.append(Paragraph(
        "Reporte generado con PubStats — plataforma de análisis estadístico "
        "para publicaciones. Los resultados deben interpretarse junto con el "
        "diseño del estudio y los supuestos de cada prueba.", est["nota"]))

    doc.build(historia)
    return buf.getvalue()
