"""Generador de reportes: CSV y PDF del historial de inspecciones."""
import os
from datetime import datetime

import pandas as pd
from fpdf import FPDF

from . import config, graficos, historial


def exportar_csv():
    registros = historial.listar(limite=1000000)
    ruta = config.REPORTES_DIR / f"historial_{datetime.now():%Y%m%d_%H%M%S}.csv"
    columnas = ["id", "fecha", "archivo", "clase", "confianza", "severidad", "categoria", "dispositivo", "tiempo_ms", "revisar"]
    pd.DataFrame(registros, columns=columnas).to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def _texto(t):
    """fpdf con fuentes básicas solo admite latin-1."""
    return str(t).encode("latin-1", "replace").decode("latin-1")


def exportar_pdf(max_imagenes=30):
    registros = historial.listar(limite=max_imagenes)
    stats = historial.estadisticas()
    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _texto("SIDDESA - Reporte de inspecciones"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _texto(f"Generado: {datetime.now():%Y-%m-%d %H:%M}   |   Total de inspecciones: {stats['total']}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    if stats["por_clase"]:
        fig, (a1, a2) = graficos.plt.subplots(1, 2, figsize=(9, 3))
        a1.bar(list(stats["por_clase"]), list(stats["por_clase"].values()), color="#1f4e79")
        a1.set_title("Defectos detectados"); graficos.plt.setp(a1.get_xticklabels(), rotation=30, ha="right")
        a2.bar(list(stats["por_categoria"]), list(stats["por_categoria"].values()), color="#c55a11")
        a2.set_title("Categoría de decisión")
        tmp = config.REPORTES_DIR / "_grafico.png"
        fig.savefig(tmp, dpi=120, bbox_inches="tight"); graficos.plt.close(fig)
        pdf.image(str(tmp), w=180)
        os.remove(tmp)
        pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, _texto(f"Últimas {len(registros)} inspecciones"), new_x="LMARGIN", new_y="NEXT")
    for r in registros:
        if pdf.get_y() > 245:
            pdf.add_page()
        y = pdf.get_y()
        for i, clave in enumerate(("imagen", "gradcam")):
            if r[clave] and os.path.exists(r[clave]):
                pdf.image(r[clave], x=10 + i * 32, y=y, w=30, h=30)
        pdf.set_xy(76, y)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _texto(f"#{r['id']}  {r['archivo']}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        lineas = [f"Fecha: {r['fecha']}   Dispositivo: {r['dispositivo']}   Tiempo: {r['tiempo_ms']:.0f} ms",
                  f"Clase: {r['clase']}   Confianza: {r['confianza'] * 100:.1f} %",
                  f"Severidad: {r['severidad']:.1f}   Decisión: {r['categoria']}",
                  "REQUIERE REVISIÓN HUMANA (baja confianza)" if r["revisar"] else ""]
        for linea in lineas:
            pdf.set_x(76)
            pdf.cell(0, 5, _texto(linea), new_x="LMARGIN", new_y="NEXT")
        pdf.set_y(y + 33)

    ruta = config.REPORTES_DIR / f"reporte_{datetime.now():%Y%m%d_%H%M%S}.pdf"
    pdf.output(str(ruta))
    return ruta
