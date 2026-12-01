"""SIDDESA - Backend (API REST con FastAPI).

Capa de aplicación: recibe las solicitudes del frontend, valida las entradas,
llama a los módulos de IA y devuelve los resultados en JSON.
"""
import base64
import io
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import config, conocimiento, dataset, estado, historial, reportes, tareas
from .ia import clasificacion, clustering, preprocesamiento, resumen, series, severidad

app = FastAPI(title="SIDDESA", version="1.0")


@app.exception_handler(ValueError)
def error_validacion(request: Request, exc: ValueError):
    """Los errores de validación se muestran al usuario con un mensaje claro."""
    return JSONResponse(status_code=400, content={"detalle": str(exc)})


def _b64(imagen_pil, formato="PNG"):
    buf = io.BytesIO()
    imagen_pil.save(buf, format=formato)
    return f"data:image/{formato.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _abrir_imagen(contenido, nombre):
    if Path(nombre).suffix.lower() not in config.EXT_IMAGENES:
        raise ValueError(f"'{nombre}' no es una imagen válida (use JPG, PNG, BMP, TIF...).")
    try:
        im = Image.open(io.BytesIO(contenido))
        im.load()
        return im
    except Exception:
        raise ValueError(f"No se pudo leer la imagen '{nombre}'.")


# ======================================================================= sistema
@app.get("/api/sistema")
def sistema():
    df = estado.dataset["df"]
    info_clf = clasificacion.info_modelo()
    sev = severidad.cargar_modelo()
    return {
        "gpu_disponible": estado.gpu_disponible(), "nombre_gpu": estado.nombre_gpu(),
        "dispositivo": str(estado.get_dispositivo()), "torch": torch.__version__,
        "dataset": {"id": estado.dataset["id"], "total": len(df)} if df is not None else None,
        "clasificador": {k: info_clf[k] for k in ("clases", "exactitud", "fecha", "dispositivo")} if info_clf else None,
        "severidad": {"modelo": sev["nombre"], "fecha": sev["fecha"]} if sev else None,
        "conocimiento": len(conocimiento.cargar()["clases"]),
        "historial": historial.estadisticas(),
        "mt5_instalado": resumen.mt5_instalado(),
    }


@app.post("/api/sistema/dispositivo")
def cambiar_dispositivo(datos: dict = Body(...)):
    return {"dispositivo": estado.set_dispositivo(datos.get("dispositivo", "cpu"))}


@app.get("/api/tareas/{id_tarea}")
def ver_tarea(id_tarea: str):
    t = tareas.obtener(id_tarea)
    if t is None:
        raise ValueError("Tarea no encontrada.")
    return t.a_dict()


# ======================================================================= dataset
@app.post("/api/dataset/subir")
def subir_dataset(archivo: UploadFile = File(...)):
    if not dataset.es_comprimido(archivo.filename):
        raise ValueError("Suba un archivo ZIP, 7z, TAR o TAR.GZ.")
    destino = config.SUBIDAS_DIR / Path(archivo.filename).name
    with open(destino, "wb") as f:
        shutil.copyfileobj(archivo.file, f, length=4 * 1024 * 1024)
    return {"tarea": tareas.lanzar("Cargar dataset", dataset.cargar, destino, archivo.filename)}


@app.post("/api/dataset/ruta")
def dataset_desde_ruta(datos: dict = Body(...)):
    ruta = (datos.get("ruta") or "").strip().strip('"')
    if not ruta:
        raise ValueError("Escriba la ruta de una carpeta o archivo comprimido.")
    return {"tarea": tareas.lanzar("Cargar dataset", dataset.cargar, ruta)}


@app.get("/api/dataset")
def dataset_actual():
    df = estado.dataset["df"]
    return dataset.resumen(df) if df is not None else None


@app.get("/api/dataset/anteriores")
def datasets_anteriores():
    return dataset.listar_anteriores()


@app.post("/api/dataset/abrir")
def abrir_dataset(datos: dict = Body(...)):
    return dataset.abrir_anterior(datos["id"])


@app.delete("/api/dataset/{id_ds}")
def borrar_dataset(id_ds: str):
    dataset.eliminar_anterior(id_ds)
    return {"ok": True}


@app.get("/api/dataset/imagenes")
def explorar_imagenes(pagina: int = 1, por_pagina: int = 48, etiqueta: str = ""):
    df = dataset.requerir_dataset()
    sel = df[df["etiqueta"] == etiqueta] if etiqueta else df
    ini = (pagina - 1) * por_pagina
    parte = sel.iloc[ini:ini + por_pagina]
    return {"total": len(sel), "pagina": pagina, "paginas": max(1, -(-len(sel) // por_pagina)),
            "imagenes": [{"idx": int(i), "nombre": r["nombre"], "etiqueta": r["etiqueta"]} for i, r in parte.iterrows()]}


@app.get("/api/imagen/{idx}")
def imagen(idx: int, tam: int = 128):
    df = dataset.requerir_dataset()
    return Response(dataset.miniatura_jpeg(df["ruta"].iloc[idx], tam), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/api/fuentes")
def fuentes():
    return dataset.fuentes_disponibles()


def _preparar(tarea):
    dataset.requerir_dataset()
    preprocesamiento.embeddings_dataset(tarea, 0.0, 0.6)
    preprocesamiento.caracteristicas_dataset(tarea, 0.6, 1.0)
    return {"ok": True}


@app.post("/api/dataset/preparar")
def preparar():
    return {"tarea": tareas.lanzar("Extraer características", _preparar)}


# ======================================================================= M1 clasificación
@app.post("/api/clasificacion/entrenar")
def entrenar_clasificador(datos: dict = Body(...)):
    dataset.requerir_dataset()
    return {"tarea": tareas.lanzar("Entrenar clasificador", clasificacion.entrenar, datos.get("fuente", "carpetas"),
                                   int(datos.get("epocas_fase1", 5)), int(datos.get("epocas_fase2", 3)))}


@app.get("/api/clasificacion/metricas")
def metricas_clasificador():
    return clasificacion.metricas()


@app.post("/api/clasificacion/predecir")
def predecir(archivos: list[UploadFile] = File(...), umbral: float = Form(0.70)):
    resultados = []
    t_lote = time.time()
    for archivo in archivos:
        t0 = time.time()
        im = _abrir_imagen(archivo.file.read(), archivo.filename)
        pred = clasificacion.predecir_imagen(im)
        sev = severidad.evaluar(pred["gris"], pred["clase"])
        clase_kb = conocimiento.buscar_por_nombre(pred["clase"])
        revisar = pred["confianza"] < umbral
        tiempo_ms = (time.time() - t0) * 1000
        id_reg, ruta_img, ruta_cam = historial.registrar(
            archivo.filename, pred["clase"], pred["confianza"], sev["severidad"], sev["categoria"],
            estado.get_dispositivo().type.upper(), tiempo_ms, revisar)
        original = Image.fromarray(pred["gris"])
        original.save(ruta_img)
        pred["gradcam"].save(ruta_cam)
        resultados.append({
            "id": id_reg, "archivo": archivo.filename, "clase": pred["clase"],
            "confianza": round(pred["confianza"], 4), "probabilidades": pred["probabilidades"],
            "revisar": revisar, "severidad": sev, "tiempo_ms": round(tiempo_ms, 1),
            "imagen": _b64(original), "gradcam": _b64(pred["gradcam"]),
            "mantenimiento": {"nombre": clase_kb["nombre"], "texto": clase_kb["mantenimiento"],
                              "criticidad": clase_kb["criticidad"]} if clase_kb else None,
        })
    return {"resultados": resultados, "tiempo_total_s": round(time.time() - t_lote, 2),
            "dispositivo": estado.get_dispositivo().type.upper()}


# ======================================================================= M2 clustering
@app.post("/api/clustering/buscar_k")
def buscar_k(datos: dict = Body(...)):
    dataset.requerir_dataset()
    return {"tarea": tareas.lanzar("Buscar K", clustering.buscar_k, 2, int(datos.get("k_max", 10)))}


@app.post("/api/clustering/ejecutar")
def ejecutar_clustering(datos: dict = Body(...)):
    dataset.requerir_dataset()
    return {"tarea": tareas.lanzar("Clustering", clustering.ejecutar, datos.get("algoritmo", "kmeans"),
                                   int(datos.get("k", 6)), datos.get("eps"), int(datos.get("min_muestras", 10)),
                                   datos.get("proyeccion", "tsne"), float(datos.get("umbral", 0.5)))}


@app.post("/api/clustering/nombrar")
def nombrar_grupos(datos: dict = Body(...)):
    return clustering.nombrar(datos.get("asignaciones", []))


# ======================================================================= M3 severidad
@app.post("/api/severidad/entrenar")
def entrenar_severidad(datos: dict = Body(...)):
    dataset.requerir_dataset()
    return {"tarea": tareas.lanzar("Entrenar severidad", severidad.entrenar, datos.get("fuente") or None,
                                   float(datos.get("u_obs", 35)), float(datos.get("u_rech", 65)))}


@app.get("/api/severidad")
def info_severidad():
    return severidad.resumen()


@app.post("/api/severidad/evaluar")
def evaluar_severidad(archivo: UploadFile = File(...), clase: str = Form("")):
    t0 = time.time()
    im = _abrir_imagen(archivo.file.read(), archivo.filename)
    gris = np.array(im.convert("L").resize((config.TAM_IMAGEN, config.TAM_IMAGEN)))
    res = severidad.evaluar(gris, clase or None)
    res["tiempo_ms"] = round((time.time() - t0) * 1000, 1)
    res["imagen"] = _b64(Image.fromarray(gris))
    return res


# ======================================================================= M4 series temporales
@app.post("/api/series/analizar")
def analizar_series(fuente: str = Form("sintetica"), periodo: str = Form("D"), horizonte: int = Form(14),
                    limite: str = Form(""), archivo: UploadFile | None = File(None)):
    contenido = archivo.file.read() if archivo is not None else None
    if fuente == "csv" and not contenido:
        raise ValueError("Seleccione un archivo CSV.")
    return {"tarea": tareas.lanzar("Series temporales", series.analizar, fuente, contenido,
                                   periodo, horizonte, limite or None)}


# ======================================================================= M5 resumen
@app.get("/api/resumen/ejemplo")
def texto_ejemplo():
    archivo = config.TEXTOS_DIR / "informe_inspeccion_ejemplo.txt"
    return {"texto": archivo.read_text(encoding="utf-8") if archivo.exists() else ""}


@app.post("/api/resumen/leer")
async def leer_texto(archivo: UploadFile = File(...)):
    return {"texto": resumen.leer_archivo(archivo.filename, await archivo.read())}


@app.post("/api/resumen/extractivo")
def resumen_extractivo(datos: dict = Body(...)):
    t0 = time.time()
    texto = datos.get("texto", "")
    res = resumen.textrank(texto, datos.get("n_oraciones"), datos.get("porcentaje"))
    p_orig, p_res = len(texto.split()), len(res["resumen"].split())
    res["palabras_original"], res["palabras_resumen"] = p_orig, p_res
    res["compresion"] = round(1 - p_res / max(1, p_orig), 3)
    if datos.get("referencia"):
        res["rouge"] = resumen.rouge(res["resumen"], datos["referencia"])
    res["tiempo_ms"] = round((time.time() - t0) * 1000, 1)
    return res


@app.post("/api/resumen/abstractivo")
def resumen_abstractivo(datos: dict = Body(...)):
    if not resumen.mt5_instalado():
        resumen.abstractivo(None, "")    # lanza el mensaje de instalación
    return {"tarea": tareas.lanzar("Resumen abstractivo", resumen.abstractivo, datos.get("texto", ""))}


# ======================================================================= base de conocimiento
@app.get("/api/conocimiento")
def ver_conocimiento():
    return conocimiento.resumen_publico()


@app.put("/api/conocimiento/{id_clase}")
def editar_conocimiento(id_clase: int, datos: dict = Body(...)):
    conocimiento.editar(id_clase, datos)
    return {"ok": True}


@app.delete("/api/conocimiento/{id_clase}")
def borrar_conocimiento(id_clase: int):
    conocimiento.eliminar(id_clase)
    return {"ok": True}


@app.get("/api/conocimiento/exportar")
def exportar_conocimiento():
    if not config.BASE_CONOCIMIENTO.exists():
        raise ValueError("La base de conocimiento está vacía.")
    return FileResponse(config.BASE_CONOCIMIENTO, filename="base_conocimiento.json")


@app.post("/api/conocimiento/importar")
async def importar_conocimiento(archivo: UploadFile = File(...)):
    return {"clases": conocimiento.importar(await archivo.read())}


# ======================================================================= historial y reportes
@app.get("/api/historial")
def ver_historial():
    return {"registros": historial.listar(), "estadisticas": historial.estadisticas()}


@app.get("/api/historial/imagen/{id_reg}")
def imagen_historial(id_reg: int, tipo: str = "imagen"):
    ruta = config.HISTORIAL_IMG_DIR / (f"{id_reg}.png" if tipo == "imagen" else f"{id_reg}_cam.png")
    if not ruta.exists():
        raise ValueError("Imagen no encontrada.")
    return FileResponse(ruta)


@app.get("/api/historial/csv")
def historial_csv():
    ruta = reportes.exportar_csv()
    return FileResponse(ruta, filename=ruta.name)


@app.get("/api/historial/pdf")
def historial_pdf():
    ruta = reportes.exportar_pdf()
    return FileResponse(ruta, filename=ruta.name)


@app.delete("/api/historial")
def borrar_historial():
    historial.borrar_todo()
    return {"ok": True}


# ======================================================================= frontend
app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")


@app.get("/")
def inicio():
    return FileResponse(config.FRONTEND_DIR / "index.html")
