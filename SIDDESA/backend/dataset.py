"""Carga del dataset: descompresión, búsqueda de imágenes y validación."""
import io
import json
import shutil
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config, estado


# ---------------------------------------------------------------- utilidades
def leer_gris(ruta, tam=config.TAM_IMAGEN):
    """Lee una imagen (cualquier formato) en escala de grises a tam x tam."""
    with Image.open(ruta) as im:
        im = im.convert("L").resize((tam, tam))
        return np.array(im)


def miniatura_jpeg(ruta, tam=128):
    with Image.open(ruta) as im:
        im = im.convert("RGB")
        im.thumbnail((tam, tam))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def es_comprimido(nombre):
    return nombre.lower().endswith(config.EXT_COMPRIMIDOS)


def _util(nombre):
    """Solo se extraen imágenes y anotaciones XML (se ignora lo demás)."""
    ext = Path(nombre).suffix.lower()
    return ext in config.EXT_IMAGENES or ext == ".xml"


# ---------------------------------------------------------------- descompresión
def descomprimir(archivo, destino, tarea=None):
    archivo = str(archivo)
    nombre = archivo.lower()
    destino.mkdir(parents=True, exist_ok=True)

    if nombre.endswith(".zip"):
        with zipfile.ZipFile(archivo) as z:
            miembros = [m for m in z.infolist() if not m.is_dir() and _util(m.filename)]
            for i, m in enumerate(miembros):
                z.extract(m, destino)          # zipfile evita rutas con ".."
                if tarea and i % 200 == 0:
                    tarea.avanzar(0.05 + 0.45 * i / max(1, len(miembros)),
                                  f"Descomprimiendo {i}/{len(miembros)} archivos")
    elif nombre.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archivo) as t:
            miembros = [m for m in t.getmembers() if m.isfile() and _util(m.name)]
            for i, m in enumerate(miembros):
                try:
                    t.extract(m, destino, filter="data")   # filtro seguro
                except TypeError:                          # Python antiguo
                    if ".." in m.name or m.name.startswith("/"):
                        continue
                    t.extract(m, destino)
                if tarea and i % 200 == 0:
                    tarea.avanzar(0.05 + 0.45 * i / max(1, len(miembros)),
                                  f"Descomprimiendo {i}/{len(miembros)} archivos")
    elif nombre.endswith(".7z"):
        import py7zr
        if tarea:
            tarea.avanzar(0.1, "Descomprimiendo archivo 7z...")
        with py7zr.SevenZipFile(archivo, "r") as z:
            z.extractall(destino)
    else:
        raise ValueError("Formato no soportado. Use ZIP, 7z, TAR o TAR.GZ "
                         "(los archivos RAR deben convertirse a ZIP).")


# ---------------------------------------------------------------- anotaciones
def leer_cajas_xml(carpeta):
    """Busca anotaciones Pascal VOC (.xml) y devuelve {nombre_imagen: [cajas]}."""
    cajas = {}
    for xml in Path(carpeta).rglob("*.xml"):
        try:
            raiz = ET.parse(xml).getroot()
            lista = []
            for obj in raiz.iter("object"):
                b = obj.find("bndbox")
                lista.append([int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")])
            w = int(raiz.find("size/width").text)
            h = int(raiz.find("size/height").text)
            if lista:
                cajas[xml.stem] = {"cajas": lista, "w": w, "h": h}
        except Exception:
            continue    # XML que no es de anotaciones: se ignora
    return cajas


# ---------------------------------------------------------------- escaneo
def escanear(carpeta, tarea=None):
    """Recorre la carpeta buscando imágenes y arma un DataFrame con su información."""
    rutas = sorted(p for p in Path(carpeta).rglob("*")
                   if p.is_file() and p.suffix.lower() in config.EXT_IMAGENES)
    total_encontradas = len(rutas)
    if total_encontradas == 0:
        raise ValueError("No se encontraron imágenes (jpg, png, bmp, tif, webp, gif).")

    cajas = leer_cajas_xml(carpeta)
    filas, invalidas, recortado = [], [], False
    for i, p in enumerate(rutas):
        if len(filas) >= config.MAX_IMAGENES:     # capacidad máxima alcanzada
            recortado = True
            break
        try:
            with Image.open(p) as im:
                ancho, alto = im.size
                formato = (im.format or p.suffix[1:]).upper()
            caja = cajas.get(p.stem)
            filas.append({"ruta": str(p), "nombre": p.name, "etiqueta": p.parent.name,
                          "ancho": ancho, "alto": alto, "formato": formato,
                          "cajas": json.dumps(caja) if caja else ""})
        except Exception:
            invalidas.append(p.name)
        if tarea and i % 250 == 0:
            tarea.avanzar(0.5 + 0.45 * i / len(rutas), f"Verificando imágenes {i}/{len(rutas)}")

    df = pd.DataFrame(filas)
    # Si todas las imágenes están en una sola carpeta, el dataset no tiene etiquetas
    if df["etiqueta"].nunique() < 2:
        df["etiqueta"] = ""
    return df, total_encontradas, recortado, invalidas


def resumen(df, extra=None):
    """Información que se muestra en la pantalla Dataset."""
    con_etiquetas = bool((df["etiqueta"] != "").any())
    info = {
        "id": estado.dataset["id"],
        "total": int(len(df)),
        "con_etiquetas": con_etiquetas,
        "por_etiqueta": df["etiqueta"].value_counts().to_dict() if con_etiquetas else {},
        "por_formato": df["formato"].value_counts().to_dict(),
        "tamanos": (df["ancho"].astype(str) + "x" + df["alto"].astype(str)).value_counts().head(5).to_dict(),
        "con_anotaciones": int((df["cajas"] != "").sum()),
        "muestra": muestra(df),
    }
    if extra:
        info.update(extra)
    return info


def muestra(df, por_clase=4, total=24):
    """Índices de algunas imágenes para mostrar en la galería."""
    if (df["etiqueta"] != "").any():
        partes = [g.sample(min(por_clase, len(g)), random_state=config.SEMILLA)
                  for _, g in df.groupby("etiqueta")]
        sel = pd.concat(partes)
    else:
        sel = df.sample(min(total, len(df)), random_state=config.SEMILLA)
    return [{"idx": int(i), "etiqueta": r["etiqueta"], "nombre": r["nombre"]} for i, r in sel.iterrows()]


# ---------------------------------------------------------------- carga completa
def _activar(id_ds, carpeta, df):
    estado.dataset.update({"id": id_ds, "carpeta": str(carpeta), "df": df})
    estado.clustering = None


def cargar(tarea, origen, nombre_original=None):
    """Tarea: carga un dataset desde un archivo comprimido o una carpeta."""
    t0 = time.time()
    origen = Path(origen)
    if not origen.exists():
        raise ValueError(f"No existe la ruta: {origen}")
    base = (nombre_original or origen.name).split(".")[0][:40]
    id_ds = f"{base}_{datetime.now():%Y%m%d_%H%M%S}"
    carpeta_ds = config.DATASETS_DIR / id_ds
    n = 1
    while carpeta_ds.exists():                    # dos cargas en el mismo segundo
        n += 1
        carpeta_ds = config.DATASETS_DIR / f"{id_ds}_{n}"
    id_ds = carpeta_ds.name
    carpeta_ds.mkdir(parents=True)

    t_desc = 0.0
    if origen.is_dir():
        carpeta_imgs = origen                      # se usa la carpeta tal cual
    elif es_comprimido(origen.name):
        tarea.avanzar(0.02, "Descomprimiendo...")
        carpeta_imgs = carpeta_ds / "imagenes"
        descomprimir(origen, carpeta_imgs, tarea)
        t_desc = time.time() - t0
    else:
        raise ValueError("Indique una carpeta o un archivo ZIP, 7z, TAR o TAR.GZ (los RAR deben convertirse a ZIP).")

    tarea.avanzar(0.5, "Buscando imágenes...")
    t1 = time.time()
    df, encontradas, recortado, invalidas = escanear(carpeta_imgs, tarea)
    df.to_csv(carpeta_ds / "indice.csv", index=False)
    _activar(id_ds, carpeta_ds, df)

    extra = {
        "encontradas": encontradas, "recortado": recortado,
        "invalidas": len(invalidas), "ejemplos_invalidas": invalidas[:5],
        "tiempo_descompresion_s": round(t_desc, 2),
        "tiempo_escaneo_s": round(time.time() - t1, 2),
    }
    return resumen(df, extra)


def listar_anteriores():
    lista = []
    for c in sorted(config.DATASETS_DIR.iterdir(), reverse=True):
        if (c / "indice.csv").exists():
            lista.append({"id": c.name, "imagenes": sum(1 for _ in open(c / "indice.csv", encoding="utf-8")) - 1})
    return lista


def abrir_anterior(id_ds):
    carpeta = config.DATASETS_DIR / id_ds
    df = pd.read_csv(carpeta / "indice.csv", keep_default_na=False)
    if not Path(df["ruta"].iloc[0]).exists():
        raise ValueError("Las imágenes de este dataset ya no existen en el disco.")
    _activar(id_ds, carpeta, df)
    return resumen(df)


def eliminar_anterior(id_ds):
    carpeta = config.DATASETS_DIR / id_ds
    if estado.dataset["id"] == id_ds:
        estado.dataset.update({"id": None, "carpeta": None, "df": None})
    shutil.rmtree(carpeta, ignore_errors=True)


def requerir_dataset():
    if estado.dataset["df"] is None:
        raise ValueError("Primero cargue un dataset en la pantalla 'Dataset'.")
    return estado.dataset["df"]


def carpeta_actual():
    return Path(estado.dataset["carpeta"])


def etiquetas_por_fuente(fuente):
    """Devuelve la clase de cada imagen según la fuente elegida:
    'carpetas' = nombre de la subcarpeta, 'clusters' = nombres dados tras el clustering."""
    df = requerir_dataset()
    if fuente == "clusters":
        archivo = config.DATASETS_DIR / estado.dataset["id"] / "clases_cluster.csv"
        if not archivo.exists():
            raise ValueError("Aún no se han nombrado los grupos del clustering para este dataset.")
        return pd.read_csv(archivo, keep_default_na=False)["clase_cluster"]
    if not (df["etiqueta"] != "").any():
        raise ValueError("El dataset no tiene subcarpetas por clase. Use la fuente 'clusters'.")
    return df["etiqueta"]


def fuentes_disponibles():
    if estado.dataset["df"] is None:
        return []
    f = []
    if (estado.dataset["df"]["etiqueta"] != "").any():
        f.append("carpetas")
    if (config.DATASETS_DIR / estado.dataset["id"] / "clases_cluster.csv").exists():
        f.append("clusters")
    return f
