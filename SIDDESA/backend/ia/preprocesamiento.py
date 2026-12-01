"""Preprocesamiento compartido: lectura de imágenes, embeddings y características de textura."""
import json

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .. import config, estado

# Normalización de ImageNet (la red preentrenada fue entrenada así)
MEDIA = [0.485, 0.456, 0.406]
DESV = [0.229, 0.224, 0.225]

transform_base = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),          # gris -> 3 canales
    transforms.Resize((config.TAM_IMAGEN, config.TAM_IMAGEN)),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA, DESV),
])

# Aumento de datos (solo para entrenamiento): giros, rotaciones, brillo y contraste
transform_aumento = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((config.TAM_IMAGEN, config.TAM_IMAGEN)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEDIA, DESV),
])


class ImagenesDataset(Dataset):
    def __init__(self, rutas, etiquetas=None, transform=transform_base):
        self.rutas = list(rutas)
        self.etiquetas = list(etiquetas) if etiquetas is not None else [0] * len(self.rutas)
        self.transform = transform

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        with Image.open(self.rutas[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.etiquetas[i]


# ------------------------------------------------------------------ embeddings
_extractor = {}


def extractor():
    """MobileNetV2 preentrenada en ImageNet (congelada) para obtener embeddings.
    Se usa la red base sin reentrenar para que los embeddings sean comparables
    entre distintos datasets (lo necesita la base de conocimiento)."""
    disp = estado.get_dispositivo()
    clave = str(disp)
    if clave not in _extractor:
        red = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        modelo = torch.nn.Sequential(red.features, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        _extractor.clear()
        _extractor[clave] = modelo.eval().to(disp)
    return _extractor[clave]


@torch.no_grad()
def embeddings_de_rutas(rutas, tarea=None, desde=0.0, hasta=1.0):
    modelo = extractor()
    disp = estado.get_dispositivo()
    loader = DataLoader(ImagenesDataset(rutas), batch_size=64, num_workers=0)
    salida = []
    for i, (x, _) in enumerate(loader):
        salida.append(modelo(x.to(disp)).cpu().numpy())
        if tarea:
            hechas = min((i + 1) * 64, len(rutas))
            tarea.avanzar(desde + (hasta - desde) * hechas / len(rutas),
                          f"Extrayendo embeddings {hechas}/{len(rutas)} ({disp.type.upper()})")
    return np.vstack(salida).astype(np.float32)


def embeddings_dataset(tarea=None, desde=0.0, hasta=1.0):
    """Embeddings de todo el dataset actual (se guardan en caché en disco)."""
    df = estado.dataset["df"]
    archivo = config.DATASETS_DIR / estado.dataset["id"] / "embeddings.npy"
    if archivo.exists():
        emb = np.load(archivo)
        if len(emb) == len(df):
            return emb
    emb = embeddings_de_rutas(df["ruta"], tarea, desde, hasta)
    np.save(archivo, emb)
    return emb


# ------------------------------------------------------------- características
NOMBRES_LBP = [f"lbp_{i}" for i in range(10)]


def area_anotada(gris, cajas_json):
    """Proporción de área cubierta por las cajas delimitadoras del XML."""
    h, w = gris.shape
    info = json.loads(cajas_json)
    mascara = np.zeros((h, w), np.uint8)
    sx, sy = w / info["w"], h / info["h"]
    for x1, y1, x2, y2 in info["cajas"]:
        mascara[int(y1 * sy):int(y2 * sy), int(x1 * sx):int(x2 * sx)] = 1
    return float(mascara.mean())


def area_segmentada(gris):
    """Proporción de área con defecto estimada por segmentación con umbral adaptativo
    (diferencia con el fondo suavizado + umbral de Otsu)."""
    suave = cv2.GaussianBlur(gris, (31, 31), 0)
    diferencia = cv2.absdiff(gris, suave)
    umbral, _ = cv2.threshold(diferencia, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = (diferencia > max(umbral, 15)).astype(np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mascara = cv2.dilate(mascara, np.ones((5, 5), np.uint8))
    return float(mascara.mean())


def caracteristicas_textura(gris, cajas_json=""):
    """Vector de textura y forma de una imagen en gris (200x200)."""
    q = (gris // 4).astype(np.uint8)          # 64 niveles de gris (más rápido)
    glcm = graycomatrix(q, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=64,
                        symmetric=True, normed=True)
    lbp = local_binary_pattern(gris, 8, 1, "uniform")
    hist_lbp, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    c = {
        "glcm_contraste": graycoprops(glcm, "contrast").mean(),
        "glcm_energia": graycoprops(glcm, "energy").mean(),
        "glcm_homogeneidad": graycoprops(glcm, "homogeneity").mean(),
        "glcm_correlacion": graycoprops(glcm, "correlation").mean(),
        "int_media": gris.mean(), "int_desv": gris.std(),
        "int_p5": np.percentile(gris, 5), "int_p95": np.percentile(gris, 95),
        # el modelo usa siempre el área segmentada (disponible en cualquier imagen nueva)
        "area_afectada": area_segmentada(gris),
        # el área anotada (XML) se usa, si existe, para calcular el índice objetivo
        "area_anotada": area_anotada(gris, cajas_json) if cajas_json else np.nan,
    }
    c.update(dict(zip(NOMBRES_LBP, hist_lbp)))
    return c, ("anotaciones" if cajas_json else "segmentacion")


def caracteristicas_dataset(tarea=None, desde=0.0, hasta=1.0):
    """Características de textura de todo el dataset (con caché en disco)."""
    from ..dataset import leer_gris
    df = estado.dataset["df"]
    archivo = config.DATASETS_DIR / estado.dataset["id"] / "caracteristicas.csv"
    if archivo.exists():
        car = pd.read_csv(archivo)
        if len(car) == len(df) and "area_anotada" in car.columns:
            return car
    filas = []
    for i, (ruta, cajas) in enumerate(zip(df["ruta"], df["cajas"])):
        c, fuente = caracteristicas_textura(leer_gris(ruta), cajas)
        c["fuente_area"] = fuente
        filas.append(c)
        if tarea and i % 100 == 0:
            tarea.avanzar(desde + (hasta - desde) * i / len(df),
                          f"Calculando textura (GLCM, LBP) {i}/{len(df)}")
    car = pd.DataFrame(filas)
    car.to_csv(archivo, index=False)
    return car
