"""Configuración general de SIDDESA: rutas y constantes."""
import os
from pathlib import Path

# Carpeta raíz del proyecto (un nivel arriba de backend/)
RAIZ = Path(__file__).resolve().parent.parent

DATA_DIR = RAIZ / "data"
DATASETS_DIR = DATA_DIR / "datasets"      # datasets descomprimidos
SUBIDAS_DIR = DATA_DIR / "subidas"        # archivos subidos desde el navegador
TEXTOS_DIR = DATA_DIR / "textos"          # textos de ejemplo para el resumen
ARTIFACTS_DIR = RAIZ / "artifacts"
MODELOS_DIR = ARTIFACTS_DIR / "modelos"
REPORTES_DIR = ARTIFACTS_DIR / "reportes"
HISTORIAL_IMG_DIR = ARTIFACTS_DIR / "historial"
FRONTEND_DIR = RAIZ / "frontend"

BD_HISTORIAL = ARTIFACTS_DIR / "siddesa.db"
BASE_CONOCIMIENTO = ARTIFACTS_DIR / "base_conocimiento.json"

# Los pesos preentrenados de MobileNetV2 se guardan dentro del proyecto
# para que la app funcione sin internet después de instalarla.
os.environ.setdefault("TORCH_HOME", str(ARTIFACTS_DIR / "torch"))

for carpeta in [DATASETS_DIR, SUBIDAS_DIR, TEXTOS_DIR, MODELOS_DIR,
                REPORTES_DIR, HISTORIAL_IMG_DIR]:
    carpeta.mkdir(parents=True, exist_ok=True)

# Parámetros generales
MAX_IMAGENES = 10000                 # capacidad máxima de un dataset
TAM_IMAGEN = 200                     # las imágenes se leen a 200 x 200 (informe)
SEMILLA = 42                         # semilla fija para reproducibilidad
EXT_IMAGENES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
EXT_COMPRIMIDOS = (".zip", ".7z", ".tar", ".tar.gz", ".tgz")
