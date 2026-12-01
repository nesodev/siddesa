"""Estado global de la aplicación (dataset actual, dispositivo, modelos en memoria)."""
import torch

# Dataset cargado actualmente (lo llena dataset.py)
dataset = {
    "id": None,         # nombre de la carpeta del dataset
    "carpeta": None,    # ruta de la carpeta descomprimida
    "df": None,         # DataFrame con: ruta, etiqueta, ancho, alto, formato, cajas
}

# Resultados del último clustering (lo llena ia/clustering.py)
clustering = None

# Dispositivo de cómputo elegido por el usuario: "cpu" o "cuda"
_dispositivo = "cpu"


def gpu_disponible():
    return torch.cuda.is_available()


def nombre_gpu():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def get_dispositivo():
    """Devuelve el torch.device a usar. Si se eligió GPU pero no existe, usa CPU."""
    if _dispositivo == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_dispositivo(nombre):
    global _dispositivo
    if nombre == "cuda" and not torch.cuda.is_available():
        raise ValueError("No se detectó una GPU NVIDIA compatible con CUDA.")
    _dispositivo = nombre
    return str(get_dispositivo())
