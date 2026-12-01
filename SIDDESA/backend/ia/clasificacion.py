"""Módulo 1: Clasificación de imágenes con MobileNetV2 (transferencia de aprendizaje) y Grad-CAM."""
import json
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from .. import config, estado, graficos
from ..dataset import etiquetas_por_fuente, requerir_dataset
from . import preprocesamiento as pp

ARCHIVO_MODELO = config.MODELOS_DIR / "clasificador.pt"
ARCHIVO_INFO = config.MODELOS_DIR / "clasificador.json"

# Gestor de modelos: el clasificador se carga una sola vez y queda en memoria
_cache = {"modelo": None, "info": None, "disp": None}


def crear_modelo(n_clases, preentrenado=True):
    pesos = models.MobileNet_V2_Weights.IMAGENET1K_V1 if preentrenado else None
    red = models.mobilenet_v2(weights=pesos)
    red.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, n_clases))
    return red


def info_modelo():
    if ARCHIVO_INFO.exists():
        with open(ARCHIVO_INFO, encoding="utf-8") as f:
            return json.load(f)
    return None


def obtener_modelo():
    info = info_modelo()
    if info is None:
        raise ValueError("Aún no hay un clasificador entrenado. Entrénelo en esta pantalla.")
    disp = estado.get_dispositivo()
    if _cache["modelo"] is None or _cache["info"] != info or _cache["disp"] != disp:
        modelo = crear_modelo(len(info["clases"]), preentrenado=False)
        modelo.load_state_dict(torch.load(ARCHIVO_MODELO, map_location="cpu"))
        _cache.update({"modelo": modelo.eval().to(disp), "info": info, "disp": disp})
    return _cache["modelo"], _cache["info"]


# ------------------------------------------------------------------ entrenamiento
def _epoca(modelo, loader, criterio, optim, disp, entrenar, avance=None):
    modelo.train(entrenar)
    if entrenar and not any(p.requires_grad for p in modelo.features.parameters()):
        modelo.features.eval()     # base congelada: no se actualiza BatchNorm
    perdida, aciertos, total = 0.0, 0, 0
    with torch.set_grad_enabled(entrenar):
        for i, (x, y) in enumerate(loader):
            if avance:
                avance(i / len(loader))
            x, y = x.to(disp), y.to(disp)
            salida = modelo(x)
            loss = criterio(salida, y)
            if entrenar:
                optim.zero_grad()
                loss.backward()
                optim.step()
            perdida += loss.item() * len(y)
            aciertos += (salida.argmax(1) == y).sum().item()
            total += len(y)
    return perdida / total, aciertos / total


def entrenar(tarea, fuente="carpetas", epocas_fase1=5, epocas_fase2=3, paciencia=2):
    df = requerir_dataset()
    etiquetas = etiquetas_por_fuente(fuente)
    usar = etiquetas != ""
    rutas, etq = df["ruta"][usar].values, etiquetas[usar].values
    clases = sorted(set(etq))
    if len(clases) < 2:
        raise ValueError("Se necesitan al menos 2 clases para entrenar.")
    pocas = [c for c in clases if (etq == c).sum() < 10]
    if pocas:
        raise ValueError(f"Cada clase necesita al menos 10 imágenes. Revise: {', '.join(pocas)}")
    y = np.array([clases.index(e) for e in etq])

    # División estratificada 70 / 15 / 15 con semilla fija
    r_tr, r_tmp, y_tr, y_tmp = train_test_split(rutas, y, test_size=0.30, stratify=y, random_state=config.SEMILLA)
    r_va, r_te, y_va, y_te = train_test_split(r_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=config.SEMILLA)
    torch.manual_seed(config.SEMILLA)
    l_tr = DataLoader(pp.ImagenesDataset(r_tr, y_tr, pp.transform_aumento), batch_size=32, shuffle=True)
    l_va = DataLoader(pp.ImagenesDataset(r_va, y_va), batch_size=64)
    l_te = DataLoader(pp.ImagenesDataset(r_te, y_te), batch_size=64)

    disp = estado.get_dispositivo()
    modelo = crear_modelo(len(clases)).to(disp)
    criterio = nn.CrossEntropyLoss()
    historial = {"epoca": [], "perdida_tr": [], "perdida_va": [], "exactitud_tr": [], "exactitud_va": [], "fase": []}
    total_epocas = epocas_fase1 + epocas_fase2
    mejor = {"perdida": 1e9, "estado": None}
    t0 = time.time()

    def fase(n_fase, epocas, lr):
        optim = torch.optim.Adam([p for p in modelo.parameters() if p.requires_grad], lr=lr)
        sin_mejora = 0
        for _ in range(epocas):
            ep = len(historial["epoca"]) + 1
            msg = f"Fase {n_fase} - época {ep}/{total_epocas} ({disp.type.upper()})"
            p_tr, a_tr = _epoca(modelo, l_tr, criterio, optim, disp, True,
                                lambda f: tarea.avanzar((ep - 1 + 0.9 * f) / total_epocas, msg))
            p_va, a_va = _epoca(modelo, l_va, criterio, None, disp, False)
            for k, v in zip(historial, [ep, p_tr, p_va, a_tr, a_va, n_fase]):
                historial[k].append(round(v, 4) if isinstance(v, float) else v)
            if p_va < mejor["perdida"]:      # detención temprana según pérdida de validación
                mejor.update({"perdida": p_va, "estado": {k: v.cpu().clone() for k, v in modelo.state_dict().items()}})
                sin_mejora = 0
            else:
                sin_mejora += 1
                if sin_mejora >= paciencia:
                    break

    # Fase 1: base congelada, solo se entrena la cabeza de clasificación
    for p in modelo.features.parameters():
        p.requires_grad = False
    fase(1, epocas_fase1, 1e-3)
    # Fase 2: ajuste fino de las últimas capas con tasa de aprendizaje baja
    for p in modelo.features[-4:].parameters():
        p.requires_grad = True
    fase(2, epocas_fase2, 1e-4)

    modelo.load_state_dict(mejor["estado"])
    tarea.avanzar(0.97, "Evaluando en el conjunto de prueba...")
    modelo.eval()
    preds = []
    with torch.no_grad():
        for x, _ in l_te:
            preds.extend(modelo(x.to(disp)).argmax(1).cpu().numpy())
    reporte = classification_report(y_te, preds, target_names=clases, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, preds)
    info = {
        "clases": clases, "fuente": fuente, "dataset": estado.dataset["id"],
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "dispositivo": disp.type.upper(),
        "tiempo_entrenamiento_s": round(time.time() - t0, 1),
        "n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te),
        "exactitud": round(accuracy_score(y_te, preds), 4),
        "por_clase": {c: {k: round(reporte[c][k], 3) for k in ("precision", "recall", "f1-score", "support")} for c in clases},
        "matriz": cm.tolist(), "historial": historial,
    }
    torch.save(modelo.state_dict(), ARCHIVO_MODELO)
    with open(ARCHIVO_INFO, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    _cache["modelo"] = None
    return metricas()


def metricas():
    info = info_modelo()
    if info is None:
        return None
    h = info["historial"]
    fig, (a1, a2) = graficos.plt.subplots(1, 2, figsize=(9, 3))
    a1.plot(h["epoca"], h["perdida_tr"], "o-", label="Entrenamiento")
    a1.plot(h["epoca"], h["perdida_va"], "o-", label="Validación")
    a1.set_title("Pérdida"); a1.set_xlabel("Época"); a1.legend()
    a2.plot(h["epoca"], h["exactitud_tr"], "o-", label="Entrenamiento")
    a2.plot(h["epoca"], h["exactitud_va"], "o-", label="Validación")
    a2.set_title("Exactitud"); a2.set_xlabel("Época"); a2.legend()
    salida = {k: v for k, v in info.items() if k not in ("matriz", "historial")}
    salida["grafico_curvas"] = graficos.a_base64(fig)
    salida["grafico_matriz"] = graficos.matriz_confusion(np.array(info["matriz"]), info["clases"])
    return salida


# ------------------------------------------------------------------ predicción
def gradcam(modelo, x, clase):
    """Mapa de calor Grad-CAM sobre la última capa convolucional."""
    datos = {}
    capa = modelo.features[-1]

    def guardar(m, entrada, salida):
        datos["act"] = salida
        salida.register_hook(lambda g: datos.__setitem__("grad", g))

    h = capa.register_forward_hook(guardar)
    x = x.clone().requires_grad_(True)
    salida = modelo(x)
    modelo.zero_grad()
    salida[0, clase].backward()
    h.remove()
    pesos = datos["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((pesos * datos["act"]).sum(1)).squeeze().detach().cpu().numpy()
    return cam / (cam.max() + 1e-8)


def superponer(gris, cam):
    cam = cv2.resize(cam, (gris.shape[1], gris.shape[0]))
    color = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    base = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    mezcla = cv2.addWeighted(base, 0.55, color, 0.45, 0)
    return Image.fromarray(cv2.cvtColor(mezcla, cv2.COLOR_BGR2RGB))


def predecir_imagen(imagen_pil):
    """Devuelve clase, probabilidades y Grad-CAM de una imagen PIL."""
    modelo, info = obtener_modelo()
    disp = estado.get_dispositivo()
    x = pp.transform_base(imagen_pil.convert("RGB")).unsqueeze(0).to(disp)
    with torch.no_grad():
        probs = torch.softmax(modelo(x), 1)[0].cpu().numpy()
    clase = int(probs.argmax())
    cam = gradcam(modelo, x, clase)
    gris = np.array(imagen_pil.convert("L").resize((config.TAM_IMAGEN, config.TAM_IMAGEN)))
    return {"clase": info["clases"][clase], "confianza": float(probs[clase]),
            "probabilidades": {c: round(float(p), 4) for c, p in zip(info["clases"], probs)},
            "gradcam": superponer(gris, cam), "gris": gris}
