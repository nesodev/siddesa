"""Módulo 4: Pronóstico de defectos por periodo con series temporales (SARIMA y LSTM)."""
import io
import warnings

import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from .. import config, estado, graficos, historial

warnings.filterwarnings("ignore")   # statsmodels muestra muchos avisos de convergencia


# ------------------------------------------------------------------ fuentes de datos
def serie_sintetica(dias=120):
    """Asigna a cada imagen del dataset una fecha de producción simulada, con
    tendencia y estacionalidad semanal controladas (semilla fija)."""
    rng = np.random.default_rng(config.SEMILLA)
    df = estado.dataset["df"]
    if df is not None and (df["etiqueta"] != "").any():
        tipos = df["etiqueta"].values
    elif df is not None:
        tipos = np.array(["defecto"] * len(df))
    else:
        tipos = rng.choice(["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"], 1800)
    t = np.arange(dias)
    intensidad = (1 + 0.006 * t) * (1 + 0.35 * np.sin(2 * np.pi * t / 7)) + 0.1
    prob = intensidad / intensidad.sum()
    dia = rng.choice(dias, size=len(tipos), p=prob)
    # Incluir ambos extremos mantiene los 120 periodos, incluso con datasets pequeños.
    if len(dia) >= 2:
        dia[0], dia[-1] = 0, dias - 1
    # Anclar la historia sintética al presente para que el horizonte apunte al futuro.
    inicio = pd.Timestamp.now().normalize() - pd.Timedelta(days=dias - 1)
    fechas = inicio + pd.to_timedelta(dia, unit="D")
    return pd.DataFrame({"fecha": fechas, "tipo": tipos})


def serie_csv(contenido):
    df = pd.read_csv(io.BytesIO(contenido))
    df.columns = [c.strip().lower() for c in df.columns]
    if "fecha" not in df.columns:
        raise ValueError("El CSV debe tener una columna 'fecha' (y opcionalmente 'cantidad' y 'tipo').")
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df = df.dropna(subset=["fecha"])
    if "cantidad" in df.columns:     # cada fila ya trae la cantidad: se expande
        df = df.loc[df.index.repeat(df["cantidad"].fillna(0).astype(int))]
    if "tipo" not in df.columns:
        df["tipo"] = "defecto"
    return df[["fecha", "tipo"]]


def serie_historial():
    regs = historial.listar(limite=100000)
    if not regs:
        raise ValueError("El historial de inspecciones está vacío.")
    df = pd.DataFrame(regs)
    return pd.DataFrame({"fecha": pd.to_datetime(df["fecha"]), "tipo": df["clase"]})


def agregar(eventos, periodo="D"):
    serie = eventos.set_index("fecha").resample(periodo).size().astype(float)
    por_tipo = eventos.groupby("tipo").size().sort_values(ascending=False)
    return serie, por_tipo


# ------------------------------------------------------------------ modelos
def _metricas(real, pred):
    real, pred = np.asarray(real), np.asarray(pred)
    nz = real != 0
    return {"mae": round(float(np.mean(np.abs(real - pred))), 3),
            "rmse": round(float(np.sqrt(np.mean((real - pred) ** 2))), 3),
            "mape": round(float(np.mean(np.abs((real[nz] - pred[nz]) / real[nz])) * 100), 2) if nz.any() else None}


def _sarima(serie, h, estacion):
    orden_est = (1, 0, 1, estacion) if len(serie) >= 3 * estacion else (0, 0, 0, 0)
    ajuste = SARIMAX(serie, order=(1, 1, 1), seasonal_order=orden_est).fit(disp=False)
    f = ajuste.get_forecast(h)
    ic = f.conf_int(alpha=0.05)
    return np.asarray(f.predicted_mean), np.asarray(ic.iloc[:, 0]), np.asarray(ic.iloc[:, 1])


class RedLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.salida = nn.Linear(32, 1)

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.salida(y[:, -1])


def _lstm(serie, h, ventana=14, epocas=150):
    """LSTM con ventanas deslizantes sobre la serie escalada (pronóstico recursivo)."""
    torch.manual_seed(config.SEMILLA)
    v = np.asarray(serie, dtype=np.float32)
    mn, mx = v.min(), v.max()
    esc = (v - mn) / (mx - mn + 1e-8)
    ventana = min(ventana, len(esc) // 3)
    X = np.array([esc[i:i + ventana] for i in range(len(esc) - ventana)])[..., None]
    Y = esc[ventana:][:, None]
    X, Y = torch.tensor(X), torch.tensor(Y)
    red = RedLSTM()
    optim = torch.optim.Adam(red.parameters(), lr=0.01)
    for _ in range(epocas):
        optim.zero_grad()
        perdida = nn.functional.mse_loss(red(X), Y)
        perdida.backward()
        optim.step()
    red.eval()
    with torch.no_grad():
        resid = (red(X) - Y).numpy().ravel() * (mx - mn)
        hist = list(esc[-ventana:])
        pred = []
        for _ in range(h):
            p = red(torch.tensor(np.array(hist[-ventana:], dtype=np.float32)[None, :, None])).item()
            pred.append(p)
            hist.append(p)
    pred = np.array(pred) * (mx - mn) + mn
    s = resid.std()
    return pred, pred - 1.96 * s, pred + 1.96 * s


def _ingenuo(serie, h):
    s = np.diff(serie).std()
    p = np.repeat(serie.iloc[-1], h)
    return p, p - 1.96 * s, p + 1.96 * s


MODELOS = {"Ingenuo (último valor)": _ingenuo, "SARIMA": None, "LSTM": _lstm}


def analizar(tarea, fuente="sintetica", contenido_csv=None, periodo="D", horizonte=14, limite=None):
    tarea.avanzar(0.05, "Construyendo la serie temporal...")
    if fuente == "csv":
        eventos = serie_csv(contenido_csv)
    elif fuente == "historial":
        eventos = serie_historial()
    else:
        eventos = serie_sintetica()
    serie, por_tipo = agregar(eventos, periodo)
    if len(serie) < 20:
        raise ValueError(f"La serie tiene solo {len(serie)} periodo(s); se necesitan al menos 20. "
                         "Use la serie sintética o cargue un CSV con más fechas.")
    estacion = 7 if periodo == "D" else 4

    # Descomposición y prueba de estacionariedad
    tarea.avanzar(0.15, "Descomponiendo la serie y prueba ADF...")
    desc = seasonal_decompose(serie, period=estacion, model="additive")
    p_adf = float(adfuller(serie.values)[1])
    fig, ejes = graficos.plt.subplots(4, 1, figsize=(8, 6), sharex=True)
    for ax, (nombre, comp) in zip(ejes, [("Serie", serie), ("Tendencia", desc.trend),
                                          ("Estacionalidad", desc.seasonal), ("Residuo", desc.resid)]):
        ax.plot(comp, color="#1f4e79", lw=1); ax.set_ylabel(nombre, fontsize=8)
    fig.autofmt_xdate()
    graf_desc = graficos.a_base64(fig)

    # Comparación de modelos en el tramo final reservado (sin mezclar futuro y pasado)
    n_test = max(7, int(len(serie) * 0.15))
    entren, prueba = serie.iloc[:-n_test], serie.iloc[-n_test:]
    comparacion, preds_prueba = [], {}
    for i, nombre in enumerate(MODELOS):
        tarea.avanzar(0.25 + 0.5 * i / 3, f"Evaluando modelo {nombre}...")
        if nombre == "SARIMA":
            p, _, _ = _sarima(entren, n_test, estacion)
        else:
            p, _, _ = MODELOS[nombre](entren, n_test)
        preds_prueba[nombre] = p
        comparacion.append({"modelo": nombre, **_metricas(prueba.values, p)})
    mejor = min(comparacion, key=lambda r: r["rmse"])["modelo"]

    # Pronóstico final con el mejor modelo usando toda la serie
    tarea.avanzar(0.85, f"Pronosticando {horizonte} periodos con {mejor}...")
    if mejor == "SARIMA":
        pred, li, ls = _sarima(serie, horizonte, estacion)
    else:
        pred, li, ls = MODELOS[mejor](serie, horizonte)
    li = np.maximum(li, 0)
    fechas_f = pd.date_range(serie.index[-1], periods=horizonte + 1, freq=periodo)[1:]
    limite = float(limite) if limite else float(serie.mean() + 2 * serie.std())
    alerta = [str(f.date()) for f, v in zip(fechas_f, pred) if v > limite]

    fig, ax = graficos.plt.subplots(figsize=(9, 3.6))
    ax.plot(serie.index, serie.values, color="#1f4e79", lw=1, label="Histórico")
    ax.plot(prueba.index, preds_prueba[mejor], color="#7f7f7f", ls=":", label=f"{mejor} en tramo de prueba")
    ax.plot(fechas_f, pred, color="#c55a11", lw=2, label="Pronóstico")
    ax.fill_between(fechas_f, li, ls, color="#c55a11", alpha=0.2, label="Intervalo 95 %")
    ax.axhline(limite, color="#c00000", ls="--", lw=1, label=f"Límite de control ({limite:.1f})")
    ax.set_title("Defectos por periodo"); ax.legend(fontsize=7)
    fig.autofmt_xdate()

    return {"sintetica": fuente == "sintetica", "periodos": len(serie), "p_adf": round(p_adf, 4),
            "estacionaria": p_adf < 0.05, "comparacion": comparacion, "mejor": mejor,
            "pronostico": [{"fecha": str(f.date()), "valor": round(float(v), 2), "inferior": round(float(a), 2),
                            "superior": round(float(b), 2)} for f, v, a, b in zip(fechas_f, pred, li, ls)],
            "limite": round(limite, 2), "alerta": alerta, "por_tipo": por_tipo.to_dict(),
            "grafico_pronostico": graficos.a_base64(fig), "grafico_descomposicion": graf_desc}
