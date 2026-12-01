"""Historial de inspecciones en una base de datos SQLite local."""
import sqlite3
from datetime import datetime

from . import config


def _conexion():
    con = sqlite3.connect(config.BD_HISTORIAL)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS inspecciones (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fecha TEXT, archivo TEXT, clase TEXT, confianza REAL,
        severidad REAL, categoria TEXT, dispositivo TEXT, tiempo_ms REAL,
        imagen TEXT, gradcam TEXT, revisar INTEGER)""")
    return con


def registrar(archivo, clase, confianza, severidad, categoria, dispositivo, tiempo_ms, revisar):
    with _conexion() as con:
        cur = con.execute(
            "INSERT INTO inspecciones (fecha, archivo, clase, confianza, severidad, categoria, dispositivo,"
            " tiempo_ms, revisar) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), archivo, clase, confianza, severidad,
             categoria, dispositivo, tiempo_ms, int(revisar)))
        id_reg = cur.lastrowid
        imagen = str(config.HISTORIAL_IMG_DIR / f"{id_reg}.png")
        gradcam = str(config.HISTORIAL_IMG_DIR / f"{id_reg}_cam.png")
        con.execute("UPDATE inspecciones SET imagen=?, gradcam=? WHERE id=?", (imagen, gradcam, id_reg))
    return id_reg, imagen, gradcam


def listar(limite=500):
    with _conexion() as con:
        filas = con.execute("SELECT * FROM inspecciones ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
    return [dict(f) for f in filas]


def estadisticas():
    with _conexion() as con:
        total = con.execute("SELECT COUNT(*) FROM inspecciones").fetchone()[0]
        por_clase = con.execute("SELECT clase, COUNT(*) n FROM inspecciones GROUP BY clase ORDER BY n DESC").fetchall()
        por_cat = con.execute("SELECT categoria, COUNT(*) n FROM inspecciones GROUP BY categoria").fetchall()
    return {"total": total, "por_clase": {f["clase"]: f["n"] for f in por_clase},
            "por_categoria": {f["categoria"]: f["n"] for f in por_cat}}


def borrar_todo():
    with _conexion() as con:
        con.execute("DELETE FROM inspecciones")
    for archivo in config.HISTORIAL_IMG_DIR.glob("*.png"):
        archivo.unlink()
