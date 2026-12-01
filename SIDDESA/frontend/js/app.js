// SIDDESA - Frontend (JavaScript sin frameworks)
// Se comunica con el backend FastAPI mediante fetch() y muestra los resultados.

const $ = (id) => document.getElementById(id);
const fmt = (n, d = 2) => Number(n).toLocaleString("es-PE", { maximumFractionDigits: d });
const FUENTE_AREA = { segmentacion: "segmentación", anotaciones: "anotaciones XML" };
const seg = (s) => (s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${fmt(s, 1)} s`);

// ------------------------------------------------------------------ utilidades
async function api(ruta, opciones = {}) {
  if (opciones.json) {
    opciones.method = opciones.method || "POST";
    opciones.headers = { "Content-Type": "application/json" };
    opciones.body = JSON.stringify(opciones.json);
  }
  const r = await fetch("/api" + ruta, opciones);
  const datos = await r.json().catch(() => null);
  if (!r.ok) throw new Error((datos && (datos.detalle || datos.detail)) || "Error " + r.status);
  return datos;
}

function aviso(texto, ok = false) {
  const a = $("aviso");
  a.textContent = texto;
  a.className = "aviso" + (ok ? " ok" : "");
  clearTimeout(a._t);
  a._t = setTimeout(() => a.classList.add("oculto"), 6000);
}

function imgDataset(idx, tam = 128) { return `/api/imagen/${idx}?tam=${tam}`; }

// Muestra la barra de progreso con tiempo transcurrido y restante
function pintarProgreso(contenedor, t) {
  const pct = Math.round(t.progreso * 100);
  const restante = t.restante_s != null ? `Restante aprox.: ${seg(t.restante_s)}` : "Calculando tiempo restante...";
  $(contenedor).innerHTML = `<div class="progreso"><b>${t.nombre}</b> — ${t.mensaje}
    <div class="barra-p"><div style="width:${pct}%"></div></div>
    <div class="tiempos"><span>${pct} %</span><span>Transcurrido: ${seg(t.transcurrido_s)}</span><span>${restante}</span></div></div>`;
}

// Lanza una tarea en segundo plano y consulta su avance cada 0.5 s
async function ejecutarTarea(promesaInicio, contenedor, boton) {
  if (boton) boton.disabled = true;
  try {
    const { tarea } = await promesaInicio;
    while (true) {
      const t = await api("/tareas/" + tarea);
      if (t.estado === "ejecutando") { pintarProgreso(contenedor, t); await new Promise((r) => setTimeout(r, 500)); continue; }
      if (t.estado === "error") throw new Error(t.error);
      $(contenedor).innerHTML = `<span class="tiempo-final">✔ ${t.nombre} completado en ${seg(t.transcurrido_s)}</span>`;
      return t.resultado;
    }
  } catch (e) {
    $(contenedor).innerHTML = "";
    aviso(e.message);
    throw e;
  } finally {
    if (boton) boton.disabled = false;
  }
}

function tarjeta(titulo, valor, sub = "") {
  return `<div class="tarjeta"><div class="t">${titulo}</div><div class="v">${valor}</div><div class="s">${sub}</div></div>`;
}

function barrasHTML(obj) {
  const max = Math.max(...Object.values(obj), 1);
  return Object.entries(obj).map(([k, v]) =>
    `<div class="prob"><span title="${k}">${k}</span><div class="b"><div style="width:${(100 * v) / max}%"></div></div><b>${v}</b></div>`).join("");
}

function tablaHTML(columnas, filas) {
  return `<table><tr>${columnas.map((c) => `<th>${c}</th>`).join("")}</tr>${filas.map((f) => `<tr>${f.map((c) => `<td>${c ?? ""}</td>`).join("")}</tr>`).join("")}</table>`;
}

// ------------------------------------------------------------------ navegación
const titulos = {};
document.querySelectorAll("nav a").forEach((a) => {
  titulos[a.dataset.pantalla] = a.textContent;
  a.onclick = () => mostrarPantalla(a.dataset.pantalla);
});

function mostrarPantalla(id) {
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("activo", a.dataset.pantalla === id));
  document.querySelectorAll(".pantalla").forEach((s) => s.classList.toggle("visible", s.id === id));
  $("titulo").textContent = titulos[id];
  const alEntrar = { inicio: cargarInicio, dataset: cargarAnteriores, clasificacion: cargarMetricasClf,
    severidad: cargarSeveridad, conocimiento: cargarKB, historial: cargarHistorial };
  cargarFuentes();
  if (alEntrar[id]) alEntrar[id]();
}

document.querySelectorAll(".pestanas button").forEach((b) => {
  b.onclick = () => {
    b.parentElement.querySelectorAll("button").forEach((x) => x.classList.toggle("activo", x === b));
    b.closest(".pantalla").querySelectorAll(".tab").forEach((t) => t.classList.toggle("visible", t.id === b.dataset.tab));
  };
});

// ------------------------------------------------------------------ sistema / dispositivo
async function cargarSistema() {
  const s = await api("/sistema");
  $("selDispositivo").value = s.dispositivo.startsWith("cuda") ? "cuda" : "cpu";
  $("selDispositivo").querySelector("[value=cuda]").disabled = !s.gpu_disponible;
  $("infoGpu").textContent = s.gpu_disponible ? "GPU: " + s.nombre_gpu : "No se detectó GPU NVIDIA (solo CPU)";
  $("estadoDataset").textContent = s.dataset ? `Dataset: ${s.dataset.id} (${s.dataset.total} imágenes)` : "Sin dataset cargado";
  return s;
}

$("selDispositivo").onchange = async (e) => {
  try {
    const r = await api("/sistema/dispositivo", { json: { dispositivo: e.target.value } });
    aviso("Dispositivo activo: " + r.dispositivo.toUpperCase(), true);
  } catch (err) { aviso(err.message); e.target.value = "cpu"; }
};

async function cargarFuentes() {
  const f = await api("/fuentes");
  const nombres = { carpetas: "Subcarpetas del dataset", clusters: "Grupos nombrados (clustering)" };
  for (const id of ["clfFuente", "sevFuente"]) {
    const actual = $(id).value;
    $(id).innerHTML = (id === "sevFuente" ? `<option value="">Automático</option>` : "") +
      f.map((x) => `<option value="${x}">${nombres[x]}</option>`).join("");
    if (actual && f.includes(actual)) $(id).value = actual;
  }
}

// ------------------------------------------------------------------ INICIO
async function cargarInicio() {
  const s = await cargarSistema();
  const c = s.clasificador;
  $("tarjetasInicio").innerHTML =
    tarjeta("Dispositivo", s.dispositivo.startsWith("cuda") ? "GPU" : "CPU", s.nombre_gpu || "Sin GPU NVIDIA") +
    tarjeta("Dataset", s.dataset ? s.dataset.total + " imág." : "—", s.dataset ? s.dataset.id : "Cargue uno en 'Dataset'") +
    tarjeta("Clasificador (M1)", c ? fmt(c.exactitud * 100, 1) + " %" : "No entrenado", c ? `${c.clases.length} clases · ${c.fecha}` : "Exactitud en prueba") +
    tarjeta("Severidad (M3)", s.severidad ? s.severidad.modelo : "No entrenado", s.severidad ? s.severidad.fecha : "") +
    tarjeta("Base de conocimiento", s.conocimiento, "clases con mantenimiento") +
    tarjeta("Inspecciones", s.historial.total, "registradas en el historial");
  $("graficoInicio").innerHTML = s.historial.total ? barrasHTML(s.historial.por_clase) : "Aún no hay inspecciones.";
}

// ------------------------------------------------------------------ DATASET
async function despuesDeCargar(r) {
  await cargarSistema();
  pintarDataset(r);
  cargarAnteriores();
}

$("btnSubir").onclick = () => {
  const archivo = $("archivoDataset").files[0];
  if (!archivo) return aviso("Seleccione un archivo comprimido.");
  // Se usa XMLHttpRequest para mostrar el avance de la subida
  const xhr = new XMLHttpRequest();
  const form = new FormData();
  form.append("archivo", archivo);
  const inicio = Date.now();
  $("btnSubir").disabled = true;
  xhr.upload.onprogress = (e) => {
    const t = (Date.now() - inicio) / 1000, p = e.loaded / e.total;
    pintarProgreso("tareaDataset", { nombre: "Subiendo archivo", mensaje: `${fmt(e.loaded / 1e6, 1)} de ${fmt(e.total / 1e6, 1)} MB`,
      progreso: p, transcurrido_s: t, restante_s: p > 0.02 ? (t / p) * (1 - p) : null });
  };
  const promesa = new Promise((ok, mal) => {
    xhr.onload = () => (xhr.status === 200 ? ok(JSON.parse(xhr.responseText)) : mal(new Error(JSON.parse(xhr.responseText).detalle)));
    xhr.onerror = () => mal(new Error("No se pudo subir el archivo."));
  });
  xhr.open("POST", "/api/dataset/subir");
  xhr.send(form);
  ejecutarTarea(promesa, "tareaDataset", $("btnSubir")).then(despuesDeCargar).catch(() => {});
};

$("btnRuta").onclick = () => {
  ejecutarTarea(api("/dataset/ruta", { json: { ruta: $("rutaDataset").value } }), "tareaDataset", $("btnRuta"))
    .then(despuesDeCargar).catch(() => {});
};

async function cargarAnteriores() {
  const lista = await api("/dataset/anteriores");
  $("selAnteriores").innerHTML = lista.length ? lista.map((d) => `<option value="${d.id}">${d.id} (${d.imagenes} imág.)</option>`).join("")
    : `<option value="">(ninguno)</option>`;
  const actual = await api("/dataset");
  if (actual && !$("resumenDataset").innerHTML) pintarDataset(actual);
}

$("btnAbrir").onclick = async () => {
  if (!$("selAnteriores").value) return;
  try { const t0 = Date.now(); const r = await api("/dataset/abrir", { json: { id: $("selAnteriores").value } });
    r.tiempo_escaneo_s = (Date.now() - t0) / 1000; await despuesDeCargar(r); } catch (e) { aviso(e.message); }
};

$("btnEliminarDs").onclick = async () => {
  const id = $("selAnteriores").value;
  if (!id || !confirm(`¿Eliminar el dataset ${id} y sus archivos descomprimidos?`)) return;
  await api("/dataset/" + id, { method: "DELETE" });
  $("resumenDataset").innerHTML = "";
  $("exploradorDataset").classList.add("oculto");
  cargarAnteriores(); cargarSistema();
};

function pintarDataset(r) {
  let h = `<div class="tarjetas">` +
    tarjeta("Imágenes cargadas", fmt(r.total, 0), r.encontradas ? `${fmt(r.encontradas, 0)} encontradas` : "") +
    tarjeta("Clases (subcarpetas)", r.con_etiquetas ? Object.keys(r.por_etiqueta).length : "Sin etiquetas", r.con_etiquetas ? "" : "Use el clustering para crearlas") +
    tarjeta("Formatos", Object.entries(r.por_formato).map(([k, v]) => `${k}: ${v}`).join(", "), "") +
    tarjeta("Con anotaciones XML", fmt(r.con_anotaciones, 0), "cajas delimitadoras");
  if (r.tiempo_escaneo_s != null)
    h += tarjeta("Tiempo de carga", seg((r.tiempo_descompresion_s || 0) + r.tiempo_escaneo_s),
      `Descompresión ${seg(r.tiempo_descompresion_s || 0)} · Búsqueda ${seg(r.tiempo_escaneo_s)}`);
  h += `</div>`;
  if (r.recortado) h += `<div class="alerta">El archivo tenía ${r.encontradas} imágenes; se cargaron las primeras 10 000 (capacidad máxima).</div>`;
  if (r.invalidas) h += `<div class="alerta">${r.invalidas} archivos no se pudieron leer y se omitieron (ej.: ${r.ejemplos_invalidas.join(", ")}).</div>`;
  h += `<div class="exito">Dataset cargado correctamente: <b>${r.id}</b>. Tamaños más comunes: ${Object.keys(r.tamanos).join(", ")}.</div>`;
  if (r.con_etiquetas) h += `<div class="caja"><h3>Imágenes por clase</h3>${barrasHTML(r.por_etiqueta)}</div>`;
  h += `<div class="caja"><h3>Muestra del dataset</h3><div class="galeria">${r.muestra.map((m) =>
    `<figure><img loading="lazy" src="${imgDataset(m.idx)}"><figcaption>${m.etiqueta || m.nombre}</figcaption></figure>`).join("")}</div></div>`;
  $("resumenDataset").innerHTML = h;
  $("filtroEtiqueta").innerHTML = `<option value="">Todas</option>` + Object.keys(r.por_etiqueta || {}).map((e) => `<option>${e}</option>`).join("");
  $("exploradorDataset").classList.remove("oculto");
  paginaExplorar = 1; explorar();
}

let paginaExplorar = 1;
async function explorar() {
  const r = await api(`/dataset/imagenes?pagina=${paginaExplorar}&etiqueta=${encodeURIComponent($("filtroEtiqueta").value)}`);
  $("infoPagina").textContent = `Página ${r.pagina} de ${r.paginas} (${r.total} imágenes)`;
  $("galeriaExplorar").innerHTML = r.imagenes.map((m) =>
    `<figure><img loading="lazy" src="${imgDataset(m.idx)}"><figcaption>#${m.idx} ${m.nombre}</figcaption></figure>`).join("");
  $("btnAnterior").disabled = r.pagina <= 1;
  $("btnSiguiente").disabled = r.pagina >= r.paginas;
}
$("filtroEtiqueta").onchange = () => { paginaExplorar = 1; explorar(); };
$("btnAnterior").onclick = () => { paginaExplorar--; explorar(); };
$("btnSiguiente").onclick = () => { paginaExplorar++; explorar(); };

// ------------------------------------------------------------------ M1 CLASIFICACIÓN
$("btnEntrenarClf").onclick = () => {
  const datos = { fuente: $("clfFuente").value, epocas_fase1: +$("clfE1").value, epocas_fase2: +$("clfE2").value };
  if (!datos.fuente) return aviso("El dataset no tiene etiquetas: nombre primero los grupos en M2 Clustering.");
  ejecutarTarea(api("/clasificacion/entrenar", { json: datos }), "tareaClf", $("btnEntrenarClf"))
    .then((m) => { pintarMetricasClf(m); cargarSistema(); }).catch(() => {});
};

async function cargarMetricasClf() {
  const m = await api("/clasificacion/metricas");
  if (m) pintarMetricasClf(m);
}

function pintarMetricasClf(m) {
  const filas = Object.entries(m.por_clase).map(([c, v]) => [c, fmt(v.precision, 3), fmt(v.recall, 3), fmt(v["f1-score"], 3), v.support]);
  $("metricasClf").innerHTML = `<div class="tarjetas">` +
    tarjeta("Exactitud en prueba", fmt(m.exactitud * 100, 2) + " %", "Meta del informe: ≥ 95 %") +
    tarjeta("Clases", m.clases.length, m.fuente === "clusters" ? "desde grupos nombrados" : "desde subcarpetas") +
    tarjeta("Imágenes", `${m.n_train} / ${m.n_val} / ${m.n_test}`, "entrenamiento / validación / prueba") +
    tarjeta("Tiempo de entrenamiento", seg(m.tiempo_entrenamiento_s), `en ${m.dispositivo} · ${m.fecha}`) + `</div>
    <div class="fila"><div class="caja"><h3>Métricas por clase (conjunto de prueba)</h3>
    ${tablaHTML(["Clase", "Precisión", "Exhaustividad", "F1", "Soporte"], filas)}</div>
    <div class="caja"><h3>Matriz de confusión</h3><img class="grafico" src="${m.grafico_matriz}"></div></div>
    <div class="caja"><h3>Curvas de entrenamiento</h3><img class="grafico" src="${m.grafico_curvas}"></div>`;
}

$("umbralConf").oninput = (e) => ($("valUmbral").textContent = (+e.target.value).toFixed(2));

$("btnPredecir").onclick = async () => {
  const archivos = $("archivosPredecir").files;
  if (!archivos.length) return aviso("Seleccione una o más imágenes.");
  const form = new FormData();
  for (const a of archivos) form.append("archivos", a);
  form.append("umbral", $("umbralConf").value);
  $("btnPredecir").disabled = true;
  const inicio = Date.now();
  const reloj = setInterval(() => pintarProgreso("tareaPred", { nombre: "Clasificando", mensaje: `${archivos.length} imagen(es)`,
    progreso: 0, transcurrido_s: (Date.now() - inicio) / 1000, restante_s: null }), 300);
  try {
    const r = await api("/clasificacion/predecir", { method: "POST", body: form });
    clearInterval(reloj);
    $("tareaPred").innerHTML = `<span class="tiempo-final">✔ ${r.resultados.length} imagen(es) en ${seg(r.tiempo_total_s)} con ${r.dispositivo}
      (promedio ${fmt((r.tiempo_total_s * 1000) / r.resultados.length, 0)} ms por imagen)</span>`;
    $("resultadosPred").innerHTML = r.resultados.map(pintarPrediccion).join("");
  } catch (e) { clearInterval(reloj); $("tareaPred").innerHTML = ""; aviso(e.message); }
  $("btnPredecir").disabled = false;
};

function pintarPrediccion(x) {
  const probs = Object.entries(x.probabilidades).sort((a, b) => b[1] - a[1]).map(([c, p]) =>
    `<div class="prob"><span>${c}</span><div class="b"><div style="width:${p * 100}%"></div></div><b>${fmt(p * 100, 1)} %</b></div>`).join("");
  const s = x.severidad;
  return `<div class="caja"><h3>${x.archivo} <small style="color:#5b6b7c;font-weight:normal">· ${fmt(x.tiempo_ms, 0)} ms</small></h3>
    <div class="resultado">
      <figure style="margin:0"><img src="${x.imagen}"><figcaption>Original</figcaption></figure>
      <figure style="margin:0"><img src="${x.gradcam}"><figcaption>Grad-CAM</figcaption></figure>
      <div><div style="font-size:18px">Clase: <b>${x.clase}</b> (${fmt(x.confianza * 100, 1)} %)</div>
        ${x.revisar ? `<div class="alerta">⚠ Baja confianza: se recomienda revisión humana.</div>` : ""}
        <div style="margin:6px 0">Severidad: <b>${s.severidad}</b> / 100 <span class="etiqueta ${s.categoria}">${s.categoria}</span>
          <small> · área afectada ${fmt(s.area_afectada * 100, 1)} % (${FUENTE_AREA[s.fuente_area]})</small></div>
        ${probs}
        ${x.mantenimiento ? `<div class="info"><b>Mantenimiento recomendado (${x.mantenimiento.nombre}, criticidad ${x.mantenimiento.criticidad}):</b><br>${x.mantenimiento.texto}</div>` : ""}
      </div></div></div>`;
}

// ------------------------------------------------------------------ M2 CLUSTERING
$("cluAlg").onchange = () => {
  const db = $("cluAlg").value === "dbscan";
  document.querySelectorAll(".soloDbscan").forEach((e) => e.classList.toggle("oculto", !db));
  document.querySelectorAll(".soloKmeans").forEach((e) => e.classList.toggle("oculto", db));
};

$("btnBuscarK").onclick = () => {
  ejecutarTarea(api("/clustering/buscar_k", { json: { k_max: 10 } }), "tareaClu", $("btnBuscarK")).then((r) => {
    $("cluK").value = r.k_sugerido;
    $("resultadoK").innerHTML = `<div class="caja"><h3>Elección de K</h3><img class="grafico" src="${r.grafico}">
      <p>K sugerido por el coeficiente de silueta: <b>${r.k_sugerido}</b>. Si conoce el número de tipos de defecto, puede usar ese valor.</p></div>`;
  }).catch(() => {});
};

$("btnCluster").onclick = () => {
  const datos = { algoritmo: $("cluAlg").value, k: +$("cluK").value, eps: $("cluEps").value || null,
    min_muestras: +$("cluMin").value, proyeccion: $("cluProy").value, umbral: +$("cluUmbral").value };
  ejecutarTarea(api("/clustering/ejecutar", { json: datos }), "tareaClu", $("btnCluster")).then(pintarClustering).catch(() => {});
};

function pintarClustering(r) {
  const m = r.metricas;
  let h = `<div class="tarjetas">` + tarjeta("Grupos", m.grupos, m.ruido ? `${m.ruido} imágenes de ruido · eps ${r.eps}` : r.algoritmo.toUpperCase()) +
    tarjeta("Silueta", m.silueta ?? "—", "más alto es mejor (máx. 1)") + tarjeta("Davies-Bouldin", m.davies_bouldin ?? "—", "más bajo es mejor") +
    (m.rand_ajustado != null ? tarjeta("Rand ajustado", m.rand_ajustado, "coincidencia con las clases reales") : "") +
    tarjeta("PCA", `${m.componentes_pca} comp.`, `${fmt(m.varianza_pca * 100, 1)} % de varianza`) + `</div>`;
  h += `<div class="caja"><h3>Mapa 2D de los grupos</h3><img class="grafico" src="${r.grafico}"></div>`;
  if (r.composicion)
    h += `<div class="caja"><h3>Composición: grupo vs. clase real</h3>${tablaHTML(["Grupo", ...r.composicion.columnas],
      r.composicion.filas.map((f) => [f.grupo < 0 ? "Ruido" : f.grupo, ...f.valores]))}</div>`;
  const hayRec = r.grupos.some((g) => g.recomendacion && g.recomendacion.coincide);
  h += `<div class="caja"><h3>Nombrar grupos y registrar mantenimiento</h3>
    <p class="ayuda">${hayRec ? "Algunos grupos coinciden con clases guardadas: se rellenaron con la recomendación (puede editarla). " : ""}
    Los grupos sin coincidencia son tipos nuevos: escriba su nombre y el procedimiento de mantenimiento. Deje el nombre vacío para no guardar un grupo.</p>`;
  for (const g of r.grupos) {
    const rec = g.recomendacion;
    const ok = rec && rec.coincide;
    let etiqueta = "";
    if (g.grupo < 0) etiqueta = `<span class="etiqueta Observación">Ruido (no se guarda)</span>`;
    else if (ok) etiqueta = `<div class="exito">✔ Recomendación: <b>${rec.nombre}</b> — similitud ${fmt(rec.similitud * 100, 1)} %, cobertura ${fmt(rec.cobertura * 100, 1)} %</div>`;
    else if (rec) etiqueta = `<div class="info">Tipo nuevo: no coincide con la base de conocimiento (similitud máx. ${fmt(rec.similitud * 100, 1)} %).</div>`;
    h += `<div class="grupo" data-grupo="${g.grupo}"><h4>${g.grupo < 0 ? "Ruido" : "Grupo " + g.grupo} · ${g.cantidad} imágenes
      ${g.etiqueta_dominante ? `<small style="font-weight:normal;color:#5b6b7c">(mayoría: ${g.etiqueta_dominante}, ${fmt(g.pureza * 100, 1)} %)</small>` : ""}</h4>
      ${etiqueta}
      <div class="galeria chica">${g.imagenes.map((i) => `<img src="${imgDataset(i, 96)}">`).join("")}</div>
      ${g.grupo < 0 ? "" : `<div class="form">
        <input type="text" class="nombre" placeholder="Nombre de la clase (ej. Rayaduras)" value="${ok ? rec.nombre : ""}">
        <select class="criticidad">${["Baja", "Media", "Alta"].map((c) => `<option ${(ok ? rec.criticidad : "Media") === c ? "selected" : ""}>${c}</option>`).join("")}</select>
        <textarea class="mant" rows="2" placeholder="Mantenimiento / procedimiento para tratar este defecto">${ok ? rec.mantenimiento : ""}</textarea></div>`}</div>`;
  }
  h += `<button id="btnGuardarGrupos">Guardar en la base de conocimiento</button><div id="msgGuardar"></div></div>`;
  $("resultadoClu").innerHTML = h;
  $("btnGuardarGrupos").onclick = guardarGrupos;
}

async function guardarGrupos() {
  const asignaciones = [...document.querySelectorAll(".grupo[data-grupo]")].filter((d) => d.dataset.grupo >= 0).map((d) => ({
    grupo: +d.dataset.grupo, nombre: d.querySelector(".nombre").value, criticidad: d.querySelector(".criticidad").value,
    mantenimiento: d.querySelector(".mant").value }));
  try {
    const r = await api("/clustering/nombrar", { json: { asignaciones } });
    $("msgGuardar").innerHTML = `<div class="exito">Se guardaron ${r.guardados} clases en la base de conocimiento. Ahora puede entrenar el clasificador con la fuente "Grupos nombrados".</div>`;
    cargarFuentes(); cargarSistema();
  } catch (e) { aviso(e.message); }
}

// ------------------------------------------------------------------ M3 SEVERIDAD
$("btnEntrenarSev").onclick = () => {
  const datos = { fuente: $("sevFuente").value, u_obs: +$("sevObs").value, u_rech: +$("sevRech").value };
  ejecutarTarea(api("/severidad/entrenar", { json: datos }), "tareaSev", $("btnEntrenarSev")).then(pintarSeveridad).catch(() => {});
};

async function cargarSeveridad() {
  const r = await api("/severidad");
  if (r && !$("resultadoSev").innerHTML) pintarSeveridad(r);
}

function pintarSeveridad(r) {
  const filas = r.resultados.map((x) => [x.modelo, x.r2_cv, x.mae, x.rmse, x.r2, JSON.stringify(x.parametros)]);
  let h = `<div class="caja"><h3>Comparación de modelos (prueba)</h3>${tablaHTML(["Modelo", "R² (val. cruzada)", "MAE", "RMSE", "R² prueba", "Hiperparámetros"], filas)}
    <p>Modelo elegido: <b>${r.mejor}</b> · Umbrales: observación ≥ ${r.umbrales.observacion}, rechazo ≥ ${r.umbrales.rechazo} · Meta del informe: R² ≥ 0.85</p></div>`;
  if (r.distribucion) {
    h += `<div class="tarjetas">` + Object.entries(r.distribucion).map(([k, v]) => tarjeta(k, v, "imágenes del dataset")).join("") +
      tarjeta("Área para el índice", Object.entries(r.fuente_area).map(([k, v]) => `${FUENTE_AREA[k]}: ${v}`).join(", "), "imágenes") + `</div>`;
  }
  h += `<div class="fila">${r.grafico_hist ? `<div class="caja"><img class="grafico" src="${r.grafico_hist}"></div>` : ""}
    <div class="caja"><img class="grafico" src="${r.grafico_importancia}"></div></div>`;
  $("resultadoSev").innerHTML = h;
  document.querySelectorAll("#resultadoSev tr").forEach((tr) => { if (tr.cells[0] && tr.cells[0].textContent === r.mejor) tr.classList.add("mejor"); });
}

$("btnEvaluarSev").onclick = async () => {
  const a = $("archivoSev").files[0];
  if (!a) return aviso("Seleccione una imagen.");
  const form = new FormData();
  form.append("archivo", a); form.append("clase", $("claseSev").value);
  try {
    const r = await api("/severidad/evaluar", { method: "POST", body: form });
    $("resultadoEvalSev").innerHTML = `<div class="resultado" style="grid-template-columns:150px 1fr"><img src="${r.imagen}">
      <div><div style="font-size:18px">Severidad: <b>${r.severidad}</b> / 100 <span class="etiqueta ${r.categoria}">${r.categoria}</span></div>
      <p>Método: ${r.metodo}${r.severidad_formula != null ? ` · Valor por fórmula: ${r.severidad_formula}` : ""}<br>
      Área afectada: ${fmt(r.area_afectada * 100, 1)} % (${FUENTE_AREA[r.fuente_area]})</p>
      <span class="tiempo-final">⏱ ${fmt(r.tiempo_ms, 0)} ms</span></div></div>`;
  } catch (e) { aviso(e.message); }
};

// ------------------------------------------------------------------ M4 SERIES
$("serFuente").onchange = () => $("serCsv").classList.toggle("oculto", $("serFuente").value !== "csv");

$("btnSeries").onclick = () => {
  const form = new FormData();
  form.append("fuente", $("serFuente").value); form.append("periodo", $("serPeriodo").value);
  form.append("horizonte", $("serH").value); form.append("limite", $("serLim").value);
  if ($("serCsv").files[0]) form.append("archivo", $("serCsv").files[0]);
  ejecutarTarea(api("/series/analizar", { method: "POST", body: form }), "tareaSer", $("btnSeries")).then((r) => {
    const filas = r.comparacion.map((c) => [c.modelo, c.mae, c.rmse, c.mape != null ? c.mape + " %" : "—"]);
    let h = r.sintetica ? `<div class="alerta"><b>Serie SINTÉTICA:</b> generada a partir del dataset con tendencia y estacionalidad controladas. Sirve para validar el flujo de pronóstico, no para tomar decisiones sobre una planta real.</div>` : "";
    h += r.alerta.length ? `<div class="alerta">⚠ El pronóstico supera el límite de control (${r.limite}) en: ${r.alerta.join(", ")}</div>`
      : `<div class="exito">El pronóstico no supera el límite de control (${r.limite}).</div>`;
    h += `<div class="tarjetas">` + tarjeta("Periodos", r.periodos, "en la serie") + tarjeta("Prueba ADF (p)", r.p_adf, r.estacionaria ? "serie estacionaria" : "serie no estacionaria") +
      tarjeta("Mejor modelo", r.mejor, "menor RMSE en el tramo de prueba") + `</div>`;
    h += `<div class="caja"><h3>Histórico y pronóstico</h3><img class="grafico" src="${r.grafico_pronostico}"></div>
      <div class="fila"><div class="caja"><h3>Comparación de modelos</h3>${tablaHTML(["Modelo", "MAE", "RMSE", "MAPE"], filas)}
      <h3 style="margin-top:12px">Defectos por tipo</h3>${barrasHTML(r.por_tipo)}</div>
      <div class="caja"><h3>Descomposición</h3><img class="grafico" src="${r.grafico_descomposicion}"></div></div>
      <div class="caja"><h3>Valores pronosticados</h3>${tablaHTML(["Fecha", "Pronóstico", "Inferior 95 %", "Superior 95 %"],
        r.pronostico.map((p) => [p.fecha, p.valor, p.inferior, p.superior]))}</div>`;
    $("resultadoSer").innerHTML = h;
    document.querySelectorAll("#resultadoSer tr").forEach((tr) => { if (tr.cells[0] && tr.cells[0].textContent === r.mejor) tr.classList.add("mejor"); });
  }).catch(() => {});
};

// ------------------------------------------------------------------ M5 RESUMEN
$("btnEjemplo").onclick = async () => { $("textoResumen").value = (await api("/resumen/ejemplo")).texto; };

$("archivoTexto").onchange = async (e) => {
  const form = new FormData();
  form.append("archivo", e.target.files[0]);
  try { $("textoResumen").value = (await api("/resumen/leer", { method: "POST", body: form })).texto; } catch (err) { aviso(err.message); }
};

$("btnExtractivo").onclick = async () => {
  const datos = { texto: $("textoResumen").value, referencia: $("textoReferencia").value };
  if ($("resModo").value === "n") datos.n_oraciones = +$("resValor").value; else datos.porcentaje = +$("resValor").value;
  try {
    const r = await api("/resumen/extractivo", { json: datos });
    let h = `<div class="caja"><h3>Resumen extractivo (TextRank)</h3><p>${r.resumen}</p>
      <span class="tiempo-final">⏱ ${fmt(r.tiempo_ms, 0)} ms</span>
      <div class="tarjetas" style="margin-top:10px">` + tarjeta("Oraciones", `${r.oraciones_resumen} de ${r.oraciones_total}`) +
      tarjeta("Palabras", `${r.palabras_resumen} de ${r.palabras_original}`) + tarjeta("Tasa de compresión", fmt(r.compresion * 100, 1) + " %");
    if (r.rouge) h += tarjeta("ROUGE-1 / 2 / L", `${r.rouge.rouge1} / ${r.rouge.rouge2} / ${r.rouge.rougeL}`, "frente a la referencia");
    h += `</div><h3>Palabras clave</h3><div class="claves">${r.palabras_clave.map((p) => `<span>${p}</span>`).join("")}</div>
      <h3 style="margin-top:10px">Oraciones elegidas y su puntaje</h3>${tablaHTML(["Oración", "Puntaje"], r.ranking.map((x) => [x.oracion, x.puntaje]))}</div>`;
    $("resultadoRes").innerHTML = h;
  } catch (e) { aviso(e.message); }
};

$("btnAbstractivo").onclick = () => {
  ejecutarTarea(api("/resumen/abstractivo", { json: { texto: $("textoResumen").value } }), "tareaRes", $("btnAbstractivo")).then((r) => {
    $("resultadoRes").insertAdjacentHTML("afterbegin", `<div class="caja"><h3>Resumen abstractivo (mT5)</h3>
      <div class="alerta">Generado por IA: puede contener imprecisiones. Contrástelo con el documento original.</div><p>${r.resumen}</p></div>`);
  }).catch(() => {});
};

// ------------------------------------------------------------------ BASE DE CONOCIMIENTO
async function cargarKB() {
  const lista = await api("/conocimiento");
  if (!lista.length) { $("tablaKB").innerHTML = `<p class="vacio">La base está vacía. Nombre grupos en M2 Clustering para agregar clases.</p>`; return; }
  $("tablaKB").innerHTML = tablaHTML(["Ejemplos", "Nombre", "Criticidad", "Mantenimiento", "Datos", ""], lista.map((c) => [
    c.miniaturas.map((m) => `<img src="${m}">`).join(" "),
    `<input type="text" id="kbN${c.id}" value="${c.nombre}">`,
    `<select id="kbC${c.id}">${["Baja", "Media", "Alta"].map((x) => `<option ${x === c.criticidad ? "selected" : ""}>${x}</option>`).join("")}</select>`,
    `<textarea id="kbM${c.id}" rows="3">${c.mantenimiento}</textarea>`,
    `<small>${c.n_imagenes} imágenes<br>Contraste: ${c.textura.glcm_contraste}<br>Área: ${fmt(c.textura.area_afectada * 100, 1)} %<br>${c.etiqueta_original ? "Carpeta: " + c.etiqueta_original + "<br>" : ""}Act.: ${c.actualizado}</small>`,
    `<button onclick="guardarKB(${c.id})">Guardar</button><br><br><button class="peligro" onclick="borrarKB(${c.id})">Eliminar</button>`]));
}

async function guardarKB(id) {
  await api("/conocimiento/" + id, { method: "PUT", json: { nombre: $("kbN" + id).value, criticidad: $("kbC" + id).value, mantenimiento: $("kbM" + id).value } });
  aviso("Clase actualizada.", true);
}

async function borrarKB(id) {
  if (!confirm("¿Eliminar esta clase de la base de conocimiento?")) return;
  await api("/conocimiento/" + id, { method: "DELETE" });
  cargarKB();
}

$("importarKB").onchange = async (e) => {
  const form = new FormData();
  form.append("archivo", e.target.files[0]);
  try { const r = await api("/conocimiento/importar", { method: "POST", body: form }); aviso(`Se importaron ${r.clases} clases.`, true); cargarKB(); }
  catch (err) { aviso(err.message); }
};

// ------------------------------------------------------------------ HISTORIAL
async function cargarHistorial() {
  const r = await api("/historial");
  if (!r.registros.length) { $("tablaHist").innerHTML = `<p class="vacio">No hay inspecciones registradas.</p>`; return; }
  $("tablaHist").innerHTML = `<p>Total: <b>${r.estadisticas.total}</b> inspecciones (se muestran las últimas 500).</p>` +
    tablaHTML(["#", "Fecha", "Imagen", "Grad-CAM", "Archivo", "Clase", "Confianza", "Severidad", "Decisión", "Tiempo"], r.registros.map((x) => [
      x.id, x.fecha, `<img src="/api/historial/imagen/${x.id}">`, `<img src="/api/historial/imagen/${x.id}?tipo=gradcam">`, x.archivo,
      x.clase + (x.revisar ? " ⚠" : ""), fmt(x.confianza * 100, 1) + " %", x.severidad, `<span class="etiqueta ${x.categoria}">${x.categoria}</span>`,
      `${fmt(x.tiempo_ms, 0)} ms (${x.dispositivo})`]));
}

$("btnBorrarHist").onclick = async () => {
  if (!confirm("¿Borrar todo el historial de inspecciones?")) return;
  await api("/historial", { method: "DELETE" });
  cargarHistorial();
};

// ------------------------------------------------------------------ inicio de la app
cargarInicio().catch((e) => aviso("No se pudo conectar con el servidor: " + e.message));
