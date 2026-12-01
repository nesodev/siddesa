# Guía técnica para exponer SIDDESA

Esta guía combina el orden para presentar la aplicación con la explicación de lo que realmente ejecuta el código. La idea central es contar primero el recorrido de los datos y después explicar cada módulo cuando aparezca en pantalla.

## 1. Estado actual de esta instalación

- SIDDESA está levantado en `http://127.0.0.1:8000` y el navegador está mostrando un resultado del módulo M4. El servidor debe seguir ejecutándose mientras se usa la página.
- El entorno aislado `.venv` usa Python 3.13 e incluye PyTorch y las dependencias de `requirements.txt`. Se descargaron los pesos oficiales MobileNetV2 de ImageNet en `artifacts/torch`.
- La computadora está ejecutando el sistema con CPU. El selector GPU del programa solo contempla CUDA para NVIDIA; el código no habilita MPS para Apple Silicon.
- La carpeta del proyecto contiene el informe de ejemplo de M5, pero no contiene el dataset NEU, un clasificador de defectos ya entrenado, un modelo de severidad, una base de conocimiento poblada ni inspecciones guardadas. Los pesos de ImageNet son la red base; no equivalen a un clasificador de acero entrenado.
- Se comprobó la ruta M4 sintética y la ruta M5 extractiva. En la ejecución actual, M4 procesó 120 periodos, eligió SARIMA en el tramo de prueba y generó fechas del 2 al 15 de diciembre de 2026. M5 seleccionó 5 de 27 oraciones del informe incluido: 116 de 600 palabras, 80,7 % de compresión.

### Cómo iniciar o detener el servidor en esta Mac

El servidor que ya está abierto usa el puerto 8000; no se debe abrir una segunda instancia en ese mismo puerto. Para iniciarlo de nuevo desde una terminal en la raíz del proyecto:

```bash
MPLCONFIGDIR=/private/tmp/siddesa-matplotlib .venv/bin/python iniciar.py
```

`iniciar.py` muestra la URL, ejecuta Uvicorn en `127.0.0.1:8000` y trata de abrir el navegador después de tres segundos. Detener el proceso con `Ctrl+C`. Los archivos `.bat` entregados son para Windows; en Mac se usa el comando anterior. La variable `MPLCONFIGDIR` dirige la caché de Matplotlib a una carpeta temporal escribible.

## 2. Apertura sugerida: qué es y qué problema aborda

> SIDDESA es una aplicación web local de apoyo a la inspección de superficies de acero. Integra cinco módulos: clasificación de imágenes, agrupamiento no supervisado, estimación de severidad, pronóstico temporal y resumen de informes. Conecta los resultados visuales con recomendaciones de mantenimiento, historial y reportes. La persona inspectora sigue siendo responsable de revisar los casos dudosos.

El acrónimo se presenta en pantalla como **Sistema Inteligente para la Detección de Defectos en Superficies de Acero**. En términos técnicos, M1 es un **clasificador de imágenes completas**: asigna una etiqueta de una lista aprendida. No es un detector de objetos como YOLO y no dibuja cajas nuevas alrededor de defectos. El mapa Grad-CAM muestra regiones de activación que ayudan a interpretar la decisión, pero no es una segmentación exacta del defecto ni una prueba causal.

Conviene distinguir tres tipos de resultado:

1. **Predicción aprendida:** M1 clasifica con una CNN ajustada sobre los datos de entrenamiento; M3 aproxima un índice numérico mediante regresión.
2. **Agrupamiento:** M2 forma grupos según similitud de embeddings sin usar las etiquetas para formar esos grupos.
3. **Reglas/cálculos de apoyo:** el índice objetivo de M3, el umbral de revisión de M1, la recomendación de mantenimiento y el límite de control de M4 incluyen reglas configurables.

## 3. Arquitectura: seguir una solicitud de principio a fin

La arquitectura es local y de tres capas lógicas:

1. **Interfaz:** `frontend/index.html`, `frontend/css/estilos.css` y `frontend/js/app.js`. Es HTML, CSS y JavaScript nativo, sin React ni otro framework. El menú oculta o muestra secciones; no cambia de página. La función `api()` llama con `fetch()` a rutas `/api/...`, serializa JSON y muestra errores.
2. **API/aplicación:** `backend/main.py` crea la app FastAPI. Valida entradas, abre archivos, delega trabajo en los módulos y empaqueta respuestas JSON. FastAPI sirve la raíz `/`, los estáticos `/static/...`, y la documentación interactiva automática `/docs`.
3. **Cómputo y almacenamiento:** `backend/ia/` usa PyTorch/torchvision, scikit-learn, OpenCV, scikit-image, pandas, statsmodels y NetworkX. El estado de la sesión está en `backend/estado.py`; archivos, modelos e historial quedan en `data/` y `artifacts/`.

Los trabajos largos no mantienen ocupada la solicitud HTTP inicial. `backend/tareas.py` crea un identificador de ocho caracteres, inicia un hilo daemon y guarda en memoria progreso, mensaje, tiempo y resultado. El navegador consulta `/api/tareas/{id}` cada 0,5 segundos. Esto explica las barras de progreso. El porcentaje restante es una estimación a partir del avance ya reportado; no es un cronómetro exacto. Si se reinicia el servidor, se pierden las tareas en curso y su estado en memoria.

### Qué persiste y dónde

| Ruta | Contenido |
|---|---|
| `data/datasets/` | Dataset extraído o su índice CSV; embeddings `.npy`, características `.csv` y clases asignadas por M2 cuando existen. |
| `data/subidas/` | Archivos comprimidos subidos desde la página. |
| `data/textos/` | Informe de ejemplo para M5. |
| `artifacts/torch/` | Caché de pesos MobileNetV2 preentrenados. |
| `artifacts/modelos/clasificador.pt` y `clasificador.json` | Estado entrenado de M1 y metadatos/métricas. |
| `artifacts/modelos/severidad.joblib` | Regresor, columnas, umbrales, referencia de contraste y métricas de M3. |
| `artifacts/base_conocimiento.json` | Clases, nombres, mantenimiento, criticidad y huellas para coincidencia. |
| `artifacts/siddesa.db` | Base SQLite del historial de inspecciones. |
| `artifacts/historial/` | PNG original y Grad-CAM asociados a cada inspección. |
| `artifacts/reportes/` | CSV/PDF exportados. |

Los pesos de MobileNet y los modelos ajustados por SIDDESA son cosas diferentes. Al reiniciar el proceso, el dataset activo vuelve a estar vacío aunque sus índices persistan: se vuelve a abrir desde “Datasets cargados antes”. Los modelos, JSON, SQLite e imágenes del historial sí se recuperan desde disco. El último resultado del clustering, en cambio, es estado en memoria y debe generarse de nuevo.

## 4. Pantalla Inicio y preparación de los datos

### Inicio

Empieza por las tarjetas: dispositivo, dataset, modelo de clasificación, modelo de severidad, número de clases en la base de conocimiento e inspecciones. En la instalación actual, “Sin dataset cargado”, “No entrenado” y los contadores en cero son el estado real, no una falla de la página. La pantalla de inicio consulta `/api/sistema`.

### Dataset

El sistema admite ZIP, 7z, TAR, TAR.GZ/TGZ o una ruta local a carpeta/archivo comprimido. Busca JPG, JPEG, PNG, BMP, TIF, TIFF, WEBP y GIF; intenta leer dimensiones y formato; ignora archivos ilegibles y carga, como máximo, 10.000 imágenes. Si usa carpeta, SIDDESA no necesita copiar las imágenes originales: crea un índice con rutas a ellas. La carga desde ruta es apropiada para una demo con el dataset ya descargado.

El nombre de la subcarpeta inmediata de cada imagen se toma como etiqueta. Si todo queda bajo una sola carpeta de imágenes, SIDDESA vacía la etiqueta: el dataset queda sin clases y se debe usar M2 para formar/nombrar grupos. Para entrenamiento supervisado, organice las imágenes por clase, por ejemplo `dataset/rayaduras/imagen.jpg` y `dataset/manchas/imagen.jpg`. Cada clase usada por M1 necesita al menos 10 imágenes y se necesitan al menos dos clases.

Busca XML Pascal VOC, asocia sus cajas por el nombre base del archivo y guarda las coordenadas y el tamaño original. Esas cajas se usan para estimar área en M3. La carga no entrena nada. Los tamaños más comunes, conteos, etiquetas, anotaciones y miniaturas sirven para validar que se apuntó a la carpeta correcta. El explorador navega páginas de 48 imágenes.

Los archivos comprimidos ZIP/TAR filtran durante la extracción a imágenes y XML. La rama 7z extrae los contenidos del archivo y luego el escáner usa los formatos de imagen reconocidos. Este detalle importa al analizar cómo se trata cada formato de entrada.

Al cargar se crea un índice CSV. Las representaciones derivadas se calculan después y se guardan en caché: `embeddings.npy` para vectores visuales y `caracteristicas.csv` para textura/área. La caché se reutiliza si la cantidad de filas coincide; no se recalcula solo porque el contenido de archivos externos con las mismas rutas haya cambiado.

## 5. M2 · Clustering: descubrir estructura y nombrar grupos

M2 es el paso útil cuando no se tienen etiquetas. También se puede ejecutar con datos etiquetados: las etiquetas reales sirven para comparar, no para producir K-Means/DBSCAN.

### Representación de imagen

1. Cada imagen se convierte a RGB de tres canales a partir de gris, se redimensiona a 200×200 y se normaliza con media/desviación de ImageNet.
2. La MobileNetV2 preentrenada en ImageNet permanece congelada. Se extraen sus mapas convolucionales, se aplica `AdaptiveAvgPool2d(1)` y se aplana la salida: 1.280 números por imagen, llamados *embedding*.
3. Se estandarizan las columnas y se aplica PCA para conservar 95 % de varianza, con un máximo de 100 componentes. Si alcanzar 95 % requiere más de 100, prima el límite de 100 y se conserva la varianza que resulte; la pantalla muestra el porcentaje real.

### Algoritmos y controles

- **K-Means:** requiere fijar K; la interfaz empieza con K=6. El botón “Buscar K” prueba de 2 a 10, muestra inercia (método del codo) y silueta, y propone el K con mayor silueta. Usa `n_init=5` en la búsqueda y `n_init=10` en la ejecución final; semilla 42.
- **DBSCAN:** forma grupos por densidad y puede marcar puntos como ruido (`-1`). Usa las primeras 10 componentes PCA. Si `eps` está vacío, lo estima con la mediana de la distancia al vecino número `min_samples`. No hay que interpretar ruido como una clase confirmada; el formulario no permite guardar el grupo de ruido.
- **Proyección 2D:** t-SNE o PCA. La proyección sirve para visualizar, no es el espacio ni la etiqueta que define el modelo. La agrupación se calcula antes sobre las componentes PCA; t-SNE recibe las primeras 50 componentes disponibles de cada imagen, mientras que PCA dibuja las dos primeras.
- **Métricas:** silueta, entre −1 y 1, más alta suele indicar más separación; Davies–Bouldin, más bajo suele ser mejor; Rand ajustado compara con la etiqueta real cuando existe; varianza y número de componentes describen la reducción PCA. En datasets grandes, silueta usa una muestra de hasta 3.000 puntos.

En la tabla de composición se ve qué clases reales caen dentro de cada grupo y su etiqueta dominante/pureza. Esto se interpreta como evaluación posterior. Una proyección visualmente separada no demuestra por sí sola calidad industrial ni que las etiquetas obtenidas tengan significado físico.

### Nombrado y base de conocimiento

Las ocho imágenes que aparecen por grupo son las más cercanas al centro del grupo en el espacio reducido. La persona escribe el nombre, selecciona criticidad Baja/Media/Alta y define mantenimiento. Guardar realiza dos acciones: agrega/actualiza la huella en `base_conocimiento.json` y crea `clases_cluster.csv`, que asigna esos nombres por imagen para que M1 pueda entrenar con la fuente “Grupos nombrados”. Grupos sin nombre se omiten.

La base compara un grupo nuevo con clases guardadas con embeddings centrados respecto a un promedio de referencia. Para recomendar una clase exige simultáneamente similitud de centroides ≥ umbral (0,50 por defecto) y cobertura ≥ 40 %: al menos ese porcentaje de imágenes debe superar el radio típico guardado (percentil 10 de similitud de la clase). Si falla alguna condición, informa “tipo nuevo” en lugar de forzar una recomendación. Coincidencia es sugerencia, no validación automática.

## 6. M1 · Clasificación: entrenamiento e inspección

### Entrenamiento

M1 es clasificación supervisada: necesita etiqueta desde subcarpetas (`carpetas`) o desde `clases_cluster.csv` (`clusters`). Los registros sin etiqueta se filtran. El código exige dos clases y al menos 10 imágenes por clase para poder dividir los datos.

La partición es estratificada 70 % entrenamiento, 15 % validación y 15 % prueba, con semilla 42. “Estratificada” intenta preservar la proporción de clases. Las transformaciones comparten tamaño, escala de grises convertida a tres canales y normalización ImageNet. Solo el entrenamiento recibe aumentos aleatorios: volteo horizontal/vertical, rotación de hasta 10° y cambios modestos de brillo/contraste.

La arquitectura es MobileNetV2 con pesos ImageNet. Se reemplaza la cabeza de salida por `Dropout(0.3)` y una capa lineal de 1.280 entradas a N clases. El aprendizaje usa entropía cruzada y Adam en dos fases:

1. **Fase 1:** congela `features`; entrena la cabeza con tasa 0,001.
2. **Fase 2:** desbloquea los últimos cuatro bloques de `features`; ajusta con tasa 0,0001.

El valor predeterminado de la UI es 5 épocas para fase 1 y 3 para fase 2; fase 2 admite cero épocas. Hay parada temprana con paciencia 2 usando la pérdida de validación. Se restaura el mejor estado según esa pérdida y recién entonces se evalúa el conjunto de prueba, que genera exactitud, precisión, exhaustividad/recall, F1 y matriz de confusión. La matriz tiene filas reales y columnas predichas. Las curvas de entrenamiento/validación ayudan a detectar divergencia o sobreajuste.

El resultado persistente es `clasificador.pt` (pesos del modelo) más `clasificador.json` (clases, dataset, fuente, fecha, particiones, métricas e historial por época). Esto permite reconstruir la cabeza y cargar el estado en futuras sesiones.

### Clasificación de nuevas imágenes

La persona selecciona una o varias imágenes. El backend convierte cada una a escala de grises, 200×200, aplica la transformación de inferencia y obtiene *logits*. `softmax` los convierte en valores que suman 1; se devuelve la clase con máximo valor y las probabilidades por clase.

El control de confianza inicia en 0,70. Si la probabilidad máxima es menor, el programa añade “se recomienda revisión humana”. No rechaza la imagen, no mide calibración probabilística y no ofrece una clase “desconocida”: toda imagen recibe una de las clases entrenadas. Por eso, si una imagen es de una categoría nunca vista, puede asignarse a la categoría conocida más parecida y aun mostrar una confianza alta.

Grad-CAM usa gradientes de la última capa convolucional (`features[-1]`) para ponderar sus mapas de activación respecto de la clase elegida. ReLU elimina valores negativos, se normaliza el mapa, se reescala y se superpone sobre la imagen en escala de grises. Es una explicación aproximada de zonas que influyeron, no una máscara de píxeles exacta.

La tarjeta combina clase, confianza y probabilidades, Grad-CAM, severidad, área estimada y mantenimiento de la base si el nombre predicho coincide con una clase conocida. Cada inspección se registra con fecha, dispositivo, tiempo, indicador de revisión, imagen y Grad-CAM.

## 7. M3 · Severidad: variables, fórmula y regresión

M3 resume severidad en escala 0–100 y categoriza según umbrales configurables: por debajo de observación, **Aceptable**; desde 35 hasta antes de 65, **Observación**; desde 65, **Rechazo** por defecto.

### Características

Con imagen de 200×200 en gris, el módulo calcula 19 variables:

- 4 propiedades GLCM: contraste, energía, homogeneidad y correlación. Reduce niveles de gris a 64 (`gris // 4`); la matriz de coocurrencia mide pares a distancia 1 en cuatro orientaciones (0°, 45°, 90°, 135°), simétrica y normalizada; promedia orientaciones.
- 4 estadísticas de intensidad: media, desviación estándar, percentiles 5 y 95.
- 10 valores de histograma LBP (*Local Binary Pattern*) con 8 vecinos, radio 1 y patrón `uniform`.
- Área afectada por segmentación heurística. Suaviza con Gauss 31×31, calcula diferencia absoluta contra el fondo suavizado, aplica Otsu con mínimo 15, apertura morfológica 3×3 y dilatación 5×5; la fracción de píxeles restantes es el área.

Si hay XML Pascal VOC, el área de las cajas se escala a 200×200 y se rasteriza como unión de regiones. Ese valor se usa para generar el índice objetivo en entrenamiento. La entrada del regresor, sin embargo, siempre usa el área segmentada, porque una imagen nueva normalmente no trae XML.

### Índice y entrenamiento

La fórmula de referencia es:

```text
índice = 100 × (0,5 × área + 0,3 × contraste_normalizado + 0,2 × peso_de_clase)
contraste_normalizado = clip(contraste_GLCM / percentil95_del_dataset, 0, 1)
```

La criticidad de la base asigna peso 0,3 (Baja), 0,6 (Media) o 1,0 (Alta); si no hay clase asociada, usa 0,6. El modelo calcula características y construye `y` con esta fórmula, usando XML cuando existe y la segmentación de lo contrario. Luego divide 85 % entrenamiento/validación y 15 % prueba. Compara Random Forest (100/200 árboles, profundidad sin límite/12) y Gradient Boosting (100/200 estimadores, tasa 0,05/0,1) con GridSearchCV de 5 particiones y criterio R². Elige mayor R² medio de validación cruzada y reporta MAE, RMSE y R² en el test retenido, importancia de variables e histograma.

**Límite metodológico clave:** el objetivo de entrenamiento se genera con la propia fórmula heurística anterior; no son mediciones metalúrgicas etiquetadas por especialistas. La regresión aprende a aproximar ese índice a partir de características disponibles, y sus métricas cuantifican concordancia con dicho índice, no precisión frente a severidad física real. Sin modelo entrenado, “Evaluar una imagen” usa directamente la fórmula; con modelo, presenta predicción del regresor y también calcula la fórmula de comparación.

## 8. M4 · Series temporales: de eventos a pronóstico

Hay tres fuentes:

1. **Sintética:** crea 120 días, semilla 42, con tendencia suave y seno semanal; asigna fechas a imágenes o a 1.800 eventos de seis nombres de defecto si no hay dataset. Sirve para enseñar el flujo. No representa producción observada.
2. **CSV:** exige `fecha`; admite `cantidad` y `tipo`. Una fila por evento cuenta como 1. Si hay `cantidad`, repite esa fila esa cantidad entera de veces. `tipo` se vuelve “defecto” si falta.
3. **Historial:** reutiliza fecha/clase de inspecciones M1.

El selector agrega por día (`D`) o semana (`W`); los periodos sin eventos quedan con conteo cero. Se necesitan al menos 20 periodos, no solo 20 registros. Se ejecuta descomposición aditiva con estacionalidad 7 para día o 4 para semana y ADF para evaluar estacionariedad (p < 0,05 se muestra como estacionaria).

Se aparta el tramo cronológicamente final: `max(7, 15 % de la serie)` periodos. Se comparan tres pronósticos:

- **Ingenuo:** repite el último valor; escala su intervalo con desviación de diferencias.
- **SARIMA:** SARIMAX orden `(1,1,1)` y componente estacional `(1,0,1,s)` si hay al menos tres ciclos; de lo contrario sin orden estacional.
- **LSTM:** una variable de entrada, 32 unidades, ventanas de hasta 14 periodos, Min–Max, Adam a 0,01 y 150 épocas. Pronostica recursivamente, alimentando cada predicción como siguiente entrada.

Se comparan MAE, RMSE y MAPE (MAPE omite periodos reales con cero); gana el menor RMSE. El ganador se vuelve a ajustar con la serie completa para el horizonte elegido. El gráfico presenta histórico, predicción en el tramo de prueba, horizonte e intervalo nominal 95 %. El intervalo proviene del modelo SARIMA o de una estimación por dispersión de residuales/diferencias en LSTM/ingenuo. El límite de control manual o automático (`media + 2 desviaciones estándar`) activa una alerta en fechas cuyo pronóstico lo supera.

En la preparación de esta guía se corrigió la fecha fija original `2026-01-01`: ahora los 120 días sintéticos terminan en el día actual del sistema e incluyen eventos en ambos extremos para cubrir toda la ventana. Así, con horizonte diario 14, la tabla apunta a los próximos 14 días. La semilla y la simulación siguen siendo deterministas. En la ejecución final comprobada, ADF obtuvo p=0,4876 (no estacionaria), SARIMA ganó por RMSE=4,923 frente a 8,103 del ingenuo y 7,141 de LSTM; el límite fue 26,20, sin alerta. El horizonte visible va del 2 al 15 de diciembre de 2026. Debe seguir describiéndose como **serie sintética**, nunca como pronóstico real de una planta.

## 9. M5 · Resumen: TextRank y modelo opcional

La interfaz acepta texto pegado, un archivo TXT o un PDF. `pypdf` extrae el texto embebido; no hay OCR, así que un PDF compuesto solo por escaneos puede producir texto vacío. La limpieza une palabras separadas por guion de fin de línea y normaliza espacios.

TextRank es extractivo: conserva las oraciones originales, no inventa paráfrasis. La segmentación es una expresión regular sobre signos `.?!` y mayúscula/símbolo siguiente. Solo considera oraciones con al menos cuatro palabras y exige tres o más. Crea vectores TF-IDF con una lista fija de palabras vacías en español/inglés, calcula similitud coseno entre oraciones, elimina la diagonal y usa PageRank sobre el grafo de similitudes. Selecciona las N oraciones con mayor puntuación y las devuelve en el orden original del documento. El campo de longitud permite N oraciones o porcentaje del total.

También muestra palabras clave (suma de pesos TF-IDF por término, hasta diez), palabras/compresión, ranking de oraciones y tiempo. Si se escribe un resumen de referencia, calcula ROUGE-1 y ROUGE-2 (F1 de n-gramas) y ROUGE-L (F1 de subsecuencia común más larga). ROUGE compara coincidencia textual; no mide por sí solo fidelidad técnica.

mT5 es un camino abstractivo opcional, con modelo `csebuetnlp/mT5_multilingual_XLSum`, librerías adicionales y descarga aproximada de 2,3 GB en su primer uso. El código trunca la entrada a 512 tokens y genera con búsqueda de haces. Puede redactar datos imprecisos; hay que contrastarlo con el documento. En esta instalación no está instalado y no hace falta para demostrar M5.

## 10. Base de conocimiento, historial y reportes

- **Base de conocimiento:** por clase guarda nombre, mantenimiento, criticidad, contador de imágenes, fecha, miniaturas, textura promedio, dataset(s), centroide y umbral de radio. Puede editar, eliminar, importar o exportar JSON. Su recomendación se reutiliza en M2 y su criticidad alimenta la fórmula M3.
- **Historial:** SQLite crea la tabla `inspecciones` y guarda identificador, fecha, archivo, clase, confianza, severidad, categoría, dispositivo, tiempo, rutas de imagen/Grad-CAM y si requiere revisión. La pantalla consulta hasta 500 filas; las estadísticas agregan por clase/categoría.
- **CSV:** exporta los registros del historial. **PDF:** gráfica de clases/categorías y hasta las últimas 30 inspecciones con imágenes y Grad-CAM. Borrar historial elimina filas e imágenes PNG asociadas; no es un paso necesario para la presentación.

## 11. Guion para una demostración fluida

### Antes de exponer

1. Conseguir el NEU del autor en la [página oficial de Northeastern University](https://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/): NEU-DET incluye XML Pascal VOC; NEU-CLS es la variante de solo imágenes. No viene dentro de SIDDESA. La página recomienda citar el trabajo de origen. Confirmar que las imágenes están separadas en subcarpetas de clase si se planea entrenar M1 directamente. Si la fuente no tiene etiquetas, el flujo es M2, nombrado manual y luego M1 con `clusters`.
2. Cargar el dataset, revisar los conteos/miniaturas, ejecutar el clustering que se mostrará y guardar los nombres/mantenimientos. Entrenar M1 y M3 antes de la exposición: sobre CPU, la propia documentación estima unos minutos para NEU en M1 y M2 necesita generar embeddings/t-SNE. No conviene llenar la exposición con esperas de entrenamiento.
3. Seleccionar 2–3 imágenes de prueba de las mismas clases conocidas para M1. Tener listo un CSV real solo si se presentará M4 con registros de planta; debe tener fechas suficientes y al menos 20 periodos agregados.
4. No iniciar otra aplicación en el puerto 8000 mientras esta ya está abierta. La página actual está lista para mostrar M4 sintético; el informe de ejemplo está en el botón de M5.

### Orden en pantalla y frases de transición

1. **Inicio:** “Este tablero lee el estado actual; ahora está en CPU y sin dataset/modelos de acero, así que comenzaré por la estructura del flujo”.
2. **Dataset:** cargar por ruta local o archivo; explicar carpetas = etiquetas, XML = cajas disponibles para severidad, muestra = control de entrada.
3. **M2:** buscar K (o usar K=6 en NEU), comparar codo/silueta, ejecutar y recorrer mapa, métricas y composición. Nombrar grupos de interés y documentar mantenimiento. “El algoritmo encuentra grupos; el conocimiento del dominio asigna el nombre”.
4. **M1:** elegir carpetas o clusters; entrenar; explicar partición, dos fases y métricas de prueba. Si los modelos se prepararon previamente, mostrar sus métricas ya guardadas en lugar de volver a entrenar.
5. **M3:** mostrar umbrales y características; decir con precisión que el target es el índice fórmula/heurístico. Evaluar una imagen o explicar el bloque de severidad que aparece junto a la clasificación.
6. **M1 → Clasificar:** subir una imagen, leer clase/probabilidades, pasar a Grad-CAM, explicar la alerta si confianza < umbral y la recomendación de mantenimiento. Mostrar que cada inspección termina en historial.
7. **M4:** en esta instalación se puede pulsar directamente “Analizar y pronosticar” con fuente sintética. Leer periodo, ADF, tabla MAE/RMSE/MAPE, ganador, banda y límite; señalar explícitamente la etiqueta SINTÉTICA. Para planta real, cambiar a CSV.
8. **M5:** “Cargar texto de ejemplo”, seleccionar cinco oraciones, pulsar resumen extractivo. Explicar por qué se ven oraciones originales, palabras clave y compresión; aclarar que mT5 es opcional y no forma parte de esta demo.
9. **Base de conocimiento e Historial:** cerrar el circuito con mantenimiento reutilizable, exportación JSON/CSV/PDF y persistencia local.

## 12. Conceptos para responder preguntas técnicas

- **Embedding:** vector numérico de la salida de una red que resume patrones visuales; aquí tiene 1.280 componentes y se usa para comparar/grupar.
- **Característica manual:** número interpretable calculado con fórmula/estadística (GLCM, LBP, intensidad, área). M3 usa estas variables.
- **Supervisado vs. no supervisado:** M1 recibe clase objetivo; M2 solo recibe embeddings y forma grupos. Si hay etiquetas, M2 las consulta después para calcular comparación, no para entrenarse.
- **Precisión/recall/F1:** precisión mide cuántas predicciones de una clase son correctas; recall, cuánto de la clase real se recupera; F1 combina precisión y recall con media armónica.
- **RMSE frente a MAE:** ambas miden error en las unidades de la serie; RMSE penaliza más los errores grandes. El código selecciona modelo por RMSE.
- **Grad-CAM:** explicación aproximada basada en activaciones/gradientes de CNN, no localizador de defecto certificado.
- **PCA/t-SNE:** reducciones para resumir/visualizar vectores. PCA retiene varianza; t-SNE intenta conservar vecindades locales. Una distancia del mapa 2D no se debe leer como distancia física exacta.
- **Semilla 42:** fija varias particiones y aleatoriedades, pero no convierte en idénticos todos los entrenamientos entre hardware/versiones.
- **Local:** navegador y FastAPI se comunican por loopback. M1, M2, M3 y el resumen TextRank procesan localmente; no hay cuenta ni servidor de SIDDESA. Descargar por primera vez los pesos opcionales sí requiere internet.

## 13. Limitaciones que conviene decir antes de que las pregunten

1. No es una instalación productiva conectada a cámaras, línea industrial, PLC o sistema MES; el usuario aporta imágenes/CSV.
2. La clase de salida de M1 pertenece al conjunto de entrenamiento. El umbral marca baja confianza, no reconoce de forma garantizada una clase nueva.
3. Grad-CAM no delimita exactamente el defecto. M1 etiqueta la imagen completa.
4. M3 evalúa concordancia con un índice definido por reglas, no con una escala metalúrgica independiente.
5. La serie sintética valida el mecanismo; solo un CSV real/historial representativo permite hablar de operación real. ADF y banda de 95 % tampoco sustituyen análisis de residuos/validación operacional.
6. El límite técnico de dataset es 10.000 imágenes; en CPU, extracción/entrenamiento pueden tardar. t-SNE puede ser la parte más costosa de una demo grande.
7. PDF escaneado sin capa de texto no tiene OCR. mT5 no está instalado y añade una descarga grande.
8. Los hilos y el estado de sesión son de una sola instancia local; no hay cola persistente, autenticación, roles ni coordinación de varios usuarios.
9. `requirements.txt` declara mínimos (`>=`) y permite que pip instale versiones nuevas; `versiones_probadas.txt` documenta una combinación concreta para reproducibilidad. Si se reinstala en otra fecha, el entorno podría resolver versiones distintas.

## 14. Mapa rápido de código

- Arranque: `iniciar.py`; instalación Windows: `instalar.bat`; dependencias Python: `requirements.txt`; dependencias mT5: `requirements-opcional.txt`.
- API y rutas: `backend/main.py`; rutas/constantes: `backend/config.py`; sesión y dispositivo: `backend/estado.py`; tareas/progreso: `backend/tareas.py`.
- Datos: `backend/dataset.py`; preprocesamiento: `backend/ia/preprocesamiento.py`.
- M1: `backend/ia/clasificacion.py`; M2: `backend/ia/clustering.py`; M3: `backend/ia/severidad.py`; M4: `backend/ia/series.py`; M5: `backend/ia/resumen.py`.
- Huellas y mantenimiento: `backend/conocimiento.py`; SQLite: `backend/historial.py`; CSV/PDF: `backend/reportes.py`; gráficos: `backend/graficos.py`.
- Vista: `frontend/index.html`; estilos: `frontend/css/estilos.css`; interacción: `frontend/js/app.js`.
- Manuales entregados: `docs/Manual_de_Instalacion_SIDDESA.docx` y `docs/Manual_de_Usuario_SIDDESA.docx`.

## 15. Endpoints principales

| Área | Rutas |
|---|---|
| Estado/tareas | `GET /api/sistema`, `POST /api/sistema/dispositivo`, `GET /api/tareas/{id}` |
| Dataset | `POST /api/dataset/subir`, `POST /api/dataset/ruta`, `GET /api/dataset`, `GET /api/dataset/anteriores`, `POST /api/dataset/abrir`, `GET /api/dataset/imagenes`, `GET /api/imagen/{idx}`, `GET /api/fuentes` |
| M1 | `POST /api/clasificacion/entrenar`, `GET /api/clasificacion/metricas`, `POST /api/clasificacion/predecir` |
| M2 | `POST /api/clustering/buscar_k`, `POST /api/clustering/ejecutar`, `POST /api/clustering/nombrar` |
| M3 | `POST /api/severidad/entrenar`, `GET /api/severidad`, `POST /api/severidad/evaluar` |
| M4 | `POST /api/series/analizar` |
| M5 | `GET /api/resumen/ejemplo`, `POST /api/resumen/leer`, `POST /api/resumen/extractivo`, `POST /api/resumen/abstractivo` |
| Conocimiento | `GET /api/conocimiento`, `PUT/DELETE /api/conocimiento/{id}`, `GET /api/conocimiento/exportar`, `POST /api/conocimiento/importar` |
| Historial/reportes | `GET /api/historial`, `GET /api/historial/imagen/{id}`, `GET /api/historial/csv`, `GET /api/historial/pdf`, `DELETE /api/historial` |

El endpoint `POST /api/dataset/preparar` también existe para calcular embeddings y características por separado; la interfaz normalmente dispara esos cálculos automáticamente al ejecutar módulos que los necesitan.

---

# Segunda parte · Fundamento teórico y defensa técnica

Los primeros capítulos describen qué hace la aplicación y qué se puede mostrar. Esta parte desarrolla las ideas matemáticas detrás de las técnicas. Al exponer, conviene presentar cada resultado en cuatro niveles: **problema que se quiere resolver → representación matemática de los datos → método de cálculo/ajuste → interpretación y límites del resultado**. Ese orden evita presentar un nombre de algoritmo como si, por sí solo, demostrara que el sistema funciona en una planta.

## 16. Mapa conceptual: qué tipo de conocimiento produce cada módulo

SIDDESA no aplica un único modelo a cinco tareas. Combina distintos problemas estadísticos y de aprendizaje automático:

| Módulo | Tipo de problema | Entrada matemática | Salida | Qué se aprende de los datos |
|---|---|---|---|---|
| M1 | Clasificación supervisada | Tensor de píxeles de una imagen | Clase y puntuaciones por clase | Parámetros de una red para separar categorías etiquetadas |
| M2 | Agrupamiento no supervisado | Vector de características visuales | ID de grupo por imagen | Particiones geométricas sin usar las etiquetas reales |
| M3 | Regresión | 19 descriptores tabulares | Índice continuo de 0 a 100 | Aproximación de una fórmula construida por el sistema |
| M4 | Pronóstico de serie temporal | Conteos ordenados en el tiempo | Conteos futuros e intervalo | Estructura temporal estimada en la serie observada |
| M5 | Selección de texto | Oraciones representadas por términos | Oraciones originales seleccionadas | Importancia relativa dentro del documento, no hechos nuevos |

“Entrenamiento” no significa lo mismo en todos los módulos. En M1 se ajustan millones de parámetros de una red; en M2 K-Means estima centroides para la ejecución; en M3 se ajusta un estimador tabular contra un índice sintético; en M4 se ajustan modelos temporales para comparar pronósticos; en M5 TextRank no entrena pesos con SIDDESA: construye un grafo para cada documento y calcula centralidad.

También hay cuatro nociones que deben mantenerse separadas:

1. **Predicción:** una función transforma una entrada en una respuesta, por ejemplo imagen → clase.
2. **Confianza o puntuación:** expresa la preferencia relativa del modelo entre sus salidas. No equivale automáticamente a probabilidad calibrada ni a certeza física.
3. **Validación:** mide el comportamiento sobre datos no usados para ajustar los parámetros. Su valor depende de que la partición represente el uso real y no tenga fuga de información.
4. **Criterio de operación:** una regla que convierte un número en una acción o categoría, por ejemplo “revisar si confianza < 0,70”. La regla no se aprende necesariamente del conjunto de datos.

## 17. Fundamento de visión artificial y M1

### 17.1 Una imagen es una señal muestreada

Una imagen en escala de grises se puede representar como una matriz discreta `I ∈ {0,…,255}^{H×W}`. Cada píxel es una medición de intensidad; no contiene directamente conceptos como “rayadura” o “picadura”. El modelo tiene que hallar regularidades en combinaciones de píxeles: bordes, orientación, repetición, contraste, forma y contexto.

El redimensionado a 200×200 normaliza el tamaño del tensor, aunque modifica la escala física del defecto si las imágenes originales tienen resoluciones distintas. Convertir gris a tres canales hace compatible la entrada con una red entrenada en RGB; los tres canales contienen la misma intensidad. No se recupera información de color con esta operación.

La normalización por canal de ImageNet aplica `x'=(x−μ)/σ`, con medias `[0,485; 0,456; 0,406]` y desviaciones `[0,229; 0,224; 0,225]`. Esto pone los datos aproximadamente en la escala que esperaba la red preentrenada. Aplicar una normalización diferente en entrenamiento e inferencia cambiaría la distribución de entrada y degradaría el resultado.

### 17.2 Qué calcula una convolución

Una capa convolucional desliza pequeños filtros sobre la matriz de entrada. Para un filtro `K`, la activación en posición `(i,j)` es, simplificando, `z(i,j)=ΣuΣv K(u,v) I(i+u,j+v)+b`. Los pesos `K` se aprenden; al inicio, las capas suelen responder a patrones locales simples. Las capas posteriores combinan mapas de activación y pueden responder a motivos más grandes y abstractos.

Una CNN construye una jerarquía: filtros locales → mapas de rasgos → representaciones más complejas → puntuaciones de clases. El *stride* y el *pooling* reducen el ancho y el alto, mientras el número de canales suele crecer. Por ello la representación final no es una lista de píxeles originales, sino un resumen aprendido de patrones espaciales.

### 17.3 Por qué MobileNetV2 es liviana

Una convolución estándar mezcla dos operaciones: filtra espacialmente cada canal y combina los canales de entrada para producir nuevos canales. Si la imagen tiene `C_in` canales, la salida `C_out` y el filtro es `k×k`, el costo aproximado es proporcional a `k² C_in C_out` por posición.

MobileNetV2 reduce ese costo mediante **convolución separable en profundidad**: primero aplica un filtro espacial independiente por canal (`k² C_in`) y después una convolución 1×1 que combina canales (`C_in C_out`). El costo aproximado pasa a `k² C_in + C_in C_out`, mucho menor cuando `k` y `C_out` son grandes.

Sus bloques *inverted residual* amplían temporalmente los canales con una capa 1×1, procesan cada canal con convolución de profundidad y luego proyectan a una dimensión más pequeña mediante otra 1×1. La conexión residual une entrada y salida cuando sus dimensiones permiten la suma. La proyección final es lineal para evitar que una no linealidad destruya información en el cuello de botella. La idea de “invertido” se refiere a que el bloque estrecho está en los extremos y la expansión en el medio, a diferencia del cuello de botella residual clásico.

En SIDDESA, `features` produce mapas espaciales; el promedio adaptativo agrega cada mapa a un valor, y el aplanado da un vector de 1.280 componentes por imagen. Por tanto, el *embedding* tiene forma `[N,1280]` para `N` imágenes. Al promediar espacialmente, se reduce la sensibilidad a la ubicación exacta de un rasgo, pero también se pierde parte de la información de posición.

### 17.4 Transferencia de aprendizaje: qué se conserva y qué se adapta

MobileNetV2 viene con parámetros ajustados en ImageNet, un conjunto amplio de imágenes generales. Esos parámetros ofrecen filtros visuales iniciales; no contienen por ello conocimiento específico garantizado sobre defectos de acero. La **transferencia de aprendizaje** reutiliza una representación aprendida en una tarea de origen para una tarea objetivo con menos datos.

SIDDESA lo hace en dos pasos. Primero congela la base y aprende una cabeza nueva: una capa lineal transforma `h∈R^1280` en `z∈R^C`, donde `C` es el número de clases. Luego permite actualizar los últimos cuatro bloques para adaptar los rasgos finales. La tasa de aprendizaje menor en esa fase limita cuánto cambian los pesos preentrenados. El *dropout* apaga aleatoriamente unidades durante entrenamiento y actúa como regularización: dificulta depender en exceso de una sola activación.

La transferencia puede ser útil con conjuntos modestos y acelerar convergencia. También tiene riesgos: diferencia de dominio entre ImageNet y micrografías/superficies de acero, pérdida de detalles por reducir a 200×200, y dependencia de las clases y condiciones de captura presentes en el entrenamiento. Congelar una red no hace automáticamente que sus rasgos sean adecuados para este dominio.

### 17.5 Logits, softmax y entropía cruzada

Para cada imagen, la capa final produce logits `z₁,…,z_C`, números reales sin límite que expresan evidencia relativa. `softmax` los transforma en una distribución que suma uno:

```text
p(c | x) = exp(z_c) / Σ_j exp(z_j)
```

La clase informada es `argmax_c p(c|x)`. Ejemplo ilustrativo: logits `[2,1,0]` producen aproximadamente `[0,665; 0,245; 0,090]`. El 0,665 significa que, entre esas tres salidas, la red favorece la primera; sin calibración y datos representativos no significa que exista un 66,5 % de probabilidad física de que la pieza pertenezca a esa clase.

Con etiqueta verdadera `y`, la pérdida de entropía cruzada para una observación es `L=−log p(y|x)`. Si la clase correcta recibe probabilidad alta, la pérdida es pequeña; si recibe probabilidad baja, la penalización crece. El entrenamiento busca minimizar la media de esta pérdida sobre lotes. Adam mantiene promedios móviles del gradiente y de su cuadrado para ajustar la escala del paso por parámetro; la tasa de aprendizaje controla el tamaño base de esos pasos.

### 17.6 Por qué existen entrenamiento, validación y prueba

El modelo minimiza error en entrenamiento, pero el objetivo real es responder a imágenes nuevas. La separación estratificada 70/15/15 intenta estimar esa generalización conservando proporciones de clase. Entrenamiento ajusta parámetros; validación compara épocas y detiene el aprendizaje; prueba se reserva para una medición final después de escoger el modelo.

La paciencia 2 de parada temprana significa que si la pérdida de validación no mejora durante dos épocas consecutivas, se detiene la fase y se restaura el estado con mejor pérdida validada. Esto reduce el riesgo de seguir adaptándose al conjunto de entrenamiento. No elimina el sobreajuste ni sustituye validar en otra planta, cámara, lote, iluminación u operador.

Las métricas contestan preguntas distintas. Para una clase, `precision=TP/(TP+FP)` pregunta “de lo que marqué como esta clase, ¿cuánto era correcto?”; `recall=TP/(TP+FN)` pregunta “de los ejemplos reales de esta clase, ¿cuántos detecté?”; `F1=2·precision·recall/(precision+recall)` combina ambas con media armónica. La exactitud `(TP+TN)/total` puede ser engañosa con clases desbalanceadas: si 95 % son normales, predecir siempre normal ya da 95 % de exactitud, pero recall cero para defectos raros.

La matriz de confusión aporta el patrón de error: filas = clase real, columnas = predicción. Una diagonal fuerte indica aciertos; valores fuera de diagonal muestran confusiones concretas. En inspección, el costo de confundir un defecto crítico con uno leve puede diferir del costo de una falsa alarma; la matriz ayuda a ver el problema, pero SIDDESA no implementa una función de costo industrial ponderada.

### 17.7 Qué explica Grad-CAM

Grad-CAM usa mapas de activación `A^k` de una capa convolucional y el gradiente de la puntuación de la clase respecto a cada mapa. El peso aproximado de canal es `α_k = promedio espacial(∂s_c/∂A^k)`. El mapa se construye como `L_c = ReLU(Σ_k α_k A^k)` y luego se reescala para visualizarlo.

La interpretación es: “estas regiones tuvieron activaciones que contribuyeron a la puntuación de esta clase según esta aproximación”. No equivale a “el defecto está exactamente dentro de esta región”. El mapa tiene resolución limitada por los mapas convolucionales, se interpola sobre la imagen y puede destacar textura correlacionada o fondo. Grad-CAM ofrece una pista para inspección y depuración, no causalidad ni una máscara de anotación.

## 18. Fundamento de M2: geometría, PCA, clustering y visualización

### 18.1 El espacio donde se agrupan las imágenes

Cada imagen se convierte en un vector de 1.280 componentes de MobileNet. Un algoritmo geométrico no conoce el significado “picadura”: solo compara distancias entre puntos. Se aplica estandarización por columna, `z=(x−media)/desviación`. Esto evita que una componente numéricamente grande domine solo por su escala. Si una dimensión tiene desviación cero se trata con la convención del escalador, sin información discriminante en esa columna.

La distancia euclidiana entre vectores es `d(x,y)=sqrt(Σ_j (x_j−y_j)²)`. Es útil, pero en espacios de alta dimensión las distancias tienden a concentrarse y muchas dimensiones pueden contener ruido. Por eso se usa PCA antes de K-Means y reducción aún más agresiva para DBSCAN.

### 18.2 PCA como proyección lineal de máxima varianza

PCA centra los datos y busca ejes ortogonales que expliquen la mayor varianza posible. El primer componente es la dirección que maximiza la varianza proyectada; el siguiente maximiza la restante bajo ortogonalidad, y así sucesivamente. En términos matriciales, son vectores propios de la covarianza o componentes de una descomposición SVD.

Si los autovalores son `λ₁≥λ₂≥…`, la fracción de varianza acumulada tras `q` componentes es `Σ_{j≤q}λ_j / Σ_j λ_j`. SIDDESA busca 95 %, con máximo 100 componentes. La reducción comprime y puede quitar ruido, pero PCA solo conserva variación lineal: no sabe qué variación corresponde a una clase industrial relevante. Varianza alta no garantiza poder predictivo alto.

### 18.3 K-Means, función objetivo e inicialización

K-Means necesita que se fije `K`. Busca asignaciones `r_i` y centros `μ_k` que minimicen la suma de cuadrados intra-grupo:

```text
J = Σ_i ||x_i − μ_{r_i}||²
```

Alterna asignación al centro más cercano y recalcular cada centro como promedio de puntos asignados hasta converger. Esta geometría favorece grupos compactos y aproximadamente esféricos; el centroide puede no representar un grupo alargado, con densidad variable o de tamaños muy distintos. También es sensible a escala, valores extremos e inicialización y siempre asigna cada punto a algún grupo.

K-Means converge a un mínimo local, no necesariamente al mínimo global. `n_init=10` ejecuta varias inicializaciones y conserva la solución de menor inercia. La semilla mejora repetibilidad. Inercia siempre tiende a disminuir al aumentar K, incluso si los grupos adicionales no aportan estructura útil; por eso el “codo” es una heurística, no una prueba de que exista un número verdadero de tipos.

La silueta mide cohesión y separación por punto. Si `a` es su distancia media a su propio grupo y `b` la distancia media al grupo alternativo más cercano, `s=(b−a)/max(a,b)`. Cerca de 1 sugiere que el punto está más cerca de su grupo; cerca de 0, que está en una frontera; negativa, posible asignación inadecuada. El promedio depende de la distancia elegida, la representación, el balance y el muestreo. No dice si un grupo es un defecto metalúrgico reconocible.

Davies–Bouldin resume qué tan dispersos son grupos respecto a su separación; valores menores suelen ser preferibles, aunque también favorece geometrías compactas. Rand ajustado (ARI) compara asignaciones contra etiquetas conocidas después del agrupamiento: ajusta el acuerdo esperado por azar; 1 indica particiones idénticas, cerca de 0 acuerdo similar al azar y puede ser negativo. ARI es evaluación posterior; si las etiquetas no participaron en el ajuste, M2 sigue siendo no supervisado.

### 18.4 DBSCAN: densidad en vez de centroides

DBSCAN considera vecindades de radio `ε`. Un punto que tenga al menos `min_samples` vecinos en esa región es núcleo; puntos alcanzables desde núcleos forman componentes densos; puntos que no pertenecen a ellos quedan como ruido, etiqueta `−1`. No se fija el número de grupos y puede hallar formas no esféricas.

La dificultad práctica es elegir `ε` y `min_samples`. Un `ε` pequeño fragmenta grupos y eleva ruido; uno grande puede fusionar grupos. La dimensión y escala cambian radicalmente la densidad. SIDDESA estima `ε` usando la mediana de las distancias al vecino `k`-ésimo y ejecuta sobre las primeras 10 componentes PCA; esa regla automática es un punto de partida, no un hiperparámetro validado para cada dataset. Excluir ruido de algunas métricas puede hacer que las puntuaciones describan solo la parte agrupada, así que hay que leer también cuántas imágenes quedaron fuera.

### 18.5 t-SNE no es el espacio del clustering

t-SNE convierte distancias entre puntos en probabilidades de vecindad y busca una representación 2D cuyas vecindades locales se parezcan a las originales. Su prioridad es preservar relaciones locales, no distancias globales ni el tamaño real de los grupos. La separación visual depende de hiperparámetros, inicialización y densidad; dos islas separadas en el dibujo no demuestran que haya dos clases naturales.

En SIDDESA las etiquetas de clustering se calculan en el espacio PCA; t-SNE se usa después para dibujar. Por eso, la gráfica es una visualización diagnóstica. Para interpretar el algoritmo hay que combinarla con la silueta, el conteo y composición de grupos, imágenes representativas y revisión de dominio. Los representantes cercanos al centro describen el prototipo visual geométrico, no necesariamente el caso más peligroso.

## 19. Fundamento de descriptores y M3

### 19.1 GLCM: estadística de pares de intensidades

Una matriz de coocurrencia de niveles de gris (GLCM) cuenta cuántas veces un píxel de nivel `i` aparece junto a otro de nivel `j` a una distancia y orientación dadas. Tras normalizar, `P(i,j)` se interpreta como proporción de pares. SIDDESA cuantiza 256 niveles a 64 niveles para limitar tamaño y promedia cuatro orientaciones a distancia 1.

Propiedades comunes se calculan desde `P`:

```text
Contraste = Σ(i−j)² P(i,j)          Energía = Σ P(i,j)²
Homogeneidad ≈ Σ P(i,j)/(1+|i−j|)   Correlación = dependencia entre i y j
```

Contraste alto suele reflejar pares con diferencia grande; energía alta, distribución concentrada/repetitiva; homogeneidad alta, pares de niveles cercanos; correlación, estructura lineal entre intensidades vecinas. Son descriptores estadísticos, no nombres de defectos. Promediar ángulos reduce dependencia de orientación, pero también puede borrar anisotropía: una rayadura orientada puede tener información útil precisamente en esa dirección.

### 19.2 LBP: microtextura por comparación local

Local Binary Pattern toma un píxel central `g_c`, compara vecinos `g_p` y registra bits según `s(g_p−g_c)`, donde `s(x)=1` si `x≥0`, si no 0. El patrón codifica si el entorno es más claro u oscuro que el centro, y un histograma resume la frecuencia de patrones en la imagen.

La opción `uniform` agrupa patrones con pocas transiciones 0↔1 y agrupa los demás en una categoría común. Con 8 vecinos se obtienen 10 bins en esta configuración. LBP captura microestructuras locales y suele tolerar cambios monotónicos de iluminación, pero no invariancia completa a escala, rotación o perspectiva; el tamaño del defecto y el remuestreo influyen.

Las cuatro estadísticas de intensidad (media, desviación y percentiles 5/95) resumen distribución global. No describen dónde están los valores. La combinación total es 4 GLCM + 4 intensidad + 10 LBP + 1 área segmentada = 19 variables de entrada.

### 19.3 Área: segmentación clásica y anotación

La segmentación heurística compara la imagen suavizada con una versión gaussiana de fondo. La diferencia absoluta busca variaciones locales; Otsu selecciona un umbral desde el histograma maximizando separación entre dos clases de intensidad. La apertura morfológica (erosión seguida de dilatación) elimina regiones pequeñas; la dilatación ensancha regiones para conectar o cubrir bordes. Finalmente `área = píxeles de máscara / total de píxeles` produce una fracción entre 0 y 1.

El método supone que el defecto contrasta localmente con el fondo. Iluminación no uniforme, textura natural, reflejos, ruido o suavizado excesivo pueden inflar o borrar la máscara. Si existen cajas XML Pascal VOC, SIDDESA rasteriza la unión de cajas y usa esa fracción como área al formar el target de entrenamiento. Una caja rectangular contiene tanto defecto como fondo; no equivale a una segmentación de píxeles. En inferencia normalmente no hay XML, por lo que la variable predictora sigue siendo el área heurística.

### 19.4 De un índice prescrito a una regresión

La regla objetivo de M3 se puede leer como una suma ponderada:

```text
S = 100 × (0,5 A + 0,3 C + 0,2 W)
A ∈ [0,1]; C = clip(contraste / p95, 0,1); W ∈ {0,3; 0,6; 1,0}
```

Como cada componente queda entre 0 y 1, la suma también, y multiplicar por 100 da escala nominal 0–100. Ejemplo: área 0,12, contraste normalizado 0,60 y clase de criticidad media `W=0,60` dan `100×(0,5×0,12+0,3×0,60+0,2×0,60)=36`. Con los umbrales predeterminados 35/65 sería “Observación”. El cálculo es reproducible y fácil de inspeccionar, pero sus pesos y cortes son decisiones de diseño, no leyes del acero.

La regresión aprende una función `f(x)≈S`. Random Forest construye árboles sobre muestras/variables aleatorias y promedia sus predicciones: reduce varianza frente a un árbol solo y modela interacciones, pero puede ser poco suave y extrapola mal fuera del rango visto. Gradient Boosting agrega árboles secuencialmente, cada uno corrigiendo parte del error de los anteriores; puede capturar relaciones no lineales, pero es sensible a hiperparámetros y puede sobreajustar.

GridSearchCV prueba combinaciones dentro de los datos de desarrollo. La validación cruzada de cinco particiones ajusta en cuatro pliegues y valida en el quinto, repitiendo la rotación; el `R²` promedio elige la configuración. Después se evalúa una sola vez en el 15 % retenido. `MAE=mean(|y−ŷ|)` es error absoluto promedio; `RMSE=sqrt(mean((y−ŷ)²))` penaliza más errores grandes; `R²=1−Σ(y−ŷ)²/Σ(y−media(y))²` compara con predecir la media del test y puede ser negativo si el modelo es peor.

Interpretación fundamental: como `y` se deriva de la fórmula, el regresor intenta aproximar esa fórmula con las características disponibles. Hay una diferencia técnica importante: `y` incluye el peso de criticidad de la clase, pero las 19 columnas `X` no incluyen la etiqueta ni el peso de clase. Durante una evaluación individual, la clase conocida sí entra en el cálculo de la fórmula de comparación, pero no como entrada del regresor. Si imágenes visualmente parecidas tienen clases con pesos diferentes, el regresor no puede recuperar esa diferencia de forma directa; aprenderá patrones promedio o correlaciones indirectas presentes en el conjunto. Para que la regresión reproduzca explícitamente el índice, el peso de criticidad tendría que estar entre sus variables predictoras, o se tendría que entrenar un modelo condicionado por clase.

Además, el percentil 95 de contraste que normaliza el objetivo se calcula antes de separar el 15 % de prueba; por tanto, una estadística del conjunto completo influye ligeramente en la escala de sus objetivos de prueba. Para una evaluación metodológica estricta, esa referencia debe calcularse solo dentro de cada partición de entrenamiento y aplicarse sin reajuste al pliegue de validación/prueba. Que el R² sea alto demostraría concordancia con el objetivo construido en esa partición, no que el índice mida daño físico, vida remanente o criterio de rechazo certificado. Para convertirlo en modelo de severidad de ingeniería, se necesitan mediciones objetivo independientes, protocolo de inspección, evaluación de acuerdo entre expertos y validación externa.

## 20. Fundamento de M4: señales, estacionariedad y pronóstico

### 20.1 La serie es una secuencia ordenada, no una tabla cualquiera

Una serie `y_t` es una observación indexada en el tiempo. El orden contiene información: un valor futuro no debe filtrarse al entrenamiento si se desea pronosticar el pasado. Por eso SIDDESA reserva el tramo final en orden cronológico, a diferencia de una partición aleatoria de imágenes.

Los eventos se agregan a conteos por día o semana. Reindexar el rango completo e insertar cero en periodos sin eventos afirma que “no hubo evento”, no que “no se observó”. Si el registro estuviera incompleto, esa distinción sería crítica. Cambiar frecuencia diaria a semanal altera escala, número de periodos y patrón estacional; 20 observaciones semanales representan mucha menos historia que 20 diarias.

### 20.2 Tendencia, estacionalidad y residuo

La descomposición aditiva escribe `y_t = T_t + S_t + R_t`: tendencia `T`, componente estacional `S` que se repite cada periodo y residuo `R`. Es apropiada cuando las oscilaciones estacionales tienen magnitud aproximadamente constante; una forma multiplicativa `y_t=T_t×S_t×R_t` sería más adecuada cuando la amplitud crece con el nivel. La pantalla muestra una descomposición diagnóstica; el pronóstico SARIMA no consiste simplemente en extrapolar esas tres curvas. El código usa periodo 7 para conteos diarios y periodo 4 para datos semanales, es decir, una repetición cada cuatro observaciones semanales; no representa un ciclo anual de 52 semanas. Esa elección es un parámetro fijo del software que debe validarse o cambiarse si se modela una estacionalidad anual.

La simulación sintética de SIDDESA incorpora tendencia suave y una oscilación sinusoidal semanal. Sirve para recorrer carga, agregación, diagnóstico, comparación y horizonte. Al ser creada con una fórmula y semilla, no aporta evidencia de estacionalidad ni exactitud de una planta real.

### 20.3 Estacionariedad y prueba ADF

Una serie es débilmente estacionaria si media, varianza y covarianza dependen de la separación temporal, pero no del instante absoluto. Muchas teorías ARMA suponen estacionariedad porque relaciones estables permiten estimar parámetros y extrapolar. Una tendencia o raíz unitaria puede hacer que la media cambie con el tiempo.

La prueba Augmented Dickey–Fuller (ADF) contrasta una hipótesis nula de raíz unitaria contra una alternativa estacionaria bajo la especificación de la prueba. En lectura usual, p pequeña (por ejemplo <0,05) permite rechazar la hipótesis nula; p grande significa que no hay evidencia suficiente para rechazarla. No prueba de forma absoluta que la serie sea estacionaria y el resultado depende de tamaño muestral, tendencia/intercepto y rezagos. En la ejecución guardada, p=0,4876: no se rechaza la hipótesis de raíz unitaria; la interfaz lo presenta como “no estacionaria”.

### 20.4 Qué significa ARIMA/SARIMA

ARIMA `(p,d,q)` combina:

- **AR(p):** el valor depende linealmente de sus `p` valores pasados;
- **I(d):** se diferencia `d` veces para quitar una tendencia estocástica; una diferencia es `Δy_t=y_t−y_{t−1}`;
- **MA(q):** incorpora errores de pronósticos pasados hasta `q` rezagos.

SARIMA añade términos estacionales `(P,D,Q,s)` con rezagos de `s`, donde SIDDESA usa `s=7` para datos diarios y `s=4` para datos semanales agregados. En la serie semanal esto representa una repetición cada cuatro observaciones semanales, no un ciclo anual de 52 semanas. Una especificación puede escribirse `(p,d,q)×(P,D,Q,s)`. SIDDESA fija `(1,1,1)` y cuando hay suficientes ciclos agrega `(1,0,1,s)`. `SARIMAX` estima los parámetros estadísticos y puede producir intervalos desde su distribución de pronóstico.

El orden fijo hace la demo simple y comparable; no implica que esos órdenes sean óptimos para cualquier CSV. Un análisis formal más completo inspeccionaría ACF/PACF, residuos (autocorrelación, media, varianza), cambios estructurales y validación por orígenes móviles, además de comparar órdenes. Una serie de solo 120 puntos limita la precisión de estimaciones y la cantidad de ciclos completos.

### 20.5 Qué aprende una LSTM

Una red recurrente actualiza un estado al recorrer la secuencia. Una LSTM añade puertas que controlan memoria para retener o descartar señales:

```text
f_t = σ(W_f [h_{t−1},x_t] + b_f)   puerta de olvido
i_t = σ(W_i [h_{t−1},x_t] + b_i)   puerta de entrada
g_t = tanh(W_g [h_{t−1},x_t] + b_g) candidato
c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t    estado de celda
o_t = σ(W_o [h_{t−1},x_t] + b_o)   puerta de salida
h_t = o_t ⊙ tanh(c_t)              estado oculto
```

`σ` produce compuertas entre 0 y 1; `⊙` es multiplicación elemento a elemento. La ruta de memoria `c_t` facilita conservar información a través de pasos, mitigando el desvanecimiento del gradiente que afecta a RNN simples. No significa que la LSTM comprenda causas ni conozca ciclos no observados.

En este proyecto la entrada es un solo conteo (`input_size=1`), el estado tiene 32 unidades y se entrena con ventanas deslizantes: una ventana pasada predice el siguiente valor escalado Min–Max. Para el horizonte, la salida estimada se vuelve entrada del paso posterior. Este pronóstico recursivo acumula error y puede suavizarse o desviarse en horizontes largos. Ciento cincuenta épocas y una arquitectura fija son decisiones de implementación, no una garantía de que la red supere un modelo estadístico.

### 20.6 Validación y métricas de pronóstico

El método ingenuo repite el último valor: es una referencia que todo modelo más complejo debería superar con margen. El holdout temporal compara todas las técnicas en los mismos periodos finales; gana RMSE menor. En uso real es habitual hacer *rolling-origin evaluation*: ajustar con historia hasta `t`, pronosticar el siguiente bloque, avanzar el origen y repetir. Eso estima mejor variabilidad temporal que un único corte, aunque requiere más cómputo.

`MAE` expresa error absoluto medio y tolera mejor pocos errores extremos; `RMSE` crece más con errores grandes; `MAPE=100×mean(|(y−ŷ)/y|)` es porcentual, pero indefinido si `y=0`, razón por la que SIDDESA omite esos periodos. Si quedan pocos valores no nulos, MAPE puede representar una fracción sesgada del test. Para conteos con muchos ceros convendría añadir MAE/RMSE, MASE o métricas de devianza según el modelo de conteo.

Una banda etiquetada nominalmente 95 % no garantiza cubrir 95 % de resultados futuros. En SARIMA puede derivarse de supuestos del modelo; en las otras rutas se aproxima con dispersión de diferencias/residuales. La cobertura real se comprueba sobre datos históricos reservados. El umbral automático `media + 2·desviación estándar` es una regla descriptiva que presupone que tal referencia es útil; no equivale a un límite de control estadístico formal con diseño de proceso, ni incorpora costo de falsas alarmas.

## 21. Fundamento de M5: TF-IDF, grafo, PageRank y ROUGE

### 21.1 De documento a matriz término-documento

TextRank primero separa el texto en oraciones y convierte cada oración en un vector. TF-IDF combina frecuencia local y rareza documental. En forma intuitiva, `TF` aumenta cuando un término aparece en la oración y `IDF` aumenta cuando aparece en pocas oraciones: `idf(t)≈log(N/df(t))`, con suavizado de implementación. Las palabras vacías frecuentes se eliminan y la normalización L2 hace que el producto punto corresponda a similitud coseno.

Para dos vectores `u` y `v`, `cos(u,v)=u·v/(||u|| ||v||)`. Un valor alto indica vocabulario compartido; no necesariamente que las oraciones afirmen la misma cosa. “El sistema detectó el defecto” y “el sistema no detectó el defecto” comparten términos y pueden quedar cerca pese a que una negación invierte el sentido. TF-IDF de bolsa de palabras no modela orden gramatical, negación, causalidad o contexto técnico.

### 21.2 PageRank sobre un grafo de oraciones

Cada oración elegible es un nodo; la similitud coseno entre pares se vuelve peso de arista. Oraciones conectadas a muchas oraciones importantes obtienen importancia alta de forma recursiva. PageRank puede expresarse:

```text
PR(i) = (1−d)/N + d × Σ_{j→i} PR(j) / out_strength(j)
```

`d` es el factor de amortiguación; cada nodo recibe una base uniforme y parte de la importancia de sus vecinos. TextRank adapta esa idea de centralidad a texto. SIDDESA selecciona las `N` oraciones con mayor ranking y las vuelve a ordenar según su posición original, preservando legibilidad cronológica.

Esto tiende a elegir oraciones representativas/repetidas temáticamente. Puede omitir una conclusión única o un detalle minoritario crucial, porque centralidad favorece conectividad. Pedir pocas frases aumenta compresión y también riesgo de pérdida. El resumen es extractivo: cada frase elegida existía en el documento; aun así, recortar frases puede quitar contexto y la selección no certifica que todas las cifras, condiciones y salvedades queden cubiertas.

Las palabras clave suman importancia TF-IDF, lo cual mide presencia distintiva, no necesariamente conceptos principales desde el punto de vista experto. La segmentación con regex también puede fallar con abreviaturas, decimales, títulos, siglas o texto OCR ruidoso.

### 21.3 mT5 y resumen abstractivo

T5 formula tareas de texto como transformación de una secuencia de entrada en otra secuencia de salida; mT5 extiende el enfoque a varios idiomas. Un Transformer usa auto-atención: cada token calcula cuánto atender a los demás tokens y combina representaciones contextuales. A diferencia del método extractivo, el generador puede redactar una paráfrasis nueva, lo que permite mayor compresión pero introduce riesgo de omisión o afirmación no respaldada.

El camino opcional trunca a 512 tokens, por lo que contenido posterior al límite no influye. La generación tiene límite de longitud, cuatro haces de búsqueda y bloqueo de repetición de bigramas. Esos controles afectan forma y diversidad, no validan hechos. Un resumen abstractivo de un informe técnico requiere cotejo de números, unidades, negaciones, fechas, recomendaciones y nivel de certeza con el original.

### 21.4 Qué miden ROUGE-1, ROUGE-2 y ROUGE-L

ROUGE compara un resumen candidato con una referencia. ROUGE-1 opera sobre unigramas; ROUGE-2 sobre pares de tokens consecutivos; ROUGE-L usa la subsecuencia común más larga. SIDDESA reporta F1, media armónica de precisión y recall de coincidencias. Por ejemplo, una paráfrasis correcta puede recibir puntuación menor por usar sinónimos; un resumen que repite palabras clave puede puntuar alto y aun omitir una advertencia. ROUGE es una medida de solapamiento reproducible, no una evaluación completa de factualidad, utilidad, coherencia o cobertura semántica.

## 22. Umbrales, recomendaciones y supervisión humana

Hay umbrales con roles distintos. El 0,70 de M1 es un corte sobre el mayor softmax; 35/65 en M3 convierten un score en categoría; 0,50 y 0,40 del conocimiento combinan semejanza central y cobertura; el límite de M4 compara pronóstico con conteos esperados. No se pueden intercambiar ni interpretar como nivel de confianza equivalente.

El conocimiento de clases de M2 es una memoria de ejemplos/prototipos y metadatos de mantenimiento. La similitud coseno compara orientación de vectores normalizados: `cos(u,v)=u·v/(||u||||v||)`. El centroide resume una clase y el percentil 10 de similitudes define un radio típico tolerante. El sistema exige tanto similitud centroide suficiente como cobertura suficiente para evitar recomendar por un único ejemplo parecido. Esto es una regla de aceptación, no un clasificador probabilístico entrenado.

La supervisión humana se justifica porque una aplicación de inspección mezcla incertidumbre de captura, límites del dataset y costos asimétricos de error. El operador puede revisar imagen original, predicción, mapa, severidad, sugerencia y caso histórico. Para una presentación rigurosa, describirlo como **apoyo a decisión**. Para automatizar rechazo de piezas se requeriría proceso de validación independiente, criterios aprobados, control de versiones, monitoreo de deriva, trazabilidad y pruebas en condiciones de producción.

## 23. Guion oral con teoría integrada a la navegación

Este guion conecta la demostración con el fundamento. Las frases se pueden adaptar, pero conviene mantener el orden: primero explicar qué pregunta responde la pantalla; luego mostrar un resultado; después interpretar su evidencia y su limitación.

### Inicio y origen de los datos

**En Inicio:** “Esta es una aplicación local con cinco tareas distintas. Voy a mostrar qué datos recibe cada módulo y qué tipo de evidencia produce. En el estado actual el dashboard no inventa un modelo de acero: muestra que no hay dataset ni modelo específico cargado.” Señala el dispositivo y la diferencia entre pesos preentrenados generales y clasificador ajustado.

**En Dataset:** “Una imagen digital es una matriz de intensidades. Aquí se normaliza tamaño y canal para usar la misma entrada. Las carpetas funcionan como etiquetas supervisadas; los XML aportan regiones rectangulares para el cálculo de área. Cargar datos organiza e indexa: no significa que ya se haya entrenado una red.” Muestra etiquetas, formatos y conteos para explicar el control de calidad de entrada.

### M2 antes de M1: estructura antes de nombres

“Para representar imágenes uso la base convolucional MobileNetV2 como extractor. Su vector de 1.280 números resume rasgos visuales; PCA estandariza/comprime y K-Means minimiza distancias cuadráticas a centroides. En esta gráfica t-SNE intenta preservar vecindades para visualizar, pero las etiquetas se calculan antes en PCA.” Muestra la métrica de silueta y una imagen por grupo. “El algoritmo devuelve agrupaciones geométricas; inspección de dominio decide si esos grupos corresponden a defectos reconocibles.”

Al nombrar grupos: “El paso humano vincula el patrón visual con un nombre y una acción de mantenimiento. Se guarda esa asociación para usarla después como etiqueta y como recomendación. Así se ve el límite entre descubrimiento estadístico y juicio de ingeniería.”

### M1: de etiqueta a puntuación

“La clasificación usa ejemplos etiquetados. La red convierte la imagen en logits, softmax produce puntuaciones relativas y se escoge el mayor. La pérdida de entropía cruzada penaliza asignar poca puntuación a la etiqueta real; validación permite seleccionar el mejor estado sin consultar el test.” Recorre métricas y matriz de confusión; aclara que precisión y recall responden a costos de error distintos.

Al subir una imagen: “El 70 % es una regla para pedir revisión si la puntuación máxima queda por debajo del corte. No hay clase desconocida ni calibración; por eso es una alerta de flujo, no una garantía probabilística.” Para Grad-CAM: “La zona brillante es evidencia aproximada de activación asociada a la clase. No es una caja automática ni segmentación exacta.”

### M3: calcular severidad con transparencia

“La imagen se describe con estadísticas de textura: GLCM mira pares de grises, LBP compara vecinos, las estadísticas resumen intensidades y una máscara estima área. Estas 19 variables son la entrada tabular. El valor objetivo se construye con pesos explícitos de área, contraste y criticidad; la regresión aprende a aproximar ese cálculo.” Muestra la fórmula y calcula el ejemplo de 36. “La métrica del regresor mide semejanza a esta referencia matemática; no a una inspección metalúrgica independiente.”

### M4: evaluar temporalmente sin fuga

“Los eventos se convierten en conteos uniformes y los periodos ausentes quedan en cero, suponiendo registro completo. ADF contrasta raíz unitaria; p=0,4876 no permite rechazarla. Luego se retiene el tramo final para respetar el tiempo y se comparan un baseline ingenuo, SARIMA y LSTM. El menor RMSE eligió SARIMA en esta muestra.” Señala la etiqueta sintética. “Eso valida el flujo técnico de la demo; no pronostica una planta. En datos reales revisaríamos residuos, varios orígenes temporales y cobertura de los intervalos.”

### M5: comprimir sin confundir importancia con verdad

“TF-IDF representa las palabras por frecuencia y rareza; el coseno conecta oraciones parecidas; PageRank puntúa las que ocupan una posición central dentro de ese grafo. El resumen extractivo conserva frases originales y las vuelve al orden del informe.” Muestra compresión y referencia si existe. “ROUGE compara coincidencia léxica, no verifica hechos. Para mT5 la salida sería nueva redacción y requiere cotejo porque un generador puede omitir o alterar detalles.”

### Cierre integrador

“El circuito es: normalizar e indexar imágenes; representar rasgos; agrupar o clasificar; estimar un índice explicable; registrar eventos; pronosticar conteos; resumir documentación; y persistir historial/conocimiento. Cada salida tiene distinto nivel de evidencia. La demo muestra funcionamiento técnico local y las métricas disponibles; la aprobación industrial requeriría dataset y objetivos representativos, validación independiente y criterios acordados con especialistas.”

## 24. Preguntas técnicas probables y respuestas defendibles

**¿Por qué MobileNetV2?** Porque separa convolución espacial y mezcla de canales para reducir operaciones y parámetros, manteniendo una representación convolucional reutilizable. SIDDESA parte de sus pesos ImageNet, congela la mayor parte y adapta la cabeza/últimos bloques. La elección favorece ejecución local, aunque debe validarse en acero y comparar alternativas con datos representativos.

**¿Por qué usar PCA antes de K-Means?** K-Means usa distancia euclidiana y puede sufrir con alta dimensión y ruido. PCA concentra variación en menos ejes y reduce costo. El compromiso es lineal: puede descartar dimensiones de baja varianza que sí separen un defecto minoritario.

**¿Cómo se decide K?** Se exploran inercia y silueta. La inercia siempre baja al crecer K; se busca un codo y se observa silueta, además de revisar composición y representantes. Ningún número de estas métricas confirma por sí solo la taxonomía física.

**¿Por qué no entrenar M3 directamente como clasificación?** El resultado requerido es continuo 0–100 y después se categoriza con umbrales; la regresión conserva orden y magnitud. Sin embargo, el objetivo actual es formulaico, así que no se debe presentar como severidad validada.

**¿Por qué comparar una LSTM con SARIMA?** SARIMA modela dependencias lineales/estacionales con supuestos estadísticos e intervalos; LSTM es una red recurrente no lineal capaz de aprender dependencias de ventanas. El baseline ingenuo establece una referencia. La serie y el holdout son pequeños, por lo que no se espera que “profundidad” garantice ganar.

**¿Por qué la prueba ADF no basta para decidir el modelo?** Solo contrasta una forma de raíz unitaria bajo una especificación; no detecta todos los cambios estructurales ni valida residuos, estacionalidad ni error futuro. Se usa como diagnóstico contextual.

**¿TextRank entiende semántica?** No como un modelo contextual moderno. Usa vocabulario TF-IDF, similitud de coseno y centralidad de grafo. Puede asociar frases que comparten términos aun si difieren en negación. Es reproducible y extractivo, pero la selección debe revisarse.

**¿Un 95 % en la banda significa cobertura garantizada?** No. Es un intervalo nominal basado en supuestos/modelo o una aproximación por dispersión. La cobertura empírica se mide con pronósticos históricos fuera de muestra.

**¿Cuál sería el siguiente paso para validar en industria?** Definir objetivo de negocio y costos de error; reunir datos con etiquetas/mediciones independientes y metadatos de captura; separar evaluación por lote, fecha o línea para evitar imágenes casi duplicadas entre particiones; comparar baselines; medir métricas por clase y severidad; evaluar calibración y casos nuevos; validar externamente; documentar umbrales y monitorear deriva.

## 25. Vocabulario técnico breve para la exposición

- **Tensor:** arreglo multidimensional que PyTorch procesa; un lote de imágenes puede tener forma `[B,3,200,200]`.
- **Canal:** plano de intensidad/color de una imagen; MobileNet espera tres.
- **Logit:** puntuación sin normalizar emitida por la última capa de clasificación.
- **Embedding:** vector latente que resume patrones aprendidos; aquí 1.280 componentes antes de PCA.
- **Hiperparámetro:** decisión fijada antes del ajuste, como K, profundidad de árbol o tasa de aprendizaje.
- **Parámetro:** valor aprendido durante el entrenamiento, como un peso de convolución o coeficiente SARIMA.
- **Sobreajuste:** buena adaptación al entrenamiento que no se mantiene en datos nuevos.
- **Fuga de información:** uso accidental durante ajuste de datos que deberían ser desconocidos en evaluación; produce métricas optimistas.
- **Baseline:** método sencillo que establece el mínimo razonable de comparación; en M4 se repite el último conteo.
- **Holdout:** subconjunto retenido que no se usa para ajustar parámetros.
- **Deriva de datos:** cambio en distribución de imágenes, etiquetas o proceso con el tiempo, que puede reducir el rendimiento.
- **Calibración:** concordancia entre puntuaciones probabilísticas y frecuencias observadas; no está evaluada por el umbral de 0,70 de M1.
- **Intervalo de pronóstico:** rango asociado a incertidumbre del valor futuro bajo un modelo; distinto de un único valor puntual.
- **Extractivo/abstractivo:** extractivo selecciona fragmentos existentes; abstractivo genera redacción nueva.

---

### Regla final para defender el proyecto

Cuando se muestre una métrica, nombrar siempre **qué datos la producen, sobre qué partición se calculó, cuál es su objetivo de referencia y qué decisión permite tomar**. Para SIDDESA en el estado actual: M4 y M5 demuestran una ruta ejecutable; la descarga de MobileNet demuestra disponibilidad de la base visual; sin dataset de acero, M1/M2/M3 no tienen evidencia específica del dominio; y el índice de M3 está definido por reglas internas. Esa precisión no debilita la presentación: deja claro qué está implementado, qué fue demostrado y qué experimento falta para sostener una afirmación industrial.
