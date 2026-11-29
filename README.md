# AppleVision Chile
Sistema inteligente de clasificación y conteo de manzanas para plantas de embalaje frutícola.
Proyecto MLY1101 — Machine Learning | DUOC UC

El proyecto tiene tres partes:
- **Modelo de visión:** detector YOLO de 2 clases (manzana sana y dañada) que cuenta y clasifica manzanas en foto, video o cámara.
- **App de escritorio** para la estación de la línea (`iniciar.bat`).
- **Plataforma web con roles** que implementa el [modelo de negocio](MODELO_NEGOCIO.md): el packing analiza cada lote, el jefe de planta lo certifica, y el productor y la exportadora ven el resultado (`iniciar_web.bat`).

## Inicio rápido
Con el entorno ya instalado (ver [Instalación](#instalación)):

| Quiero… | Cómo |
|---|---|
| Usar la app de escritorio | Doble clic en `iniciar.bat` |
| Ejecutar, reentrenar o instalar el modelo | Doble clic en `modelo.bat` (menú; si falta `models/best.pt`, usa la opción 5 o la 3) |
| Abrir la plataforma web | Doble clic en `iniciar_web.bat` y entrar a http://127.0.0.1:5000 |
| Contar las manzanas de una foto | `python -m src.vision.detector --modelo models/best.pt --foto ruta/foto.jpg` |
| Medir el conteo del modelo | `python -m src.vision.validar_fotos --split test` |
| Ver la mejora del modelo nuevo | `python -m src.vision.comparar_modelos` (imágenes lado a lado en `reports/`) |
| Acelerar el modelo en CPU (ONNX, 2,45x) | `python scripts/exportar_modelo.py --formato onnx --comparar` (después de instalar o cambiar `models/best.pt`) |
| Revisar las etiquetas del dataset | `python scripts/auditar_etiquetas.py --hoja reports/auditoria` (propone correcciones para revisar a mano) |
| Correr las pruebas | `python -m pytest tests -q` (96 pruebas) |

Los comandos `python -m …` suponen el entorno activado (`.venv\Scripts\activate`). Sin activarlo, usa `.venv\Scripts\python.exe` en lugar de `python`.

## Novedades (noviembre 2026)
- **Ajuste del etiquetado y del conteo (en curso):** el modelo contaba pantuflas como manzanas, inventaba manzanas en el centro de los montones y contaba las que salen cortadas en el borde de la foto. Ver [Ajuste del modelo: qué encontramos y qué cambiamos](#ajuste-del-modelo-qué-encontramos-y-qué-cambiamos).
- **Modelo de 2 clases** (`apple` / `damaged_apple`): detecta las manzanas dañadas con F1 0,88, contra 0,34 de la regla de color, y además cuenta mejor (error medio en test: 0,583 contra 0,694). Ya es `models/best.pt`; el anterior quedó en `models/best_1clase.pt`. Ver [Resultados](#resultados).
- **`regla_pudricion`** en `config.yaml`: en modo `auto`, la regla de color para pudrición se apaga cuando el modelo detecta el daño, porque confunde sombras con pudrición.
- **Scripts nuevos:** `scripts/preparar_dataset_2clases.py`, `scripts/entrenar_2clases.py`, `python -m src.vision.validar_danio` y `python -m src.vision.comparar_modelos`, que arma comparaciones lado a lado como las de [Resultados](#resultados).
- **Modelo de negocio** en [MODELO_NEGOCIO.md](MODELO_NEGOCIO.md): servicio por suscripción para packings, productores y exportadoras.
- **Plataforma web con 5 roles** en `src/web/`: recepción de lotes, análisis en segundo plano con el mismo detector, validación con conteo manual, certificados verificables, planes y cuotas. Ver [Plataforma web con roles](#plataforma-web-con-roles).
- **Detector:** `procesar()` acepta `al_frame` (avance por frame) y guarda en WebM cuando `--guardar` termina en `.webm`, para ver el video en el navegador. El conteo no cambia y la app de escritorio funciona igual.
- **`validar_fotos`:** omite las fotos sin etiqueta en vez de fallar (ver [Datos](#datos)).
- **Video de prueba:** `python -m src.web.demo` arma `reports/cinta_demo.mp4` con los frames de cinta del dataset.
- **Pagos con Webpay Plus:** el productor paga el plan Pro desde "Mi plan" (neto + IVA 19 %), y el plan se activa por 30 días. Ver [Pagos con Webpay](#pagos-con-webpay).
- **Respaldo en S3:** al terminar un análisis, el resultado se sube a S3 si hay bucket configurado; si no, queda solo en local. Ver [Respaldo en S3](#respaldo-en-s3).
- **Diseño corporativo:** paleta azul marino en modo claro y oscuro, y portada con menos texto.
- **Recepción por bandeja, auditoría y velocidad:** dos fotos por bandeja (cara A y cara B, con el daño de la peor cara), chequeo de foto borrosa u oscura, respaldo de auditoría en cada análisis, CSV por lote y modelo cargado una sola vez con ONNX (2,45x más rápido, mismo conteo). Ver [Recepción por bandeja, auditoría y velocidad](#recepción-por-bandeja-auditoría-y-velocidad).
- **Pruebas:** 96 en total. Ver [Pruebas](#pruebas).

## Ajuste del modelo: qué encontramos y qué cambiamos
*Trabajo de fines de noviembre de 2026. Las reglas de conteo ya están activas con el modelo actual. Los modelos reentrenados v2 y v3 **no se instalaron** (ver resultados).*

### Los problemas que se veían
1. **Contaba cosas que no son manzanas.** Una foto de pantuflas salía con manzanas "que no pasan".
2. **En los montones inventaba manzanas.** Con pocas manzanas contaba bien, pero en el centro de un montón dibujaba cajas que no correspondían a ninguna manzana.
3. **Contaba las manzanas cortadas por el borde de la foto.** Si una manzana salía a medias en la orilla, igual sumaba.

### Por qué pasaba
- **Nunca vio una foto sin manzanas.** Todas las fotos de entrenamiento tenían manzanas, así que el modelo no aprendió qué *no* es una manzana. Lo comprobamos con 23 fotos sin manzanas (pantuflas, zapatillas, tomates, naranjas, pimentones, una bola de bowling): el modelo actual vio "manzanas" en 15 de ellas, 179 en total.
- **Faltaban etiquetas en los montones.** En las fotos del dataset 2 (montones, canastos, bandejas), muchas manzanas no tenían su caja dibujada. El modelo aprendió que "una manzana en medio de un montón es fondo", y se confundía justo ahí.
- **Algunas cajas estaban corridas.** En 2 fotos las cajas no calzaban con las manzanas. Eso le enseña a dibujar cajas *entre* dos manzanas, que son las manzanas "fantasma" del centro.
- **Una misma manzana podía contarse dos veces.** El detector podía marcarla a la vez como sana y como dañada, y el conteo sumaba ambas.
- **En fotos no había filtro de borde.** Solo existía en video.

### Qué cambiamos en el etiquetado
- **Se agregaron 150 etiquetas faltantes.** El script `scripts/auditar_etiquetas.py` compara lo que ve el modelo con las etiquetas y propone las manzanas que nadie etiquetó: solo las que el modelo ve con mucha seguridad (60 % o más). Revisamos cada propuesta a mano y descartamos 13 que estaban mal (un queque, un pie de manzana, un perro, peras, un dedo, una cara, una papa). Esos rechazos quedan anotados en `rechazadas_revision.csv`.
- **Se sacaron 2 fotos con cajas corridas** (`excluidas.csv`).
- **Regla nueva: se etiqueta toda manzana visible, aunque esté cortada por el borde.** Antes eso era inconsistente: algunas cortadas tenían caja y otras no. Ahora el modelo las detecta todas, y es el *conteo* el que decide no sumarlas (ver más abajo). Así la decisión queda en una regla clara y ajustable, en vez de que el modelo tenga que adivinarla.
- **Test no se tocó.** Es la vara para comparar el modelo nuevo con el anterior; si lo corrigiéramos con el mismo método, la comparación no sería justa.

Todas las correcciones viven en `data/01_raw/correcciones_etiquetas/` como archivos CSV. Las etiquetas originales no se modifican: `scripts/preparar_dataset_2clases.py` aplica las correcciones al armar el dataset de entrenamiento.

### Qué cambiamos en los datos
- **151 fotos sin manzanas ("negativos")** en `data/01_raw/negativos/`: 128 de COCO128 (personas, calles, animales, objetos) y 23 de Pexels, elegidas porque confunden al modelo (pantuflas, zapatillas, tomates, naranjas, mandarinas, pimentones, una bola de bowling). Van con etiqueta vacía, que le dice al modelo "aquí no hay ninguna manzana". Quedan 115 en train y 28 en valid, y 8 se apartaron en test **solo para medir**: el modelo nunca las ve al entrenar. Las fuentes y licencias están en `data/01_raw/negativos/FUENTES.csv`.
- **Se quitaron las fotos repetidas entre particiones.** 19 fotos de train eran casi idénticas a fotos de valid o test (la misma foto de stock con otro recorte). Con eso, valid y test medían en parte *memoria* y no *aprendizaje* (riesgo de sobreajuste). Ahora el preparador las detecta con una huella de imagen (dHash) y las saca de train.

### Qué cambiamos en el conteo (fotos)
Las reglas están en `motivos_descarte()` de `src/vision/detector.py`:

| Regla | Qué hace | Por qué |
|---|---|---|
| **Una fruta, una caja** | Si dos cajas se pisan, queda una sola, sin importar si es "sana" o "dañada" (NMS sin clase) | Antes la misma manzana podía sumar dos veces |
| **Duplicadas** | Una caja tapada en 70 % o más por cajas más seguras no se cuenta | Son las cajas "fantasma" entre dos manzanas de un montón |
| **Cortadas por el borde** | Si la manzana toca el borde de la foto y se ve menos del 80 %, no se cuenta y se dibuja en **gris** | Para no sumar medias manzanas. Se dibuja para que se entienda por qué no sumó |
| **Primer plano** | Si una manzana ocupa media foto o más, se cuenta aunque toque los bordes | Para que una foto de cerca de una sola manzana no dé 0 |

Con pocas manzanas separadas, el conteo no cambia. En video se aplican las dos primeras reglas, pero no la del borde: en la cinta las manzanas entran cortadas y se cuentan recién al cruzar la línea, ya completas.

El 70 % de "duplicadas" se eligió con valid usando `scripts/calibrar_conteo.py`; entre 60 % y 90 % el resultado casi no cambia. La confianza mínima se vuelve a calibrar con el mismo script cuando termina el reentrenamiento.

### Cómo se evaluó
- **Test** (36 fotos etiquetadas + 8 sin manzanas): se usó una sola vez, al final, para decidir si instalar el modelo nuevo.
- **Las 8 fotos sin manzanas apartadas:** pantuflas, zapatillas, tomates, naranjas y pimentones que el modelo nunca vio. Un buen modelo no debería ver ninguna "manzana" en ellas.
- **Las 58 fotos reales de Pexels:** nunca se usaron para entrenar. Si un modelo mejora en valid pero no aquí, está sobreajustado. Así se detectó el problema de v2.
- **Las curvas de entrenamiento:** si el error de train sigue bajando y el de valid empieza a subir, es sobreajuste. El entrenamiento se detiene solo si valid deja de mejorar por 15 épocas.

**Resultados del modelo reentrenado (v2, `runs/detect/apple_2clases_v2`):**

| En valid (umbral 0,25) | Modelo actual | v2 |
|---|---|---|
| Error medio de conteo por foto (todas) | 0,668 | **0,567** |
| Fotos sin manzanas donde inventa manzanas | 11 de 29 | **0 de 29** |
| Error en las fotos con manzanas | **0,569** | 0,654 |

En valid, v2 arregla por completo el problema de las pantuflas. Pero **en las fotos reales que nunca vio pierde casi todas las manzanas**: `prueba_07_manzanas_apiladas` pasa de 17 a 0 detecciones, un cajón de manzanas amarillas de 26 a 0 y un canasto de 7 a 0. Aprendió a decir "no hay manzanas" demasiado seguido.

La causa más probable son los negativos: el 18 % de train eran fotos sin manzanas (Ultralytics recomienda hasta un 10 %), y varias eran montones de naranjas y mandarinas, que se parecen mucho a un montón de manzanas amarillas o rojizas. Corregir un error así creó el error contrario. **Por eso v2 no se instaló, y `models/best.pt` sigue siendo el modelo anterior**, con las reglas nuevas de conteo, que sí están activas.

**Resultados de v3** (`runs/detect/apple_2clases_v3`: negativos hasta el 10 %, sin montones de cítricos ni damascos). Se decidió con criterios fijados **antes** de ver los números, al umbral de la app (confianza 0,35) y en test, evaluado una sola vez: instalar solo si (1) no inventa ninguna manzana en las 8 fotos sin manzanas de test y (2) encuentra más manzanas etiquetadas que el modelo actual.

| En test | Modelo actual | v3 |
|---|---|---|
| Fotos sin manzanas (8) con manzanas inventadas | 7 (57 manzanas) | 5 (50 manzanas) |
| Fotos sin manzanas de valid (28) con manzanas inventadas | 10 (34) | 3 (3) |
| Manzanas etiquetadas encontradas (recall, 36 fotos) | **93,5 %** (157/168) | 91,7 % (154/168) |

**v3 no cumple ninguno de los dos criterios y no se instaló.**
- **Lo que mejoró respecto de v2:** volvió a ver las manzanas de canastos y montones (por ejemplo, `prueba_07` vuelve a 18).
- **Lo que mejoró respecto del modelo actual:** en valid inventa muchas menos manzanas, y deja de confundir la pantufla rosada y las zapatillas.
- **Lo que no resolvió:** sigue confundiendo tomates (5), un montón de naranjas (14) y pimentones (29), casi igual que el modelo actual. Al sacar los montones de fruta parecida, no aprendió a distinguirlos.

**Conclusión:** con estos datos hay un tira y afloja. Con muchos negativos parecidos el modelo deja de ver manzanas (v2); con pocos, sigue confundiendo fruta roja o naranja (v3). Salir de ahí requiere **más fotos con manzanas reales del caso de uso**, sobre todo montones y bandejas con todas las manzanas etiquetadas, junto a esos negativos difíciles. Para un caso de recepción con soporte fijo, también ayuda que en la bandeja solo haya manzanas.

**Se descartó CLIP** (un modelo que verifica "¿esto es una manzana?") como filtro extra. Recorte por recorte, para eliminar el 79 % de las detecciones falsas descartaba también el 2,3 % de las manzanas reales. Por foto completa, anulaba frames reales de la cinta, porque son industriales y borrosos, distintos de las fotos de internet con que se entrenó CLIP.

### ¿Hacen falta más imágenes?
Sí, y esto pesa más que cualquier ajuste:
- **50 a 100 fotos propias del caso real** (la cinta, los bins, la luz de la planta), con todas las manzanas etiquetadas, incluidas las cortadas.
- **Fotos sin manzanas del mismo lugar:** el piso, las cajas vacías, las manos de los operarios y la pantufla que contaba.
- **Más manzanas dañadas:** test tiene solo 10, muy pocas para medir bien el daño.
- **Un video continuo con su conteo manual**, para validar el conteo en cinta (`validar_conteo`).

### Cómo repetir todo
```bash
python scripts/auditar_etiquetas.py --hoja reports/auditoria   # propone correcciones + hojas para revisar a mano
python scripts/preparar_dataset_2clases.py                     # aplica correcciones, negativos y quita duplicados
python scripts/entrenar_2clases.py --nombre apple_2clases_v2   # reentrena (~1 hora en CPU)
python scripts/calibrar_conteo.py --modelo runs/detect/apple_2clases_v2/weights/best.pt   # elige umbrales en valid
python scripts/instalar_modelo.py --nombre apple_2clases_v2    # lo deja como models/best.pt (el anterior queda respaldado)
```
Antes de reentrenar, revisar las hojas que genera `auditar_etiquetas.py`: es una propuesta automática, y un error ahí el modelo lo aprende.

## Recepción por bandeja, auditoría y velocidad

### Muestra por bandeja: cara A y cara B
Una foto desde arriba ve solo la mitad de cada manzana: un golpe o una pudrición en la parte de abajo no aparece. Por eso, en la recepción del lote se puede subir una **bandeja** con dos fotos: la **cara A** (como llega) y la **cara B** (la misma fruta dada vuelta).

- Se suben juntas, desde "Recibir lote" (campo "Cara B") o desde el detalle del lote ("Agregar muestra por bandeja"). Si una de las dos falla, no se guarda ninguna: nunca queda una bandeja a medias.
- **La bandeja cuenta una sola vez en el lote**: son las mismas manzanas fotografiadas dos veces, y sumarlas contaría el doble. Se usa la **regla conservadora de la peor cara** (vista `v_muestras` de `src/web/db.py`):

  | Dato de la bandeja | Cómo se calcula | Por qué |
  |---|---|---|
  | Contadas | Promedio de las dos caras | El conteo no es daño; promediar reduce el error de conteo |
  | No pasa | El **máximo** entre cara A y cara B | Un daño que solo se ve abajo no se diluye a la mitad |
  | Con detalle | El **máximo** entre caras, sin pasarse de lo que queda | Mismo criterio |
  | Buena | El resto | Así las categorías suman el total |

  Ejemplo: cara A con 0 "no pasa" y cara B con 4. Con promedio daba 2; con peor cara da 4. Para la liquidación, un error hacia el lado del daño es preferible a uno que lo esconde.
- El detalle del lote muestra cada bandeja con su cara A, su cara B y el consolidado.
- Los valores de cada bandeja quedan con decimales (13 y 8 manzanas → 10,5 contadas) y se redondean **una sola vez, al sumar el lote**. Redondear cada bandeja por separado inflaba el conteo: 13 y 8 daban 12.

Las vistas `v_muestras` (una fila por muestra: análisis suelto o bandeja) y `v_lotes` alimentan el detalle del lote, el panel de planta, el turno del operador y el panel del administrador, así que en todos lados una bandeja cuenta una vez.

### Chequeo de calidad de la foto
Antes de analizar, `src/vision/calidad.py` revisa que la foto no esté **borrosa o movida** ni **oscura**. Si falla, la rechaza con un mensaje que pide repetirla y no guarda nada.

- **Nitidez:** detalle fino en horizontal y en vertical, y se toma el más débil de los dos. El Laplaciano clásico mezcla ambas direcciones y no detecta una foto movida: con él solo se detectaban 88 de 284. Se mide por zonas y se toma una de las más nítidas, así que un fondo desenfocado a propósito no hace fallar la foto.
- **Brillo:** promedio de gris bajo 45 y, a la vez, sin ninguna zona clara.
- **Calibración** (`python scripts/calibrar_calidad.py`): de 284 fotos reales pasan 283. La que no pasa es una foto de stock chica y blanda. De las mismas fotos desenfocadas, movidas u oscuras a propósito, se detectan el 100 %.
- Un archivo que no se puede abrir como imagen no lo rechaza este chequeo: lo informa el análisis como "archivo dañado", igual que antes.

### Respaldo de auditoría
Cada análisis guarda, además del resultado:

| Campo | Para qué |
|---|---|
| `sha256_entrada` | Huella del archivo original tal como se subió. Si alguien cambia la foto, la huella ya no coincide |
| `modelo_version` | Pesos usados (`best.pt@<12 primeros caracteres del SHA-256>`) y el motor si no es PyTorch, por ejemplo `(onnx)` |
| `conf_usada`, `iou_usado` | Umbrales de confianza y de NMS con que se contó |
| `detecciones_json` | Todas las cajas del modelo: posición, clase, confianza, categoría y, si no se contó, por qué (`cortada`, `duplicada`, `recorte_vacio`) |

Se ven en el detalle de cada análisis, y el JSON se descarga con el botón "Detecciones (JSON)". **El modelo no aprueba solo:** el certificado lo emite el jefe de planta, y queda registrado quién aprobó y cuándo. Hay una prueba que verifica que el operador no puede aprobar.

Las bases de datos creadas con una versión anterior se actualizan solas al iniciar la web (`COLUMNAS_NUEVAS` en `src/web/db.py`), sin perder datos.

### CSV por lote
En el detalle del lote, "Descargar CSV" baja una fila por análisis: bandeja, cara, conteos, versión del modelo, umbrales y huella SHA-256. Después de cada cara B va una fila con el consolidado de la bandeja (peor cara). Lo pueden descargar los planes que incluyen CSV, igual que el CSV de la lista de lotes.

### Velocidad: modelo cargado una vez y ONNX
- **Carga única:** `src/vision/modelos.py` mantiene el modelo en memoria y lo vuelve a cargar solo si cambia el archivo, por ejemplo al instalar otro modelo. Antes cada foto pagaba la preparación del modelo (unos 2 segundos); ahora solo la primera. Medido de punta a punta en la web: primera foto 3,7 s, siguientes 0,16 s. El video usa una instancia propia, porque el tracker guarda estado entre cuadros y no debe mezclarse entre dos videos.
- **ONNX / OpenVINO:** `python scripts/exportar_modelo.py --formato onnx --comparar` exporta el modelo y lo compara con PyTorch. Se elige en `config.yaml` → `formato_inferencia` (`pt`, `onnx` u `openvino`). Si falta el exportado, o es más viejo que `models/best.pt`, se usa el `.pt` y se avisa en la consola.

| Motor (80 fotos, CPU AMD) | ms por foto | Velocidad | Mismas cajas que PyTorch |
|---|---|---|---|
| PyTorch | 27,7 | 1,00x | referencia |
| **ONNX Runtime** (el configurado) | 11,3 | **2,45x** | 80/80 fotos |
| OpenVINO | 16,2 | 1,71x | 80/80 fotos |

El exportado debe ser de **tamaño dinámico**. Con tamaño fijo (416×416), las fotos que no son cuadradas se rellenan distinto que en PyTorch, y el conteo cambió en 24 de 94 fotos reales. Con tamaño dinámico coincide en 94/94. ONNX quedó configurado porque fue el más rápido aquí y funciona igual en procesadores Intel, AMD y ARM (como las instancias Graviton de EC2). OpenVINO puede ganar en procesadores Intel.

Al instalar en otro equipo (por ejemplo EC2): `pip install -r requirements.txt` y después `python scripts/exportar_modelo.py --formato onnx --comparar`. `models/` no va en git.

## Objetivo del primer paso
Construir un modelo de visión (YOLO) que **detecte y cuente manzanas sueltas** que pasan frente a una cámara, como en una cinta transportadora.

En esta etapa **no se califica** (calibre, color, sana/podrida): solo se identifica cada manzana y se cuenta. La calificación queda para la etapa siguiente, sobre recortes de cada manzana detectada.

## Introducción del caso
Chile exporta manzanas bajo estándares SAG/Asoex. En las plantas de embalaje, la clasificación y el conteo manual generan errores y cuellos de botella.

La idea es automatizarlo con cámara y visión por computador. Las manzanas avanzan por una cinta, el modelo detecta cada una, y un contador suma las que cruzan el campo de visión. Después, cada detección se recorta y se califica.

Un primer dataset de huerto (fotos de dron) se descartó porque no coincide con el escenario real: ver [Datos](#datos).

## Modelo de negocio
AppleVision se ofrece como un **servicio de conteo y calidad certificada, lote por lote**: una suscripción (SaaS) con tres tipos de cliente.

| Cliente | Plan | Precio (supuesto, CLP + IVA) |
|---|---|---|
| Planta de embalaje (cliente principal) | Packing | $290.000 al mes por línea, más instalación de $1.500.000 por línea |
| Productor | Básico / Pro | Gratis (10 análisis de foto al mes) / $9.990 al mes |
| Exportadora | Exportadora | $190.000 al mes |

El productor entra gratis porque atrae a los otros dos: ve con evidencia cómo salió cada lote que entregó. El documento completo tiene el lienzo del modelo de negocio, el punto de equilibrio (unas 23 líneas), los riesgos (entre ellos la licencia AGPL-3.0 de YOLO) y los próximos pasos.

## Datos
Se usan dos datasets públicos de Roboflow Universe, en formato **YOLOv8** (una línea por objeto: `clase x y ancho alto`, o polígono). Ambos se unificaron en una sola clase: `apple`.

| | Dataset 1: conveyor_apple_sorting | Dataset 2: apple-sorting |
|---|---|---|
| Link | https://universe.roboflow.com/fruitgradechecking/conveyor_apple_sorting | https://universe.roboflow.com/arfiani-nur-sayidah-9lizr/apple-sorting-2bfhk |
| Tipo de fotos | Frames de un video de manzanas sueltas sobre una cinta industrial | Manzanas apiladas en cajas o montones, con oclusión |
| Imágenes | 61 (43 train / 12 valid / 6 test) | 697 (489 / 178 / 30), versión 2 |
| Anotación | Polígonos | Cajas |
| Clases originales | `apple`, `apple_a` | `apple`, `damaged_apple` |
| Tamaño | 640×300 | 416×416 (con bordes blancos) |
| Licencia | Public Domain | CC BY 4.0 (dar crédito al autor) |

**Limitaciones conocidas**
- Dataset 1: todos los frames salen de un solo video, así que son muy parecidos entre sí. Tiene marca de agua (`clideo.com`) y desenfoque por movimiento.
- Dataset 2: no es de cinta; sirve para que el modelo aprenda cómo se ve una manzana. Varias de sus fotos vienen de bancos de imágenes y tienen marcas de agua (Shutterstock, iStock, Getty).
- Hay muchas más imágenes de montones (697) que de cinta (61). Las métricas de `valid` y `test` reflejan sobre todo montones, no la cinta.

**Fotos sin etiqueta en `images/test`.** El commit `2ed0d44` agregó 58 fotos de Pexels sin etiquetas (8 `prueba_*` y 50 `extra_pexels_*`; créditos en `FUENTES.md` y `FUENTES_ADICIONALES.md`). Sirven para probar el modelo con fotos nuevas, pero no para medirlo:
- `validar_fotos` las omite y avisa cuántas fueron.
- `yolo val split=test` las toma como fotos **sin manzanas**. Las 892 detecciones que el modelo hace en ellas (confianza 0,25) contarían como falsos positivos, frente a solo 168 manzanas etiquetadas en ese split. Conviene moverlas a una carpeta aparte (por ejemplo `images/externas/`) antes de evaluar con YOLO.

**Dataset descartado:** *Apple Detection on split images* (fotos de dron sobre huertos, cortadas en cuadrículas y con casi todo augmentado). Fue eliminado del proyecto.

## Preparación realizada
- Se descargaron ambos datasets con la API de Roboflow.
- Se fusionaron en `images/`. Las imágenes del dataset 2 llevan el prefijo `as_`.
- Se unificaron las clases: `apple_a` y `damaged_apple` pasan a `apple`.
- El dataset 2 original, con sus 2 clases, se conserva en `data/01_raw/apple_sorting_original/`.
- Para el modelo de 2 clases, `scripts/preparar_dataset_2clases.py` recupera `damaged_apple` desde ese original, sin tocar `images/`. Las cajas son idénticas; solo cambia la clase.
- **Ajuste de noviembre 2026:** el mismo preparador aplica las correcciones de etiquetas (`data/01_raw/correcciones_etiquetas/`), suma fotos sin manzanas (`data/01_raw/negativos/`, hasta un 10 %) y saca de train las fotos casi iguales a valid/test. Ver [Ajuste del modelo](#ajuste-del-modelo-qué-encontramos-y-qué-cambiamos).

Resultado en `images/`: 758 imágenes etiquetadas (train 532 / valid 190 / test 36) y 2.978 manzanas: 2.270 sanas y 708 dañadas (train 2.065 / valid 745 / test 168).

## Estructura del proyecto
```
images/                       dataset actual (YOLO, 1 clase; el de 2 clases se arma con un script)
  train|valid|test/images     imágenes (test incluye además 58 fotos de Pexels sin etiqueta)
  train|valid|test/labels     etiquetas
  data.yaml                   configuración del dataset
data/
  01_raw/                     datasets originales
    apple_sorting_original/   dataset 2 con sus 2 clases
    correcciones_etiquetas/   etiquetas agregadas, fotos excluidas y rechazos de la revisión a mano (CSV)
    negativos/                fotos SIN manzanas (COCO128 y Pexels) con FUENTES.csv
  02_processed/               salida del pipeline (metricas.csv) y dataset_2clases/ (generado; no va a git)
  03_features/                features para ML
src/
  app.py                      app de escritorio (elegir cámara, video o foto)
  vision/                     detector, panel en vivo, calibrador, clasificador, validadores, comparar_modelos,
                              modelos (carga única y ONNX/OpenVINO), calidad (foto borrosa u oscura)
  ml/                         features, train, evaluate, optimize
  utils/                      config, s3_helper (respaldo en S3 con fallback local)
  web/                        plataforma web con roles (Flask + SQLite)
    templates/  static/       páginas HTML, estilos y JavaScript
tests/                        pruebas (unittest)
docs/img/                     imágenes del README (comparación de modelos)
notebooks/                    01_eda, 02_models, 03_optimization
scripts/                      descargar, comprimir y preparar el dataset; auditar etiquetas; entrenar;
                              calibrar el conteo y la calidad de foto; exportar a ONNX/OpenVINO
models/                       pesos entrenados: best.pt (2 clases), best_1clase.pt (anterior) y sus
                              exportados best.onnx / best_openvino_model/; no van a git
config/bytetrack_apple.yaml   ajustes del tracker
reports/                      informes, gráficos y videos de prueba (no va a git)
web_data/                     base de datos y archivos de la web (se crea al iniciarla; no va a git)
config.yaml                   calibre, HSV, px_por_mm, fuente de video, motor de inferencia (formato_inferencia)
iniciar.bat                   abre la app de escritorio con doble clic
iniciar_web.bat               abre la plataforma web con doble clic
MODELO_NEGOCIO.md             modelo de negocio que implementa la plataforma web
VALIDACION_FOTOS.md           evaluación del conteo en fotos
ANALISIS_PROYECTO.md          análisis del estado del proyecto
```

## Instalación
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
cp .env.example .env          # solo si se usará S3, Roboflow o Webpay en producción
```
Si usas Roboflow, guarda la clave en `.env` (`ROBOFLOW_API_KEY=...`). No la compartas ni la subas a git.

La plataforma web necesita Flask y requests (incluidos en `requirements.txt`). La base de datos es SQLite, que viene con Python.

**Si mueves la carpeta del proyecto**, los comandos `yolo`, `jupyter`, `mlflow` y `pip` del entorno dejan de funcionar sin mostrar error, porque guardan la ruta antigua de Python. Usa `python -m pip`, `python -m jupyter` o `python -m mlflow`, o vuelve a crear el entorno. Para entrenar, usa los scripts de `scripts/`, que no dependen de `yolo.exe`.

## Uso: app de escritorio y terminal

### App de escritorio (la forma más simple)
Haz doble clic en `iniciar.bat`, o desde la terminal:
```bash
python -m src.app
```

**Desde Git Bash** (abre el panel; ahí eliges el video del computador y se hace el análisis):
```bash
cd ruta/del/proyecto
.venv/Scripts/python.exe -m src.app
```
En el panel: *Video del equipo* → *Elegir archivo…* → *Iniciar conteo*. El modelo analiza el video, cuenta las manzanas y guarda las métricas en `data/02_processed/metricas.csv`.

La pantalla de inicio permite:
1. **Elegir la fuente:** *Cámara conectada* (con número de cámara y botón «Probar cámara»), *Video del equipo* («Elegir archivo…», acepta mp4, avi, mov, mkv y wmv) o *Foto del equipo* («Elegir foto…», acepta jpg, png, bmp y webp).
2. **Ajustar** el nombre del lote, la posición de la línea de conteo, la confianza mínima y si se guarda el video con el panel.
3. **Iniciar conteo:** abre la ventana de video con el panel en vivo. Con la tecla `Q` se termina y se vuelve al dashboard, que muestra el último resultado.

En el video, cada manzana lleva un ID y se **cuenta una sola vez** cuando su centro cruza la línea de conteo (azul, punteada). El panel muestra el total, el desglose por categoría (Buena / Con detalle / No pasa), el calibre configurado y los fps.

Con cámara no hace falta ningún archivo. Con video, el archivo puede estar en cualquier carpeta del equipo.

### Contar las manzanas de una foto
En el dashboard elige *Foto del equipo* → *Elegir foto…* → *Iniciar conteo*. Se abre la foto con una caja por manzana y el panel de conteo (cualquier tecla la cierra). El total y el desglose quedan en *Último resultado*. Si marcas *Guardar el video con el panel*, la imagen queda en `reports/foto_contada.jpg`.

Desde la terminal:
```bash
python -m src.vision.detector --modelo models/best.pt --foto ruta/foto.jpg
python -m src.vision.detector --modelo models/best.pt --foto ruta/foto.jpg --sin-ventana --guardar salida.jpg
```
Cada detección cuenta como una manzana (no hay tracking en una foto). Las manzanas muy tapadas pueden quedar sin contar. En una foto **no se evalúa el calibre**, porque no se conoce la escala px/mm; la categoría sale solo de color, forma y clase YOLO. El total es siempre la suma de Buena + Con detalle + No pasa.

Para probar con fotos que el modelo no vio al entrenar, usa las de Pexels en `images/test/images/` (`prueba_*` y `extra_pexels_*`).

### Línea de comandos
```bash
python -m src.vision.detector --modelo models/best.pt --video ruta.mp4 --lote "Lote 1"
```
Opciones: `--linea 0.8` (posición de la línea, fracción del ancho), `--conf 0.25`, `--guardar salida.mp4`, `--sin-ventana`, `--foto ruta.jpg` (cuenta una sola foto). Sin `--video` ni `--foto` usa la fuente de `config.yaml`. Genera `data/02_processed/metricas.csv`.

- **Usa siempre `--modelo models/best.pt`.** Sin esa opción el detector carga `yolo26n.pt`, el YOLO base que no fue entrenado con nuestras manzanas.
- Si `--guardar` termina en `.webm`, el video se guarda en VP8 y se puede ver en el navegador. Con `.mp4` se usa mp4v, que solo abren los reproductores de escritorio.

### Video de prueba
```bash
python -m src.web.demo                      # crea reports/cinta_demo.mp4
python -m src.vision.detector --modelo models/best.pt --video reports/cinta_demo.mp4 --linea 0.5
```
Arma un video de 61 frames (8 fps) con los frames consecutivos de cinta del dataset 1 (dominio público). Es corto: sirve para ver el tracking funcionando, no para validar el conteo.

### Validar el conteo en fotos
El modo foto usa una sensibilidad inicial de 65 % y NMS IoU 0.35; la sensibilidad se ajusta desde el panel. Para comparar el conteo del modelo con las etiquetas:
```bash
python -m src.vision.validar_fotos --split test --salida reports/validacion_fotos_test.csv
```
Resultado actual en las 36 fotos etiquetadas de test, con el modelo de 2 clases: error absoluto medio de 0,583 manzanas por foto y 21 conteos exactos (el modelo anterior: 0,694 y 20). Las fotos sin etiqueta se omiten con un aviso. Ver [VALIDACION_FOTOS.md](VALIDACION_FOTOS.md) para resultados, limitaciones, créditos de fotos externas y comandos reproducibles.

La opción **Buscar manzanas pequeñas (solo fotos; tarda más)** analiza zonas solapadas y fusiona las cajas. Se activa manualmente: recupera algunas manzanas omitidas, pero puede aumentar el exceso de conteo. Ver las métricas y el caso de prueba en VALIDACION_FOTOS.md.

### Validar la detección de daño
```bash
python -m src.vision.validar_danio --split valid
python -m src.vision.validar_danio --split valid --modelos models/best_1clase.pt models/best.pt   # comparar modelos
```
Empareja cada detección con las manzanas etiquetadas (IoU ≥ 0,5) y mide precisión, recall y F1 de "dañada" para cada método: la regla de color, la clase del modelo, ambas juntas y el semáforo «No pasa» tal como lo calcula la app. Requiere el dataset de 2 clases y escribe `reports/validacion_danio.csv`.

### Comparar modelos lado a lado
```bash
python -m src.vision.comparar_modelos                                # dos fotos de validación -> reports/comparacion_modelos/
python -m src.vision.comparar_modelos --fotos ruta/foto1.jpg ruta/foto2.jpg
python -m src.vision.comparar_modelos --antes models/best_1clase.pt --ahora models/best.pt --salida docs/img
```
Arma una imagen por foto con el resultado de cada modelo ("antes" y "ahora"), aplicados como en la app. Si la foto está en el dataset de 2 clases, el pie indica cuántas manzanas sanas y dañadas tiene etiquetadas.

### Validar el conteo contra un conteo manual
```bash
python -m src.vision.validar_conteo --video cinta.mp4 --manual 25
python -m src.vision.validar_conteo --video cinta.mp4 --manual 25 --lineas 0.3,0.5,0.8
python -m src.vision.validar_conteo --manifiesto reports/verdad_terreno.csv   # columnas: video,conteo_manual
```
Compara el conteo automático con el manual y muestra el error por video, el error absoluto medio y el desvío global por posición de línea. Escribe `reports/validacion_conteo.csv` y no toca `metricas.csv`. Hay que usar un **video continuo**: una carpeta de frames sueltos no sirve para validar el tracking.

### Entrenar el detector
Modelo de 2 clases (el actual):
```bash
python scripts/preparar_dataset_2clases.py    # arma data/02_processed/dataset_2clases (apple / damaged_apple)
python scripts/entrenar_2clases.py            # unos 40 min en CPU
```
El preparador ya aplica las correcciones de etiquetas, suma los negativos y saca de train las fotos repetidas de valid/test (ver [Ajuste del modelo](#ajuste-del-modelo-qué-encontramos-y-qué-cambiamos)).
Usa la misma receta que el modelo anterior (`yolo26n.pt`, 50 épocas, `patience=15`, `imgsz=416`, `batch=16`, `seed=0`) y registra el entrenamiento en `mlflow.db`. Los pesos quedan en `runs/detect/apple_2clases*/weights/best.pt`; para usarlos, copiarlos a `models/best.pt`.

Modelo de 1 clase (el anterior, como referencia):
```bash
yolo detect train data=images/data.yaml model=yolo26n.pt epochs=50 patience=15 imgsz=416 batch=16 device=cpu project=runs name=apple_v1
```
Copiar `weights/best.pt` resultante a `models/best.pt`.

### Configuración
Ajustar `config.yaml` (calibre, HSV, `px_por_mm`, fuente de video, `max_pct_defecto`, `regla_pudricion`). **`px_por_mm` hay que calibrarlo** con un objeto de tamaño conocido en cámara: con el valor por defecto las categorías salen casi todas «No pasa», aunque el conteo total es correcto. El semáforo de color está ajustado para manzanas rojas.

`regla_pudricion` decide si se usa la regla de color para pudrición (`max_pct_defecto`):
- `auto` (por defecto): se apaga si el modelo detecta el daño como clase (`damaged_apple`) y se usa con el modelo de 1 clase.
- `true`: siempre. `false`: nunca.

Con el modelo de 2 clases conviene `auto`: la regla confunde sombras con pudrición y baja la precisión de 0,82 a 0,54 (ver [Resultados](#resultados)).

`formato_inferencia` elige el motor: `onnx` (el configurado, 2,45x más rápido), `openvino` o `pt`. Hay que exportar antes: ver [Velocidad](#velocidad-modelo-cargado-una-vez-y-onnx).

## Plataforma web con roles
Implementa el [modelo de negocio](MODELO_NEGOCIO.md). El packing recibe lotes y los analiza con el mismo detector de la app de escritorio. El jefe de planta los valida y emite un certificado. El productor y la exportadora ven el resultado.

### Iniciar
Haz doble clic en `iniciar_web.bat` (abre el navegador cuando el servidor está listo), o desde la terminal:
```bash
python -m src.web                   # http://127.0.0.1:5000
python -m src.web --reiniciar-demo  # borra los datos de la web y crea la demo de nuevo
python -m src.web --host 0.0.0.0    # para entrar desde un celular en la misma red: http://IP-del-computador:5000
python -m src.web --sin-demo        # sin cuentas ni accesos de demostración
```
Otras opciones: `--port 8000` y `--abrir` (abre el navegador; lo usa `iniciar_web.bat`).

### Roles y cuentas de demostración
En la pantalla de ingreso hay un botón para entrar con cada rol. La contraseña de todas las cuentas es `demo1234`.

| Rol | Cuenta | Qué hace |
|---|---|---|
| Administrador | admin@applevision.demo | Empresas, planes, usuarios, solicitudes de cambio de plan e ingreso mensual recurrente (MRR) |
| Jefe de planta | jefe@losrobles.demo | Panel de planta, valida con conteo manual, aprueba o rechaza lotes, emite certificados y crea cuentas de operadores |
| Operador de línea | operador@losrobles.demo | Recibe lotes y sube la foto o el video de la línea |
| Productor | productor@elmanzano.demo | Ve sus lotes con evidencia y hace análisis rápidos de fotos, con cuota según su plan |
| Exportadora | comercial@andesfruit.demo | Ve los lotes certificados a su nombre, consolidados por variedad y por packing |
| Público (sin cuenta) | — | Verifica un certificado por su código en `/verificar` |

Cada usuario ve solo los datos de su empresa: un productor no ve los lotes de otro, y la exportadora solo ve lotes aprobados a su nombre.

### Flujo de un lote
```
Operador recibe el lote  ->  YOLO lo analiza          ->  Jefe de planta valida   ->  Certificado AV-2026-XXXXXX
y sube una bandeja           en segundo plano             y aprueba (conteo           lo ven el productor y la exportadora;
(cara A y B), foto o video   (cuenta y clasifica)         manual opcional; firma)     cualquiera lo verifica en /verificar
```
Si el jefe de planta rechaza el lote (con un motivo obligatorio), el operador sube un nuevo análisis y el lote vuelve a revisión.

### Qué incluye
- Recepción de lotes con productor, exportadora, variedad, bins y línea.
- Análisis de foto o video en segundo plano, con barra de avance. El video anotado se ve en el navegador (WebM).
- **Muestra por bandeja** con cara A y cara B: la bandeja cuenta una vez, con el daño de la peor cara.
- **Chequeo de calidad:** una foto borrosa, movida u oscura se rechaza con un mensaje que pide repetirla.
- **Respaldo de auditoría** en cada análisis: huella SHA-256 del original, versión del modelo, umbrales y JSON con todas las detecciones (descargable). CSV por lote con esos datos.
- Evidencia por lote: foto o video anotado, conteo por categoría y porcentajes de Buena / Con detalle / No pasa.
- Validación: el jefe de planta ingresa un conteo manual y la plataforma registra el error del modelo, que es la verdad de terreno que le falta al proyecto.
- Certificado con código único, verificable sin cuenta e imprimible.
- Planes y cuotas: el plan Básico permite 10 análisis rápidos al mes (un análisis fallido no se cuenta). El productor paga el plan Pro con Webpay (ver [Pagos con Webpay](#pagos-con-webpay)); volver al plan Básico sigue siendo una solicitud que aprueba el administrador.
- Paneles por rol con gráficos, descarga CSV (según el plan), modo claro u oscuro y diseño para celular.
- Funciona sin internet: no usa librerías externas en el navegador.

### Datos de demostración
La primera vez se crean 8 empresas, una cuenta por rol, 9 lotes en todos los estados, 19 análisis y una solicitud de cambio de plan. Las fotos salen de `images/test` y **se analizan con el modelo real**, así que la preparación tarda un poco en CPU. El conteo manual de los lotes aprobados es el número de manzanas etiquetadas en esas fotos: el error de conteo que muestra la plataforma es un error real del modelo. Los nombres de empresas y personas son ficticios.

### Cómo funciona por dentro
| Archivo | Qué hace |
|---|---|
| `src/web/negocio.py` | Reglas del negocio: roles, planes, precios, cuotas y códigos de lote y certificado |
| `src/web/app.py` | Crea la app Flask: configuración, menú por rol, protección CSRF y formatos chilenos |
| `src/web/auth.py` | Ingreso, salida, accesos de demostración y control de acceso por rol |
| `src/web/db.py` | Esquema SQLite: empresas, usuarios, lotes, análisis, solicitudes y pagos. Vistas `v_muestras` (una fila por muestra: análisis suelto o bandeja con regla de peor cara) y `v_lotes`. Migra solas las bases antiguas |
| `src/web/webpay.py` | Cliente de Webpay Plus (API REST de Transbank, sin SDK) |
| `src/web/rutas_pagos.py` | Inicio del pago, retorno del banco, activación y vencimiento del plan |
| `src/web/analisis.py` | Cola en segundo plano que llama a `src.vision.detector` (un análisis a la vez), guarda el respaldo de auditoría y respalda el resultado en S3 |
| `src/vision/modelos.py`, `calidad.py` | Modelo cargado una sola vez (y en ONNX/OpenVINO si está configurado) y chequeo de foto borrosa u oscura al subir |
| `src/web/rutas_*.py` | Páginas de cada rol, lotes compartidos y páginas públicas |
| `src/web/graficos.py`, `iconos.py` | Gráficos e íconos en HTML y SVG |
| `src/web/demo.py` | Datos de demostración y video de prueba |
| `src/web/templates/`, `static/` | Plantillas HTML, estilos y JavaScript |

Los datos quedan en `web_data/`: la base `applevision.db` y una carpeta por análisis en `web_data/analisis/` con el archivo original, el resultado anotado y una miniatura (más `metricas.csv` en los videos).

### Seguridad
- Las contraseñas se guardan con hash, nunca en texto plano.
- Todos los formularios tienen protección CSRF.
- Cada página exige el rol correcto. Un lote de otra empresa responde 404, sin revelar que existe.
- Las fotos y los videos solo se entregan a quien puede ver el lote.
- El servidor incluido es de desarrollo. Para producción hace falta un servidor WSGI (por ejemplo, waitress), HTTPS y `--sin-demo`.

### Pagos con Webpay
El productor entra a **Mi plan**, ve el desglose (neto, IVA 19 % y total; el Pro cuesta $9.990 + IVA = $11.888) y paga con Webpay Plus. Al volver del banco, la plataforma confirma la transacción con Transbank, valida monto y orden, y activa el plan por 30 días. También hay renovación, historial de pagos y vencimiento: un plan vencido vuelve al gratuito.

Sin configurar nada se usa el **ambiente de integración** de Transbank, sin cobros reales. Datos de prueba: tarjeta VISA `4051 8856 0044 6623`, CVV `123`, cualquier fecha futura; en el formulario del banco, RUT `11.111.111-1` y clave `123`.

Para producción, define en `.env` (o en el entorno): `WEBPAY_AMBIENTE=produccion`, `WEBPAY_CODIGO_COMERCIO` y `WEBPAY_API_KEY`, con las credenciales que entrega Transbank. El retorno del banco no lleva sesión ni CSRF: se protege porque cada pago se valida con Transbank usando un token que solo conoce el servidor. Además define `APPLEVISION_URL_PUBLICA` con la dirección pública del sitio (por ejemplo `https://app.midominio.cl`): Webpay devuelve al usuario ahí. En producción la app **se niega a cobrar si esa URL no es HTTPS**, y activa la cookie de sesión segura. Los pagos que no vuelven del banco en 60 minutos se anulan solos.

Para cobrar de verdad, Transbank exige antes validar el comercio (credenciales de producción y revisión del sitio). El comprobante ya muestra orden, autorización, últimos 4 dígitos, medio de pago, cuotas y monto, que es lo que piden. Falta el reembolso (anulación) desde la plataforma.

### Respaldo en S3
Al terminar un análisis, la cola web sube a S3 el resultado anotado, la miniatura y `metricas.csv` (`<s3_prefix>analisis/<id>/`). La CLI del detector hace lo mismo con el archivo de `--guardar`. Se activa completando `s3_bucket` en `config.yaml` y las credenciales AWS en `.env`.

Es un respaldo, no una dependencia: sin bucket, sin credenciales o con S3 caído, los archivos quedan en `web_data/` y el análisis termina igual.

### Variables de entorno
| Variable | Para qué |
|---|---|
| `APPLEVISION_DATOS` | Carpeta de datos de la web (por defecto `web_data/`) |
| `APPLEVISION_DEMO=0` | Desactiva las cuentas y los accesos de demostración |
| `APPLEVISION_SECRET` | Clave de sesión fija (si no se define, se crea una en `web_data/.clave_secreta`) |
| `WEBPAY_AMBIENTE` | `integracion` (por defecto, sin cobros) o `produccion` |
| `WEBPAY_CODIGO_COMERCIO`, `WEBPAY_API_KEY` | Credenciales de Transbank (obligatorias en producción) |
| `APPLEVISION_URL_PUBLICA` | URL pública con HTTPS a la que vuelve Webpay (obligatoria para cobrar en producción) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | Credenciales para el respaldo en S3 |

## Pruebas
```bash
python -m unittest discover -s tests -v    # o: python -m pytest tests -q
```
| Archivo | Pruebas | Qué cubre |
|---|---:|---|
| `tests/test_foto_detalle.py` | 6 | Coordenadas y fusión de cajas del análisis de fotos por zonas |
| `tests/test_web.py` | 48 | Roles y permisos, aislamiento entre empresas, CSRF, flujo de lote a certificado, cuotas, cambio de plan, CSV, manejo de errores, pagos con Webpay (con Transbank simulado), bandejas cara A/B con la regla de la peor cara, rechazo de fotos borrosas u oscuras, respaldo de auditoría, firma del jefe de planta, CSV por lote y migración de bases antiguas |
| `tests/test_calidad.py` | 7 | Chequeo de foto: nítida pasa; desenfocada, movida u oscura piden repetir; fondo oscuro con fruta iluminada pasa |
| `tests/test_modelos.py` | 7 | Modelo cargado una sola vez, recarga al cambiar el archivo, instancia propia para video, uso del exportado y vuelta al `.pt` si falta o quedó viejo, versión del modelo |
| `tests/test_s3.py` | 6 | Respaldo en S3: sin bucket, con bucket, S3 caído y cola de análisis con fallback local |
| `tests/test_validar_fotos.py` | 1 | El validador omite las fotos sin etiqueta y no cuenta las manzanas etiquetadas cortadas por el borde |
| `tests/test_conteo_foto.py` | 12 | Conteo en fotos: manzanas cortadas por el borde, cajas duplicadas o "entre" dos manzanas, primer plano y video |
| `tests/test_clasificador.py` | 5 | Regla de pudrición según el modelo (`regla_pudricion`), daño por clase y lectura de `config.yaml` |
| `tests/test_validar_danio.py` | 4 | Lectura de etiquetas, IoU, emparejamiento y métricas del evaluador de daño |

Las pruebas de la web usan un analizador simulado (no cargan YOLO) y una carpeta temporal, así que no tocan `web_data/`.

## Resultados

### ¿Detecta mejor el modelo nuevo?
Sí. En las mismas fotos de validación:

| | Antes (1 clase + regla de color) | Ahora (2 clases) |
|---|---|---|
| Manzanas encontradas (recall) | 85 % | **90 %** |
| Manzanas dañadas encontradas | 37 % | **94 %** |
| Sanas marcadas como dañadas | 29 % | **8 %** |
| Error de conteo por foto (test, fotos que no vio al entrenar) | 0,694 | **0,583** |

![Foto con 25 manzanas sanas: antes marcaba 16 como «No pasa»; ahora 5](docs/img/comparacion_sanas.jpg)
*25 manzanas sanas: antes marcaba 16 como «No pasa»; ahora 5, casi todas cortadas por el borde de la foto.*

![Fruta podrida: antes quedaba 1 en «No pasa»; ahora las 10 detectadas](docs/img/comparacion_danadas.jpg)
*Fruta podrida: antes solo 1 de 12 detecciones quedaba en «No pasa»; ahora quedan las 10 detectadas.*

Fotos de validación del dataset apple-sorting (Arfiani Nur Sayidah, CC BY 4.0), elegidas sin marcas de agua. Para regenerarlas: `python -m src.vision.comparar_modelos --salida docs/img`. Falta comprobar la mejora en la cinta real: todas estas fotos son de fruta apilada, igual que las del entrenamiento.

### Modelo actual: YOLO26 nano de 2 clases
Clases `apple` / `damaged_apple`, 50 épocas, `imgsz=416`, CPU (≈38 min). Misma receta que el modelo anterior.

| Clase (valid, 190 imágenes) | Instancias | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---|---|---|---|
| apple | 544 | 0.854 | 0.757 | 0.866 | 0.515 |
| damaged_apple | 201 | 0.741 | 0.821 | 0.827 | 0.612 |
| todas | 745 | 0.797 | 0.789 | 0.846 | 0.563 |

**Comparado con el modelo de 1 clase**, en las mismas 745 manzanas de valid (el de 2 clases evaluado como una sola clase, con `single_cls`):

| Detección de manzanas | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 1 clase (anterior) | 0.822 | 0.852 | 0.884 | 0.546 |
| 2 clases (actual) | 0.824 | 0.897 | 0.914 | 0.586 |

**Detección de daño** (valid, 201 manzanas dañadas; `python -m src.vision.validar_danio`):

| Método | Precision | Recall | F1 | Sanas marcadas como dañadas |
|---|---|---|---|---|
| Regla de color (como antes) | 0.31 | 0.37 | 0.34 | 29 % |
| Clase del modelo de 2 clases | 0.82 | 0.94 | 0.88 | 8 % |
| Modelo + regla de color | 0.54 | 0.96 | 0.69 | 31 % |
| Semáforo «No pasa» del modelo anterior | 0.26 | 0.41 | 0.32 | 40 % |
| Semáforo «No pasa» actual (`regla_pudricion: auto`) | 0.61 | 0.94 | 0.74 | 23 % |

Las sanas que el semáforo actual todavía marca «No pasa» vienen sobre todo de la regla de forma (aspecto < 0,70): en fotos de montones, una manzana tapada parece deforme.

**Conteo en fotos** (error absoluto medio por foto, `validar_fotos`, perfil por defecto):

| Conjunto | 1 clase (anterior) | 2 clases (actual) |
|---|---|---|
| valid (190 fotos) | 0,947 | 0,816 |
| test (36 fotos) | 0,694 (20 exactas) | 0,583 (21 exactas) |

### Modelo anterior: YOLO26 nano de 1 clase
Guardado en `models/best_1clase.pt`. 50 épocas, `imgsz=416`, CPU (≈55 min). Estas son las métricas del entrenamiento original; medido hoy con las etiquetas actuales da mAP50 0.884 (tabla anterior).

| Métrica (valid, 190 imágenes) | Valor |
|---|---|
| mAP50 | 0.908 |
| mAP50-95 | 0.596 |
| Precision | 0.858 |
| Recall | 0.881 |

**Prueba solo con frames de cinta** (61 fotos, umbral de confianza 0.25):

| Split | Manzanas etiquetadas | Detectadas | Recall |
|---|---|---|---|
| train (43) | 85 | 98 | 0.99 |
| valid (12) | 22 | 28 | 0.95 |
| test (6) | 11 | 15 | 1.00 |

Las detecciones de más corresponden en su mayoría a **manzanas visibles que no tienen etiqueta** (por ejemplo, parcialmente cortadas por el borde), por lo que la precision real es mayor que la que reflejan estas cifras.

### Limitaciones
- Solo 61 imágenes de cinta, todas del mismo video: la prueba es un buen indicio, no una garantía.
- `valid` es en su mayoría de manzanas apiladas (178 de 190 imágenes), por lo que sus métricas reflejan poco la cinta.
- Había fotos casi duplicadas entre train y valid/test (fuga de datos). Desde el ajuste de noviembre, el preparador saca de train las 19 que se repetían.
- El conteo con tracking aún no se valida contra un conteo manual en un video continuo (el script `validar_conteo` ya existe; falta un video continuo con su conteo manual).
- `images/test` mezcla 58 fotos sin etiqueta: no usar `yolo val split=test` hasta moverlas (ver [Datos](#datos)).
- `valid` también se usa para elegir la mejor época del entrenamiento, así que sus métricas son algo optimistas. `test` tiene solo 10 manzanas dañadas: muy pocas para medir el daño.
- Las manzanas dañadas vienen del dataset 2 (montones en cajas), no de la cinta.
- **El modelo confunde fruta roja o naranja con manzanas:** en las fotos sin manzanas de test, "ve" manzanas en tomates, naranjas y pimentones. Los dos reentrenamientos con fotos sin manzanas (v2 y v3) no lo resolvieron sin perder manzanas reales (ver [Ajuste del modelo](#ajuste-del-modelo-qué-encontramos-y-qué-cambiamos)). En la recepción con soporte fijo, la bandeja solo tiene manzanas, así que en la práctica el riesgo baja.

**Próximos pasos:** juntar 50 a 100 fotos propias de la recepción (bandejas con todas las manzanas etiquetadas, también las cortadas) y fotos sin manzanas del mismo lugar, y reentrenar con ellas; mover las fotos sin etiqueta fuera de `images/test`, sumar video propio de la cinta (con manzanas dañadas etiquetadas), armar un test con más manzanas dañadas, calibrar `px_por_mm` y validar el conteo contra un conteo manual (en un piloto, la plataforma web ya registra ese error en cada lote validado).

## Metodología CRISP-DM
1. **Comprensión del negocio:** automatizar el conteo y la clasificación de manzanas en plantas de embalaje. Primer paso: conteo. El modelo de negocio está en [MODELO_NEGOCIO.md](MODELO_NEGOCIO.md).
2. **Comprensión de los datos:** ver [Datos](#datos). Referencia: MinneApple (Häni et al., 2020). *(Completar con hallazgos de `01_eda.ipynb`.)*
3. **Preparación de datos:** unificación de clases y fusión de datasets; corrección de etiquetas, fotos sin manzanas y quitar duplicados entre particiones (hecho). Pendiente: datos propios de la recepción, features y split final.
4. **Modelamiento:** YOLO de 2 clases para detectar manzanas y daño (hecho). Después, Random Forest y XGBoost (supervisado) y K-Means (no supervisado) para calificar.
5. **Evaluación:** mAP, Precision y Recall por clase; error de conteo en fotos con `validar_fotos`; precisión, recall y F1 del daño con `validar_danio` (hecho). Pendiente: AUC, Silhouette y validación cruzada estratificada para calificación.
6. **Despliegue:** app de escritorio y plataforma web con roles, modelo cargado una vez y en ONNX, y respaldo de auditoría por análisis (hecho). Modelos en S3 y tracking con MLflow: pendiente.

## Alcance
No clasifica variedad, no calcula peso real, no controla actuadores. El certificado de la plataforma web es un informe de conteo y calidad visual: no reemplaza la inspección ni la certificación oficial del SAG.

## Licencias
YOLO (ultralytics): AGPL-3.0, uso académico. Para cobrar por el servicio (ver [MODELO_NEGOCIO.md](MODELO_NEGOCIO.md)) hace falta la licencia Enterprise de Ultralytics, publicar el código bajo AGPL o cambiar de detector.
Datos: Public Domain (dataset 1) y CC BY 4.0 (dataset 2, crédito a su autor en Roboflow). Fotos de prueba de Pexels: licencia de Pexels, con créditos en `images/test/images/FUENTES.md` y `FUENTES_ADICIONALES.md`. Fotos sin manzanas (`data/01_raw/negativos/`): COCO128 (CC BY 4.0) y Pexels (licencia de Pexels), con fuente y huella SHA-256 de cada una en `FUENTES.csv`.
