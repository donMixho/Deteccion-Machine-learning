# AppleVision Chile
Conteo y clasificación de manzanas con visión por computador para plantas de embalaje.
Proyecto MLY1101 — Machine Learning | DUOC UC

| Parte | Qué es | Cómo se abre |
|---|---|---|
| Modelo de visión | YOLO26 nano de 2 clases (`apple` / `damaged_apple`) que cuenta y clasifica en foto, video o cámara | `modelo.bat` |
| App de escritorio | Estación de la línea: cámara, video o foto | `iniciar.bat` |
| Plataforma web | Lotes, análisis, certificados y planes por rol ([modelo de negocio](MODELO_NEGOCIO.md)) | `iniciar_web.bat` → http://127.0.0.1:5000 |

## Inicio rápido
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/exportar_modelo.py --formato onnx --comparar   # una vez, tras instalar models/best.pt
```

| Quiero… | Comando |
|---|---|
| Contar una foto | `python -m src.vision.detector --modelo models/best.pt --foto foto.jpg` |
| Contar un video | `python -m src.vision.detector --modelo models/best.pt --video cinta.mp4 --linea 0.5` |
| Abrir la web | `python -m src.web` (`--reiniciar-demo`, `--sin-demo`, `--host 0.0.0.0`) |
| Medir el conteo en fotos | `python -m src.vision.validar_fotos --split test` |
| Medir la detección de daño | `python -m src.vision.validar_danio --split valid` |
| Comparar dos modelos lado a lado | `python -m src.vision.comparar_modelos --antes A.pt --ahora B.pt` |
| Validar contra un conteo manual | `python -m src.vision.validar_conteo --video cinta.mp4 --manual 25` |
| Revisar etiquetas | `python scripts/auditar_etiquetas.py --hoja reports/auditoria` |
| Reentrenar | `python scripts/preparar_dataset_2clases.py` y `python scripts/entrenar_2clases.py` |
| Correr las pruebas | `python -m pytest tests -q` (96 pruebas) |

- Usa siempre `--modelo models/best.pt`: sin esa opción se carga el YOLO base, que no conoce nuestras manzanas.
- Sin activar el entorno, usa `.venv\Scripts\python.exe` en vez de `python`.
- `models/` no va a git: en otro equipo (por ejemplo EC2) hay que copiar `best.pt` y volver a exportar.

## Estado actual del modelo
| | Valor |
|---|---|
| Modelo instalado | `models/best.pt`: YOLO26 nano, 2 clases, 416 px, 50 épocas |
| Motor | ONNX Runtime (`formato_inferencia: onnx`), 2,45x más rápido que PyTorch, con las mismas cajas |
| Manzanas encontradas en test (recall) | 93,5 % (157 de 168) |
| Error de conteo por foto en test | 0,583 manzanas |
| Daño (F1 en valid) | 0,88 |
| Problema abierto | Confunde tomates, naranjas y pimentones con manzanas |

## Ajuste del modelo (noviembre 2026)

### Problemas, causas y cambios
| Problema | Causa | Cambio |
|---|---|---|
| Contaba pantuflas como manzanas | Ninguna foto de entrenamiento era sin manzanas | 151 fotos sin manzanas (COCO128 + Pexels) en `data/01_raw/negativos/` |
| Inventaba manzanas en el centro de los montones | Manzanas sin etiquetar en montones y 2 fotos con cajas corridas | 150 etiquetas agregadas (revisadas a mano, 13 rechazadas) y 2 fotos excluidas |
| Contaba dos veces la misma manzana | Podía salir como sana y dañada a la vez | NMS sin clase: una fruta, una caja |
| Contaba manzanas cortadas por el borde | En fotos no había filtro de borde | Regla de borde en el conteo (abajo) |
| Métricas optimistas | 19 fotos de train casi iguales a fotos de valid/test | El preparador las saca de train (huella dHash) |

- Las correcciones están en `data/01_raw/correcciones_etiquetas/` (CSV). Las etiquetas originales y test no se tocan.
- Regla de etiquetado: se etiqueta toda manzana visible, también las cortadas. Es el conteo el que decide no sumarlas.

### Reglas de conteo en fotos (`motivos_descarte` en `src/vision/detector.py`)
| Regla | Efecto |
|---|---|
| Duplicada | Una caja tapada en 70 % o más por cajas más seguras no se cuenta |
| Cortada | Si toca el borde y se ve menos del 80 %, no se cuenta y se dibuja en gris |
| Primer plano | Si ocupa media foto o más, se cuenta aunque toque los bordes |
| En video | Solo la regla de duplicada: las manzanas se cuentan al cruzar la línea, ya completas |

### Reentrenamientos evaluados (no instalados)
Criterio fijado antes de ver resultados: instalar solo con **0 manzanas inventadas** en las fotos sin manzanas de test y **más recall** que el modelo actual.

| | Actual | v2 (18 % de negativos) | v3 (10 %, sin cítricos) |
|---|---|---|---|
| Fotos sin manzanas de valid con manzanas inventadas | 10 de 28 | **0** | 3 de 28 |
| Fotos sin manzanas de test con manzanas inventadas | 7 de 8 | — | 5 de 8 |
| Recall en test | **93,5 %** | — | 91,7 % |
| Fotos reales (`prueba_07`, apiladas) | 16 | **0** (deja de ver manzanas) | 18 |
| Decisión | Se mantiene | Descartado | Descartado |

- **v2:** aprendió a decir "no hay manzanas" demasiado seguido.
- **v3:** recupera las manzanas, pero sigue confundiendo tomates, naranjas y pimentones.
- **CLIP como filtro extra:** descartado. Perdía el 2,3 % de las manzanas reales y no reconocía los frames de la cinta.
- **Siguiente paso:** fotos propias de la recepción, no más ajustes sobre estos datos.

## Recepción por bandeja, calidad y auditoría (web)

### Bandeja con cara A y cara B
Una foto desde arriba no ve el daño de abajo. La bandeja se fotografía dos veces (la fruta dada vuelta) y cuenta **una sola vez** en el lote, con la **regla de la peor cara**:

| Dato | Cálculo |
|---|---|
| Contadas | Promedio de las dos caras |
| No pasa | Máximo entre cara A y cara B |
| Con detalle | Máximo entre caras, sin pasarse del total |
| Buena | El resto |

- Ejemplo: 0 "no pasa" en la cara A y 4 en la cara B. Con promedio daba 2; con peor cara da 4.
- Se redondea una sola vez, al sumar el lote: con 13 y 8 manzanas, una bandeja aporta 10,5.
- Si una de las dos fotos falla, no se guarda ninguna.
- Se implementa en las vistas `v_muestras` y `v_lotes` de `src/web/db.py`, que usan todos los paneles.

### Chequeo de calidad de la foto (`src/vision/calidad.py`)
| Rechaza | Cómo lo mide | Resultado (`scripts/calibrar_calidad.py`) |
|---|---|---|
| Borrosa o movida | Detalle fino en la dirección más débil, por zonas | 100 % detectadas |
| Oscura | Brillo promedio bajo 45 y sin zonas claras | 100 % detectadas |
| Fotos buenas que pasan | — | 283 de 284 |

### Respaldo de auditoría (por análisis)
| Campo | Contenido |
|---|---|
| `sha256_entrada` | Huella del archivo original |
| `modelo_version` | Pesos usados, por ejemplo `best.pt@db78e1f89953 (onnx)` |
| `conf_usada`, `iou_usado` | Umbrales de confianza y de NMS |
| `detecciones_json` | Todas las cajas: clase, confianza, categoría y motivo si no se contó |

- Solo el jefe de planta emite el certificado; queda registrado quién y cuándo.
- Descargas: JSON de detecciones por análisis y CSV por lote (cada cara, el consolidado y los datos de auditoría).
- Las bases antiguas se actualizan solas al iniciar la web.

### Velocidad
| Motor (80 fotos, CPU AMD) | ms por foto | Velocidad | Mismas cajas que PyTorch |
|---|---|---|---|
| PyTorch | 27,7 | 1,00x | referencia |
| **ONNX Runtime** (configurado) | 11,3 | **2,45x** | 80/80 |
| OpenVINO | 16,2 | 1,71x | 80/80 |

- El modelo se carga una vez y se recarga si cambia el archivo. En la web, la primera foto tarda 3,7 s y las siguientes 0,16 s.
- La exportación es de tamaño dinámico. Con tamaño fijo cambiaba el conteo en 24 de 94 fotos no cuadradas.
- Si falta el exportado, o es más viejo que `best.pt`, se usa el `.pt` y se avisa en la consola.

## Datos
| | Dataset 1: [conveyor_apple_sorting](https://universe.roboflow.com/fruitgradechecking/conveyor_apple_sorting) | Dataset 2: [apple-sorting](https://universe.roboflow.com/arfiani-nur-sayidah-9lizr/apple-sorting-2bfhk) | Fotos sin manzanas |
|---|---|---|---|
| Contenido | Frames de un video de cinta | Montones, canastos y cajas (stock) | COCO128 y Pexels (pantuflas, zapatillas, tomates…) |
| Imágenes | 61 (43 / 12 / 6) | 697 (489 / 178 / 30) | 151 (hasta 10 % en train) |
| Clases | `apple` | `apple`, `damaged_apple` | ninguna |
| Licencia | Public Domain | CC BY 4.0 | CC BY 4.0 / Pexels |

- `images/` tiene el dataset unificado en 1 clase. El de 2 clases se arma en `data/02_processed/dataset_2clases/` con `scripts/preparar_dataset_2clases.py`, que no va a git.
- `images/test/images` incluye 58 fotos de Pexels sin etiqueta, solo para probar. No usar `yolo val split=test` con ellas.
- Limitación: hay pocas imágenes de cinta (61, de un solo video) frente a las de montones.

## Resultados del modelo de 2 clases
| Métrica | 1 clase + regla de color (anterior) | 2 clases (actual) |
|---|---|---|
| Recall de manzanas (valid) | 85 % | **90 %** |
| Manzanas dañadas encontradas | 37 % | **94 %** |
| Sanas marcadas como dañadas | 29 % | **8 %** |
| Error de conteo por foto (test) | 0,694 | **0,583** |
| mAP50 (valid, una sola clase) | 0,884 | **0,914** |

| Detección de daño (valid) | Precision | Recall | F1 |
|---|---|---|---|
| Regla de color | 0,31 | 0,37 | 0,34 |
| Clase del modelo | **0,82** | **0,94** | **0,88** |
| Semáforo «No pasa» (`regla_pudricion: auto`) | 0,61 | 0,94 | 0,74 |

![25 manzanas sanas: antes 16 en «No pasa», ahora 5](docs/img/comparacion_sanas.jpg)
![Fruta podrida: antes 1 en «No pasa», ahora las 10 detectadas](docs/img/comparacion_danadas.jpg)

## Plataforma web

### Flujo de un lote
```
Operador recibe el lote  ->  YOLO lo analiza   ->  Jefe de planta valida   ->  Certificado AV-2026-XXXXXX
(bandeja A/B, foto o video)  en segundo plano      y aprueba (firma)           verificable en /verificar
```

### Roles (contraseña de demo: `demo1234`)
| Rol | Cuenta | Qué hace |
|---|---|---|
| Administrador | admin@applevision.demo | Empresas, planes, usuarios e ingreso mensual |
| Jefe de planta | jefe@losrobles.demo | Valida, aprueba o rechaza lotes y emite certificados |
| Operador | operador@losrobles.demo | Recibe lotes y sube bandejas, fotos o videos |
| Productor | productor@elmanzano.demo | Ve sus lotes y hace análisis rápidos según su plan |
| Exportadora | comercial@andesfruit.demo | Ve los lotes certificados a su nombre |
| Público | — | Verifica certificados en `/verificar` |

### Planes
| Plan | Precio (CLP + IVA) | Incluye |
|---|---|---|
| Packing | $290.000/mes por línea + $1.500.000 de instalación | Foto y video ilimitados, certificados, CSV |
| Productor Básico | Gratis | 10 análisis de foto al mes |
| Productor Pro | $9.990/mes (pago con Webpay) | 300 análisis al mes y CSV |
| Exportadora | $190.000/mes | Lotes certificados y CSV |

- **Webpay:** sin configurar, usa el ambiente de integración, sin cobros reales. Tarjeta de prueba: VISA `4051 8856 0044 6623`, CVV `123`; RUT `11.111.111-1`, clave `123`.
- **S3:** si `s3_bucket` está configurado, sube los resultados; si no, quedan en `web_data/`.
- **Seguridad:** contraseñas con hash, CSRF, acceso por rol y 404 para lotes de otra empresa.
- **Producción:** usar un servidor WSGI (por ejemplo waitress), HTTPS y `--sin-demo`.

| Variable de entorno | Uso |
|---|---|
| `APPLEVISION_DATOS`, `APPLEVISION_SECRET`, `APPLEVISION_DEMO=0` | Carpeta de datos, clave de sesión, desactivar la demo |
| `WEBPAY_AMBIENTE`, `WEBPAY_CODIGO_COMERCIO`, `WEBPAY_API_KEY`, `APPLEVISION_URL_PUBLICA` | Pagos en producción (la URL debe ser HTTPS) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | Respaldo en S3 |

## Configuración (`config.yaml`)
| Clave | Para qué |
|---|---|
| `formato_inferencia` | `onnx` (configurado), `openvino` o `pt` |
| `imgsz` | Tamaño de entrada del modelo (416) |
| `px_por_mm` | Escala para el calibre en video. Hay que calibrarla con la cámara real |
| `calibre_min_mm`, `calibre_max_mm` | Calibre aceptado (65–80 mm) |
| `regla_pudricion` | `auto` (recomendado): la regla de color se apaga si el modelo detecta el daño |
| `s3_bucket`, `s3_prefix` | Respaldo en S3 (vacío = solo local) |

## Estructura
```
src/vision/     detector, modelos (carga única y ONNX), calidad, clasificador, validadores
src/web/        plataforma Flask + SQLite (db.py: esquema y vistas v_muestras / v_lotes)
src/app.py      app de escritorio
scripts/        preparar, auditar etiquetas, entrenar, calibrar, exportar e instalar el modelo
data/01_raw/    datasets originales, correcciones_etiquetas/ y negativos/
images/         dataset unificado (train / valid / test)
tests/          96 pruebas
models/         best.pt y exportados (no van a git)
```

## Pruebas
| Archivo | Pruebas | Cubre |
|---|---:|---|
| `test_web.py` | 48 | Roles, permisos, flujo del lote, bandejas con peor cara, calidad de foto, auditoría, CSV, Webpay, migración |
| `test_conteo_foto.py` | 12 | Manzanas cortadas, duplicadas y en primer plano |
| `test_calidad.py` | 7 | Foto nítida, borrosa, movida y oscura |
| `test_modelos.py` | 7 | Carga única, recarga, ONNX y vuelta al `.pt` |
| `test_foto_detalle.py` | 6 | Análisis de fotos por zonas |
| `test_s3.py` | 6 | Respaldo en S3 y su fallback local |
| `test_clasificador.py` | 5 | Regla de pudrición |
| `test_validar_danio.py` | 4 | Evaluador de daño |
| `test_validar_fotos.py` | 1 | Validador de conteo |

## Limitaciones
- Confunde tomates, naranjas y pimentones con manzanas. En recepción con soporte fijo, la bandeja solo tiene manzanas.
- Solo 61 imágenes de cinta, todas de un mismo video.
- Test tiene solo 10 manzanas dañadas: muy pocas para medir bien el daño.
- El conteo en video aún no se valida contra un conteo manual de un video continuo.
- `px_por_mm` está sin calibrar: sin eso, el calibre en video no es confiable.

## Próximos pasos
1. Juntar 50 a 100 fotos propias de la recepción, con todas las manzanas etiquetadas, y fotos sin manzanas del mismo lugar.
2. Reentrenar con esas fotos y evaluar con los mismos criterios.
3. Validar el conteo en video contra un conteo manual.
4. Calibrar `px_por_mm` en la planta.

## Metodología CRISP-DM
| Etapa | Estado |
|---|---|
| Negocio | Hecho: [MODELO_NEGOCIO.md](MODELO_NEGOCIO.md) |
| Datos | Hecho: 2 datasets, fotos sin manzanas y etiquetas corregidas |
| Preparación | Hecho; pendiente: datos propios de la recepción |
| Modelamiento | YOLO de 2 clases (hecho); calificación con Random Forest / XGBoost (pendiente) |
| Evaluación | mAP, recall, error de conteo y F1 de daño (hecho) |
| Despliegue | App, web, ONNX y auditoría (hecho); modelos en S3 (pendiente) |

## Alcance y licencias
- No clasifica variedad, no calcula peso y no controla actuadores.
- El certificado es un informe visual: no reemplaza la inspección del SAG.
- YOLO (Ultralytics) es AGPL-3.0. Para cobrar por el servicio hace falta la licencia Enterprise, publicar el código o cambiar de detector.
- Datos: Public Domain (dataset 1), CC BY 4.0 (dataset 2 y COCO128) y licencia de Pexels. Créditos en `images/test/images/FUENTES*.md` y `data/01_raw/negativos/FUENTES.csv`.
