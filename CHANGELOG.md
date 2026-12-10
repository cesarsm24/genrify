# Changelog

Registro de lo que se va haciendo en Genrify, de lo más reciente a lo más antiguo. Sigue el formato de [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/). Cada merge a `main` cierra una versión.

Además de los cambios, se anotan las decisiones tomadas y los hallazgos que merece la pena contar en la presentación.

## [Sin publicar]

### Añadido
- `weights.py` con la versión reducida de los pesos entrenados, que guarda solo los tensores que difieren de los preentrenados. CNN14 congelada pasa de unos 300 MB a 83 KB por semilla, solo con el clasificador, y al cargarla se completa con los pesos de AudioSet de Zenodo. `genrify export` la genera y comprueba que, completada, es idéntica al original. Las tres semillas de `e5_frozen_all` dan exactamente las mismas probabilidades con las dos versiones.
- `uv run poe download-models` descarga de la release `modelos-v1` de GitHub las tres semillas reducidas de `e5_frozen_all`, comprueba su SHA-256 (`configs/models.yaml`) y baja CNN14 de Zenodo. Con ellas funcionan la demo y los notebooks 05 y 06 sin entrenar nada, y la celda de Colab de esos dos notebooks las descarga si no están en Drive.
- `uv run poe demo` abre la demo. Sin GTZAN en el disco la demo arranca igual y analiza audios propios, sin ejemplos ni juego, y calienta la red con unos segundos de ruido en lugar de con un ejemplo.
- Sección de la demo en el README con los pasos para probarla después de clonar el repositorio.
- E7: `explainability.py` con Grad-CAM (Selvaraju et al., 2017) y SHAP con el `GradientExplainer` de la librería shap (Lundberg y Lee, 2017). Los dos explican la puntuación de un género sobre el espectrograma de un trozo y sirven para las tres arquitecturas. CNN14 indica con `time_major` que sus mapas de activación tienen el tiempo antes que la frecuencia.
- Notebook 06 de E7, con sus parámetros en `configs/e7_explainability.yaml`, las figuras `e7_gradcam`, `e7_gradcam_errores`, `e7_shap` y `e7_comparacion` y la tabla `resultados/e7_shap_bandas.csv`. Las canciones que explica son de test y se eligen con las predicciones que guardó E6, así que E7 no toma ninguna decisión nueva con el test.
- La demo dibuja sobre el trozo elegido el mapa Grad-CAM del género que la red le asigna (RF3), con la capa y la opacidad de E7.
- Dos diapositivas de E7 en la presentación, con los mapas Grad-CAM de cada género y el reparto de la importancia SHAP por frecuencia.
- Resultados de E6 en `resultados/` (las tres filas de test de `resumen.csv` y `e5_frozen_all_s4{2,3,4}_test.csv`), el notebook 05 ejecutado con su conclusión y las figuras `e6_confusion` y `e6_roc`.
- Dos diapositivas de test en la presentación. La primera compara la accuracy y el F1 de test con la accuracy de validación. La segunda tiene el recall por canción de cada género en su color y las dos confusiones más frecuentes. Las cifras salen de `resumen.csv` y de los archivos de predicciones de test.
- `genrify evaluate` y `cli.evaluate`, que pasan unos pesos ya entrenados por una partición, añaden su fila a `resumen.csv` y guardan la probabilidad de cada género para cada canción. Rechazan pesos entrenados con otra configuración que la del YAML (`cli.load_trained`).
- Notebook 05 de E6, que evalúa en test las tres semillas de CNN14 congelada con las tres técnicas de E5. Compara test con validación y da las métricas por género, la matriz de confusión, las curvas ROC y las canciones que fallan las tres semillas. Se probó antes en local con E1 sobre validación, que reproduce sus cifras, sin abrir el test.
- Diapositiva de E5 en la presentación, con la accuracy de cada técnica sobre la banda de la red sin aumentos y la configuración elegida en tinta. La configuración elegida está en `configs/slides.yaml`.
- Presentación en HTML (`presentacion/slides.py` y `template.html`), un único archivo que funciona sin conexión con lienzo fijo de 1920 × 1080, Inter incrustada, separadores de sección con las barras del logo y avance paso a paso. Las gráficas de E1 a E4 se dibujan en SVG desde `resultados/resumen.csv` y la diapositiva del proceso se calcula con el modelo y la canción de `configs/slides.yaml`. Se regenera con `uv run poe slides`.
- Inter 4.1 en `docs/fuente/`, con su licencia SIL OFL 1.1. La demo y la presentación la incrustan, así que se ven igual sin conexión.
- `prediction.py`, que clasifica un audio cualquiera por tramos con el mismo espectrograma, corte y voto que la evaluación. Lee la configuración y la normalización del propio archivo de pesos, así que cambiar de modelo es cambiar de archivo.
- Demo de Gradio en `demo/` (`app.py` y `views.py`) con dos pestañas. La principal enseña el género de la canción, la probabilidad de cada género, el espectrograma con la franja del género de cada tramo y el detalle de un tramo. La de juego enfrenta al público con el modelo. Sigue la identidad visual, con fondo claro y letra grande para el proyector, y funciona sin conexión. Sus parámetros están en `configs/demo.yaml`. Mientras termina E5 usa la CNN propia de E1.
- E5: `data/augmentation.py` con recortes aleatorios, SpecAugment (Park et al., 2019) y mixup (Zhang et al., 2018), solo para los trozos de entrenamiento. La sección opcional `augmentation` de la configuración los activa, y sin ella nada cambia. El bucle de entrenamiento combina las dos etiquetas de cada trozo mezclado en la pérdida (`training.mixed_loss`).
- Cinco configuraciones de E5, cuatro sobre CNN14 congelada (`e5_frozen_crop`, `e5_frozen_spec_augment`, `e5_frozen_mixup`, `e5_frozen_all`) y una con ajuste fino (`e5_fine_tuned_all`).
- Parte de E5 en el notebook 04, con la figura `e5_aumentos` (un trozo con cada técnica), la tabla frente a la red sin data augmentation, las curvas `e5_curvas` y la elección de la configuración que pasa a E6. Se probó con resultados de E4 renombrados antes de entrenar.
- `environment.check_training_device` para el entrenamiento con un error claro si Colab no tiene GPU en la sesión. Antes empezaba en la CPU y avanzaba muy despacio sin avisar. Leer resultados y generar figuras sigue funcionando sin GPU.
- `environment.flush_drive` termina de subir a Drive lo pendiente y lo desmonta. El notebook 04 la llama en su última celda, para no perder pesos ni filas de `resumen.csv` al cerrar la sesión justo después de entrenar.
- E4: seis configuraciones que parten de `e3_cnn14_frozen.yaml` y cambian un solo valor, la tasa de aprendizaje (`e4_lr_00001`, `e4_lr_001`), la duración del trozo (`e4_chunk_5s`, `e4_chunk_10s`) y el dropout del embedding (`e4_dropout_02`, `e4_dropout_07`).
- Notebook `04_e4_e5_ajustes` con la parte de E4: tabla frente a la configuración de partida, figuras `e4_ajustes` y `e4_curvas`, elección de la configuración y conclusión. Una variante solo sustituye a la de partida si su media la supera por más de la desviación típica combinada de las dos. Se probó con resultados inventados antes de entrenar.
- `model_params.dropout` en CNN14 para el dropout del embedding, con 0,5 por defecto, el del código original. Las configuraciones de E3 no cambian.
- E3: `models/cnn14.py` con CNN14 de PANNs (Kong et al., 2020), congelada o con ajuste fino, y `configs/e3_cnn14_frozen.yaml` y `configs/e3_cnn14_fine_tuned.yaml`. La arquitectura se reescribe a partir del código original (MIT) con los mismos nombres de capa, y los pesos de AudioSet (`Cnn14_mAP=0.431.pth`, CC BY 4.0) se descargan de Zenodo a `modelos/preentrenados/` y se comprueban con su MD5.
- Claves opcionales del espectrograma `reference`, `pad_mode` y `normalize`, para reproducir la entrada de CNN14. Las configuraciones que no las usan no cambian, ni sus carpetas de caché ni sus pesos entrenados.
- `environment.use_local_cache` copia en Colab la caché de espectrogramas de Drive al disco local de la máquina y la usa desde allí (`GENRIFY_CACHE`, `paths.cache_root`). La celda de Colab de los notebooks la llama después de preparar los espectrogramas.
- Notebook `03_e2_e3_transfer` con E2 y E3 frente a E1: parámetros entrenables, resultados por semilla y su media, curvas medias, recall por género, matriz de confusión de la mejor variante y conclusión. Figuras `e2_e3_curvas`, `e2_e3_recall_genero` y `e2_e3_confusion`, que sustituyen a las de E2 solo.
- E2: `models/resnet.py` con ResNet-18 de ImageNet, congelada o con ajuste fino, y `configs/e2_resnet_frozen.yaml` y `configs/e2_resnet_fine_tuned.yaml`. Los pesos de ImageNet se descargan de torchvision con comprobación de hash a `modelos/preentrenados/` (`paths.pretrained_dir`).
- El optimizador recibe solo los pesos que se entrenan.
- Descarga reproducible de GTZAN con `uv run poe download-data`, desde la copia de Hugging Face fijada a una revisión y comprobada con SHA-256 (`data/download.py`).
- `paths.py` con las rutas del proyecto y `GENRIFY_STORAGE` para llevar datos y modelos a Drive en Colab.
- `data/gtzan.py` con la lista de géneros y la lectura de la división (`read_split`, `label_of`). `read_split` quita por defecto el fragmento dañado `jazz.00054.wav` (`CORRUPT_CLIPS`).
- `config.py` (carga de YAML con herencia de `base.yaml`), `seeds.py` (semillas y DataLoader determinista) y `environment.py` (Colab y elección de CUDA, MPS o CPU).
- E1: `models/simple_cnn.py` (cuatro bloques convolucionales, pooling global y dropout), `training.py` (AdamW, label smoothing, decaimiento coseno y parada temprana), `evaluation.py` (voto por canción, accuracy, F1 macro y matriz de confusión) y la orden `uv run genrify train`, con `configs/e1_simple_cnn.yaml`.
- Notebook `01_datos` con la comprobación de la descarga, la división y espectrogramas por género. Figuras `datos_particiones` y `datos_espectrogramas`.
- Celda de preparación de Colab al principio de los notebooks. `resultados/` y `figuras/` siguen a `GENRIFY_STORAGE` para no perderse en Colab.
- Las configuraciones se buscan también desde la raíz del repositorio, así `configs/e1_simple_cnn.yaml` funciona igual desde `notebooks/` que desde la terminal.
- `cli.is_trained` compara la configuración guardada con los pesos y la del YAML, para que los notebooks solo entrenen cuando faltan resultados o la configuración ha cambiado.
- Los notebooks llevan en el nombre los experimentos que recogen (`02_e1_cnn_cero`, `03_e2_e3_transfer`, `04_e4_e5_ajustes`, `05_e6_e8_evaluacion` y `06_e7_explicabilidad`).
- Versiones de Python admitidas: 3.12 (local) y 3.13 (Google Colab). La CI prueba las dos en macOS, Linux y Windows.
- La celda de Colab muestra los mensajes de progreso de `logging`.
- En Colab el comprimido de GTZAN se descarga en el disco local (`GENRIFY_DOWNLOADS`) y solo los audios descomprimidos pasan a Drive.
- Regla `ERA` de ruff contra el código comentado.
- Carga de datos: `data/audio.py`, `data/spectrogram.py` y `data/dataset.py`, con caché de espectrogramas en `datos/cache/` y la tarea `uv run poe prepare-data`.
- División filtrada de Kereliuk, Sturm y Larsen (2015) en `configs/particiones/gtzan_filtrada/` (443, 197 y 290 fragmentos).
- `configs/base.yaml` con las claves comunes de audio, espectrograma, carga de datos, semilla y dispositivo, fijadas por `tests/test_configs.py`.
- Identidad visual: logo en cuatro versiones (`docs/logo/`), un color fijo por género validado para daltonismo, tinta de marca, escalas para mapas de calor y tipografía. Documentada en `docs/identidad_visual.md` y `docs/identidad_visual.html`.
- `src/genrify/figures.py` con el estilo común de matplotlib y `src/genrify/tables.py` para generar tablas Markdown y LaTeX desde los CSV, con sus tests.
- Plantilla de la memoria en `memoria/estilo.tex`, a partir de la de la Práctica 1, con los colores del proyecto, el logotipo actual de la UEx y metadatos del PDF completos.
- Ejemplo de memoria, figuras, tablas y CSV con datos inventados en `docs/ejemplos/`.
- Cabecera común en cada archivo `.py` (proyecto, asignatura, autor, curso y licencia) y regla de nombres de archivo en minúsculas con guion bajo, comprobadas por tests.
- Documentación de instalación en macOS, Linux, Windows y Colab, de uso, glosario y créditos en `docs/`.
- Ficha de datos de GTZAN y ficha del modelo en `docs/`.
- Columnas `config` y `commit` en `resultados/resumen.csv`, para saber de dónde sale cada cifra.
- Licencia MIT.
- Tareas de poethepoet (`install`, `lint`, `format`, `test` y `check`), iguales en los tres sistemas.
- PyTorch con CUDA en Windows desde el índice oficial de PyTorch. En macOS y Linux se usa la versión de PyPI.
- `.gitattributes` para mantener finales de línea LF también en Windows.
- Tests de la CI en Ubuntu, macOS y Windows.
- Hooks de pre-commit con ruff, bloqueo de archivos grandes y de commits directos a `main`.
- `.python-version` (Python 3.12) y `.editorconfig`.
- Estructura del código documentada en `src/genrify/README.md`, preparada para funcionar igual en local y en Colab.
- Lint y formato con ruff, configurados en `pyproject.toml`.
- Tests con pytest en `tests/`, con una primera prueba del paquete.
- Integración continua con GitHub Actions, que pasa ruff y pytest en cada push a `main` y `develop`.
- `AGENTS.md` con las normas de trabajo para cualquier agente de IA. `CLAUDE.md` lo importa.
- `SPEC.md` con los requisitos, los experimentos E1 a E8 y sus criterios de terminado.
- Este `CHANGELOG.md` y un `README.md` en cada carpeta.

### Cambiado
- El notebook 05 pasa a llamarse `05_e6_evaluacion`, sin E8. La diapositiva del mapa queda en siete experimentos.
- El pie de las diapositivas deja solo el número, a 46 px. Salen el icono y el nombre de la sección.
- Letra más grande en la presentación para el proyector, con títulos a 84 px y textos a 46 px, y márgenes de 120 px a los lados, 90 px arriba y 110 px abajo. El número de diapositiva queda a 64 px del borde, para que nada se pierda si el proyector recorta en torno a un 5 % por lado. La portada pierde la franja de colores y lleva el logo, el título, el nombre, la asignatura, la fecha y los logos de la UEx y la EPCC.
- La demo usa los pesos de la configuración elegida, CNN14 congelada con las tres técnicas de E5 y semilla 42.
- Los espectrogramas de la demo usan los mismos percentiles de color que la presentación (`figures.SPECTROGRAM_PERCENTILES`). Con CNN14, en dB absolutos, la escala completa dejaba la música en un solo tono por culpa de las bandas vacías por encima de 11.025 Hz.
- «Trozo» en todo el repositorio, en lugar de alternarlo con «tramo».
- Revisión de comentarios, docstrings y textos de los notebooks 01 a 05, de `configs/` y del código. Se corrigen cifras que no cuadraban (las 129 columnas de un trozo en `base.yaml`, el rango de 4 puntos en la conclusión de E1, los bloques de rock de E6), frases que decían que `genrify train` entrena solo las semillas pendientes y restos de segunda persona y de dos puntos explicativos.
- La gráfica de E4 de la presentación tenía como descripción accesible el último valor de su panel en lugar de la descripción de la gráfica.
- Las cifras grandes de la presentación no se parten en dos líneas, y las de porcentaje van a 136 px para que quepan tres por fila.
- E6 ya no aparece como pendiente en el mapa de experimentos, y su caja discontinua se sustituye por las dos diapositivas de test.
- El notebook 04 filtra la partición de validación al resumir `resumen.csv`, que a partir de E6 tiene también filas de test.
- `tables.percentage` redondea la mitad hacia arriba tras recortar a seis decimales. La media de tres semillas con cuatro decimales cae a menudo justo en la mitad, y en coma flotante salía 76,6 % en el Mac y 76,7 % en Colab para la misma media.
- `test_patience_stops_early_only_when_set` fija la estadística de la normalización por lotes. Con tasa de aprendizaje cero esa estadística seguía cambiando, y el test dependía del orden en que se ejecutaban los demás.
- El mensaje de inicio de cada entrenamiento dice qué configuración y semilla empiezan (`e4_lr_001, semilla 44`), además del entorno.
- El historial por época guarda la tasa de aprendizaje con cuatro cifras significativas (`cli.save_history`). Con cuatro decimales las de 0,0001 o menos salían como 0.0000. Los historiales ya guardados no cambian.
- `environment.use_local_cache` acepta `folders` para copiar a Colab solo las carpetas de caché que usa el notebook. El notebook 04 copia solo la de CNN14, que comparten todas las variantes de E4.
- `notebooks/README.md` explica cómo repartir un notebook entre local y Colab. Antes de abrirlo en Colab se suben a Drive los pesos y `resultados/` ya entrenados en local, y al volver se añaden las filas nuevas de `resumen.csv` al archivo local sin sustituirlo. Los notebooks 02 y 03 tienen enlace para abrirlos en Colab.
- Cada configuración se entrena con tres semillas (`seeds: [42, 43, 44]` en `base.yaml`). `genrify train` entrena todas o solo la de `--seed`, los pesos y el historial llevan la semilla en el nombre (`e1_simple_cnn_s42`), `resumen.csv` guarda una fila por semilla y `tables.seed_summary` las resume en media y desviación típica. `cli.pending_seeds` dice qué semillas faltan por entrenar.
- La columna `commit` de `resumen.csv` no se marca como `-dirty` por cambios en `resultados/` y `figuras/`, que escribe el propio entrenamiento.
- Las tablas escriben la media y la desviación típica juntas (69,0 ± 1,2 %), con la negrita según la media.
- La pérdida de entrenamiento se registra sin label smoothing, igual que la de validación, para que las curvas midan lo mismo. Se sigue optimizando con label smoothing.
- `training.epochs` pasa de 40 a 30, para que el decaimiento coseno llegue casi a cero al final.
- Sin corte anticipado (`training.patience: null`). Se entrenan las 30 épocas y se guardan los pesos de la mejor en validación. La parada temprana sigue disponible con un valor de `patience`.
- Las métricas se nombran como en las diapositivas de la asignatura (accuracy, precision, recall y F1). Lo que se llamaba «precisión por género» era el recall y la figura pasa a ser `e1_recall_genero`. También en `SPEC.md`, el glosario y los ejemplos.
- Notebook `02_e1_cnn_cero` con las tres semillas. Figuras `e1_curvas`, `e1_semillas` (variación entre semillas), `e1_recall_genero` y `e1_confusion`.

### Resultados y hallazgos
- E7 (Grad-CAM, semilla 42): en un trozo de cada género, CNN14 se fija en momentos concretos, franjas verticales estrechas que coinciden con golpes y ataques de notas. El mapa sale del cuarto bloque, con cuatro bandas de frecuencia y un dieciseisavo de las columnas, así que marca bien el momento y poco la frecuencia. El último bloque solo conserva dos bandas.
- E7 (SHAP, 50 trozos de test): el rango de 50 a 250 Hz es el de más importancia en los diez géneros, con entre el 28 y el 45 % del total. Hip-hop (45 %), disco (42 %), clásica (41 %) y reggae (39 %) son los que más dependen de él. Blues, country y jazz reparten la importancia de forma casi uniforme, entre el 21 y el 29 % por rango.
- En las canciones de rock que van a blues, los mapas Grad-CAM hacia blues y hacia rock señalan momentos distintos del mismo trozo. La red encuentra indicios de los dos géneros y los de blues pesan más, con una probabilidad de blues de 0,29 a 0,43 frente a 0,10 a 0,18 de rock.
- E6 (test, tres semillas): CNN14 congelada con las tres técnicas de E5 obtiene un 80,7 ± 0,7 % de accuracy por canción y un F1 macro de 80,2 ± 0,8 %, dos puntos más que en validación (78,7 ± 0,0 %). La diferencia es menor que el error de muestreo de una accuracy con 290 canciones, unos 2,3 puntos, así que no se ve el sesgo optimista de elegir la mejor época en validación.
- En test, clásica acierta las 31 canciones con las tres semillas y jazz falla dos canciones en total. Rock es el género más difícil, con un 43,8 % de recall y un F1 de 55,1 ± 2,7 %. Se va a blues en un 22,9 % de los casos y a metal en un 11,5 %. El pop se va a disco en un 18,9 %. Blues y disco tienen un recall del 93 % y una precision del 70 %, porque reciben muchas canciones de otros géneros.
- El AUC de las curvas ROC va de 0,925 en rock a 1,000 en clásica. Rock ordena bien sus canciones frente al resto, pero su probabilidad rara vez es la más alta.
- 49 canciones de test fallan con las tres semillas y 41 de ellas reciben de las tres el mismo género equivocado. Con CNN14 congelada las tres semillas comparten el embedding, así que estos errores vienen de lo que extrae CNN14 y no del azar del entrenamiento. Dieciséis son de rock, la mitad de las de test, y aparecen en bloques de números seguidos. Son las primeras candidatas para Grad-CAM en E7.
- E5 (data augmentation sobre CNN14, tres semillas): pasa a E6 CNN14 congelada con las tres técnicas juntas, con un 78,7 ± 0,0 % de accuracy por canción en validación y un F1 macro de 77,9 ± 0,4 %. Supera a la red sin aumentos en 0,85 puntos frente a un umbral de 0,77 y es la única de E5 que pasa la regla de E4. La ganancia equivale a menos de dos canciones de 197. Lo que más cambia es la estabilidad, porque las tres semillas dan la misma cifra.
- Por separado ninguna técnica llega al umbral. SpecAugment se queda más cerca (78,5 ± 0,3 %, 0,68 puntos frente a 0,83), el recorte aleatorio llega a un 78,3 ± 0,6 % y mixup se queda en un 77,7 ± 0,5 %.
- La accuracy de entrenamiento por trozo, medida sobre los trozos ya aumentados, baja del 83,4 % sin aumentos al 76,0 % con SpecAugment, al 62,2 % con mixup y al 55,5 % con las tres. La validación no baja con ninguna. La red congelada apenas sobreajusta, así que la data augmentation tiene poco que corregir.
- Con ajuste fino las tres técnicas bajan la accuracy de entrenamiento del 100 % al 74,0 % y suben la validación de un 76,1 ± 1,0 % a un 76,7 ± 0,9 %, lejos del umbral de 1,35. El ajuste fino sigue por debajo de la red congelada.
- E5 se repartió entre dos cuentas de Colab al agotarse el cupo de GPU. La segunda recibió una copia de `resultados/` y entrenó solo las configuraciones que faltaban. Cada época tarda unos 31 s congelada y 81 s con ajuste fino en una Tesla T4.
- E4 (CNN14 congelada, un factor cada vez, tres semillas): ninguna variante supera a la configuración de E3 por más de la desviación típica combinada, así que se mantiene la de E3 (77,8 ± 0,8 %) y no se entrena ninguna combinación. La regla se fijó antes de entrenar.
- La tasa de aprendizaje es el único factor con un efecto claro, y solo cuando baja. Con 0,0001 la red llega a un 75,0 ± 0,3 %, 2,9 puntos menos, porque el decaimiento coseno reduce la tasa antes de que termine de converger. Con 0,01 llega a un 78,5 ± 0,8 %, con una curva de validación el doble de inestable y la mejor época al final, cuando la tasa ya ha bajado a 0,001 o menos.
- Los trozos de 5 s (78,5 ± 0,8 %) y de 10 s (77,5 ± 0,6 %) mejoran la accuracy por trozo, del 70,5 % al 72,8 y al 73,4 % en las cinco últimas épocas, pero casi no cambian la accuracy por canción. Con 10 s cada época tarda 28 s en lugar de 34.
- El dropout de 0,2 da la media más alta de E4, un 78,9 ± 0,8 % y un F1 macro de 78,2 ± 0,9 %. Su ganancia de 1,0 puntos se queda a menos de una décima del umbral de 1,1. Con 0,7 baja a un 77,3 ± 0,8 %.
- El dropout de 0,2 y los trozos de 5 s mejoran a la partida en la mejor época y en la media de las cinco últimas (77,2 y 77,5 %, frente al 76,7 %), siempre por menos de un punto. Quedan anotados como los cambios que conviene probar si se ajusta la configuración final.
- E3 congelada (CNN14 de AudioSet, solo se entrena la capa nueva, 20.490 de 79,7 millones de parámetros): 77,8 ± 0,8 % de accuracy por canción en validación y F1 macro de 77,4 ± 0,8 %. Es el mejor resultado hasta ahora, 8,9 puntos por encima del ajuste fino de E2 y 9,3 por encima de E1. Transferir desde sonidos funciona mucho mejor que desde fotos.
- E3 congelada es estable. En la primera época ya llega al 73,4 % de media en validación, en las cinco últimas promedia un 76,7 % y la accuracy de entrenamiento por trozo se queda en torno al 83 %. Elegir la mejor época suma 1,1 puntos, frente a unos 3 en E1.
- E3 con ajuste fino (todas las capas, tasa de aprendizaje 0,0001): 76,1 ± 1,0 % y F1 macro de 75,7 ± 0,8 %, por debajo de la variante congelada. Sobreajusta desde la primera época. La mejor época es la 1 en dos semillas y la 6 en la tercera, la accuracy de entrenamiento llega casi al 100 % y en las cinco últimas épocas la validación baja al 71,2 %. Al revés que en E2, donde el ajuste fino ganaba a la red congelada.
- Por géneros, CNN14 congelada mejora sobre todo jazz (90 %, frente al 76 % de E1), blues (78 %, frente al 55 %) y pop (77 %, frente al 51 %), y acierta todas las canciones de clásica, hip-hop y metal. Rock (51 %) y country (43 %) siguen siendo los más difíciles, y reggae se clasifica como hip-hop en un 29 % de los casos.
- El artículo de PANNs da entre un 82,7 y un 85,8 % sin ajuste fino y un 91,5 % con él en GTZAN, con validación cruzada de 10 particiones sobre el conjunto sin filtrar. No es comparable con la división filtrada de este proyecto.
- En Colab, con una Tesla T4, cada época de CNN14 tarda unos 34 s congelada y unos 80 s con ajuste fino.
- El espectrograma de E3 calculado con librosa reproduce el de torchlibrosa del código original de PANNs. En 10 fragmentos de validación, uno por género, la mayor diferencia es de 0,0017 dB, con valores entre -100 y 26 dB.
- CNN14 de genrify reproduce la clase `Cnn14` original de PANNs de la onda a la salida, con los pesos de AudioSet y en modo evaluación. En 10 fragmentos de validación completos, uno por género, el embedding de 2.048 valores difiere como mucho en 4,5 × 10⁻⁶ (valores de hasta 4,4), la similitud coseno es 1,000000 en todos y las probabilidades de las 527 clases de AudioSet difieren como mucho en 1,2 × 10⁻⁶, con las mismas cinco clases más probables. La comprobación se hizo una sola vez con el código original y torchlibrosa fuera del proyecto, que no pasa a ser dependencia.
- E2 con ajuste fino (ResNet-18 de ImageNet, todas las capas con tasa de aprendizaje 0,0001): 68,9 ± 1,6 % de accuracy por canción en validación y F1 macro de 67,9 ± 1,8 %. Supera a E1 en 0,4 puntos, menos que la desviación entre semillas, así que las dos quedan empatadas. Es el mejor resultado hasta ahora.
- Partir de ImageNet acelera el aprendizaje, pero no mejora el resultado final. En la primera época el ajuste fino ya llega al 61,6 % en validación, frente al 48,4 % de E1. Hacia la época 17 las tres curvas se juntan entre el 63 y el 66 %, y en las cinco últimas épocas el ajuste fino promedia un 65,7 %, E1 un 65,3 % y la variante congelada un 63,9 %.
- El ajuste fino sobreajusta antes que E1. La accuracy de entrenamiento por trozo supera el 99 % desde la época 3, frente a la 13 o 14 de E1, y al final la pérdida de validación es doce veces la de entrenamiento (1,18 frente a 0,10).
- Por géneros, el ajuste fino es el que mejor reconoce pop (74 %, frente al 51 % de E1), disco (92 %) y hip-hop (100 %). Country sube del 22 al 41 %, pero un 35 % de sus canciones se siguen clasificando como pop. Rock baja del 53 al 38 %, y blues y reggae se quedan en el 49 %, por debajo de E1.
- En Colab, con la caché en el disco local, cada época del ajuste fino tarda unos 16 s en una Tesla T4 y las tres semillas, unos 25 minutos.
- E2 congelada (ResNet-18 de ImageNet, solo se entrena la capa nueva, 5.130 de 11,2 millones de parámetros): 66,5 ± 1,3 % de accuracy por canción en validación y F1 macro de 64,9 ± 1,3 %, dos puntos por debajo de E1. Cada época tarda unos 35 s en el Mac sin otras aplicaciones abiertas.
- La red congelada no sobreajusta, pero se queda corta. La accuracy de entrenamiento por trozo se estanca en torno al 76 %, frente a más del 99 % de E1. En validación empieza más alta que E1 (63 % de media en la época 2, frente al 49 %) y termina al mismo nivel o algo por debajo.
- Las características de fotos ayudan con unos géneros y perjudican a otros. Respecto a E1, country pasa del 22 al 43 % de recall, blues del 55 al 65 % y pop del 51 al 59 %. Rock baja del 53 al 26 %, reggae del 59 al 43 % y jazz del 76 al 65 %. Country se confunde sobre todo con pop (35 %) y rock con disco (24 %).
- Las semillas 43 y 44 de E2 congelada se reentrenaron con el árbol de trabajo limpio y dieron un historial idéntico época a época, salvo los segundos. Se confirma de nuevo que el entrenamiento se repite exactamente en MPS.
- E1 (CNN desde cero): 68,5 ± 2,2 % de accuracy por canción en validación y F1 macro de 67,3 ± 2,3 %, con tres semillas de 30 épocas. Cada semilla tarda unos 26 minutos en el Mac (MPS).
- Sobreajuste fuerte. La accuracy de entrenamiento por trozo supera el 99 % desde la época 13 o 14 y la de validación se queda en torno al 62 %. Al final, la pérdida de validación es unas nueve veces la de entrenamiento. Motiva el transfer learning (E2 y E3) y la data augmentation (E5).
- La validación es ruidosa. Con la tasa de aprendizaje alta, la accuracy por canción cambia hasta 21 puntos entre épocas seguidas. Influyen la validación pequeña (197 canciones, medio punto cada una) y el sobreajuste a los 442 fragmentos de entrenamiento. En las cinco últimas épocas los cambios no pasan de 5 puntos y la media es del 65,3 %, así que la selección de la mejor época añade unos 3 puntos de sesgo. El test, usado una sola vez, da la estimación sin sesgo.
- Con la misma semilla el entrenamiento se repite exactamente en MPS. Las épocas comunes a dos ejecuciones de la semilla 42 dieron cifras idénticas.
- Clásica, metal y hip-hop superan el 94 % de recall y disco llega al 86 %. Country es el más difícil (22 %) y se confunde sobre todo con rock (33 %), disco (22 %) y jazz (17 %). Rock recibe también parte de blues y de pop y es el género cuyo recall más varía entre semillas (53 ± 28 %).

### Decisiones
- La demo no se publica en Hugging Face Spaces. El despliegue es la propia app en local, con los pesos entrenados en una release de GitHub. Así no se suben audios de GTZAN, que no tiene licencia explícita, a un sitio público.
- E8 (ensemble del Tema 5) se descarta. Era opcional y el tiempo que queda va a la demo, la documentación y la presentación. Sale del SPEC, del README y de la presentación.
- E5 usa los valores de SpecAugment y mixup del código original de PANNs, con los que se preentrenó CNN14 (dos franjas de hasta 64 columnas, dos de hasta 8 bandas y alfa 1). Las franjas se tapan con la media del trozo, porque se aplican antes de la red sobre dB absolutos y no después de normalizar cada banda como en el original.
- E5 prueba cada técnica sola sobre CNN14 congelada y las tres juntas también con ajuste fino, que en E3 sobreajustaba. No se prueban las técnicas por separado con ajuste fino porque cada semilla tarda unos 40 minutos en una Tesla T4.
- Con mixup, la accuracy de entrenamiento por trozo se mide frente a las dos etiquetas mezcladas, ponderadas con la proporción de la mezcla.
- E5 parte de la configuración de E3 congelada sin cambios, la que mantiene E4. Ninguna variante congelada pasa del 88 % de accuracy de entrenamiento por trozo, así que la data augmentation tiene más margen en el ajuste fino.
- E4 se entrenó en Colab con dos sesiones. Cuando una sesión se corta, la semilla a medias se vuelve a entrenar desde cero y da exactamente las mismas cifras época a época, porque el entrenamiento es determinista.
- CNN14 congelada es la configuración de partida de E4. El ajuste fino de CNN14 se deja con la misma receta que el de E2 (tasa de aprendizaje diez veces menor) para que E2 y E3 sean comparables. E4 estudia la variante congelada, así que no se prueban otras tasas para el ajuste fino ni descongelar solo los últimos bloques.
- E3 se entrena en Colab, con CUDA en una Tesla T4, y el notebook 03 se ejecuta allí entero porque los pesos de CNN14 (unos 320 MB por semilla) no caben en el disco del Mac. Para ello se suben a Drive los resultados y pesos de E1 y E2 entrenados en local.
- E3 usa la entrada de CNN14 y no la de E1 y E2. Son 32 kHz, ventana de 1.024 y salto de 320, 64 bandas entre 50 y 14.000 Hz y escala absoluta en dB sin recorte. Su primera capa normaliza exactamente 64 bandas con la estadística de AudioSet, así que con el espectrograma de E1 se perdería buena parte de lo aprendido. Por la misma razón no se normaliza con la estadística de entrenamiento.
- El espectrograma de CNN14 se calcula con librosa y se guarda en la caché, en lugar de hacerlo dentro de la red con torchlibrosa. Así no se añade una dependencia y el cálculo se hace una sola vez.
- CNN14 se entrena sin el SpecAugment ni el mixup que su código original aplica con AudioSet, para que E3 se entrene igual que E1 y E2. La data augmentation se estudia en E5.
- En la CNN14 congelada solo se entrena el clasificador nuevo, de 2.048 entradas, y la normalización por lotes y el dropout interno quedan en modo evaluación. El dropout del embedding sigue activo, como el del clasificador de la ResNet congelada.
- En Colab se entrena leyendo la caché de espectrogramas desde el disco local y no desde Drive. En la primera prueba del ajuste fino de E2, con la caché en Drive, cada época tardó unos 58 s y el entrenamiento se quedó parado sin error después de la quinta.
- El ajuste fino de E2 se entrena en Colab, con CUDA en una Tesla T4. En el Mac cada época tarda unos 200 s y las tres semillas llevarían unas cinco horas. Las tres semillas de una configuración se entrenan en el mismo dispositivo: E1 y E2 congelada en MPS, y el ajuste fino en CUDA.
- E2 usa la misma entrada que E1, el espectrograma normalizado con la media y la desviación de entrenamiento, repetido en los tres canales que espera ResNet y sin reescalar a 224 x 224. Así solo cambia el modelo entre experimentos. No se usa la normalización de ImageNet porque un espectrograma no tiene los colores de una foto.
- En la ResNet congelada la normalización por lotes queda en modo evaluación durante el entrenamiento, para que no cambie sus medias con los espectrogramas aunque sus pesos estén fijos.
- El ajuste fino usa una tasa de aprendizaje de 0,0001, diez veces menor que la de base, para no destruir los pesos de ImageNet. Las diapositivas de la asignatura no tratan el transfer learning, así que es un valor de partida habitual y E4 estudia la tasa sobre el mejor modelo.
- En el Mac, una época de la ResNet congelada tarda unos 28 s de entrenamiento y una de ajuste fino unos 166 s.
- Se deja de admitir Python 3.11, que nadie usa y no se probaba. Cada versión declarada en `pyproject.toml` tiene su prueba en la CI.
- Los espectrogramas se leen del disco trozo a trozo (mmap) en lugar de cargarse enteros, para respetar los 8 GB de RAM del equipo de trabajo.
- Cada configuración se entrena con tres semillas y se presenta la media y la desviación típica, como la validación cruzada de las diapositivas. Con 197 canciones en validación, una sola ejecución varía varios puntos por azar y no distingue una mejora real del ruido.
- El test se pasa a los modelos de las tres semillas de la configuración elegida, para no volver a elegir la mejor semilla. La demo usa el modelo de la primera semilla.
- No se corta el entrenamiento antes de tiempo. Con paciencia 10, la semilla 44 de E1 tuvo un pico casual del 65 % en la época 6, paró en la 16 con la tasa de aprendizaje aún a la mitad y no llegó a la fase final, en la que las semillas 42 y 43 se estabilizaron entre el 63 y el 68 %. Entrenando todas las épocas, las tres semillas siguen el mismo programa y son comparables.
- La mejor época se elige por la accuracy por canción en validación, que es la tarea real, y los empates se deshacen con la pérdida.
- El espectrograma se calcula sobre el fragmento completo y se corta después en trozos de columnas. Todos los trozos de un fragmento comparten la referencia de 0 dB y el cálculo se hace una sola vez.
- La normalización usa solo la estadística de entrenamiento, para que validación y test no influyan en el entrenamiento.
- Se usa la división filtrada de Kereliuk, Sturm y Larsen (2015) en lugar de una aleatoria. Separa artistas entre particiones y quita réplicas, así que la accuracy no sale inflada y se puede comparar con trabajos que usan la misma división.
- GTZAN se descarga de Hugging Face (`marsyas/gtzan`) y no de Kaggle. El audio es el mismo, pero no hace falta cuenta, ocupa menos (solo audio) y permite una descarga automática y reproducible, también en Colab.
- Dataset GTZAN con división filtrada y por canción. FMA y otros géneros quedan fuera del alcance.
- Comparación de una CNN propia, ResNet-18 (ImageNet) y CNN14 (AudioSet).
- Ramas `main` (estable) y `develop` (trabajo diario). No se hace merge a `main` hasta el final.
- El ensemble del Tema 5 (E8) pasa a ser opcional y solo se hace si da tiempo.
- Se entrena primero en el Mac y Colab se reserva para lo que vaya lento. El código funciona igual en los dos.
- En el código, nada de segunda persona del singular, emoticonos ni mensajes llamativos.
- poethepoet en lugar de un Makefile, para que los mismos comandos funcionen en Windows.
- Código en inglés (módulos, funciones, variables, columnas de los CSV y comandos) y comentarios, docstrings y documentación en español.
- El logo parte de una propuesta generada con ChatGPT y se redibuja en vectorial con los colores exactos de la paleta.
- Las tablas de la memoria mantienen el aspecto de la Práctica 1, con la cabecera en tinta.

### A estudiar
- Demo con selector de modelo (CNN propia, ResNet-18 congelada y ajustada, CNN14 y, si existe, el ensemble), con el mejor por defecto y sus métricas de validación al lado, y un modo que compare las probabilidades de todos los modelos para la misma canción. Se decide al llegar a la demo. Hay que tener en cuenta que el test solo se usa con el modelo final, el tamaño de los pesos de CNN14 (unos 300 MB) y el límite de 10 s por canción de RNF4.

## [0.1.0] - 2026-12-06

### Añadido
- Estructura inicial del proyecto, `README.md`, `.gitignore` y entorno con uv (`pyproject.toml`, `uv.lock`).
