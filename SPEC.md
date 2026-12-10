# SPEC de Genrify

Qué hay que construir y cuándo está terminada cada pieza. Si cambia algo de este documento, el cambio se anota en el `CHANGELOG.md`.

## 1. Objetivo

Clasificar el género musical de una canción con redes convolucionales sobre espectrogramas, comparar varias arquitecturas con y sin transfer learning, explicar en qué se fija la red y ofrecerlo en una app que se pueda usar en directo.

## 2. Alcance

**Dentro**
- Dataset GTZAN, con sus 10 géneros.
- Una CNN propia desde cero, ResNet-18 preentrenada con ImageNet y CNN14 preentrenada con AudioSet.
- Estudio de hiperparámetros y de data augmentation.
- Análisis de errores, Grad-CAM y SHAP.
- App en Gradio publicada en Hugging Face Spaces.

**Opcional, si da tiempo**
- Ensemble de las mejores redes (E8), como extra del Tema 5.

**Fuera**
- Otros datasets (FMA, MTG-Jamendo) y géneros que GTZAN no tiene, como reggaetón o electrónica. En la demo solo se comenta qué responde la red con ellos.
- Clasificación multietiqueta o por subgéneros.
- Separación de pistas o detección de música generada por IA.

## 3. Requisitos funcionales

| ID | Requisito |
|---|---|
| RF1 | Dado un archivo de audio (WAV o MP3), el sistema devuelve el género más probable y la probabilidad de cada uno de los 10 géneros |
| RF2 | El sistema da el género de cada trozo de la canción, además del global |
| RF3 | Para cualquier trozo se puede ver el mapa Grad-CAM sobre su espectrograma |
| RF4 | La app permite subir una canción o elegir un ejemplo incluido |
| RF5 | La app tiene un modo de juego en el que la clase vota el género antes de ver la respuesta de la red |

## 4. Requisitos no funcionales

| ID | Requisito |
|---|---|
| RNF1 | Los resultados se repiten con la misma semilla |
| RNF2 | Cada experimento se lanza desde un archivo de `configs/` sin tocar el código |
| RNF3 | El mismo código funciona sin cambios en macOS, Linux, Windows y Google Colab, y el entrenamiento cabe en una sesión de Colab |
| RNF4 | La inferencia de una canción de 30 s tarda menos de 10 s en el Mac |
| RNF5 | La demo funciona sin conexión con los ejemplos incluidos |
| RNF6 | Datos, espectrogramas y pesos quedan fuera de git |
| RNF7 | El código pasa ruff (estilo y errores) y los tests de pytest en GitHub Actions, en Ubuntu, macOS y Windows |
| RNF8 | Figuras, tablas, memoria, diapositivas y demo siguen la identidad visual de `docs/identidad_visual.md` |

## 5. Datos

- **Origen.** GTZAN, 1.000 fragmentos de 30 s en WAV mono a 22.050 Hz, 100 por género. Antes de usarlos se comprueban estas cifras y la fuente de descarga.
- **División.** Filtrada y por canción, para que ningún fragmento repetido ni ningún artista aparezca en dos particiones. Entrenamiento, validación y test. La referencia exacta de la división se verifica antes de usarla.
- **Trozos.** Cada fragmento se corta en trozos con solape. Todos los trozos de un fragmento van a la misma partición.
- **Espectrograma.** Mel en escala logarítmica. Los parámetros (número de bandas, ventana, salto, frecuencia de muestreo) se fijan en `configs/` y se documentan en `notebooks/01_datos`.
- **CNN14** trabaja a 32 kHz con su propio cálculo del espectrograma, así que su entrada se remuestrea.

**Terminado cuando** existe una división fija guardada en el repositorio, un notebook que la explica con una figura de un espectrograma por género, y los espectrogramas están calculados y guardados en Drive.

## 6. Experimentos

Cada experimento produce una tabla en `resultados/` y al menos una figura en `figuras/`. Se compara siempre en validación. El test se usa una sola vez al final.

| ID | Experimento | Pregunta | Terminado cuando hay |
|---|---|---|---|
| E1 | CNN propia desde cero | ¿Cuánto se acierta sin ayuda? | Accuracy en validación y curvas de aprendizaje |
| E2 | ResNet-18 de ImageNet, congelada frente a ajuste fino | ¿Sirve lo aprendido con fotos? ¿Cuánto reentrenar? | Tabla comparativa de las dos variantes y sus curvas |
| E3 | CNN14 de AudioSet | ¿Es mejor transferir desde sonidos? | Fila en la tabla comparativa general |
| E4 | Hiperparámetros sobre el mejor modelo | ¿Qué configuración funciona mejor? | Tabla con tasa de aprendizaje, duración del trozo y dropout |
| E5 | Con y sin data augmentation | ¿Cuánto ayuda? | Comparación de accuracy y figura con ejemplos aumentados |
| E6 | Evaluación final y análisis de errores | ¿Qué géneros confunde y por qué? | Accuracy en test, matriz de confusión y curvas ROC por género |
| E7 | Grad-CAM y SHAP | ¿En qué se fija la red? | Mapas de calor de varios géneros y explicación |
| E8 | Ensemble (opcional, si da tiempo) | ¿Aciertan más juntas? | Fila del ensemble en la tabla general |

**Entrenamiento.** AdamW, planificador de tasa de aprendizaje, label smoothing, dropout y selección de la mejor época en validación. La parada temprana queda disponible en la configuración, pero no corta el entrenamiento, porque con una validación tan ruidosa un pico casual puede detenerlo antes de que baje la tasa de aprendizaje.

**Métricas.** Accuracy global, precision, recall y F1 por género, F1 macro, matriz de confusión y curvas ROC por género. Se nombran como en las diapositivas de la asignatura.

**Semillas.** Cada configuración se entrena con tres semillas y se da la media y la desviación típica. Con 197 canciones en validación, una sola ejecución no distingue una mejora real del ruido. El test se pasa a los modelos de las tres semillas de la configuración elegida.

## 7. Demo

**Pantalla principal**
1. Subir una canción o elegir un ejemplo.
2. Género global con la barra de probabilidades de los 10 géneros.
3. Línea de tiempo coloreada con el género de cada trozo.
4. Al elegir un trozo, su espectrograma con el mapa Grad-CAM encima.

**Pestaña de juego**
1. Suena un trozo de un ejemplo.
2. La clase elige un género.
3. Se muestra la respuesta de la red y la etiqueta real.

**Terminado cuando** funciona en el Mac sin conexión con al menos 10 ejemplos ensayados y está publicada en Hugging Face Spaces.

## 8. Correspondencia con lo que pide el profesor

| Requisito del profesor | Dónde se cumple |
|---|---|
| Estudio de una arquitectura | E1, E2, E3 |
| Hiperparámetros | E4 |
| Data augmentation | E5 |
| Análisis | E6 |
| Datos | Apartado 5 |
| Explicabilidad (SHAP) | E7 |
| Ejemplos, uso y despliegue | Apartado 7 |
| Extra del Tema 5 (opcional) | E8 |

## 9. Entregables y fechas

| Fecha | Entregable |
|---|---|
| 7 dic | Datos preparados y E1 |
| 9 dic | E2 y E3 |
| 10 dic | Clase de Pablo sobre las presentaciones. E4 y E5 |
| 12 dic | E6 y E7, y E8 si da tiempo |
| 14 dic | Demo terminada y publicada |
| 16 dic | Memoria, diapositivas y ensayo |
| 17 dic | Presentación sobre las 17:00 h |
