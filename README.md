# Genrify

[![CI](https://github.com/cesarsm24/genrify/actions/workflows/ci.yml/badge.svg)](https://github.com/cesarsm24/genrify/actions/workflows/ci.yml)

**Clasificación de géneros musicales con redes convolucionales y transfer learning sobre espectrogramas**

Proyecto final de la segunda parte de *Aprendizaje Automático y Profundo* (Máster en Ingeniería Informática, Universidad de Extremadura). Se centra en el Tema 4 (redes convolucionales, arquitecturas, transfer learning y ajuste fino) Como extra opcional, si da tiempo, se añade un ensemble del Tema 5.

Presentación el 17 de diciembre de 2026.

---

## Qué hace

Le das una canción y Genrify dice su género musical, tramo a tramo, y enseña en qué partes del sonido se ha fijado para decidirlo.

## Cómo funciona

```
canción
   │
   ├─► espectrograma mel (una imagen del sonido)
   │
   ├─► trozos de pocos segundos
   │
   ├─► red convolucional ─► probabilidad de cada género por trozo
   │
   ├─► media de los trozos ─► género de la canción
   │
   └─► Grad-CAM y SHAP ─► qué ha mirado la red
```

1. **Del sonido a una imagen.** Cada canción se convierte en un espectrograma mel, con el tiempo en horizontal, los graves abajo y los agudos arriba.
2. **Una red aprende a reconocer esas imágenes.** Se compara una red convolucional sencilla entrenada desde cero con redes conocidas ya entrenadas.
3. **Transfer learning.** Como el conjunto de datos es pequeño, se adaptan redes preentrenadas con fotos (ImageNet) y con sonidos (AudioSet) en lugar de empezar de cero.

## Datos

**GTZAN**, el conjunto de referencia en clasificación de géneros musicales.

| Dato | Valor |
|---|---|
| Fragmentos | 1.000 de 30 segundos |
| Géneros | 10 (blues, clásica, country, disco, hip-hop, jazz, metal, pop, reggae y rock) |
| Por género | 100 fragmentos |
| Formato | WAV mono a 22.050 Hz |

GTZAN tiene defectos conocidos (fragmentos repetidos, etiquetas dudosas y artistas que se repiten). Por eso se usa una división filtrada y por canción, de modo que ningún artista ni fragmento aparece a la vez en entrenamiento y en test. Los datos no se incluyen en el repositorio.

## Experimentos

| N.º | Experimento | Pregunta que responde |
|---|---|---|
| E1 | Red convolucional sencilla desde cero | ¿Cuánto se acierta sin ayuda? |
| E2 | ResNet-18 preentrenada con ImageNet, congelada y con ajuste fino | ¿Sirve lo aprendido con fotos? ¿Cuánto hay que reentrenar? |
| E3 | CNN14 preentrenada con AudioSet | ¿Es mejor transferir desde sonidos que desde fotos? |
| E4 | Hiperparámetros (tasa de aprendizaje, duración del trozo, dropout) | ¿Qué configuración funciona mejor? |
| E5 | Con y sin data augmentation (SpecAugment, mixup, recortes) | ¿Cuánto ayuda inventar variantes de los datos? |
| E6 | Matriz de confusión y análisis de errores | ¿Qué géneros confunde y por qué? |
| E7 | Grad-CAM y SHAP | ¿En qué se fija la red? |
| E8 | Ensemble de las mejores redes (opcional, si da tiempo) | ¿Aciertan más juntas que por separado? |

Las comparaciones se hacen siempre sobre el conjunto de validación. El conjunto de test se usa una sola vez al final, con el modelo elegido. El detalle de cada experimento y lo que debe producir está en [`SPEC.md`](SPEC.md).

## Demo

App en Gradio para subir una canción y ver el género detectado a lo largo del tiempo, junto con el mapa de calor de lo que ha mirado la red.

## Estructura

```
genrify/
├── README.md
├── pyproject.toml     entorno con uv
├── src/genrify/       código (datos, modelos, entrenamiento, explicabilidad)
├── tests/             pruebas automáticas con pytest
├── notebooks/         experimentos numerados
├── configs/           un archivo por experimento
├── resultados/        métricas y tablas
├── figuras/           gráficas para la memoria y la presentación
├── demo/              app de Gradio
├── memoria/           memoria en LaTeX
└── presentacion/      diapositivas
```

Los datos de audio, los espectrogramas y los pesos entrenados quedan fuera del repositorio. Cada carpeta tiene su propio `README.md` con lo que contiene y cómo se usa.

## Documentación

- [`SPEC.md`](SPEC.md) recoge los requisitos, los experimentos y cuándo se da por terminada cada pieza.
- [`CHANGELOG.md`](CHANGELOG.md) registra los avances y las decisiones tomadas.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Comprobar el estilo y ejecutar los tests:

```bash
uv run ruff check .
```

```bash
uv run ruff format .
```

```bash
uv run pytest
```

GitHub Actions repite estas comprobaciones en cada push a `main` y `develop`.

## Referencias

- G. Tzanetakis y P. Cook. *Musical genre classification of audio signals*. IEEE Transactions on Speech and Audio Processing, 2002.
- B. L. Sturm. *The GTZAN dataset: its contents, its faults, their effects on evaluation, and the future use*. 2013.
- Q. Kong et al. *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. IEEE/ACM TASLP, 2020.
- K. He et al. *Deep Residual Learning for Image Recognition*. CVPR, 2016.
