<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/genrify_horizontal.svg">
    <img src="docs/logo/genrify_horizontal_claro.svg" alt="Genrify" width="420">
  </picture>
</p>

<p align="center">
  Clasificación de géneros musicales con redes convolucionales y transfer learning sobre espectrogramas
</p>

<p align="center">
  <a href="https://github.com/cesarsm24/genrify/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/cesarsm24/genrify/ci.yml?branch=develop&label=CI&logo=githubactions&logoColor=white" alt="CI"></a>
  <a href="https://github.com/cesarsm24/genrify/releases/tag/modelos-v1"><img src="https://img.shields.io/badge/pesos-modelos--v1-16182d?logo=github&logoColor=white" alt="Pesos modelos-v1"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-16182d?logo=python&logoColor=white" alt="Python 3.12 y 3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licencia-MIT-16182d?logo=opensourceinitiative&logoColor=white" alt="Licencia MIT"></a>
</p>

<p align="center">
  <a href="#memoria"><b>Memoria</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#probarlo"><b>Probarlo</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="notebooks/"><b>Notebooks</b></a> &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="docs/"><b>Documentación</b></a>
</p>

<br>

<p align="center">
  <img src="figuras/demo_portada.png" alt="Demo de Genrify clasificando una canción de jazz" width="820">
</p>

<br>

Genrify escucha una canción, dice su género trozo a trozo y enseña en qué partes del sonido se ha fijado para decidirlo. Es el proyecto final de la segunda parte de *Aprendizaje Automático y Profundo*, del Máster Universitario en Ingeniería Informática de la Universidad de Extremadura, curso 2026/2027. Se centra en el Tema 4, con redes convolucionales, arquitecturas conocidas, transfer learning y ajuste fino.

<!-- tabla:cifras -->

| **80,7 %** | **+9,3 puntos** | **20.490** |
|:---:|:---:|:---:|
| de accuracy por canción en test | de CNN14 de AudioSet sobre la CNN desde cero, en validación | parámetros entrenados de 79,7 millones |

<!-- /tabla:cifras -->

---

## Cómo funciona

```mermaid
flowchart LR
    A["Canción"] --> B["Espectrograma<br/>mel"]
    B --> C["Trozos<br/>de 3 s"]
    C --> D["CNN14 de AudioSet<br/>congelada"]
    D --> E["Género de<br/>cada trozo"]
    E --> F["Género de<br/>la canción"]
    D --> G["Grad-CAM<br/>y SHAP"]

    classDef step fill:#f6f8fa,stroke:#16182d,color:#16182d
    classDef out fill:#16182d,stroke:#16182d,color:#ffffff
    class A,B,C,D,E step
    class F,G out
```

1. **Del sonido a una imagen.** Cada canción se convierte en un espectrograma mel, con el tiempo en horizontal, los graves abajo y los agudos arriba.
2. **Transfer learning.** Con solo 442 canciones de entrenamiento, se parte de redes ya entrenadas con fotos (ImageNet) o con sonidos (AudioSet) en lugar de empezar de cero.
3. **Voto por canción.** La red clasifica trozos de 3 s y la canción se queda con el género de mayor probabilidad media.
4. **Explicabilidad.** Grad-CAM y SHAP marcan qué zonas del espectrograma pesan en la decisión.

---

## Resultados

Siete experimentos encadenados, cada uno con tres semillas. Se elige siempre en validación y el test se usa una sola vez, al final.

<!-- tabla:resumen -->

| Paso | Modelo | Partición | Accuracy por canción | F1 macro |
|---|---|---|---:|---:|
| E1 | CNN propia desde cero | Validación | 68,5 ± 2,2 % | 67,3 ± 2,3 % |
| E2 | ResNet-18 de ImageNet con ajuste fino | Validación | 68,9 ± 1,6 % | 67,9 ± 1,8 % |
| E3 | CNN14 de AudioSet congelada | Validación | 77,8 ± 0,8 % | 77,4 ± 0,8 % |
| E5 | CNN14 congelada con data augmentation | Validación | 78,7 ± 0,0 % | 77,9 ± 0,4 % |
| E6 | La misma red, evaluada una sola vez | Test | **80,7 ± 0,7 %** | **80,2 ± 0,8 %** |

<!-- /tabla:resumen -->

- CNN14 de AudioSet supera en nueve puntos a la CNN desde cero, y la ResNet-18 de ImageNet apenas la iguala.
- Congelar CNN14 y entrenar solo la capa nueva funciona mejor que el ajuste fino, que sobreajusta con 442 canciones.
- Rock es el género más difícil. En test acierta un 43,8 % de sus canciones y se confunde sobre todo con blues y metal.
- Según SHAP, el rango de 50 a 250 Hz concentra entre el 28 y el 45 % de la importancia en los diez géneros.

El detalle de cada experimento, con sus figuras y tablas, está en la [memoria](#memoria).

---

## Probarlo

Requiere [uv](https://docs.astral.sh/uv/). Funciona en macOS, Linux y Windows, sin GPU y sin entrenar nada:

```bash
git clone https://github.com/cesarsm24/genrify.git
cd genrify
uv sync
uv run poe download-models
uv run poe demo
```

`download-models` baja el clasificador entrenado de la [release `modelos-v1`](https://github.com/cesarsm24/genrify/releases/tag/modelos-v1) (unos 80 KB por semilla) y los pesos de CNN14 de AudioSet desde Zenodo (327 MB), y comprueba la huella de cada archivo. La app se abre en http://127.0.0.1:7860 y analiza audios propios.

Con GTZAN descargado (`uv run poe download-data`, 1,23 GB) aparecen además los diez ejemplos de test y el juego de adivinar el género, y los notebooks de E6 y E7 se pueden volver a ejecutar para obtener las mismas cifras. La instalación de cada sistema está en [`docs/instalacion.md`](docs/instalacion.md) y todos los comandos en [`docs/uso.md`](docs/uso.md).

---

## Memoria

Genrify clasifica fragmentos de audio en diez géneros musicales a partir de su espectrograma mel. Se usa GTZAN con la división filtrada de Kereliuk, Sturm y Larsen, que no repite artistas entre particiones, y cada configuración se entrena con tres semillas. Se comparan una CNN propia entrenada desde cero, una ResNet-18 preentrenada con fotos de ImageNet y CNN14, preentrenada con sonidos de AudioSet, cada una congelada o con ajuste fino.

Transferir desde sonidos es lo que más mejora el resultado. CNN14 congelada supera en nueve puntos a la red desde cero, mientras que la ResNet-18 apenas la iguala. Los hiperparámetros y la data augmentation aportan menos de un punto, y solo las tres técnicas de data augmentation juntas superan el ruido entre semillas. La red elegida acierta en test el género de un 80,7 ± 0,7 % de las canciones y confunde sobre todo el rock con el blues y el metal. Grad-CAM y SHAP muestran que se fija en momentos concretos de cada trozo y sobre todo en las frecuencias graves.

La memoria está escrita en Markdown en [`memoria/`](memoria/), en diez capítulos que se leen en orden. Sus tablas se generan desde los resultados con `uv run poe docs`, así que coinciden siempre con ellos.

| | Capítulo | | Capítulo |
|---:|---|---:|---|
| 1 | [Introducción](memoria/01_introduccion.md) | 6 | [Evaluación en test](memoria/06_evaluacion.md) |
| 2 | [Datos](memoria/02_datos.md) | 7 | [Explicabilidad](memoria/07_explicabilidad.md) |
| 3 | [Método](memoria/03_metodo.md) | 8 | [Demo y despliegue](memoria/08_demo_y_despliegue.md) |
| 4 | [Arquitecturas](memoria/04_arquitecturas.md) | 9 | [Conclusiones](memoria/09_conclusiones.md) |
| 5 | [Experimentos](memoria/05_experimentos.md) | 10 | [Referencias](memoria/10_referencias.md) |

---

## Tecnologías

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white" alt="Gradio">
  <img src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black" alt="Ruff">
  <img src="https://img.shields.io/badge/pytest-0A9EDB?logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white" alt="GitHub Actions">
</p>

| Ámbito | Herramientas |
|---|---|
| Modelos | PyTorch, torchvision (ResNet-18) y CNN14 de PANNs |
| Audio | librosa y soundfile |
| Evaluación y explicabilidad | scikit-learn, Grad-CAM propio y SHAP |
| Figuras | Matplotlib, con una paleta fija con un color por género |
| Demo | Gradio |
| Entorno | uv, poethepoet, Google Colab para entrenar CNN14 |
| Calidad | ruff, pytest, pre-commit y GitHub Actions en macOS, Linux y Windows |

---

## Estructura

```
genrify/
├── src/genrify/       código (datos, modelos, entrenamiento, explicabilidad)
├── tests/             pruebas automáticas con pytest
├── notebooks/         experimentos numerados, con sus salidas
├── configs/           un archivo por experimento y la división fija de GTZAN
├── resultados/        métricas en CSV
├── figuras/           gráficas de la memoria
├── memoria/           memoria en Markdown
├── demo/              app de Gradio
└── docs/              instalación, uso, fichas de datos y de modelo, glosario y créditos
```

Los datos de audio, los espectrogramas y los pesos completos quedan fuera del repositorio.

---

## Documentación

| Documento | Contenido |
|---|---|
| [Memoria](#memoria) | Los diez capítulos del proyecto, de la introducción a las referencias |
| [`docs/instalacion.md`](docs/instalacion.md) | Instalación en macOS, Linux, Windows y Google Colab |
| [`docs/uso.md`](docs/uso.md) | Tareas, entrenamiento, notebooks, configuración, pesos publicados y demo |
| [`docs/ficha_datos.md`](docs/ficha_datos.md) | GTZAN: origen, defectos conocidos, división usada y licencia |
| [`docs/ficha_modelo.md`](docs/ficha_modelo.md) | Modelo final: uso previsto, resultados y límites |
| [`docs/glosario.md`](docs/glosario.md) | Términos técnicos del proyecto |
| [`docs/creditos.md`](docs/creditos.md) | Datos, modelos, librerías y tipografía de terceros, con su licencia |
| [`LICENSE`](LICENSE) | Licencia MIT del código |

Los datos y modelos de terceros mantienen su licencia. El detalle está en [`docs/creditos.md`](docs/creditos.md) y las referencias en el [capítulo 10](memoria/10_referencias.md).

---

<p align="center">
  César Sánchez Montes, Universidad de Extremadura, 2026/2027
</p>
