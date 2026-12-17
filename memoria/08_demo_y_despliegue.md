# 8. Demo y despliegue

El modelo elegido se usa desde una app de Gradio que funciona en local y sin conexión. Este capítulo describe la app, cómo se publican los pesos y cómo puede repetir los resultados quien clone el repositorio.

## 8.1. La app

<p align="center">
  <img src="../figuras/demo_analisis.png" alt="Demo de Genrify analizando una canción de jazz del test" width="760">
</p>
<p align="center"><em>Figura 8.1. La demo con uno de los ejemplos, una canción de jazz del test. De arriba abajo, el género de la canción, el género de cada trozo y el Grad-CAM del trozo elegido.</em></p>

La app recibe una canción propia o uno de los diez ejemplos de test, uno por género, y muestra:

- El género de la canción y la probabilidad de cada uno de los diez.
- El espectrograma con una franja del color del género que elige la red en cada trozo.
- El detalle del trozo elegido, con su mapa Grad-CAM encima, calculado con la misma capa que E7.

Tiene además una pestaña de juego en la que el público vota el género antes de ver la respuesta de la red. El código está en [`demo/`](../demo/) y sus parámetros en `configs/demo.yaml`.

La app procesa el audio igual que al entrenar.

```mermaid
flowchart LR
    A["Audio<br/>subido"] --> B["Mono y<br/>32 kHz"]
    B --> C["30 s<br/>centrales"]
    C --> D["Espectrograma<br/>y trozos de 3 s"]
    D --> E["CNN14 congelada<br/>y capa nueva"]
    E --> F["Género por trozo<br/>y por canción"]
    E --> G["Grad-CAM<br/>del trozo"]

    classDef step fill:#f6f8fa,stroke:#16182d,color:#16182d
    classDef out fill:#16182d,stroke:#16182d,color:#ffffff
    class A,B,C,D,E step
    class F,G out
```

<p align="center"><em>Figura 8.2. Flujo de la demo.</em></p>

Si el audio dura más de 30 s se toman los 30 s centrales, la misma duración que los fragmentos de GTZAN. Al arrancar, la app clasifica unos segundos de ruido para que el primer análisis en directo no tarde. La interfaz se fuerza en modo claro, que se ve mejor en un proyector.

## 8.2. Pesos publicados

Un archivo de pesos completo de CNN14 ocupa unos 300 MB. Con la red congelada, sin embargo, casi todo ese archivo es idéntico a los pesos públicos de AudioSet, y lo único entrenado es la capa nueva. Por eso cada semilla se publica reducida.

| Paso | Qué hace |
|---|---|
| Reducir | `genrify export` guarda solo los tensores que difieren de los preentrenados. En CNN14 congelada son 2 de 81, la matriz y el sesgo de la capa nueva |
| Comprobar | Al exportar se reconstruye el modelo y se comprueba que es idéntico al original, y se registra su huella SHA-256 |
| Publicar | Las tres semillas reducidas, de unos 80 KB cada una, están en la [release `modelos-v1`](https://github.com/cesarsm24/genrify/releases/tag/modelos-v1) de GitHub |
| Descargar | `uv run poe download-models` baja las tres semillas, comprueba su SHA-256 con `configs/models.yaml` y baja CNN14 de Zenodo |
| Completar | Al cargarlos, `genrify.weights` añade el resto de CNN14 desde los pesos de AudioSet |

<p align="center"><em>Tabla 8.1. Cómo se publican y se recuperan los pesos del modelo final.</em></p>

Así no se redistribuyen los pesos de PANNs, que mantienen su licencia CC BY 4.0 y su fuente original, y la release ocupa menos de 300 KB. Con las tres semillas reducidas y completas se obtienen las mismas probabilidades.

## 8.3. Repetir los resultados

Quien clone el repositorio puede usar la demo sin entrenar nada:

```bash
git clone https://github.com/cesarsm24/genrify.git
cd genrify
uv sync
uv run poe download-models
uv run poe demo
```

La app se abre en http://127.0.0.1:7860. Sin GTZAN en el disco solo analiza audios propios. Con GTZAN descargado (`uv run poe download-data`, 1,23 GB) aparecen los ejemplos y el juego.

Con GTZAN y los pesos publicados se pueden volver a ejecutar los notebooks de E6 y E7 y obtener las mismas cifras de test, Grad-CAM y SHAP. Repetir E1 a E5 exige entrenar, en local o en Colab, con `uv run genrify train` y el YAML de cada experimento. La guía para ejecutar cada notebook en local o en Colab está en [`docs/uso.md`](../docs/uso.md#notebooks).

| Objetivo | Qué hace falta |
|---|---|
| Usar la demo | `download-models` (unos 330 MB con CNN14) |
| Ver los experimentos | Nada. Los notebooks están en el repositorio con sus salidas |
| Repetir E6 y E7 | `download-models` y `download-data` |
| Repetir E1 a E5 | `download-data`, `prepare-data` y una GPU, local o de Colab |
| Regenerar las tablas | `uv run poe docs`, que lee `resultados/` |

<p align="center"><em>Tabla 8.2. Qué se necesita para cada uso del repositorio.</em></p>

## 8.4. Calidad del código

- `uv run poe check` pasa el formato, el linter (ruff) y los tests de pytest, con datos sintéticos pequeños.
- GitHub Actions repite esas comprobaciones en cada push en macOS, Linux y Windows, con Python 3.12 y 3.13.
- Las rutas, el dispositivo y el almacenamiento se deciden solo en `paths.py` y `environment.py`, así que el mismo código funciona en el portátil y en Colab.

La instalación detallada está en [`docs/instalacion.md`](../docs/instalacion.md) y todos los comandos en [`docs/uso.md`](../docs/uso.md).

---

<p align="center">
  <a href="07_explicabilidad.md">← 7. Explicabilidad</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="../README.md#memoria">Índice</a> &nbsp;&nbsp;|&nbsp;&nbsp; <a href="09_conclusiones.md">9. Conclusiones →</a>
</p>
