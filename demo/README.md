# demo

App de Gradio para usar Genrify en directo. Permite subir una canción o elegir un ejemplo y muestra el género global, el género por trozos y el mapa Grad-CAM de cada trozo. Tiene además una pestaña de juego para el público.

Funciona sin conexión. Los pesos se descargan de la release `modelos-v1` de GitHub con `uv run poe download-models`. Los ejemplos y el juego salen de GTZAN, y sin GTZAN en el disco la app solo analiza audios propios. Los requisitos están en el apartado 7 del `SPEC.md`.

## Uso

```bash
uv run poe demo
```

La app se abre en http://127.0.0.1:7860. Al arrancar clasifica unos segundos de ruido para que el primer análisis en directo no tarde.

## Archivos

| Archivo | Qué hace |
|---|---|
| `app.py` | Monta la interfaz, conecta los eventos y abre la app |
| `views.py` | HTML de resultados, figuras y estilo, sin estado y con tests en `tests/test_demo.py` |

La clasificación está en `genrify.prediction`, el Grad-CAM en `genrify.explainability` y los parámetros en `configs/demo.yaml`. La capa del Grad-CAM y su opacidad se leen de `configs/e7_explainability.yaml`, para que la demo dibuje los mismos mapas que E7. Para cambiar de modelo basta con cambiar `weights` en ese archivo.

## Flujo

1. Se elige un ejemplo, que se analiza solo, o se sube un audio y se pulsa Analizar.
2. El audio se pasa a mono y a la frecuencia del modelo, y si dura más de 30 s se toman los centrales.
3. Se calcula el espectrograma mel y se corta en trozos de 3 s que se solapan a la mitad, como al entrenar.
4. La red da las probabilidades de cada trozo y la canción se decide con su media.
5. La página enseña el género, las probabilidades, el espectrograma con la franja del género de cada trozo y el detalle del trozo elegido, con su mapa Grad-CAM encima. Con un ejemplo, también el género real.

La interfaz se fuerza en modo claro, porque el modo oscuro se ve peor en un proyector.
