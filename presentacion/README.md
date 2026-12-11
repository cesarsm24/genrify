# presentacion

Diapositivas de la presentación del 17 de diciembre de 2026, para unos 10 minutos. Siguen el hilo de la memoria y terminan con la demo en directo.

## Uso

```bash
uv run poe slides
```

Genera `presentacion.html`, un único archivo con la fuente, los logos y las gráficas dentro, que se abre con cualquier navegador y funciona sin conexión. Se vuelve a generar cada vez que llegan resultados nuevos.

| Tecla | Acción |
|---|---|
| Flecha derecha, espacio, Av Pág o clic | Siguiente paso o diapositiva |
| Flecha izquierda, Re Pág | Paso o diapositiva anterior |
| Inicio y Fin | Primera y última diapositiva |
| F | Pantalla completa |

## Archivos

| Archivo | Qué es |
|---|---|
| `template.html` | Diapositivas, estilo y navegación, con huecos (`$nombre`) para lo que se calcula |
| `slides.py` | Rellena los huecos con la fuente, los logos, las cifras y las gráficas en SVG |
| `presentacion.html` | Resultado. No se edita a mano |
| `imagenes/uex_logotipo_horizontal.png` | Logotipo de la UEx en PNG, a partir del PDF de `memoria/imagenes/` |
| `imagenes/seccion_0N.png` | Ilustraciones de los separadores de sección |
| `imagenes/qr_repositorio.svg` | Código QR del repositorio |
| `imagenes/colab_logo.svg` | Logo de Google Colab en SVG, para el entorno de entrenamiento |
| `imagenes/pytorch_logo.svg` | Logo de PyTorch, redibujado en SVG, para la diapositiva del código |
| `imagenes/uv_logo.svg` | Logo de uv, redibujado en SVG, para la diapositiva del código |
| `imagenes/yaml_icono.svg` | Icono de archivo YAML, redibujado en SVG, para la diapositiva del código |
| `guion/guion.py` | Guion de la exposición, con lo que se dice en cada diapositiva y su tiempo. Genera `guion.html`, que se imprime a PDF |
| `guion/guion.pdf` | Guion en PDF, para tenerlo a mano al ensayar |

Las cifras y las gráficas salen siempre de `resultados/` y de `configs/`. La diapositiva del proceso se calcula con el modelo y la canción de `configs/slides.yaml`, que fija también la configuración elegida, el resultado de referencia de la literatura, el recorte de la captura de la demo y el enlace al repositorio. Las diapositivas de test leen además las predicciones de cada semilla (`resultados/e5_frozen_all_s42_test.csv` y siguientes), y las de E5, E6 y E7 incrustan figuras de `figuras/`.

La diapositiva de la demo enlaza con la app de Gradio en la dirección de `configs/demo.yaml` y dice si está arrancada. La app se abre en la misma pestaña y se vuelve a la presentación con la flecha atrás del navegador. El código QR del repositorio está en `imagenes/qr_repositorio.svg`, generado una vez con la librería segno sin añadirla al proyecto.

## Diseño

- Lienzo fijo de 1920 × 1080 que se escala a la ventana o a la pantalla completa, así el espaciado es el mismo en cualquier proyector. Si la pantalla no es 16:9 quedan franjas blancas. Ningún texto queda a menos de 140 px de los lados, por si el proyector recorta los bordes.
- Fondo blanco, tinta de marca y el color de cada género, como en `docs/identidad_visual.md`. Inter en todo el texto, que nunca baja de 26 px en el lienzo.
- Las barras del logo cuelgan en tinta de la esquina de cada diapositiva y el número de diapositiva va grande abajo a la derecha. Los separadores de sección llevan el número del bloque y una ilustración (`imagenes/seccion_01.png` a `seccion_05.png`, hechas con ChatGPT a partir de un mismo prompt de estilo y recortadas a 1720 × 1280, con el fondo en blanco puro). El de la demo lleva su captura real, ampliada.
- Iconos de línea dibujados para la presentación, dentro de un círculo. La opción elegida se marca con fondo de tinta.
- Los bloques entran escalonados al llegar a cada diapositiva y las barras de las gráficas crecen. Las animaciones respetan la opción de reducir el movimiento.
