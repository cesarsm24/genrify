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

Las cifras y las gráficas salen siempre de `resultados/resumen.csv` y la diapositiva del proceso se calcula con el modelo y la canción de `configs/slides.yaml`. La configuración elegida al cerrar E5 también se fija ahí y se destaca en su gráfica. Las diapositivas de test leen además las predicciones de cada semilla (`resultados/e5_frozen_all_s42_test.csv` y siguientes). La sección de E7 tiene un recuadro discontinuo hasta que llegan sus resultados.

## Diseño

- Lienzo fijo de 1920 × 1080 que se escala a la pantalla, así el espaciado es el mismo en cualquier proyector.
- Fondo blanco, tinta de marca y el color de cada género, como en `docs/identidad_visual.md`. Inter en todo el texto, que nunca baja de 28 px en el lienzo.
- Título siempre en el mismo sitio, pie con la sección y el número, y separadores con el número grande y las barras del logo.
- Las barras de la portada suben al empezar. El resto de animaciones acompañan a un paso o a la entrada de una gráfica y respetan la opción de reducir el movimiento.
