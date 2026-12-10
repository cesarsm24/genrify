# Identidad visual

Se aplica igual en las figuras, la memoria, las diapositivas, la demo, las tablas y los CSV. La versión visual está en [`identidad_visual.html`](identidad_visual.html). Los valores viven en código en `src/genrify/figures.py`, y si cambia uno se cambia en los dos sitios.

## Logo

Diez barras redondeadas de distinta altura, una por género y con su color, que recuerdan a las columnas de un espectrograma, y el nombre «Genrify». El diseño parte de una propuesta generada con ChatGPT (`docs/logo/chatgpt/`) y se redibuja en vectorial con los colores exactos de la paleta. `docs/logo/make_logos.py` genera cada versión en SVG, PDF y PNG.

| Versión | Archivo | Uso |
|---|---|---|
| Principal | `genrify_principal` | Demo y diapositiva de título |
| Icono | `genrify_icono` | Favicon y avatar de la demo |
| Horizontal | `genrify_horizontal` | Cabeceras sobre fondo oscuro y README en modo oscuro |
| Horizontal sobre blanco | `genrify_horizontal_claro` | README, memoria y cabeceras sobre fondo claro |

## Colores de marca y neutros

| Uso | Nombre | Hex |
|---|---|---|
| Marca, títulos y portada | Tinta | `#16182d` |
| Texto y valores | Texto | `#1f2328` |
| Ejes, notas y leyendas | Texto secundario | `#57606a` |
| Rejilla y bordes | Rejilla | `#d0d7de` |
| Bloques de código y tablas | Fondo suave | `#f6f8fa` |

## Colores de los géneros

Cada género tiene un color fijo en todo el proyecto. El color sigue al género y no a su posición en el gráfico. El orden alfabético de las claves es el validado (luminosidad, croma, daltonismo entre vecinos y visión normal con la skill dataviz) y no se cambia.

| Clave | Nombre | Hex |
|---|---|---|
| `blues` | Blues | `#257de0` |
| `classical` | Clásica | `#ee7fac` |
| `country` | Country | `#ad1457` |
| `disco` | Disco | `#00b894` |
| `hiphop` | Hip-hop | `#6a4ce2` |
| `jazz` | Jazz | `#f47230` |
| `metal` | Metal | `#a35b1a` |
| `pop` | Pop | `#f2a600` |
| `reggae` | Reggae | `#008a17` |
| `rock` | Rock | `#ec4647` |

Clásica, disco, jazz y pop tienen poco contraste sobre blanco, así que el nombre del género aparece siempre escrito junto al color.

Los modelos se distinguen con tinta y grises, nunca con colores de género: CNN propia `#8c959f`, ResNet-18 `#57606a` y CNN14 `#16182d`.

## Escalas

- **Magnitudes** (matriz de confusión, mapas de hiperparámetros). Azul de un solo tono, de `#cce3fd` (poco) a `#0e3d7e` (mucho). En código, `figures.SEQUENTIAL_CMAP`.
- **Grad-CAM.** Espectrograma en escala de grises con el mapa `inferno` encima y algo de transparencia.

El azul solo significa «cantidad» en un mapa de calor, aparte de ser el color de blues. No se usa como color de adorno.

## Tipografía

| Dónde | Fuente |
|---|---|
| Diapositivas, README y demo | Inter, incrustada desde `docs/fuente/inter_variable.woff2` en la demo y las diapositivas |
| Figuras de matplotlib | DejaVu Sans, incluida con matplotlib, de modo que sale igual en todos los sistemas |
| Memoria | La de GitHub, porque se lee como Markdown |

## Figuras

- Se generan siempre por código, llamando antes a `figures.apply_style()`.
- `figures.save_figure()` las guarda en `figuras/` en PNG a 200 ppp, que usan la memoria y las diapositivas, y en PDF.
- Las mismas figuras sirven para la memoria y las diapositivas, con letra de 12 pt o más.
- Fondo blanco, rejilla suave y sin marco superior ni derecho.
- Sin arcoíris, sin dos ejes Y, sin 3D y sin sombras. Solo se etiquetan los valores que importan.

## Tablas en la memoria

- Se generan desde los CSV con `genrify.tables.markdown_table` y se escriben entre marcas con `uv run poe docs`, nunca a mano.
- Texto a la izquierda y cifras a la derecha.
- Porcentajes con un decimal y coma decimal (61,3 %). Con varias semillas, media y desviación típica (61,3 ± 1,2 %). El mejor valor de cada columna en negrita, según la media.
- Los géneros se escriben con su nombre en español.
- El pie va debajo de la tabla, centrado y en cursiva, con su número de capítulo («Tabla 5.2.»). Las figuras siguen el mismo formato.

## Diagramas de la memoria

Se escriben en Mermaid, que GitHub dibuja solo. Los pasos van con fondo suave (`#f6f8fa`) y borde de tinta, y el resultado final con fondo de tinta y texto blanco.

## CSV de resultados

- Coma como separador, punto decimal y UTF-8.
- Nombres de columna en minúsculas, sin tildes y con guion bajo.
- Métricas entre 0 y 1 con cuatro decimales. El redondeo a porcentaje se hace solo al generar las tablas.
- Columnas fijas de `resultados/resumen.csv`: `experiment`, `model`, `variant`, `split`, `accuracy`, `f1_macro`, `epochs`, `seed`, `config` y `commit`, con una fila por semilla.
