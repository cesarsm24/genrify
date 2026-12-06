# memoria

Memoria del proyecto en LaTeX. Parte de la plantilla de la Práctica 1 de la asignatura y mantiene sus márgenes, interlineado y espaciado, con la identidad visual de Genrify.

| Archivo | Contenido |
|---|---|
| `estilo.tex` | Paquetes, colores, cabecera, títulos, tablas, cajas y listados de código |
| `imagenes/` | Logotipo horizontal y sello de la UEx, logo de la EPCC y logos de Genrify |

Las figuras se toman de `../figuras/` y las tablas se generan desde `resultados/` con `genrify.tables`. En `docs/ejemplos/memoria_ejemplo.tex` hay un ejemplo completo con datos inventados.

Se compila en local con `latexmk -pdf`. Los archivos auxiliares de LaTeX quedan fuera de git.
