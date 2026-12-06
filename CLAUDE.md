# CLAUDE.md

Instrucciones para trabajar en este repositorio con Claude Code.

## Proyecto

**Genrify.** Clasificación de géneros musicales con redes convolucionales y transfer learning sobre espectrogramas. Es el proyecto final individual de la segunda parte de *Aprendizaje Automático y Profundo* (Máster en Ingeniería Informática, UEx, profesor Pablo García).

- Tema central: Tema 4 (CNN, arquitecturas, transfer learning y ajuste fino). Extra opcional, solo si da tiempo: ensemble del Tema 5.
- Lo que pide el profesor: estudio de una arquitectura, hiperparámetros, data augmentation, análisis, datos, ejemplos, uso y despliegue. Valora la explicabilidad (SHAP).
- Entregables: presentación oral el jueves 17 de diciembre de 2026 (presencial, sobre las 17:00 h), memoria en LaTeX y este repositorio.
- Dataset: GTZAN (1.000 fragmentos de 30 s, 10 géneros), con división filtrada y por canción.

## Reglas de git

- **Nunca añadir «Co-Authored-By: Claude» ni ninguna mención a Claude en los commits, en ninguna rama.** Los commits van solo con la identidad del autor.
- Antes de cada commit y de cada push, enseñar el mensaje completo y esperar confirmación.
- Ramas:
  - `main` es estable. **No se hace merge de `develop` a `main` hasta prácticamente el final, y solo cuando el autor lo pida.**
  - `develop` es la rama de trabajo diario.
- Mensajes de commit en español, con un título corto y una lista de cambios.

## Datos y entorno

- Datos de audio, espectrogramas y pesos entrenados quedan fuera de git (ver `.gitignore`). En local van en `datos/` y `modelos/`, y para entrenar se guardan en Google Drive.
- No descargar nada de más de 1 GB sin preguntar antes.
- Entorno con uv (`pyproject.toml`, `uv.lock`), Python 3.12.
- El Mac (Apple Silicon, 8 GB de RAM, poco disco) sirve para preparar datos, analizar y la demo. El entrenamiento pesado se hace en Google Colab con GPU.
- El código tiene que poder copiarse y ejecutarse tal cual.

## Estructura

```
src/genrify/    código reutilizable (datos, modelos, entrenamiento, explicabilidad)
notebooks/      experimentos numerados, con las salidas guardadas
configs/        un archivo por experimento
resultados/     métricas y tablas
figuras/        gráficas compartidas por la memoria y la presentación
demo/           app de Gradio
memoria/        memoria en LaTeX
presentacion/   diapositivas
```

## Estilo de código

- Antes de cada commit pasar `uv run ruff check .`, `uv run ruff format .` y `uv run pytest`. GitHub Actions lo comprueba también en cada push y no se da nada por terminado con la CI en rojo.
- Cada módulo nuevo de `src/genrify/` lleva sus tests en `tests/`, con datos sintéticos pequeños.
- Estilo consistente en todo el repositorio, siguiendo PEP 8 y las buenas prácticas habituales de Python y PyTorch.
- Nombres claros y en español para lo propio del proyecto, manteniendo los términos técnicos habituales (`batch`, `epoch`, `logits`...).
- Funciones cortas con una sola responsabilidad, anotaciones de tipo y docstrings breves.
- Parámetros en `configs/`, nada de valores mágicos repartidos por el código.
- Semillas fijas para que los resultados se puedan repetir.
- Comentarios claros y concisos que expliquen el porqué, no lo que ya dice el código.
- En comentarios y docstrings, sin abusar del punto y coma ni de los dos puntos, y sin giros típicos de texto generado por IA.

## Documentación del repositorio

- `README.md` presenta el proyecto a quien llega de fuera.
- `SPEC.md` define qué hay que construir y cuándo está terminada cada pieza.
- `CHANGELOG.md` registra lo que se va haciendo y las decisiones tomadas, de lo más reciente a lo más antiguo.
- Cada carpeta tiene un `README.md` corto con qué contiene, qué se pretende con ella y cómo se usa. Leerlo antes de trabajar en esa carpeta.

## Cada vez que se toca código

1. **Verificar.** Ejecutar lo que se ha cambiado (tests, script o notebook) y comprobar que funciona y que los resultados tienen sentido.
2. **Contrastar.** Comprobar que el cambio cumple el `SPEC.md` y que lo que se explica coincide con las diapositivas de la asignatura.
3. **Actualizar la documentación.**
   - `CHANGELOG.md`, si cambia algo visible.
   - El `README.md` de la carpeta afectada.
   - `SPEC.md`, solo si cambia lo que hay que construir. El cambio se anota también en el CHANGELOG.
   - El `README.md` principal, si cambian resultados, instalación o uso.

## Pensando en la presentación

- Cada figura se genera con un script o notebook y se guarda en `figuras/`, con un estilo común y legible en un proyector (letra grande, pocos elementos).
- La misma figura sirve para la memoria y para las diapositivas.
- En el CHANGELOG se anotan los resultados y hallazgos que merece la pena contar en la presentación.
- La demo tiene que funcionar sin conexión, con ejemplos ensayados y resultados guardados.

## Metodología experimental

- Se elige siempre mirando la validación. El test se usa una sola vez al final con el modelo elegido.
- Se cambia un único factor por experimento respecto a una configuración base.
- Todos los trozos de una canción van a la misma partición, para que no haya fugas.

## Redacción (memoria, README y diapositivas)

- Revisar todo texto con la skill `humanizer` antes de darlo por terminado, para quitar los rasgos típicos de texto generado por IA.
- Español, registro formal e impersonal, sin primera persona ni coloquialismos.
- Nada de punto y coma ni de dos puntos explicativos. Los dos puntos solo introducen listas, código o fórmulas.
- No marcar como pendiente texto que ya se puede redactar.
- Resumen y Conclusiones se escriben al final.
- La salida de comandos de terminal va como captura en `figuras/`. La salida de código Python va en texto.

## Verificación de contenidos

- Contrastar cada explicación técnica con las diapositivas de la asignatura. Lo que no salga de ellas se consulta antes de añadirlo.
- Verificar cada referencia en su fuente original (título, autores, año y lugar de publicación) antes de citarla.
- Comprobar en su fuente las cifras, licencias y datos de los datasets y modelos.
- No inventar artículos, cifras ni URLs. Lo que no se haya podido comprobar se señala.
