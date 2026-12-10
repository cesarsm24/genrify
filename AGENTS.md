# AGENTS.md

Instrucciones para cualquier agente de IA que trabaje en este repositorio (Claude Code, Codex u otros). `CLAUDE.md` importa este archivo, así que las normas se mantienen solo aquí.

## Proyecto

**Genrify.** Clasificación de géneros musicales con redes convolucionales y transfer learning sobre espectrogramas. Es el proyecto final individual de la segunda parte de *Aprendizaje Automático y Profundo* (Máster en Ingeniería Informática, UEx, profesor Pablo García).

- Tema central: Tema 4 (CNN, arquitecturas, transfer learning y ajuste fino). El ensemble del Tema 5 (E8) se descartó por falta de tiempo.
- Lo que pide el profesor: estudio de una arquitectura, hiperparámetros, data augmentation, análisis, datos, ejemplos, uso y despliegue. Valora la explicabilidad (SHAP).
- Entregables: presentación oral el jueves 17 de diciembre de 2026 (presencial, sobre las 17:00 h), memoria en Markdown dentro de `memoria/` y este repositorio.
- Dataset: GTZAN (1.000 fragmentos de 30 s, 10 géneros), con división filtrada y por canción.

## Reglas de git

- **Nunca añadir «Co-Authored-By: Claude» ni ninguna mención a Claude en los commits, en ninguna rama.** Los commits van solo con la identidad del autor.
- Antes de cada commit y de cada push, enseñar el mensaje completo y esperar confirmación.
- Ramas:
  - `main` es estable. **No se hace merge de `develop` a `main` hasta prácticamente el final, y solo cuando el autor lo pida.**
  - En ese merge final, `main` queda como una versión limpia con lo que importa para la entrega. Salen el material de trabajo y de apoyo, como `docs/ejemplos/`, `docs/identidad_visual.html`, `docs/logo/chatgpt/`, `presentacion/`, `CHANGELOG.md`, `SPEC.md`, `CLAUDE.md` y `AGENTS.md`. Tampoco van los documentos que son instrucciones o guías de trabajo más que documentación del proyecto, como `docs/identidad_visual.md`. Ningún documento que vaya a `main` enlaza a estos archivos. La celda de Colab de los notebooks, los enlaces de Colab y `docs/instalacion.md` pasan a usar `main` en lugar de `develop`. Antes se propone la lista exacta al autor y se revisa que nada de lo que queda enlace a lo eliminado.
  - `develop` es la rama de trabajo diario.
- Mensajes de commit en español, con un título corto y una lista de cambios.

## Datos y entorno

- Datos de audio, espectrogramas y pesos entrenados quedan fuera de git (ver `.gitignore`). En local van en `datos/` y `modelos/`, y para entrenar se guardan en Google Drive.
- No descargar nada de más de 1 GB sin preguntar antes.
- Entorno con uv (`pyproject.toml`, `uv.lock`), Python 3.12 en local. El proyecto admite 3.12 y 3.13 (la de Colab) y la CI prueba las dos en los tres sistemas. Toda versión que se declare admitida tiene que estar en la CI. Las tareas se lanzan con poethepoet: `uv run poe install`, `check`, `format`, `lint` y `test`.
- El código funciona igual en macOS, Linux, Windows y Google Colab. El equipo de trabajo es un Mac con Apple Silicon, GPU MPS, 8 GB de RAM y poco disco. `paths.py` y `environment.py` deciden dónde están los datos y qué dispositivo se usa, y ninguna otra parte del código lo sabe.
- Se intenta entrenar primero en el Mac. Colab se usa solo para lo que vaya lento, como CNN14.
- En Colab, la primera celda de cada notebook clona el repositorio, instala el paquete, llama a `environment.setup()` (monta Drive y fija `GENRIFY_STORAGE`) y prepara los datos si faltan. Datos, modelos, resultados y figuras quedan en Drive. En local esa celda no hace nada. La celda está descrita en `notebooks/README.md`.
- El código tiene que poder copiarse y ejecutarse tal cual.

## Multiplataforma

- Rutas siempre con `pathlib`, nunca con barras escritas a mano.
- Archivos de texto abiertos con `encoding="utf-8"`.
- Dispositivo elegido por `environment.py` en este orden: CUDA, MPS y CPU.
- `num_workers` de los DataLoaders se fija en `configs/`. Los scripts que los usan protegen su código con `if __name__ == "__main__":`, necesario en Windows y macOS.
- Nada de comandos propios de un sistema en el código ni en las tareas de poe.
- La instalación de cada sistema está en `docs/instalacion.md`.

## Recursos

- El equipo tiene 8 GB de RAM. Los espectrogramas se calculan una vez y se guardan en `datos/cache/` (`uv run poe prepare-data`), los datos se cargan por lotes y nunca se carga el dataset entero en memoria.
- `GTZANChunks` lee cada trozo del disco al pedirlo (`np.load` en modo mmap) y la estadística de normalización se calcula leyendo un fragmento cada vez. Cualquier dataset nuevo sigue el mismo criterio.

## Estructura

```
src/genrify/    código (estructura detallada en src/genrify/README.md)
tests/          pruebas con pytest
notebooks/      experimentos numerados, con las salidas guardadas
configs/        un archivo por experimento
resultados/     métricas y tablas
figuras/        gráficas compartidas por la memoria y la presentación
demo/           app de Gradio
memoria/        memoria en Markdown y el script que rellena sus tablas
presentacion/   diapositivas
```

## Nombres de archivo

- Minúsculas, dígitos y guion bajo, sin tildes, espacios ni guiones (`identidad_visual.md`, `genrify_principal.svg`). Un test lo comprueba en todos los archivos versionados.
- Solo `README.md`, `CHANGELOG.md`, `SPEC.md`, `AGENTS.md`, `CLAUDE.md` y `LICENSE` mantienen su forma habitual.
- Los archivos de código (`.py`, `configs/`) se nombran en inglés. Los documentos, notebooks, figuras y carpetas del proyecto, en español.
- Prefijos según el tipo de archivo:
  - notebooks numerados en orden de ejecución y con los experimentos que recogen (`01_datos.ipynb`, `02_e1_cnn_cero.ipynb`)
  - configuraciones, resultados y figuras con el identificador del experimento (`e2_resnet.yaml`, `e2_resnet.csv`, `e2_curvas.pdf`)
  - figuras generales con su tema (`datos_espectrogramas.pdf`, `entorno_instalacion.png`)
  - tests con el módulo que prueban (`test_figures.py`)
  - imágenes de terceros con su origen delante (`uex_sello.pdf`, `epcc_logo.png`)

## Estilo de código

- Antes de cada commit pasar `uv run poe check` (formato, ruff y pytest). Los hooks de pre-commit pasan ruff solos, bloquean archivos grandes y rechazan commits directos a `main`. GitHub Actions lo comprueba también en cada push y no se da nada por terminado con la CI en rojo.
- Cada archivo `.py` empieza con una docstring de módulo: una línea que describe el archivo, una línea en blanco y la cabecera común. `tests/test_package.py` comprueba que está en todos.

  ```python
  """Carga, remuestreo y corte del audio en trozos.

  Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
  Asignatura: Aprendizaje Automático y Profundo
              Máster en Ingeniería Informática, Universidad de Extremadura
  Autor:      César Sánchez Montes
  Curso:      2026/2027
  Licencia:   MIT
  """
  ```

- Cada módulo nuevo de `src/genrify/` lleva sus tests en `tests/`, con datos sintéticos pequeños.
- Estilo consistente en todo el repositorio, siguiendo PEP 8 y las buenas prácticas habituales de Python y PyTorch.
- Código en inglés y textos en español. Módulos, funciones, clases, variables, constantes, claves de los YAML, columnas de los CSV, tareas de poe y comandos de la CLI van en inglés, con nombres claros. Comentarios, docstrings, mensajes de `logging` y etiquetas de las figuras van en español.
- Funciones cortas con una sola responsabilidad y anotaciones de tipo.
- Docstrings en español con el formato de Google (`Args:`, `Returns:`, `Raises:`). En funciones cortas y evidentes basta una línea.
- Mensajes de progreso con `logging`, no con `print`. `print` solo en notebooks y en la salida pensada para el usuario de la CLI.
- Parámetros en `configs/`, nada de valores mágicos repartidos por el código.
- Semillas fijas para que los resultados se puedan repetir.
- Comentarios claros y concisos que expliquen el porqué, no lo que ya dice el código.
- En comentarios y docstrings, sin abusar del punto y coma ni de los dos puntos, y sin giros típicos de texto generado por IA.
- Comentarios, docstrings y mensajes que imprime el código en registro impersonal, nunca en segunda persona del singular (nada de «ejecuta», «tienes», «puedes»).
- Sin emoticonos, símbolos decorativos, arte ASCII ni mensajes llamativos. Los mensajes por pantalla son sobrios e informativos.
- Cada comentario describe el código que acompaña tal como es ahora. Si se cambia el código, se revisan y actualizan sus comentarios y docstrings en el mismo cambio, con el mismo estilo que el resto del repositorio.
- Nada de código heredado ni inútil. Lo que deja de usarse se borra en el mismo cambio (funciones, parámetros, ramas de compatibilidad, código comentado, imports y archivos sin uso). No se dejan versiones antiguas «por si acaso», porque la historia ya queda en git.
- Nada de marcas de historial en los comentarios («NUEVO», «ACTUALIZADO», «CAMBIADO», fechas, «antes hacía…»). La historia queda en git y en el `CHANGELOG.md`.

## Dependencias, notebooks y licencias

- No se añade ninguna dependencia nueva sin preguntar antes. Si se aprueba, se añade con `uv add` y se anota en el CHANGELOG.
- Los notebooks se ejecutan de principio a fin antes de guardarlos, con las salidas incluidas y en orden.
- Cada dataset, modelo preentrenado o recurso de terceros se añade a `docs/creditos.md` con su licencia comprobada en la fuente.

## Identidad visual y resultados

- Todo lo visual sigue `docs/identidad_visual.md`: logo, un color fijo por género, tinta de marca, escalas y tipografía.
- Figuras con `figures.apply_style()` y `figures.save_figure()`, colores desde `figures.GENRE_COLORS` y `figures.MODEL_COLORS`. Ningún color escrito a mano en notebooks ni scripts.
- Resultados en CSV con las columnas fijas de `resultados/README.md` y métricas entre 0 y 1 con cuatro decimales.
- Tablas generadas con `genrify.tables`, en porcentaje con un decimal y coma decimal, con media ± desviación típica de las semillas y el mejor valor en negrita. Nunca se copian cifras a mano a la memoria ni al README.
- Sin punto medio ni guion largo como separadores en textos, títulos o interfaces.

## Definición de terminado

Una pieza está terminada cuando:

1. Cumple su criterio del `SPEC.md`.
2. Tiene tests y `uv run poe check` pasa.
3. La CI está en verde en los tres sistemas.
4. La documentación afectada está al día (README de la carpeta, CHANGELOG y, si toca, README principal y SPEC).
5. Sus figuras y tablas se generan por código con la identidad visual.

## Documentación del repositorio

- `README.md` presenta el proyecto a quien llega de fuera.
- `SPEC.md` define qué hay que construir y cuándo está terminada cada pieza.
- `docs/` recoge instalación, uso, identidad visual, glosario y créditos.
- `CHANGELOG.md` registra lo que se va haciendo y las decisiones tomadas, de lo más reciente a lo más antiguo.
- Cada carpeta tiene un `README.md` corto con qué contiene, qué se pretende con ella y cómo se usa. Leerlo antes de trabajar en esa carpeta.

## Cada vez que se toca código

1. **Verificar.** Ejecutar lo que se ha cambiado (tests, script o notebook) y comprobar que funciona y que los resultados tienen sentido.
2. **Contrastar.** Comprobar que el cambio cumple el `SPEC.md` y que lo que se explica coincide con las diapositivas de la asignatura.
3. **Revisar los comentarios.** Releer los comentarios, docstrings y la cabecera del archivo tocado y actualizarlos si ya no describen el código tal como queda, con el mismo estilo que el resto del repositorio.
4. **Actualizar la documentación.**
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

- Se elige siempre mirando la validación. El test se usa una sola vez al final con la configuración elegida.
- Se cambia un único factor por experimento respecto a una configuración base.
- Cada configuración se entrena con las tres semillas de `configs/base.yaml` y se da la media y la desviación típica. Nunca se elige ni se presenta la mejor semilla por separado. La demo usa el modelo de la primera semilla.
- El test se pasa a los modelos de las tres semillas de la configuración elegida.
- Las métricas se nombran como en las diapositivas de la asignatura: accuracy, precision, recall (o sensibilidad) y F1. «Precisión» no se usa como traducción de accuracy.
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
