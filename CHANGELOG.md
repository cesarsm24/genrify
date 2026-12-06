# Changelog

Registro de lo que se va haciendo en Genrify, de lo más reciente a lo más antiguo. Sigue el formato de [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/). Cada merge a `main` cierra una versión.

Además de los cambios, se anotan las decisiones tomadas y los hallazgos que merece la pena contar en la presentación.

## [Sin publicar]

### Añadido
- `CLAUDE.md` con las normas de trabajo del repositorio.
- `SPEC.md` con los requisitos, los experimentos E1–E8 y sus criterios de terminado.
- Este `CHANGELOG.md` y un `README.md` en cada carpeta.

### Decisiones
- Dataset GTZAN con división filtrada y por canción. FMA y otros géneros quedan fuera del alcance.
- Comparación de una CNN propia, ResNet-18 (ImageNet) y CNN14 (AudioSet).
- Ramas `main` (estable) y `develop` (trabajo diario).
- El ensemble del Tema 5 (E8) pasa a ser opcional y solo se hace si da tiempo.

## [0.1.0] - 2026-12-06

### Añadido
- Estructura inicial del proyecto, `README.md`, `.gitignore` y entorno con uv (`pyproject.toml`, `uv.lock`).
