# Instalación

El entorno se gestiona con [uv](https://docs.astral.sh/uv/) y Python 3.12. uv instala la versión de Python indicada en `.python-version`, así que no hace falta tenerla antes. El proyecto admite Python 3.12 y 3.13, la 3.13 porque es la de Google Colab. La CI prueba las dos versiones en macOS, Linux y Windows.

## 1. Instalar uv

**macOS y Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## 2. Clonar e instalar

```bash
git clone --branch develop https://github.com/cesarsm24/genrify.git
```

El trabajo está en la rama `develop`. `main` solo recibe la versión final.

```bash
cd genrify
```

```bash
uv run poe install
```

`poe install` crea el entorno virtual en `.venv/`, instala las dependencias fijadas en `uv.lock` e instala los hooks de pre-commit.

## 3. Comprobar la instalación

```bash
uv run poe check
```

Pasa el formato, el estilo y los tests, igual que la CI.

## Diferencias por sistema

| | macOS (Apple Silicon) | Linux | Windows |
|---|---|---|---|
| PyTorch | PyPI, con GPU MPS | PyPI, con GPU CUDA si hay tarjeta NVIDIA | Índice de PyTorch con CUDA 13.2 (definido en `pyproject.toml`) |
| Dispositivo elegido | MPS | CUDA o CPU | CUDA o CPU |
| Lectura de MP3 | soundfile, sin ffmpeg | soundfile, sin ffmpeg | soundfile, sin ffmpeg |

`environment.py` elige el dispositivo solo, en este orden: CUDA, MPS y CPU. Sin GPU todo funciona en CPU, aunque entrenar es más lento.

En Windows los DataLoaders usan procesos separados, por eso los scripts protegen su código con `if __name__ == "__main__":` y el número de procesos (`num_workers`) se fija en `configs/`.

## Google Colab

No hace falta instalar nada ni subir datos a mano.

1. Abrir el notebook en Colab desde su enlace, por ejemplo [`01_datos`](https://colab.research.google.com/github/cesarsm24/genrify/blob/develop/notebooks/01_datos.ipynb).
2. Elegir un entorno con GPU en Entorno de ejecución, Cambiar tipo de entorno de ejecución.
3. Ejecutar la primera celda. Clona el repositorio, instala el paquete, monta Google Drive y, la primera vez, descarga GTZAN y calcula los espectrogramas en `MyDrive/genrify`. El comprimido de 1,23 GB se descarga en el disco local de Colab y se borra al descomprimirlo, así que en Drive quedan unos 1,8 GB (audios y espectrogramas).

Las siguientes sesiones reutilizan lo que ya está en Drive. Cómo pasar al repositorio los resultados entrenados en Colab se explica en [`uso.md`](uso.md#local-y-colab).

## Datos

GTZAN no se incluye en el repositorio. Se descarga con:

```bash
uv run poe download-data
```

La tarea baja `genres.tar.gz` (1,23 GB) de la copia de GTZAN en Hugging Face (`marsyas/gtzan`), fijada a una revisión concreta, comprueba su SHA-256, lo descomprime en `datos/gtzan/genres/` y verifica cuántos fragmentos hay por género y cuáles no se pueden leer. Si los datos ya están, no descarga nada.

Los pesos del modelo final, para la demo y los notebooks 05 y 06, se descargan aparte. Son unos 80 KB por semilla de la release de GitHub y 327 MB de CNN14 desde Zenodo:

```bash
uv run poe download-models
```

Para entrenar, después se calculan los espectrogramas una sola vez, en unos 30 s:

```bash
uv run poe prepare-data
```

`GENRIFY_STORAGE` cambia la carpeta donde quedan datos, modelos, resultados y figuras. Sin ella es el propio repositorio. En Colab apunta a `MyDrive/genrify`. `GENRIFY_CACHE` cambia solo la carpeta de la caché de espectrogramas. En Colab apunta a una copia en el disco local de la máquina, porque leer los trozos desde Drive durante el entrenamiento es lento y puede bloquearse.
