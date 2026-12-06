# Instalación

El entorno se gestiona con [uv](https://docs.astral.sh/uv/) y Python 3.12. uv instala la versión de Python indicada en `.python-version`, así que no hace falta tenerla antes.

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
git clone https://github.com/cesarsm24/genrify.git
```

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

1. Subir los datos a la carpeta `genrify` de Google Drive.
2. Abrir el notebook desde GitHub en Colab y elegir un entorno con GPU.
3. Ejecutar la primera celda, que llama a `environment.setup()`. Esa función monta Drive e instala el paquete.

## Datos

GTZAN no se incluye en el repositorio. Las instrucciones de descarga y la comprobación de los archivos están en [`notebooks/README.md`](../notebooks/README.md).
