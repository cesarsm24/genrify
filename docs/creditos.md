# Créditos y licencias

El código de este repositorio se publica con licencia MIT (ver [`LICENSE`](../LICENSE)). Los datos y modelos de terceros mantienen su propia licencia y no se incluyen en el repositorio.

## Datos

| Recurso | Autoría | Licencia | Estado |
|---|---|---|---|
| GTZAN | G. Tzanetakis y P. Cook (2002). Copia descargada de Hugging Face, repositorio `marsyas/gtzan` | Sin licencia explícita en ninguna de las copias revisadas (Hugging Face y Kaggle). Uso académico habitual | Comprobado que no se indica licencia |
| División filtrada de GTZAN | C. Kereliuk, B. L. Sturm y J. Larsen (2015). Listas del repositorio `coreyker/dnn-mgr`, commit `bdad579` | El repositorio no indica licencia. Se copian solo las listas de nombres de archivo, citando la fuente | Comprobado en el artículo y en el repositorio |

## Modelos preentrenados

| Recurso | Autoría | Licencia | Estado |
|---|---|---|---|
| Pesos de CNN14 (PANNs), archivo `Cnn14_mAP=0.431.pth` | Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang y M. D. Plumbley, «PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition», IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 2880-2894 (2020). Registro de Zenodo 3987831 (DOI 10.5281/zenodo.3987831) | CC BY 4.0 | Comprobado en Zenodo. La descarga se verifica con el MD5 publicado. No se redistribuyen, porque la release del proyecto solo lleva el clasificador entrenado y el resto se baja de Zenodo |
| Arquitectura de CNN14 | Q. Kong, código del repositorio `qiuqiangkong/audioset_tagging_cnn`, reescrito en `src/genrify/models/cnn14.py` | MIT (`LICENSE.MIT`, copyright 2018-2020 Qiuqiang Kong) | Comprobado en el repositorio |
| Pesos de ResNet-18 de torchvision (`IMAGENET1K_V1`) | Arquitectura de K. He, X. Zhang, S. Ren y J. Sun, «Deep Residual Learning for Image Recognition» (CVPR 2016, arXiv 1512.03385). Pesos entrenados por torchvision con ImageNet | Sin licencia propia. La documentación de torchvision indica que los pesos pueden tener términos derivados del dataset de entrenamiento y que cada usuario debe comprobar si su uso está permitido. Uso académico | Comprobado en la documentación de torchvision |

## Librerías principales

| Librería | Licencia |
|---|---|
| PyTorch y torchvision | BSD-3-Clause |
| librosa | ISC |
| soundfile | BSD-3-Clause |
| NumPy, pandas, scikit-learn | BSD-3-Clause |
| Matplotlib | Licencia de Matplotlib (basada en PSF) |
| seaborn | BSD-3-Clause |
| SHAP | MIT |
| Gradio | Apache 2.0 |

## Tipografía

| Fuente | Uso | Licencia |
|---|---|---|
| Inter 4.1 (R. Andersson, versión variable en `docs/fuente/inter_variable.woff2`, descargada de la publicación oficial de `rsms/inter`) | Diapositivas y demo, incrustada para que funcionen sin conexión | SIL Open Font License 1.1, copiada en `docs/fuente/inter_licencia.txt` y comprobada en el archivo de la publicación |
| DejaVu Sans | Figuras de matplotlib | Licencia libre de DejaVu (derivada de Bitstream Vera) |

## Logotipos de terceros

| Logotipo | Uso | Licencia | Estado |
|---|---|---|---|
| Universidad de Extremadura y Escuela Politécnica de Cáceres | Portada de la memoria y de la presentación | Marcas de la UEx, usadas solo para identificar el trabajo académico | Sin comprobar las normas de uso de la marca |
| Google Colab (`presentacion/imagenes/colab_logo.svg`) | Diapositiva del entorno de entrenamiento | Marca de Google, usada solo para nombrar el servicio | Sin comprobar las normas de uso de la marca |
| PyTorch (redibujado en `presentacion/imagenes/pytorch_logo.svg`) | Diapositiva del código | Marca de la Linux Foundation, usada solo para nombrar el framework | Sin comprobar las normas de uso de la marca |
| uv (redibujado en `presentacion/imagenes/uv_logo.svg`) | Diapositiva del código | Marca de Astral, usada solo para nombrar la herramienta | Sin comprobar las normas de uso de la marca |
| Icono de archivo YAML (redibujado en `presentacion/imagenes/yaml_icono.svg`) | Diapositiva del código | Icono genérico de un paquete de iconos, facilitado por el autor | Sin comprobar el origen ni la licencia |

Cada recurso nuevo se añade a esta página antes de usarlo, con su licencia comprobada en la fuente.
