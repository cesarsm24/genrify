# src/genrify

Código reutilizable del proyecto. Los notebooks importan de aquí en lugar de repetir código.

| Módulo | Contenido |
|---|---|
| `datos.py` | Carga de GTZAN, división, trozos y espectrogramas |
| `modelos.py` | CNN propia, ResNet-18 y CNN14 adaptadas a 10 géneros |
| `entrenamiento.py` | Bucle de entrenamiento, validación y parada temprana |
| `aumentado.py` | Data augmentation (SpecAugment, mixup, recortes) |
| `evaluacion.py` | Métricas, matriz de confusión y curvas ROC |
| `explicabilidad.py` | Grad-CAM y SHAP |
| `figuras.py` | Estilo común de las gráficas |

Los módulos se crean a medida que hacen falta. Esta tabla se actualiza con cada uno.
