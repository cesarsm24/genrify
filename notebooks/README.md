# notebooks

Experimentos numerados. Se ejecutan en orden y se guardan con sus salidas, para que los resultados se vean sin volver a entrenar. Los que entrenan se ejecutan en Google Colab.

| Notebook | Experimento (ver `SPEC.md`) | Produce |
|---|---|---|
| `01_datos` | Exploración de GTZAN, división y espectrogramas | Espectrograma por género |
| `02_cnn_cero` | E1 | Curvas de aprendizaje |
| `03_transfer` | E2 y E3 | Tabla comparativa |
| `04_ajustes` | E4 y E5 | Tablas de hiperparámetros y data augmentation |
| `05_evaluacion` | E6, y E8 si da tiempo | Matriz de confusión, curvas ROC y, opcionalmente, ensemble |
| `06_explicabilidad` | E7 | Mapas Grad-CAM y SHAP |
