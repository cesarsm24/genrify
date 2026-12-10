"""Catálogo de experimentos con el nombre de cada configuración y cómo se agrupan.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

La presentación y la memoria leen de aquí el nombre visible de cada YAML de configs/ y el orden
en que se cuentan los experimentos, para que las dos los llamen igual.
"""

# Configuraciones de E1 a E3 en el orden en que se cuentan, con su nombre visible.
BASELINES = [
    ("configs/e1_simple_cnn.yaml", "CNN propia", "E1"),
    ("configs/e2_resnet_frozen.yaml", "ResNet-18 congelada", "E2"),
    ("configs/e2_resnet_fine_tuned.yaml", "ResNet-18 con ajuste fino", "E2"),
    ("configs/e3_cnn14_frozen.yaml", "CNN14 congelada", "E3"),
    ("configs/e3_cnn14_fine_tuned.yaml", "CNN14 con ajuste fino", "E3"),
]

# Factores de E4 con sus valores en orden creciente. La configuración de partida es la de E3.
E4_BASE = "configs/e3_cnn14_frozen.yaml"
E4_FACTORS = {
    "Tasa de aprendizaje": {
        "0,0001": "configs/e4_lr_00001.yaml",
        "0,001": E4_BASE,
        "0,01": "configs/e4_lr_001.yaml",
    },
    "Duración del trozo": {
        "3 s": E4_BASE,
        "5 s": "configs/e4_chunk_5s.yaml",
        "10 s": "configs/e4_chunk_10s.yaml",
    },
    "Dropout": {
        "0,2": "configs/e4_dropout_02.yaml",
        "0,5": E4_BASE,
        "0,7": "configs/e4_dropout_07.yaml",
    },
}

# Técnicas de E5 sobre CNN14 congelada, de menos a más, y su versión con ajuste fino.
E5_FROZEN = {
    "Red congelada": {
        "Ninguna": E4_BASE,
        "Recorte aleatorio": "configs/e5_frozen_crop.yaml",
        "SpecAugment": "configs/e5_frozen_spec_augment.yaml",
        "Mixup": "configs/e5_frozen_mixup.yaml",
        "Las tres": "configs/e5_frozen_all.yaml",
    }
}
E5_FINE_TUNED = "configs/e5_fine_tuned_all.yaml"
