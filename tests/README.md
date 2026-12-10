# tests

Pruebas automáticas con pytest. Se ejecutan en local con `uv run pytest` y en cada push mediante GitHub Actions.

Cada archivo `test_<nombre>.py` prueba el módulo del mismo nombre, salvo `test_training.py` (bucle de entrenamiento y órdenes de `cli.py`), `test_models.py` (las tres redes), `test_split.py` (`gtzan.py` y la división) y `test_spectrogram.py` (también `audio.py`) y `test_configs.py` (los YAML de `configs/`). `test_demo.py` y `test_slides.py` prueban la demo y la presentación. Las pruebas usan datos sintéticos pequeños, nunca el dataset completo, para que sean rápidas.
