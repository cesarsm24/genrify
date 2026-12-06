# tests

Pruebas automáticas con pytest. Se ejecutan en local con `uv run pytest` y en cada push mediante GitHub Actions.

Cada módulo de `src/genrify/` tiene su archivo `test_<módulo>.py`. Las pruebas usan datos sintéticos pequeños, nunca el dataset completo, para que sean rápidas.
