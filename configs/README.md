# configs

Un archivo YAML por experimento con todos sus parámetros, más los de la demo y los pesos publicados. La referencia de cada clave y de cada archivo está en [`docs/uso.md`](../docs/uso.md#configuración), y la división fija de GTZAN en [`particiones/README.md`](particiones/README.md).

## slides.yaml

Parámetros de la presentación (`presentacion/slides.py`). No hereda de `base.yaml`.

| Clave | Valor | Qué controla |
|---|---|---|
| `weights` | e1_simple_cnn_s42.pt | Pesos con los que se calcula el ejemplo de la diapositiva del proceso |
| `example` | metal/metal.00016.wav | Canción de validación del ejemplo, en la que E1 acierta todos los trozos |
| `chosen` | configs/e5_frozen_all.yaml | Configuración elegida en validación al cerrar E5, que se destaca en su gráfica |
| `max_seconds` | 30 | Segundos que se analizan del ejemplo |
| `vote_top` | 3 | Géneros que se muestran en la votación del ejemplo |
| `output` | presentacion/presentacion.html | Archivo que se genera |
