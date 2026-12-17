"""App de Gradio para clasificar canciones en directo y jugar con el público.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

La pestaña principal clasifica un audio subido o uno de los ejemplos y enseña el género de la
canción, las probabilidades, la línea de tiempo por trozos y el espectrograma de cada trozo
con su mapa Grad-CAM.
La pestaña de juego hace sonar un trozo de un ejemplo, el público elige un género y después se
muestran la respuesta del modelo y el género real.

Funciona sin conexión. Los pesos, los ejemplos y el logo se leen del disco, y Gradio no envía
estadísticas de uso. Los parámetros están en configs/demo.yaml.

Los ejemplos y el juego salen de GTZAN. Sin GTZAN en el disco la app sigue funcionando con
audios propios, así basta con los pesos de uv run poe download-models para probarla.

Uso: uv run poe demo
"""

import functools
import logging
from typing import Any

import gradio as gr
import numpy as np
from views import (
    chunk_figure,
    chunk_html,
    empty_html,
    legend_html,
    loader_head,
    logo_html,
    pick_examples,
    probability_rows,
    prompt_html,
    reveal_html,
    reveal_waiting_html,
    score_html,
    stylesheet,
    timeline_figure,
    verdict_html,
)

from genrify import explainability, figures, paths
from genrify.config import load_config
from genrify.data.audio import load_audio
from genrify.data.gtzan import GENRES, genre_of, read_split
from genrify.environment import select_device
from genrify.prediction import GenreClassifier, Prediction

logger = logging.getLogger(__name__)

LOGO = paths.ROOT / "docs" / "logo" / "genrify_horizontal_claro.svg"
ICON = paths.ROOT / "docs" / "logo" / "genrify_icono.png"
FONT = paths.ROOT / "docs" / "fuente" / "inter_variable.woff2"
# Fuerza el tema claro aunque el sistema esté en modo oscuro, porque se proyecta, y quita la
# pantalla de carga cuando la app ya está montada.
LIGHT_MODE_JS = """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url.href);
    return;
  }
  const pick = document.querySelector(".example-pick input");
  if (pick) pick.placeholder = "Elegir un ejemplo";
  const loader = document.getElementById("genrify-loader");
  if (loader) {
    loader.classList.add("is-done");
    setTimeout(() => loader.remove(), 400);
  }
}
"""
# Salidas de Demo.analyze: veredicto, barras, detalle, espectrograma, leyenda, deslizador,
# texto del trozo, figura del trozo y predicción.
ANALYSIS_OUTPUTS = 9
NEW_SCORE = {"audience": 0, "network": 0, "rounds": 0}


class Demo:
    """Estado compartido de la app: el modelo, los ejemplos y sus resultados."""

    def __init__(self, settings: dict[str, Any], classifier: GenreClassifier) -> None:
        """Prepara la demo.

        Args:
            settings: Contenido de configs/demo.yaml, con la sección gradcam (capa de cada
                arquitectura y opacidad del mapa) tomada de configs/e7_explainability.yaml.
            classifier: Modelo cargado.
        """
        self.settings = settings
        self.classifier = classifier
        examples = settings["examples"]
        self.examples = (
            pick_examples(
                read_split()[examples["partition"]], examples["per_genre"], examples["seed"]
            )
            if paths.gtzan_dir().is_dir()
            else {}
        )
        self.rng = np.random.default_rng()

    @property
    def chunk_seconds(self) -> float:
        """Duración de cada trozo del modelo."""
        return self.classifier.config["audio"]["chunk_seconds"]

    def example_path(self, name: str) -> str:
        """Ruta absoluta del audio de un ejemplo."""
        return str(paths.gtzan_dir() / self.examples[name])

    def analyze_example(self, name: str | None) -> tuple:
        """Carga y analiza un ejemplo. Si el desplegable queda vacío, no cambia nada."""
        if name is None:
            return (gr.skip(),) * (1 + ANALYSIS_OUTPUTS)
        path = self.example_path(name)
        return (path, *self.analyze(path, name))

    @functools.lru_cache(maxsize=64)  # noqa: B019
    def predict(self, path: str) -> Prediction:
        """Clasifica un audio. Los ejemplos se calculan una sola vez."""
        return self.classifier.predict_file(path, self.settings["max_seconds"])

    def grad_cam(self, prediction: Prediction, chunk: int) -> np.ndarray:
        """Mapa Grad-CAM de un trozo para el género que la red le asigna."""
        classifier = self.classifier
        inputs = classifier.inputs(
            prediction.spectrogram, [prediction.starts[chunk]], prediction.size
        )
        layer = self.settings["gradcam"]["layers"][classifier.config["model"]]
        target = int(prediction.chunk_probabilities[chunk].argmax())
        return explainability.grad_cam(
            classifier.model, inputs.to(classifier.device), layer, [target]
        )[0]

    def figures_for(self, prediction: Prediction, chunk: int) -> tuple[Any, Any]:
        """Espectrograma completo y del trozo elegido con su Grad-CAM."""
        spec = self.classifier.config["spectrogram"]
        rate = self.classifier.sample_rate
        cam = self.grad_cam(prediction, chunk)
        return (
            timeline_figure(prediction, spec, rate, chunk),
            chunk_figure(prediction, spec, rate, chunk, cam, self.settings["gradcam"]["alpha"]),
        )

    def analyze(self, audio: str | None, example: str | None) -> tuple:
        """Clasifica el audio y prepara todas las piezas de resultados."""
        if not audio:
            raise gr.Error("No hay audio. Se puede subir uno o elegir un ejemplo.")
        try:
            prediction = self.predict(audio)
        except ValueError as error:
            raise gr.Error(f"{error}. Hace falta un audio más largo.") from error
        truth = genre_of(self.examples[example]) if example else None
        chunk = int(np.argmax(prediction.chunk_probabilities.max(axis=1)))
        spectrogram, detail = self.figures_for(prediction, chunk)
        return (
            verdict_html(prediction, self.chunk_seconds, truth),
            probability_rows(prediction.probabilities),
            gr.Column(visible=True),
            spectrogram,
            legend_html(prediction),
            gr.Slider(minimum=1, maximum=len(prediction.starts), value=chunk + 1, step=1),
            chunk_html(prediction, chunk),
            detail,
            prediction,
        )

    def select_chunk(self, number: int, prediction: Prediction | None) -> tuple:
        """Mueve el recuadro y actualiza el detalle al elegir otro trozo."""
        if prediction is None:
            return (gr.skip(),) * 3
        chunk = int(number) - 1
        spectrogram, detail = self.figures_for(prediction, chunk)
        return spectrogram, chunk_html(prediction, chunk), detail

    def new_round(self) -> tuple:
        """Elige un trozo al azar de un ejemplo y lo hace sonar."""
        name = self.rng.choice(list(self.examples))
        path = self.example_path(name)
        prediction = self.predict(path)
        chunk = int(self.rng.integers(len(prediction.starts)))
        start, end = prediction.chunk_seconds(chunk)
        rate = self.classifier.sample_rate
        signal = load_audio(path, rate)[round(start * rate) : round(end * rate)]
        round_state = {"clip": self.examples[name], "path": path, "chunk": chunk}
        buttons = [gr.Button(interactive=True) for _ in GENRES]
        player = gr.Audio(value=(rate, signal))
        return (player, prompt_html(True), reveal_waiting_html(), round_state, *buttons)

    def answer(self, guess: str, round_state: dict | None, score: dict[str, int]) -> tuple:
        """Comprueba la respuesta del público y la del modelo y actualiza el marcador."""
        if round_state is None:
            return (gr.skip(),) * (5 + len(GENRES))
        prediction = self.predict(round_state["path"])
        probabilities = prediction.chunk_probabilities[round_state["chunk"]]
        net = GENRES[int(probabilities.argmax())]
        truth = genre_of(round_state["clip"])
        score = {
            "audience": score["audience"] + (guess == truth),
            "network": score["network"] + (net == truth),
            "rounds": score["rounds"] + 1,
        }
        buttons = [gr.Button(interactive=False) for _ in GENRES]
        return (
            reveal_html(guess, net, truth, float(probabilities.max())),
            score_html(score),
            score,
            None,
            prompt_html(False, played=True),
            *buttons,
        )


def section(title: str, note: str = "") -> gr.HTML:
    """Título de una sección con una nota opcional debajo."""
    text = f"<h3>{title}</h3>" + (f"<p>{note}</p>" if note else "")
    return gr.HTML(f'<div class="section-title">{text}</div>')


def build(demo: Demo) -> gr.Blocks:
    """Monta la interfaz y conecta los eventos."""
    # Las copias temporales de los audios se borran al cumplir cache_seconds y al cerrar la app.
    cache = demo.settings["cache_seconds"]
    with gr.Blocks(title="Genrify", analytics_enabled=False, delete_cache=(cache, cache)) as blocks:
        gr.HTML(logo_html(LOGO))
        with gr.Tabs():
            with gr.Tab("Analizar una canción"):
                analysis_tab(demo)
            # El juego hace sonar trozos de los ejemplos, así que sin GTZAN no se muestra.
            if demo.examples:
                with gr.Tab("Adivinar el género"):
                    game_tab(demo)
    return blocks


def analysis_tab(demo: Demo) -> None:
    """Pestaña principal: audio, género, probabilidades, trozos y espectrogramas."""
    prediction = gr.State(None)
    with gr.Row(equal_height=False, elem_classes=["split"]):
        with gr.Column(scale=5, min_width=0):
            section("Canción", f"Se analizan como mucho {demo.settings['max_seconds']} s.")
            example = gr.Dropdown(
                choices=list(demo.examples),
                value=None,
                label="Ejemplos",
                elem_classes=["example-pick"],
                info="Canciones de GTZAN que el modelo no ha visto al entrenar. Se analizan al "
                "elegirlas.",
                interactive=True,
                visible=bool(demo.examples),
            )
            audio = gr.Audio(
                type="filepath",
                sources=["upload"],
                label="O un audio propio" if demo.examples else "Un audio propio",
                elem_classes=["audio-drop"],
            )
            run = gr.Button("Analizar", variant="primary", size="lg")
        with gr.Column(scale=7, min_width=0):
            verdict = gr.HTML(empty_html())
            bars = gr.HTML("")
    with gr.Column(visible=False) as details:
        section(
            "Género de cada trozo",
            f"Arriba, el espectrograma mel que recibe el modelo. Debajo, el género que oye en cada "
            f"trozo de {demo.chunk_seconds:g} s, que se solapan a la mitad. El recuadro marca el "
            "trozo elegido, que al principio es aquel en el que el modelo está más seguro.",
        )
        spectrogram = gr.Plot(show_label=False)
        legend = gr.HTML("")
        section(
            "Trozo elegido",
            "Su espectrograma con el mapa Grad-CAM del género que elige la red, en claro lo que "
            "más pesa, y los tres géneros más probables.",
        )
        with gr.Row(equal_height=False, elem_classes=["split"]):
            with gr.Column(scale=5, min_width=0):
                chunk_number = gr.Slider(1, 2, value=1, step=1, label="Trozo")
                chunk_info = gr.HTML("")
            with gr.Column(scale=7, min_width=0):
                chunk_plot = gr.Plot(show_label=False)

    results = [
        verdict,
        bars,
        details,
        spectrogram,
        legend,
        chunk_number,
        chunk_info,
        chunk_plot,
        prediction,
    ]
    # Elegir un ejemplo lo carga y lo analiza, para no tener que pulsar dos veces en directo.
    example.input(demo.analyze_example, inputs=example, outputs=[audio, *results])
    # Un audio propio no es ningún ejemplo, así que no hay género real que mostrar.
    audio.upload(lambda: None, outputs=example)
    audio.clear(lambda: None, outputs=example)
    run.click(demo.analyze, inputs=[audio, example], outputs=results)
    # El trozo se redibuja mientras se arrastra. Solo se atiende la última posición, para que
    # las peticiones no se acumulen, y sin indicador de carga, que haría parpadear las figuras.
    chunk_number.input(
        demo.select_chunk,
        inputs=[chunk_number, prediction],
        outputs=[spectrogram, chunk_info, chunk_plot],
        trigger_mode="always_last",
        show_progress="hidden",
    )


def game_tab(demo: Demo) -> None:
    """Pestaña de juego. Suena un trozo, el público elige y se revela la respuesta."""
    round_state = gr.State(None)
    score = gr.State(dict(NEW_SCORE))
    with gr.Row(equal_height=False, elem_classes=["split"]):
        with gr.Column(scale=6, min_width=0):
            section(
                "Ronda",
                f"Suena un trozo de {demo.chunk_seconds:g} s de un ejemplo al azar. El público "
                "elige un género y después se ve qué ha dicho el modelo.",
            )
            listen = gr.Button("Escuchar un trozo", variant="primary", size="lg")
            player = gr.Audio(
                autoplay=True,
                interactive=False,
                show_label=False,
                elem_classes=["game-player"],
            )
            prompt = gr.HTML(prompt_html(False))
            with gr.Row(elem_classes=["genre-grid"]):
                buttons = [
                    gr.Button(
                        figures.GENRE_NAMES[genre],
                        interactive=False,
                        min_width=0,
                        elem_classes=["genre-pick", f"genre-{genre}"],
                    )
                    for genre in GENRES
                ]
        with gr.Column(scale=6, min_width=0):
            board = gr.HTML(score_html(NEW_SCORE))
            reveal = gr.HTML(reveal_waiting_html(), elem_classes=["reveal-box"])

    listen.click(demo.new_round, outputs=[player, prompt, reveal, round_state, *buttons])
    for genre, button in zip(GENRES, buttons, strict=True):
        button.click(
            functools.partial(demo.answer, genre),
            inputs=[round_state, score],
            outputs=[reveal, board, score, round_state, prompt, *buttons],
        )


def theme() -> gr.themes.Base:
    """Tema claro con la tinta de la marca y sin sombras ni bordes de bloque."""
    white = "#ffffff"
    return gr.themes.Base(
        font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
        font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
        text_size=gr.themes.sizes.text_lg,
        radius_size=gr.themes.sizes.radius_sm,
    ).set(
        body_background_fill=white,
        body_text_color=figures.TEXT,
        body_text_color_subdued=figures.TEXT_SECONDARY,
        background_fill_primary=white,
        background_fill_secondary=figures.SOFT_BACKGROUND,
        block_background_fill=white,
        block_border_width="0px",
        block_shadow="none",
        block_label_background_fill=white,
        block_label_text_color=figures.TEXT_SECONDARY,
        block_title_text_color=figures.TEXT,
        border_color_primary=figures.GRID,
        border_color_accent=figures.INK,
        color_accent=figures.INK,
        color_accent_soft=figures.SOFT_BACKGROUND,
        button_primary_background_fill=figures.INK,
        button_primary_background_fill_hover=figures.TEXT,
        button_primary_text_color=white,
        button_primary_border_color=figures.INK,
        button_secondary_background_fill=white,
        button_secondary_background_fill_hover=figures.SOFT_BACKGROUND,
        button_secondary_border_color=figures.GRID,
        button_secondary_text_color=figures.TEXT,
        input_background_fill=white,
        panel_background_fill=white,
        panel_border_width="0px",
        slider_color=figures.INK,
        link_text_color=figures.INK,
    )


def warm_up(classifier: GenreClassifier) -> None:
    """Clasifica unos segundos de ruido antes de abrir la app.

    La primera llamada compila funciones de librosa y prepara la GPU, y tarda unos segundos.
    Así no le toca al primer análisis en directo. El ruido sirve igual que una canción y no
    depende de que GTZAN esté en el disco.
    """
    seconds = classifier.config["audio"]["chunk_seconds"] * 2
    noise = np.random.default_rng(0).uniform(-0.1, 0.1, round(seconds * classifier.sample_rate))
    classifier.predict_signal(noise.astype(np.float32))


def main() -> None:
    """Carga el modelo de configs/demo.yaml y abre la app en local."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = load_config("demo.yaml")
    # La capa y la opacidad de Grad-CAM son las de E7, para que la demo dibuje los mismos mapas.
    explanation = load_config("e7_explainability.yaml")
    settings["gradcam"] = {
        "layers": explanation["gradcam_layers"],
        "alpha": explanation["overlay_alpha"],
    }
    figures.apply_style()
    weights = paths.models_dir() / settings["weights"]
    if not weights.exists():
        raise SystemExit(f"No hay pesos en {weights}. Se descargan con uv run poe download-models.")
    classifier = GenreClassifier.from_file(weights, select_device(settings["device"]))
    logger.info("Modelo %s en %s", weights.name, classifier.device)
    warm_up(classifier)
    build(Demo(settings, classifier)).launch(
        server_name="127.0.0.1",
        server_port=settings["server_port"],
        theme=theme(),
        css=stylesheet(FONT),
        js=LIGHT_MODE_JS,
        favicon_path=str(ICON),
        head='<link rel="icon" type="image/png" href="/favicon.ico">' + loader_head(),
        allowed_paths=[str(paths.gtzan_dir())],
        footer_links=[],
    )


if __name__ == "__main__":
    main()
