"""Tablas de la memoria en Markdown, generadas desde los resultados.

Proyecto:   Genrify. Clasificación de géneros musicales con CNN y transfer learning
Asignatura: Aprendizaje Automático y Profundo
            Máster en Ingeniería Informática, Universidad de Extremadura
Autor:      César Sánchez Montes
Curso:      2026/2027
Licencia:   MIT

Los capítulos de memoria/ y el README principal marcan cada tabla con un comentario de inicio
y otro de fin, por ejemplo <!-- tabla:e4 --> y <!-- /tabla:e4 -->. Este script sustituye lo que
hay entre los dos por la tabla calculada desde resultados/, así ninguna cifra se copia a mano.
Con --check no escribe nada y falla si algún archivo no está al día.

Uso: uv run poe docs (o con --check para solo comprobar)
"""

import argparse
import logging
import re
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from genrify import figures, paths, tables
from genrify.cli import run_name
from genrify.config import load_config
from genrify.data.gtzan import GENRES, genre_of, read_split
from genrify.experiments import BASELINES, E4_BASE, E4_FACTORS, E5_FINE_TUNED, E5_FROZEN
from genrify.prediction import build_model

logger = logging.getLogger(__name__)

# Archivos con tablas, relativos a la raíz del repositorio.
DOCUMENTS = ["README.md", "memoria/*.md"]

# Configuración elegida al cerrar E5, la que se evalúa en test.
CHOSEN = E5_FROZEN["Red congelada"]["Las tres"]

# Nombre de cada técnica de E5 dentro de una frase.
TECHNIQUES = {
    "Recorte aleatorio": "recorte aleatorio",
    "SpecAugment": "SpecAugment",
    "Mixup": "mixup",
    "Las tres": "las tres técnicas",
}

# Confusiones de test que se listan, las más frecuentes.
TOP_CONFUSIONS = 8

# La tabla queda separada de cada marca por una línea en blanco, para que GitHub la lea como
# tabla y no como parte del comentario.
MARKER = re.compile(
    r"(<!-- tabla:(?P<name>[a-z0-9_]+) -->\n)(.*?)(<!-- /tabla:(?P=name) -->)", re.S
)

ACCURACY = "Accuracy por canción"
F1 = "F1 macro"
METRICS = {"accuracy": ACCURACY, "f1_macro": F1}
SPREAD = {ACCURACY: "accuracy_std", F1: "f1_macro_std"}


def overview(split: str) -> pd.DataFrame:
    """Media y desviación de cada configuración en una partición, indexadas por su YAML."""
    summary = pd.read_csv(paths.results_dir() / "resumen.csv")
    return tables.seed_summary(summary[summary["split"] == split]).set_index("config")


def metric_rows(rows: list[dict], data: pd.DataFrame) -> pd.DataFrame:
    """Añade a cada fila la accuracy y el F1 macro de su configuración, con su desviación."""
    table = []
    for row in rows:
        config = row.pop("_config")
        result = data.loc[config]
        table.append(
            {
                **row,
                ACCURACY: result["accuracy"],
                "accuracy_std": result["accuracy_std"],
                F1: result["f1_macro"],
                "f1_macro_std": result["f1_macro_std"],
            }
        )
    return pd.DataFrame(table)


def thousands(value: int) -> str:
    """Entero con punto de miles, como en el resto de textos en español."""
    return f"{value:,}".replace(",", ".")


def trainable_parameters(config_path: str) -> tuple[int, int]:
    """Parámetros totales y entrenables de la red de una configuración, sin descargar pesos."""
    model = build_model(load_config(config_path))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def split_table() -> str:
    """Fragmentos de cada género en cada partición de la división filtrada."""
    split = read_split()
    names = {"train": "Entrenamiento", "valid": "Validación", "test": "Test"}
    rows = [
        {
            "Género": figures.GENRE_NAMES[genre],
            **{
                label: sum(genre_of(clip) == genre for clip in split[part])
                for part, label in names.items()
            },
        }
        for genre in GENRES
    ]
    rows.append({"Género": "**Total**", **{label: len(split[p]) for p, label in names.items()}})
    df = pd.DataFrame(rows)
    for label in names.values():
        df[label] = df[label].astype(str)
    df.iloc[-1, 1:] = [f"**{value}**" for value in df.iloc[-1, 1:]]
    return aligned(df, right=list(names.values()))


def aligned(df: pd.DataFrame, right: list[str]) -> str:
    """Tabla Markdown de texto ya formateado, con las columnas indicadas a la derecha."""
    header = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---:" if c in right else "---" for c in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def baselines_table() -> str:
    """E1 a E3 en validación, con los parámetros que entrena cada variante."""
    rows = []
    for config, name, experiment in BASELINES:
        total, trainable = trainable_parameters(config)
        rows.append(
            {
                "_config": config,
                "Experimento": experiment,
                "Modelo": name,
                "Parámetros": thousands(total),
                "Entrenables": thousands(trainable),
            }
        )
    df = metric_rows(rows, overview("valid"))
    return tables.markdown_table(df, [ACCURACY, F1], SPREAD, ["Parámetros", "Entrenables"])


def factor_table(groups: dict[str, dict[str, str]], base: str, label: str) -> str:
    """Variantes de un experimento frente a su configuración de partida, en validación."""
    data = overview("valid")
    rows, differences = [], []
    for group, variants in groups.items():
        for value, config in variants.items():
            rows.append({"_config": config, label: group, "Valor": value})
            differences.append(difference(data, config, base))
    df = metric_rows(rows, data)
    df["Diferencia (puntos)"] = differences
    return tables.markdown_table(df, [ACCURACY, F1], SPREAD, ["Diferencia (puntos)"])


def difference(data: pd.DataFrame, config: str, base: str) -> str:
    """Puntos de accuracy de una configuración sobre la de partida, que se marca como tal."""
    if config == base:
        return "partida"
    return tables.points(data.loc[config, "accuracy"] - data.loc[base, "accuracy"])


def e4_table() -> str:
    """Factores de E4 sobre CNN14 congelada."""
    return factor_table(E4_FACTORS, E4_BASE, "Factor")


def e5_table() -> str:
    """Técnicas de E5 sobre CNN14 congelada y las tres juntas con ajuste fino."""
    frozen = {"Congelada": E5_FROZEN["Red congelada"]}
    fine_tuned = {
        "Ajuste fino": {"Ninguna": "configs/e3_cnn14_fine_tuned.yaml", "Las tres": E5_FINE_TUNED}
    }
    data = overview("valid")
    rows, differences = [], []
    for network, techniques in {**frozen, **fine_tuned}.items():
        base = techniques["Ninguna"]
        for technique, config in techniques.items():
            rows.append({"_config": config, "Red": network, "Técnica": technique})
            differences.append(difference(data, config, base))
    df = metric_rows(rows, data)
    df["Diferencia (puntos)"] = differences
    return tables.markdown_table(df, [ACCURACY, F1], SPREAD, ["Diferencia (puntos)"])


def results_table() -> str:
    """Todas las configuraciones en validación, de E1 a E5."""
    rows = [{"_config": c, "Experimento": e, "Configuración": n} for c, n, e in BASELINES]
    names = {"Tasa de aprendizaje": "tasa de aprendizaje", "Duración del trozo": "trozos de"}
    for factor, variants in E4_FACTORS.items():
        for value, config in variants.items():
            if config != E4_BASE:
                text = f"{names.get(factor, factor.lower())} {value}"
                rows.append(
                    {
                        "_config": config,
                        "Experimento": "E4",
                        "Configuración": f"CNN14 congelada, {text}",
                    }
                )
    for technique, config in E5_FROZEN["Red congelada"].items():
        if config != E4_BASE:
            rows.append(
                {
                    "_config": config,
                    "Experimento": "E5",
                    "Configuración": f"CNN14 congelada, {TECHNIQUES[technique]}",
                }
            )
    rows.append(
        {
            "_config": E5_FINE_TUNED,
            "Experimento": "E5",
            "Configuración": f"CNN14 con ajuste fino, {TECHNIQUES['Las tres']}",
        }
    )
    df = metric_rows(rows, overview("valid"))
    return tables.markdown_table(df, [ACCURACY, F1], spread=SPREAD)


def test_table() -> str:
    """Configuración elegida en validación y en test."""
    split = read_split()
    df = pd.concat(
        [
            metric_rows(
                [{"_config": CHOSEN, "Partición": label, "Canciones": str(len(split[part]))}],
                overview(part),
            )
            for part, label in (("valid", "Validación"), ("test", "Test"))
        ],
        ignore_index=True,
    )
    return tables.markdown_table(df, [ACCURACY, F1], spread=SPREAD)


def test_predictions() -> list[pd.DataFrame]:
    """Predicciones por canción en test de cada semilla de la configuración elegida."""
    config = load_config(CHOSEN)
    return [
        pd.read_csv(paths.results_dir() / f"{run_name(config, seed)}_test.csv")
        for seed in config["seeds"]
    ]


def genre_table() -> str:
    """Precision, recall y F1 de cada género en test, de mayor a menor F1."""
    per_seed = [
        np.stack(
            precision_recall_fscore_support(
                p["genre"], p["predicted"], labels=list(GENRES), zero_division=0
            )[:3]
        )
        for p in test_predictions()
    ]
    stacked = np.stack(per_seed)
    mean, std = stacked.mean(axis=0), stacked.std(axis=0, ddof=1)
    names = ["Precision", "Recall", "F1"]
    df = pd.DataFrame({"Género": [figures.GENRE_NAMES[g] for g in GENRES]})
    for i, name in enumerate(names):
        df[name] = mean[i]
        df[f"{name}_std"] = std[i]
    df = df.sort_values("F1", ascending=False, kind="stable")
    return tables.markdown_table(df, names, spread={n: f"{n}_std" for n in names})


def confusion_table() -> str:
    """Confusiones más frecuentes en test, sumando las canciones de las tres semillas."""
    predictions = pd.concat(test_predictions(), ignore_index=True)
    errors = predictions[predictions["genre"] != predictions["predicted"]]
    counts = errors.groupby(["genre", "predicted"]).size()
    shares = counts / predictions["genre"].value_counts().reindex(counts.index, level=0)
    # De más a menos canciones y, a igualdad, por orden alfabético, como en el notebook de E6.
    order = counts.sort_values(ascending=False, kind="stable").index[:TOP_CONFUSIONS]
    df = pd.DataFrame(
        [
            {
                "Género real": figures.GENRE_NAMES[real],
                "Género predicho": figures.GENRE_NAMES[predicted],
                "Canciones": str(counts[(real, predicted)]),
                "% del género real": tables.percentage(shares[(real, predicted)]),
            }
            for real, predicted in order
        ]
    )
    return aligned(df, right=["Canciones", "% del género real"])


def shap_table() -> str:
    """Parte de la importancia SHAP de cada género que cae en cada rango de frecuencia."""
    data = pd.read_csv(paths.results_dir() / "e7_shap_bandas.csv")
    bands = list(dict.fromkeys(data["band"]))
    pivot = data.pivot(index="genre", columns="band", values="importance").loc[GENRES, bands]
    df = pd.DataFrame({"Género": [figures.GENRE_NAMES[g] for g in GENRES]})
    for band in bands:
        df[band] = [tables.percentage(v) for v in pivot[band]]
    # La negrita marca el rango con más importancia de cada género.
    for i, genre in enumerate(GENRES):
        best = bands[int(np.argmax(pivot.loc[genre].to_numpy()))]
        df.loc[i, best] = f"**{df.loc[i, best]}**"
    return aligned(df, right=bands)


def headline_table() -> str:
    """Resumen del recorrido, de E1 a la evaluación en test."""
    steps = [
        ("E1", "CNN propia desde cero", "valid", "configs/e1_simple_cnn.yaml"),
        (
            "E2",
            "ResNet-18 de ImageNet con ajuste fino",
            "valid",
            "configs/e2_resnet_fine_tuned.yaml",
        ),
        ("E3", "CNN14 de AudioSet congelada", "valid", E4_BASE),
        ("E5", "CNN14 congelada con data augmentation", "valid", CHOSEN),
        ("E6", "La misma red, evaluada una sola vez", "test", CHOSEN),
    ]
    parts = {"valid": "Validación", "test": "Test"}
    df = pd.concat(
        [
            metric_rows(
                [{"_config": config, "Paso": step, "Modelo": name, "Partición": parts[part]}],
                overview(part),
            )
            for step, name, part, config in steps
        ],
        ignore_index=True,
    )
    return tables.markdown_table(df, [ACCURACY, F1], spread=SPREAD)


def key_figures() -> str:
    """Tres cifras clave para la portada del README, en una tabla centrada de una fila."""
    valid, test = overview("valid"), overview("test")
    gain = valid.loc[E4_BASE, "accuracy"] - valid.loc["configs/e1_simple_cnn.yaml", "accuracy"]
    total, trainable = trainable_parameters(CHOSEN)
    # percentage escribe un decimal con coma, así que el total entre 10⁸ da los millones.
    millions = tables.percentage(total / 1e8).replace(" %", "")
    figures_row = [
        tables.percentage(test.loc[CHOSEN, "accuracy"]),
        f"{tables.points(gain)} puntos",
        thousands(trainable),
    ]
    notes = [
        "de accuracy por canción en test",
        "de CNN14 de AudioSet sobre la CNN desde cero, en validación",
        f"parámetros entrenados de {millions} millones",
    ]
    return "\n".join(
        [
            "| " + " | ".join(f"**{value}**" for value in figures_row) + " |",
            "|:---:|:---:|:---:|",
            "| " + " | ".join(notes) + " |",
        ]
    )


TABLES: dict[str, Callable[[], str]] = {
    "cifras": key_figures,
    "particiones": split_table,
    "resumen": headline_table,
    "e1_e3": baselines_table,
    "e4": e4_table,
    "e5": e5_table,
    "validacion": results_table,
    "e6": test_table,
    "e6_generos": genre_table,
    "e6_confusiones": confusion_table,
    "e7_shap": shap_table,
}


def fill(text: str, cache: dict[str, str]) -> str:
    """Sustituye el contenido de cada marca por su tabla.

    Raises:
        ValueError: Si una marca no corresponde a ninguna tabla.
    """

    def replace(match: re.Match) -> str:
        name = match.group("name")
        if name not in TABLES:
            raise ValueError(f"Tabla desconocida: {name}. Disponibles: {sorted(TABLES)}")
        if name not in cache:
            cache[name] = TABLES[name]()
        return f"{match.group(1)}\n{cache[name]}\n\n{match.group(4)}"

    return MARKER.sub(replace, text)


def documents() -> list[Path]:
    """Archivos de la memoria y README principal que pueden llevar tablas."""
    return sorted({p for pattern in DOCUMENTS for p in paths.ROOT.glob(pattern)})


def build(check: bool = False) -> list[Path]:
    """Rellena las tablas de todos los documentos.

    Args:
        check: No escribe nada y solo indica qué archivos no están al día.

    Returns:
        Archivos que han cambiado o que cambiarían.
    """
    cache: dict[str, str] = {}
    changed = []
    for path in documents():
        old = path.read_text(encoding="utf-8")
        new = fill(old, cache)
        if new != old:
            changed.append(path)
            if not check:
                path.write_text(new, encoding="utf-8")
    return changed


def main() -> None:
    """Punto de entrada de uv run poe docs."""
    parser = argparse.ArgumentParser(description="Tablas de la memoria")
    parser.add_argument("--check", action="store_true", help="Solo comprueba que están al día")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    changed = build(check=args.check)
    for path in changed:
        relative = path.relative_to(paths.ROOT)
        logger.info("%s %s", "Desfasado" if args.check else "Actualizado", relative)
    if args.check and changed:
        sys.exit(1)
    if not changed:
        logger.info("Todas las tablas están al día")


if __name__ == "__main__":
    main()
