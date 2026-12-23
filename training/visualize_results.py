"""Generate PNG charts from the JSON reports produced by compare_methods."""

import argparse
import json
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"
MODULES = ("classification", "clustering", "topics", "vectorization")
GROUPING_METRICS = {
    "ari_all_messages": "ARI",
    "nmi_all_messages": "NMI",
    "silhouette_cosine_assigned": "Silhouette",
    "coverage": "Покриття",
}
QUALITY_METRICS = {
    "classification": {
        "accuracy": "Accuracy",
        "spam_precision": "Precision (спам)",
        "spam_recall": "Recall (спам)",
        "spam_f1": "F1 (спам)",
    },
    "clustering": GROUPING_METRICS,
    "topics": {**GROUPING_METRICS, "keyword_diversity": "Різноманітність ключових слів"},
    "vectorization": {
        "same_topic_nearest_neighbor_accuracy": "Точність найближчого сусіда",
        "same_topic_precision_at_5": "Precision@5",
    },
}
CLASSIFICATION_TIMINGS = {
    "model_load_seconds": "Завантаження моделі й токенізатора",
    "training_setup_seconds": "Підготовка до тренування",
    "training_seconds": "Тренування",
    "load_and_train_seconds": "Завантаження і тренування",
    "threshold_selection_seconds": "Підбір порога",
    "tokenization_seconds": "Токенізація тестових даних",
    "predict_seconds": "Прогнозування",
}
ALGORITHM_TIMINGS = {
    "algorithm_init_seconds": "Ініціалізація",
    "fit_seconds": "Побудова груп або тем",
}
ENCODING_TIMINGS = {
    "model_load_seconds": "Завантаження моделі",
    "encode_seconds": "Кодування повідомлень",
}
GROUP_COUNTS = {"cluster_count": "Групи", "noise_count": "Повідомлення поза групами"}


def save_figure(figure, output):
    figure.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def metric_value(row, key):
    value = row.get(key)
    return value if isinstance(value, (int, float)) and isfinite(value) else None


def plot_metrics(rows, metrics, title, unit, output, *, separate=False):
    available = {
        key: label for key, label in metrics.items()
        if any(metric_value(row, key) is not None for row in rows)
    }
    if not available:
        return False

    figure, axes = plt.subplots(
        1, len(available) if separate else 1, squeeze=False,
        figsize=(max(12, 3.4 * len(available)) if separate else 12,
                 max(3, len(rows) * 0.6 + 1.5)),
        layout="constrained",
    )
    for index, (key, label) in enumerate(available.items()):
        axis = axes[0, index if separate else 0]
        width = 0.65 if separate else 0.8 / len(available)
        offset = 0 if separate else (index - (len(available) - 1) / 2) * width
        pairs = [(position, metric_value(row, key)) for position, row in enumerate(rows)]
        axis.barh(
            [position + offset for position, value in pairs if value is not None],
            [value for _, value in pairs if value is not None],
            height=width, label=label, color=f"C{index % 10}",
        )
        if separate:
            axis.set_title(label)

    for index, axis in enumerate(axes[0]):
        axis.set_yticks(range(len(rows)), [row["method"] for row in rows])
        axis.tick_params(axis="y", labelleft=index == 0)
        axis.invert_yaxis()
        axis.axvline(0, linewidth=0.8, color="0.4")
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        axis.set_xlabel(unit)
    if not separate:
        axes[0, 0].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.suptitle(title)
    save_figure(figure, output)
    return True


def plot_confusion_matrices(rows, output):
    matrices = [row for row in rows if row.get("confusion_matrix")]
    if not matrices:
        return False

    columns = min(len(matrices), 2)
    row_count = (len(matrices) + columns - 1) // columns
    figure = plt.figure(figsize=(5 * columns, 4.4 * row_count), layout="constrained")
    for index, row in enumerate(matrices, start=1):
        axis = figure.add_subplot(row_count, columns, index)
        matrix: list[list[int]] = row["confusion_matrix"]
        labels = row.get("confusion_matrix_labels", [0, 1])
        names = [{0: "Без спаму", 1: "Спам"}.get(label, str(label)) for label in labels]
        percentages = [
            [count / sum(counts) if sum(counts) else 0 for count in counts]
            for counts in matrix
        ]
        axis.imshow(percentages, cmap="Blues", vmin=0, vmax=1)
        axis.set_xticks(range(len(names)), names)
        axis.set_yticks(range(len(names)), names)
        axis.set(xlabel="Прогнозований клас", ylabel="Фактичний клас", title=row["method"])
        for actual, counts in enumerate(matrix):
            for predicted, count in enumerate(counts):
                fraction = percentages[actual][predicted]
                axis.text(
                    predicted, actual, f"{count}\n({fraction:.1%})",
                    ha="center", va="center", color="white" if fraction > 0.55 else "black",
                )
    figure.suptitle("Матриці невідповідностей · кількість і частка фактичного класу")
    save_figure(figure, output)
    return True


def generate_charts(results_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for module in MODULES:
        source = results_dir / f"{module}.json"
        if not source.is_file():
            print(f"Пропущено відсутній звіт {source}")
            continue
        report = json.loads(source.read_text(encoding="utf-8"))
        rows = []
        for row in report.get("results", []):
            if row.get("status") == "ok":
                rows.append(row)
            else:
                print(f"{module}/{row['method']} · {row.get('status', 'unknown')}")

        if module == "classification":
            output = output_dir / "classification_confusion_matrices.png"
            if plot_confusion_matrices(rows, output):
                generated.append(output)

        encodings = [
            dict(row, method=name)
            for name, row in report.get("representations", {}).items()
            if row.get("status") == "ok"
        ]
        timing = CLASSIFICATION_TIMINGS if module == "classification" else ALGORITHM_TIMINGS
        charts = [
            ("quality", rows, QUALITY_METRICS[module], "Метрики якості", "Значення", False),
            ("timing", rows, timing, "Час роботи методів", "Секунди", True),
            ("encoding", encodings, ENCODING_TIMINGS, "Час векторизації", "Секунди", True),
        ]
        if module != "classification":
            charts.append(("counts", rows, GROUP_COUNTS, "Групи та шум", "Кількість", True))
        if module == "vectorization":
            charts.append(("grouping", rows, GROUPING_METRICS, "Якість кластеризації векторів", "Значення", False))
        for suffix, data, metrics, title, unit, separate in charts:
            output = output_dir / f"{module}_{suffix}.png"
            if plot_metrics(data, metrics, f"{title} · {module}", unit, output, separate=separate):
                generated.append(output)
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, help="Defaults to <results-dir>/plots.")
    args = parser.parse_args()
    output_dir = args.output_dir or args.results_dir / "plots"
    charts = generate_charts(args.results_dir, output_dir)
    if not charts:
        parser.exit(1, "У звітах немає даних для побудови графіків.\n")
    print(f"Створено графіків: {len(charts)}. Каталог: {output_dir}")


if __name__ == "__main__":
    main()
