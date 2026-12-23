"""Plot the parameter grids from a clustering tuning report."""

import argparse
import json
from pathlib import Path

from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from training.visualize_results import DEFAULT_RESULTS, metric_value, plt, save_figure


ALGORITHMS = {"dbscan": "eps", "hdbscan": "min_cluster_size"}
METRICS = {
    "ari_all_messages": ("ARI", ".4f"),
    "nmi_all_messages": ("NMI", ".3f"),
    "coverage": ("Покриття", ".1%"),
    "cluster_count": ("Кількість кластерів", ".0f"),
    "noise_count": ("Повідомлення поза кластерами", ".0f"),
}


def _metric_scales(sections, sample_size):
    trials = [trial for section in sections.values() for trial in section["trials"]]

    def max_magnitude(key):
        return max((abs(metric_value(trial, key) or 0) for trial in trials), default=0)

    ari_limit = max_magnitude("ari_all_messages") or 1
    return {
        "ari_all_messages": Normalize(-ari_limit, ari_limit),
        "nmi_all_messages": Normalize(0, max_magnitude("nmi_all_messages") or 1),
        "coverage": Normalize(0, 1),
        "cluster_count": Normalize(0, max_magnitude("cluster_count") or 1),
        "noise_count": Normalize(0, sample_size or 1),
    }


def _plot_grid(section, name, x_param, scales, report, output):
    trials = {
        (trial["parameters"][x_param], trial["parameters"]["min_samples"]): trial
        for trial in section["trials"]
    }
    xs = sorted({x for x, _ in trials})
    ys = sorted({y for _, y in trials})
    x_indices = {value: index for index, value in enumerate(xs)}
    y_indices = {value: index for index, value in enumerate(ys)}

    figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    figure.suptitle(
        f'{name.upper()} · {report["embedding"]} · {report["sample_size"]} повідомлень',
        fontsize=16,
    )

    for axis, (key, (title, fmt)) in zip(axes.flat, METRICS.items()):
        values = np.full((len(ys), len(xs)), np.nan)
        for (x, y), trial in trials.items():
            value = metric_value(trial, key)
            if value is not None:
                values[y_indices[y], x_indices[x]] = value

        image = axis.imshow(
            np.ma.masked_invalid(values),
            cmap="RdBu" if key == "ari_all_messages" else "Blues",
            norm=scales[key], interpolation="nearest", aspect="auto", origin="lower",
        )
        axis.set_facecolor("#e7e9ed")
        axis.set_xticks(range(len(xs)), [str(x) for x in xs], rotation=30 if len(xs) > 6 else 0)
        axis.set_yticks(range(len(ys)), [str(y) for y in ys])
        axis.set(xlabel=x_param, ylabel="min_samples", title=title)
        if values.size <= 80:
            for (row, column), value in np.ndenumerate(values):
                if np.isfinite(value):
                    red, green, blue, _ = image.cmap(image.norm(value))
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    axis.text(
                        column, row, format(value, fmt), fontsize=9,
                        ha="center", va="center", color="black" if luminance > 0.55 else "white",
                    )
        figure.colorbar(
            image, ax=axis, format=StrMethodFormatter("{x:" + fmt + "}"),
            ticks=MaxNLocator(nbins=6, integer=fmt == ".0f"),
        )

    axes[1, 2].remove()
    save_figure(figure, output)


def generate_charts(source, output_dir):
    report = json.loads(source.read_text(encoding="utf-8-sig"))
    sections = {name: report[name] for name in ALGORITHMS if report.get(name, {}).get("trials")}
    if not sections:
        raise ValueError("У звіті немає результатів підбору DBSCAN або HDBSCAN.")

    scales = _metric_scales(sections, report["sample_size"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, section in sections.items():
        output = output_dir / f"{name}_tuning.png"
        _plot_grid(section, name, ALGORITHMS[name], scales, report, output)
        outputs.append(output)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RESULTS / "clustering_tuning.json")
    parser.add_argument("--output-dir", type=Path, help="Defaults to plots/ next to the report.")
    args = parser.parse_args()
    try:
        charts = generate_charts(args.input, args.output_dir or args.input.parent / "plots")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"{args.input}: {error}")
    for chart in charts:
        print(chart)


if __name__ == "__main__":
    main()
