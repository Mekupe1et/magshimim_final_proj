"""Generate a profile table and distribution plots for one dataframe column.

Example:
    from EDA.column_eda import generate_column_eda

    results = generate_column_eda(df, "text_length", description="Text length")
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .styleizer import BROWN, CHRONO_RC, PALETTE, PARCHMENT

OUTPUT_DIR = Path(__file__).resolve().parent / "EDA output"
TFIDF_COLUMNS = (
    "tfidf_1860-1910_cosine",
    "tfidf_1910-1950_cosine",
    "tfidf_1950-1990_cosine",
    "tfidf_1990-2030_cosine",
)
DEFAULT_COLUMNS_TO_ANALYZE = ("category", "decade", *TFIDF_COLUMNS)


def _column_slug(column):
    slug = re.sub(r"[^\w-]+", "_", str(column), flags=re.UNICODE).strip("_")
    return slug or "column"


def _build_summary(dataframe, column, description, scale, values=None):
    values = dataframe[column] if values is None else values
    modes = values.mode(dropna=True)
    mode = str(modes.iloc[0]) if not modes.empty else "N/A"
    non_missing = int(values.notna().sum())
    unique = int(values.nunique(dropna=True))

    return pd.DataFrame(
        [
            ("Variable name", str(column)),
            ("Description", description or "Not specified"),
            ("Column index", int(dataframe.columns.get_loc(column))),
            ("Variable type", str(values.dtype)),
            ("Scale", scale or "Not specified"),
            ("Values", f"{non_missing:,} values; {unique:,} unique"),
            ("Missing values", int(values.isna().sum())),
            ("Mode", mode),
        ],
        columns=["Property", "Value"],
    )


def _save_summary_image(summary, column, path):
    with plt.rc_context(CHRONO_RC):
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.axis("off")
        ax.set_title(f"Column profile: {column}", fontsize=16, pad=14)
        table = ax.table(
            cellText=summary.astype(str).values,
            colLabels=summary.columns,
            cellLoc="left",
            colWidths=[0.32, 0.68],
            bbox=[0, 0, 1, 0.9],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.6)
        for (row, _), cell in table.get_celld().items():
            cell.set_facecolor("none")
            cell.set_edgecolor(BROWN)
            if row == 0:
                cell.set_text_props(weight="bold")

        fig.savefig(path, dpi=200, bbox_inches="tight", transparent=True)
        plt.close(fig)


def _distribution_data_and_plot(values, column, bins, path):
    with plt.rc_context(CHRONO_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        if str(column).casefold() == "decade":
            counts = values.value_counts(dropna=True).sort_index()
            distribution = counts.rename_axis("value").reset_index(name="count")
            if counts.empty:
                axes[0].text(0.5, 0.5, "No values to plot", ha="center", va="center")
                axes[0].set_axis_off()
            else:
                plot_counts = counts.iloc[::-1]
                axes[0].barh(plot_counts.index.map(str), plot_counts.values, color=PALETTE[0])
                axes[0].set_title("Count of records by decade")
                axes[0].set_xlabel("Count")
            axes[1].remove()
        elif pd.api.types.is_numeric_dtype(values.dtype):
            numeric_values = values.dropna().to_numpy(dtype=float)
            numeric_values = numeric_values[np.isfinite(numeric_values)]
            if numeric_values.size:
                counts, edges = np.histogram(numeric_values, bins=bins)
                distribution = pd.DataFrame(
                    {
                        "bin_start": edges[:-1],
                        "bin_end": edges[1:],
                        "count": counts,
                    }
                )
                axes[0].hist(numeric_values, bins=edges, color=PALETTE[0], edgecolor=PARCHMENT)
                axes[1].boxplot(
                    numeric_values,
                    orientation="horizontal",
                    patch_artist=True,
                    boxprops={"facecolor": PALETTE[0], "edgecolor": BROWN},
                    medianprops={"color": PARCHMENT, "linewidth": 2},
                    whiskerprops={"color": BROWN},
                    capprops={"color": BROWN},
                    flierprops={"markerfacecolor": PALETTE[1], "markeredgecolor": BROWN},
                )
            else:
                distribution = pd.DataFrame(columns=["bin_start", "bin_end", "count"])
                for ax in axes:
                    ax.text(0.5, 0.5, "No finite values to plot", ha="center", va="center")
                    ax.set_axis_off()

            axes[0].set_title(f"Histogram of {column}")
            axes[0].set_xlabel(str(column))
            axes[0].set_ylabel("Count")
            axes[1].set_title(f"Boxplot of {column}")
            axes[1].set_xlabel(str(column))
            axes[1].set_yticks([])
        else:
            counts = values.value_counts(dropna=True).head(20)
            distribution = counts.rename_axis("value").reset_index(name="count")
            if counts.empty:
                axes[0].text(0.5, 0.5, "No values to plot", ha="center", va="center")
                axes[0].set_axis_off()
            else:
                plot_counts = counts.iloc[::-1]
                axes[0].barh(plot_counts.index.map(str), plot_counts.values, color=PALETTE[0])
                axes[0].set_title(f"Top values of {column}")
                axes[0].set_xlabel("Count")
            axes[1].remove()

        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight", transparent=True)
        plt.close(fig)
    return distribution


def generate_column_eda(
    dataframe,
    column,
    *,
    description=None,
    scale=None,
    output_dir=None,
    bins=30,
):
    """Create a column summary, plots, and editable CSV files.

    Numeric columns receive a histogram and boxplot, except for decade values,
    which receive a count plot. Other columns receive a frequency plot. The
    returned dictionary contains the summary dataframe and paths to the
    generated images and CSV files.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")
    if column not in dataframe.columns:
        raise KeyError(f"Column {column!r} is not present in the dataframe.")
    if sum(existing == column for existing in dataframe.columns) != 1:
        raise ValueError(f"Column {column!r} must be unique in the dataframe.")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    destination = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    destination.mkdir(parents=True, exist_ok=True)
    slug = _column_slug(column)
    summary_image = destination / f"{slug}_summary.png"
    distribution_image = destination / f"{slug}_distribution.png"
    summary_csv = destination / f"{slug}_summary.csv"
    distribution_csv = destination / f"{slug}_distribution.csv"

    values = dataframe[column]
    if str(column).casefold() == "category":
        is_youtube_comment = (
            values.astype("string").str.strip().str.lower().eq("youtube comment").fillna(False)
        )
        values = values.astype(object).mask(is_youtube_comment, "youtube")

    summary = _build_summary(dataframe, column, description, scale, values=values)
    _save_summary_image(summary, column, summary_image)
    distribution = _distribution_data_and_plot(
        values, column, bins, distribution_image
    )
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    distribution.to_csv(distribution_csv, index=False, encoding="utf-8-sig")

    return {
        "summary": summary,
        "summary_image": summary_image,
        "distribution_image": distribution_image,
        "summary_csv": summary_csv,
        "distribution_csv": distribution_csv,
    }


def generate_columns_eda(
    dataframe,
    columns=None,
    *,
    descriptions=None,
    output_dir=None,
    bins=30,
):
    """Generate column profiles for the requested columns.

    By default, analyze category, decade, and the four decade-group TF-IDF
    similarity columns.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")
    if columns is None:
        columns = DEFAULT_COLUMNS_TO_ANALYZE
    elif isinstance(columns, str):
        raise TypeError("columns must be an iterable of column names, not a string.")
    else:
        columns = tuple(columns)
    if not columns:
        raise ValueError("columns must contain at least one column name.")
    if len(set(columns)) != len(columns):
        raise ValueError("columns must not contain duplicates.")
    missing_columns = [column for column in columns if column not in dataframe.columns]
    if missing_columns:
        raise KeyError(f"Columns are not present in the dataframe: {missing_columns}")
    if descriptions is not None and not isinstance(descriptions, dict):
        raise TypeError("descriptions must be a dictionary keyed by column name.")

    return {
        column: generate_column_eda(
            dataframe,
            column,
            description=(descriptions or {}).get(column),
            output_dir=output_dir,
            bins=bins,
        )
        for column in columns
    }