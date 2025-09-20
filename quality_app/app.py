import math
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from matplotlib import pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy import stats


@dataclass
class CapabilityResult:
    cp: Optional[float]
    cpk: Optional[float]
    pp: Optional[float]
    ppk: Optional[float]
    lower_ppm: Optional[float]
    upper_ppm: Optional[float]


class QualityApp(tk.Tk):
    """Interactive statistical analysis tool inspired by Minitab."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Quality Analysis Toolkit")
        self.geometry("1400x900")

        self._raw_df: Optional[pd.DataFrame] = None
        self._analysis_df: Optional[pd.DataFrame] = None
        self._transformed_data: Optional[pd.Series] = None

        self.file_var = tk.StringVar()
        self.data_column_var = tk.StringVar()
        self.index_column_var = tk.StringVar()
        self.group_mode_var = tk.StringVar(value="individual")
        self.group_column_var = tk.StringVar()
        self.filter_column_var = tk.StringVar()
        self.filter_value_var = tk.StringVar()
        self.transformation_var = tk.StringVar(value="None")
        self.lower_spec_var = tk.StringVar()
        self.upper_spec_var = tk.StringVar()
        self.start_date_var = tk.StringVar()
        self.end_date_var = tk.StringVar()

        self.normality_label_var = tk.StringVar(value="Normality: —")

        plt.style.use("seaborn-v0_8-darkgrid")
        self._build_layout()

    # ------------------------------------------------------------------ UI --
    def _build_layout(self) -> None:
        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        control_frame = ttk.Frame(container)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self._build_file_controls(control_frame)
        self._build_data_controls(control_frame)

        plot_frame = ttk.Frame(container)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(10, 0))

        self.figure, (self.ax_run, self.ax_hist) = plt.subplots(1, 2, figsize=(12, 5))
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        stats_frame = ttk.Frame(container)
        stats_frame.pack(side=tk.TOP, fill=tk.X, pady=10)

        self._build_stats_tables(stats_frame)
        self._build_suggestion_panel(container)

    def _build_file_controls(self, parent: ttk.Frame) -> None:
        file_frame = ttk.LabelFrame(parent, text="Dataset")
        file_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        ttk.Button(file_frame, text="Open file", command=self._handle_open_file).grid(
            row=0, column=0, padx=5, pady=5
        )
        ttk.Label(file_frame, textvariable=self.file_var).grid(row=0, column=1, sticky="w")

        ttk.Label(file_frame, text="Data column").grid(row=1, column=0, sticky="w", padx=5)
        self.data_column_combo = ttk.Combobox(
            file_frame,
            textvariable=self.data_column_var,
            state="readonly",
            width=25,
        )
        self.data_column_combo.grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        self.data_column_combo.bind("<<ComboboxSelected>>", lambda _: self._run_analysis())

        ttk.Label(file_frame, text="Index / time column").grid(
            row=2, column=0, sticky="w", padx=5
        )
        self.index_column_combo = ttk.Combobox(
            file_frame,
            textvariable=self.index_column_var,
            state="readonly",
            width=25,
        )
        self.index_column_combo.grid(row=2, column=1, sticky="ew", padx=5, pady=2)
        self.index_column_combo.bind("<<ComboboxSelected>>", lambda _: self._run_analysis())

        ttk.Label(file_frame, text="Filter column").grid(row=3, column=0, sticky="w", padx=5)
        self.filter_column_combo = ttk.Combobox(
            file_frame,
            textvariable=self.filter_column_var,
            state="readonly",
            width=25,
        )
        self.filter_column_combo.grid(row=3, column=1, sticky="ew", padx=5, pady=2)
        self.filter_column_combo.bind("<<ComboboxSelected>>", self._handle_filter_column_change)

        ttk.Label(file_frame, text="Filter value").grid(row=4, column=0, sticky="w", padx=5)
        self.filter_value_combo = ttk.Combobox(
            file_frame,
            textvariable=self.filter_value_var,
            state="readonly",
            width=25,
        )
        self.filter_value_combo.grid(row=4, column=1, sticky="ew", padx=5, pady=2)
        self.filter_value_combo.bind("<<ComboboxSelected>>", lambda _: self._run_analysis())

        ttk.Label(file_frame, text="Start date").grid(row=5, column=0, sticky="w", padx=5)
        ttk.Entry(file_frame, textvariable=self.start_date_var).grid(
            row=5, column=1, sticky="ew", padx=5, pady=2
        )
        ttk.Label(file_frame, text="End date").grid(row=6, column=0, sticky="w", padx=5)
        ttk.Entry(file_frame, textvariable=self.end_date_var).grid(
            row=6, column=1, sticky="ew", padx=5, pady=2
        )

        ttk.Button(file_frame, text="Analyze", command=self._run_analysis).grid(
            row=7, column=0, columnspan=2, pady=6
        )

    def _build_data_controls(self, parent: ttk.Frame) -> None:
        options_frame = ttk.LabelFrame(parent, text="Analysis options")
        options_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)

        mode_frame = ttk.Frame(options_frame)
        mode_frame.grid(row=0, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Radiobutton(
            mode_frame,
            text="Individual values",
            variable=self.group_mode_var,
            value="individual",
            command=self._run_analysis,
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            mode_frame,
            text="Subgrouped",
            variable=self.group_mode_var,
            value="grouped",
            command=self._run_analysis,
        ).pack(side=tk.LEFT, padx=(10, 0))

        ttk.Label(options_frame, text="Grouping column").grid(row=1, column=0, sticky="w", padx=5)
        self.group_column_combo = ttk.Combobox(
            options_frame,
            textvariable=self.group_column_var,
            state="readonly",
            width=25,
        )
        self.group_column_combo.grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        self.group_column_combo.bind("<<ComboboxSelected>>", lambda _: self._run_analysis())

        ttk.Label(options_frame, text="Lower spec limit").grid(row=2, column=0, sticky="w", padx=5)
        ttk.Entry(options_frame, textvariable=self.lower_spec_var).grid(
            row=2, column=1, sticky="ew", padx=5, pady=2
        )
        ttk.Label(options_frame, text="Upper spec limit").grid(row=3, column=0, sticky="w", padx=5)
        ttk.Entry(options_frame, textvariable=self.upper_spec_var).grid(
            row=3, column=1, sticky="ew", padx=5, pady=2
        )

        ttk.Label(options_frame, text="Transformation").grid(row=4, column=0, sticky="w", padx=5)
        self.transformation_combo = ttk.Combobox(
            options_frame,
            textvariable=self.transformation_var,
            state="readonly",
            values=["None", "Log10", "Box-Cox", "Yeo-Johnson", "Auto"],
            width=15,
        )
        self.transformation_combo.grid(row=4, column=1, sticky="w", padx=5, pady=2)
        self.transformation_combo.bind("<<ComboboxSelected>>", lambda _: self._run_analysis())

        ttk.Label(options_frame, textvariable=self.normality_label_var).grid(
            row=5, column=0, columnspan=2, sticky="w", padx=5, pady=(6, 0)
        )

    def _build_stats_tables(self, parent: ttk.Frame) -> None:
        summary_frame = ttk.LabelFrame(parent, text="Summary statistics")
        summary_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        self.summary_tree = ttk.Treeview(
            summary_frame,
            columns=("metric", "value"),
            show="headings",
            height=8,
        )
        self.summary_tree.heading("metric", text="Metric")
        self.summary_tree.heading("value", text="Value")
        self.summary_tree.column("metric", width=160)
        self.summary_tree.column("value", width=120)
        self.summary_tree.pack(fill=tk.BOTH, expand=True)

        capability_frame = ttk.LabelFrame(parent, text="Process capability")
        capability_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.capability_tree = ttk.Treeview(
            capability_frame,
            columns=("metric", "value"),
            show="headings",
            height=8,
        )
        self.capability_tree.heading("metric", text="Metric")
        self.capability_tree.heading("value", text="Value")
        self.capability_tree.column("metric", width=160)
        self.capability_tree.column("value", width=120)
        self.capability_tree.pack(fill=tk.BOTH, expand=True)

    def _build_suggestion_panel(self, parent: ttk.Frame) -> None:
        suggestion_frame = ttk.LabelFrame(parent, text="Insights & suggestions")
        suggestion_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 10))

        self.suggestion_text = tk.Text(suggestion_frame, height=6, wrap="word")
        self.suggestion_text.pack(fill=tk.BOTH, expand=True)
        self.suggestion_text.insert(tk.END, "Load a dataset to begin.")
        self.suggestion_text.configure(state=tk.DISABLED)

    # --------------------------------------------------------------- Actions --
    def _handle_open_file(self) -> None:
        path = filedialog.askopenfilename(
            filetypes=[
                ("Data files", "*.csv *.xlsx *.xls"),
                ("CSV", "*.csv"),
                ("Excel", "*.xlsx *.xls"),
                ("All", "*.*"),
            ]
        )
        if not path:
            return
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("File error", f"Could not open file:\n{exc}")
            return

        if df.empty:
            messagebox.showwarning("Empty dataset", "The selected file has no rows.")
            return

        df = df.dropna(axis=0, how="all")
        df = df.reset_index(drop=True)

        self._raw_df = df
        self.file_var.set(path)
        self._populate_column_selectors(df.columns)
        self._run_analysis()

    def _populate_column_selectors(self, columns: Iterable[str]) -> None:
        values = list(columns)

        self.data_column_combo.configure(values=[""] + values)
        self.data_column_combo.set("")

        optional_values = [""] + values
        for combo in (
            self.index_column_combo,
            self.group_column_combo,
            self.filter_column_combo,
        ):
            combo.configure(values=optional_values)
            combo.set("")
        self.filter_value_combo.configure(values=[])
        self.filter_value_var.set("")

    def _handle_filter_column_change(self, _event: tk.Event) -> None:
        if not self._raw_df is None and self.filter_column_var.get():
            column = self.filter_column_var.get()
            unique_values = (
                self._raw_df[column]
                .dropna()
                .astype(str)
                .sort_values()
                .unique()
                .tolist()
            )
            self.filter_value_combo.configure(values=[""] + unique_values)
            self.filter_value_var.set("")
        self._run_analysis()

    # ----------------------------------------------------------- Analytics --
    def _run_analysis(self) -> None:
        if self._raw_df is None:
            return
        data_column = self.data_column_var.get()
        if not data_column:
            self._update_suggestions(["Select a data column to start analysis."])
            return

        df = self._raw_df.copy()
        df = df.dropna(subset=[data_column])

        filter_column = self.filter_column_var.get()
        filter_value = self.filter_value_var.get()
        if filter_column and filter_value:
            df = df[df[filter_column].astype(str) == filter_value]

        index_column = self.index_column_var.get()
        index_series: pd.Series
        if index_column:
            df = df.dropna(subset=[index_column])
            if np.issubdtype(df[index_column].dtype, np.datetime64):
                index_series = df[index_column]
            else:
                try:
                    index_series = pd.to_datetime(df[index_column])
                except (ValueError, TypeError):
                    index_series = df[index_column]
        else:
            index_series = pd.Series(df.index, index=df.index, name="Sequence")

        if index_column and np.issubdtype(index_series.dtype, np.datetime64):
            start_date = self._parse_date(self.start_date_var.get())
            end_date = self._parse_date(self.end_date_var.get())
            if start_date:
                mask = index_series >= start_date
                df = df.loc[mask]
                index_series = index_series.loc[mask]
            if end_date:
                mask = index_series <= end_date
                df = df.loc[mask]
                index_series = index_series.loc[mask]
        if index_column:
            order = np.argsort(index_series.values)
            df = df.iloc[order]
            index_series = index_series.iloc[order]

        mode = self.group_mode_var.get()
        group_column = self.group_column_var.get()
        if mode == "grouped":
            if not group_column:
                self._update_suggestions(["Select a grouping column or switch to individual mode."])
                return
            df = df.dropna(subset=[group_column])
            aggregations = {data_column: "mean"}
            if index_column:
                aggregations[index_column] = "first"
            grouped = df.groupby([group_column]).agg(aggregations)
            grouped = grouped.reset_index()
            if index_column and index_column in grouped:
                grouped = grouped.sort_values(index_column)
            analysis_series = grouped[data_column]
            index_series = (
                grouped[index_column]
                if index_column and index_column in grouped
                else pd.Series(grouped.index, index=grouped.index, name="Sequence")
            )
        else:
            analysis_series = df[data_column]
            index_series = (
                index_series.loc[analysis_series.index]
                if index_column
                else pd.Series(df.index, index=df.index, name="Sequence")
            )

        if analysis_series.empty:
            self._update_suggestions(["No data available after filtering. Adjust selections."])
            self._clear_plots()
            self._clear_tables()
            return

        numeric_series = pd.to_numeric(analysis_series, errors="coerce")
        combined = pd.DataFrame({"index": index_series, "value": numeric_series})
        combined = combined.dropna(subset=["value"])
        if index_column:
            combined = combined.dropna(subset=["index"])
        if index_column:
            if np.issubdtype(combined["index"].dtype, np.datetime64) or ptypes.is_numeric_dtype(
                combined["index"]
            ):
                combined = combined.sort_values("index")
        if combined.empty:
            self._update_suggestions(["Selected column does not contain numeric values."])
            return

        cleaned_df = combined

        transformation = self.transformation_var.get()
        transformed, transform_note = self._apply_transformation(cleaned_df["value"], transformation)
        self._transformed_data = transformed
        self._analysis_df = cleaned_df.assign(transformed=transformed)

        lsl = self._parse_float(self.lower_spec_var.get())
        usl = self._parse_float(self.upper_spec_var.get())

        normality_text, normality_passed = self._evaluate_normality(transformed)
        self.normality_label_var.set(normality_text + (f" ({transform_note})" if transform_note else ""))

        self._render_plots(cleaned_df["index"], transformed, lsl, usl)
        stats_summary = self._calculate_summary_statistics(transformed)
        self._populate_tree(self.summary_tree, stats_summary)
        capability = self._calculate_capability(transformed, lsl, usl)
        capability_summary = self._format_capability(capability)
        self._populate_tree(self.capability_tree, capability_summary)

        suggestions = self._generate_suggestions(
            transformed,
            normality_passed,
            lsl,
            usl,
            capability,
            bool(filter_column),
            self._raw_df,
            data_column,
        )
        self._update_suggestions(suggestions)

        self.canvas.draw_idle()

    # --------------------------------------------------------- Calculations --
    def _apply_transformation(
        self, values: pd.Series, method_label: str
    ) -> Tuple[pd.Series, str]:
        method = method_label or "None"
        data = values.dropna()

        if method == "None":
            return data, ""

        if method == "Log10":
            if (data <= 0).any():
                return data, "Log10 unavailable for non-positive data"
            return np.log10(data), "Log10 applied"

        if method == "Box-Cox":
            if (data <= 0).any():
                return data, "Box-Cox requires positive values"
            try:
                transformed, lmbda = stats.boxcox(data)
            except ValueError:
                return data, "Box-Cox unavailable for constant data"
            return pd.Series(transformed, index=data.index), f"Box-Cox λ={lmbda:.2f}"

        if method == "Yeo-Johnson":
            try:
                transformed, lmbda = stats.yeojohnson(data)
            except ValueError:
                return data, "Yeo-Johnson unavailable for constant data"
            return pd.Series(transformed, index=data.index), f"Yeo-Johnson λ={lmbda:.2f}"

        if method == "Auto":
            return self._auto_transform(data)

        return data, ""

    def _auto_transform(self, data: pd.Series) -> Tuple[pd.Series, str]:
        candidates = []
        base = data.dropna()
        if not (base <= 0).any():
            log_data = np.log10(base)
            _, p_log = self._normality_test(log_data)
            candidates.append((p_log, log_data, "Log10"))
            try:
                bc_array, lmbda = stats.boxcox(base)
                bc_series = pd.Series(bc_array, index=base.index)
                candidates.append((self._normality_test(bc_series)[1], bc_series, f"Box-Cox λ={lmbda:.2f}"))
            except ValueError:
                pass
        try:
            yj_array, lmbda = stats.yeojohnson(base)
            yj_series = pd.Series(yj_array, index=base.index)
            candidates.append((self._normality_test(yj_series)[1], yj_series, f"Yeo-Johnson λ={lmbda:.2f}"))
        except ValueError:
            pass

        original_p = self._normality_test(base)[1]
        candidates.append((original_p, base, "None"))

        best = max(candidates, key=lambda item: item[0])
        note = "Auto -> " + best[2]
        return best[1], note

    def _normality_test(self, data: pd.Series) -> Tuple[str, float]:
        sample = data.dropna()
        n = len(sample)
        if n < 3:
            return "Too few data for normality test", 0.0
        if n <= 5000:
            stat, p_value = stats.shapiro(sample)
            method = "Shapiro-Wilk"
        else:
            stat, p_value = stats.normaltest(sample)
            method = "D'Agostino K^2"
        return f"{method}: p-value={p_value:.3g}", p_value

    def _evaluate_normality(self, data: pd.Series) -> Tuple[str, bool]:
        description, p_value = self._normality_test(data)
        passed = p_value >= 0.05
        status = "passes" if passed else "fails"
        return f"Normality {status} ({description})", passed

    def _calculate_summary_statistics(self, data: pd.Series) -> Iterable[Tuple[str, str]]:
        sample = data.dropna()
        if sample.empty:
            return [("Count", "0")]
        desc = sample.describe(percentiles=[0.25, 0.5, 0.75])
        stats_items = [
            ("Count", f"{int(desc['count'])}"),
            ("Mean", f"{desc['mean']:.4g}"),
            ("Std dev", f"{desc['std']:.4g}"),
            ("Median", f"{desc['50%']:.4g}"),
            ("Min", f"{desc['min']:.4g}"),
            ("25%", f"{desc['25%']:.4g}"),
            ("75%", f"{desc['75%']:.4g}"),
            ("Max", f"{desc['max']:.4g}"),
            ("Skewness", f"{stats.skew(sample):.4g}"),
            ("Kurtosis", f"{stats.kurtosis(sample):.4g}"),
        ]
        return stats_items

    def _calculate_capability(
        self, data: pd.Series, lsl: Optional[float], usl: Optional[float]
    ) -> CapabilityResult:
        sample = data.dropna()
        if sample.empty or (lsl is None and usl is None):
            return CapabilityResult(None, None, None, None, None, None)

        mean = sample.mean()
        std = sample.std(ddof=1)
        if std == 0 or math.isnan(std):
            return CapabilityResult(None, None, None, None, None, None)

        def tail_prob(limit: float, side: str) -> float:
            z = (limit - mean) / std
            if side == "lower":
                return stats.norm.cdf(z)
            return 1 - stats.norm.cdf(z)

        cp = cpk = pp = ppk = None
        lower_ppm = upper_ppm = None

        if lsl is not None and usl is not None:
            cp = (usl - lsl) / (6 * std)
            cpk = min((usl - mean), (mean - lsl)) / (3 * std)
            pp = cp
            ppk = cpk
            lower_ppm = tail_prob(lsl, "lower") * 1_000_000
            upper_ppm = tail_prob(usl, "upper") * 1_000_000
        elif lsl is not None:
            cp = cpk = (mean - lsl) / (3 * std)
            pp = ppk = cp
            lower_ppm = tail_prob(lsl, "lower") * 1_000_000
        elif usl is not None:
            cp = cpk = (usl - mean) / (3 * std)
            pp = ppk = cp
            upper_ppm = tail_prob(usl, "upper") * 1_000_000

        return CapabilityResult(cp, cpk, pp, ppk, lower_ppm, upper_ppm)

    def _format_capability(self, capability: CapabilityResult) -> Iterable[Tuple[str, str]]:
        items = []
        for label, value in (
            ("Cp", capability.cp),
            ("Cpk", capability.cpk),
            ("Pp", capability.pp),
            ("Ppk", capability.ppk),
            ("Lower PPM", capability.lower_ppm),
            ("Upper PPM", capability.upper_ppm),
        ):
            items.append((label, "—" if value is None else f"{value:.4g}"))
        return items

    # ------------------------------------------------############### Plots --
    def _render_plots(
        self,
        x_values: pd.Series,
        y_values: pd.Series,
        lsl: Optional[float],
        usl: Optional[float],
    ) -> None:
        self.ax_run.clear()
        self.ax_hist.clear()

        x = pd.Series(range(len(y_values))) if x_values.empty else x_values.reset_index(drop=True)
        axis_label = self.index_column_var.get() or "Sample"

        self.ax_run.plot(x, y_values, marker="o", linewidth=1.5)
        self.ax_run.set_title("Run chart")
        self.ax_run.set_xlabel(axis_label)
        self.ax_run.set_ylabel("Value")
        if lsl is not None:
            self.ax_run.axhline(lsl, color="red", linestyle="--", label="LSL")
        if usl is not None:
            self.ax_run.axhline(usl, color="red", linestyle="--", label="USL")
        mean = y_values.mean()
        self.ax_run.axhline(mean, color="green", linestyle=":", label="Mean")
        self.ax_run.legend(loc="upper right")

        counts, bins, _ = self.ax_hist.hist(y_values, bins="auto", alpha=0.7, color="steelblue")
        self.ax_hist.set_title("Histogram with normal fit")
        self.ax_hist.set_xlabel("Value")
        self.ax_hist.set_ylabel("Frequency")
        if lsl is not None:
            self.ax_hist.axvline(lsl, color="red", linestyle="--", label="LSL")
        if usl is not None:
            self.ax_hist.axvline(usl, color="red", linestyle="--", label="USL")
        mu, sigma = y_values.mean(), y_values.std(ddof=1)
        if not np.isclose(sigma, 0):
            density_x = np.linspace(bins[0], bins[-1], 200)
            density_y = stats.norm.pdf(density_x, mu, sigma)
            bin_width = np.diff(bins).mean() if len(bins) > 1 else 1
            self.ax_hist.plot(
                density_x,
                density_y * bin_width * len(y_values),
                color="orange",
                label="Normal fit",
            )
        self.ax_hist.legend(loc="upper right")

    # -------------------------------------------------------------- Helpers --
    def _populate_tree(self, tree: ttk.Treeview, rows: Iterable[Tuple[str, str]]) -> None:
        for item in tree.get_children():
            tree.delete(item)
        for metric, value in rows:
            tree.insert("", tk.END, values=(metric, value))

    def _clear_tables(self) -> None:
        self._populate_tree(self.summary_tree, [])
        self._populate_tree(self.capability_tree, [])

    def _clear_plots(self) -> None:
        self.ax_run.clear()
        self.ax_hist.clear()
        self.canvas.draw_idle()

    def _update_suggestions(self, lines: Iterable[str]) -> None:
        self.suggestion_text.configure(state=tk.NORMAL)
        self.suggestion_text.delete("1.0", tk.END)
        for line in lines:
            self.suggestion_text.insert(tk.END, f"• {line}\n")
        self.suggestion_text.configure(state=tk.DISABLED)

    def _generate_suggestions(
        self,
        data: pd.Series,
        normality_passed: bool,
        lsl: Optional[float],
        usl: Optional[float],
        capability: CapabilityResult,
        filtered: bool,
        raw_df: Optional[pd.DataFrame],
        data_column: str,
    ) -> Iterable[str]:
        suggestions = []
        count = data.count()
        if count < 30:
            suggestions.append("Collect more than 30 observations to strengthen conclusions.")
        if not normality_passed and self.transformation_var.get() == "None":
            suggestions.append("Normality test failed. Consider trying Auto transformation or subgrouping.")
        if lsl is None and usl is None:
            suggestions.append("Set specification limits to enable capability analysis.")
        else:
            if capability.cpk is not None and capability.cpk < 1.33:
                suggestions.append("Capability (Cpk) is below 1.33. Investigate sources of variation.")
            if capability.cpk is None and capability.ppk is not None and capability.ppk < 1.33:
                suggestions.append("Performance index is low. Stabilize the process before capability claims.")
        if filtered:
            suggestions.append("Filtering is active. Compare with full dataset to understand context.")

        out_of_spec = 0
        if lsl is not None:
            out_of_spec += (data < lsl).sum()
        if usl is not None:
            out_of_spec += (data > usl).sum()
        if out_of_spec:
            suggestions.append(f"There are {out_of_spec} points outside the specification limits.")

        if raw_df is not None:
            candidate_columns = [
                col
                for col in raw_df.columns
                if col != data_column and raw_df[col].nunique(dropna=True) > 1
            ]
            if candidate_columns:
                preview = ", ".join(candidate_columns[:4])
                suggestions.append(
                    f"Consider stratifying by {preview} to uncover drivers of variation."
                )
            if data_column in raw_df.columns and raw_df[data_column].isna().sum() > 0:
                suggestions.append(
                    "Some observations are missing the measurement. Review data collection forms."
                )

        if not suggestions:
            suggestions.append("Data meets basic checks. Explore stratification by filters or add control charts.")
        return suggestions

    def _parse_date(self, text: str) -> Optional[pd.Timestamp]:
        text = text.strip()
        if not text:
            return None
        try:
            return pd.to_datetime(text)
        except (ValueError, TypeError):
            messagebox.showwarning("Date parse", f"Could not parse date: {text}")
            return None

    @staticmethod
    def _parse_float(value: str) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


def launch() -> None:
    app = QualityApp()
    app.mainloop()


if __name__ == "__main__":
    launch()
