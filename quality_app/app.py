import json
import math
import warnings
from datetime import datetime
from pathlib import Path
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib import gridspec
from scipy import stats

APP_VERSION = "0.2.0"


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
        self._range_series: Optional[pd.Series] = None
        self._data_path: Optional[Path] = None
        self._manual_entries: list[dict[str, object]] = []
        self._out_of_control_mask: Optional[pd.Series] = None
        self._normality_passed: Optional[bool] = None
        self._chart_series: Optional[pd.Series] = None
        self._session_path: Optional[Path] = None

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
        self.manual_status_var = tk.StringVar(value="")
        self.manual_form_vars: dict[str, tk.StringVar] = {}
        self._manual_entry_columns: list[str] = []

        self.normality_label_var = tk.StringVar(value="Normality: —")

        plt.style.use("seaborn-v0_8-darkgrid")
        self._build_menus()
        self._build_layout()

    # ------------------------------------------------------------------ UI --
    def _build_layout(self) -> None:
        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        content = ttk.Frame(container)
        content.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.Frame(content)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right_frame = ttk.Frame(content, width=320)
        right_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 0))

        control_frame = ttk.Frame(left_frame)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self._build_file_controls(control_frame)
        self._build_data_controls(control_frame)

        plot_frame = ttk.Frame(left_frame)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(10, 0))

        self.figure = Figure(figsize=(12, 6))
        gs = gridspec.GridSpec(
            2,
            2,
            figure=self.figure,
            width_ratios=[3, 2],
            height_ratios=[3, 1],
            hspace=0.4,
            wspace=0.3,
        )
        self.ax_run = self.figure.add_subplot(gs[0, 0])
        self.ax_hist = self.figure.add_subplot(gs[:, 1])
        self.ax_range = self.figure.add_subplot(gs[1, 0])
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        stats_frame = ttk.Frame(left_frame)
        stats_frame.pack(side=tk.TOP, fill=tk.X, pady=10)

        self._build_stats_tables(stats_frame)
        self._build_suggestion_panel(left_frame)
        self._build_manual_entry_panel(right_frame)

    def _build_menus(self) -> None:
        menu_bar = tk.Menu(self)

        file_menu = tk.Menu(menu_bar, tearoff=False)
        file_menu.add_command(label="New analysis", accelerator="Ctrl+N", command=self._handle_new_analysis)
        file_menu.add_command(label="Open analysis…", accelerator="Ctrl+O", command=self._handle_open_session)
        file_menu.add_command(label="Save", accelerator="Ctrl+S", command=self._handle_save_session)
        file_menu.add_command(
            label="Save analysis as…",
            accelerator="Ctrl+Shift+S",
            command=self._handle_save_session_as,
        )
        file_menu.add_separator()
        file_menu.add_command(label="Export PDF report", command=self._handle_export_report)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", accelerator="Ctrl+Q", command=self.destroy)
        menu_bar.add_cascade(label="File", menu=file_menu)

        module_menu = tk.Menu(menu_bar, tearoff=False)
        module_menu.add_command(label="SPC – Analysis", command=self._focus_spc_module)
        module_menu.add_command(label="Pareto Analysis", command=self._open_pareto_module)
        menu_bar.add_cascade(label="Modules", menu=module_menu)

        help_menu = tk.Menu(menu_bar, tearoff=False)
        help_menu.add_command(label="View README", command=self._show_readme)
        help_menu.add_command(label="Statistics reference", command=self._show_statistics_reference)
        help_menu.add_command(label="Chart interpretation guide", command=self._show_interpretation_guide)
        help_menu.add_separator()
        help_menu.add_command(label="About", command=self._show_about)
        menu_bar.add_cascade(label="Help", menu=help_menu)

        self.config(menu=menu_bar)
        self.bind_all("<Control-n>", lambda _event: self._handle_new_analysis())
        self.bind_all("<Control-o>", lambda _event: self._handle_open_session())
        self.bind_all("<Control-s>", lambda _event: self._handle_save_session())
        self.bind_all("<Control-S>", lambda _event: self._handle_save_session_as())
        self.bind_all("<Control-q>", lambda _event: self.destroy())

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

        ttk.Button(
            options_frame,
            text="Export PDF report",
            command=self._handle_export_report,
        ).grid(row=6, column=0, columnspan=2, pady=(8, 0))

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

    def _build_manual_entry_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text="Manual data entry")
        panel.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        ttk.Label(
            panel,
            text=(
                "Add observations as tests complete. New rows are written back to the "
                "source file using the same column layout."
            ),
            wraplength=280,
            justify=tk.LEFT,
        ).pack(anchor="w", padx=6, pady=(6, 8))

        self.manual_form_frame = ttk.Frame(panel)
        self.manual_form_frame.pack(fill=tk.X, padx=6)
        self.manual_form_frame.columnconfigure(1, weight=1)

        ttk.Button(panel, text="Add data", command=self._handle_add_manual_entry).pack(
            pady=(10, 4)
        )

        ttk.Label(panel, textvariable=self.manual_status_var, foreground="green").pack(
            anchor="w", padx=6, pady=(0, 6)
        )

        tree_frame = ttk.Frame(panel)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.manual_tree = ttk.Treeview(tree_frame, show="headings", height=12)
        self.manual_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.manual_tree.yview)
        self.manual_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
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
        if self._load_dataset_from_path(path):
            self._session_path = None

    def _load_dataset_from_path(self, path: str) -> bool:
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("File error", f"Could not open file:\n{exc}")
            return False

        if df.empty:
            messagebox.showwarning("Empty dataset", "The selected file has no rows.")
            return False

        df = df.dropna(axis=0, how="all").reset_index(drop=True)

        self._raw_df = df
        self._data_path = Path(path)
        self.file_var.set(path)
        self._populate_column_selectors(df.columns)
        self._manual_entries.clear()
        self._refresh_manual_entries()
        self.manual_status_var.set("")
        self._run_analysis()
        return True

    def _handle_new_analysis(self) -> None:
        if self._analysis_df is not None and not self._analysis_df.empty:
            confirm = messagebox.askyesno(
                "New analysis",
                "Clear the current analysis? Unsaved changes will be lost.",
            )
            if not confirm:
                return

        self._raw_df = None
        self._analysis_df = None
        self._transformed_data = None
        self._range_series = None
        self._out_of_control_mask = None
        self._chart_series = None
        self._data_path = None
        self._session_path = None
        self._manual_entries.clear()

        self.file_var.set("")
        for var in (
            self.data_column_var,
            self.index_column_var,
            self.group_column_var,
            self.filter_column_var,
            self.filter_value_var,
            self.transformation_var,
            self.lower_spec_var,
            self.upper_spec_var,
            self.start_date_var,
            self.end_date_var,
        ):
            var.set("")
        self.transformation_var.set("None")
        self.group_mode_var.set("individual")
        self.normality_label_var.set("Normality: —")
        self.manual_status_var.set("")

        self._populate_column_selectors([])
        self._refresh_manual_entries()
        self._clear_tables()
        self._clear_plots()
        self._update_suggestions(["Load a dataset to begin a new analysis."])

    def _handle_save_session(self) -> None:
        if self._session_path is None:
            self._handle_save_session_as()
            return
        self._write_session_to_path(self._session_path)

    def _handle_save_session_as(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save analysis",
            defaultextension=".qtk",
            filetypes=[("Quality Toolkit", "*.qtk")],
        )
        if not path:
            return
        self._session_path = Path(path)
        self._write_session_to_path(self._session_path)

    def _handle_open_session(self) -> None:
        path = filedialog.askopenfilename(
            title="Open analysis",
            filetypes=[("Quality Toolkit", "*.qtk")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                state = json.load(fh)
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("Open analysis", f"Could not open file:\n{exc}")
            return

        if state.get("module") != "SPC-Analysis":
            messagebox.showwarning(
                "Unsupported module",
                "This session was saved for a different module.",
            )
            return
        if not self._load_session_state(state.get("data", {})):
            return
        self._session_path = Path(path)

    def _write_session_to_path(self, path: Path) -> None:
        if self._raw_df is None or self._analysis_df is None:
            messagebox.showinfo("Save analysis", "Load and analyze data before saving.")
            return
        try:
            payload = {
                "module": "SPC-Analysis",
                "version": APP_VERSION,
                "timestamp": datetime.now().isoformat(),
                "data": self._serialize_state(),
            }
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            messagebox.showinfo("Save analysis", f"Analysis saved to {path}")
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("Save analysis", f"Could not save file:\n{exc}")

    def _handle_export_report(self) -> None:
        """Render the current SPC analysis into a one-page PDF summary."""
        if self._analysis_df is None or self._analysis_df.empty:
            messagebox.showinfo("No analysis", "Run an analysis before exporting a report.")
            return

        path = filedialog.asksaveasfilename(
            title="Export PDF report",
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
            initialfile="quality_analysis_report.pdf",
        )
        if not path:
            return

        y_series = self._analysis_df["value"]
        range_series = self._range_series
        ooc_mask = self._out_of_control_mask
        plot_series = self._chart_series if self._chart_series is not None else pd.Series(dtype=float)
        if plot_series.empty and not self._analysis_df.empty:
            plot_series = self._build_plot_series(self._analysis_df["index"], y_series)
        mode = self.group_mode_var.get()
        lsl = self._parse_float(self.lower_spec_var.get())
        usl = self._parse_float(self.upper_spec_var.get())
        normality_passed = self._normality_passed if self._normality_passed is not None else True
        filtered = bool(self.filter_column_var.get())
        data_column = self.data_column_var.get() or "value"
        ooc_series = (
            ooc_mask.reindex(plot_series.index, fill_value=False)
            if ooc_mask is not None and not plot_series.empty
            else pd.Series(False, index=plot_series.index)
        )
        ooc_count = int(ooc_series.sum()) if not ooc_series.empty else 0

        stats_summary = list(self._calculate_summary_statistics(y_series))
        capability = self._calculate_capability(y_series, lsl, usl)
        capability_summary = list(self._format_capability(capability))
        suggestions = list(
            self._generate_suggestions(
                y_series,
                normality_passed,
                lsl,
                usl,
                capability,
                filtered,
                self._raw_df,
                data_column,
                ooc_count,
            )
        )

        timeframe = self._build_timeframe_label(plot_series)

        try:
            fig = Figure(figsize=(11.69, 8.27))
            gs = gridspec.GridSpec(
                2,
                2,
                figure=fig,
                width_ratios=[3, 2],
                height_ratios=[3, 2],
                wspace=0.35,
                hspace=0.4,
            )
            ax_run = fig.add_subplot(gs[0, 0])
            ax_hist = fig.add_subplot(gs[0, 1])
            ax_range = fig.add_subplot(gs[1, 0])
            ax_text = fig.add_subplot(gs[1, 1])
            ax_text.axis("off")

            self._draw_run_hist_range(
                ax_run,
                ax_hist,
                ax_range,
                plot_series,
                range_series,
                ooc_series,
                mode,
                lsl,
                usl,
            )

            text_lines = [
                f"Dataset: {Path(self.file_var.get()).name if self.file_var.get() else 'Manual'}",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"Normality: {self.normality_label_var.get()}",
                "",
                "Summary statistics:",
            ]
            text_lines.extend([f"  • {metric}: {value}" for metric, value in stats_summary])
            text_lines.append("")
            text_lines.append("Capability indices:")
            text_lines.extend([f"  • {metric}: {value}" for metric, value in capability_summary])
            text_lines.append("")
            text_lines.append("Recommendations:")
            text_lines.extend([f"  • {line}" for line in suggestions])

            ax_text.text(
                0.0,
                1.0,
                "\n".join(text_lines),
                va="top",
                ha="left",
                fontsize=9,
            )

            fig.suptitle(
                f"Analysis of {data_column} for {timeframe}",
                fontsize=16,
                fontweight="bold",
            )

            with PdfPages(path) as pdf:
                pdf.savefig(fig, bbox_inches="tight")
            messagebox.showinfo("Report saved", f"Report saved to {path}")
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("Export error", f"Could not create report:\n{exc}")

    def _serialize_state(self) -> Dict[str, Any]:
        return {
            "dataset_path": str(self._data_path) if self._data_path else None,
            "data_column": self.data_column_var.get(),
            "index_column": self.index_column_var.get(),
            "group_mode": self.group_mode_var.get(),
            "group_column": self.group_column_var.get(),
            "filter_column": self.filter_column_var.get(),
            "filter_value": self.filter_value_var.get(),
            "start_date": self.start_date_var.get(),
            "end_date": self.end_date_var.get(),
            "transformation": self.transformation_var.get(),
            "lower_spec": self.lower_spec_var.get(),
            "upper_spec": self.upper_spec_var.get(),
            "manual_entries": [self._serialise_manual_entry(entry) for entry in self._manual_entries],
        }

    def _serialise_manual_entry(self, entry: Dict[str, object]) -> Dict[str, object]:
        serialised: Dict[str, object] = {}
        for key, value in entry.items():
            if isinstance(value, (pd.Timestamp, datetime)):
                serialised[key] = pd.Timestamp(value).isoformat()
            elif isinstance(value, float) and math.isnan(value):
                serialised[key] = None
            else:
                serialised[key] = value
        return serialised

    def _load_session_state(self, data: Dict[str, Any]) -> bool:
        dataset_path = data.get("dataset_path")
        if dataset_path:
            dataset_path = str(dataset_path)
            if not Path(dataset_path).exists():
                messagebox.showwarning(
                    "Missing dataset",
                    f"Dataset {dataset_path} not found. Update the path and reopen.",
                )
                return False
            if not self._load_dataset_from_path(dataset_path):
                return False
        else:
            self._handle_new_analysis()
            return False

        # Restore user selections.
        for var, key in (
            (self.data_column_var, "data_column"),
            (self.index_column_var, "index_column"),
            (self.group_column_var, "group_column"),
            (self.filter_column_var, "filter_column"),
            (self.filter_value_var, "filter_value"),
            (self.start_date_var, "start_date"),
            (self.end_date_var, "end_date"),
            (self.lower_spec_var, "lower_spec"),
            (self.upper_spec_var, "upper_spec"),
        ):
            value = data.get(key)
            if value is not None:
                var.set(value)
        transformation = data.get("transformation") or "None"
        self.transformation_var.set(transformation)
        self.group_mode_var.set(data.get("group_mode", "individual"))

        filter_column = self.filter_column_var.get()
        if filter_column:
            self._handle_filter_column_change(None)
            filter_value = data.get("filter_value")
            if filter_value:
                self.filter_value_var.set(filter_value)

        manual_entries = data.get("manual_entries", [])
        if manual_entries:
            for entry in manual_entries:
                if not isinstance(entry, dict):
                    continue
                cleaned: Dict[str, object] = {}
                for column in self._raw_df.columns:
                    if column not in entry:
                        cleaned[column] = np.nan
                        continue
                    value = entry[column]
                    if value is None:
                        cleaned[column] = np.nan
                        continue
                    if isinstance(value, str) and self._raw_df[column].dtype.kind == "M":
                        try:
                            cleaned[column] = pd.to_datetime(value)
                        except ValueError:
                            cleaned[column] = pd.NaT
                    else:
                        cleaned[column] = value
                self._raw_df = pd.concat([self._raw_df, pd.DataFrame([cleaned])], ignore_index=True)
                self._manual_entries.append(cleaned)
            self._refresh_manual_entries()
            self._save_dataset()

        self._run_analysis()
        return True

    def _focus_spc_module(self) -> None:
        self.lift()
        self.deiconify()
        self.focus_force()

    def _open_pareto_module(self) -> None:
        if getattr(self, "_pareto_window", None) is not None:
            try:
                if self._pareto_window.winfo_exists():
                    self._pareto_window.lift()
                    self._pareto_window.focus_force()
                    return
            except tk.TclError:
                self._pareto_window = None
        self._pareto_window = ParetoWindow(self)

    def _show_readme(self) -> None:
        readme_path = Path(__file__).resolve().parents[1] / "README.md"
        if not readme_path.exists():
            messagebox.showinfo("README", "README.md not found in repository.")
            return
        try:
            with open(readme_path, "r", encoding="utf-8") as fh:
                content = fh.read()
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("README", f"Unable to open README:\n{exc}")
            return
        self._show_text_dialog("README", content)

    def _show_statistics_reference(self) -> None:
        content = (
            "Key formulas used:\n\n"
            "• Capability indices: Cp = (USL − LSL) / (6σ), Cpk = min((USL − μ), (μ − LSL)) / (3σ)\n"
            "• Performance indices mirror capability using overall σ.\n"
            "• Normality testing uses Shapiro-Wilk (n ≤ 5000) or D'Agostino for larger samples.\n"
            "• Moving range is |xᵢ − xᵢ₋₁|; subgroup range is max − min within the subgroup.\n"
            "• Control limits assume normality and are located at μ ± 3σ.\n"
        )
        self._show_text_dialog("Statistics reference", content)

    def _show_interpretation_guide(self) -> None:
        content = (
            "Chart interpretation tips:\n\n"
            "Run chart: Look for points beyond control limits, long runs on one side of the mean,"
            " or monotonic trends. These indicate special causes requiring investigation.\n\n"
            "Histogram: Compare the fitted normal curve to the bars. Skew or multi-modal patterns"
            " hint at stratification or mixture. Specification markers reveal capability risk.\n\n"
            "Range chart: Sudden spikes highlight measurement blunders or process jolts. A flat"
            " line suggests minimal within-sample variability.\n"
        )
        self._show_text_dialog("Chart interpretation", content)

    def _show_about(self) -> None:
        messagebox.showinfo(
            "About",
            "Quality Analysis Toolkit\n"
            f"Version {APP_VERSION}\n"
            "Built with pandas, matplotlib, and scipy for statistical insight.",
        )

    def _show_text_dialog(self, title: str, content: str) -> None:
        window = tk.Toplevel(self)
        window.title(title)
        window.geometry("720x480")
        text = tk.Text(window, wrap="word")
        text.insert("1.0", content)
        text.configure(state=tk.DISABLED)
        text.pack(fill=tk.BOTH, expand=True)
        ttk.Button(window, text="Close", command=window.destroy).pack(pady=6)

    def _handle_export_report(self) -> None:
        """Render the current analysis into a one-page PDF summary."""
        if self._analysis_df is None or self._analysis_df.empty:
            messagebox.showinfo("No analysis", "Run an analysis before exporting a report.")
            return

        path = filedialog.asksaveasfilename(
            title="Export PDF report",
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
            initialfile="quality_analysis_report.pdf",
        )
        if not path:
            return

        y_series = self._analysis_df["value"] if "value" in self._analysis_df else pd.Series(dtype=float)
        range_series = self._range_series
        ooc_mask = self._out_of_control_mask
        plot_series = self._chart_series if self._chart_series is not None else pd.Series(dtype=float)
        if plot_series.empty and self._analysis_df is not None and not self._analysis_df.empty:
            plot_series = self._build_plot_series(self._analysis_df["index"], y_series)
        mode = self.group_mode_var.get()
        lsl = self._parse_float(self.lower_spec_var.get())
        usl = self._parse_float(self.upper_spec_var.get())
        normality_passed = self._normality_passed if self._normality_passed is not None else True
        filtered = bool(self.filter_column_var.get())
        data_column = self.data_column_var.get() or "value"
        ooc_series = (
            ooc_mask.reindex(plot_series.index, fill_value=False)
            if ooc_mask is not None and not plot_series.empty
            else pd.Series(False, index=plot_series.index)
        )
        ooc_count = int(ooc_series.sum()) if not ooc_series.empty else 0

        stats_summary = list(self._calculate_summary_statistics(y_series))
        capability = self._calculate_capability(y_series, lsl, usl)
        capability_summary = list(self._format_capability(capability))
        suggestions = list(
            self._generate_suggestions(
                y_series,
                normality_passed,
                lsl,
                usl,
                capability,
                filtered,
                self._raw_df,
                data_column,
                ooc_count,
            )
        )

        timeframe = self._build_timeframe_label(plot_series)

        try:
            fig = Figure(figsize=(11.69, 8.27))
            gs = gridspec.GridSpec(
                2,
                2,
                figure=fig,
                width_ratios=[3, 2],
                height_ratios=[3, 2],
                wspace=0.35,
                hspace=0.4,
            )
            ax_run = fig.add_subplot(gs[0, 0])
            ax_hist = fig.add_subplot(gs[0, 1])
            ax_range = fig.add_subplot(gs[1, 0])
            ax_text = fig.add_subplot(gs[1, 1])
            ax_text.axis("off")

            self._draw_run_hist_range(
                ax_run,
                ax_hist,
                ax_range,
                plot_series,
                range_series,
                ooc_series,
                mode,
                lsl,
                usl,
            )

            text_lines = [
                f"Dataset: {Path(self.file_var.get()).name if self.file_var.get() else 'Manual'}",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
                f"Normality: {self.normality_label_var.get()}",
                "",
                "Summary statistics:",
            ]
            text_lines.extend([f"  • {metric}: {value}" for metric, value in stats_summary])
            text_lines.append("")
            text_lines.append("Capability indices:")
            text_lines.extend([f"  • {metric}: {value}" for metric, value in capability_summary])
            text_lines.append("")
            text_lines.append("Recommendations:")
            text_lines.extend([f"  • {line}" for line in suggestions])

            ax_text.text(
                0.0,
                1.0,
                "\n".join(text_lines),
                va="top",
                ha="left",
                fontsize=9,
            )


            fig.suptitle(
                f"Analysis of {data_column} for {timeframe}",
                fontsize=16,
                fontweight="bold",
            )

            with PdfPages(path) as pdf:
                pdf.savefig(fig, bbox_inches="tight")
            messagebox.showinfo("Report saved", f"Report saved to {path}")
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("Export error", f"Could not create report:\n{exc}")

    def _handle_add_manual_entry(self) -> None:
        """Persist a manually entered observation into the working dataframe and file."""
        if self._raw_df is None:
            messagebox.showinfo("Load data", "Open a dataset before recording manual entries.")
            return

        data_column = self.data_column_var.get()
        if not data_column:
            messagebox.showinfo("Select column", "Choose a measurement column to map manual data.")
            return

        if not self._manual_entry_columns:
            messagebox.showinfo("No columns", "Load a dataset to populate manual entry fields.")
            return

        # Collect values column-by-column so the manual form mirrors the dataset schema.
        new_row: dict[str, object] = {}
        for column in self._manual_entry_columns:
            text = self.manual_form_vars[column].get().strip()
            target_series = self._raw_df[column]
            if not text:
                new_row[column] = np.nan
                continue
            coerced = self._coerce_to_dtype(text, target_series, column)
            if coerced is None:
                return
            new_row[column] = coerced

        measurement_value = new_row.get(data_column)
        if measurement_value is None or (isinstance(measurement_value, float) and math.isnan(measurement_value)):
            messagebox.showwarning("Missing value", f"Enter a value for {data_column}.")
            return

        if self.index_column_var.get():
            index_name = self.index_column_var.get()
            index_val = new_row.get(index_name)
            if (index_val is np.nan or index_val is None) and np.issubdtype(
                self._raw_df[index_name].dtype, np.datetime64
            ):
                # Default to the current timestamp when an index datetime is omitted.
                new_row[index_name] = pd.Timestamp(datetime.now())

        self._raw_df = pd.concat([self._raw_df, pd.DataFrame([new_row])], ignore_index=True)
        self._manual_entries.append(new_row)
        self._refresh_manual_entries()

        for var in self.manual_form_vars.values():
            var.set("")
        self.manual_status_var.set("Added observation and saved to dataset.")
        self._save_dataset()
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

        self._configure_manual_form(values)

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

    def _configure_manual_form(self, columns: Iterable[str]) -> None:
        if not hasattr(self, "manual_form_frame"):
            return
        for child in self.manual_form_frame.winfo_children():
            child.destroy()
        self.manual_form_vars.clear()
        self._manual_entry_columns = list(columns)
        if not self._manual_entry_columns:
            ttk.Label(self.manual_form_frame, text="Load a dataset to enable manual entry.").grid(
                row=0, column=0, sticky="w"
            )
            self.manual_tree.configure(columns=())
            return

        # Mirror every column from the dataset so manual additions align perfectly with the schema.
        for row_idx, column in enumerate(self._manual_entry_columns):
            ttk.Label(self.manual_form_frame, text=column).grid(
                row=row_idx, column=0, sticky="w", padx=(0, 6), pady=2
            )
            var = tk.StringVar()
            self.manual_form_vars[column] = var
            ttk.Entry(self.manual_form_frame, textvariable=var).grid(
                row=row_idx, column=1, sticky="ew", pady=2
            )
        self.manual_form_frame.columnconfigure(1, weight=1)
        self._configure_manual_tree(self._manual_entry_columns)

    def _configure_manual_tree(self, columns: Iterable[str]) -> None:
        self.manual_tree.configure(columns=columns)
        for column in columns:
            self.manual_tree.heading(column, text=column)
            self.manual_tree.column(column, width=110, anchor=tk.W)

    # ----------------------------------------------------------- Analytics --
    def _run_analysis(self) -> None:
        if self._raw_df is None:
            return
        data_column = self.data_column_var.get()
        if not data_column:
            messagebox.showinfo("Analyze", "Select the measurement column before analyzing.")
            self._update_suggestions(["Select a data column to start analysis."])
            return

        # 1) Filter the dataframe to the requested slice and clean obvious nulls.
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
        range_source: Optional[pd.Series] = None
        if mode == "grouped":
            if not group_column:
                self._update_suggestions(["Select a grouping column or switch to individual mode."])
                return
            df = df.dropna(subset=[group_column])
            grouped_obj = df.groupby(group_column, dropna=True)
            stats_df = grouped_obj[data_column].agg(["mean", "min", "max", "count"]).rename(
                columns={"mean": "mean", "min": "min", "max": "max", "count": "count"}
            )
            stats_df["range"] = stats_df["max"] - stats_df["min"]
            if index_column:
                stats_df["index"] = grouped_obj[index_column].first()
            else:
                stats_df["index"] = np.arange(len(stats_df))
            stats_df = stats_df.reset_index()
            if index_column and "index" in stats_df:
                if np.issubdtype(stats_df["index"].dtype, np.datetime64) or ptypes.is_numeric_dtype(
                    stats_df["index"]
                ):
                    stats_df = stats_df.sort_values("index")
            analysis_series = pd.Series(
                stats_df["mean"].values,
                index=stats_df.index,
                name=data_column,
            )
            index_series = pd.Series(
                stats_df["index"].values,
                index=stats_df.index,
                name=index_column or "Sequence",
            )
            range_source = pd.Series(stats_df["range"].values, index=stats_df.index, name="Range")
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
        combined = pd.DataFrame({"index": index_series, "value": numeric_series}).dropna(
            subset=["value"]
        )
        if index_column:
            combined = combined.dropna(subset=["index"])
            if np.issubdtype(combined["index"].dtype, np.datetime64) or ptypes.is_numeric_dtype(
                combined["index"]
            ):
                combined = combined.sort_values("index")
        if combined.empty:
            self._update_suggestions(["Selected column does not contain numeric values."])
            return

        # 3) Apply the optional data transformation for downstream stats.
        transformation = self.transformation_var.get()
        transformed, transform_note = self._apply_transformation(combined["value"], transformation)
        self._transformed_data = transformed
        self._analysis_df = combined.assign(transformed=transformed)

        lsl = self._parse_float(self.lower_spec_var.get())
        usl = self._parse_float(self.upper_spec_var.get())

        normality_text, normality_passed = self._evaluate_normality(transformed)
        self._normality_passed = normality_passed
        self.normality_label_var.set(normality_text + (f" ({transform_note})" if transform_note else ""))

        # 4) Aggregate the plotting series (daily averages when dates are present).
        plot_series = self._build_plot_series(combined["index"], combined["value"])
        if plot_series.empty:
            self._update_suggestions(["Not enough data to plot after aggregation."])
            self._clear_plots()
            self._clear_tables()
            return

        # 5) Build the appropriate range chart companion series.
        range_series = self._build_range_series(plot_series, mode, range_source)
        self._chart_series = plot_series
        self._range_series = range_series

        # 6) Flag any statistical control violations on the plotted series.
        out_of_control_mask = self._detect_out_of_control(plot_series)
        self._out_of_control_mask = out_of_control_mask

        self._render_plots(
            plot_series,
            range_series,
            out_of_control_mask,
            mode,
            lsl,
            usl,
        )
        stats_summary = self._calculate_summary_statistics(combined["value"])
        self._populate_tree(self.summary_tree, stats_summary)
        capability = self._calculate_capability(combined["value"], lsl, usl)
        capability_summary = self._format_capability(capability)
        self._populate_tree(self.capability_tree, capability_summary)

        # 7) Refresh tabular output and guidance to close the loop for the user.
        suggestions = self._generate_suggestions(
            combined["value"],
            normality_passed,
            lsl,
            usl,
            capability,
            bool(filter_column),
            self._raw_df,
            data_column,
            int(out_of_control_mask.sum()),
        )
        self._update_suggestions(suggestions)

        self.canvas.draw()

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

    def _detect_out_of_control(self, data: pd.Series) -> pd.Series:
        """Implement a small subset of Western Electric rules for quick stability checks."""
        mask = pd.Series(False, index=data.index)
        sample = data.dropna()
        if sample.empty:
            return mask
        mean = sample.mean()
        std = sample.std(ddof=1)
        if std == 0 or math.isnan(std):
            return mask

        series = sample
        z_scores = (series - mean) / std
        rule1 = z_scores.abs() >= 3
        mask.loc[rule1.index] |= rule1

        above = series > mean
        below = series < mean
        rule2 = self._flag_consecutive(above, 8) | self._flag_consecutive(below, 8)
        mask.loc[rule2.index] |= rule2

        rule3 = self._flag_trend(series, length=6)
        mask.loc[rule3.index] |= rule3

        return mask.reindex(data.index, fill_value=False)

    def _build_plot_series(self, index_series: pd.Series, values: pd.Series) -> pd.Series:
        """Prepare the series displayed in the run chart, averaging by day when indexed by dates."""

        frame = pd.DataFrame({"index": index_series, "value": values}).dropna(subset=["value"])
        if frame.empty:
            return pd.Series(dtype=float)

        if np.issubdtype(frame["index"].dtype, np.datetime64):
            frame["index"] = pd.to_datetime(frame["index"])
            frame = frame.sort_values("index")
            daily = frame.groupby(frame["index"].dt.normalize())["value"].mean()
            return daily.dropna()

        return pd.Series(frame["value"].values, index=frame["index"].values)

    def _build_range_series(
        self,
        plot_series: pd.Series,
        mode: str,
        range_source: Optional[pd.Series],
    ) -> Optional[pd.Series]:
        """Derive the companion range series for I-MR or average-range charts."""

        if mode == "grouped" and range_source is not None:
            return range_source.dropna()

        if len(plot_series) <= 1:
            return None

        return plot_series.diff().abs().dropna()

    def _build_timeframe_label(self, plot_series: pd.Series) -> str:
        """Compose the timeframe string used in report headings."""

        start_input = self.start_date_var.get().strip()
        end_input = self.end_date_var.get().strip()
        if start_input or end_input:
            if start_input and end_input and start_input == end_input:
                return start_input
            if start_input and end_input:
                return f"{start_input} to {end_input}"
            return start_input or end_input

        if isinstance(plot_series.index, pd.DatetimeIndex) and not plot_series.empty:
            start = plot_series.index.min().date()
            end = plot_series.index.max().date()
            if start == end:
                return start.strftime("%Y-%m-%d")
            return f"{start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}"

        return "all samples"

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
        plot_series: pd.Series,
        range_series: Optional[pd.Series],
        out_of_control_mask: pd.Series,
        mode: str,
        lsl: Optional[float],
        usl: Optional[float],
    ) -> None:
        """Refresh the run, histogram, and range charts with the latest analysis results."""
        self.ax_run.clear()
        self.ax_hist.clear()
        self.ax_range.clear()

        plot_series = plot_series.dropna()
        ooc_flags = out_of_control_mask.reindex(plot_series.index, fill_value=False)
        prepared_range = range_series.dropna() if isinstance(range_series, pd.Series) else range_series

        self._draw_run_hist_range(
            self.ax_run,
            self.ax_hist,
            self.ax_range,
            plot_series,
            prepared_range,
            ooc_flags,
            mode,
            lsl,
            usl,
        )

    def _draw_run_hist_range(
        self,
        ax_run,
        ax_hist,
        ax_range,
        plot_series: pd.Series,
        range_series: Optional[pd.Series],
        out_of_control_flags: pd.Series,
        mode: str,
        lsl: Optional[float],
        usl: Optional[float],
    ) -> None:
        """Plot the three headline visuals that summarise stability and distribution."""
        values = plot_series.values
        index = plot_series.index
        mean = float(np.mean(values)) if len(values) else 0.0
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        axis_label = self.index_column_var.get() or "Sample"
        if isinstance(index, pd.DatetimeIndex):
            x_values = index.to_pydatetime()
            axis_label = axis_label or "Date"
        else:
            try:
                x_values = index.astype(float)
            except (TypeError, ValueError):
                x_values = np.arange(len(values))

        ax_run.plot(
            x_values,
            values,
            color="steelblue",
            linewidth=1.4,
            marker="o",
            alpha=0.75,
        )
        flag_array = out_of_control_flags.reindex(plot_series.index, fill_value=False).to_numpy()
        if flag_array.any():
            ax_run.scatter(
                np.asarray(x_values)[flag_array],
                values[flag_array],
                color="red",
                label="Out of control",
                zorder=4,
            )
        ax_run.set_title("Run chart")
        ax_run.set_xlabel(axis_label)
        ax_run.set_ylabel("Value")
        if lsl is not None:
            ax_run.axhline(lsl, color="crimson", linestyle="--", label="LSL")
        if usl is not None:
            ax_run.axhline(usl, color="crimson", linestyle="--", label="USL")
        ax_run.axhline(mean, color="forestgreen", linestyle=":", label="Center line")
        if std and not np.isclose(std, 0):
            ax_run.axhline(mean + 3 * std, color="gray", linestyle="--", label="UCL")
            ax_run.axhline(mean - 3 * std, color="gray", linestyle="--", label="LCL")
        ax_run.legend(loc="upper right")

        counts, bins, _ = ax_hist.hist(values, bins="auto", alpha=0.7, color="steelblue")
        ax_hist.set_title("Histogram with normal fit")
        ax_hist.set_xlabel("Value")
        ax_hist.set_ylabel("Frequency")
        if lsl is not None:
            ax_hist.axvline(lsl, color="crimson", linestyle="--", label="LSL")
        if usl is not None:
            ax_hist.axvline(usl, color="crimson", linestyle="--", label="USL")
        if not np.isclose(std, 0) and len(bins) > 1:
            density_x = np.linspace(bins[0], bins[-1], 200)
            density_y = stats.norm.pdf(density_x, mean, std)
            bin_width = np.diff(bins).mean()
            ax_hist.plot(
                density_x,
                density_y * bin_width * len(values),
                color="orange",
                label="Normal fit",
            )
        ax_hist.legend(loc="upper right")

        ax_range.set_title("Moving range" if mode == "individual" else "Subgroup range")
        ax_range.set_xlabel("Sample")
        ax_range.set_ylabel("Range")
        if range_series is not None and not range_series.empty:
            range_values = (
                range_series.reset_index(drop=True)
                if isinstance(range_series, pd.Series)
                else pd.Series(range_series)
            )
            x_range = (
                np.arange(1, len(range_values) + 1)
                if mode == "individual"
                else np.arange(len(range_values))
            )
            ax_range.plot(
                x_range,
                range_values,
                color="slateblue",
                marker="s",
                linewidth=1.2,
            )
            avg_range = range_values.mean()
            ax_range.axhline(avg_range, color="forestgreen", linestyle=":", label="Average range")
            ax_range.legend(loc="upper right")
        else:
            ax_range.text(
                0.5,
                0.5,
                "Insufficient data",
                transform=ax_range.transAxes,
                ha="center",
                va="center",
            )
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
        self.ax_range.clear()
        self.canvas.draw_idle()

    def _update_suggestions(self, lines: Iterable[str]) -> None:
        self.suggestion_text.configure(state=tk.NORMAL)
        self.suggestion_text.delete("1.0", tk.END)
        for line in lines:
            self.suggestion_text.insert(tk.END, f"• {line}\n")
        self.suggestion_text.configure(state=tk.DISABLED)

    def _refresh_manual_entries(self) -> None:
        if not hasattr(self, "manual_tree"):
            return
        for item in self.manual_tree.get_children():
            self.manual_tree.delete(item)
        if not self._manual_entry_columns:
            return
        # Keep a rolling view of the most recent manual additions for quick auditing.
        for entry in self._manual_entries[-200:]:
            values = [self._format_cell(entry.get(col, "")) for col in self._manual_entry_columns]
            self.manual_tree.insert("", tk.END, values=values)

    @staticmethod
    def _format_cell(value: object) -> str:
        if isinstance(value, pd.Timestamp):
            return value.strftime("%Y-%m-%d %H:%M")
        return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)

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
        out_of_control_count: int,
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

        if out_of_control_count:
            suggestions.append(
                f"Detected {out_of_control_count} points breaching control rules. Investigate special causes."
            )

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

    @staticmethod
    def _flag_consecutive(condition: pd.Series, length: int) -> pd.Series:
        values = condition.astype(bool).to_numpy()
        result = np.zeros_like(values, dtype=bool)
        streak = 0
        for idx, flag in enumerate(values):
            if flag:
                streak += 1
                if streak >= length:
                    start = idx - length + 1
                    result[start : idx + 1] = True
            else:
                streak = 0
        return pd.Series(result, index=condition.index)

    @staticmethod
    def _flag_trend(series: pd.Series, length: int) -> pd.Series:
        clean = series.dropna()
        if clean.empty:
            return pd.Series(False, index=series.index)
        values = clean.to_numpy()
        inc = np.zeros(len(values), dtype=bool)
        dec = np.zeros(len(values), dtype=bool)
        inc_streak = 1
        dec_streak = 1
        for idx in range(1, len(values)):
            if values[idx] > values[idx - 1]:
                inc_streak += 1
                dec_streak = 1
            elif values[idx] < values[idx - 1]:
                dec_streak += 1
                inc_streak = 1
            else:
                inc_streak = dec_streak = 1

            if inc_streak >= length:
                start = idx - inc_streak + 1
                inc[start : idx + 1] = True
            if dec_streak >= length:
                start = idx - dec_streak + 1
                dec[start : idx + 1] = True

        mask = inc | dec
        trend_series = pd.Series(False, index=series.index)
        trend_series.loc[clean.index] = mask
        return trend_series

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

    def _coerce_to_dtype(self, text: str, series: pd.Series, column: str) -> Optional[object]:
        """Convert manual entry text into the dtype used by the source dataframe."""

        if np.issubdtype(series.dtype, np.datetime64):
            parsed = self._parse_date(text)
            if parsed is None:
                return None
            return parsed

        if ptypes.is_bool_dtype(series.dtype):
            lowered = text.lower()
            if lowered in {"true", "1", "yes", "y"}:
                return True
            if lowered in {"false", "0", "no", "n"}:
                return False
            messagebox.showwarning("Value error", f"Column {column} expects a boolean value.")
            return None

        if ptypes.is_numeric_dtype(series.dtype):
            try:
                return float(text)
            except ValueError:
                messagebox.showwarning("Value error", f"Column {column} expects a numeric value.")
                return None

        return text

    def _save_dataset(self) -> None:
        if self._data_path is None or self._raw_df is None:
            return
        try:
            if self._data_path.suffix.lower() == ".csv":
                self._raw_df.to_csv(self._data_path, index=False)
            elif self._data_path.suffix.lower() in {".xlsx", ".xls"}:
                self._raw_df.to_excel(self._data_path, index=False)
        except Exception as exc:  # pragma: no cover - GUI feedback path
            messagebox.showerror("Save error", f"Could not update file:\n{exc}")


class ParetoWindow(tk.Toplevel):
    """Standalone window for Pareto analysis."""

    def __init__(self, master: tk.Tk) -> None:
        super().__init__(master)
        self.title("Pareto Analysis")
        self.geometry("1100x760")
        self.transient(master)

        self._raw_df: Optional[pd.DataFrame] = None
        self._data_path: Optional[Path] = None
        self._latest_table: Optional[pd.DataFrame] = None

        self.file_var = tk.StringVar()
        self.category_column_var = tk.StringVar()
        self.value_column_var = tk.StringVar()
        self.date_column_var = tk.StringVar()
        self.filter_column_var = tk.StringVar()
        self.filter_value_var = tk.StringVar()
        self.start_date_var = tk.StringVar()
        self.end_date_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Load a dataset to begin.")

        self._build_ui()

    # ------------------------------ UI ----------------------------------
    def _build_ui(self) -> None:
        container = ttk.Frame(self)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        controls = ttk.LabelFrame(container, text="Source & filters")
        controls.pack(fill=tk.X)

        ttk.Button(controls, text="Open file", command=self._handle_open_file).grid(
            row=0, column=0, padx=5, pady=5, sticky="w"
        )
        ttk.Label(controls, textvariable=self.file_var).grid(row=0, column=1, columnspan=3, sticky="w", padx=5)

        labels = [
            ("Category column", self.category_column_var),
            ("Value column (optional)", self.value_column_var),
            ("Date column", self.date_column_var),
            ("Filter column", self.filter_column_var),
            ("Filter value", self.filter_value_var),
        ]

        self.comboboxes: Dict[str, ttk.Combobox] = {}
        for idx, (label_text, var) in enumerate(labels, start=1):
            ttk.Label(controls, text=label_text).grid(row=idx, column=0, sticky="w", padx=5, pady=2)
            box = ttk.Combobox(controls, textvariable=var, state="readonly", width=28)
            box.grid(row=idx, column=1, sticky="w", padx=5, pady=2)
            self.comboboxes[label_text] = box

        self.comboboxes["Filter column"].bind("<<ComboboxSelected>>", self._update_filter_values)
        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(3, weight=1)

        ttk.Label(controls, text="Start date").grid(row=6, column=0, sticky="w", padx=5, pady=2)
        ttk.Entry(controls, textvariable=self.start_date_var).grid(row=6, column=1, sticky="w", padx=5, pady=2)
        ttk.Label(controls, text="End date").grid(row=6, column=2, sticky="w", padx=5, pady=2)
        ttk.Entry(controls, textvariable=self.end_date_var).grid(row=6, column=3, sticky="w", padx=5, pady=2)

        action_frame = ttk.Frame(controls)
        action_frame.grid(row=7, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Button(action_frame, text="Analyze", command=self._run_analysis).pack(side=tk.LEFT)
        ttk.Button(action_frame, text="Export PDF", command=self._export_pdf).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(action_frame, text="Close", command=self.destroy).pack(side=tk.LEFT, padx=(6, 0))

        ttk.Label(controls, textvariable=self.status_var, foreground="green").grid(
            row=8, column=0, columnspan=4, sticky="w", padx=5, pady=(4, 2)
        )

        plot_frame = ttk.Frame(container)
        plot_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        self.figure = Figure(figsize=(8, 5))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # --------------------------- Data handling ---------------------------
    def _handle_open_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Open dataset",
            filetypes=[
                ("Data files", "*.csv *.xlsx *.xls"),
                ("CSV", "*.csv"),
                ("Excel", "*.xlsx *.xls"),
                ("All", "*.*"),
            ],
        )
        if not path:
            return
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        except Exception as exc:
            messagebox.showerror("Pareto", f"Could not open file:\n{exc}")
            return
        if df.empty:
            messagebox.showwarning("Pareto", "The selected file has no rows.")
            return

        df = df.dropna(axis=0, how="all").reset_index(drop=True)
        self._raw_df = df
        self._data_path = Path(path)
        self.file_var.set(path)
        columns = df.columns.tolist()
        for label, box in self.comboboxes.items():
            box.configure(values=[""] + columns)
            box.set("")
        self.filter_value_var.set("")
        self.status_var.set("Select the category column and click Analyze.")
        self._latest_table = None
        self.ax.clear()
        self.canvas.draw_idle()
        self._update_filter_values()

    def _run_analysis(self) -> None:
        if self._raw_df is None:
            messagebox.showinfo("Pareto", "Load a dataset first.")
            return

        category = self.category_column_var.get()
        if not category:
            messagebox.showwarning("Pareto", "Select the category column to analyze.")
            return

        df = self._raw_df.copy()
        filter_column = self.filter_column_var.get()
        filter_value = self.filter_value_var.get()
        if filter_column and filter_value:
            df = df[df[filter_column].astype(str) == filter_value]

        date_column = self.date_column_var.get()
        if date_column:
            try:
                df[date_column] = pd.to_datetime(df[date_column])
            except Exception:
                messagebox.showwarning("Pareto", f"Column {date_column} could not be parsed as dates.")
                return
            start = self._parse_date(self.start_date_var.get())
            end = self._parse_date(self.end_date_var.get())
            if start:
                df = df[df[date_column] >= start]
            if end:
                df = df[df[date_column] <= end]

        if df.empty:
            messagebox.showinfo("Pareto", "No data remained after filtering.")
            return

        value_column = self.value_column_var.get()
        df = df.dropna(subset=[category])
        if value_column:
            numeric = pd.to_numeric(df[value_column], errors="coerce")
            grouped = (
                df.assign(_value=numeric)
                .dropna(subset=["_value"])
                .groupby(category)["_value"]
                .sum()
            )
        else:
            grouped = df.groupby(category).size()

        if grouped.empty:
            messagebox.showinfo("Pareto", "No categories to plot.")
            return

        table = grouped.sort_values(ascending=False).to_frame(name="Contribution")
        total = float(table["Contribution"].sum())
        if total == 0:
            messagebox.showinfo("Pareto", "All category totals are zero; nothing to plot.")
            return
        top_n = 15
        if len(table) > top_n:
            remainder = table.iloc[top_n:]["Contribution"].sum()
            table = table.iloc[:top_n]
            table.loc["Other"] = remainder
        table["Cumulative"] = table["Contribution"].cumsum()
        table["CumulativePct"] = 100 * table["Cumulative"] / total
        self._latest_table = table

        self._draw_pareto(table, category, value_column)
        timeframe = self._timeframe_label()
        self.status_var.set(
            f"Pareto computed for {len(table)} categories (Total = {total:.4g}) over {timeframe}."
        )

    # ------------------------------- Charts -------------------------------
    def _draw_pareto(self, table: pd.DataFrame, category: str, value_column: str) -> None:
        self.ax.clear()
        labels = table.index.astype(str)
        values = table["Contribution"].to_numpy()
        cumulative_pct = table["CumulativePct"].to_numpy()
        x = np.arange(len(labels))

        bars = self.ax.bar(x, values, color="steelblue")
        self.ax.set_title("Pareto chart")
        self.ax.set_xlabel(category)
        self.ax.set_ylabel("Sum" if value_column else "Count")
        self.ax.set_xticks(x)
        self.ax.set_xticklabels(labels, rotation=35, ha="right")

        ax2 = self.ax.twinx()
        ax2.plot(x, cumulative_pct, color="orange", marker="o", linewidth=1.5)
        ax2.set_ylabel("Cumulative %")
        ax2.set_ylim(0, 110)
        ax2.axhline(80, color="gray", linestyle="--", linewidth=1)

        eighty_idx = int(np.clip(np.searchsorted(cumulative_pct, 80, side="left"), 0, len(labels) - 1))
        x_center = bars[eighty_idx].get_x() + bars[eighty_idx].get_width() / 2
        self.ax.axvline(x_center, color="gray", linestyle="--", linewidth=1)
        ax2.annotate(
            "80%",
            xy=(x_center, 80),
            xytext=(8, -12),
            textcoords="offset points",
            color="gray",
            fontsize=9,
        )

        for rect in bars:
            height = rect.get_height()
            self.ax.annotate(
                f"{height:,.0f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

        self.figure.tight_layout()
        self.canvas.draw()

    def _export_pdf(self) -> None:
        if self._latest_table is None or self._latest_table.empty:
            messagebox.showinfo("Pareto", "Run an analysis before exporting.")
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Export Pareto PDF",
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
        )
        if not path:
            return

        timeframe = self._timeframe_label()
        category = self.category_column_var.get()
        value_column = self.value_column_var.get()

        fig = Figure(figsize=(11.69, 8.27))
        ax = fig.add_subplot(111)

        labels = self._latest_table.index.astype(str)
        values = self._latest_table["Contribution"].to_numpy()
        cumulative = self._latest_table["CumulativePct"].to_numpy()
        x = np.arange(len(labels))

        bars = ax.bar(x, values, color="steelblue")
        ax.set_title(f"Pareto chart for {category} on {timeframe}")
        ax.set_xlabel(category)
        ax.set_ylabel("Sum" if value_column else "Count")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax2 = ax.twinx()
        ax2.plot(x, cumulative, color="orange", marker="o", linewidth=1.5)
        ax2.set_ylabel("Cumulative %")
        ax2.set_ylim(0, 110)
        ax2.axhline(80, color="gray", linestyle="--", linewidth=1)

        eighty_idx = int(np.clip(np.searchsorted(cumulative, 80, side="left"), 0, len(labels) - 1))
        x_center = bars[eighty_idx].get_x() + bars[eighty_idx].get_width() / 2
        ax.axvline(x_center, color="gray", linestyle="--", linewidth=1)
        ax2.annotate(
            "80%",
            xy=(x_center, 80),
            xytext=(8, -12),
            textcoords="offset points",
            color="gray",
            fontsize=9,
        )

        for rect in bars:
            height = rect.get_height()
            ax.annotate(
                f"{height:,.0f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

        fig.tight_layout()
        try:
            with PdfPages(path) as pdf:
                pdf.savefig(fig, bbox_inches="tight")
            messagebox.showinfo("Pareto", f"Report saved to {path}")
        except Exception as exc:
            messagebox.showerror("Pareto", f"Could not export PDF:\n{exc}")

    # ---------------------------- Helpers ---------------------------------
    def _timeframe_label(self) -> str:
        start = self.start_date_var.get().strip()
        end = self.end_date_var.get().strip()
        if start or end:
            if start and end and start == end:
                return start
            if start and end:
                return f"{start} to {end}"
            return start or end or "all data"
        if self._latest_table is not None and self.date_column_var.get():
            return "selected period"
        return "all data"

    @staticmethod
    def _parse_date(text: str) -> Optional[pd.Timestamp]:
        text = text.strip()
        if not text:
            return None
        try:
            return pd.to_datetime(text)
        except (ValueError, TypeError):
            messagebox.showwarning("Pareto", f"Could not parse date: {text}")
            return None

    def _update_filter_values(self, _event: Optional[tk.Event] = None) -> None:
        if self._raw_df is None:
            self.comboboxes["Filter value"].configure(values=[""])
            self.filter_value_var.set("")
            return
        column = self.filter_column_var.get()
        if not column:
            self.comboboxes["Filter value"].configure(values=[""])
            self.filter_value_var.set("")
            return
        unique = (
            self._raw_df[column]
            .dropna()
            .astype(str)
            .sort_values()
            .unique()
            .tolist()
        )
        self.comboboxes["Filter value"].configure(values=[""] + unique)
        self.filter_value_var.set("")

def launch() -> None:
    app = QualityApp()
    app.mainloop()


if __name__ == "__main__":
    launch()
