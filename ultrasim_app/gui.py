from __future__ import annotations

from pathlib import Path
import queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pymust

from ultrasim_app.backend import (
    MM_TO_M,
    UltrasimError,
    create_scatterer_map,
    load_scatterers_from_file,
    run_simulation,
)
from ultrasim_app.models import (
    APODIZATION_PRESETS,
    AppScenario,
    BUILTIN_PROBES,
    FNUMBER_MODES,
    GRID_MODES,
    INTERPOLATION_METHODS,
    SCATTERER_PRESETS,
    TRANSMIT_MODES,
    WALL_FILTER_METHODS,
)
from ultrasim_app.help_docs import (
    DOCS_ROOT,
    HELP_SECTIONS,
    ensure_help_docs,
    get_doc_path,
    get_root_index_path,
    get_section_index_path,
)


def _format_list(values: list[float], precision: int = 4, limit: int | None = None) -> str:
    if not values:
        return ""
    text = ", ".join(f"{value:.{precision}f}".rstrip("0").rstrip(".") for value in values)
    if limit is None or len(text) <= limit:
        return text
    return text[:limit] + "..."


def _parse_list(text: str) -> list[float]:
    if not text.strip():
        return []
    return [float(part.strip()) for part in text.split(",") if part.strip()]


class ScrollableFrame(ttk.Frame):
    def __init__(self, master: tk.Widget) -> None:
        super().__init__(master)
        canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        self.container = ttk.Frame(canvas)
        self.container.bind(
            "<Configure>",
            lambda event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas_window = canvas.create_window((0, 0), window=self.container, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        def _resize_width(event: tk.Event[tk.Misc]) -> None:
            canvas.itemconfigure(canvas_window, width=event.width)

        canvas.bind("<Configure>", _resize_width)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)


class PlotPanel(ttk.Frame):
    def __init__(self, master: tk.Widget) -> None:
        super().__init__(master)
        self.figure = Figure(figsize=(7.0, 5.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def draw(self) -> None:
        self.figure.tight_layout()
        self.canvas.draw_idle()


class DocumentationBrowser(tk.Toplevel):
    def __init__(self, master: "UltrasimApp") -> None:
        super().__init__(master)
        self.title("Simulator Documentation")
        self.geometry("1180x760")
        self.minsize(900, 580)
        self._node_paths: dict[str, Path] = {}
        self._path_var = tk.StringVar(value=str(get_root_index_path()))
        self._build_ui()
        self._populate_tree()
        self.show_node("overview")

    def _build_ui(self) -> None:
        header = ttk.Frame(self)
        header.pack(fill=tk.X, padx=12, pady=(12, 6))
        ttk.Label(
            header,
            text="Control Documentation",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "Every documented control has a matching text file under the app docs folder. "
                "Choose a section or control to read what it means and how it affects results."
            ),
            wraplength=1080,
        ).pack(anchor="w", pady=(4, 6))
        ttk.Label(
            header,
            textvariable=self._path_var,
            foreground="#555555",
            wraplength=1080,
        ).pack(anchor="w")

        pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        pane.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        nav_frame = ttk.Frame(pane)
        nav_frame.columnconfigure(0, weight=1)
        nav_frame.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(nav_frame, show="tree", selectmode="browse")
        nav_scroll = ttk.Scrollbar(nav_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=nav_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        nav_scroll.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        pane.add(nav_frame, weight=1)

        text_frame = ttk.Frame(pane)
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.text = tk.Text(
            text_frame,
            wrap="word",
            font=("Segoe UI", 10),
            padx=12,
            pady=12,
            relief=tk.FLAT,
        )
        text_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=text_scroll.set, state=tk.DISABLED)
        self.text.grid(row=0, column=0, sticky="nsew")
        text_scroll.grid(row=0, column=1, sticky="ns")
        pane.add(text_frame, weight=3)

    def _populate_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self._node_paths.clear()
        self.tree.insert("", "end", iid="overview", text="Overview", open=True)
        self._node_paths["overview"] = get_root_index_path()
        for section in HELP_SECTIONS:
            section_node = f"section:{section.section_id}"
            self.tree.insert("", "end", iid=section_node, text=section.title, open=False)
            self._node_paths[section_node] = get_section_index_path(section.section_id)
            for entry in section.entries:
                entry_node = f"entry:{entry.key}"
                self.tree.insert(section_node, "end", iid=entry_node, text=entry.title)
                self._node_paths[entry_node] = get_doc_path(entry.key)

    def _on_tree_select(self, _event: object) -> None:
        selection = self.tree.selection()
        if selection:
            self._show_path(selection[0])

    def _show_path(self, node_id: str) -> None:
        path = self._node_paths[node_id]
        self._path_var.set(str(path))
        text = path.read_text(encoding="utf-8")
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", text)
        self.text.configure(state=tk.DISABLED)
        self.text.yview_moveto(0.0)

    def show_node(self, node_id: str) -> None:
        parent = self.tree.parent(node_id)
        while parent:
            self.tree.item(parent, open=True)
            parent = self.tree.parent(parent)
        self.tree.selection_set(node_id)
        self.tree.focus(node_id)
        self.tree.see(node_id)
        self._show_path(node_id)


class UltrasimApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Auri PyMUST Ultrasound Simulator")
        self.geometry("1780x1000")
        self.minsize(1400, 850)
        ttk.Style(self).theme_use("clam")

        self.worker_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.current_result = None
        self.documentation_window: DocumentationBrowser | None = None
        self.scenario = AppScenario()
        create_scatterer_map(self.scenario)
        self.vars: dict[str, tk.Variable] = {}
        ensure_help_docs()

        self._build_variables()
        self._build_ui()
        self._load_probe_defaults()
        self.sync_controls_from_scenario()
        self.render_layout_only()
        self.after(150, self._poll_worker_queue)

    def _build_variables(self) -> None:
        def string(name: str, value: str = "") -> None:
            self.vars[name] = tk.StringVar(value=value)

        def boolean(name: str, value: bool = False) -> None:
            self.vars[name] = tk.BooleanVar(value=value)

        string("title")
        string("scatterer_preset")
        string("scatterer_width_mm")
        string("scatterer_depth_mm")
        string("scatterer_meandist_mm")
        string("scatterer_cyst_radius_mm")
        string("scatterer_cyst_center_x_mm")
        string("scatterer_cyst_center_z_mm")
        string("scatterer_tube_radius_mm")
        string("scatterer_tube_center_x_mm")
        string("scatterer_tube_center_z_mm")
        string("scatterer_peak_velocity_mm_s")
        string("scatterer_point_depths_mm")
        string("scatterer_seed")
        string("scatterer_summary")

        string("probe_mode")
        string("probe_builtin_name")
        string("probe_nelements")
        string("probe_fc_mhz")
        string("probe_pitch_mm")
        string("probe_width_mm")
        string("probe_kerf_mm")
        string("probe_bandwidth_pct")
        string("probe_height_mm")
        string("probe_focus_mm")
        string("probe_radius_mm")
        string("probe_sound_speed_m_s")
        string("probe_attenuation_db_cm_mhz")
        string("probe_fs_multiplier")
        string("probe_tx_cycles")
        string("probe_tx_freq_sweep_mhz")
        string("probe_baffle_mode")
        string("probe_baffle_alpha")
        string("probe_custom_x_positions_mm")
        string("probe_custom_z_positions_mm")
        string("probe_custom_rx_delay_us")

        string("tx_mode")
        string("tx_focus_x_mm")
        string("tx_focus_z_mm")
        string("tx_plane_tilt_deg")
        string("tx_circular_tilt_deg")
        string("tx_circular_width_deg")
        string("tx_apodization")
        string("tx_custom_apodization")
        string("tx_repetitions")
        string("tx_prf_hz")
        string("tx_t0_us")
        boolean("tx_passive_imaging")

        string("grid_mode")
        string("grid_nx")
        string("grid_nz")
        string("grid_x_min_mm")
        string("grid_x_max_mm")
        string("grid_z_min_mm")
        string("grid_z_max_mm")
        string("grid_polar_width_deg")

        string("recon_interpolation")
        string("recon_dynamic_range_db")
        string("recon_fnumber_mode")
        string("recon_fnumber_value")
        string("recon_rx_angle_deg")
        boolean("recon_use_virtual_source")
        boolean("recon_apply_tgc")
        boolean("recon_compute_pressure_field")
        boolean("recon_quick_pressure_field")

        boolean("doppler_enabled")
        string("doppler_wall_filter_method")
        string("doppler_wall_filter_order")
        string("doppler_spatial_average_x")
        string("doppler_spatial_average_z")
        string("doppler_lag")
        string("doppler_gate_x_mm")
        string("doppler_gate_z_mm")
        string("doppler_gate_radius_mm")
        string("doppler_spectral_window")
        string("doppler_spectral_overlap")

        string("advanced_db_threshold_db")
        string("advanced_frequency_step_scale")
        string("advanced_element_splitting")
        boolean("advanced_full_frequency_directivity")
        string("status", "Ready.")

    def _build_ui(self) -> None:
        root_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        root_pane.pack(fill=tk.BOTH, expand=True)

        self.controls = ScrollableFrame(root_pane)
        root_pane.add(self.controls, weight=1)

        right_frame = ttk.Frame(root_pane)
        root_pane.add(right_frame, weight=3)

        self._build_control_column(self.controls.container)
        self._build_output_column(right_frame)

    def _build_control_column(self, parent: ttk.Frame) -> None:
        header = ttk.Frame(parent)
        header.pack(fill=tk.X, padx=12, pady=(12, 6))
        ttk.Label(
            header,
            text="Auri PyMUST Ultrasound Simulator",
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        ttk.Label(
            header,
            text=(
                "Use presets or import a scatterer map, choose a built-in or custom probe, "
                "then run B-mode, pressure-field, Doppler, and spectral Doppler studies."
            ),
            wraplength=420,
        ).pack(anchor="w", pady=(4, 8))

        button_row = ttk.Frame(parent)
        button_row.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.run_button = ttk.Button(button_row, text="Run Simulation", command=self.run_simulation_async)
        self.run_button.pack(side=tk.LEFT)
        ttk.Button(button_row, text="Generate Preset", command=self.generate_preset_map).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        ttk.Button(button_row, text="Load Scenario", command=self.load_scenario_file).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        ttk.Button(button_row, text="Save Scenario", command=self.save_scenario_file).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        ttk.Button(button_row, text="Documentation", command=self.open_documentation).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        ttk.Label(
            parent,
            textvariable=self.vars["status"],
            foreground="#184e77",
            wraplength=420,
        ).pack(fill=tk.X, padx=12, pady=(0, 8))

        self._build_scenario_frame(parent)
        self._build_scatterer_frame(parent)
        self._build_probe_frame(parent)
        self._build_transmit_frame(parent)
        self._build_grid_frame(parent)
        self._build_reconstruction_frame(parent)
        self._build_doppler_frame(parent)
        self._build_advanced_frame(parent)

    def _build_output_column(self, parent: ttk.Frame) -> None:
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.layout_panel = PlotPanel(notebook)
        self.bmode_panel = PlotPanel(notebook)
        self.rf_panel = PlotPanel(notebook)
        self.pressure_panel = PlotPanel(notebook)
        self.doppler_panel = PlotPanel(notebook)
        self.spectral_panel = PlotPanel(notebook)

        notebook.add(self.layout_panel, text="Layout")
        notebook.add(self.bmode_panel, text="B-mode")
        notebook.add(self.rf_panel, text="RF / IQ")
        notebook.add(self.pressure_panel, text="Pressure")
        notebook.add(self.doppler_panel, text="Color Doppler")
        notebook.add(self.spectral_panel, text="Spectral Doppler")

    def _labeled_entry(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable_name: str,
        width: int = 12,
        column: int = 0,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=6, pady=4)
        ttk.Entry(parent, textvariable=self.vars[variable_name], width=width).grid(
            row=row, column=column + 1, sticky="ew", padx=6, pady=4
        )

    def _labeled_combo(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable_name: str,
        values: list[str],
        width: int = 18,
        column: int = 0,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=6, pady=4)
        ttk.Combobox(
            parent,
            textvariable=self.vars[variable_name],
            values=values,
            width=width,
            state="readonly",
        ).grid(row=row, column=column + 1, sticky="ew", padx=6, pady=4)

    def _build_scenario_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Scenario")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        self._labeled_entry(frame, 0, "Title", "title", width=42)
        ttk.Label(
            frame,
            text="Units are mm, MHz, us, and m/s in the controls. Internally everything is converted to SI for PyMUST.",
            wraplength=410,
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 8))

    def _build_scatterer_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Scatterers")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        self._labeled_combo(frame, 0, "Preset", "scatterer_preset", list(SCATTERER_PRESETS), width=20)
        ttk.Button(frame, text="Import CSV / NPZ", command=self.import_scatterers).grid(
            row=0, column=2, columnspan=2, sticky="ew", padx=6, pady=4
        )
        self._labeled_entry(frame, 1, "Width (mm)", "scatterer_width_mm")
        self._labeled_entry(frame, 1, "Depth (mm)", "scatterer_depth_mm", column=2)
        self._labeled_entry(frame, 2, "Mean dist (mm)", "scatterer_meandist_mm")
        self._labeled_entry(frame, 2, "Seed", "scatterer_seed", column=2)
        self._labeled_entry(frame, 3, "Cyst radius", "scatterer_cyst_radius_mm")
        self._labeled_entry(frame, 3, "Cyst center x", "scatterer_cyst_center_x_mm", column=2)
        self._labeled_entry(frame, 4, "Cyst center z", "scatterer_cyst_center_z_mm")
        self._labeled_entry(frame, 4, "Tube radius", "scatterer_tube_radius_mm", column=2)
        self._labeled_entry(frame, 5, "Tube center x", "scatterer_tube_center_x_mm")
        self._labeled_entry(frame, 5, "Tube center z", "scatterer_tube_center_z_mm", column=2)
        self._labeled_entry(frame, 6, "Peak vel (mm/s)", "scatterer_peak_velocity_mm_s")
        self._labeled_entry(frame, 6, "Point depths", "scatterer_point_depths_mm", width=20, column=2)
        ttk.Label(
            frame,
            textvariable=self.vars["scatterer_summary"],
            wraplength=410,
            foreground="#444444",
        ).grid(row=7, column=0, columnspan=4, sticky="w", padx=6, pady=(4, 8))

    def _build_probe_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Probe")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        self._labeled_combo(frame, 0, "Mode", "probe_mode", ["builtin", "custom"], width=16)
        self._labeled_combo(frame, 0, "Built-in probe", "probe_builtin_name", list(BUILTIN_PROBES), width=20, column=2)
        ttk.Button(frame, text="Load Built-in Defaults", command=self._load_probe_defaults).grid(
            row=1, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 8)
        )
        self._labeled_entry(frame, 2, "Elements", "probe_nelements")
        self._labeled_entry(frame, 2, "fc (MHz)", "probe_fc_mhz", column=2)
        self._labeled_entry(frame, 3, "Pitch (mm)", "probe_pitch_mm")
        self._labeled_entry(frame, 3, "Width (mm)", "probe_width_mm", column=2)
        self._labeled_entry(frame, 4, "Kerf (mm)", "probe_kerf_mm")
        self._labeled_entry(frame, 4, "Bandwidth (%)", "probe_bandwidth_pct", column=2)
        self._labeled_entry(frame, 5, "Height (mm)", "probe_height_mm")
        self._labeled_entry(frame, 5, "Elev. focus (mm)", "probe_focus_mm", column=2)
        self._labeled_entry(frame, 6, "Radius (mm)", "probe_radius_mm")
        self._labeled_entry(frame, 6, "Sound speed", "probe_sound_speed_m_s", column=2)
        self._labeled_entry(frame, 7, "Attenuation", "probe_attenuation_db_cm_mhz")
        self._labeled_entry(frame, 7, "Fs multiplier", "probe_fs_multiplier", column=2)
        self._labeled_entry(frame, 8, "TX cycles", "probe_tx_cycles")
        self._labeled_entry(frame, 8, "Chirp sweep", "probe_tx_freq_sweep_mhz", column=2)
        self._labeled_combo(frame, 9, "Baffle", "probe_baffle_mode", ["soft", "rigid", "alpha"], width=16)
        self._labeled_entry(frame, 9, "Baffle alpha", "probe_baffle_alpha", column=2)

        ttk.Label(frame, text="Custom x positions (mm)").grid(
            row=10, column=0, sticky="w", padx=6, pady=(8, 4)
        )
        ttk.Entry(frame, textvariable=self.vars["probe_custom_x_positions_mm"], width=58).grid(
            row=10, column=1, columnspan=3, sticky="ew", padx=6, pady=(8, 4)
        )
        ttk.Label(frame, text="Custom z positions (mm)").grid(
            row=11, column=0, sticky="w", padx=6, pady=4
        )
        ttk.Entry(frame, textvariable=self.vars["probe_custom_z_positions_mm"], width=58).grid(
            row=11, column=1, columnspan=3, sticky="ew", padx=6, pady=4
        )
        ttk.Label(frame, text="Custom RX delays (us)").grid(
            row=12, column=0, sticky="w", padx=6, pady=4
        )
        ttk.Entry(frame, textvariable=self.vars["probe_custom_rx_delay_us"], width=58).grid(
            row=12, column=1, columnspan=3, sticky="ew", padx=6, pady=4
        )
        ttk.Button(frame, text="Populate Manual Linear Layout", command=self.populate_manual_positions).grid(
            row=13, column=0, columnspan=4, sticky="ew", padx=6, pady=(4, 8)
        )

    def _build_transmit_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Transmit / Acquisition")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        self._labeled_combo(frame, 0, "Mode", "tx_mode", list(TRANSMIT_MODES), width=16)
        self._labeled_combo(frame, 0, "Apodization", "tx_apodization", list(APODIZATION_PRESETS), width=16, column=2)
        self._labeled_entry(frame, 1, "Focus x (mm)", "tx_focus_x_mm")
        self._labeled_entry(frame, 1, "Focus z (mm)", "tx_focus_z_mm", column=2)
        self._labeled_entry(frame, 2, "Plane tilt", "tx_plane_tilt_deg")
        self._labeled_entry(frame, 2, "Circular tilt", "tx_circular_tilt_deg", column=2)
        self._labeled_entry(frame, 3, "Circular width", "tx_circular_width_deg")
        self._labeled_entry(frame, 3, "PRF (Hz)", "tx_prf_hz", column=2)
        self._labeled_entry(frame, 4, "Repetitions", "tx_repetitions")
        self._labeled_entry(frame, 4, "t0 (us)", "tx_t0_us", column=2)
        ttk.Checkbutton(
            frame,
            text="Passive imaging (no TX contribution in DAS)",
            variable=self.vars["tx_passive_imaging"],
        ).grid(row=5, column=0, columnspan=4, sticky="w", padx=6, pady=(2, 4))
        ttk.Label(frame, text="Custom apodization values").grid(
            row=6, column=0, sticky="w", padx=6, pady=(4, 4)
        )
        ttk.Entry(frame, textvariable=self.vars["tx_custom_apodization"], width=58).grid(
            row=6, column=1, columnspan=3, sticky="ew", padx=6, pady=(4, 8)
        )

    def _build_grid_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Image / Pressure Grid")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        self._labeled_combo(frame, 0, "Grid mode", "grid_mode", list(GRID_MODES), width=16)
        self._labeled_entry(frame, 0, "Polar width", "grid_polar_width_deg", column=2)
        self._labeled_entry(frame, 1, "nx", "grid_nx")
        self._labeled_entry(frame, 1, "nz", "grid_nz", column=2)
        self._labeled_entry(frame, 2, "x min (mm)", "grid_x_min_mm")
        self._labeled_entry(frame, 2, "x max (mm)", "grid_x_max_mm", column=2)
        self._labeled_entry(frame, 3, "z min (mm)", "grid_z_min_mm")
        self._labeled_entry(frame, 3, "z max (mm)", "grid_z_max_mm", column=2)

    def _build_reconstruction_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Reconstruction")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        self._labeled_combo(frame, 0, "Interpolation", "recon_interpolation", list(INTERPOLATION_METHODS), width=16)
        self._labeled_entry(frame, 0, "Dynamic range", "recon_dynamic_range_db", column=2)
        self._labeled_combo(frame, 1, "F-number", "recon_fnumber_mode", list(FNUMBER_MODES), width=16)
        self._labeled_entry(frame, 1, "F-number value", "recon_fnumber_value", column=2)
        self._labeled_entry(frame, 2, "RX angle", "recon_rx_angle_deg")
        ttk.Checkbutton(frame, text="Use virtual source in DAS", variable=self.vars["recon_use_virtual_source"]).grid(
            row=2, column=2, columnspan=2, sticky="w", padx=6, pady=4
        )
        ttk.Checkbutton(frame, text="Apply TGC", variable=self.vars["recon_apply_tgc"]).grid(
            row=3, column=0, sticky="w", padx=6, pady=4
        )
        ttk.Checkbutton(
            frame,
            text="Compute pressure field",
            variable=self.vars["recon_compute_pressure_field"],
        ).grid(row=3, column=2, sticky="w", padx=6, pady=4)
        ttk.Checkbutton(
            frame,
            text="Quick pressure field",
            variable=self.vars["recon_quick_pressure_field"],
        ).grid(row=4, column=0, sticky="w", padx=6, pady=(0, 8))

    def _build_doppler_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Doppler / Spectral")
        frame.pack(fill=tk.X, padx=12, pady=6)
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)

        ttk.Checkbutton(
            frame,
            text="Enable Doppler outputs",
            variable=self.vars["doppler_enabled"],
        ).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=4)
        self._labeled_combo(frame, 1, "Wall filter", "doppler_wall_filter_method", list(WALL_FILTER_METHODS), width=16)
        self._labeled_entry(frame, 1, "Filter order", "doppler_wall_filter_order", column=2)
        self._labeled_entry(frame, 2, "Spatial avg X", "doppler_spatial_average_x")
        self._labeled_entry(frame, 2, "Spatial avg Z", "doppler_spatial_average_z", column=2)
        self._labeled_entry(frame, 3, "Lag", "doppler_lag")
        self._labeled_entry(frame, 3, "Gate radius", "doppler_gate_radius_mm", column=2)
        self._labeled_entry(frame, 4, "Gate x (mm)", "doppler_gate_x_mm")
        self._labeled_entry(frame, 4, "Gate z (mm)", "doppler_gate_z_mm", column=2)
        self._labeled_entry(frame, 5, "Spec. window", "doppler_spectral_window")
        self._labeled_entry(frame, 5, "Spec. overlap", "doppler_spectral_overlap", column=2)

    def _build_advanced_frame(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Advanced PyMUST Options")
        frame.pack(fill=tk.X, padx=12, pady=(6, 14))
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)
        self._labeled_entry(frame, 0, "dB threshold", "advanced_db_threshold_db")
        self._labeled_entry(frame, 0, "Freq. step scale", "advanced_frequency_step_scale", column=2)
        self._labeled_entry(frame, 1, "Element splitting", "advanced_element_splitting")
        ttk.Checkbutton(
            frame,
            text="Full-frequency directivity",
            variable=self.vars["advanced_full_frequency_directivity"],
        ).grid(row=1, column=2, columnspan=2, sticky="w", padx=6, pady=4)
        ttk.Label(
            frame,
            text="Tip: for Doppler, increase repetitions and PRF; for pressure-field previews, quick mode is much faster.",
            wraplength=410,
        ).grid(row=2, column=0, columnspan=4, sticky="w", padx=6, pady=(2, 8))

    def sync_controls_from_scenario(self) -> None:
        scenario = self.scenario
        self.vars["title"].set(scenario.title)

        preset = scenario.scatterer_preset
        self.vars["scatterer_preset"].set(preset.preset_name)
        self.vars["scatterer_width_mm"].set(str(preset.width_mm))
        self.vars["scatterer_depth_mm"].set(str(preset.depth_mm))
        self.vars["scatterer_meandist_mm"].set(str(preset.meandist_mm))
        self.vars["scatterer_cyst_radius_mm"].set(str(preset.cyst_radius_mm))
        self.vars["scatterer_cyst_center_x_mm"].set(str(preset.cyst_center_x_mm))
        self.vars["scatterer_cyst_center_z_mm"].set(str(preset.cyst_center_z_mm))
        self.vars["scatterer_tube_radius_mm"].set(str(preset.tube_radius_mm))
        self.vars["scatterer_tube_center_x_mm"].set(str(preset.tube_center_x_mm))
        self.vars["scatterer_tube_center_z_mm"].set(str(preset.tube_center_z_mm))
        self.vars["scatterer_peak_velocity_mm_s"].set(str(preset.peak_velocity_mm_s))
        self.vars["scatterer_point_depths_mm"].set(_format_list(preset.point_target_depths_mm, precision=2))
        self.vars["scatterer_seed"].set(str(preset.seed))

        probe = scenario.probe
        self.vars["probe_mode"].set(probe.mode)
        self.vars["probe_builtin_name"].set(probe.builtin_name)
        self.vars["probe_nelements"].set(str(probe.nelements))
        self.vars["probe_fc_mhz"].set(str(probe.fc_mhz))
        self.vars["probe_pitch_mm"].set(str(probe.pitch_mm))
        self.vars["probe_width_mm"].set(str(probe.width_mm))
        self.vars["probe_kerf_mm"].set(str(probe.kerf_mm))
        self.vars["probe_bandwidth_pct"].set(str(probe.bandwidth_pct))
        self.vars["probe_height_mm"].set(str(probe.height_mm))
        self.vars["probe_focus_mm"].set(str(probe.focus_mm))
        self.vars["probe_radius_mm"].set(str(probe.radius_mm))
        self.vars["probe_sound_speed_m_s"].set(str(probe.sound_speed_m_s))
        self.vars["probe_attenuation_db_cm_mhz"].set(str(probe.attenuation_db_cm_mhz))
        self.vars["probe_fs_multiplier"].set(str(probe.fs_multiplier))
        self.vars["probe_tx_cycles"].set(str(probe.tx_cycles))
        self.vars["probe_tx_freq_sweep_mhz"].set(str(probe.tx_freq_sweep_mhz))
        self.vars["probe_baffle_mode"].set(probe.baffle_mode)
        self.vars["probe_baffle_alpha"].set(str(probe.baffle_alpha))
        self.vars["probe_custom_x_positions_mm"].set(_format_list(probe.custom_x_positions_mm, precision=4))
        self.vars["probe_custom_z_positions_mm"].set(_format_list(probe.custom_z_positions_mm, precision=4))
        self.vars["probe_custom_rx_delay_us"].set(_format_list(probe.custom_rx_delay_us, precision=4))

        tx = scenario.transmit
        self.vars["tx_mode"].set(tx.mode)
        self.vars["tx_focus_x_mm"].set(str(tx.focus_x_mm))
        self.vars["tx_focus_z_mm"].set(str(tx.focus_z_mm))
        self.vars["tx_plane_tilt_deg"].set(str(tx.plane_tilt_deg))
        self.vars["tx_circular_tilt_deg"].set(str(tx.circular_tilt_deg))
        self.vars["tx_circular_width_deg"].set(str(tx.circular_width_deg))
        self.vars["tx_apodization"].set(tx.apodization)
        self.vars["tx_custom_apodization"].set(_format_list(tx.custom_apodization, precision=4))
        self.vars["tx_repetitions"].set(str(tx.repetitions))
        self.vars["tx_prf_hz"].set(str(tx.prf_hz))
        self.vars["tx_t0_us"].set(str(tx.t0_us))
        self.vars["tx_passive_imaging"].set(tx.passive_imaging)

        grid = scenario.grid
        self.vars["grid_mode"].set(grid.mode)
        self.vars["grid_nx"].set(str(grid.nx))
        self.vars["grid_nz"].set(str(grid.nz))
        self.vars["grid_x_min_mm"].set(str(grid.x_min_mm))
        self.vars["grid_x_max_mm"].set(str(grid.x_max_mm))
        self.vars["grid_z_min_mm"].set(str(grid.z_min_mm))
        self.vars["grid_z_max_mm"].set(str(grid.z_max_mm))
        self.vars["grid_polar_width_deg"].set(str(grid.polar_width_deg))

        recon = scenario.reconstruction
        self.vars["recon_interpolation"].set(recon.interpolation)
        self.vars["recon_dynamic_range_db"].set(str(recon.dynamic_range_db))
        self.vars["recon_fnumber_mode"].set(recon.fnumber_mode)
        self.vars["recon_fnumber_value"].set(str(recon.fnumber_value))
        self.vars["recon_rx_angle_deg"].set(str(recon.rx_angle_deg))
        self.vars["recon_use_virtual_source"].set(recon.use_virtual_source)
        self.vars["recon_apply_tgc"].set(recon.apply_tgc)
        self.vars["recon_compute_pressure_field"].set(recon.compute_pressure_field)
        self.vars["recon_quick_pressure_field"].set(recon.quick_pressure_field)

        doppler = scenario.doppler
        self.vars["doppler_enabled"].set(doppler.enabled)
        self.vars["doppler_wall_filter_method"].set(doppler.wall_filter_method)
        self.vars["doppler_wall_filter_order"].set(str(doppler.wall_filter_order))
        self.vars["doppler_spatial_average_x"].set(str(doppler.spatial_average_x))
        self.vars["doppler_spatial_average_z"].set(str(doppler.spatial_average_z))
        self.vars["doppler_lag"].set(str(doppler.lag))
        self.vars["doppler_gate_x_mm"].set(str(doppler.gate_x_mm))
        self.vars["doppler_gate_z_mm"].set(str(doppler.gate_z_mm))
        self.vars["doppler_gate_radius_mm"].set(str(doppler.gate_radius_mm))
        self.vars["doppler_spectral_window"].set(str(doppler.spectral_window))
        self.vars["doppler_spectral_overlap"].set(str(doppler.spectral_overlap))

        advanced = scenario.advanced
        self.vars["advanced_db_threshold_db"].set(str(advanced.dB_threshold_db))
        self.vars["advanced_frequency_step_scale"].set(str(advanced.frequency_step_scale))
        self.vars["advanced_element_splitting"].set(str(advanced.element_splitting))
        self.vars["advanced_full_frequency_directivity"].set(advanced.full_frequency_directivity)
        self._update_scatterer_summary()

    def _scenario_from_controls(self) -> AppScenario:
        scenario = AppScenario()
        scenario.title = self.vars["title"].get().strip() or "PyMUST desktop scenario"

        preset = scenario.scatterer_preset
        preset.preset_name = self.vars["scatterer_preset"].get()
        preset.width_mm = self._float("scatterer_width_mm")
        preset.depth_mm = self._float("scatterer_depth_mm")
        preset.meandist_mm = self._float("scatterer_meandist_mm")
        preset.cyst_radius_mm = self._float("scatterer_cyst_radius_mm")
        preset.cyst_center_x_mm = self._float("scatterer_cyst_center_x_mm")
        preset.cyst_center_z_mm = self._float("scatterer_cyst_center_z_mm")
        preset.tube_radius_mm = self._float("scatterer_tube_radius_mm")
        preset.tube_center_x_mm = self._float("scatterer_tube_center_x_mm")
        preset.tube_center_z_mm = self._float("scatterer_tube_center_z_mm")
        preset.peak_velocity_mm_s = self._float("scatterer_peak_velocity_mm_s")
        preset.point_target_depths_mm = _parse_list(self.vars["scatterer_point_depths_mm"].get())
        preset.seed = self._int("scatterer_seed")
        scenario.scatterers = self.scenario.scatterers

        probe = scenario.probe
        probe.mode = self.vars["probe_mode"].get()
        probe.builtin_name = self.vars["probe_builtin_name"].get()
        probe.nelements = self._int("probe_nelements")
        probe.fc_mhz = self._float("probe_fc_mhz")
        probe.pitch_mm = self._float("probe_pitch_mm")
        probe.width_mm = self._float("probe_width_mm")
        probe.kerf_mm = self._float("probe_kerf_mm")
        probe.bandwidth_pct = self._float("probe_bandwidth_pct")
        probe.height_mm = self._float("probe_height_mm")
        probe.focus_mm = self._float("probe_focus_mm")
        probe.radius_mm = self._float("probe_radius_mm")
        probe.sound_speed_m_s = self._float("probe_sound_speed_m_s")
        probe.attenuation_db_cm_mhz = self._float("probe_attenuation_db_cm_mhz")
        probe.fs_multiplier = self._float("probe_fs_multiplier")
        probe.tx_cycles = self._float("probe_tx_cycles")
        probe.tx_freq_sweep_mhz = self._float("probe_tx_freq_sweep_mhz")
        probe.baffle_mode = self.vars["probe_baffle_mode"].get()
        probe.baffle_alpha = self._float("probe_baffle_alpha")
        probe.custom_x_positions_mm = _parse_list(self.vars["probe_custom_x_positions_mm"].get())
        probe.custom_z_positions_mm = _parse_list(self.vars["probe_custom_z_positions_mm"].get())
        probe.custom_rx_delay_us = _parse_list(self.vars["probe_custom_rx_delay_us"].get())

        tx = scenario.transmit
        tx.mode = self.vars["tx_mode"].get()
        tx.focus_x_mm = self._float("tx_focus_x_mm")
        tx.focus_z_mm = self._float("tx_focus_z_mm")
        tx.plane_tilt_deg = self._float("tx_plane_tilt_deg")
        tx.circular_tilt_deg = self._float("tx_circular_tilt_deg")
        tx.circular_width_deg = self._float("tx_circular_width_deg")
        tx.apodization = self.vars["tx_apodization"].get()
        tx.custom_apodization = _parse_list(self.vars["tx_custom_apodization"].get())
        tx.repetitions = self._int("tx_repetitions")
        tx.prf_hz = self._float("tx_prf_hz")
        tx.t0_us = self._float("tx_t0_us")
        tx.passive_imaging = bool(self.vars["tx_passive_imaging"].get())

        grid = scenario.grid
        grid.mode = self.vars["grid_mode"].get()
        grid.nx = self._int("grid_nx")
        grid.nz = self._int("grid_nz")
        grid.x_min_mm = self._float("grid_x_min_mm")
        grid.x_max_mm = self._float("grid_x_max_mm")
        grid.z_min_mm = self._float("grid_z_min_mm")
        grid.z_max_mm = self._float("grid_z_max_mm")
        grid.polar_width_deg = self._float("grid_polar_width_deg")

        recon = scenario.reconstruction
        recon.interpolation = self.vars["recon_interpolation"].get()
        recon.dynamic_range_db = self._float("recon_dynamic_range_db")
        recon.fnumber_mode = self.vars["recon_fnumber_mode"].get()
        recon.fnumber_value = self._float("recon_fnumber_value")
        recon.rx_angle_deg = self._float("recon_rx_angle_deg")
        recon.use_virtual_source = bool(self.vars["recon_use_virtual_source"].get())
        recon.apply_tgc = bool(self.vars["recon_apply_tgc"].get())
        recon.compute_pressure_field = bool(self.vars["recon_compute_pressure_field"].get())
        recon.quick_pressure_field = bool(self.vars["recon_quick_pressure_field"].get())

        doppler = scenario.doppler
        doppler.enabled = bool(self.vars["doppler_enabled"].get())
        doppler.wall_filter_method = self.vars["doppler_wall_filter_method"].get()
        doppler.wall_filter_order = self._int("doppler_wall_filter_order")
        doppler.spatial_average_x = self._int("doppler_spatial_average_x")
        doppler.spatial_average_z = self._int("doppler_spatial_average_z")
        doppler.lag = self._int("doppler_lag")
        doppler.gate_x_mm = self._float("doppler_gate_x_mm")
        doppler.gate_z_mm = self._float("doppler_gate_z_mm")
        doppler.gate_radius_mm = self._float("doppler_gate_radius_mm")
        doppler.spectral_window = self._int("doppler_spectral_window")
        doppler.spectral_overlap = self._int("doppler_spectral_overlap")

        advanced = scenario.advanced
        advanced.dB_threshold_db = self._float("advanced_db_threshold_db")
        advanced.frequency_step_scale = self._float("advanced_frequency_step_scale")
        advanced.element_splitting = self._int("advanced_element_splitting")
        advanced.full_frequency_directivity = bool(self.vars["advanced_full_frequency_directivity"].get())
        return scenario

    def _float(self, name: str) -> float:
        try:
            return float(self.vars[name].get())
        except Exception as exc:
            raise UltrasimError(f"Invalid numeric value for {name}.") from exc

    def _int(self, name: str) -> int:
        try:
            return int(float(self.vars[name].get()))
        except Exception as exc:
            raise UltrasimError(f"Invalid integer value for {name}.") from exc

    def _update_scatterer_summary(self) -> None:
        count = len(self.scenario.scatterers.xs_mm)
        source = self.scenario.scatterers.source
        self.vars["scatterer_summary"].set(
            f"Current map: {count} scatterers from {source}."
        )

    def _load_probe_defaults(self) -> None:
        try:
            param = pymust.getparam(self.vars["probe_builtin_name"].get() or "L11-5V")
        except Exception as exc:
            messagebox.showerror("Probe defaults", f"Could not load built-in probe defaults.\n\n{exc}")
            return
        self.vars["probe_mode"].set("builtin")
        self.vars["probe_nelements"].set(str(param.Nelements))
        self.vars["probe_fc_mhz"].set(f"{param.fc / 1e6:.5g}")
        self.vars["probe_pitch_mm"].set(f"{param.pitch / MM_TO_M:.5g}")
        width_mm = getattr(param, "width", param.pitch - getattr(param, "kerf", 0.0)) / MM_TO_M
        kerf_mm = getattr(param, "kerf", max(param.pitch - getattr(param, "width", param.pitch), 0.0)) / MM_TO_M
        self.vars["probe_width_mm"].set(f"{width_mm:.5g}")
        self.vars["probe_kerf_mm"].set(f"{kerf_mm:.5g}")
        self.vars["probe_bandwidth_pct"].set(str(getattr(param, "bandwidth", 75.0)))
        self.vars["probe_height_mm"].set(f"{getattr(param, 'height', 5e-3) / MM_TO_M:.5g}")
        self.vars["probe_focus_mm"].set(f"{getattr(param, 'focus', 18e-3) / MM_TO_M:.5g}")
        radius = getattr(param, "radius", np.inf)
        self.vars["probe_radius_mm"].set("0" if not np.isfinite(radius) else f"{radius / MM_TO_M:.5g}")
        self.vars["probe_sound_speed_m_s"].set("1540")
        self.vars["probe_attenuation_db_cm_mhz"].set("0")
        self.vars["probe_fs_multiplier"].set("8")
        self.populate_manual_positions()

    def populate_manual_positions(self) -> None:
        nelements = max(self._int("probe_nelements"), 1)
        pitch_m = self._float("probe_pitch_mm") * MM_TO_M
        positions = (
            np.arange(nelements, dtype=float) - (nelements - 1) / 2.0
        ) * pitch_m
        self.vars["probe_custom_x_positions_mm"].set(
            ", ".join(f"{value / MM_TO_M:.4f}" for value in positions)
        )
        self.vars["probe_custom_z_positions_mm"].set(
            ", ".join("0" for _ in range(nelements))
        )
        self.vars["tx_custom_apodization"].set("")

    def generate_preset_map(self) -> None:
        try:
            self.scenario = self._scenario_from_controls()
            create_scatterer_map(self.scenario)
            self.sync_controls_from_scenario()
            self.vars["status"].set("Generated scatterer preset.")
            self.render_layout_only()
        except Exception as exc:
            self._show_error("Generate scatterers", exc)

    def import_scatterers(self) -> None:
        path = filedialog.askopenfilename(
            title="Import scatterers",
            filetypes=[
                ("Scatterer files", "*.csv *.npz"),
                ("CSV files", "*.csv"),
                ("NumPy archives", "*.npz"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            self.scenario = self._scenario_from_controls()
            load_scatterers_from_file(path, self.scenario)
            self._update_scatterer_summary()
            self.vars["status"].set(f"Imported scatterers from {path}.")
            self.render_layout_only()
        except Exception as exc:
            self._show_error("Import scatterers", exc)

    def save_scenario_file(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save scenario",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
        )
        if not path:
            return
        try:
            self.scenario = self._scenario_from_controls()
            self.scenario.save(path)
            self.vars["status"].set(f"Saved scenario to {path}.")
        except Exception as exc:
            self._show_error("Save scenario", exc)

    def load_scenario_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Load scenario",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.scenario = AppScenario.load(path)
            self.sync_controls_from_scenario()
            self.vars["status"].set(f"Loaded scenario from {path}.")
            self.render_layout_only()
        except Exception as exc:
            self._show_error("Load scenario", exc)

    def open_documentation(self) -> None:
        ensure_help_docs()
        if self.documentation_window is None or not self.documentation_window.winfo_exists():
            self.documentation_window = DocumentationBrowser(self)
        else:
            self.documentation_window.lift()
            self.documentation_window.focus_force()

    def run_simulation_async(self) -> None:
        try:
            scenario = self._scenario_from_controls()
            if scenario.scatterers.source == "preset":
                create_scatterer_map(scenario)
            self.scenario = scenario
        except Exception as exc:
            self._show_error("Validate scenario", exc)
            return

        self.run_button.configure(state=tk.DISABLED)
        self.vars["status"].set("Running PyMUST simulation...")
        thread = threading.Thread(target=self._worker_run, args=(self.scenario,), daemon=True)
        thread.start()

    def _worker_run(self, scenario: AppScenario) -> None:
        try:
            result = run_simulation(scenario)
            self.worker_queue.put(("result", result))
        except Exception as exc:
            message = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.worker_queue.put(("error", message))

    def _poll_worker_queue(self) -> None:
        try:
            kind, payload = self.worker_queue.get_nowait()
        except queue.Empty:
            self.after(150, self._poll_worker_queue)
            return

        self.run_button.configure(state=tk.NORMAL)
        if kind == "result":
            self.current_result = payload
            self.vars["status"].set("Simulation complete.")
            self._update_scatterer_summary()
            self.render_result(payload)
        else:
            self.vars["status"].set("Simulation failed.")
            messagebox.showerror("Simulation failed", str(payload))
        self.after(150, self._poll_worker_queue)

    def render_layout_only(self) -> None:
        self._render_layout(self.scenario)
        self._render_placeholder_panels()

    def render_result(self, result) -> None:
        self._render_layout(result.scenario, result=result)
        self._render_bmode(result)
        self._render_rf_iq(result)
        self._render_pressure(result)
        self._render_doppler(result)
        self._render_spectral(result)

    def _render_placeholder_panels(self) -> None:
        for panel, title in [
            (self.bmode_panel, "Run a simulation to view the B-mode image."),
            (self.rf_panel, "Run a simulation to inspect RF / IQ traces."),
            (self.pressure_panel, "Enable pressure-field output to see the transmit field."),
            (self.doppler_panel, "Increase repetitions and enable Doppler to produce a velocity map."),
            (self.spectral_panel, "Repeated firings are needed for spectral Doppler."),
        ]:
            panel.figure.clear()
            axis = panel.figure.add_subplot(111)
            axis.text(0.5, 0.5, title, ha="center", va="center", wrap=True)
            axis.set_axis_off()
            panel.draw()

    def _render_layout(self, scenario: AppScenario, result=None) -> None:
        self.layout_panel.figure.clear()
        axis = self.layout_panel.figure.add_subplot(111)
        axis.set_title("Probe and scatterer layout")
        xs = np.asarray(scenario.scatterers.xs_mm, dtype=float)
        zs = np.asarray(scenario.scatterers.zs_mm, dtype=float)
        rc = np.asarray(scenario.scatterers.rc, dtype=float)
        if xs.size:
            colors = 20.0 * np.log10(np.maximum(_normalize_rc(rc), 1e-4))
            axis.scatter(xs, zs, c=colors, cmap="viridis", s=6, alpha=0.85, label="Scatterers")
        if result is not None:
            axis.scatter(
                result.probe_x_m / MM_TO_M,
                result.probe_z_m / MM_TO_M,
                c="#d00000",
                s=30,
                marker="s",
                label="Elements",
            )
        else:
            try:
                preview = self._scenario_from_controls()
                if preview.probe.mode == "custom":
                    probe_x = np.asarray(_parse_list(self.vars["probe_custom_x_positions_mm"].get()), dtype=float)
                    probe_z = np.asarray(_parse_list(self.vars["probe_custom_z_positions_mm"].get()), dtype=float)
                    if probe_x.size:
                        if probe_z.size != probe_x.size:
                            probe_z = np.zeros_like(probe_x)
                        axis.scatter(probe_x, probe_z, c="#d00000", s=24, marker="s", label="Elements")
                else:
                    param = pymust.getparam(self.vars["probe_builtin_name"].get())
                    param.Nelements = max(self._int("probe_nelements"), 1)
                    probe_x, probe_z, _, _ = param.getElementPositions()
                    axis.scatter(
                        probe_x.flatten() / MM_TO_M,
                        probe_z.flatten() / MM_TO_M,
                        c="#d00000",
                        s=20,
                        marker="s",
                        label="Elements",
                    )
            except Exception:
                pass
        axis.axhline(0.0, color="#888888", linewidth=0.8)
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("z (mm)")
        axis.invert_yaxis()
        axis.grid(True, alpha=0.2)
        if scenario.doppler.enabled:
            gate = plt_circle(
                scenario.doppler.gate_x_mm,
                scenario.doppler.gate_z_mm,
                scenario.doppler.gate_radius_mm,
            )
            axis.add_patch(gate)
        if axis.has_data():
            axis.legend(loc="upper right")
        self.layout_panel.draw()

    def _render_bmode(self, result) -> None:
        self.bmode_panel.figure.clear()
        axis = self.bmode_panel.figure.add_subplot(111)
        extent = _extent_mm(result.x_grid_m, result.z_grid_m)
        axis.imshow(result.bmode, cmap="gray", extent=extent, aspect="auto")
        axis.set_title("B-mode")
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("z (mm)")
        axis.invert_yaxis()
        self.bmode_panel.draw()

    def _render_rf_iq(self, result) -> None:
        self.rf_panel.figure.clear()
        rf_axis = self.rf_panel.figure.add_subplot(221)
        iq_axis = self.rf_panel.figure.add_subplot(222)
        pulse_axis = self.rf_panel.figure.add_subplot(223)
        line_axis = self.rf_panel.figure.add_subplot(224)

        rf_channel = result.rf[:, 0] if result.rf.ndim == 2 else result.rf
        iq_channel = result.iq[:, 0] if result.iq.ndim == 2 else result.iq
        rf_axis.plot(np.real(rf_channel), color="#003049")
        rf_axis.set_title("Representative RF channel")
        rf_axis.set_xlabel("Sample")
        rf_axis.set_ylabel("Amplitude")

        iq_axis.plot(np.real(iq_channel), label="I", color="#005f73")
        iq_axis.plot(np.imag(iq_channel), label="Q", color="#bb3e03")
        iq_axis.set_title("Representative IQ channel")
        iq_axis.set_xlabel("Sample")
        iq_axis.legend()

        if result.pulse_waveform is not None and result.pulse_time_s is not None:
            pulse_axis.plot(result.pulse_time_s * 1e6, np.real(result.pulse_waveform), color="#9b2226")
            pulse_axis.set_title("Pulse model")
            pulse_axis.set_xlabel("Time (us)")
        else:
            pulse_axis.text(0.5, 0.5, "Pulse preview unavailable", ha="center", va="center")
            pulse_axis.set_axis_off()

        center_column = result.beamformed_iq[:, result.beamformed_iq.shape[1] // 2]
        line_axis.plot(np.abs(center_column), color="#6a4c93")
        line_axis.set_title("Beamformed envelope at center line")
        line_axis.set_xlabel("Depth sample")
        line_axis.set_ylabel("|IQ|")
        self.rf_panel.draw()

    def _render_pressure(self, result) -> None:
        self.pressure_panel.figure.clear()
        axis = self.pressure_panel.figure.add_subplot(111)
        if result.pressure_field is None:
            axis.text(0.5, 0.5, "Pressure field disabled.", ha="center", va="center")
            axis.set_axis_off()
        else:
            field_db = 20.0 * np.log10(
                np.maximum(result.pressure_field / np.max(result.pressure_field), 1e-5)
            )
            axis.imshow(field_db, cmap="inferno", extent=_extent_mm(result.x_grid_m, result.z_grid_m), aspect="auto")
            axis.set_title("Pressure field (dB)")
            axis.set_xlabel("x (mm)")
            axis.set_ylabel("z (mm)")
            axis.invert_yaxis()
        self.pressure_panel.draw()

    def _render_doppler(self, result) -> None:
        self.doppler_panel.figure.clear()
        axis = self.doppler_panel.figure.add_subplot(111)
        if result.doppler_velocity is None:
            axis.text(0.5, 0.5, "No Doppler output. Increase repetitions and enable Doppler.", ha="center", va="center")
            axis.set_axis_off()
        else:
            vmax = np.max(np.abs(result.doppler_velocity)) or 1.0
            axis.imshow(
                result.doppler_velocity,
                cmap="coolwarm",
                extent=_extent_mm(result.x_grid_m, result.z_grid_m),
                aspect="auto",
                vmin=-vmax,
                vmax=vmax,
            )
            axis.set_title("Color Doppler velocity (m/s)")
            axis.set_xlabel("x (mm)")
            axis.set_ylabel("z (mm)")
            axis.invert_yaxis()
        self.doppler_panel.draw()

    def _render_spectral(self, result) -> None:
        self.spectral_panel.figure.clear()
        top = self.spectral_panel.figure.add_subplot(211)
        bottom = self.spectral_panel.figure.add_subplot(212)
        if result.spectral_velocity_axis is None or result.spectral_power is None:
            top.text(0.5, 0.5, "No spectral Doppler output available.", ha="center", va="center")
            top.set_axis_off()
            if result.gate_signal is not None:
                bottom.plot(np.real(result.gate_signal), label="I", color="#005f73")
                bottom.plot(np.imag(result.gate_signal), label="Q", color="#bb3e03")
                bottom.legend()
                bottom.set_title("Gate slow-time signal")
            else:
                bottom.set_axis_off()
        else:
            top.plot(result.spectral_velocity_axis, result.spectral_power, color="#2a9d8f")
            top.set_title("Spectral Doppler power")
            top.set_xlabel("Velocity (m/s)")
            top.set_ylabel("Magnitude")
            if (
                result.spectrogram_velocity_axis is not None
                and result.spectrogram_power is not None
                and result.spectrogram_time_axis is not None
            ):
                bottom.imshow(
                    np.abs(result.spectrogram_power),
                    extent=[
                        float(result.spectrogram_time_axis.min()),
                        float(result.spectrogram_time_axis.max()),
                        float(result.spectrogram_velocity_axis.max()),
                        float(result.spectrogram_velocity_axis.min()),
                    ],
                    cmap="magma",
                    aspect="auto",
                )
                bottom.set_title("Velocity spectrogram")
                bottom.set_xlabel("Slow time (s)")
                bottom.set_ylabel("Velocity (m/s)")
            elif result.gate_signal is not None:
                bottom.plot(np.real(result.gate_signal), label="I", color="#005f73")
                bottom.plot(np.imag(result.gate_signal), label="Q", color="#bb3e03")
                bottom.legend()
                bottom.set_title("Gate slow-time signal")
        self.spectral_panel.draw()

    def _show_error(self, title: str, exc: Exception) -> None:
        messagebox.showerror(title, str(exc))
        self.vars["status"].set(f"{title} failed.")


def _normalize_rc(rc: np.ndarray) -> np.ndarray:
    if rc.size == 0:
        return rc
    positive = np.maximum(np.abs(rc), 1e-6)
    return positive / np.max(positive)


def _extent_mm(x_grid_m: np.ndarray, z_grid_m: np.ndarray) -> list[float]:
    return [
        float(np.min(x_grid_m) / MM_TO_M),
        float(np.max(x_grid_m) / MM_TO_M),
        float(np.max(z_grid_m) / MM_TO_M),
        float(np.min(z_grid_m) / MM_TO_M),
    ]


def plt_circle(x_mm: float, z_mm: float, radius_mm: float):
    from matplotlib.patches import Circle

    return Circle((x_mm, z_mm), radius_mm, fill=False, edgecolor="#e63946", linewidth=1.2)


def main() -> None:
    app = UltrasimApp()
    app.mainloop()
