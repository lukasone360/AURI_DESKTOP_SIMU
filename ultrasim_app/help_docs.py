from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ultrasim_app.models import BUILTIN_PROBES


DOCS_ROOT = Path(__file__).with_name("docs")


@dataclass(frozen=True)
class HelpEntry:
    key: str
    title: str
    slug: str
    kind: str
    summary: str
    meaning: str
    impacts: tuple[str, ...] = ()
    options: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def render(self, section_title: str) -> str:
        meaning_heading = "What it does" if self.kind == "button" else "What it means"
        impact_heading = "What changes when you use it" if self.kind == "button" else "How it affects the result"
        lines = [
            f"Title: {self.title}",
            f"Section: {section_title}",
            f"Control type: {self.kind}",
            "",
            f"Summary: {self.summary}",
            "",
            meaning_heading,
            self.meaning.strip(),
            "",
        ]
        if self.options:
            lines.append("Options in this app")
            lines.extend(f"- {option}" for option in self.options)
            lines.append("")
        if self.impacts:
            lines.append(impact_heading)
            lines.extend(f"- {impact}" for impact in self.impacts)
            lines.append("")
        if self.notes:
            lines.append("Practical notes")
            lines.extend(f"- {note}" for note in self.notes)
            lines.append("")
        return "\n".join(lines).strip() + "\n"


@dataclass(frozen=True)
class HelpSection:
    section_id: str
    title: str
    summary: str
    entries: tuple[HelpEntry, ...]


def _entry(
    *,
    key: str,
    title: str,
    slug: str,
    kind: str,
    summary: str,
    meaning: str,
    impacts: list[str] | tuple[str, ...] | None = None,
    options: list[str] | tuple[str, ...] | None = None,
    notes: list[str] | tuple[str, ...] | None = None,
) -> HelpEntry:
    return HelpEntry(
        key=key,
        title=title,
        slug=slug,
        kind=kind,
        summary=summary,
        meaning=meaning,
        impacts=tuple(impacts or ()),
        options=tuple(options or ()),
        notes=tuple(notes or ()),
    )


def _section(
    section_id: str,
    title: str,
    summary: str,
    entries: list[HelpEntry] | tuple[HelpEntry, ...],
) -> HelpSection:
    return HelpSection(
        section_id=section_id,
        title=title,
        summary=summary,
        entries=tuple(entries),
    )


HELP_SECTIONS: tuple[HelpSection, ...] = (
    _section(
        "actions",
        "Actions",
        "Top-level buttons that load data, save work, open the documentation, or run the simulation pipeline.",
        [
            _entry(
                key="action_run_simulation",
                title="Run Simulation",
                slug="run_simulation",
                kind="button",
                summary="Runs the current scenario through the PyMUST backend and refreshes the result views.",
                meaning=(
                    "The app validates the controls, regenerates a preset scatterer map when needed, and then runs the "
                    "main processing chain: `simus`, optional `tgc`, `rf2iq`, `dasmtx`, `bmode`, optional `pfield`, "
                    "and optional Doppler / spectral processing."
                ),
                impacts=[
                    "A successful run updates the Layout, B-mode, RF / IQ, Pressure, and Doppler tabs from the current settings.",
                    "A failed run keeps the previous result and shows the validation or PyMUST error message.",
                ],
                notes=[
                    "Use this after changing any probe, transmit, reconstruction, Doppler, or advanced option.",
                    "Large grids, many repetitions, full-frequency directivity, and dense scatterer maps can make runs noticeably slower.",
                ],
            ),
            _entry(
                key="action_generate_preset",
                title="Generate Preset",
                slug="generate_preset",
                kind="button",
                summary="Builds a fresh scatterer map from the current preset controls.",
                meaning=(
                    "This uses the current Scatterers section values to regenerate a synthetic phantom, such as point targets, "
                    "a speckle box, a cyst phantom, a flow tube, or the moving-pair Doppler demo."
                ),
                impacts=[
                    "The scatterer map changes immediately, so the layout preview and the next simulation run use the new phantom.",
                    "If you previously imported a CSV or NPZ file, generating a preset replaces that imported map in memory.",
                ],
                notes=[
                    "Use the same seed to reproduce the same random preset again.",
                    "Generate Preset does not run beamforming by itself; use Run Simulation afterwards to see image results.",
                ],
            ),
            _entry(
                key="action_load_scenario",
                title="Load Scenario",
                slug="load_scenario",
                kind="button",
                summary="Loads a saved JSON scenario back into the GUI controls.",
                meaning=(
                    "A scenario file stores the app settings, including scatterer preset parameters, imported scatterer arrays, "
                    "probe settings, transmit settings, grid settings, reconstruction settings, Doppler settings, and advanced options."
                ),
                impacts=[
                    "The current controls are replaced by the contents of the selected JSON file.",
                    "The layout preview is refreshed so you can inspect the loaded probe and scatterers before running the simulation again.",
                ],
                notes=[
                    "Loading a scenario does not automatically rerun PyMUST; use Run Simulation to regenerate outputs.",
                    "Use this to compare design variants or return to a known setup later.",
                ],
            ),
            _entry(
                key="action_save_scenario",
                title="Save Scenario",
                slug="save_scenario",
                kind="button",
                summary="Exports the current control state to a reusable JSON scenario file.",
                meaning=(
                    "The saved file is a snapshot of the GUI configuration, not just a screenshot. It can be reloaded later to "
                    "reproduce the same settings or share them with someone else using the same app."
                ),
                impacts=[
                    "Saving preserves the current settings even if you later change presets, probe geometry, or beamforming parameters.",
                    "Saved scenarios help make before-and-after comparisons more disciplined when you are testing value in a design idea.",
                ],
                notes=[
                    "Use clear file names so you can tell probe and beamforming experiments apart later.",
                    "Saving a scenario does not save rendered images separately; it saves the configuration that can regenerate them.",
                ],
            ),
            _entry(
                key="action_open_documentation",
                title="Documentation",
                slug="documentation",
                kind="button",
                summary="Opens the built-in documentation browser for the app controls.",
                meaning=(
                    "The browser reads plain `.txt` files from the app's `ultrasim_app/docs` folder. Every documented control in the "
                    "GUI has its own text file, grouped by section."
                ),
                impacts=[
                    "You can browse explanations without leaving the simulator or opening code.",
                    "The same text files can also be read directly from disk if you want to review them outside the app.",
                ],
                notes=[
                    "The section entries in the browser match the GUI sections and control labels as closely as possible.",
                    "If documentation files are missing, the app recreates them automatically from the built-in help catalog.",
                ],
            ),
        ],
    ),
    _section(
        "scenario",
        "Scenario",
        "Basic scenario identity and unit conventions for the simulation workspace.",
        [
            _entry(
                key="title",
                title="Title",
                slug="title",
                kind="setting",
                summary="A human-readable name for the current scenario.",
                meaning=(
                    "This label is stored with the scenario and is meant to help you identify the purpose of a setup, "
                    "such as a specific probe layout, transmit law, or reconstruction study."
                ),
                impacts=[
                    "Changing the title does not alter the physics or the output images.",
                    "A clear title makes saved scenarios easier to compare, revisit, and present later.",
                ],
                notes=[
                    "Use titles that describe the experiment goal, for example the probe concept, beam type, or comparison being tested.",
                ],
            ),
            _entry(
                key="scenario_units_reference",
                title="Units Reference",
                slug="units_reference",
                kind="setting",
                summary="A reminder of the units used throughout the GUI.",
                meaning=(
                    "The controls accept millimeters, megahertz, microseconds, and meters per second where indicated. "
                    "The backend converts these values to SI units before passing them to PyMUST."
                ),
                impacts=[
                    "Using the wrong unit scale can dramatically change focusing depth, pitch, PRF interpretation, or Doppler velocity.",
                    "Remember that imported scatterer files also use millimeters for position and millimeters per second for optional velocities in this app.",
                ],
                notes=[
                    "When values look physically unreasonable, the first thing to check is whether the intended units match the control label.",
                ],
            ),
        ],
    ),
    _section(
        "scatterers",
        "Scatterers",
        "Controls that define the scattering phantom or load an external scatterer map.",
        [
            _entry(
                key="scatterer_preset",
                title="Preset",
                slug="preset",
                kind="setting",
                summary="Chooses which built-in phantom generator to use when you click Generate Preset.",
                meaning=(
                    "A preset is a recipe for arranging reflectors in space. It decides how the app creates the `x`, `z`, and "
                    "`rc` arrays, and for flow-like presets it can also define motion through `vz`."
                ),
                options=[
                    "`point_targets`: a few bright point reflectors at user-defined depths.",
                    "`speckle_box`: a random speckle region with no special structures.",
                    "`cyst_phantom`: a speckle background with a low-reflectivity circular cyst.",
                    "`flow_tube`: a bright tubular region with a parabolic axial velocity profile for Doppler experiments.",
                    "`moving_pair`: a very small moving-target phantom meant for quick Doppler and spectral testing.",
                ],
                impacts=[
                    "Different presets test different questions: point targets are good for resolution checks, while flow presets are better for Doppler behavior.",
                    "Only some of the numeric controls below matter for a given preset, so it is normal if certain values have no visible effect outside their relevant preset.",
                ],
                notes=[
                    "Use imported CSV or NPZ files when the built-in presets are too simple for the anatomy or motion pattern you want to study.",
                ],
            ),
            _entry(
                key="scatterer_import",
                title="Import CSV / NPZ",
                slug="import_csv_npz",
                kind="button",
                summary="Loads an external scatterer map from a CSV or NumPy archive.",
                meaning=(
                    "The app expects required position and reflectivity data named `x`, `z`, and `rc`. Optional arrays are `y`, `vx`, `vy`, and `vz`. "
                    "In this GUI, positions are interpreted in millimeters and optional velocities in millimeters per second."
                ),
                impacts=[
                    "Importing replaces the current preset-generated scatterer map with the file contents.",
                    "Imported velocity arrays are what make custom Doppler or spectral Doppler phantoms possible without changing code.",
                ],
                notes=[
                    "CSV files must expose headers `x`, `z`, and `rc`, with optional `y`, `vx`, `vy`, and `vz`.",
                    "NPZ files should store the same names as arrays.",
                    "After importing, use Run Simulation to propagate the new phantom through the backend.",
                ],
            ),
            _entry(
                key="scatterer_width_mm",
                title="Width (mm)",
                slug="width_mm",
                kind="setting",
                summary="Sets the lateral width of the generated preset phantom.",
                meaning=(
                    "For random presets such as speckle, cyst, and flow-tube phantoms, this defines how wide the region of generated scatterers is."
                ),
                impacts=[
                    "A wider region can better fill broad fields of view and reveal edge behavior, but it usually creates more scatterers and increases computation time.",
                    "A narrower region concentrates reflectors near the center and can make lateral falloff harder to judge.",
                ],
                notes=[
                    "This control affects generated presets, not imported scatterer files.",
                ],
            ),
            _entry(
                key="scatterer_depth_mm",
                title="Depth (mm)",
                slug="depth_mm",
                kind="setting",
                summary="Sets the axial extent of the generated preset phantom.",
                meaning=(
                    "This defines how deep the randomly generated preset region extends beneath the probe for presets that fill an area with scatterers."
                ),
                impacts=[
                    "Greater depth increases the simulated propagation path and can expose attenuation, focusing, and pressure-field behavior deeper in the image.",
                    "Shallower phantoms run faster and keep the reflector cloud close to the aperture.",
                ],
                notes=[
                    "Make sure the image grid's z-range is large enough to actually include the generated region.",
                ],
            ),
            _entry(
                key="scatterer_meandist_mm",
                title="Mean dist (mm)",
                slug="mean_distance_mm",
                kind="setting",
                summary="Controls the average spacing between generated scatterers in random presets.",
                meaning=(
                    "This value is passed to the scatterer generator and acts like a density control for the random reflector cloud."
                ),
                impacts=[
                    "Smaller mean distance creates a denser scatterer distribution, which usually produces richer speckle but increases runtime and memory usage.",
                    "Larger mean distance creates fewer scatterers, which is faster but can make the phantom look unrealistically sparse.",
                ],
                notes=[
                    "This is one of the most important controls for balancing realism against simulation speed in preset-generated phantoms.",
                ],
            ),
            _entry(
                key="scatterer_seed",
                title="Seed",
                slug="seed",
                kind="setting",
                summary="Sets the random seed used when generating a preset phantom.",
                meaning=(
                    "The seed determines the exact random arrangement of generated scatterers while keeping the overall preset rules the same."
                ),
                impacts=[
                    "Using the same seed reproduces the same phantom, which is useful when you want to compare probe or reconstruction changes fairly.",
                    "Changing the seed changes the speckle realization, which can make images look different even when the system settings stay the same.",
                ],
                notes=[
                    "Keep the seed fixed when you are trying to isolate the effect of a hardware or beamforming change.",
                ],
            ),
            _entry(
                key="scatterer_cyst_radius_mm",
                title="Cyst radius",
                slug="cyst_radius_mm",
                kind="setting",
                summary="Sets the size of the low-reflectivity cyst in the cyst phantom preset.",
                meaning=(
                    "Inside the cyst region the preset greatly reduces reflector amplitude, creating an anechoic or hypoechoic target against a speckle background."
                ),
                impacts=[
                    "A larger cyst is easier to see and better for testing contrast performance.",
                    "A smaller cyst is more demanding and can reveal whether changes improve contrast detectability or simply sharpen edges elsewhere.",
                ],
                notes=[
                    "This control matters only when the preset is `cyst_phantom`.",
                ],
            ),
            _entry(
                key="scatterer_cyst_center_x_mm",
                title="Cyst center x",
                slug="cyst_center_x_mm",
                kind="setting",
                summary="Sets the lateral location of the cyst center in the cyst phantom preset.",
                meaning=(
                    "This moves the cyst left or right relative to the probe centerline."
                ),
                impacts=[
                    "Moving the cyst off-axis is useful for checking how image quality changes away from the center beam.",
                    "Centering the cyst makes it easier to compare axial and lateral contrast under nominal focusing conditions.",
                ],
                notes=[
                    "This control matters only when the preset is `cyst_phantom`.",
                ],
            ),
            _entry(
                key="scatterer_cyst_center_z_mm",
                title="Cyst center z",
                slug="cyst_center_z_mm",
                kind="setting",
                summary="Sets the depth of the cyst center in the cyst phantom preset.",
                meaning=(
                    "This moves the cyst deeper or shallower beneath the probe."
                ),
                impacts=[
                    "Placing the cyst near the transmit focus often gives a best-case view of contrast.",
                    "Moving it deeper can reveal degradation from attenuation, aperture growth limits, and reconstruction choices.",
                ],
                notes=[
                    "This control matters only when the preset is `cyst_phantom`.",
                ],
            ),
            _entry(
                key="scatterer_tube_radius_mm",
                title="Tube radius",
                slug="tube_radius_mm",
                kind="setting",
                summary="Sets the radius of the moving flow tube in the flow-tube preset.",
                meaning=(
                    "The flow-tube preset marks a circular region as the vessel and applies a parabolic velocity profile inside it."
                ),
                impacts=[
                    "A larger tube fills more pixels, making Doppler easier to inspect visually.",
                    "A smaller tube gives a more demanding target and makes gate placement more important for spectral Doppler.",
                ],
                notes=[
                    "This control matters only when the preset is `flow_tube`.",
                ],
            ),
            _entry(
                key="scatterer_tube_center_x_mm",
                title="Tube center x",
                slug="tube_center_x_mm",
                kind="setting",
                summary="Sets the lateral location of the flow tube center in the flow-tube preset.",
                meaning=(
                    "This shifts the vessel left or right relative to the aperture center."
                ),
                impacts=[
                    "Off-axis tube placement helps test how color flow and spectral sampling behave away from the nominal beam center.",
                    "Centered placement is easier to analyze and is usually a better starting point when adjusting PRF or wall filters.",
                ],
                notes=[
                    "This control matters only when the preset is `flow_tube`.",
                ],
            ),
            _entry(
                key="scatterer_tube_center_z_mm",
                title="Tube center z",
                slug="tube_center_z_mm",
                kind="setting",
                summary="Sets the depth of the flow tube center in the flow-tube preset.",
                meaning=(
                    "This determines how deep the moving vessel lies in the phantom."
                ),
                impacts=[
                    "Tube depth changes how well the vessel aligns with the chosen focus and how much attenuation the signal experiences.",
                    "It also affects where you should place the spectral Doppler gate later.",
                ],
                notes=[
                    "This control matters only when the preset is `flow_tube`.",
                ],
            ),
            _entry(
                key="scatterer_peak_velocity_mm_s",
                title="Peak vel (mm/s)",
                slug="peak_velocity_mm_s",
                kind="setting",
                summary="Sets the peak axial flow speed used inside the flow-tube preset.",
                meaning=(
                    "The preset uses this as the centerline velocity of a parabolic axial profile, stored as `vz` for the moving scatterers."
                ),
                impacts=[
                    "Higher peak velocity produces larger Doppler phase shifts and makes aliasing more likely when PRF is too low.",
                    "Lower peak velocity is easier to sample without aliasing but may make the Doppler map and spectrum less pronounced.",
                ],
                notes=[
                    "This control matters only when the preset is `flow_tube`.",
                    "If fast flow aliases, try increasing PRF or reducing lag before changing the phantom itself.",
                ],
            ),
            _entry(
                key="scatterer_point_depths_mm",
                title="Point depths",
                slug="point_depths_mm",
                kind="setting",
                summary="Defines the depths of the reflectors in the point-target preset.",
                meaning=(
                    "Enter a comma-separated list of depths in millimeters. The preset creates one bright target at each listed depth on the centerline."
                ),
                impacts=[
                    "Point targets are useful for checking axial resolution, lateral spread, and focusing behavior at specific depths.",
                    "A wider spread of depths helps show how image quality changes from shallow to deep regions.",
                ],
                notes=[
                    "This control matters only when the preset is `point_targets`.",
                    "Keep the values inside the image grid so the targets are visible in the final B-mode image.",
                ],
            ),
        ],
    ),
    _section(
        "probe",
        "Probe",
        "Controls that define the transducer geometry and core acoustic properties.",
        [
            _entry(
                key="probe_mode",
                title="Mode",
                slug="mode",
                kind="setting",
                summary="Chooses whether the probe comes from a built-in PyMUST definition or a custom layout.",
                meaning=(
                    "Built-in mode starts from a named PyMUST probe model. Custom mode uses manual element positions with the editable probe properties shown in the form."
                ),
                options=[
                    "`builtin`: start from a known PyMUST probe via `getparam(...)`.",
                    "`custom`: use the editable geometry values and optional manual element coordinates.",
                ],
                impacts=[
                    "Built-in mode is the safest way to start because the geometry and defaults come from an existing probe definition.",
                    "Custom mode is the right choice when you want to test new element layouts or concept probes before hardware exists.",
                ],
                notes=[
                    "For highly unusual geometries, treat the results as exploratory because PyMUST is strongest for uniform linear and convex arrays.",
                ],
            ),
            _entry(
                key="probe_builtin_name",
                title="Built-in probe",
                slug="builtin_probe",
                kind="setting",
                summary="Selects which named PyMUST probe model to load in built-in mode.",
                meaning=(
                    "The app passes this name to `pymust.getparam(...)` and then exposes the returned defaults in the GUI. "
                    f"Current built-ins in this app include: {', '.join(BUILTIN_PROBES)}."
                ),
                impacts=[
                    "Changing the built-in probe can alter element count, pitch, center frequency, curvature, and other defaults all at once.",
                    "This is often the fastest way to compare how an existing linear, phased, or convex probe behaves on the same phantom.",
                ],
                notes=[
                    "After choosing a built-in model, use Load Built-in Defaults to refresh the editable fields from that probe definition.",
                ],
            ),
            _entry(
                key="probe_load_defaults",
                title="Load Built-in Defaults",
                slug="load_builtin_defaults",
                kind="button",
                summary="Copies the selected built-in PyMUST probe parameters into the editable controls.",
                meaning=(
                    "This button reads the currently selected built-in probe and updates fields such as element count, center frequency, pitch, width, kerf, bandwidth, and other basic properties."
                ),
                impacts=[
                    "It gives you a clean starting point from a known probe definition before you begin tuning values.",
                    "It can overwrite manual edits in the probe controls, so use it intentionally once you have selected the probe you want.",
                ],
                notes=[
                    "The button also repopulates a matching manual linear layout preview based on the current element count and pitch.",
                ],
            ),
            _entry(
                key="probe_nelements",
                title="Elements",
                slug="elements",
                kind="setting",
                summary="Sets the number of piezoelectric elements in the probe model.",
                meaning=(
                    "This controls how many transmit / receive channels the simulated array has. In custom mode it also affects how many positions and apodization values are expected."
                ),
                impacts=[
                    "More elements can support a larger aperture and finer beam control, but increase data size and compute time.",
                    "Fewer elements simplify the system and may widen the beam or reduce focusing flexibility.",
                ],
                notes=[
                    "If you use custom positions or custom apodization, make sure their list lengths match the number of elements.",
                    "In built-in mode, keeping the vendor-like element count is usually the most physically consistent starting point.",
                ],
            ),
            _entry(
                key="probe_fc_mhz",
                title="fc (MHz)",
                slug="center_frequency_mhz",
                kind="setting",
                summary="Sets the probe center frequency.",
                meaning=(
                    "This is the main transmit / receive frequency scale used by PyMUST in pulse generation, demodulation, directivity, Doppler scaling, and beamforming assumptions."
                ),
                impacts=[
                    "Higher frequency can improve detail and axial resolution but usually reduces penetration and increases sensitivity to attenuation.",
                    "Lower frequency usually penetrates deeper more easily but with coarser spatial detail.",
                ],
                notes=[
                    "Changing center frequency without revisiting pitch, bandwidth, PRF, and the imaging depth can produce combinations that are mathematically valid but not very realistic.",
                ],
            ),
            _entry(
                key="probe_pitch_mm",
                title="Pitch (mm)",
                slug="pitch_mm",
                kind="setting",
                summary="Sets the center-to-center spacing between neighboring elements.",
                meaning=(
                    "Pitch determines the aperture footprint and heavily influences grating-lobe risk, aperture size, and element placement."
                ),
                impacts=[
                    "Larger pitch spreads the aperture more quickly but can increase grating-lobe risk, especially at higher frequencies or steering angles.",
                    "Smaller pitch usually gives safer sampling of the aperture but packs the array more tightly.",
                ],
                notes=[
                    "For a manually generated linear layout, pitch is what the Populate Manual Linear Layout button uses to place elements.",
                ],
            ),
            _entry(
                key="probe_width_mm",
                title="Width (mm)",
                slug="element_width_mm",
                kind="setting",
                summary="Sets the active width of each element.",
                meaning=(
                    "Element width affects directivity, near-field behavior, and the automatically estimated receive f-number when that mode is enabled."
                ),
                impacts=[
                    "Wider elements typically narrow the element directivity and can change how auto f-number behaves.",
                    "Narrower elements usually broaden directivity but may lower per-element acoustic power in a real system.",
                ],
                notes=[
                    "If you are using a pitch-and-kerf style design, width is usually close to `pitch - kerf`.",
                ],
            ),
            _entry(
                key="probe_kerf_mm",
                title="Kerf (mm)",
                slug="kerf_mm",
                kind="setting",
                summary="Sets the gap between neighboring elements.",
                meaning=(
                    "Kerf is the inactive spacing between elements. PyMUST can use width or kerf in directivity-related calculations."
                ),
                impacts=[
                    "Increasing kerf reduces active fill factor and usually makes the aperture more sparsely filled.",
                    "Reducing kerf increases active width for a given pitch and can change directivity and auto f-number estimation.",
                ],
                notes=[
                    "Width and kerf should stay physically consistent with pitch when you are describing a real probe concept.",
                ],
            ),
            _entry(
                key="probe_bandwidth_pct",
                title="Bandwidth (%)",
                slug="bandwidth_percent",
                kind="setting",
                summary="Sets the pulse-echo fractional bandwidth used by the probe model.",
                meaning=(
                    "Bandwidth influences the simulated pulse spectrum and also feeds into directivity-based auto f-number estimation."
                ),
                impacts=[
                    "Higher bandwidth generally corresponds to a shorter pulse and better axial resolution, but with broader frequency content.",
                    "Lower bandwidth tends to produce a narrowerband, longer-ringing response with less axial detail.",
                ],
                notes=[
                    "If you are exploring chirps, bandwidth still matters because it contributes to the probe response around the center frequency.",
                ],
            ),
            _entry(
                key="probe_height_mm",
                title="Height (mm)",
                slug="height_mm",
                kind="setting",
                summary="Sets the element height in the elevational direction.",
                meaning=(
                    "This is part of the 3-D transducer description used by PyMUST's field model, even when the main image is displayed as a 2-D slice."
                ),
                impacts=[
                    "Changing height affects the elevational directivity assumptions and can alter pressure-field behavior.",
                    "Its effect is usually less obvious than pitch or frequency in the 2-D viewer, but it still matters to the underlying model.",
                ],
                notes=[
                    "For purely conceptual 2-D experiments, keep height realistic but do not expect it to dominate the visible B-mode result.",
                ],
            ),
            _entry(
                key="probe_focus_mm",
                title="Elev. focus (mm)",
                slug="elevation_focus_mm",
                kind="setting",
                summary="Sets the elevational focus distance of the element model.",
                meaning=(
                    "This corresponds to the probe's focus in the out-of-plane direction, which PyMUST uses when elevation is modeled."
                ),
                impacts=[
                    "Changing this can alter pressure-field and receive behavior indirectly through the element model.",
                    "In the 2-D image display the effect is more subtle than changing the lateral focusing law, but it is still part of the simulated probe physics.",
                ],
                notes=[
                    "Keep this close to a plausible value for the probe concept unless you are deliberately studying elevational sensitivity.",
                ],
            ),
            _entry(
                key="probe_radius_mm",
                title="Radius (mm)",
                slug="radius_mm",
                kind="setting",
                summary="Sets probe curvature. A value of zero or below means a linear array in this app.",
                meaning=(
                    "For built-in or simple custom concepts, radius tells PyMUST whether to treat the probe like a linear array or a convex one."
                ),
                impacts=[
                    "A positive radius creates a curved array interpretation and affects delay laws, image grids, and pressure-field geometry.",
                    "A zero value keeps the probe rectilinear, which is the expected choice for standard linear or phased-array concepts in this app.",
                ],
                notes=[
                    "If you are using explicit custom element coordinates, leave radius at zero unless you intentionally want PyMUST's convex-array behavior on top of your layout assumptions.",
                ],
            ),
            _entry(
                key="probe_sound_speed_m_s",
                title="Sound speed",
                slug="sound_speed_m_s",
                kind="setting",
                summary="Sets the assumed propagation speed in the medium.",
                meaning=(
                    "This value is used in transmit delays, beamforming delays, Doppler velocity scaling, and field simulation."
                ),
                impacts=[
                    "If sound speed is too high or too low relative to the phantom assumption, focusing and range mapping can be biased.",
                    "Changing sound speed also changes the inferred wavelength, which influences several advanced model behaviors.",
                ],
                notes=[
                    "1540 m/s is the conventional soft-tissue default and a good baseline unless you have a reason to test mismatch effects.",
                ],
            ),
            _entry(
                key="probe_attenuation_db_cm_mhz",
                title="Attenuation",
                slug="attenuation_db_cm_mhz",
                kind="setting",
                summary="Sets the medium attenuation coefficient in dB/cm/MHz.",
                meaning=(
                    "PyMUST applies a linear frequency-dependent attenuation model during field and RF simulation."
                ),
                impacts=[
                    "Higher attenuation reduces deep echoes more strongly and can make high-frequency designs look less penetrative.",
                    "Lower attenuation produces cleaner deep returns and is closer to an idealized lossless medium.",
                ],
                notes=[
                    "A typical soft-tissue order of magnitude is around 0.5 dB/cm/MHz.",
                ],
            ),
            _entry(
                key="probe_fs_multiplier",
                title="Fs multiplier",
                slug="fs_multiplier",
                kind="setting",
                summary="Sets the sampling frequency as a multiple of the center frequency.",
                meaning=(
                    "The backend sets `param.fs = fc * fs_multiplier`, with a minimum multiplier of four."
                ),
                impacts=[
                    "A higher multiplier gives finer time sampling and can better resolve pulse timing, at the cost of longer RF arrays and slower runs.",
                    "A lower multiplier is faster and smaller, but if pushed too low it can reduce fidelity or leave little safety margin.",
                ],
                notes=[
                    "For early concept work, moderate values are often the best trade-off between accuracy and responsiveness.",
                ],
            ),
            _entry(
                key="probe_tx_cycles",
                title="TX cycles",
                slug="tx_cycles",
                kind="setting",
                summary="Sets the approximate pulse length in wavelengths.",
                meaning=(
                    "PyMUST uses this to build the transmitted pulse duration. In simple terms, it controls how many oscillation cycles are sent per transmit event."
                ),
                impacts=[
                    "More cycles increase transmitted energy but usually make the pulse longer, which can blur axial resolution.",
                    "Fewer cycles shorten the pulse and can improve axial separation, but with less energy.",
                ],
                notes=[
                    "This is a good control for trading off resolution versus energy in concept exploration.",
                ],
            ),
            _entry(
                key="probe_tx_freq_sweep_mhz",
                title="Chirp sweep",
                slug="chirp_sweep_mhz",
                kind="setting",
                summary="Sets the total frequency sweep of a linear chirp transmit pulse.",
                meaning=(
                    "A value above zero tells PyMUST to model the transmit pulse as a linear chirp centered on `fc`, with the given total sweep width."
                ),
                impacts=[
                    "Larger sweeps spread the pulse spectrum and change both the field and received RF signal characteristics.",
                    "A zero value disables chirp behavior and uses the simpler windowed-sine pulse model.",
                ],
                notes=[
                    "The app does not expose matched pulse compression separately, so long chirps can change the signal character without automatically restoring axial sharpness afterwards.",
                ],
            ),
            _entry(
                key="probe_baffle_mode",
                title="Baffle",
                slug="baffle_mode",
                kind="setting",
                summary="Chooses the baffle model used in the element directivity calculation.",
                meaning=(
                    "PyMUST supports soft, rigid, or impedance-ratio based baffle behavior. This changes the obliquity factor that contributes to element radiation."
                ),
                options=[
                    "`soft`: the default soft-baffle assumption.",
                    "`rigid`: a rigid-baffle assumption.",
                    "`alpha`: use the numeric impedance-ratio style value in Baffle alpha.",
                ],
                impacts=[
                    "Changing baffle mode mostly affects the simulated field and directivity rather than the layout geometry itself.",
                    "The effect is usually stronger when you are inspecting pressure-field behavior or edge-angle sensitivity.",
                ],
                notes=[
                    "For general exploration, `soft` is a sensible default.",
                ],
            ),
            _entry(
                key="probe_baffle_alpha",
                title="Baffle alpha",
                slug="baffle_alpha",
                kind="setting",
                summary="Sets the scalar baffle parameter used when Baffle mode is `alpha`.",
                meaning=(
                    "This value acts like a medium-to-baffle impedance ratio in PyMUST's generalized baffle model."
                ),
                impacts=[
                    "Different alpha values change the obliquity factor and therefore the element directivity behavior.",
                    "The effect is subtle in some image views but can matter when pressure-field shape is part of the comparison.",
                ],
                notes=[
                    "This value is ignored unless Baffle is set to `alpha`.",
                ],
            ),
            _entry(
                key="probe_custom_x_positions_mm",
                title="Custom x positions (mm)",
                slug="custom_x_positions_mm",
                kind="setting",
                summary="Defines explicit lateral coordinates for each element in custom mode.",
                meaning=(
                    "Enter a comma-separated list, one x-position per element. The list length should match the number of elements."
                ),
                impacts=[
                    "Changing these values lets you test nonstandard spacing, sparse apertures, gaps, or deliberately asymmetric layouts.",
                    "Irregular spacing can strongly change focusing, sidelobes, and grating-lobe behavior.",
                ],
                notes=[
                    "Use this together with Custom z positions when you want more than a flat linear layout.",
                    "If left empty, the app can generate centered positions automatically from element count and pitch.",
                ],
            ),
            _entry(
                key="probe_custom_z_positions_mm",
                title="Custom z positions (mm)",
                slug="custom_z_positions_mm",
                kind="setting",
                summary="Defines explicit axial coordinates for each element in custom mode.",
                meaning=(
                    "Enter a comma-separated list of z-positions in millimeters. This is how you move elements off a perfectly flat aperture."
                ),
                impacts=[
                    "Nonzero z-values can approximate curved or stepped apertures and change transmit / receive path lengths.",
                    "If the list is empty or mismatched, the app fills missing values with zeros.",
                ],
                notes=[
                    "Keep the x and z lists the same length so each element has a clear position.",
                ],
            ),
            _entry(
                key="probe_custom_rx_delay_us",
                title="Custom RX delays (us)",
                slug="custom_rx_delays_us",
                kind="setting",
                summary="Applies fixed per-element receive delays as an advanced probe setting.",
                meaning=(
                    "This is a comma-separated list of channel delays in microseconds. When provided, the list is passed to `param.RXdelay`."
                ),
                impacts=[
                    "Receive delays can emulate calibration offsets or custom receive timing, but they can also defocus the beam if used carelessly.",
                    "Large or inconsistent values may make the resulting image look wrong even when the rest of the setup is reasonable.",
                ],
                notes=[
                    "The list length must match the number of elements exactly.",
                    "Leave this empty unless you intentionally need channel-dependent receive timing.",
                ],
            ),
            _entry(
                key="probe_populate_manual_positions",
                title="Populate Manual Linear Layout",
                slug="populate_manual_linear_layout",
                kind="button",
                summary="Fills the custom position fields with a centered linear array based on element count and pitch.",
                meaning=(
                    "This is a convenience action for starting a manual layout. The app generates evenly spaced x-positions and sets all z-positions to zero."
                ),
                impacts=[
                    "It gives you a quick baseline custom geometry that mirrors a conventional linear layout.",
                    "It also clears the custom transmit apodization field so you can rebuild a matching setup cleanly.",
                ],
                notes=[
                    "Use this before making small manual spacing changes instead of typing a full coordinate list from scratch.",
                ],
            ),
        ],
    ),
    _section(
        "transmit",
        "Transmit / Acquisition",
        "Controls that define the transmit law, pulse repetition behavior, and acquisition timing.",
        [
            _entry(
                key="tx_mode",
                title="Mode",
                slug="mode",
                kind="setting",
                summary="Chooses the transmit wavefront style.",
                meaning=(
                    "This determines how the app computes transmit delays before calling PyMUST. In built-in probes it maps directly to `txdelay`; for custom probes it uses an equivalent internal delay calculation."
                ),
                options=[
                    "`focused`: focus toward a point using Focus x and Focus z.",
                    "`plane`: create a tilted plane wave using Plane tilt.",
                    "`circular`: create a sector-like circular or diverging wave using Circular tilt and Circular width.",
                ],
                impacts=[
                    "Focused transmit is usually best for conventional image sharpness at one region.",
                    "Plane and circular waves are useful for wide coverage, synthetic aperture studies, or Doppler / compounding-style experiments.",
                ],
                notes=[
                    "Circular wave mode is most natural for linear or phased concepts and should be used thoughtfully for unusual custom geometries.",
                ],
            ),
            _entry(
                key="tx_apodization",
                title="Apodization",
                slug="apodization",
                kind="setting",
                summary="Chooses the transmit weighting across the active elements.",
                meaning=(
                    "Apodization weights reduce or emphasize different parts of the aperture. In the backend the selected preset is turned into a transmit apodization vector."
                ),
                options=[
                    "`uniform`: every active element gets the same weight.",
                    "`hann`: smooth taper with strong edge reduction.",
                    "`hamming`: similar to Hann, usually slightly less aggressive.",
                    "`blackman`: stronger taper with lower sidelobes but more main-lobe broadening.",
                    "`custom`: use the comma-separated values in Custom apodization values.",
                ],
                impacts=[
                    "Stronger edge taper often lowers sidelobes and clutter but widens the main lobe and can reduce peak intensity.",
                    "Uniform weighting usually keeps the narrowest main lobe but can produce stronger sidelobes.",
                ],
                notes=[
                    "Elements with zero weight are effectively disabled in the transmit delay law.",
                ],
            ),
            _entry(
                key="tx_focus_x_mm",
                title="Focus x (mm)",
                slug="focus_x_mm",
                kind="setting",
                summary="Sets the lateral coordinate of the focal point for focused transmit.",
                meaning=(
                    "This is the x-position of the point target that the transmit law is trying to focus on."
                ),
                impacts=[
                    "Changing Focus x steers the focal point left or right.",
                    "Off-axis focusing is useful for testing how well a design performs away from the centerline.",
                ],
                notes=[
                    "This matters mainly when Mode is `focused`.",
                ],
            ),
            _entry(
                key="tx_focus_z_mm",
                title="Focus z (mm)",
                slug="focus_z_mm",
                kind="setting",
                summary="Sets the depth of the focal point for focused transmit.",
                meaning=(
                    "This is the z-position of the point that the transmit delays are built around."
                ),
                impacts=[
                    "Placing the focus near the region of interest often sharpens image quality there.",
                    "Moving the focus shallower or deeper changes where the beam is most concentrated.",
                ],
                notes=[
                    "This matters mainly when Mode is `focused`.",
                ],
            ),
            _entry(
                key="tx_plane_tilt_deg",
                title="Plane tilt",
                slug="plane_tilt_deg",
                kind="setting",
                summary="Sets the steering angle of a plane wave in degrees.",
                meaning=(
                    "This tilt is passed to `txdelay` for plane-wave mode, with zero meaning an untilted wavefront."
                ),
                impacts=[
                    "Steering can improve coverage of off-axis structures or support angle-dependent studies.",
                    "Larger steering angles can stress aperture sampling and may increase grating-lobe or edge effects.",
                ],
                notes=[
                    "This matters mainly when Mode is `plane`.",
                ],
            ),
            _entry(
                key="tx_circular_tilt_deg",
                title="Circular tilt",
                slug="circular_tilt_deg",
                kind="setting",
                summary="Sets the steering direction of a circular or diverging wave in degrees.",
                meaning=(
                    "It rotates the center of the emitted sector-like wavefront."
                ),
                impacts=[
                    "Changing this value points the circular-wave sector toward different parts of the field of view.",
                    "Combined with Circular width, it defines what region the diverging wave covers.",
                ],
                notes=[
                    "This matters mainly when Mode is `circular`.",
                ],
            ),
            _entry(
                key="tx_circular_width_deg",
                title="Circular width",
                slug="circular_width_deg",
                kind="setting",
                summary="Sets the angular width of a circular or diverging wave in degrees.",
                meaning=(
                    "This is the sector width used when computing a circular-wave transmit delay law."
                ),
                impacts=[
                    "A wider sector covers more area at once but spreads transmit energy more broadly.",
                    "A narrower sector concentrates energy more tightly but behaves less like a wide diverging transmit.",
                ],
                notes=[
                    "This matters mainly when Mode is `circular`.",
                    "The value must stay between 0 and 180 degrees.",
                ],
            ),
            _entry(
                key="tx_prf_hz",
                title="PRF (Hz)",
                slug="prf_hz",
                kind="setting",
                summary="Sets the pulse repetition frequency for repeated transmit events.",
                meaning=(
                    "PRF controls the slow-time sampling of motion. It is written into the PyMUST parameter object and is later used in Doppler velocity scaling."
                ),
                impacts=[
                    "Higher PRF raises the Doppler Nyquist limit and reduces aliasing risk for faster flow, but shortens the time between repetitions.",
                    "Lower PRF is more sensitive to slow motion over time but makes aliasing happen sooner for faster targets.",
                ],
                notes=[
                    "PRF matters most when repetitions are greater than one and Doppler outputs are enabled.",
                ],
            ),
            _entry(
                key="tx_repetitions",
                title="Repetitions",
                slug="repetitions",
                kind="setting",
                summary="Sets how many repeated firings are simulated for the same configuration.",
                meaning=(
                    "Repeated firings create the slow-time stack required for color Doppler and spectral Doppler."
                ),
                impacts=[
                    "A value of one produces a single B-mode style simulation with no Doppler ensemble.",
                    "More repetitions improve slow-time analysis, make spectral windows possible, and increase runtime and memory usage.",
                ],
                notes=[
                    "Color Doppler and spectral Doppler only become meaningful when repetitions are greater than one.",
                ],
            ),
            _entry(
                key="tx_t0_us",
                title="t0 (us)",
                slug="t0_us",
                kind="setting",
                summary="Sets a receive start-time offset in microseconds.",
                meaning=(
                    "This value becomes `param.t0` and is used by the RF-to-IQ demodulation and beamforming timing chain."
                ),
                impacts=[
                    "Changing t0 shifts the interpreted time origin of the received signals.",
                    "Incorrect offsets can make range alignment look wrong even if the rest of the setup is correct.",
                ],
                notes=[
                    "Leave this at zero unless you intentionally need a timing offset to model acquisition delay or align external data.",
                ],
            ),
            _entry(
                key="tx_passive_imaging",
                title="Passive imaging (no TX contribution in DAS)",
                slug="passive_imaging",
                kind="setting",
                summary="Tells DAS beamforming to ignore the transmit travel-time contribution.",
                meaning=(
                    "This maps to `param.passive = True` during beamforming, which makes PyMUST treat the problem more like passive source localization than standard pulse-echo imaging."
                ),
                impacts=[
                    "Turning this on changes the delay model substantially and is usually not appropriate for normal pulse-echo B-mode imaging.",
                    "It can be useful for advanced experiments where the source is considered received-only rather than actively transmitted.",
                ],
                notes=[
                    "If you are not specifically studying passive imaging assumptions, leave this off.",
                ],
            ),
            _entry(
                key="tx_custom_apodization",
                title="Custom apodization values",
                slug="custom_apodization_values",
                kind="setting",
                summary="Defines an explicit transmit weight for each element when Apodization is set to `custom`.",
                meaning=(
                    "Enter a comma-separated list of one weight per element. These values directly become the transmit apodization vector."
                ),
                impacts=[
                    "Custom weights let you test sparse firing, asymmetric excitation, aperture shading, or design-specific element usage.",
                    "Values near zero suppress element contribution, while larger values emphasize it relative to the rest of the aperture.",
                ],
                notes=[
                    "The list length must match the number of elements exactly.",
                    "This field is only used when Apodization is set to `custom`.",
                ],
            ),
        ],
    ),
    _section(
        "grid",
        "Image / Pressure Grid",
        "Controls that define where the app reconstructs the image and evaluates the pressure field.",
        [
            _entry(
                key="grid_mode",
                title="Grid mode",
                slug="grid_mode",
                kind="setting",
                summary="Chooses the coordinate layout of the reconstruction grid.",
                meaning=(
                    "Cartesian mode builds a standard `x`-`z` mesh. Polar mode uses PyMUST's `impolgrid`, which creates a fan-shaped ultrasound grid expressed in Cartesian coordinates."
                ),
                options=[
                    "`cartesian`: a rectangular grid between the chosen x/z limits.",
                    "`polar`: a natural fan-type grid for phased or convex style imaging.",
                ],
                impacts=[
                    "Cartesian grids are easier to reason about for linear-array style imaging and experimental comparisons.",
                    "Polar grids are often more natural for sector imaging and can better match phased or convex scanning behavior.",
                ],
                notes=[
                    "In convex-array style use, polar width is ignored by PyMUST because the probe geometry already defines the fan.",
                ],
            ),
            _entry(
                key="grid_polar_width_deg",
                title="Polar width",
                slug="polar_width_deg",
                kind="setting",
                summary="Sets the angular width of a polar grid when the grid mode is polar and the array is treated as linear.",
                meaning=(
                    "This width is passed to `impolgrid` for linear-array sector-style reconstruction."
                ),
                impacts=[
                    "A wider angle covers more lateral space in a fan but spreads pixels over a larger sector.",
                    "A narrower angle zooms the sector and can place more samples into a smaller angular field.",
                ],
                notes=[
                    "This is mainly relevant in polar grid mode for linear or phased-style arrays.",
                ],
            ),
            _entry(
                key="grid_nx",
                title="nx",
                slug="nx",
                kind="setting",
                summary="Sets the number of image samples across the lateral or angular dimension.",
                meaning=(
                    "This is the horizontal resolution of the reconstruction grid."
                ),
                impacts=[
                    "Higher nx gives a denser image and smoother-looking lateral detail, but increases beamforming cost and memory use.",
                    "Lower nx is faster and lighter, but can undersample lateral structure and make images look coarse.",
                ],
                notes=[
                    "Choose nx together with the x-range or sector width so the pixel density matches the level of detail you care about.",
                ],
            ),
            _entry(
                key="grid_nz",
                title="nz",
                slug="nz",
                kind="setting",
                summary="Sets the number of image samples in depth.",
                meaning=(
                    "This is the vertical resolution of the reconstruction grid."
                ),
                impacts=[
                    "Higher nz gives finer sampling in depth and can display axial changes more smoothly, but costs more in beamforming and pressure-field computation.",
                    "Lower nz runs faster but may hide small axial features or make deep structures look blocky.",
                ],
                notes=[
                    "Pressure-field evaluation uses the same grid, so nz affects both imaging and field previews.",
                ],
            ),
            _entry(
                key="grid_x_min_mm",
                title="x min (mm)",
                slug="x_min_mm",
                kind="setting",
                summary="Sets the left boundary of the Cartesian reconstruction grid.",
                meaning=(
                    "This defines the most negative or leftmost x-value reconstructed in Cartesian mode."
                ),
                impacts=[
                    "Expanding the range includes more lateral field of view but spreads a fixed `nx` across a wider area.",
                    "A tighter range zooms in on the central region and can make the same `nx` feel more detailed.",
                ],
                notes=[
                    "This matters in Cartesian grid mode.",
                ],
            ),
            _entry(
                key="grid_x_max_mm",
                title="x max (mm)",
                slug="x_max_mm",
                kind="setting",
                summary="Sets the right boundary of the Cartesian reconstruction grid.",
                meaning=(
                    "This defines the most positive or rightmost x-value reconstructed in Cartesian mode."
                ),
                impacts=[
                    "The combination of x min and x max determines the lateral field of view and pixel spacing.",
                    "A range that does not cover the scatterers or focus region can make the result look empty or misleading.",
                ],
                notes=[
                    "This matters in Cartesian grid mode.",
                ],
            ),
            _entry(
                key="grid_z_min_mm",
                title="z min (mm)",
                slug="z_min_mm",
                kind="setting",
                summary="Sets the shallow boundary of the Cartesian reconstruction grid.",
                meaning=(
                    "This is the smallest depth reconstructed in Cartesian mode."
                ),
                impacts=[
                    "A shallower minimum includes near-field structure and pressure behavior close to the probe.",
                    "A deeper minimum skips the shallow region and can focus compute on the depths you actually care about.",
                ],
                notes=[
                    "This matters in Cartesian grid mode.",
                ],
            ),
            _entry(
                key="grid_z_max_mm",
                title="z max (mm)",
                slug="z_max_mm",
                kind="setting",
                summary="Sets the deepest boundary of the reconstruction grid.",
                meaning=(
                    "This is the maximum depth reconstructed in Cartesian mode and the depth limit used in polar grid generation."
                ),
                impacts=[
                    "Deeper limits let you inspect penetration and deep focusing behavior, but increase the image and pressure-field workload.",
                    "If z max is too shallow, deep scatterers and deep flow regions will not appear in the output.",
                ],
                notes=[
                    "Set this deep enough to cover the scatterer region and the structures you want to evaluate.",
                ],
            ),
        ],
    ),
    _section(
        "reconstruction",
        "Reconstruction",
        "Controls that define delay-and-sum beamforming and image post-processing behavior.",
        [
            _entry(
                key="recon_interpolation",
                title="Interpolation",
                slug="interpolation",
                kind="setting",
                summary="Chooses the interpolation kernel used when building the DAS matrix.",
                meaning=(
                    "PyMUST's `dasmtx` can use different interpolation schemes when mapping delayed samples onto the image grid."
                ),
                options=[
                    "`nearest`: fastest and coarsest.",
                    "`linear`: default trade-off between speed and smoothness.",
                    "`quadratic`: higher-order interpolation with more compute.",
                    "`lanczos3`: 3-lobe Lanczos interpolation.",
                    "`5points`: 5-point least-squares parabolic interpolation.",
                    "`lanczos5`: 5-lobe Lanczos interpolation with the highest cost in this menu.",
                ],
                impacts=[
                    "Higher-order methods can reduce interpolation roughness and preserve detail better, but they make the beamforming matrix denser and slower.",
                    "Nearest or linear interpolation is often sufficient for fast design iteration.",
                ],
                notes=[
                    "If you are comparing algorithms fairly, keep the interpolation method fixed across runs.",
                ],
            ),
            _entry(
                key="recon_dynamic_range_db",
                title="Dynamic range",
                slug="dynamic_range_db",
                kind="setting",
                summary="Sets the log-compression dynamic range used for the displayed B-mode image.",
                meaning=(
                    "This is passed to `pymust.bmode`, which converts beamformed IQ data into an 8-bit grayscale image."
                ),
                impacts=[
                    "Larger dynamic range shows more low-level background detail but can make contrast targets appear less striking.",
                    "Smaller dynamic range increases visual contrast and makes strong reflectors dominate more aggressively.",
                ],
                notes=[
                    "This changes the displayed B-mode image, not the underlying RF or IQ data.",
                ],
            ),
            _entry(
                key="recon_fnumber_mode",
                title="F-number",
                slug="f_number",
                kind="setting",
                summary="Chooses how the receive aperture is selected during DAS beamforming.",
                meaning=(
                    "In the app this maps to `param.fnumber` before calling `pymust.dasmtx`."
                ),
                options=[
                    "`auto`: let PyMUST estimate an effective receive f-number from element directivity.",
                    "`full`: use the full receive aperture (`param.fnumber = 0`).",
                    "`explicit`: use the numeric value entered in F-number value.",
                ],
                impacts=[
                    "A smaller effective f-number uses a wider receive aperture, which can sharpen lateral detail but increase sidelobes or clutter sensitivity.",
                    "A larger effective f-number uses a narrower aperture, which is often smoother and more tolerant but reduces lateral resolution.",
                ],
                notes=[
                    "Auto mode is usually the best baseline if you want PyMUST to choose a physically informed receive aperture.",
                ],
            ),
            _entry(
                key="recon_fnumber_value",
                title="F-number value",
                slug="f_number_value",
                kind="setting",
                summary="Sets the numeric receive f-number when F-number mode is `explicit`.",
                meaning=(
                    "F-number is depth divided by aperture size. In receive beamforming it controls how wide the active receive aperture is at a given depth."
                ),
                impacts=[
                    "Lower explicit values widen the receive aperture and can improve lateral sharpness at the cost of stronger sidelobes or noise sensitivity.",
                    "Higher explicit values narrow the aperture and usually make the image smoother but less laterally sharp.",
                ],
                notes=[
                    "This field is only used when F-number mode is `explicit`.",
                ],
            ),
            _entry(
                key="recon_rx_angle_deg",
                title="RX angle",
                slug="rx_angle_deg",
                kind="setting",
                summary="Sets the receive angle used by PyMUST's beamforming model.",
                meaning=(
                    "PyMUST exposes this as `param.RXangle`, mainly for vector-Doppler style receive-angle experimentation."
                ),
                impacts=[
                    "Changing the receive angle alters the assumed receive direction and can change both image behavior and Doppler interpretation.",
                    "Using a nonzero value when you are not intentionally studying angled receive behavior can make comparisons harder to interpret.",
                ],
                notes=[
                    "Leave this at zero for standard pulse-echo imaging unless you are deliberately exploring receive-angle effects.",
                ],
            ),
            _entry(
                key="recon_use_virtual_source",
                title="Use virtual source in DAS",
                slug="use_virtual_source_in_das",
                kind="setting",
                summary="Switches DAS beamforming to PyMUST's virtual-source transmit-distance model.",
                meaning=(
                    "When enabled, PyMUST estimates transmit distance through a virtual-transducer construction instead of the simpler minimum-delay-distance model."
                ),
                impacts=[
                    "This can change how diverging or focused transmit events are interpreted during beamforming.",
                    "Because it changes a deeper modeling assumption, it can noticeably alter image shape and should be compared carefully.",
                ],
                notes=[
                    "Treat this as an advanced or experimental option rather than a routine default.",
                ],
            ),
            _entry(
                key="recon_apply_tgc",
                title="Apply TGC",
                slug="apply_tgc",
                kind="setting",
                summary="Applies time-gain compensation to the RF data before IQ demodulation.",
                meaning=(
                    "The app calls `pymust.tgc`, which estimates a decreasing exponential trend with depth and compensates for it."
                ),
                impacts=[
                    "Turning TGC on often makes deeper echoes more visible and balances signal magnitude across depth.",
                    "Turning it off leaves the raw depth falloff in place, which can be more faithful to the uncorrected acquisition but harder to view.",
                ],
                notes=[
                    "TGC changes the signal before beamforming, so it can affect not just display brightness but also downstream Doppler and image appearance.",
                ],
            ),
            _entry(
                key="recon_compute_pressure_field",
                title="Compute pressure field",
                slug="compute_pressure_field",
                kind="setting",
                summary="Enables a transmit pressure-field calculation on the image grid.",
                meaning=(
                    "When enabled, the app calls `pymust.pfield` after the image reconstruction pipeline and displays the result in the Pressure tab."
                ),
                impacts=[
                    "Pressure-field output is extremely useful for understanding how geometry and transmit choices shape the emitted field.",
                    "It adds compute time, especially on large grids or when the advanced field options are aggressive.",
                ],
                notes=[
                    "Disable this when you only need faster B-mode or Doppler iteration.",
                ],
            ),
            _entry(
                key="recon_quick_pressure_field",
                title="Quick pressure field",
                slug="quick_pressure_field",
                kind="setting",
                summary="Uses PyMUST's faster, lower-fidelity pressure-field approximation.",
                meaning=(
                    "In quick mode, PyMUST internally relaxes several field options, including threshold, element splitting, directivity detail, and frequency-step behavior."
                ),
                impacts=[
                    "This gives much faster pressure previews, which is useful when you are iterating on geometry interactively.",
                    "The result is less faithful than a full pressure-field calculation, especially close to the probe or in cases where field detail matters.",
                ],
                notes=[
                    "Use quick mode for exploration and turn it off when you want a more trustworthy field comparison.",
                ],
            ),
        ],
    ),
    _section(
        "doppler",
        "Doppler / Spectral",
        "Controls that build the slow-time ensemble and post-process it into color Doppler and a spectral gate output.",
        [
            _entry(
                key="doppler_enabled",
                title="Enable Doppler outputs",
                slug="enable_doppler_outputs",
                kind="setting",
                summary="Turns on the Doppler-specific output stages.",
                meaning=(
                    "With Doppler enabled and repetitions greater than one, the app keeps the repeated beamformed IQ stack and computes color Doppler, gate extraction, and a spectral view."
                ),
                impacts=[
                    "If disabled, the app behaves like a single-image simulator even if repetitions are greater than one.",
                    "If enabled without enough repetitions, the available Doppler outputs may still be limited or empty.",
                ],
                notes=[
                    "For meaningful Doppler results, pair this with an appropriate PRF, repetition count, and moving scatterer phantom.",
                ],
            ),
            _entry(
                key="doppler_wall_filter_method",
                title="Wall filter",
                slug="wall_filter",
                kind="setting",
                summary="Chooses the clutter-suppression method applied to the beamformed slow-time IQ stack.",
                meaning=(
                    "Wall filters aim to remove strong stationary or slowly varying tissue-like clutter before velocity estimation."
                ),
                options=[
                    "`none`: no wall filtering.",
                    "`poly`: polynomial trend removal across slow time.",
                    "`dct`: suppress low slow-time frequency components with a DCT-based filter.",
                    "`svd`: suppress dominant low-rank clutter modes with singular-value decomposition.",
                ],
                impacts=[
                    "More aggressive clutter suppression can reveal flow more clearly, but it can also erase slow flow that looks too clutter-like.",
                    "The best method depends on whether the slow-time contamination is more trend-like, low-frequency, or strongly coherent.",
                ],
                notes=[
                    "Keep the same wall filter when you are comparing probe concepts for Doppler performance so the post-processing does not move the goalposts.",
                ],
            ),
            _entry(
                key="doppler_wall_filter_order",
                title="Filter order",
                slug="filter_order",
                kind="setting",
                summary="Sets the aggressiveness parameter of the selected wall filter.",
                meaning=(
                    "The exact interpretation depends on the chosen filter: polynomial order for `poly`, the number of low components removed for `dct`, and the number of dominant singular modes removed for `svd`."
                ),
                impacts=[
                    "Higher values usually remove more stationary clutter, but can also wipe out slower or weaker flow signals.",
                    "Lower values preserve more motion information, but may leave strong clutter behind.",
                ],
                notes=[
                    "If you are unsure, start with a small order and increase only when clutter clearly dominates the output.",
                ],
            ),
            _entry(
                key="doppler_spatial_average_x",
                title="Spatial avg X",
                slug="spatial_average_x",
                kind="setting",
                summary="Sets the lateral averaging window used inside PyMUST's autocorrelation Doppler estimator.",
                meaning=(
                    "The estimator can average Doppler information over a neighborhood. This value sets the x-size of that neighborhood."
                ),
                impacts=[
                    "Larger averaging windows reduce Doppler noise and variance but blur lateral detail.",
                    "Smaller windows preserve local detail better but produce noisier velocity estimates.",
                ],
                notes=[
                    "Use small windows for fine vessels and larger ones for stable overview maps.",
                ],
            ),
            _entry(
                key="doppler_spatial_average_z",
                title="Spatial avg Z",
                slug="spatial_average_z",
                kind="setting",
                summary="Sets the depth averaging window used in the autocorrelation Doppler estimator.",
                meaning=(
                    "This is the z-dimension of the local neighborhood passed to `pymust.iq2doppler`."
                ),
                impacts=[
                    "Larger depth averaging smooths the map and lowers variance but reduces axial localization of the measured velocity.",
                    "Smaller depth averaging keeps the output more local but makes it more sensitive to noise.",
                ],
                notes=[
                    "Coordinate spatial averaging with the vessel size you are trying to study.",
                ],
            ),
            _entry(
                key="doppler_lag",
                title="Lag",
                slug="lag",
                kind="setting",
                summary="Sets the slow-time lag used by the autocorrelation Doppler estimator.",
                meaning=(
                    "PyMUST computes Doppler velocity from the phase of the lagged autocorrelation. Lag changes the time separation between compared ensemble samples."
                ),
                impacts=[
                    "Higher lag can improve sensitivity to slower motion but lowers the Nyquist velocity and makes aliasing happen sooner.",
                    "Lower lag supports faster motion without aliasing but may be less sensitive to subtle slow flow.",
                ],
                notes=[
                    "If fast flow aliases, first consider increasing PRF or reducing lag.",
                ],
            ),
            _entry(
                key="doppler_gate_radius_mm",
                title="Gate radius",
                slug="gate_radius_mm",
                kind="setting",
                summary="Sets the radius of the spectral Doppler sample volume.",
                meaning=(
                    "The app averages beamformed slow-time IQ over all pixels within this radius around the gate center."
                ),
                impacts=[
                    "A larger radius collects more signal and stabilizes the spectrum, but mixes velocities from a wider region.",
                    "A smaller radius is more localized, but can be noisier or miss the moving target if the gate is placed poorly.",
                ],
                notes=[
                    "Choose a radius that fits well inside the vessel or moving region you want to sample.",
                ],
            ),
            _entry(
                key="doppler_gate_x_mm",
                title="Gate x (mm)",
                slug="gate_x_mm",
                kind="setting",
                summary="Sets the lateral center of the spectral Doppler gate.",
                meaning=(
                    "This is the x-location of the circular sample volume used to extract the gate slow-time signal."
                ),
                impacts=[
                    "Moving the gate across the vessel can change the measured spectrum because the local velocity profile changes.",
                    "Placing the gate outside the moving region often yields a weak or misleading spectrum.",
                ],
                notes=[
                    "Use the Layout and Color Doppler views together to place the gate more intentionally.",
                ],
            ),
            _entry(
                key="doppler_gate_z_mm",
                title="Gate z (mm)",
                slug="gate_z_mm",
                kind="setting",
                summary="Sets the depth center of the spectral Doppler gate.",
                meaning=(
                    "This is the z-location of the gate sample volume."
                ),
                impacts=[
                    "Gate depth determines which moving structure the spectrum represents.",
                    "If the depth is outside the vessel or moving scatterer region, the spectral output may be empty or dominated by clutter.",
                ],
                notes=[
                    "Keep the gate depth consistent when comparing probe concepts so you are sampling the same region.",
                ],
            ),
            _entry(
                key="doppler_spectral_window",
                title="Spec. window",
                slug="spectral_window",
                kind="setting",
                summary="Sets the spectrogram window length in slow-time samples.",
                meaning=(
                    "This is the number of repeated firings used per spectral segment when the app builds the velocity spectrogram."
                ),
                impacts=[
                    "Longer windows improve spectral frequency resolution but reduce time resolution and require more repetitions.",
                    "Shorter windows update more quickly over time but make the spectrum broader and less sharp.",
                ],
                notes=[
                    "The chosen value should be comfortably smaller than the repetition count if you want a meaningful spectrogram.",
                ],
            ),
            _entry(
                key="doppler_spectral_overlap",
                title="Spec. overlap",
                slug="spectral_overlap",
                kind="setting",
                summary="Sets the overlap between consecutive spectrogram windows.",
                meaning=(
                    "Overlap tells the spectrogram how many slow-time samples adjacent windows share."
                ),
                impacts=[
                    "Higher overlap makes the time evolution appear smoother and denser.",
                    "Lower overlap reduces redundancy but makes the time progression coarser.",
                ],
                notes=[
                    "Overlap must stay below the window length.",
                ],
            ),
        ],
    ),
    _section(
        "advanced",
        "Advanced PyMUST Options",
        "Low-level field and simulation options that trade fidelity, speed, and numerical detail.",
        [
            _entry(
                key="advanced_db_threshold_db",
                title="dB threshold",
                slug="db_threshold_db",
                kind="setting",
                summary="Sets the cutoff used when deciding which transmit-spectrum components are significant enough to include.",
                meaning=(
                    "The app passes this to PyMUST as `OPTIONS.dBThresh` for `simus` and `pfield`."
                ),
                impacts=[
                    "A more negative threshold keeps weaker frequency components, which can improve fidelity but increases compute cost.",
                    "A less negative threshold discards more of the weak spectrum and is faster, but can oversimplify the pulse or field.",
                ],
                notes=[
                    "Use stricter thresholds when you care about field detail or wideband effects more than speed.",
                ],
            ),
            _entry(
                key="advanced_frequency_step_scale",
                title="Freq. step scale",
                slug="frequency_step_scale",
                kind="setting",
                summary="Scales the frequency-step spacing used in the field and RF simulation.",
                meaning=(
                    "This value becomes `OPTIONS.FrequencyStep`. PyMUST's own SIMUS notes recommend not changing it casually, because it affects numerical sampling in frequency."
                ),
                impacts=[
                    "Values above one are faster but can introduce aliasing or loss of fidelity.",
                    "Values below one use finer frequency sampling and can be more conservative, but they increase runtime.",
                ],
                notes=[
                    "Leave this at 1.0 unless you are intentionally exploring the speed-versus-fidelity trade-off.",
                ],
            ),
            _entry(
                key="advanced_element_splitting",
                title="Element splitting",
                slug="element_splitting",
                kind="setting",
                summary="Controls how many subelements PyMUST uses when splitting each transducer element.",
                meaning=(
                    "PyMUST can split each physical element into smaller segments so the far-field model better approximates the real radiating surface."
                ),
                impacts=[
                    "More splitting can improve field accuracy, especially for wider elements or near-field studies, but it makes simulation slower.",
                    "Less splitting is faster but may smooth over geometric detail in the element radiation model.",
                ],
                notes=[
                    "A value of zero lets PyMUST choose automatically; positive integers force an explicit split count.",
                ],
            ),
            _entry(
                key="advanced_full_frequency_directivity",
                title="Full-frequency directivity",
                slug="full_frequency_directivity",
                kind="setting",
                summary="Tells PyMUST to model element directivity across the full frequency content instead of only around the center frequency.",
                meaning=(
                    "This maps to `OPTIONS.FullFrequencyDirectivity = true`."
                ),
                impacts=[
                    "Turning it on can improve accuracy for wideband pulses, chirps, and near-field pressure studies.",
                    "Turning it off is faster and is often adequate for quick exploratory comparisons.",
                ],
                notes=[
                    "If the pressure field is one of the main outcomes you are comparing, this option is worth checking in both states.",
                ],
            ),
        ],
    ),
)


_SECTIONS_BY_ID = {section.section_id: section for section in HELP_SECTIONS}
_ENTRIES_BY_KEY = {
    entry.key: entry for section in HELP_SECTIONS for entry in section.entries
}
_ENTRY_SECTION_BY_KEY = {
    entry.key: section.section_id for section in HELP_SECTIONS for entry in section.entries
}


def get_root_index_path() -> Path:
    return DOCS_ROOT / "index.txt"


def get_section_index_path(section_id: str) -> Path:
    return DOCS_ROOT / section_id / "section_index.txt"


def get_doc_path(key: str) -> Path:
    section_id = _ENTRY_SECTION_BY_KEY[key]
    entry = _ENTRIES_BY_KEY[key]
    return DOCS_ROOT / section_id / f"{entry.slug}.txt"


def get_section(section_id: str) -> HelpSection:
    return _SECTIONS_BY_ID[section_id]


def get_entry(key: str) -> HelpEntry:
    return _ENTRIES_BY_KEY[key]


def _render_root_index() -> str:
    lines = [
        "Auri PyMUST Ultrasound Simulator Documentation",
        "",
        "This folder contains plain-text help files for the GUI. Each documented button or setting has its own `.txt` file.",
        "",
        "How to use it",
        "- Open the Documentation button inside the app to browse these files without touching code.",
        "- Open the files directly from disk if you want a lightweight text-only reference.",
        "- Keep section names aligned with the GUI so operators can quickly match a control to its explanation.",
        "",
        "Sections",
    ]
    for section in HELP_SECTIONS:
        lines.append(f"- {section.title}: {section.summary}")
    lines.extend(
        [
            "",
            "Notes",
            "- Control labels use the same wording as the GUI whenever practical.",
            "- These files are generated from `ultrasim_app.help_docs`, so the app can recreate them automatically if they are missing.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_section_index(section: HelpSection) -> str:
    lines = [
        f"Section: {section.title}",
        "",
        section.summary,
        "",
        "Files in this section",
    ]
    for entry in section.entries:
        lines.append(f"- {entry.slug}.txt: {entry.summary}")
    lines.extend(
        [
            "",
            "Reading tip",
            "- Start with the file that matches the control label you are changing, then compare neighboring controls in the same section if a result still looks confusing.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_if_needed(path: Path, text: str, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def ensure_help_docs(force: bool = False) -> list[Path]:
    written_paths: list[Path] = []
    root_index = get_root_index_path()
    _write_if_needed(root_index, _render_root_index(), force)
    written_paths.append(root_index)
    for section in HELP_SECTIONS:
        section_index = get_section_index_path(section.section_id)
        _write_if_needed(section_index, _render_section_index(section), force)
        written_paths.append(section_index)
        for entry in section.entries:
            doc_path = get_doc_path(entry.key)
            _write_if_needed(doc_path, entry.render(section.title), force)
            written_paths.append(doc_path)
    return written_paths


if __name__ == "__main__":
    paths = ensure_help_docs(force=True)
    print(f"Wrote {len(paths)} documentation files to {DOCS_ROOT}")
