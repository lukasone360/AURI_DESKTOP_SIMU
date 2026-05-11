# PyMUST Desktop Ultrasound Simulator

This workspace now contains a desktop GUI for exploring ultrasound probe and reconstruction settings on top of [PyMUST](https://github.com/creatis-ULTIM/PyMUST). The app is meant to let a user work entirely through controls, presets, and file import instead of code.

## What it supports

- Built-in PyMUST probes via `getparam(...)`
- Custom probe layouts with editable element positions and probe properties
- Scatterer presets, CSV/NPZ scatterer import, and scenario save/load
- `txdelay`-style focused, plane-wave, and circular transmit laws
- `simus`, `rf2iq`, `tgc`, `dasmtx`, `bmode`, and `pfield`
- Color Doppler from repeated firings using `iq2doppler`
- Spectral Doppler gate analysis from the repeated beamformed IQ stack
- Advanced controls for f-number, RX angle, apodization, chirp sweep, directivity, element splitting, and frequency sampling
- Built-in documentation browser plus per-control `.txt` help files under `ultrasim_app/docs`

## Run

The compatible runtime in this environment is Python 3.13, so use the local 3.13 virtualenv:

```powershell
.\.venv313\Scripts\python run_app.py
```

## Notes

- The GUI is implemented with Tkinter plus embedded matplotlib because PySide was too large for the current disk budget.
- Custom layouts are best supported for manually spaced 2-D array faces. More exotic nonuniform geometries are exposed as experimental because PyMUST itself is primarily designed around uniform linear/convex arrays.
- The local `MUST user guide.pdf` in the workspace is the reference document that complements the Python port.
- Use the `Documentation` button in the app to browse explanations for each button and setting. The raw text files are also stored in `ultrasim_app/docs`.

## Regenerate Documentation Files

If you need to recreate the help files manually:

```powershell
.\.venv313\Scripts\python -m ultrasim_app.help_docs
```
