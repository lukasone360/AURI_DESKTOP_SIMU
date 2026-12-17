# Auri Acoustic Studio — PyMUST Ultrasound Belt & 3D Piezoelectric Matrix Simulator

A strictly physics-grounded ultrasound simulation studio built on [PyMUST](https://github.com/creatis-ULTIM/PyMUST) for exploring **multi-perspective wearable ultrasound belts**, **micro-motorized acoustic aiming**, and **2D/3D piezoelectric element matrices**.

## Launch the Interactive Studio (Recommended)

Run the local Studio (100% offline on your machine — Python PyMUST backend + Three.js WebGL UI):

```bash
.venv/bin/python run_studio.py
```

This starts the local physics server at `http://127.0.0.1:8765` and opens **Auri Acoustic Studio** in your browser.

If you modify the frontend under `studio_ui/`, rebuild it with:

```bash
cd studio_ui && npm install && npm run build
```

## What's Inside

1. **Belt vs. Handheld Studio (`ultrasim_app/physics/belt.py`, `phantoms.py`, `metrics.py`)**
   - Apples-to-apples PyMUST comparison of a best-case single handheld probe vs. Auri's multi-perspective wrap-around belt.
   - Exact $SE(2)$ world-to-pod transforms + 6-DOF micro-motor tilt/shift adjustments.
   - Hero clinical phantoms with coherent Huygens specular walls and realistic rib/gas acoustic shadowing:
     - **Cardiac Short-Axis behind Ribs** (360° myocardial wall & papillary muscle recovery + automated endocardial contour segmentation)
     - **Abdominal Aorta Dissection & Liver Lesions** (illuminating steep intimal dissection flaps & bypassing bowel gas)
     - **Isotropic PSF & Contrast Calibration** (measuring axial/lateral FWHM & gCNR)
   - **Closed-Loop Micro-Motor Auto-Aiming Sweep** using a purely acoustic, label-free ROI objective.
   - Interactive **Three.js 3D Torso, Belt, Pods & Micro-Motor Viewport**.

2. **3D Piezoelectric Matrix Array Lab (`ultrasim_app/physics/matrix3d.py`)**
   - Genuine 3D volumetric PyMUST (`simus3`, `pfield3`, `dasmtx3`, `txdelay3`).
   - 6 selectable wearable piezo topologies: **Fermat Spiral**, **Dense 2D Planar ($N\times N$)**, **1.5D/1.75D Multi-Row Strip**, **Concentric Annular Rings**, **Mills Cross**, and **Row-Column Addressed (RCA)**.
   - Direct tri-planar (XZ / YZ / XY C-scan) + **arbitrary doctor-requested oblique dissection slice** reconstruction, 3D pressure fields, and hardware feasibility metrics (active channels, $p/\lambda$, 3D PSF FWHM, peak sidelobe level, wearable RF link data rate).

3. **Accelerated PyMUST Core & Wavefront Lab (`ultrasim_app/physics/accelerated.py`)**
   - Exact batched multi-angle Green's kernel (validated to $<5\times 10^{-4}$ against stock `pymust.simus`, ~6–7× faster).
   - CPWC, Diverging Wave Compounding, Multi-Line Focused Scan, Synthetic Transmit Aperture (STA), Angular Coherence Factor, and live playable `pymust.mkmovie` acoustic wavefront propagation.

## Legacy Tkinter Desktop App

The original Tkinter app remains available and includes bug fixes for custom curved probes and inverted B-mode Y-axes:

```bash
.venv/bin/python run_app.py
```

## Run Tests

```bash
.venv/bin/python -m unittest discover -s ultrasim_app/tests -v
```
