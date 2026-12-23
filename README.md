<div align="center">

# 🌙 SAMANVAYA (समान्वय)

**Research-oriented multi-modal, sun-angle, and scale-invariant lunar image correspondence framework for Chandrayaan-2 and reference planetary imagery.**

[![ISRO SIH PS 26166](https://img.shields.io/badge/ISRO-SIH_PS_26166-0284c7?style=flat-square)](https://github.com/ashishsinghbora/Samanvaya)
[![CI](https://github.com/ashishsinghbora/Samanvaya/actions/workflows/ci.yml/badge.svg)](https://github.com/ashishsinghbora/Samanvaya/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)
[![Kornia](https://img.shields.io/badge/Kornia-0.7%E2%80%930.8-10b981?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)

[Overview](#overview) • [Scientific Maturity](#scientific-maturity--provenance) • [Architecture](#system-architecture) • [Quick Start](#installation--quick-start) • [CLI](#command-suite) • [Security](#security) • [Pitch Deck](PITCH_DECK.md)

</div>

---

> [!IMPORTANT]
> **Real-data status:** Mission-product ingestion and registration scaffolding are implemented, but independent Chandrayaan-2, LRO, and SELENE registration validation remains **pending** acquisition of overlapping real orbital pairs. Benchmark metrics below are **synthetic-only** unless explicitly stated otherwise.
>
> **IIRS scope:** IIRS products are catalog-aware, but full multi-band spectral-cube registration is **not yet implemented** in the 2-D runner.
>
> **CI note:** PyTorch/Kornia version constraints in `pyproject.toml` are currently broad (`torch>=2.0.0,<3.0.0`, `kornia>=0.7.0,<0.9.0`), causing CI collection errors on newer PyTorch releases where `torch.jit.script` was removed (tracked in issue [#48](https://github.com/ashishsinghbora/Samanvaya/issues/48)).

---

## Overview

**Samanvaya (समान्वय)** is a planetary image correspondence and registration framework built for **Smart India Hackathon (SIH) Problem Statement 26166** targeting ISRO's **Chandrayaan-2** optical payloads (**OHRC, TMC-2, IIRS**) and reference datasets (**NASA LRO NAC, JAXA SELENE TC**).

It addresses four core challenges:
1. **Extreme solar illumination & shadow inversion:** Contrast-reversed crater morphology across orbital passes.
2. **Large GSD scale disparity:** Architecture targets multi-scale bridging across OHRC (0.25 m/px), TMC-2 (5.0 m/px), and cataloged IIRS products (80.0 m/px).
3. **Sub-pixel refinement:** Analytical 2D parabolic Taylor-series Hessian refinement (evaluated on synthetic fixtures).
4. **Bounded memory & interoperability:** Out-of-core windowed GeoTIFF tiling (`PlanetaryTileProcessor`), USGS ISIS3 `jigsaw` control-network export, and ReportLab PDF mission reports.

---

## Scientific Maturity & Provenance

| Tier | Scope |
| :--- | :--- |
| **Implemented** | Photometric normalization, Log-Gabor phase congruency, Fourier-Mellin coarse alignment, LoFTR matcher with classical RIFT/SIFT/Phase Correlation fallback, 8×8 grid ANMS, USAC-MAGSAC++, analytical Taylor sub-pixel refinement, `defusedxml` PDS4 parser, windowed tiling, diagnostics/PDF/ISIS3 exports, unified `samanvaya` CLI (`samanvaya.__main__:main`). |
| **Synthetically Validated** | Calibrated DEM ray-traced benchmark scenarios (`lunar_core/assets/sample_data/`) and 7-stage ablation benchmark (`python -m samanvaya benchmark --ablation`). |
| **Real-Data Executed (Metadata Only)** | PDS4 label resolution and lazy 2-D metadata access exercised on supplied OHRC, TMC-2, and Chandrayaan-1 HySI metadata fixtures. No accuracy claim is made from metadata checks. |
| **Ground-Truth Validated** | Independent checkpoint evaluation framework tested on synthetic fixtures; real orbital ground-truth validation is **pending**. |
| **Known Gaps** | Real overlapping orbital pair acquisition, full IIRS hyperspectral cube registration, explicit DTM parallax correction for steep relief, dependency pinning ([#48](https://github.com/ashishsinghbora/Samanvaya/issues/48)), and explicit checkpoint validation failure exit codes ([#50](https://github.com/ashishsinghbora/Samanvaya/issues/50), open PR [#53](https://github.com/ashishsinghbora/Samanvaya/pull/53)). |

### Synthetic Benchmark Summary (Not Real Orbital Validation)

| Evaluation Dimension | Synthetic Result | Target / Mandate | Status |
| :--- | :--- | :--- | :--- |
| Sub-Pixel RMSE (Apollo 11) | 0.3377 px | < 0.400 px | Synthetic only |
| Sub-Pixel RMSE (TMC-2 Stereo) | 0.3355 px | < 0.400 px | Synthetic only |
| Extreme Lighting (12° vs 65°) | 0.3706 px | < 0.400 px | Synthetic only |
| 180° Shadow Reversal | 0.1903 px | < 0.400 px | Synthetic only |
| Inlier Consensus Ratio | 52.4% – 85.7% | ≥ 40% | Synthetic only |
| Spatial Shannon Entropy ($H$) | 0.8766 – 0.9661 | ≥ 0.700 | Synthetic only |
| Peak RAM (tiled run) | 885.7 MB | ≤ 4096 MB | Instrumented benchmark |

---

## System Architecture

```mermaid
flowchart TD
    subgraph INF["1. Infrastructure & Data I/O (lunar_core/data_io/, samanvaya/data_io/)"]
        TIF["Planetary GeoTIFFs"] --> PRD["PlanetaryRasterReader"]
        PDS["PDS4 XML Labels"] --> SEC["defusedxml & Path Validation"]
        SEC --> PRD
        PRD --> PTP["PlanetaryTileProcessor\n(Windowed Tiling + cKDTree Seam Merge)"]
    end

    subgraph DOM["2. Photogrammetric Preprocessing (lunar_core/preprocessing/)"]
        PTP --> MIN["Minnaert & Lommel-Seeliger Normalization"]
        MIN --> PC["2D Log-Gabor Phase Congruency"]
    end

    subgraph APP["3. Alignment & Refinement (lunar_core/alignment/, postprocessing/)"]
        MIN --> FM["Fourier-Mellin Coarse Alignment"]
        FM --> SEL["MatchingStrategySelector\n(LoFTR / RIFT / SIFT / Phase Corr)"]
        SEL --> ANMS["8x8 Spatial Grid ANMS"]
        ANMS --> MAG["USAC-MAGSAC++ Robust Estimation"]
        MAG --> SUB["2D Taylor Hessian Sub-Pixel Refinement"]
        PC -.-> SUB
    end

    subgraph INT["4. Interfaces & Exports (samanvaya/, lunar_core/evaluation/)"]
        SUB --> CLI["CLI (samanvaya.__main__ & lunar_core.cli)"]
        SUB --> UI["Streamlit Workbench (app.py :8501)"]
        SUB --> ISIS["USGS ISIS3 Control Network (.net / CSV)"]
        SUB --> PDF["ReportLab Mission PDF Report"]
    end
```

---

## Technology Stack

| Layer | Technology | Implementation |
| :--- | :--- | :--- |
| Language & Packaging | Python `>=3.10`, setuptools (`pyproject.toml`) | Console script `samanvaya = samanvaya.__main__:main` |
| Deep Learning / Vision | `torch >=2.0,<3.0`, `kornia >=0.7,<0.9`, `opencv-contrib-python-headless`, `scikit-image` | LoFTR, phase congruency, classical matching |
| Geospatial & Raster I/O | `rasterio >=1.3,<1.6`, `tifffile`, `scipy`, `numpy` | GeoTIFF/PDS4 I/O, windowed tiling, geometry |
| Security & Parsing | `defusedxml >=0.7.1`, `PyYAML` | XXE-safe PDS4 XML parsing, config manifests |
| Reporting & UI | `streamlit >=1.30`, `matplotlib`, `reportlab` | Interactive workbench (`app.py`), PDF reports |
| Testing & Containers | `pytest`, `httpx`, `fastapi`, Docker / Docker Compose | `tests/`, `Dockerfile`, `docker-compose.yml` |

---

## Project Structure

```text
Samanvaya/
├── .github/workflows/          # ci.yml
├── configs/                    # Pipeline/dataset configs
├── docs/                       # Scientific audits, coordinate systems, protocols, trace matrices
├── evidence/                   # real_data_manifest.json
├── lunar_core/
│   ├── alignment/              # dense_matcher, fourier_mellin, rift_matcher, scale_space, spectral_cascade
│   ├── assets/sample_data/     # Calibrated synthetic benchmark tiles
│   ├── data_io/                # mission_catalog, discovery, raster_reader/writer, tile_processor, isis_exporter
│   ├── evaluation/             # metrics, benchmark_runner, pdf_reporter
│   ├── postprocessing/         # ANMS, USAC-MAGSAC++, Taylor refinement
│   ├── preprocessing/          # Minnaert, contrast equalization, Log-Gabor PC
│   ├── ui/                     # Streamlit components
│   ├── cli.py                  # Legacy/extended lunar_core CLI module
│   ├── models.py
│   └── pipeline.py
├── samanvaya/
│   ├── __main__.py             # Authoritative `samanvaya` CLI entrypoint
│   ├── data_io/
│   ├── registration/
│   └── validation/             # checkpoints, benchmark_real, run_real_pair
├── scripts/                    # register_real_pair.py & helpers
├── tests/                      # Automated pytest suite
├── validation/                 # validation_matrix.md
├── app.py                      # Streamlit entrypoint
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## Installation & Quick Start

### Prerequisites
- Linux / macOS / Windows WSL2
- Python `>=3.10`
- System GDAL libraries (`libgdal-dev`)

```bash
git clone https://github.com/ashishsinghbora/Samanvaya.git
cd Samanvaya

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[test]"
```

For offline LoFTR weight prefetching while online:
```bash
make prefetch-weights
```

---

## Command Suite

The authoritative console script (`pyproject.toml`) is `samanvaya` (`python -m samanvaya`):

```bash
# Discover & rank candidate overlapping product pairs
python -m samanvaya discover-pairs --root data/ --json

# Register two planetary products (optional independent checkpoints)
python -m samanvaya register <source> <reference> --out output/registered --checkpoints checkpoints.csv

# Validate product pairing and overlap geometry
python -m samanvaya validate <source> <reference>

# Run 7-stage synthetic ablation benchmark
python -m samanvaya benchmark --ablation --output-dir output/ablation

# Inspect product metadata or repository inventory
python -m samanvaya inspect-product <product_path>
python -m samanvaya inventory --root data/ --json

# Evidence-backed scientific validation summary (lunar_core.cli)
python -m lunar_core.cli validation --json
```

### Workbench & Verification Scripts

```bash
./start.sh                                        # Launch Streamlit UI (http://localhost:8501)
python3 run_pipeline.py --scenario scenario_a     # Headless synthetic pipeline
python3 verify_raster_run.py --scenario scenario_a # Out-of-core tiled verification
pytest tests/ -v                                  # Run pytest suite
```

---

## Mathematical Pillars

- **Minnaert & Lommel-Seeliger Photometric Normalization:** Local surface normals derived from DEM Sobel gradients suppress crater shadow burnouts ($R_{\text{Minnaert}} = \mu_0^k \mu^{k-1}$, $R_{\text{LS}} = \mu_0 / (\mu_0 + \mu)$).
- **Log-Gabor Phase Congruency:** Zero-DC frequency filter alignment invariant to contrast reversals and uniform albedo shifts.
- **Analytical 2D Taylor Sub-Pixel Refinement:** Closed-form $\mathcal{O}(1)$ offset $\mathbf{\delta}^* = -\mathbf{H}^{-1}\mathbf{g}$ with strict negative-definite Hessian checks ($a < 0, b < 0, \det(\mathbf{H}) > 0$).
- **Spatial Shannon Entropy Regularization:** $8 \times 8$ ANMS grid enforces spatially uniform tie-point distribution.

See `docs/` for detailed protocols, coordinate systems (`COORDINATE_SYSTEMS.md`), checkpoint format (`CHECKPOINT_FORMAT.md`), and audit reports (`SCIENTIFIC_VALIDATION_STATUS.md`).

---

## Security

- **XXE Prevention:** PDS4 XML labels are parsed exclusively via `defusedxml`.
- **Path Traversal Defense:** Input paths are normalized and validated against allowed roots.
- **Resource Guards:** Raster dimensions and uncompressed buffers are bounded; explicit pre-allocation guards across all paths are tracked in issue [#52](https://github.com/ashishsinghbora/Samanvaya/issues/52).
- Report vulnerabilities via [SECURITY.md](SECURITY.md).

---

## References & License

- Kovesi, P. (1999). *Image Features from Phase Congruency*. Videre, 1(3).
- Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV, 60, 91–110.
- Barath, D., et al. (2020). *MAGSAC++*. CVPR Workshops.
- Kornia LoFTR: [kornia.readthedocs.io](https://kornia.readthedocs.io/en/latest/models.html).

Licensed under the [MIT License](LICENSE). Developed for **Smart India Hackathon (SIH) Problem Statement 26166**.
