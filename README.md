# ERA5 Isotope ML

**Machine-learning framework to quantify the coupling between large-scale atmospheric circulation and rainfall δ¹⁸O across southwestern Europe.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18801400.svg)](https://doi.org/10.5281/zenodo.18801400)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

---

## Overview

This repository implements a reproducible Random Forest framework to quantify **how large-scale atmospheric circulation drives the isotopic composition of precipitation (δ¹⁸O) across southwestern Europe**. It integrates:

- **ERA5 reanalysis** (Copernicus Climate Data Store) ingested via scripted API access,
- **GNIP** observations (Global Network of Isotopes in Precipitation, IAEA / WMO),
- **IsoGSM** isotope-enabled GCM simulations as a model benchmark,
- **NAO and WeMO** atmospheric circulation indices.

The output is a spatial attribution of which circulation modes and synoptic fields explain rainfall δ¹⁸O variance at the regional scale, validated against an independent dataset (Moreno et al., 2021).

This is the code companion to:

> Stachnik, A., Wolf, A., Morellón, M., Martín-Chivelet, J. *Machine learning discerns large-scale atmospheric variability in rainfall δ¹⁸O over southwestern Europe.* Under review at *Global and Planetary Change* (Elsevier). Code DOI: [10.5281/zenodo.18801400](https://doi.org/10.5281/zenodo.18801400).

## Highlights

- **Automated ERA5 ingestion** via the Copernicus Climate Data Store API.
- **Random Forest regression** with permutation-based feature importance.
- **Benchmark comparison** against IsoGSM isotope-enabled GCM.
- **Independent out-of-sample validation** with the Moreno et al. (2021) dataset.
- **Fully reproducible** from original data sources given the Conda environment.

## Methods

| Step | Approach |
|---|---|
| ERA5 ingestion | Copernicus CDS API (scripted, retry-safe) |
| GNIP + IsoGSM harmonisation | Monthly aggregation, station-grid matching |
| Feature engineering | Atmospheric circulation indices + ERA5 fields |
| Attribution model | Random Forest regression |
| Interpretability | Permutation feature importance |
| Validation | Out-of-sample test against Moreno et al. (2021) |
| Reproducibility | Conda environment, scripted figure regeneration |

## Repository structure

```
.
├── data/                  # processed datasets (raw ERA5/IsoGSM not included)
├── download/              # Copernicus CDS API ingestion scripts
├── src/                   # Random Forest, validation, diagnostics
├── notebooks/             # exploratory and figure notebooks
├── figures/               # publication figures (auto-generated)
├── environment.yml        # Conda specification
└── README.md
```

## Quickstart

Set up your CDS API credentials following the [Copernicus CDS instructions](https://cds.climate.copernicus.eu/api-how-to), then:

```bash
git clone https://github.com/<your-username>/era5-isotope-ml
cd era5-isotope-ml
conda env create -f environment.yml
conda activate era5-isotope-ml

# Download ERA5 (requires CDS credentials)
python download/get_era5.py

# Run the full pipeline
python src/run_pipeline.py
```

To regenerate manuscript figures only:

```bash
python src/figures.py --output figures/
```

## Data sources

| Dataset | Source | Bundled? |
|---|---|---|
| ERA5 reanalysis | [Copernicus CDS](https://cds.climate.copernicus.eu/) | No (downloaded via `download/`) |
| GNIP precipitation isotopes | [IAEA / WMO](https://nucleus.iaea.org/wiser) | No (provider terms) |
| IsoGSM simulations | Isotope-enabled GCM, external | No (volume) |
| NAO index | [NOAA Climate Prediction Center](https://www.cpc.ncep.noaa.gov/) | Auto-fetched |
| WeMO index | From the literature (cited in-repo) | In-repo |
| Validation dataset | [Moreno et al. (2021)](https://doi.org/10.5281/zenodo.4806413) | Auto-fetched |

Due to redistribution policies and data volume, ERA5 and IsoGSM are not bundled in the repo and must be retrieved from the original providers using the scripts in `download/`.

## Citation

```bibtex
@software{stachnik_era5_2026,
  author       = {Stachnik, Artur and Wolf, Annabel and Morellón, Mario and Martín-Chivelet, Javier},
  title        = {ERA5 Isotope ML: ML attribution of large-scale atmospheric variability on rainfall
                  δ¹⁸O over southwestern Europe},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0},
  doi          = {10.5281/zenodo.18801400}
}
```

## License

Code released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE). External datasets remain subject to their original licenses.

## Acknowledgments

This work was supported by an **FPI Predoctoral Research Fellowship** (Spanish State Research Agency, AEI) at Universidad Complutense de Madrid.
