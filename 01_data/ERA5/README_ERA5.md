# ERA5 data (Copernicus Climate Data Store)

ERA5 monthly mean fields used in this project are downloaded from the
Copernicus Climate Data Store (CDS) using the official API.

## Requirements
- Copernicus CDS account
- Configured CDS API key

## Download

```bash
python 02_scripts/00_ERA5_downloader.py
```

Output:
`01_data/ERA5/ERA5_1979-2021_SWEurope.nc`
