# Data

The data file is not stored in this repository. Download it from Mendeley Data:

> Siddique, M.A. (2026). *Longitudinal Indoor Air Quality Dataset Collected Using a
> Low-Cost Multi-Sensor IoT Monitoring Platform.* Mendeley Data, V2.
> https://doi.org/10.17632/b5jvs7kykn.2 (CC BY 4.0)

1. Open https://doi.org/10.17632/b5jvs7kykn.2
2. Open the `Research_Subsets` folder.
3. Download `TVOC_Filtering_Subset.csv` and place it in this folder.

## Columns used

| Column | Unit | Sensor |
|---|---|---|
| Timestamp | date-time, 5-s interval | system clock |
| TVOC (ppb) | ppb | Sensirion SGP30 |
| eCO2 (ppm) | ppm | Sensirion SGP30 (auxiliary channel, not a reference) |
| Temperature (C) | °C | Bosch BME688 |
| Humidity (%) | % | Bosch BME688 |

## Preprocessing done by the analysis script

- Three boot rows with missing temperature are removed (269,010 rows remain).
- 184 TVOC readings at the 60,000 ppb firmware ceiling are forward-filled; all other
  readings, including those above 10,000 ppb, are kept.
