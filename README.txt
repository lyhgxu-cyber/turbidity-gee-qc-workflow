This repository contains the data quality control pipeline for constructing a
national-scale matched satellite-in-situ dataset from remote sensing reflectance.

Environment Requirements

- Google Earth Engine (GEE) Code Editor (for JavaScript satellite matching)
- Python 3.8 - 3.11
- Python packages: pandas, numpy, scikit-learn

Install Python dependencies:
  pip install pandas numpy scikit-learn

File Structure

  01_GEE_Landsat_Matchup.js          Landsat 8/9 satellite-in-situ matching
  02_GEE_Sentinel2_Matchup.js        Sentinel-2 satellite-in-situ matching
  03_Data_Cleaning_and_QC.py         Four-step data quality control and filtering
  README.txt                         This document

Pipeline Execution Order

Step 1: Satellite Matchup Extraction
  Run 01_GEE_Landsat_Matchup.js and 02_GEE_Sentinel2_Matchup.js on the GEE Code
  Editor to export matched satellite-in-situ CSV files.

Step 2: Data Quality Control
  Run 03_Data_Cleaning_and_QC.py locally to perform:
  - Physical and spectral boundary constraints
  - Spatial homogeneity filtering (CV <= 0.2, auto-relax to 0.3)
  - Isolation Forest multivariate outlier detection (contamination=0.05)
  - OWT-based robust regression (Huber, |z| <= 3)
  - 99.5th percentile truncation for  water quality parameters

  Usage:
    python 03_Data_Cleaning_and_QC.py --input ./raw_data.csv --output_dir ./outputs

Output Files

  matched_clean.csv                  Cleaned matched dataset (final output only)

Quality Control Steps Detail

Step 1 - Physical & Spectral Constraints:
  - Valid reflectance range [0, 1] for all six bands (Blue, Green, Red, NIR, SWIR1, SWIR2)
  - Red reflectance < 0.5 (water surface criteria)
  - Turbidity >= 50, or (Turbidity < 50 and NIR < Red)

Step 2 - Spatial Homogeneity (CV Filter):
  - Coefficient of variation (std/mean) calculated for Blue, Green, Red, NIR
  - CV <= 0.2 for all four bands; auto-relax to 0.3 if no samples retained

Step 3 - Isolation Forest:
  - Features: Red, NIR, log10(Turbidity)
  - Contamination rate: 0.05

Step 4 - OWT + Huber Regression:
  - K-Means clustering (n=4) on standardized six-band reflectance
  - Huber regression within each OWT (Red, NIR vs log10(Turbidity))
  - Retain samples with |residual_z| <= 3

Step 5 - Column-level WQ Cleaning:
-Physically plausible bounds applied to all water quality parameters:
	-WT: 0-40 °C
	-pH: 4-10
	-DO: 0.1-20 mg/L
	-Cond: 10-5000 µS/cm
	-CODMn: 0.1-100 mg/L
 	-NH3_N: 0.01-50 mg/L
	-TP: 0.005-10 mg/L
	-TN: 0.05-50 mg/L
	-Chla: 0.001-0.5 mg/L
	-Algal_Density: 1×10⁴-1×10⁹ cells/L
-Values above 99.5th percentile set to NaN

Note

This repository is for peer review purposes only. All rights reserved.
The in-situ water quality dataset is subject to institutional restrictions and
is not publicly redistributable.