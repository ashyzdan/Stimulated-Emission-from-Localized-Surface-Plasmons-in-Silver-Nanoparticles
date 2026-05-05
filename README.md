# Global-fit code for transient absorption (TA) spectroscopy of plasmonic nanoparticles

This repository contains the Python code used to perform the global kinetic analysis of femtosecond TA data reported in *"Stimulated Emission from Localized Surface Plasmons in Silver Nanoparticles"* (Castillo-Delgado, Babawale, Yazdanshenas, and Gundlach, University of Delaware).

The code globally fits TA signals from localized surface plasmon polaritons in ordered arrays of ~80 nm Ag nanoparticles, simultaneously across two probe wavelengths in parallel, using a sequential two-level kinetic model that captures the ultrafast plasmon–polariton signal associated with probe-stimulated emission and the subsequent rise of the hot-electron population produced by Landau damping of the plasmon. The fit returns the apparent plasmon decay time τ1, the hot-electron decay time τ2, and per-wavelength spectral weights, and produces overlay plots of data vs. fit reported in the manuscript.

## Repository contents

- TAS_Global_Fit_Manuscript.py — Core fitting library. Implements the Data class (imports the TA matrix from .csv or .dat, selects the requested probe wavelengths, applies the time window, time-zero shifts, baseline subtraction, and converts to mOD), the SVD function (singular-value decomposition of the TA map for choosing the number of states), and the Fit class with the TA method (builds the sequential rate model, performs the global non-linear least-squares fit across multiple wavelengths simultaneously using scipy.optimize.curve_fit, and plots the data, the fit, the individual state contributions, and the pump cross-correlation).

- Input parameters and boundaries_Manuscript.py — User-facing runner script. Sets the path to the data file, the two probe wavelengths, the time window, the cross-correlation FWHM (Wpump), the number of states, the initial guesses x0, and the lower/upper bounds, then calls Fit(...).TA(). Also includes a helper export_xy_2wl_2st_exact(...) that re-runs the same global fit and exports the exact curves shown in the figures (data, individual state contributions, total fit, and scaled pump) as CSV files for plotting in Origin.

## Workflow

Export the TA map as CSV, run SVD to confirm the number of components, configure the runner script with the two probe wavelengths and the cross-correlation FWHM, and execute it to obtain the global fit and the exported CSVs.

## Requirements

Python 3.8+ with numpy, pandas, scipy, matplotlib, seaborn, and sympy.
