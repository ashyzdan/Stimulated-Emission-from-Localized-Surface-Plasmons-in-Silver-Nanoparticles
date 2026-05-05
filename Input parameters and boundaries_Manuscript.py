import TAS_Global_Fit_Manuscript as g
import numpy as np

oo = np.inf

file = r"/Users/ashkan/Desktop/Fitting Ni2PAu/Ni2PAu New 2Rounds/subtracted_Oct2.csv"
# file = r"F:\TA files for alloys\10 ps AuAg_10to10_535nm_40nm_1_mW_chopperon_7Averaged_03032022-1708 (2).csv"


g.SVD(file,4)


#%%
#wavelengths = [600]
#tstart = -300
#tstop = 30000
#t0 = 150
#Wpump = 50
#number_of_states = 4
#x0 = [-1, 
      #100, 1000, 10e3, 10e4,
      #0.5, 0.5, 0.5, 0.5]
#bounds = ([-oo, 
           #0, 0, 0, 0,
           #0, 0, 0, 0],
          #[0, 
           #oo, oo, oo, oo,
           #oo, oo, oo, oo])
#g.Fit(file, wavelengths, tstart, tstop, t0, Wpump, number_of_states, x0, bounds = bounds, tshift = [0, 0], baseline_subtraction = 0).TA()

#%%

from sympy import oo

wavelengths = [455,510]
tstart = -400
tstop = 500
t0 = 138
# %%
Wpump = 45
number_of_states = 2

#x0 = [-1, 1,        # Global parameters (t01, t02)
 #     60, 5000,    # Lifetimes for state 1 and 2
  #    -8, 0.5,      # Weights for wavelength 1: (w11, w12)
   #   0, 0.5]       # Weights for wavelength 2: (w21 fixed at 0, w22)
x0 = [-1, 1,
      21, 3874,
      -8, 0.5,
      0, 0.5] 

#bounds = ([-oo, 0,         # Lower bounds: t01, t02
#           0, 0,           # Lifetimes
 #          -oo, -oo,       # w11, w12 (no restriction)
  #         0, -oo],        # w21 (fixed at 0), w22 (free)
   #       
    #      [0, oo,          # Upper bounds: t01, t02
     #      oo, oo,         # Lifetimes
      #     oo, oo,         # w11, w12 (no restriction)
       #    1e-9, oo])         # w21 (fixed at 0), w22 (free)
bounds = ([-oo, 0, 
           20.999999, 3873.999999,   # t1, t2 lower bounds
           -oo, -oo,
           0, -oo],
          
          [0, oo,
           21.000001, 3874.000001,   # t1, t2 upper bounds
           oo, oo,
           1e-9, oo])



_ = g.Fit(
    file, wavelengths, tstart, tstop, t0, Wpump,
    number_of_states, x0, bounds=bounds,
    tshift=[-100, -100], baseline_subtraction=0
).TA()

# If your environment doesn’t auto-show figures, force it:
import matplotlib.pyplot as plt
plt.show()


# === Export XY EXACTLY as plotted for 2 wavelengths, 2 states (no reliance on Fit.TA return) ===
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import integrate, optimize
import Gundlach_TAS_Global_Fit2 as g

def export_xy_2wl_2st_exact(file, wavelengths, tstart, tstop, t0, Wpump,
                             x0, bounds, tshift, baseline_subtraction, out_dir="origin_xy"):
    """
    Re-runs the same global fit branch that's used in TA() for len(wavelengths)==2, number_of_states==2,
    and exports the *exact* curves that are plotted in that branch:
      - data (mOD)
      - w1*N1, w2*N2  (per wavelength, using the *pre-normalized* weights from the optimizer)
      - (w1*N1 + w2*N2) total
      - scaled pump (unit-amplitude Gaussian scaled to data max)
    """
    # 1) Load the pre-processed data the same way TA() does
    dataset = g.Data(file, wavelengths, tstart, tstop, tshift, baseline_subtraction).initialize()
    (tdata1, adata1) = dataset[0]
    (tdata2, adata2) = dataset[1]

    # 2) Define the exact model used in TA() for this branch
    def G(t, A, t0, Wpump):
        return A * np.exp(-4*np.log(2) * ((t - t0)/Wpump)**2)

    def model(y, t, A, t1, t2):
        N1, N2 = y
        dN1_dt = G(t, A, t0, Wpump) - N1/t1
        dN2_dt = N1/t1 - N2/t2
        return [dN1_dt, dN2_dt]

    # y1/y2 return the *weighted sum* used by curve_fit; they also fill the global arrays _res1/_res2
    def y1(t, A1, t1, t2, w11, w12):
        y0 = [0, 0]
        global _res1
        _res1 = integrate.odeint(model, y0, t, args=(A1, t1, t2,))
        return w11*_res1[:, 0] + w12*_res1[:, 1]

    def y2(t, A2, t1, t2, w21, w22):
        y0 = [0, 0]
        global _res2
        _res2 = integrate.odeint(model, y0, t, args=(A2, t1, t2,))
        return w21*_res2[:, 0] + w22*_res2[:, 1]

    def comboFunc(comboData, A1, A2, t1, t2, w11, w12, w21, w22):
        r1 = y1(tdata1, A1, t1, t2, w11, w12)
        r2 = y2(tdata2, A2, t1, t2, w21, w22)
        return np.append(r1, r2)

    # 3) Build the combined x/y arrays exactly as TA() does
    t_combo = np.append(tdata1, tdata2)
    a_combo = np.append(adata1, adata2)

    # 4) Fit (identical structure to the TA() branch). Keep a higher maxfev for robustness.
    fittedParameters, pcov = optimize.curve_fit(
        comboFunc, t_combo, a_combo, x0, bounds=bounds, maxfev=200000
    )
    A1, A2, t1, t2, w11, w12, w21, w22 = fittedParameters  # <-- these are the PRE-normalized weights

    # 5) Regenerate the *raw* state trajectories on each wavelength with the fitted parameters
    #    (These are exactly what TA() multiplies by the weights in its plots)
    y0 = [0, 0]
    res1 = integrate.odeint(model, y0, tdata1, args=(A1, t1, t2,))
    res2 = integrate.odeint(model, y0, tdata2, args=(A2, t1, t2,))

    N1w1_wl1 = w11 * res1[:, 0]
    N2w2_wl1 = w12 * res1[:, 1]
    N1w1_wl2 = w21 * res2[:, 0]
    N2w2_wl2 = w22 * res2[:, 1]

    sum_wl1 = N1w1_wl1 + N2w2_wl1
    sum_wl2 = N1w1_wl2 + N2w2_wl2

    # 6) Scaled pump for display (unit amplitude Gaussian scaled to data max)
    g1 = np.exp(-4*np.log(2) * ((tdata1 - t0)/Wpump)**2)
    g2 = np.exp(-4*np.log(2) * ((tdata2 - t0)/Wpump)**2)
    g1_scaled = g1 * (np.max(np.abs(adata1)) / np.max(np.abs(g1))) if np.max(np.abs(g1)) else np.zeros_like(g1)
    g2_scaled = g2 * (np.max(np.abs(adata2)) / np.max(np.abs(g2))) if np.max(np.abs(g2)) else np.zeros_like(g2)

    # 7) Save CSVs
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    base = Path(file).stem

    df1 = pd.DataFrame({
        "time_fs": tdata1,
        "data_mOD": adata1,
        "N1w1_mOD": N1w1_wl1,
        "N2w2_mOD": N2w2_wl1,
        "N1w1_plus_N2w2_mOD": sum_wl1,    # total fit (exact plot line)
        "Vpump_scaled_mOD": g1_scaled,
    })
    df2 = pd.DataFrame({
        "time_fs": tdata2,
        "data_mOD": adata2,
        "N1w1_mOD": N1w1_wl2,
        "N2w2_mOD": N2w2_wl2,
        "N1w1_plus_N2w2_mOD": sum_wl2,    # total fit (exact plot line)
        "Vpump_scaled_mOD": g2_scaled,
    })

    f1 = out / f"{base}_{wavelengths[0]}nm_fit.csv"
    f2 = out / f"{base}_{wavelengths[1]}nm_fit.csv"
    df1.to_csv(f1, index=False)
    df2.to_csv(f2, index=False)

    # Optional: print a quick summary to sanity-check amplitude
    print("Export summary:",
          {"A1": float(A1), "A2": float(A2),
           "t1_fs": float(t1), "t2_fs": float(t2),
           "w11": float(w11), "w12": float(w12), "w21": float(w21), "w22": float(w22),
           "max|data|_wl1": float(np.max(np.abs(adata1))),
           "max|fit|_wl1": float(np.max(np.abs(sum_wl1))),
           "max|data|_wl2": float(np.max(np.abs(adata2))),
           "max|fit|_wl2": float(np.max(np.abs(sum_wl2))),
           "files": [str(f1), str(f2)]})
    return str(f1), str(f2)

# ---- Call it with your current settings ----
export_xy_2wl_2st_exact(
    file=file,
    wavelengths=wavelengths,
    tstart=tstart, tstop=tstop,
    t0=t0, Wpump=Wpump,
    x0=x0, bounds=bounds,
    tshift=[-100, -100],
    baseline_subtraction=0,
    out_dir="origin_xy"
)
# === end exporter ===







#wavelengths = [460, 650]
#tstart = -100
#tstop = 500
#t0 = 120
#Wpump = 35
#number_of_states = 2

#x0 = [-1, 1,       # Global parameters (t01, t02)
      #500, 5000,   # Lifetimes for state 1 and state 2
      #-8, 0.5,     # Population weights for wavelength 1: (w11, w12)
      #0, 0.5]      # Population weights for wavelength 2: (w21, w22)

#bounds = ([-oo, 0,            # Global params lower bounds (t01, t02)
           #0, 0,              # Lifetimes lower bounds
           #-oo, 0,            # Pop weights lower bounds for wavelength 1 (w11, w12)
           #0, 0],             # Pop weights lower bounds for wavelength 2 (w21, w22)
          
          #[0, oo,             # Global params upper bounds
           #oo, oo,            # Lifetimes upper bounds
           #-1, oo,            # Pop weights upper bounds for wavelength 1
           #0.2, oo])          # Pop weights upper bounds for wavelength 2