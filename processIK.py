import adamotion as adm
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.signal import savgol_filter


# ────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────
study = r'C:/temp/PFJ-Inverse-Kinematics/'
adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"

subs  = ['TKAP01']
cases = ['T02', 'T05', 'T04', 'T01']


# ────────────────────────────────────────────────────────────────
# Create single figure
# ────────────────────────────────────────────────────────────────
plt.figure(figsize=(12, 7))

# We'll collect proxy artists for legend
proxies = []
case_labels = []
case_names = ['Native', '5 mm Shim', '7 mm Shim', '8 mm Shim']  # desired order in legend

# Nice set of distinguishable colors (you can change/customize)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

for i, case in enumerate(cases):
    color = colors[i % len(colors)]   # cycle if > number of colors

    for sub in subs:
        # Load data
        subcase = adm.Adamotion(sub, case, 'L', study, adams_exe)
        filepath = subcase.output_dir / f"{subcase.model_name}.tab"
        
        ik_output = pd.read_csv(filepath, sep='\t', skiprows=1)
        ik_output.columns = [col.strip() for col in ik_output.columns]
        df = ik_output.copy()

        # 1. Crop transient
        t_start = 6.0
        df = df[df['Time'] >= t_start].copy()
        df['Time'] = df['Time'] - t_start
        df['AlphaTib'] = -df['AlphaTib']   # your sign flip
        df['q1Pat'] = df['q1Pat']  # rename for easier access
        df['q2Pat'] = df['q2Pat']  # rename for easier access
        df['q3Pat'] = df['q3Pat']  # rename for easier access


        # 2. Period estimation
        peaks, props = find_peaks(df['AlphaTib'], prominence=20, distance=50)
        print(f"{sub} – {case} | found peaks at times: {df['Time'].iloc[peaks].values}")
        
        if len(peaks) >= 2:
            periods = np.diff(df['Time'].iloc[peaks])
            period = np.median(periods)
        else:
            period = 12.0

        print(f"{sub} – {case} | estimated period ≈ {period:.2f} s")

        # 3. Extract one representative cycle
        if len(peaks) >= 2:
            # From last full peak backward
            t_start_cycle = df['Time'].iloc[peaks[-2]]
            t_end_cycle   = df['Time'].iloc[peaks[-1]]
            cycle = df[(df['Time'] >= t_start_cycle) & (df['Time'] <= t_end_cycle)].copy()
            cycle['Time'] = cycle['Time'] - cycle['Time'].iloc[0]  # reset to 0
            cycle['AlphaTib'] = -cycle['AlphaTib']  # your second flip
            cycle['q1Pat'] = -cycle['q1Pat']  # your second flip
        else:
            # fallback: first ~period seconds
            cycle = df[df['Time'] <= period].copy()
            cycle['Time'] = cycle['Time'] - cycle['Time'].iloc[0]

        # ── Spike removal ──────────────────────────────────────────────
        window = 11          # rolling window size (odd number, tune if needed)
        threshold = 3.0      # how many MADs away counts as a spike

        for col in ['AlphaTib', 'GammaTib', 'BetaPat','q1Pat']:
            if col not in cycle.columns:
                continue
            rolling_med = cycle[col].rolling(window, center=True, min_periods=1).median()
            deviation   = (cycle[col] - rolling_med).abs()
            mad         = deviation.median()
            spike_mask  = deviation > threshold * mad
            cycle.loc[spike_mask, col] = rolling_med[spike_mask]
        # ──────────────────────────────────────────────────────────────

        # ── Smoothing ──────────────────────────────────────────────────
        window_length = 21   # must be odd; increase for more smoothing
        polyorder     = 3    # polynomial order; 3 is a good default

        for col in ['AlphaTib', 'GammaTib', 'BetaPat','q1Pat']:
            if col not in cycle.columns:
                continue
            # window_length must not exceed the length of the data
            wl = min(window_length, len(cycle) - (1 if len(cycle) % 2 == 0 else 0))
            if wl % 2 == 0:
                wl -= 1
            if wl > polyorder:
                cycle[col] = savgol_filter(cycle[col], wl, polyorder)
        # ──────────────────────────────────────────────────────────────


        # ─── Plot ────────────────────────────────────────────────────────
        if not case.endswith('T02'):
            # Normal case: plot cycle
            # line_alpha, = plt.plot(
            #     cycle['Time'], cycle['AlphaTib'],
            #     color=color, linestyle='-', linewidth=1.9, label=f'{case} Alpha'
            # )
            # line_gamma, = plt.plot(
            #     cycle['Time'], -(cycle['GammaTib'] - cycle['GammaTib'].iloc[0]),
            #     color=color, linestyle='--', linewidth=1.6, label=f'{case} Gamma'
            # )
            line_beta, = plt.plot(
                cycle['Time'], (cycle['q1Pat'] - cycle['q1Pat'].iloc[0]),
                color=color, linestyle='-', linewidth=1.5, label=f'{case} Beta'
            )
            # line_beta, = plt.plot(
            #     cycle['Time'], (cycle['BetaPat']),
            #     color=color, linestyle=':', linewidth=1.5, label=f'{case} Beta'
            # )
        else:
            # Special handling for T02
            t_norm = cycle['Time'] / cycle['Time'].iloc[-1] * 4.0
            # line_alpha, = plt.plot(
            #     t_norm, cycle['AlphaTib'],
            #     color=color, linestyle='-', linewidth=1.7, label=f'{case} Alpha (full)'
            # )
            # line_gamma, = plt.plot(
            #     t_norm, -(cycle['GammaTib'] - cycle['GammaTib'].iloc[0]),
            #     color=color, linestyle='--', linewidth=1.5, label=f'{case} Gamma (full)'
            # )
            line_beta, = plt.plot(
                t_norm, (cycle['q1Pat'] - cycle['q1Pat'].iloc[0]),
                color=color, linestyle='-', linewidth=1.5, label=f'{case} Beta (full)'
            )
            # line_beta, = plt.plot(
            #     t_norm, (cycle['BetaPat'] ),
            #     color=color, linestyle=':', linewidth=1.5, label=f'{case} Beta (full)'
            # )

        # For legend: use the Alpha line as proxy (solid), but label only case
        if i == 0 or case not in [p.get_label() for p in proxies]:
            # print(f"Adding legend entry for case: {case}")
            proxies.append(plt.Line2D([0], [0], color=color, linestyle='-', linewidth=2))
            case_labels.append(case_names[i])

# subs  = ['TTOS07']
# cases = ['T01']
# for i, case in enumerate(cases):
#     color = colors[i % len(colors)]   # cycle if > number of colors

#     for sub in subs:
#         # Load data
#         subcase = adm.Adamotion(sub, case, 'L', study, adams_exe)
#         filepath = subcase.output_dir / f"{subcase.model_name}.tab"
        
#         ik_output = pd.read_csv(filepath, sep='\t', skiprows=1)
#         ik_output.columns = [col.strip() for col in ik_output.columns]
#         df = ik_output.copy()

#         # 1. Crop transient
#         t_start = 6.0
#         df = df[df['Time'] >= t_start].copy()
#         df['Time'] = df['Time'] - t_start
#         df['Alpha'] = -df['Alpha']   # your sign flip

#         # 2. Period estimation
#         peaks, props = find_peaks(df['Alpha'], prominence=20, distance=50)
#         print(f"{sub} – {case} | found peaks at times: {df['Time'].iloc[peaks].values}")
        
#         if len(peaks) >= 2:
#             periods = np.diff(df['Time'].iloc[peaks])
#             period = np.median(periods)
#         else:
#             period = 12.0

#         print(f"{sub} – {case} | estimated period ≈ {period:.2f} s")

#         # 3. Extract one representative cycle
#         if len(peaks) >= 2:
#             # From last full peak backward
#             t_start_cycle = df['Time'].iloc[peaks[-2]]
#             t_end_cycle   = df['Time'].iloc[peaks[-1]]
#             cycle = df[(df['Time'] >= t_start_cycle) & (df['Time'] <= t_end_cycle)].copy()
#             cycle['Time'] = cycle['Time'] - cycle['Time'].iloc[0]  # reset to 0
#             cycle['Alpha'] = -cycle['Alpha']  # your second flip
#         else:
#             # fallback: first ~period seconds
#             cycle = df[df['Time'] <= period].copy()
#             cycle['Time'] = cycle['Time'] - cycle['Time'].iloc[0]

#         # ─── Plot ────────────────────────────────────────────────────────
#         # Special handling for T02
#         t_norm = cycle['Time'] / cycle['Time'].iloc[-1] * 4.0
#         line_alpha, = plt.plot(
#             t_norm, cycle['Alpha'],
#             color=color, linestyle='-', linewidth=1.7, label=f'{case} Alpha (full)'
#         )
#         line_gamma, = plt.plot(
#             t_norm, -(cycle['Gamma'] - cycle['Gamma'].iloc[0]),
#             color=color, linestyle='--', linewidth=1.5, label=f'{case} Gamma (full)'
#         )
            

#         # For legend: use the Alpha line as proxy (solid), but label only case
#         if i == 0 or case not in [p.get_label() for p in proxies]:
#             # print(f"Adding legend entry for case: {case}")
#             proxies.append(plt.Line2D([0], [0], color=color, linestyle='-', linewidth=2))
#             case_labels.append(case_names[i])
# ────────────────────────────────────────────────────────────────
# Final styling
# ────────────────────────────────────────────────────────────────
plt.title('Representative Cycles – Flexion Angle (solid) & Patellar Lateral Tilt (dashed) per Case', fontsize=14, fontweight='bold')
plt.xlabel('Cycle Time (s)', fontsize=12)
plt.ylabel('Angle (deg)', fontsize=12)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.grid(True, alpha=0.35, linestyle='--')

# Clean legend with one entry per case
plt.legend(proxies, case_labels, loc='best', fontsize=15, title='Cases', title_fontsize=15,
           framealpha=0.92, edgecolor='0.8')

plt.tight_layout()
plt.show()