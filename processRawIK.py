# import adamotion as adm
# import pandas as pd
# import matplotlib.pyplot as plt

# study = r'C:/temp/PFJ-Inverse-Kinematics/'
# adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"
# subs = ['TKAP01']
# cases = ['T01', 'T02', 'T03', 'T04', 'T05']
# for sub in subs:
#     for case in cases:
#         subcase = adm.Adamotion(sub, case, 'L', study, adams_exe)
#         ik_output = pd.read_csv(subcase.output_dir / f"{subcase.model_name}.tab", sep='\t', skiprows=1)
#         ik_output.columns = [col.strip() for col in ik_output.columns]  # Clean column names
#         # Example: Plot Time vs. Alpha
#         plt.figure(figsize=(10, 6))
#         plt.plot(ik_output['Time'], ik_output['Alpha'], label='Alpha')
#         plt.plot(ik_output['Time'], ik_output['Gamma'], label='Gamma')
#         plt.xlabel('Time')
#         plt.ylabel('Angle (degrees)')
#         plt.title('Alpha and Gamma over Time')
#         plt.legend()

import adamotion as adm
import pandas as pd
import matplotlib.pyplot as plt

# ────────────────────────────────────────────────────────────────
# Configuration
# ────────────────────────────────────────────────────────────────
study = r'C:/temp/PFJ-Inverse-Kinematics/'
adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"

subs  = ['TKAS00']
cases = ['Intact_noMPA', 'Intact_MPA', 'Intact_cACL', 'Intact_cLatMenisc']

# ────────────────────────────────────────────────────────────────
# Create figure with 5 subplots (one for each case)
# Using 5 rows × 1 column layout — adjust as you prefer
# ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(
    nrows=len(cases), 
    ncols=1,
    figsize=(10, 3.2 * len(cases)),   # taller figure since many subplots
    sharex=True,                       # all plots share the same x-axis (Time)
    sharey=True,                       # optional: share y-axis if scales are similar
    squeeze=False                      # always returns 2D array of axes
)

# Flatten axes for easier iteration
axes = axes.flatten()

# ────────────────────────────────────────────────────────────────
# Loop over cases and plot in corresponding subplot
# ────────────────────────────────────────────────────────────────
for i, case in enumerate(cases):
    ax = axes[i]
    
    for sub in subs:
        # Load data
        subcase = adm.Adamotion(sub, case, 'L', study, adams_exe)
        filepath = subcase.output_dir / f"{subcase.model_name}.tab"
        
        ik_output = pd.read_csv(filepath, sep='\t', skiprows=1)
        ik_output.columns = [col.strip() for col in ik_output.columns]
        
        cut_off_time = 2.0  # seconds
        ik_output = ik_output[ik_output['Time'] >= cut_off_time]
        # Plot Alpha and Gamma
        ax.plot(ik_output['Time'], ik_output['AlphaTib'], label='AlphaTib', linewidth=1.5)
        ax.plot(ik_output['Time'], ik_output['GammaTib'], label='GammaTib', linewidth=1.5)
        ax.plot(ik_output['Time'], ik_output['BetaPat'], label='BetaPat', linewidth=1.5)

        
        # Titles and labels per subplot
        ax.set_title(f'{sub} – {case}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Angle (deg)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
        
        # Only show x-label on the bottom subplot
        if i == len(cases) - 1:
            ax.set_xlabel('Time (s)')

# Final adjustments
fig.suptitle('Alpha and Gamma – Inverse Kinematics Results', fontsize=16, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.98])  # leave space for suptitle


plt.figure(figsize=(12, 7))

for case in cases:
    subcase = adm.Adamotion(sub, case, 'L', study, adams_exe)
    filepath = subcase.output_dir / f"{subcase.model_name}.tab"
    
    ik_output = pd.read_csv(filepath, sep='\t', skiprows=1)
    ik_output.columns = [col.strip() for col in ik_output.columns]
    
    cut_off_time = 2.0  # seconds
    
    ik_output = ik_output[ik_output['Time'] >= cut_off_time]
    ik_output.columns = [col.strip() for col in ik_output.columns]
    plt.plot(ik_output['Time'], ik_output['AlphaTib'], label=f'{case} AlphaTib')
    plt.plot(ik_output['Time'], ik_output['GammaTib'], '--', label=f'{case} GammaTib')
    plt.plot(ik_output['Time'], ik_output['BetaPat'], label=f'{case} BetaPat')

plt.xlabel('Time (s)')
plt.ylabel('Angle (deg)')
plt.title('Alpha and Gamma – All Cases')
plt.grid(True, alpha=0.3)
plt.legend(ncol=2)
plt.show()