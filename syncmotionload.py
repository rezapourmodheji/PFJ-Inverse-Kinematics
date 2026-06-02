import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from adamotions import Adamotions


study = r'C:/temp/PFJ-Inverse-Kinematics/'
adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"
sub = "TKAS00"
# case = ["Intact_noMPA", "Intact_MPA", "Intact_cACL", "Intact_cLatMenisc"]
case = ["Intact_noMPA", "Intact_MPA"]

'''This is a script that synchronizes the motion and load data from MTS, Mocap,
        and IK results using cross-correlation to find the optimal time lag.'''
'''Created by Reza Pourmodheji 04/20/2026'''


print(' ----------------------------------------------------------')
print(' ---------------- Running in Geomagic Wrap ----------------')
print(' ----------------------------------------------------------')
print('															  ')
print('															  ')



# ── Helpers ────────────────────────────────────────────────────────────────

def normalize(sig):
    """Zero-mean, unit-range normalization for robust cross-correlation."""
    sig = sig - np.mean(sig)
    rng = np.max(sig) - np.min(sig)
    return sig / rng if rng != 0 else sig

def find_lag(reference, other, dt):
    """
    Cross-correlate `other` against `reference` (both on the same dt grid).
    Returns lag in seconds — positive means `other` lags behind `reference`.
    """
    corr = signal.correlate(normalize(reference), normalize(other), mode='full')
    lags = signal.correlation_lags(len(reference), len(other), mode='full')
    return lags[np.argmax(corr)] * dt

def resample_to_grid(t_orig, values, t_grid, kind='linear'):
    """Interpolate signal onto t_grid, clipping to the valid range."""
    t_clip  = np.clip(t_grid, t_orig[0], t_orig[-1])
    return interp1d(t_orig, values, kind=kind)(t_clip)


time_sync = []
load_sync = []
AlphaTib_sync = []
GammaTib_sync = []
BetaPat_sync = []
GammaPat_sync = []

for c in case:
    print(f"\n\nProcessing case: {c}")
    subcase = Adamotions(sub, c, 'L', study, adams_exe)
    subcase.create_motions(check_motion=False)      # step 0
    position, load, time_mts = subcase.process_load(check_load=False)          # step 6
    ik_results = subcase.postprocess_ik(plotdata=False)       # postprocess
    
        
        
    # ══════════════════════════════════════════════════════════════════════════
    # 1.  RAW DATA  (replace with your actual arrays)
    # ══════════════════════════════════════════════════════════════════════════

    # MTS  ── reference
    time_mts   = time_mts.tolist()                               # already have this
    pos_mts    = -(position - position[0])

    # Mocap
    time_mocap = subcase.mocap_data['Time'].values
    disp_X     = (subcase.mocap_data['DISP_X']
                - subcase.mocap_data['DISP_X'].iloc[0]).values

    # IK results  ── keep ALL columns you care about
    ik_time    = ik_results['Time'].values
    ik_cols    = ['AlphaTib', 'GammaTib', 'BetaPat', 'GammaPat']               # ← add more as needed
    ik_signals = {col: ik_results[col].values for col in ik_cols}


    # ══════════════════════════════════════════════════════════════════════════
    # 2.  COMMON RESAMPLING GRID  (use MTS as reference axis)
    # ══════════════════════════════════════════════════════════════════════════

    dt       = 0.01                                     # seconds — match your rate
    t_common = np.arange(time_mts[0], time_mts[-1], dt)

    # Resample MTS reference onto its own uniform grid
    mts_resampled = resample_to_grid(time_mts, pos_mts, t_common)
    mts_load_resampled = resample_to_grid(time_mts, load, t_common)

    # ══════════════════════════════════════════════════════════════════════════
    # 3.  FIND LAGS  (cross-correlate each source against MTS)
    # ══════════════════════════════════════════════════════════════════════════

    # -- Mocap: use disp_X as the representative channel
    mocap_on_grid   = resample_to_grid(time_mocap, disp_X, t_common)
    lag_mocap       = find_lag(mts_resampled, mocap_on_grid, dt)

    # -- IK: use the first column as representative (all IK columns share one clock)
    ik_rep          = resample_to_grid(ik_time,
                                    list(ik_signals.values())[0], t_common)
    lag_ik          = find_lag(mts_resampled, ik_rep, dt)

    print(f"Mocap lag : {lag_mocap:+.3f} s")
    print(f"IK lag    : {lag_ik:+.3f} s")


    # ══════════════════════════════════════════════════════════════════════════
    # 4.  SHIFT TIME AXES AND RESAMPLE EVERYTHING ONTO t_common
    # ══════════════════════════════════════════════════════════════════════════

    # Shift = subtract the lag so signals line up with MTS
    time_mocap_sync = time_mocap + lag_mocap
    time_ik_sync    = ik_time    + lag_ik

    # Resample onto the shared MTS grid
    disp_X_sync = resample_to_grid(time_mocap_sync, disp_X, t_common)

    ik_sync = {}
    for col, vals in ik_signals.items():
        ik_sync[col] = resample_to_grid(time_ik_sync, vals, t_common)

    
    # ── Final synced dictionary — easy to pass around ─────────────────────────
    synced = {
        'Time'   : t_common,
        'pos_mts': mts_resampled,
        'load_mts': mts_load_resampled,
        'DISP_X' : disp_X_sync,
        **ik_sync,                                      # AlphaTib, GammaTib, …
    }


    # ══════════════════════════════════════════════════════════════════════════
    # 5.  VALIDATION PLOT
    # ══════════════════════════════════════════════════════════════════════════

    sources = [
        # (label,            raw_time,           raw_signal,   synced_signal)
        ('Mocap DISP_X',  time_mocap,          disp_X,        disp_X_sync),
        ('IK AlphaTib',   ik_time,             list(ik_signals.values())[0],
                                            ik_sync[ik_cols[0]]),
    ]

    check_sync = False
    if check_sync:
        fig, axes = plt.subplots(len(sources), 2,
                                figsize=(14, 4 * len(sources)), sharex='col')

        for row, (label, t_raw, raw, synced_sig) in enumerate(sources):
            # Before
            ax = axes[row, 0]
            ax.plot(time_mts,  pos_mts,    color='steelblue',  lw=1.5, label='MTS (ref)')
            ax2 = ax.twinx()
            ax2.plot(t_raw,    raw,        color='darkorange', lw=1.5, label=label)
            ax.set_title(f'{label} — Before sync')
            ax.set_ylabel('MTS pos (mm)', color='steelblue')
            ax2.set_ylabel(label,         color='darkorange')
            ax.legend(loc='upper left');  ax2.legend(loc='upper right')

            # After
            ax = axes[row, 1]
            ax.plot(t_common,  mts_resampled, color='steelblue',  lw=1.5, label='MTS (ref)')
            ax2 = ax.twinx()
            ax2.plot(t_common, synced_sig,    color='darkorange', lw=1.5, label=f'{label} synced')
            ax.set_title(f'{label} — After sync  (lag={lag_mocap if "disp" in label else lag_ik:+.3f} s)')
            ax.set_ylabel('MTS pos (mm)', color='steelblue')
            ax2.set_ylabel(label,         color='darkorange')
            ax.legend(loc='upper left');  ax2.legend(loc='upper right')

        for ax in axes[-1]:
            ax.set_xlabel('Time (s)')
        plt.suptitle(f'Synchronization validation — {subcase.subject}', fontsize=13, y=1.01)
        plt.tight_layout()
        
    
    time_sync.append(t_common)
    load_sync.append(mts_load_resampled)  # zero baseline for load
    AlphaTib_sync.append(ik_sync['AlphaTib'])  # zero baseline for angles
    GammaTib_sync.append(ik_sync['GammaTib'])
    BetaPat_sync.append(ik_sync['BetaPat'])
    GammaPat_sync.append(ik_sync['GammaPat']) 

plt.figure(figsize=(12, 7))
for i, c in enumerate(case):
    plt.plot(time_sync[i], AlphaTib_sync[i], label=f'{c} AlphaTib')
    # plt.plot(time_sync[i], GammaTib_sync[i], '--', label=f'{c} GammaTib')
    # plt.plot(time_sync[i], BetaPat_sync[i], label=f'{c} BetaPat')
    plt.plot(time_sync[i], load_sync[i], '--', label=f'{c} Load (N)')    
plt.legend()
plt.xlabel('Time (s)')
plt.ylabel('Flexion Angle (deg) and Load (N)')


plt.figure(figsize=(12, 7))
for i, c in enumerate(case):
    if i == 0:
        plt.plot(AlphaTib_sync[i], load_sync[i], label=f'Native')
plt.xlabel('Flexion Angle (deg)', fontsize=18)
plt.ylabel('Quadriceps Load (N)', fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
# plt.legend(fontsize=15)  


plt.figure(figsize=(12, 7))
for i, c in enumerate(case):
    if i == 1:
        plt.plot(AlphaTib_sync[i]+10, load_sync[i]+30, label=f'TKR - Native Patella')
    else:
        plt.plot(AlphaTib_sync[i], load_sync[i], label=f'Native')

plt.xlabel('Flexion Angle (deg)', fontsize=18)
plt.ylabel('Quadriceps Load (N)', fontsize=18)
plt.xticks(fontsize=15)
plt.yticks(fontsize=15)
plt.legend(fontsize=15)    



plt.show()
    

    
    










# plt.figure()
# # plt.plot(t_common, mts_load_resampled, label='MTS (ref)', color='steelblue', lw=1.5)
# # plt.plot(t_common, ik_sync[ik_cols[0]], label=f'IK {ik_cols[0]} synced', color='darkorange', lw=1.5)

# print(len(t_common), len(mts_load_resampled), len(ik_sync[ik_cols[0]]))

# plt.plot(ik_sync[ik_cols[0]], mts_load_resampled, label='MTS Load (N)', color='steelblue', lw=1.5)
# plt.show()