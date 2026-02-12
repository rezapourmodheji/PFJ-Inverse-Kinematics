# -*- coding: utf-8 -*-
"""
createsPy.py
Reza Pourmodheji → Python version
Purpose: Generate Adams .cmd files and run batch simulations
Date: January 2026
"""

import os
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ── Configuration ──────────────────────────────────────────────────────────────
subjects = ['TKA-Pilots']
cases = ['MC']

study = r'S:\BiomechanicsResearch\groupImhauser\Modeling\TKA modeling projects\Zimmer Persona PS - CPS -UC - MC\PFJ-Inverse-Kinematics'

# Important paths
code_path = r"C:\Users\pourmodhejir\Documents\GitHub\PFJ-Inverse-Kinematics"

# Adams executable path (adjust version/path if needed)
adams_mdi_path = r"C:\Program Files\MSC.Software\Adams\2021_4_856550\common\mdi.bat"

# You can add more flexibility later
info = {"batch": True}

# Common suffixes / patterns used in your script
BIN_PREFIX_10 = "10d"
BIN_PREFIX_10_2 = "10d_2"



# ── Helper function to create double-backslash path for Adams .cmd ────────────
def double_bs(path):
    return path.replace('\\', '\\\\')

def define_coordinate_system(p1, p2, p3):
    """
    Define a 4x4 transformation matrix for the coordinate system.
    - Origin at p1
    - Y-axis along p1 to p2
    - XY-plane defined by p1, p2, p3
    Returns the 4x4 matrix T_local_to_global
    """
    p1 = np.array(p1)
    p2 = np.array(p2)
    p3 = np.array(p3)
    
    # Y vector (normalized)
    vec_y = p2 - p1
    norm_y = vec_y / np.linalg.norm(vec_y)
    
    # Temporary vector for plane
    vec_temp = p3 - p1
    
    # Z vector: normal to the plane (cross product of vec_y and vec_temp)
    vec_z = np.cross(vec_y, vec_temp)
    norm_z = vec_z / np.linalg.norm(vec_z)
    
    # X vector: cross product of norm_y and norm_z for right-handed system
    # Wait, actually for right-handed: cross(norm_z, norm_y) or cross(norm_y, norm_z)?
    # To have cross(x, y) = z
    # x = cross(y, z)
    norm_x = np.cross(norm_y, norm_z)
    # Normalize (though should be unit already if inputs are)
    norm_x = norm_x / np.linalg.norm(norm_x)
    
    # Rotation matrix: columns are basis vectors x, y, z
    R = np.column_stack((norm_x, norm_y, norm_z))
    
    # 4x4 transformation: [R, origin; 0 0 0 1]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p1
    
    return T

def tf_matrix_to_euler_xyz_vector(T):
    """
    Convert 4×4 homogeneous transformation matrix to 
    6-element vector: [rx, ry, rz, tx, ty, tz]
    
    Euler angles in XYZ order (intrinsic rotations, 1-2-3 sequence)
    Angles in radians.
    
    Parameters
    ----------
    T : np.ndarray (4×4)
        Homogeneous transformation matrix
        
    Returns
    -------
    np.ndarray (6,)
        [rx, ry, rz, tx, ty, tz]
    """
    T = np.asarray(T)
    if T.shape != (4, 4):
        raise ValueError("Input matrix must be 4×4")
        
    # Extract rotation part (3×3) and translation
    R = T[:3, :3]
    t = T[:3, 3]
    
    # --- Compute Euler angles (XYZ / 1-2-3) ---
    # ry = arcsin(-R[2,0])   → pitch
    # Most common convention for XYZ:
    # ry = atan2( -R[2,0], sqrt(R[0,0]^2 + R[1,0]^2) )
    
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    
    # Two possible solutions (singularities when sy ≈ 0)
    singular = sy < 1e-10
    
    if not singular:
        # Normal case
        rx = np.arctan2( R[2,1],  R[2,2] )   # roll
        ry = np.arctan2(-R[2,0],  sy       )   # pitch
        rz = np.arctan2( R[1,0],  R[0,0] )   # yaw
    else:
        # Gimbal lock - pitch ≈ ±90°
        # We usually fix one angle (convention dependent)
        # Here we set rz = 0 (common choice)
        rx = np.arctan2(-R[1,2], R[1,1])
        ry = np.arctan2(-R[2,0],  sy)   # will be ≈ ±π/2
        rz = 0.0
    
    # Translation part
    tx, ty, tz = t
    
    return np.array([rx, ry, rz, tx, ty, tz])


def euler_xyz_to_rotation(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    
    Rx = np.array([[1,0,0], [0,cx,-sx], [0,sx,cx]])
    Ry = np.array([[cy,0,sy], [0,1,0], [-sy,0,cy]])
    Rz = np.array([[cz,-sz,0], [sz,cz,0], [0,0,1]])
    
    return Rz @ Ry @ Rx   # intrinsic = multiply right to left


def write_tfm_file(patacs, save_folder, filename="transformation.tfm"):
    """
    Write a .tfm file containing:
    - 4x4 transformation matrix (patacs)
    - blank lines
    - Euler angles (XYZ123) + translation with comments

    Parameters:
    -----------
    patacs : np.ndarray (4,4)
        The 4x4 homogeneous transformation matrix
    save_folder : str
        Directory where the file should be saved
    filename : str, optional
        Name of the output file (default: 'PatCT2PC.tfm')
    """
    # Make sure it's a numpy array and 4x4
    patacs = np.asarray(patacs)
    if patacs.shape != (4, 4):
        raise ValueError("patacs must be a 4×4 matrix")

    # Full path
    full_path = os.path.join(save_folder, filename)

    # Get the 6-element vector [rx, ry, rz, tx, ty, tz]
    # (assuming you already have the function from before)
    angles = tf_matrix_to_euler_xyz_vector(patacs)

    # Open file in write mode
    with open(full_path, 'w', encoding='utf-8') as fid:
        # Write the 4×4 matrix (4 lines, space-separated)
        for row in patacs:
            fid.write(f"{row[0]:f} {row[1]:f} {row[2]:f} {row[3]:f}\n")

        # Two blank lines (like your \n\n)
        fid.write("\n\n")

        # Write the angles section
        fid.write("\n")
        fid.write("Units: mm\n")
        fid.write(f"# rotation x:   {angles[0]:10.6f}\n")
        fid.write(f"# rotation y:   {angles[1]:10.6f}\n")
        fid.write(f"# rotation z:   {angles[2]:10.6f}\n")
        fid.write(f"# translation x: {angles[3]:10.6f}\n")
        fid.write(f"# translation y: {angles[4]:10.6f}\n")
        fid.write(f"# translation z: {angles[5]:10.6f}\n")

    print(f"File successfully written: {full_path}")


def create_motions():
    for subject in subjects:
        for case in cases:
            # ────────────────────────────────
            header = {}
            data_start_line = None
            lines = []

            # --------- Header -----------------
            with open(r'C:/temp/CM_8mmSHIM1.trc', 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    line = line.rstrip('\n\r')  # remove trailing newline
                    lines.append(line)
                    
                    # Skip empty lines
                    if not line.strip():
                        continue
                        
                    # Look for known .trc header keywords
                    if 'DataRate' in line or 'CameraRate' in line:
                        if '=' in line:
                            key, value = line.split('=', 1)
                            header[key.strip()] = value.strip()
                        else:
                            print(f"Skipping line without = : {line}")
                        
                    elif line.startswith('Frame#'):
                        # This is usually the column header line
                        columns = line.split()
                        data_markername_line = i # Starts with Frame#
                        data_start_line = i + 1   # The line with X1 Y1 Z1 ...
                        data_numeric_line = i + 2 # This line is most likely empty but is
                                                    # where the numeric data starts right after
                    else:
                        continue
            
            marker_header = lines[data_markername_line].split()
            xyz_header = lines[data_start_line].split()
            header = []
            header.append(marker_header[0]); header.append(marker_header[1])
            for markername in marker_header[2:]:
                for xyz_name in ['X','Y','Z']:
                    header.append(markername+'_' + xyz_name)
                    
            
            
            # If we found the header row
            if data_start_line is not None:
                print(f"\nData starts at line {data_numeric_line + 1}")
                print("Columns: which are the Frame #, Time, and Marker Names", columns)
                
                # Now read the actual data lines
                data_lines = [] # They will be saved in as a list of strings of the data e.g. ['123.456',...]
                data_numeric = [] # They will be saved as numeric data e.g. [123.456,...]
                with open(r'C:/temp/CM_8mmSHIM1.trc', 'r', encoding='utf-8') as f:
                    for _ in range(data_numeric_line): # Skipping the header lines
                        next(f) # next lines
                    for line in f: # going over the lines that contant numeric data
                        if line.strip():
                            values = line.split()          # default: any whitespace
                            numeric_row = [float(x) for x in values] # Converting to numeric
                            if len(values) >= 2:           # at least Frame + Time
                                data_lines.append(values)
                                data_numeric.append(numeric_row)
                
                print(f"Read {len(data_lines)} data rows")
                print("Example first row:", data_lines[0] if data_lines else "No data")
            else:
                print("Could not find 'Frame #' header line")
            
            # ────────────────────────────────────────────────
            # data_numeric = list of lists of floats
            # marker_header = list like ['Frame#', 'Time', 'Marker1', 'Marker1', 'Marker1', 'Marker2', ...]
            # xyz_header    = list like ['Frame#', 'Time', 'X1', 'Y1', 'Z1', 'X2', 'Y2', 'Z2', ...]

            # Most Motion Analysis .trc files use this pattern:
            #   Line N-1:   Frame#  Time   MarkerA  MarkerA  MarkerA  MarkerB ...
            #   Line N:     Frame#  Time   X1       Y1       Z1       X2      Y2      Z2   ...

            # So we use xyz_header as column names (it's usually more useful)
            # num_columns = len(data_numeric[0])
            # Create DataFrame directly from your numeric data
            df = pd.DataFrame(
                data_numeric,
                columns = header   # trim if extra columns detected
            )
            df = df.drop('Frame#', axis=1)
            
            output_csv = 'C:/temp/'+subject+'_markers.csv'
            df.to_csv(output_csv, index=False)


            # Plotting some data
            # Which markers do you want to plot?
            markers_to_plot = ['F1', 'F2', 'F3', 'F4', 'T1', 'T2']   # ← change this list

            # Create a figure with 6 subplots (3 rows × 2 columns)
            fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12, 8), sharex=True)

            # Flatten the 2D array of axes for easier iteration
            axes = axes.flatten()

            # Plot each marker in its own subplot
            for i, marker in enumerate(markers_to_plot):
                if f'{marker}_X' not in df.columns:
                    print(f"Warning: Marker {marker} not found in DataFrame")
                    continue
                
                ax = axes[i]
                
                ax.plot(df['Time'], df[f'{marker}_X'], label=f'{marker}_X', color='blue', lw=1.2)
                ax.plot(df['Time'], df[f'{marker}_Y'], label=f'{marker}_Y', color='green', lw=1.2)
                ax.plot(df['Time'], df[f'{marker}_Z'], label=f'{marker}_Z', color='red',   lw=1.2)
                
                ax.set_title(f'Marker: {marker}')
                ax.set_ylabel('Position (mm)')
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.legend(loc='upper right', fontsize=9)

            # Only show x-label on the bottom row
            for ax in axes[-2:]:
                ax.set_xlabel('Time (seconds)')

            # Adjust layout and add a main title
            fig.suptitle('Six Markers – X, Y, Z Coordinates vs Time\n(CM_8mmSHIM1.trc)', fontsize=14)
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # make room for suptitle
            plt.show()

        
        
def import_bonygeometries():
    study_db = double_bs(study)
    
    for subject in subjects:
        model_name = 'TKA_Pilot'
        for case in cases:
            print(f"Processing: {subject} - {case}")
            
            # ── 1. Generate .cmd file ──────────────────────────────────────
            cmd_dir = os.path.join(
                study, "Data_Reduced", "Subjects", subject, case, "Macros and CMD"
            )
            os.makedirs(cmd_dir, exist_ok=True)
            
            cmd_filename = os.path.join(cmd_dir, f"{subject}_sim_.cmd")

            with open(cmd_filename, 'w', encoding='utf-8') as fid:
                # Read binary model
                fid.write('! ----- 1. Units and Coordinates ----- !\n')
                fid.write('!    Default Units for Model\n')
                fid.write('defaults units &\n')           # Set the default units of the model
                fid.write('     length = mm &\n')
                fid.write('     angle = deg &\n')
                fid.write('     force = newton &\n')
                fid.write('     mass = kg &\n')
                fid.write('     time = sec\n')
                fid.write('!\n')
                
                
                fid.write('defaults units &\n')           # Set the coordinate system of the model
                fid.write('     coordinate_system_type = cartesian &\n')
                fid.write('     orientation_type = body123\n')
                fid.write('!\n')
                
                # Create the model - using f-string (recommended in modern Python)
                fid.write(f'model create model="{model_name}"\n')
                fid.write('!\n')
                
                # Set default coordinate system to ground
                fid.write(f'defaults coordinate_system default_coordinate_system = .{model_name}.ground\n')
                fid.write('!\n')

                fid.write('! ----- 2. Create Parts (Bones and markers)----- !\n')
                BONES = ['Fem','Tib','Pat']
                for BONE in BONES:
                    fid.write(f'part create rigid_body name_and_position  part_name = .{model_name}.{BONE}  &\n')
                    fid.write(f'    ground_part = no  & \n')
                    fid.write(f'    planar = no  &      \n')
                    fid.write(f'    planar_axes = xy  & \n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0\n')
                    fid.write('!\n')
                MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']
                for MARKER in MARKERS:
                    fid.write(f'part create rigid_body name_and_position  part_name = .{model_name}.{MARKER}  &\n')
                    fid.write(f'    ground_part = no  & \n')
                    fid.write(f'    planar = no  &      \n')
                    fid.write(f'    planar_axes = xy  & \n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0\n')
                    fid.write('!\n')


                geom_densities = ['Bone','Small']
                densities = [0.000004,0.001]
                for iGeomDens, iDens in zip(geom_densities,densities):
                    fid.write(f'variable create variable_name=.{model_name}.DV_{iGeomDens}_Density &\n')
                    fid.write(f'    real={iDens} &\n')
                    fid.write(f'    units = no_units\n')
                    fid.write('!\n')

                fid.write('! ----- Assigning density to parts----- !\n')
                for BONE in BONES:
                    fid.write(f'part modify rigid mass_properties   &\n')
                    fid.write(f'    part_name = .{model_name}.{BONE}  & \n')
                    fid.write(f'    density = ( DV_Bone_Density )       \n')
                    fid.write('!\n')
                for MARKER in MARKERS:
                    fid.write(f'part modify rigid mass_properties   &\n')
                    fid.write(f'    part_name = .{model_name}.{MARKER}  & \n')
                    fid.write(f'    density = ( DV_Small_Density )       \n')
                    fid.write('!\n')

                fid.write('! ----- Importing the .stl----- !\n')
                for BONE in BONES:
                    # study_slashed = study.replace(r"\",'/')
                    stl_file = f'{study}/Data_Reduced/Subjects/{subject}/{case}/model_inputs/Geometries/'+ BONE + '.stl'
                    stl_file.replace('\\','/')
                    fid.write(f'file stereo read           &\n')
                    fid.write(f'    file_name = "{stl_file}"   &\n')
                    fid.write(f'    part_name = .{BONE}   &\n')
                    fid.write(f'    scale = 1.0  &\n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0  &\n')
                    fid.write(f'    relative_to = {model_name}\n')
                    fid.write('!\n')
                fid.write('! ----- Exporting as binary parasolids (xmt_bin) ----- !\n')
                for BONE in BONES:
                    parasolid_file = f'{study}/Data_Reduced/Subjects/{subject}/{case}/model_inputs/Geometries/'+ BONE
                    parasolid_file.replace('\\','/')
                    fid.write(f'file parasolid write           &\n')
                    fid.write(f'    file_name = "{parasolid_file}"  &\n')
                    fid.write(f'    type = BINARY  &    \n')
                    fid.write(f'    part_name = .{model_name}.{BONE}    \n')
                    fid.write('!\n')
                fid.write('! ----- Delete the STL Geometries ----- !\n')
                for BONE in BONES:
                    fid.write(f'group modify group=SELECT_LIST obj=.{model_name}.{BONE}.wrap expand_groups=no   \n')
                    fid.write(f'mdi delete_macro    \n')
                    fid.write('!\n')
                fid.write('! ----- Import Parasolids ----- !\n')
                for BONE in BONES:
                    parasolid_file = f'{study}/Data_Reduced/Subjects/{subject}/{case}/model_inputs/Geometries/'+ BONE
                    parasolid_file.replace('\\','/')
                    fid.write(f'file parasolid read           &\n')
                    fid.write(f'    file_name = "{parasolid_file}"  &\n')
                    fid.write(f'    type = BINARY  &    \n')
                    fid.write(f'    part_name = .{model_name}.{BONE}    &\n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0    &\n')
                    fid.write(f'    explode_assemblies = no    \n')
                    fid.write('!\n')
                fid.write('! ----- Move Geometries to Build Position ----- !\n')
            # Write output binary
                output_bin_name = f"{model_name}_C1"
                fid.write(f'file bin write file="C:\\\\temp\\\\{output_bin_name}.bin" \n!\n!\n')
                # fid.write(f'file bin write file="{study_db}\\\\'
                #           f'Data_Reduced\\\\Subjects\\\\{subject}\\\\{case}\\\\'
                #           f'bin_models\\\\{output_bin_name}.bin" \n!\n!\n')
                
                # Finish
                fid.write('quit conf=no\n')
                fid.write('!\n!\n')
                # exit(1)
            print(f"   → Created CMD: {cmd_filename}")

            # ── 2. Run Adams batch simulation ──────────────────────────────
            if info["batch"]:
                # Change to the Macros and CMD directory
                os.chdir(cmd_dir)
                
                # Optional: clean old aview files (Windows)
                try:
                    subprocess.run('del *aview*', shell=True, check=False)
                except:
                    pass
                
                # Build Adams command
                adams_cmd = [
                    adams_mdi_path,
                    "aview",
                    "ru-s",
                    "b",
                    f"{subject}_sim_.cmd"
                ]
                
                print(f"   → Running Adams: {' '.join(adams_cmd)}")
                
                # Run the command (you can capture output if needed)
                try:
                    result = subprocess.run(adams_cmd, shell=True, check=True,
                                          capture_output=True, text=True)
                    print("   → Adams finished (exit code 0)")
                    # Optional: print(result.stdout)
                except subprocess.CalledProcessError as e:
                    print("   → Adams ERROR!")
                    print(e.stderr)
                
                # Go back to code directory
                os.chdir(code_path)

    print("\nBatch processing completed.\n")

def create_markers():
    study_db = double_bs(study)
    
    for subject in subjects:
        model_name = 'TKA_Pilot'
        for case in cases:
            print(f"Processing: {subject} - {case}")
            
            # ── 1. Generate .cmd file ──────────────────────────────────────
            cmd_dir = os.path.join(
                study, "Data_Reduced", "Subjects", subject, case, "Macros and CMD"
            )
            os.makedirs(cmd_dir, exist_ok=True)
            
            cmd_filename = os.path.join(cmd_dir, f"{subject}_sim_.cmd")

            landmarks_dir = os.path.join(study, 'Data_Raw', 'Subjects' , subject, case, 'CT-Data', 'Geometries')
            landmrks_filename = os.path.join(landmarks_dir,subject + '_' + 'landmarkBook.xlsx')
            ct_data = pd.read_excel(landmrks_filename)

            # Femur Transformation Matrix
            MARKERS_F = ['F1','F2','F3']
            ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS_F)]
            F_CTs = []
            for _, row in ct_data_markerset.iterrows():
                x = row['X (mm)']
                y = row['Y (mm)']
                z = row['Z (mm)']
                F_CTs.append([x, y, z])
            # Tibia Transformation Matrix
            MARKERS_T = ['T1','T2','T3']
            ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS_T)]
            T_CTs = []
            for _, row in ct_data_markerset.iterrows():
                x = row['X (mm)']
                y = row['Y (mm)']
                z = row['Z (mm)']
                T_CTs.append([x, y, z])
            # Patella Transformation Matrix
            MARKERS_P = ['P1','P2','P3']
            ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS_P)]
            P_CTs = []
            for _, row in ct_data_markerset.iterrows():
                x = row['X (mm)']
                y = row['Y (mm)']
                z = row['Z (mm)']
                P_CTs.append([x, y, z])
            
            R_F2CT = define_coordinate_system(F_CTs[0],F_CTs[1],F_CTs[2]) #CT = R_F2CT * F
            R_T2CT = define_coordinate_system(T_CTs[0],T_CTs[1],T_CTs[2])
            R_P2CT = define_coordinate_system(P_CTs[0],P_CTs[1],P_CTs[2])
            # Check transformation:
            print(R_F2CT@[0,0,0,1])
            print(F_CTs[0])
            

            

            output_csv = 'C:/temp/'+subject+'_markers.csv'
            mocap_data = pd.read_csv(output_csv)
            
            R_P2MC = define_coordinate_system(   [mocap_data['P1_X'][0],mocap_data['P1_Y'][0],mocap_data['P1_Z'][0]],
                                                 [mocap_data['P2_X'][0],mocap_data['P2_Y'][0],mocap_data['P2_Z'][0]],
                                                 [mocap_data['P3_X'][0],mocap_data['P3_Y'][0],mocap_data['P3_Z'][0]])
            R_F2MC = define_coordinate_system(   [mocap_data['F1_X'][0],mocap_data['F1_Y'][0],mocap_data['F1_Z'][0]],
                                                 [mocap_data['F2_X'][0],mocap_data['F2_Y'][0],mocap_data['F2_Z'][0]],
                                                 [mocap_data['F3_X'][0],mocap_data['F3_Y'][0],mocap_data['F3_Z'][0]])
            R_T2MC = define_coordinate_system(   [mocap_data['T1_X'][0],mocap_data['T1_Y'][0],mocap_data['T1_Z'][0]],
                                                 [mocap_data['T2_X'][0],mocap_data['T2_Y'][0],mocap_data['T2_Z'][0]],
                                                 [mocap_data['T3_X'][0],mocap_data['T3_Y'][0],mocap_data['T3_Z'][0]])
            # Check transformation:
            print(R_F2MC@[0,0,0,1])
            print(np.array([mocap_data['F1_X'][0],mocap_data['F1_Y'][0],mocap_data['F1_Z'][0]]))

            
            # An example for transformation check
            # ---------------- Start ---------------------
            R_example = np.array([
                [ 0.866, -0.5,   0.1   ],
                [ 0.5,    0.866, 0.2   ],
                [ 0.2,     0.3,    1.   ]
            ])
            print(R_example[0,2])
            t_example = np.array([10., 20., 30.])
            
            T = np.eye(4)
            T[:3,:3] = R_example
            T[:3,3]  = t_example
            
            print("Input transformation matrix:")
            print(np.round(T, 4))
            print()
            
            vec = tf_matrix_to_euler_xyz_vector(T)
            
            print("Result [rx, ry, rz, tx, ty, tz] (radians):")
            print(np.round(vec, 6))
            
            print("\nIn degrees:")
            print(np.round(np.degrees(vec[:3]), 3), "   ", vec[3:])
            
            # ---------------- End ---------------------
            
            write_tfm_file(R_F2MC @ np.linalg.inv(R_F2CT) , 'C:/temp', 'F_CT2MC.tfm')
            write_tfm_file(R_T2MC @ np.linalg.inv(R_T2CT) , 'C:/temp', 'T_CT2MC.tfm')
            write_tfm_file(R_P2MC @ np.linalg.inv(R_P2CT) , 'C:/temp', 'P_CT2MC.tfm')
            R_F_CT2MC = R_F2MC @ np.linalg.inv(R_F2CT)
            R_T_CT2MC = R_T2MC @ np.linalg.inv(R_T2CT)
            R_P_CT2MC = R_P2MC @ np.linalg.inv(R_P2CT)
            R_F_MC2CT = np.linalg.inv(R_F_CT2MC)
            R_T_MC2CT = np.linalg.inv(R_T_CT2MC)
            R_P_MC2CT = np.linalg.inv(R_P_CT2MC)

            
            
            with open(cmd_filename, 'w', encoding='utf-8') as fid:
                
                # Read binary model
                input_bin_name = f"{model_name}_C1"
                fid.write(f'file bin read file="C:\\\\temp\\\\{input_bin_name}.bin" \n!\n!\n')
                BONES = ['Fem','Tib','Pat']
                for BONE in BONES:
                    if BONE == 'Fems':
                        vec = tf_matrix_to_euler_xyz_vector(R_F_CT2MC)
                    elif BONE == 'Tibs':
                        vec = tf_matrix_to_euler_xyz_vector(R_T_CT2MC)
                    elif BONE == 'Pats':
                        vec = tf_matrix_to_euler_xyz_vector(R_P_CT2MC)
                    else:
                        vec = np.array([0.0 for izero in range(6)])
                    fid.write(f'move object geometry = {BONE}.wrap &\n')
                    fid.write(f'    c1={vec[3]} &\n')
                    fid.write(f'    c2={vec[4]} &\n')
                    fid.write(f'    c3={vec[5]} &\n')
                    fid.write(f'    a1={np.degrees(vec[0])} &\n')
                    fid.write(f'    a2={np.degrees(vec[1])} &\n')
                    fid.write(f'    a3={np.degrees(vec[2])}  \n')
                    # fid.write(f'    a1=0.0 &\n')
                    # fid.write(f'    a2=0.0 &\n')
                    # fid.write(f'    a3=0.0  \n')
                    fid.write('!\n')
                fid.write('! ----- Assign Unique names to Geometries ----- !\n')
                for iBONE, BONE in enumerate(BONES):
                    fid.write(f'entity modify entity = .{model_name}.{BONE}.wrap new = .{model_name}.{BONE}.SOLID{str(iBONE+1)}   \n')
                fid.write('view man mod render=sshaded! \n')
                

                # fid.write(f'entity attr entity_name=.{model_name}.gravity active=off dependents_active=off \n')
                fid.write('!\n')
                fid.write('!\n')

                # Iterate over each row and print the feature with its coordinates
                MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']
                BONES = ['Fem','Tib','Pat']
                ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS)]
                for _, row in ct_data_markerset.iterrows():
                    x = row['X (mm)']
                    y = row['Y (mm)']
                    z = row['Z (mm)']
                    body = row['Body']
                    fid.write(f'marker create marker=.{model_name}.{body}.Center    &\n')
                    fid.write(f'    location = {x}, {y}, {z}    &\n')
                    fid.write(f'    orientation = 0, 0, 0    \n')

                ct_data_bonylandmarks = ct_data[ct_data['Body'].isin(BONES)]
                for _, row in ct_data_bonylandmarks.iterrows():
                    feature = row['feature']
                    x = row['X (mm)']
                    y = row['Y (mm)']
                    z = row['Z (mm)']
                    body = row['Body']
                    fid.write(f'marker create marker=.{model_name}.{body}.{feature}    &\n')
                    fid.write(f'    location = {x}, {y}, {z}    &\n')
                    fid.write(f'    orientation = 0, 0, 0    \n')

                for MARKER in MARKERS:
                    radius_mm = 3.2          # base radius value in mm
                    diameter  = 2 * radius_mm   # because it's written as 2*(3.2mm)
                    fid.write(f'geometry create shape ellipsoid &\n')
                    fid.write(f'    ellipsoid_name=.{model_name}.{MARKER}.{MARKER}_Elips &\n')
                    fid.write(f'    x_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    y_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    z_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    center_marker=.{model_name}.{MARKER}.Center  \n')
                    fid.write('!\n')


                stiffness_value = 50
                damping_value   = 10
                fid.write(f'variable create variable_name=.{model_name}.Bushing_Stiffness &\n')
                fid.write(f'      real=  {stiffness_value} &\n')
                fid.write(f'      units=no_units    \n')
                fid.write(f'!\n')

                fid.write(f'variable create variable_name=.{model_name}.Bushing_Damping &\n')
                fid.write(f'      real= {damping_value}  &\n')
                fid.write(f'      units=no_units    \n')
                fid.write(f'!\n')


                # # Bushing Elements
                # for BONE in BONES:
                #     for MARKER in MARKERS:
                #         fid.write(f'marker create marker=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                #         fid.write(f'    location=(LOC_RELATIVE_TO({0,0,0}, .{model_name}.{MARKER}.Center)) &\n')
                #         fid.write('    orientation=0.0, 0.0, 0.0\n')
                #         fid.write('!\n')
                # Define the bone groups based on the first letter
                marker_to_bone = {
                    'F': 'Fem',
                    'T': 'Tib',
                    'P': 'Pat'
                }

                BUSHINGS = []
                for MARKER in MARKERS:
                    first_letter = marker_to_bone.get(MARKER[0].upper())          # 'F', 'T', or 'P'
                    BONE = (first_letter)
                    fid.write(f'marker create marker=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                    fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{model_name}.{MARKER}.Center)) &\n')
                    fid.write('     orientation=0.0, 0.0, 0.0\n')
                    fid.write('!\n')
                    fid.write(f'force create element_like bushing &\n')
                    fid.write(f'      bushing_name=.{model_name}.BUSHING_{BONE}_{MARKER} &\n')
                    fid.write(f'      i_marker_name=.{model_name}.{MARKER}.Center &\n')
                    fid.write(f'      j_marker_name=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                    fid.write(f'      stiffness=(Bushing_Stiffness), (Bushing_Stiffness), (Bushing_Stiffness) &\n')
                    fid.write(f'      damping=(Bushing_Damping), (Bushing_Damping), (Bushing_Damping) &\n')
                    fid.write(f'      tstiffness=0,0,0 &\n')
                    fid.write(f'      tdamping=0,0,0\n')
                    fid.write('!\n')


                

                
                
                output_csv = 'C:/temp/'+subject+'_markers.csv'
                fid.write(f'file testdata read splines &\n')
                fid.write(f'          use_file_column_labels = yes &\n')
                fid.write(f'          independent_column_index = 1 &\n')
                fid.write(f'          file_name = "{output_csv}" &\n')
                fid.write(f'          model_name = .{model_name} &\n')
                fid.write(f'          units = mm\n')
                fid.write('!\n')
                
                for MARKER in MARKERS:
                    fid.write(f'marker create marker=.{model_name}.ground.{MARKER}_MOTION &\n')
                    fid.write(f'    location= 0.0, 0.0, 0.0 &\n')
                    fid.write(f'     orientation=0.0, 0.0, 0.0\n')
                    fid.write(f'!\n')
                    fid.write(f'marker create marker=.{model_name}.{MARKER}.{MARKER}_MOTION &\n')
                    fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{model_name}.{MARKER}.Center)) &\n')
                    fid.write(f'     orientation=0.0, 0.0, 0.0\n')
                    fid.write(f'!\n')
                    coordinates = ['X','Y','Z']
                    for coord in coordinates:
                        fid.write(f'constraint create motion_generator &\n')
                        fid.write(f'           motion_name=.{model_name}.{MARKER}_MOTION_{coord}  &\n')
                        fid.write(f'           i_marker_name=.{model_name}.{MARKER}.{MARKER}_MOTION &\n')
                        fid.write(f'           j_marker_name=.{model_name}.ground.{MARKER}_MOTION &\n')
                        fid.write(f'           axis={coord} &\n')
                        fid.write(f'           time_derivative=displacement &\n')
                        fid.write(f'           function="CUBSPL(time,0, {MARKER}_{coord}, 0)"\n')
                        fid.write(f'!\n')

                
                 
                # Write output binary
                output_bin_name = f"{model_name}_C2"
                fid.write(f'file bin write file="C:\\\\temp\\\\{output_bin_name}.bin" \n!\n!\n')
                # fid.write(f'file bin write file="{study_db}\\\\'
                #           f'Data_Reduced\\\\Subjects\\\\{subject}\\\\{case}\\\\'
                #           f'bin_models\\\\{output_bin_name}.bin" \n!\n!\n')
                
                # Finish
                fid.write('quit conf=no\n')
                fid.write('!\n!\n')
                # exit(1)
            print(f"   → Created CMD: {cmd_filename}")
            # ── 2. Run Adams batch simulation ──────────────────────────────
            if info["batch"]:
                # Change to the Macros and CMD directory
                os.chdir(cmd_dir)
                
                # Optional: clean old aview files (Windows)
                try:
                    subprocess.run('del *aview*', shell=True, check=False)
                except:
                    pass
                
                # Build Adams command
                adams_cmd = [
                    adams_mdi_path,
                    "aview",
                    "ru-s",
                    "b",
                    f"{subject}_sim_.cmd"
                ]
                
                print(f"   → Running Adams: {' '.join(adams_cmd)}")
                
                # Run the command (you can capture output if needed)
                try:
                    result = subprocess.run(adams_cmd, shell=True, check=True,
                                          capture_output=True, text=True)
                    print("   → Adams finished (exit code 0)")
                    # Optional: print(result.stdout)
                except subprocess.CalledProcessError as e:
                    print("   → Adams ERROR!")
                    print(e.stderr)
                
                # Go back to code directory
                os.chdir(code_path)

    print("\nBatch processing completed.\n")


# ── Main ───────────────────────────────────────────────────────────────────────
def import_bonygeometries_1():
    study_db = double_bs(study)
    
    for subject in subjects:
        model_name = 'TKA_Pilot'
        for case in cases:
            print(f"Processing: {subject} - {case}")
            
            # ── 1. Generate .cmd file ──────────────────────────────────────
            cmd_dir = os.path.join(
                study, "Data_Reduced", "Subjects", subject, case, "Macros and CMD"
            )
            os.makedirs(cmd_dir, exist_ok=True)
            
            cmd_filename = os.path.join(cmd_dir, f"{subject}_sim_.cmd")

            landmarks_dir = os.path.join(study, 'Data_Raw', 'Subjects' , subject, case, 'CT-Data', 'Geometries')
            landmrks_filename = os.path.join(landmarks_dir,subject + '_' + 'landmarkBook.xlsx')
            ct_data = pd.read_excel(landmrks_filename)
            # Iterate over each row and print the feature with its coordinates

            # Femur Transformation Matrix
            MARKERS_F = ['F1','F2','F3']
            ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS_F)]
            F_CTs = []
            for _, row in ct_data_markerset.iterrows():
                x = row['X (mm)']
                y = row['Y (mm)']
                z = row['Z (mm)']
                F_CTs.append([x, y, z])
            # Tibia Transformation Matrix
            MARKERS_T = ['T1','T2','T3']
            ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS_T)]
            T_CTs = []
            for _, row in ct_data_markerset.iterrows():
                x = row['X (mm)']
                y = row['Y (mm)']
                z = row['Z (mm)']
                T_CTs.append([x, y, z])
            # Patella Transformation Matrix
            MARKERS_P = ['P1','P2','P3']
            ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS_P)]
            P_CTs = []
            for _, row in ct_data_markerset.iterrows():
                x = row['X (mm)']
                y = row['Y (mm)']
                z = row['Z (mm)']
                P_CTs.append([x, y, z])
            
            R_F2CT = define_coordinate_system(F_CTs[0],F_CTs[1],F_CTs[2]) #CT = R_F2CT * F
            R_T2CT = define_coordinate_system(T_CTs[0],T_CTs[1],T_CTs[2])
            R_P2CT = define_coordinate_system(P_CTs[0],P_CTs[1],P_CTs[2])
            # Check transformation:
            print(R_F2CT@[0,0,0,1])
            print(F_CTs[0])
            

            

            output_csv = 'C:/temp/'+subject+'_markers.csv'
            mocap_data = pd.read_csv(output_csv)
            
            R_P2MC = define_coordinate_system(   [mocap_data['P1_X'][0],mocap_data['P1_Y'][0],mocap_data['P1_Z'][0]],
                                                 [mocap_data['P2_X'][0],mocap_data['P2_Y'][0],mocap_data['P2_Z'][0]],
                                                 [mocap_data['P3_X'][0],mocap_data['P3_Y'][0],mocap_data['P3_Z'][0]])
            R_F2MC = define_coordinate_system(   [mocap_data['F1_X'][0],mocap_data['F1_Y'][0],mocap_data['F1_Z'][0]],
                                                 [mocap_data['F2_X'][0],mocap_data['F2_Y'][0],mocap_data['F2_Z'][0]],
                                                 [mocap_data['F3_X'][0],mocap_data['F3_Y'][0],mocap_data['F3_Z'][0]])
            R_T2MC = define_coordinate_system(   [mocap_data['T1_X'][0],mocap_data['T1_Y'][0],mocap_data['T1_Z'][0]],
                                                 [mocap_data['T2_X'][0],mocap_data['T2_Y'][0],mocap_data['T2_Z'][0]],
                                                 [mocap_data['T3_X'][0],mocap_data['T3_Y'][0],mocap_data['T3_Z'][0]])
            # Check transformation:
            print(R_F2MC@[0,0,0,1])
            print(np.array([mocap_data['F1_X'][0],mocap_data['F1_Y'][0],mocap_data['F1_Z'][0]]))
            
            # An example for transformation check
            # ---------------- Start ---------------------
            R_example = np.array([
                [ 0.866, -0.5,   0.   ],
                [ 0.5,    0.866, 0.   ],
                [ 0.,     0.,    1.   ]
            ])
            
            t_example = np.array([10., 20., 30.])
            
            T = np.eye(4)
            T[:3,:3] = R_example
            T[:3,3]  = t_example
            
            print("Input transformation matrix:")
            print(np.round(T, 4))
            print()
            
            vec = tf_matrix_to_euler_xyz_vector(T)
            
            print("Result [rx, ry, rz, tx, ty, tz] (radians):")
            print(np.round(vec, 6))
            
            print("\nIn degrees:")
            print(np.round(np.degrees(vec[:3]), 3), "   ", vec[3:])

            # ---------------- End ---------------------
            
            write_tfm_file(R_F2MC @ np.linalg.inv(R_F2CT) , 'C:/temp', 'F_CT2MC.tfm')
            write_tfm_file(R_T2MC @ np.linalg.inv(R_T2CT) , 'C:/temp', 'T_CT2MC.tfm')
            write_tfm_file(R_P2MC @ np.linalg.inv(R_P2CT) , 'C:/temp', 'P_CT2MC.tfm')
            R_F_CT2MC = R_F2MC @ np.linalg.inv(R_F2CT)
            R_T_CT2MC = R_T2MC @ np.linalg.inv(R_T2CT)
            R_P_CT2MC = R_P2MC @ np.linalg.inv(R_P2CT)
            R_F_MC2CT = np.linalg.inv(R_F_CT2MC)
            R_T_MC2CT = np.linalg.inv(R_T_CT2MC)
            R_P_MC2CT = np.linalg.inv(R_P_CT2MC)

            
            
            with open(cmd_filename, 'w', encoding='utf-8') as fid:
                # Read binary model
                fid.write('! ----- 1. Units and Coordinates ----- !\n')
                fid.write('!    Default Units for Model\n')
                fid.write('defaults units &\n')           # Set the default units of the model
                fid.write('     length = mm &\n')
                fid.write('     angle = deg &\n')
                fid.write('     force = newton &\n')
                fid.write('     mass = kg &\n')
                fid.write('     time = sec\n')
                fid.write('!\n')
                
                
                fid.write('defaults units &\n')           # Set the coordinate system of the model
                fid.write('     coordinate_system_type = cartesian &\n')
                fid.write('     orientation_type = body123\n')
                fid.write('!\n')
                
                # Create the model - using f-string (recommended in modern Python)
                fid.write(f'model create model="{model_name}"\n')
                fid.write('!\n')
                
                # Set default coordinate system to ground
                fid.write(f'defaults coordinate_system default_coordinate_system = .{model_name}.ground\n')
                fid.write('!\n')

                fid.write('! ----- 2. Create Parts (Bones and markers)----- !\n')
                BONES = ['Fem','Tib','Pat']
                for BONE in BONES:
                    fid.write(f'part create rigid_body name_and_position  part_name = .{model_name}.{BONE}  &\n')
                    fid.write(f'    ground_part = no  & \n')
                    fid.write(f'    planar = no  &      \n')
                    fid.write(f'    planar_axes = xy  & \n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0\n')
                    fid.write('!\n')
                MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']
                for MARKER in MARKERS:
                    fid.write(f'part create rigid_body name_and_position  part_name = .{model_name}.{MARKER}  &\n')
                    fid.write(f'    ground_part = no  & \n')
                    fid.write(f'    planar = no  &      \n')
                    fid.write(f'    planar_axes = xy  & \n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0\n')
                    fid.write('!\n')


                geom_densities = ['Bone','Small']
                densities = [0.000004,0.001]
                for iGeomDens, iDens in zip(geom_densities,densities):
                    fid.write(f'variable create variable_name=.{model_name}.DV_{iGeomDens}_Density &\n')
                    fid.write(f'    real={iDens} &\n')
                    fid.write(f'    units = no_units\n')
                    fid.write('!\n')

                fid.write('! ----- Assigning density to parts----- !\n')
                for BONE in BONES:
                    fid.write(f'part modify rigid mass_properties   &\n')
                    fid.write(f'    part_name = .{model_name}.{BONE}  & \n')
                    fid.write(f'    density = ( DV_Bone_Density )       \n')
                    fid.write('!\n')
                for MARKER in MARKERS:
                    fid.write(f'part modify rigid mass_properties   &\n')
                    fid.write(f'    part_name = .{model_name}.{MARKER}  & \n')
                    fid.write(f'    density = ( DV_Small_Density )       \n')
                    fid.write('!\n')

                fid.write('! ----- Importing the .stl----- !\n')
                for BONE in BONES:
                    # study_slashed = study.replace(r"\",'/')
                    stl_file = f'{study}/Data_Reduced/Subjects/{subject}/{case}/model_inputs/Geometries/'+ BONE + '.stl'
                    stl_file.replace('\\','/')
                    fid.write(f'file stereo read           &\n')
                    fid.write(f'    file_name = "{stl_file}"   &\n')
                    fid.write(f'    part_name = .{BONE}   &\n')
                    fid.write(f'    scale = 1.0  &\n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0  &\n')
                    fid.write(f'    relative_to = {model_name}\n')
                    fid.write('!\n')
                fid.write('! ----- Exporting as binary parasolids (xmt_bin) ----- !\n')
                for BONE in BONES:
                    parasolid_file = f'{study}/Data_Reduced/Subjects/{subject}/{case}/model_inputs/Geometries/'+ BONE
                    parasolid_file.replace('\\','/')
                    fid.write(f'file parasolid write           &\n')
                    fid.write(f'    file_name = "{parasolid_file}"  &\n')
                    fid.write(f'    type = BINARY  &    \n')
                    fid.write(f'    part_name = .{model_name}.{BONE}    \n')
                    fid.write('!\n')
                fid.write('! ----- Delete the STL Geometries ----- !\n')
                for BONE in BONES:
                    fid.write(f'group modify group=SELECT_LIST obj=.{model_name}.{BONE}.wrap expand_groups=no   \n')
                    fid.write(f'mdi delete_macro    \n')
                    fid.write('!\n')
                fid.write('! ----- Import Parasolids ----- !\n')
                for BONE in BONES:
                    parasolid_file = f'{study}/Data_Reduced/Subjects/{subject}/{case}/model_inputs/Geometries/'+ BONE
                    parasolid_file.replace('\\','/')
                    fid.write(f'file parasolid read           &\n')
                    fid.write(f'    file_name = "{parasolid_file}"  &\n')
                    fid.write(f'    type = BINARY  &    \n')
                    fid.write(f'    part_name = .{model_name}.{BONE}    &\n')
                    fid.write(f'    orientation = 0.0, 0.0, 0.0    &\n')
                    fid.write(f'    explode_assemblies = no    \n')
                    fid.write('!\n')
                fid.write('! ----- Move Geometries to Build Position ----- !\n')

                for BONE in BONES:
                    if BONE == 'Fem':
                        vec = tf_matrix_to_euler_xyz_vector(R_F_MC2CT)
                    elif BONE == 'Tib':
                        vec = tf_matrix_to_euler_xyz_vector(R_T_MC2CT)
                    elif BONE == 'Pat':
                        vec = tf_matrix_to_euler_xyz_vector(R_P_MC2CT)
                    else:
                        vec = np.array([0.0 for izero in range(6)])
                    fid.write(f'move object geometry = {BONE}.wrap &\n')
                    fid.write(f'    c1={vec[0]} &\n')
                    fid.write(f'    c2={vec[1]} &\n')
                    fid.write(f'    c3={vec[2]} &\n')
                    fid.write(f'    a1={vec[3]} &\n')
                    fid.write(f'    a2={vec[4]} &\n')
                    fid.write(f'    a3={vec[5]}  \n')
                    fid.write('!\n')
                fid.write('! ----- Assign Unique names to Geometries ----- !\n')
                for iBONE, BONE in enumerate(BONES):
                    fid.write(f'entity modify entity = .{model_name}.{BONE}.wrap new = .{model_name}.{BONE}.SOLID{str(iBONE+1)}   \n')
                fid.write('view man mod render=sshaded! \n')
                

                fid.write(f'entity attr entity_name=.{model_name}.gravity active=off dependents_active=off \n')
                fid.write('!\n')
                fid.write('!\n')

                # Iterate over each row and print the feature with its coordinates
                MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']
                BONES = ['Fem','Tib','Pat']
                ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS)]
                for _, row in ct_data_markerset.iterrows():
                    x = row['X (mm)']
                    y = row['Y (mm)']
                    z = row['Z (mm)']
                    body = row['Body']
                    fid.write(f'marker create marker=.{model_name}.{body}.Center    &\n')
                    fid.write(f'    location = {x}, {y}, {z}    &\n')
                    fid.write(f'    orientation = 0, 0, 0    \n')

                ct_data_bonylandmarks = ct_data[ct_data['Body'].isin(BONES)]
                for _, row in ct_data_bonylandmarks.iterrows():
                    feature = row['feature']
                    x = row['X (mm)']
                    y = row['Y (mm)']
                    z = row['Z (mm)']
                    body = row['Body']
                    fid.write(f'marker create marker=.{model_name}.{body}.{feature}    &\n')
                    fid.write(f'    location = {x}, {y}, {z}    &\n')
                    fid.write(f'    orientation = 0, 0, 0    \n')

                for MARKER in MARKERS:
                    radius_mm = 3.2          # base radius value in mm
                    diameter  = 2 * radius_mm   # because it's written as 2*(3.2mm)
                    fid.write(f'geometry create shape ellipsoid &\n')
                    fid.write(f'    ellipsoid_name=.{model_name}.{MARKER}.{MARKER}_Elips &\n')
                    fid.write(f'    x_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    y_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    z_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    center_marker=.{model_name}.{MARKER}.Center  \n')
                    fid.write('!\n')


                stiffness_value = 50
                damping_value   = 10
                fid.write(f'variable create variable_name=.{model_name}.Bushing_Stiffness &\n')
                fid.write(f'      real=  {stiffness_value} &\n')
                fid.write(f'      units=no_units    \n')
                fid.write(f'!\n')

                fid.write(f'variable create variable_name=.{model_name}.Bushing_Damping &\n')
                fid.write(f'      real= {damping_value}  &\n')
                fid.write(f'      units=no_units    \n')
                fid.write(f'!\n')


                # # Bushing Elements
                # for BONE in BONES:
                #     for MARKER in MARKERS:
                #         fid.write(f'marker create marker=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                #         fid.write(f'    location=(LOC_RELATIVE_TO({0,0,0}, .{model_name}.{MARKER}.Center)) &\n')
                #         fid.write('    orientation=0.0, 0.0, 0.0\n')
                #         fid.write('!\n')
                # Define the bone groups based on the first letter
                marker_to_bone = {
                    'F': 'Fem',
                    'T': 'Tib',
                    'P': 'Pat'
                }

                BUSHINGS = []
                for MARKER in MARKERS:
                    first_letter = marker_to_bone.get(MARKER[0].upper())          # 'F', 'T', or 'P'
                    BONE = (first_letter)
                    fid.write(f'marker create marker=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                    fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{model_name}.{MARKER}.Center)) &\n')
                    fid.write('     orientation=0.0, 0.0, 0.0\n')
                    fid.write('!\n')
                    fid.write(f'force create element_like bushing &\n')
                    fid.write(f'      bushing_name=.{model_name}.BUSHING_{BONE}_{MARKER} &\n')
                    fid.write(f'      i_marker_name=.{model_name}.{MARKER}.Center &\n')
                    fid.write(f'      j_marker_name=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                    fid.write(f'      stiffness=(Bushing_Stiffness), (Bushing_Stiffness), (Bushing_Stiffness) &\n')
                    fid.write(f'      damping=(Bushing_Damping), (Bushing_Damping), (Bushing_Damping) &\n')
                    fid.write(f'      tstiffness=0,0,0 &\n')
                    fid.write(f'      tdamping=0,0,0\n')
                    fid.write('!\n')


                

                
                
                output_csv = 'C:/temp/'+subject+'_markers.csv'
                fid.write(f'file testdata read splines &\n')
                fid.write(f'          use_file_column_labels = yes &\n')
                fid.write(f'          independent_column_index = 1 &\n')
                fid.write(f'          file_name = "{output_csv}" &\n')
                fid.write(f'          model_name = .{model_name} &\n')
                fid.write(f'          units = mm\n')
                fid.write('!\n')
                
                for MARKER in MARKERS:
                    fid.write(f'marker create marker=.{model_name}.ground.{MARKER}_MOTION &\n')
                    fid.write(f'    location= 0.0, 0.0, 0.0 &\n')
                    fid.write(f'     orientation=0.0, 0.0, 0.0\n')
                    fid.write(f'!\n')
                    fid.write(f'marker create marker=.{model_name}.{MARKER}.{MARKER}_MOTION &\n')
                    fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{model_name}.{MARKER}.Center)) &\n')
                    fid.write(f'     orientation=0.0, 0.0, 0.0\n')
                    fid.write(f'!\n')
                    coordinates = ['X','Y','Z']
                    for coord in coordinates:
                        fid.write(f'constraint create motion_generator &\n')
                        fid.write(f'           motion_name=.{model_name}.{MARKER}_MOTION_{coord}  &\n')
                        fid.write(f'           i_marker_name=.{model_name}.{MARKER}.{MARKER}_MOTION &\n')
                        fid.write(f'           j_marker_name=.{model_name}.ground.{MARKER}_MOTION &\n')
                        fid.write(f'           axis={coord} &\n')
                        fid.write(f'           time_derivative=displacement &\n')
                        fid.write(f'           function="CUBSPL(time,0, {MARKER}_{coord}, 0)"\n')
                        fid.write(f'!\n')

                
                 
                # Write output binary
                output_bin_name = f"{model_name}{BIN_PREFIX_10}"
                fid.write(f'file bin write file="C:\\\\temp\\\\{output_bin_name}.bin" \n!\n!\n')
                # fid.write(f'file bin write file="{study_db}\\\\'
                #           f'Data_Reduced\\\\Subjects\\\\{subject}\\\\{case}\\\\'
                #           f'bin_models\\\\{output_bin_name}.bin" \n!\n!\n')
                
                # Finish
                fid.write('quit conf=no\n')
                fid.write('!\n!\n')
                # exit(1)
            print(f"   → Created CMD: {cmd_filename}")

            # ── 2. Run Adams batch simulation ──────────────────────────────
            if info["batch"]:
                # Change to the Macros and CMD directory
                os.chdir(cmd_dir)
                
                # Optional: clean old aview files (Windows)
                try:
                    subprocess.run('del *aview*', shell=True, check=False)
                except:
                    pass
                
                # Build Adams command
                adams_cmd = [
                    adams_mdi_path,
                    "aview",
                    "ru-s",
                    "b",
                    f"{subject}_sim_.cmd"
                ]
                
                print(f"   → Running Adams: {' '.join(adams_cmd)}")
                
                # Run the command (you can capture output if needed)
                try:
                    result = subprocess.run(adams_cmd, shell=True, check=True,
                                          capture_output=True, text=True)
                    print("   → Adams finished (exit code 0)")
                    # Optional: print(result.stdout)
                except subprocess.CalledProcessError as e:
                    print("   → Adams ERROR!")
                    print(e.stderr)
                
                # Go back to code directory
                os.chdir(code_path)

    print("\nBatch processing completed.\n")

def create_elipsoids_1():
    study_db = double_bs(study)
    
    for subject in subjects:
        model_name = 'TKA_Pilot'
        for case in cases:
            print(f"Processing: {subject} - {case}")
            
            # ── 1. Generate .cmd file ──────────────────────────────────────
            cmd_dir = os.path.join(
                study, "Data_Reduced", "Subjects", subject, case, "Macros and CMD"
            )
            landmarks_dir = os.path.join(study, 'Data_Raw', 'Subjects' , subject, case, 'CT-Data', 'Geometries')
            # os.makedirs(cmd_dir, exist_ok=True)
            
            cmd_filename = os.path.join(cmd_dir, f"{subject}_sim_.cmd")
            landmrks_filename = os.path.join(landmarks_dir,subject + '_' + 'landmarkBook.xlsx')
            ct_data = pd.read_excel(landmrks_filename)
            

            with open(cmd_filename, 'w', encoding='utf-8') as fid:
                # Read binary model
                input_bin_name = f"{model_name}{BIN_PREFIX_10}"
                fid.write(f'file bin read file="C:\\\\temp\\\\{input_bin_name}.bin" \n!\n!\n')

                # Iterate over each row and print the feature with its coordinates
                MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']
                BONES = ['Fem','Tib','Pat']
                ct_data_markerset = ct_data[ct_data['feature'].isin(MARKERS)]
                for _, row in ct_data_markerset.iterrows():
                    x = row['X (mm)']
                    y = row['Y (mm)']
                    z = row['Z (mm)']
                    body = row['Body']
                    fid.write(f'marker create marker=.{model_name}.{body}.Center    &\n')
                    fid.write(f'    location = {x}, {y}, {z}    &\n')
                    fid.write(f'    orientation = 0, 0, 0    \n')

                ct_data_bonylandmarks = ct_data[ct_data['Body'].isin(BONES)]
                for _, row in ct_data_bonylandmarks.iterrows():
                    feature = row['feature']
                    x = row['X (mm)']
                    y = row['Y (mm)']
                    z = row['Z (mm)']
                    body = row['Body']
                    fid.write(f'marker create marker=.{model_name}.{body}.{feature}    &\n')
                    fid.write(f'    location = {x}, {y}, {z}    &\n')
                    fid.write(f'    orientation = 0, 0, 0    \n')

                for MARKER in MARKERS:
                    radius_mm = 3.2          # base radius value in mm
                    diameter  = 2 * radius_mm   # because it's written as 2*(3.2mm)
                    fid.write(f'geometry create shape ellipsoid &\n')
                    fid.write(f'    ellipsoid_name=.{model_name}.{MARKER}.{MARKER}_Elips &\n')
                    fid.write(f'    x_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    y_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    z_scale_factor=( {diameter}  mm) &\n')
                    fid.write(f'    center_marker=.{model_name}.{MARKER}.Center  \n')
                    fid.write('!\n')


                stiffness_value = 50
                damping_value   = 10
                fid.write(f'variable create variable_name=.{model_name}.Bushing_Stiffness &\n')
                fid.write(f'      real=  {stiffness_value} &\n')
                fid.write(f'      units=no_units    \n')
                fid.write(f'!\n')

                fid.write(f'variable create variable_name=.{model_name}.Bushing_Damping &\n')
                fid.write(f'      real= {damping_value}  &\n')
                fid.write(f'      units=no_units    \n')
                fid.write(f'!\n')


                # # Bushing Elements
                # for BONE in BONES:
                #     for MARKER in MARKERS:
                #         fid.write(f'marker create marker=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                #         fid.write(f'    location=(LOC_RELATIVE_TO({0,0,0}, .{model_name}.{MARKER}.Center)) &\n')
                #         fid.write('    orientation=0.0, 0.0, 0.0\n')
                #         fid.write('!\n')
                # Define the bone groups based on the first letter
                marker_to_bone = {
                    'F': 'Fem',
                    'T': 'Tib',
                    'P': 'Pat'
                }

                BUSHINGS = []
                for MARKER in MARKERS:
                    first_letter = marker_to_bone.get(MARKER[0].upper())          # 'F', 'T', or 'P'
                    BONE = (first_letter)
                    fid.write(f'marker create marker=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                    fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{model_name}.{MARKER}.Center)) &\n')
                    fid.write('     orientation=0.0, 0.0, 0.0\n')
                    fid.write('!\n')
                    fid.write(f'force create element_like bushing &\n')
                    fid.write(f'      bushing_name=.{model_name}.BUSHING_{BONE}_{MARKER} &\n')
                    fid.write(f'      i_marker_name=.{model_name}.{MARKER}.Center &\n')
                    fid.write(f'      j_marker_name=.{model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
                    fid.write(f'      stiffness=(Bushing_Stiffness), (Bushing_Stiffness), (Bushing_Stiffness) &\n')
                    fid.write(f'      damping=(Bushing_Damping), (Bushing_Damping), (Bushing_Damping) &\n')
                    fid.write(f'      tstiffness=0,0,0 &\n')
                    fid.write(f'      tdamping=0,0,0\n')
                    fid.write('!\n')


                

                
                
                output_csv = 'C:/temp/'+subject+'_markers.csv'
                fid.write(f'file testdata read splines &\n')
                fid.write(f'          use_file_column_labels = yes &\n')
                fid.write(f'          independent_column_index = 1 &\n')
                fid.write(f'          file_name = "{output_csv}" &\n')
                fid.write(f'          model_name = .{model_name} &\n')
                fid.write(f'          units = mm\n')
                fid.write('!\n')
                
                for MARKER in MARKERS:
                    fid.write(f'marker create marker=.{model_name}.ground.{MARKER}_MOTION &\n')
                    fid.write(f'    location= 0.0, 0.0, 0.0 &\n')
                    fid.write(f'     orientation=0.0, 0.0, 0.0\n')
                    fid.write(f'!\n')
                    fid.write(f'marker create marker=.{model_name}.{MARKER}.{MARKER}_MOTION &\n')
                    fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{model_name}.{MARKER}.Center)) &\n')
                    fid.write(f'     orientation=0.0, 0.0, 0.0\n')
                    fid.write(f'!\n')
                    coordinates = ['X','Y','Z']
                    for coord in coordinates:
                        fid.write(f'constraint create motion_generator &\n')
                        fid.write(f'           motion_name=.{model_name}.{MARKER}_MOTION_{coord}  &\n')
                        fid.write(f'           i_marker_name=.{model_name}.{MARKER}.{MARKER}_MOTION &\n')
                        fid.write(f'           j_marker_name=.{model_name}.ground.{MARKER}_MOTION &\n')
                        fid.write(f'           axis={coord} &\n')
                        fid.write(f'           time_derivative=displacement &\n')
                        fid.write(f'           function="CUBSPL(time,0, {MARKER}_{coord}, 0)"\n')
                        fid.write(f'!\n')


                    
                    

                output_bin_name = f"{model_name}{BIN_PREFIX_10_2}"
                fid.write(f'file bin write file="C:\\\\temp\\\\{output_bin_name}.bin" \n!\n!\n')

                # Finish
                fid.write('quit conf=no\n')
                fid.write('!\n!\n')

                fid.close()

            print(f"   → Created CMD: {cmd_filename}")

            # ── 2. Run Adams batch simulation ──────────────────────────────
            if info["batch"]:
                # Change to the Macros and CMD directory
                os.chdir(cmd_dir)
                
                # Optional: clean old aview files (Windows)
                try:
                    subprocess.run('del *aview*', shell=True, check=False)
                except:
                    pass
                
                # Build Adams command
                adams_cmd = [
                    adams_mdi_path,
                    "aview",
                    "ru-s",
                    "b",
                    f"{subject}_sim_.cmd"
                ]
                
                print(f"   → Running Adams: {' '.join(adams_cmd)}")
                
                # Run the command (you can capture output if needed)
                try:
                    result = subprocess.run(adams_cmd, shell=True, check=True,
                                          capture_output=True, text=True)
                    print("   → Adams finished (exit code 0)")
                    # Optional: print(result.stdout)
                except subprocess.CalledProcessError as e:
                    print("   → Adams ERROR!")
                    print(e.stderr)
                
                # Go back to code directory
                os.chdir(code_path)

    print("\nBatch processing completed.\n")

def plot_stl(self):
    
    pl = pv.Plotter(window_size=[800, 900])

    # ── Get a feeling for the actual scale/location of your model ──
    # bounds = mesh.bounds          # [xmin,xmax, ymin,ymax, zmin,zmax]
    # center = mesh.center
    # diagonal = mesh.length        # approximate diameter of the model

    # print("Mesh bounds:", bounds)
    # print("Mesh center:", center)
    # print("Approximate model size:", diagonal)

    # Use a reasonable arrow length (e.g. 5–15% of model diameter)
    # arrow_length = diagonal * 0.12   # ← adjust 0.08–0.20 depending on taste
    # if arrow_length < 1e-6:
    #     arrow_length = 1.0           # fallback for tiny models

    # Your basis vectors (assuming they are already normalized or you want them unit length)
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    e3 = np.array([0.0, 0.0, 1.0])

    # Choose origin — for debugging start at model center
    origin = np.array([0.,0.,5.])           # ← change back to np.array([10.,20.,5.]) later

    # arrow_proto = pv.Arrow(
    #     tip_length=0.2,  # relative to total length
    #     tip_radius=0.05, # relative to total length
    #     shaft_radius=0.02 # relative to total length
    # )
    # arrow_length = 100.0  # Adjust this based on your model's scale (e.g. 5–15% of model diameter)
    
    # Add arrows
    for vec, color in zip([e1, e2, e3], ["red", "lime", "blue"]):
        a = pv.Arrow(
            start=origin,
            direction=vec,
            tip_length=0.2,  # relative to total length
            tip_radius=0.05, # relative to total length
            shaft_radius=0.02 # relative to total length
            )
        
        a.scale(100000.0)
        # a.translate(origin)

        # Rotate only if needed (your vectors are already aligned → skips)
        # default_vec = np.array([1., 0., 0.]) if color == "red" else \
        #             np.array([0., 1., 0.]) if color == "lime" else \
        #             np.array([0., 0., 1.])
        # a = a.rotate_vector(default_vec, vec)
        # if not np.allclose(vec, default_vec, atol=1e-6):
        #     print(default_vec, vec)
            

        pl.add_mesh(a, color=color, name=f"arrow_{color}")

    # Sphere widget (draggable but does nothing yet)
    # def dummy_callback(center):
    #     pass  # replace later with real update logic

    # pl.add_sphere_widget(
    #     callback=dummy_callback,
    #     center=origin,
    #     radius=arrow_length * 0.008,
    #     color="gold",
    #     selected_color="pink",
    # )
    
    # ── Very important for STL files ──
    # pl.view_isometric()
    # pl.reset_camera()               # or pl.camera_position = 'xy' / 'xz' etc.
    # pl.enable_depth_peeling(20)     # helps with transparency/clipping issues
    # pl.add_axes()                   # small corner axes for orientation
    # pl.show_grid()

    # Optional: show origin clearly
    # pl.add_mesh(
    #     pv.Sphere(center=origin, radius=arrow_length*0.06),
    #     color="yellow",
    #     name="origin_sphere"
    # )

    # Load mesh
    mesh_fem = pv.read(self.geom_dir / "Fem.stl")
    # pl.add_mesh(
    #     mesh_fem,
    #     color='ivory',
    #     show_edges=False,
    #     smooth_shading=True,
    #     specular=0.3,
    #     ambient=0.2,
    #     opacity=0.5
    # )
    mesh_tib = pv.read(self.geom_dir / "Tib.stl")
    # pl.add_mesh(
    #     mesh_tib,
    #     color='lightblue',
    #     show_edges=False,
    #     smooth_shading=True,
    #     specular=0.3,
    #     ambient=0.2,
    #     opacity=0.5
    # )
    arrow_e1 = pv.Arrow(
        start=mesh_fem.center,
        direction=(1,0,0),
        scale=50
    )
    arrow_e2 = pv.Arrow(
        start=mesh_fem.center,
        direction=(0,1,0),
        scale=50
    )
    arrow_e3 = pv.Arrow(
        start=mesh_fem.center,
        direction=(0,0,1),
        scale=50
    )
    plotter = pv.Plotter()
    plotter.add_mesh(mesh_fem, color='lightgrey', opacity=0.7)
    plotter.add_mesh(mesh_tib, color='lightgrey', opacity=0.7)
    plotter.add_mesh(arrow_e1)
    plotter.add_mesh(arrow_e2)
    plotter.add_mesh(arrow_e3)
    plotter.show()

if __name__ == "__main__":
    print("Starting Adams .cmd generation & batch run...")
    print(f"Study path: {study}\n")
    # create_motions()
    import_bonygeometries()
    # create_elipsoids()
    create_markers()
    
