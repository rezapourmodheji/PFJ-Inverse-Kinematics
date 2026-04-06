# -*- coding: utf-8 -*-
'''
TBD for adamotion class
'''

from pathlib import Path
import glob
import subprocess
from unittest import case
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pyvista as pv

from registrations import (
    create_transformation_matrix,
    define_coordinate_system,
    tfm2euler123,
    write_tfm_file,
    read_tfm_file,
)

class Adamotion:
    def __init__(
        self,
        subject: str,
        case: str,
        side: str, #laterality 'L' or 'R'
        study_root: str,
        adams_mdi: str
    ):
        self.subject = subject
        self.case = case
        self.side = side
        self.model_name = subject + "_" + case

        self.study_root = Path(study_root)
        self.adams_mdi = Path(adams_mdi)

        # Derived paths
        self.subject_dir = self.study_root / "Data_Reduced" / "Subjects" / subject / case
        self.landmarks_dir  = self.study_root / "Data_Raw" / "Subjects" / subject / case / "CT-Data" / "Geometries"
        self.cmd_dir        = self.subject_dir / "Macros and CMD"
        self.geom_dir       = self.subject_dir / "model_inputs" / "Geometries"
        self.motion_dir     = self.subject_dir / "model_inputs" / "Motions"
        self.bin_dir        = self.subject_dir / "bin_models"
        self.transforms_dir = self.subject_dir / "model_inputs" / "Transformations"
        self.output_dir     = self.subject_dir / "model_outputs"
        

        
        # !!! The order has to be Fem, Tib, Pat or F-T-P !!!
        self.BONES = ['Fem','Tib','Pat']
        self.MARKERS = ['F1','F2','F3','F4'] + ['T1','T2','T3','T4'] + ['P1','P2','P3','P4']
        


    @property
    def name(self) -> str:
        return f"{self.subject}_{self.case}"

    def cmd_path(self, name: str) -> Path:
        """Helper: build full path to a .cmd file"""
        return self.cmd_dir / f"{self.name}_{name}.cmd"

    def run_adams(self, cmd_filename: str | Path, clean_old_aview: bool = True):
        """Execute aview ru-s b <cmdfile>"""
        cmd_path = Path(cmd_filename)

        if clean_old_aview:
            try:
                for f in self.cmd_dir.glob("aview*"):
                    f.unlink(missing_ok=True)
            except Exception as e:
                print(f"Warning cleaning aview files: {e}")

        full_cmd = [
            str(self.adams_mdi),
            "aview", "ru-s", "b",
            str(cmd_path.name)   # run from inside cmd_dir
        ]

        print(f"→ Running Adams for {self.name} : {' '.join(full_cmd)}")

        try:
            subprocess.run(
                full_cmd,
                cwd=self.cmd_dir,
                check=True,
                capture_output=True,
                text=True
            )
            print(f"   Adams finished OK for {self.name}")
        except subprocess.CalledProcessError as err:
            print(f"   !!! Adams ERROR for {self.name}")
            print(err.stderr)
    


    # ────────────────────── Individual steps  ──────────────────────

    
    # ------------------------------------------------
    # ----------------- Import Bones -----------------
    # ------------------------------------------------
    def import_bones(self):
        cmd_file = self.cmd_path("01_import_bones")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_import_bones(fid)
        self.run_adams(cmd_file)

    def _write_import_bones(self, fid):
        fid.write('! ----- 1. Units and Coordinates ----- !\n')
        fid.write('!    Default Units for Model\n')
        fid.write('defaults units &\n')           # Set the default units of the model
        fid.write('     length = mm &\n')
        fid.write('     angle = deg &\n')
        fid.write('     force = newton &\n')
        fid.write('     mass = kg &\n')
        fid.write('     time = sec\n')
        fid.write('!\n')
        
        RED_COMP = 0.196078
        GREEN_COMP = 0.196078
        BLUE_COMP = 0.8
        fid.write('!    Default Background Colors for Model\n')
        fid.write(f'colors modify color_name = .colors.Background red_component = {RED_COMP} blue_component = {BLUE_COMP} green_component = {GREEN_COMP} gradient = dark_bottom\n')
        fid.write('!\n')
        
        fid.write('defaults units &\n')           # Set the coordinate system of the model
        fid.write('     coordinate_system_type = cartesian &\n')
        fid.write('     orientation_type = body123\n')
        fid.write('!\n')
        
        # Create the model - using f-string (recommended in modern Python)
        fid.write(f'model create model="{self.model_name}"\n')
        fid.write('!\n')
        
        # Set default coordinate system to ground
        fid.write(f'defaults coordinate_system default_coordinate_system = .{self.model_name}.ground\n')
        fid.write('!\n')

        fid.write('! ----- 2. Create Parts (Bones)----- !\n')
        
        for BONE in self.BONES:
            fid.write(f'part create rigid_body name_and_position  part_name = .{self.model_name}.{BONE}  &\n')
            fid.write(f'    ground_part = no  & \n')
            fid.write(f'    planar = no  &      \n')
            fid.write(f'    planar_axes = xy  & \n')
            fid.write(f'    orientation = 0.0, 0.0, 0.0\n')
            fid.write('!\n')

        fid.write('! ----- Importing the .stl----- !\n')
        for BONE in self.BONES:
            stl_file = self.geom_dir / (BONE + '.stl')
            fid.write(f'file stereo read           &\n')
            fid.write(f'    file_name = "{stl_file}"   &\n')
            fid.write(f'    part_name = .{BONE}   &\n')
            fid.write(f'    scale = 1.0  &\n')
            fid.write(f'    orientation = 0.0, 0.0, 0.0  &\n')
            fid.write(f'    relative_to = {self.model_name}\n')
            fid.write('!\n')
        fid.write('! ----- Exporting as binary parasolids (xmt_bin) ----- !\n')
        for BONE in self.BONES:
            parasolid_file = self.geom_dir / BONE 
            fid.write(f'file parasolid write           &\n')
            fid.write(f'    file_name = "{parasolid_file}"  &\n')
            fid.write(f'    type = BINARY  &    \n')
            fid.write(f'    part_name = .{self.model_name}.{BONE}    \n')
            fid.write('!\n')
        fid.write('! ----- Delete the STL Geometries ----- !\n')
        for BONE in self.BONES:
            fid.write(f'group modify group=SELECT_LIST obj=.{self.model_name}.{BONE}.wrap expand_groups=no   \n')
            fid.write(f'mdi delete_macro    \n')
            fid.write('!\n')
        fid.write('! ----- Import Parasolids ----- !\n')
        for BONE in self.BONES:
            parasolid_file = self.geom_dir / (BONE + '.xmt_bin')
            fid.write(f'file parasolid read           &\n')
            fid.write(f'    file_name = "{parasolid_file}"  &\n')
            fid.write(f'    type = BINARY  &    \n')
            fid.write(f'    part_name = .{self.model_name}.{BONE}    &\n')
            fid.write(f'    orientation = 0.0, 0.0, 0.0    &\n')
            fid.write(f'    explode_assemblies = no    \n')
            fid.write('!\n')
        fid.write('! ----- Assign Unique names to Geometries ----- !\n')
        for iBONE, BONE in enumerate(self.BONES):
            fid.write(f'entity modify entity = .{self.model_name}.{BONE}.wrap new = .{self.model_name}.{BONE}.SOLID{str(iBONE+1)}   \n')
        fid.write('view man mod render=sshaded! \n')
        fid.write('!\n')
        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C1"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        
        # Finish
        fid.write('quit conf=no\n')
        fid.write('!\n!\n')
        






    # ------------------------------------------------
    # ----------------- Create Markers ---------------
    # ------------------------------------------------
    def create_markers(self):
        cmd_file = self.cmd_path("02_create_markers")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_create_markers(fid)
        self.run_adams(cmd_file)
    
    def _write_create_markers(self, fid):
        # Read binary model
        input_bin_name = f"{self.subject}_C1"
        fid.write(f'file bin read file="{self.bin_dir}/{input_bin_name}.bin" \n!\n!\n')
        fid.write('! ----- 1. Create Markers ----- !\n')
        for MARKER in self.MARKERS:
            fid.write(f'part create rigid_body name_and_position  part_name = .{self.model_name}.{MARKER}  &\n')
            fid.write(f'    ground_part = no  & \n')
            fid.write(f'    planar = no  &      \n')
            fid.write(f'    planar_axes = xy  & \n')
            fid.write(f'    orientation = 0.0, 0.0, 0.0\n')
            fid.write('!\n')
            
        
        fid.write('! ----- Positioning Landmarks ----- !\n')
         # Read landmark Excel file
        landmrks_filename = self.landmarks_dir / (self.subject + '_' + 'landmarkBook.xlsx')
        self.ct_data = pd.read_excel(landmrks_filename)
        # Femur Transformation Matrix
        MARKERS_F = self.MARKERS[0:3]  # ['F1','F2','F3','F4']
        print(MARKERS_F)
        ct_data_markerset = self.ct_data[self.ct_data['feature'].isin(MARKERS_F)]
        F_CTs = []
        for _, row in ct_data_markerset.iterrows():
            x = row['X (mm)']
            y = row['Y (mm)']
            z = row['Z (mm)']
            F_CTs.append([x, y, z])
        # Tibia Transformation Matrix
        MARKERS_T = self.MARKERS[4:7]  # ['T1','T2','T3','T4']
        print(MARKERS_T)
        ct_data_markerset = self.ct_data[self.ct_data['feature'].isin(MARKERS_T)]
        T_CTs = []
        for _, row in ct_data_markerset.iterrows():
            x = row['X (mm)']
            y = row['Y (mm)']
            z = row['Z (mm)']
            T_CTs.append([x, y, z])
        # Patella Transformation Matrix
        MARKERS_P = self.MARKERS[8:11]  # ['P1','P2','P3','P4']
        print(MARKERS_P)
        ct_data_markerset = self.ct_data[self.ct_data['feature'].isin(MARKERS_P)]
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

        
        mocap_csv = self.motion_dir / f"{self.name}_markers.csv"
        mocap_data = pd.read_csv(mocap_csv)
        
        R_P2MC = define_coordinate_system(  [mocap_data['P1_X'][0],mocap_data['P1_Y'][0],mocap_data['P1_Z'][0]],
                                            [mocap_data['P2_X'][0],mocap_data['P2_Y'][0],mocap_data['P2_Z'][0]],
                                            [mocap_data['P3_X'][0],mocap_data['P3_Y'][0],mocap_data['P3_Z'][0]])
        R_F2MC = define_coordinate_system(  [mocap_data['F1_X'][0],mocap_data['F1_Y'][0],mocap_data['F1_Z'][0]],
                                            [mocap_data['F2_X'][0],mocap_data['F2_Y'][0],mocap_data['F2_Z'][0]],
                                            [mocap_data['F3_X'][0],mocap_data['F3_Y'][0],mocap_data['F3_Z'][0]])
        R_T2MC = define_coordinate_system(  [mocap_data['T1_X'][0],mocap_data['T1_Y'][0],mocap_data['T1_Z'][0]],
                                            [mocap_data['T2_X'][0],mocap_data['T2_Y'][0],mocap_data['T2_Z'][0]],
                                            [mocap_data['T3_X'][0],mocap_data['T3_Y'][0],mocap_data['T3_Z'][0]])
        # R_MC = R_T2MC * T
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
        
        vec = tfm2euler123(T)
        
        print("Result [rx, ry, rz, tx, ty, tz] (radians):")
        print(np.round(vec, 6))
        
        print("\nIn degrees:")
        print(np.round(np.degrees(vec[:3]), 3), "   ", vec[3:])
        
        # ---------------- End ---------------------
        
        write_tfm_file(R_F2MC @ np.linalg.inv(R_F2CT) , self.transforms_dir, 'F_CT2MC.tfm')
        write_tfm_file(R_T2MC @ np.linalg.inv(R_T2CT) , self.transforms_dir, 'T_CT2MC.tfm')
        write_tfm_file(R_P2MC @ np.linalg.inv(R_P2CT) , self.transforms_dir, 'P_CT2MC.tfm')
        R_F_CT2MC = R_F2MC @ np.linalg.inv(R_F2CT)
        R_T_CT2MC = R_T2MC @ np.linalg.inv(R_T2CT)
        R_P_CT2MC = R_P2MC @ np.linalg.inv(R_P2CT)
        R_F_MC2CT = np.linalg.inv(R_F_CT2MC)
        R_T_MC2CT = np.linalg.inv(R_T_CT2MC)
        R_P_MC2CT = np.linalg.inv(R_P_CT2MC)
        
        
        for iBONE, BONE in enumerate(self.BONES):
            if BONE == 'Fems':
                vec = tfm2euler123(R_F_CT2MC)
            elif BONE == 'Tibs':
                vec = tfm2euler123(R_T_CT2MC)
            elif BONE == 'Pats':
                vec = tfm2euler123(R_P_CT2MC)
            else:
                vec = np.array([0.0 for izero in range(6)])
            fid.write(f'move object geometry = {BONE}.SOLID{iBONE+1} &\n')
            fid.write(f'    c1={vec[0]} &\n')
            fid.write(f'    c2={vec[1]} &\n')
            fid.write(f'    c3={vec[2]} &\n')
            fid.write(f'    a1={vec[3]} &\n')
            fid.write(f'    a2={vec[4]} &\n')
            fid.write(f'    a3={vec[5]}  \n')
            # fid.write(f'    a1=0.0 &\n')
            # fid.write(f'    a2=0.0 &\n')
            # fid.write(f'    a3=0.0  \n')
            fid.write('!\n')

        # Iterate over each row and print the feature with its coordinates
        ct_data_markerset = self.ct_data[self.ct_data['feature'].isin(self.MARKERS)]
        for _, row in ct_data_markerset.iterrows():
            x = row['X (mm)']
            y = row['Y (mm)']
            z = row['Z (mm)']
            body = row['Body']
            fid.write(f'marker create marker=.{self.model_name}.{body}.Center    &\n')
            fid.write(f'    location = {x}, {y}, {z}    &\n')
            fid.write(f'    orientation = 0, 0, 0    \n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.{body}.Center &\n")
            fid.write("    visibility = off\n")
            fid.write("!\n")

        ct_data_bonylandmarks = self.ct_data[self.ct_data['Body'].isin(self.BONES)]
        for _, row in ct_data_bonylandmarks.iterrows():
            feature = row['feature']
            x = row['X (mm)']
            y = row['Y (mm)']
            z = row['Z (mm)']
            body = row['Body']
            fid.write(f'marker create marker=.{self.model_name}.{body}.{feature}    &\n')
            fid.write(f'    location = {x}, {y}, {z}    &\n')
            fid.write(f'    orientation = 0, 0, 0    \n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.{body}.{feature} &\n")
            fid.write("    visibility = off\n")
            fid.write("!\n")        

        for MARKER in self.MARKERS:
            radius_mm = 3.2          # base radius value in mm
            diameter  = 2 * radius_mm   # because it's written as 2*(3.2mm)
            fid.write(f'geometry create shape ellipsoid &\n')
            fid.write(f'    ellipsoid_name=.{self.model_name}.{MARKER}.{MARKER}_Elips &\n')
            fid.write(f'    x_scale_factor=( {diameter}  mm) &\n')
            fid.write(f'    y_scale_factor=( {diameter}  mm) &\n')
            fid.write(f'    z_scale_factor=( {diameter}  mm) &\n')
            fid.write(f'    center_marker=.{self.model_name}.{MARKER}.Center  \n')
            fid.write('!\n')


        geom_densities = ['Bone','Small']
        densities = [0.000004,0.001]
        for iGeomDens, iDens in zip(geom_densities,densities):
            fid.write(f'variable create variable_name=.{self.model_name}.DV_{iGeomDens}_Density &\n')
            fid.write(f'    real={iDens} &\n')
            fid.write(f'    units = no_units\n')
            fid.write('!\n')

        fid.write('! ----- Assigning density to parts----- !\n')
        for BONE in self.BONES:
            fid.write(f'part modify rigid mass_properties   &\n')
            fid.write(f'    part_name = .{self.model_name}.{BONE}  & \n')
            fid.write(f'    density = ( DV_Bone_Density )       \n')
            fid.write('!\n')
            fid.write(f'marker attributes  marker_name =.{self.model_name}.{BONE}.cm  &\n')
            fid.write('    visibility = off\n')
            fid.write('!\n')
        for MARKER in self.MARKERS:
            fid.write(f'part modify rigid mass_properties   &\n')
            fid.write(f'    part_name = .{self.model_name}.{MARKER}  & \n')
            fid.write(f'    density = ( DV_Small_Density )       \n')
            fid.write('!\n')
            fid.write(f'marker attributes  marker_name =.{self.model_name}.{MARKER}.cm  &\n')
            fid.write('    visibility = off\n')
            fid.write('!\n')

        stiffness_value = 50
        damping_value   = 10
        fid.write(f'variable create variable_name=.{self.model_name}.Bushing_Stiffness &\n')
        fid.write(f'      real=  {stiffness_value} &\n')
        fid.write(f'      units=no_units    \n')
        fid.write(f'!\n')

        fid.write(f'variable create variable_name=.{self.model_name}.Bushing_Damping &\n')
        fid.write(f'      real= {damping_value}  &\n')
        fid.write(f'      units=no_units    \n')
        fid.write(f'!\n')



        fid.write('! ----- Create Bushings between Markers and Bones ----- !\n')
        marker_to_bone = {
                'F': 'Fem',
                'T': 'Tib',
                'P': 'Pat'
            }
        for MARKER in self.MARKERS:
            first_letter = marker_to_bone.get(MARKER[0].upper())          # 'F', 'T', or 'P'
            BONE = (first_letter)
            fid.write(f'marker create marker=.{self.model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
            fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{self.model_name}.{MARKER}.Center)) &\n')
            fid.write('     orientation=0.0, 0.0, 0.0\n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n")
            fid.write("    visibility = off\n")
            fid.write("!\n")
            fid.write(f'force create element_like bushing &\n')
            fid.write(f'      bushing_name=.{self.model_name}.BUSHING_{BONE}_{MARKER} &\n')
            fid.write(f'      i_marker_name=.{self.model_name}.{MARKER}.Center &\n')
            fid.write(f'      j_marker_name=.{self.model_name}.{BONE}.{BONE}_{MARKER}_BUSHING &\n')
            fid.write(f'      stiffness=(Bushing_Stiffness), (Bushing_Stiffness), (Bushing_Stiffness) &\n')
            fid.write(f'      damping=(Bushing_Damping), (Bushing_Damping), (Bushing_Damping) &\n')
            fid.write(f'      tstiffness=0,0,0 &\n')
            fid.write(f'      tdamping=0,0,0\n')
            fid.write('!\n')
            fid.write(f'force attributes force_name=.{self.model_name}.BUSHING_{BONE}_{MARKER} &\n')
            fid.write('    visibility = off\n')


        

        
        
        mocap_csv = self.motion_dir / f"{self.name}_markers.csv"
        fid.write(f'file testdata read splines &\n')
        fid.write(f'          use_file_column_labels = yes &\n')
        fid.write(f'          independent_column_index = 1 &\n')
        fid.write(f'          file_name = "{mocap_csv}" &\n')
        fid.write(f'          model_name = .{self.model_name} &\n')
        fid.write(f'          units = mm\n')
        fid.write('!\n')


        for MARKER in self.MARKERS:
            fid.write(f'marker create marker=.{self.model_name}.ground.{MARKER}_MOTION &\n')
            fid.write(f'    location= 0.0, 0.0, 0.0 &\n')
            fid.write(f'     orientation=0.0, 0.0, 0.0\n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.ground.{MARKER}_MOTION &\n")
            fid.write("    visibility = off\n")
            fid.write("!\n")
            fid.write(f'marker create marker=.{self.model_name}.{MARKER}.{MARKER}_MOTION &\n')
            fid.write(f'    location=(LOC_RELATIVE_TO({{0,0,0}}, .{self.model_name}.{MARKER}.Center)) &\n')
            fid.write(f'     orientation=0.0, 0.0, 0.0\n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.{MARKER}.{MARKER}_MOTION &\n")
            fid.write("    visibility = off\n")
            fid.write("!\n")
            coordinates = ['X','Y','Z']
            for coord in coordinates:
                fid.write(f'constraint create motion_generator &\n')
                fid.write(f'           motion_name=.{self.model_name}.{MARKER}_MOTION_{coord}  &\n')
                fid.write(f'           i_marker_name=.{self.model_name}.{MARKER}.{MARKER}_MOTION &\n')
                fid.write(f'           j_marker_name=.{self.model_name}.ground.{MARKER}_MOTION &\n')
                fid.write(f'           axis={coord} &\n')
                fid.write(f'           time_derivative=displacement &\n')
                fid.write(f'           function="CUBSPL(time,0, {MARKER}_{coord}, 0)"\n')
                fid.write(f'!\n')
                fid.write(f'constraint attributes constraint_name=.{self.model_name}.{MARKER}_MOTION_{coord} &\n')
                fid.write('    visibility = off\n')

        
        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C2"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')


    # ------------------------------------------------
    # ----------------- Create MoCap Markers ---------
    # ------------------------------------------------
    def create_measures(self, check_acs=False):
        self._joint_transformation(check_acs)
        # return
        cmd_file = self.cmd_path("03_create_measures")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_create_measures(fid)
        self.run_adams(cmd_file)
    def _joint_transformation(self,check_acs):
        # Femur
        MedEpiCondXYZ = self.ct_data[self.ct_data['feature'] == 'Fem_MedEpiCond']
        LatEpiCondXYZ = self.ct_data[self.ct_data['feature'] == 'Fem_LatEpiCond']
        FemHeadXYZ = self.ct_data[self.ct_data['feature'] == 'Fem_Head']
        FemMidCondXYZ = self.ct_data[self.ct_data['feature'] == 'Fem_MidCond']
        MedEpiCond = np.array([MedEpiCondXYZ['X (mm)'].values[0],
                               MedEpiCondXYZ['Y (mm)'].values[0],
                               MedEpiCondXYZ['Z (mm)'].values[0]])
        LatEpiCond = np.array([LatEpiCondXYZ['X (mm)'].values[0],
                               LatEpiCondXYZ['Y (mm)'].values[0],
                               LatEpiCondXYZ['Z (mm)'].values[0]])
        FemHead = np.array([FemHeadXYZ['X (mm)'].values[0],
                            FemHeadXYZ['Y (mm)'].values[0],
                            FemHeadXYZ['Z (mm)'].values[0]])
        FemMidCond = np.array([FemMidCondXYZ['X (mm)'].values[0],
                               FemMidCondXYZ['Y (mm)'].values[0],
                               FemMidCondXYZ['Z (mm)'].values[0]])
        if self.side == 'L':
            MLAxis = MedEpiCond - LatEpiCond
        elif self.side == 'R':
            MLAxis = LatEpiCond - MedEpiCond
        else:
            raise ValueError("side must be 'L' or 'R'")
        y_fem = MLAxis / np.linalg.norm(MLAxis)
        PDAxis = (FemHead - FemMidCond)/np.linalg.norm(FemHead - FemMidCond)
        z_fem = np.cross(PDAxis, y_fem)/np.linalg.norm(np.cross(PDAxis, y_fem))
        x_fem = np.cross(y_fem, z_fem)/np.linalg.norm(np.cross(y_fem, z_fem))
        R_Fem2CT = create_transformation_matrix(FemMidCond, x_fem, y_fem, z_fem) #CT = R_Fem2CT * Fem
        R_CT2Fem = np.linalg.inv(R_Fem2CT)
        write_tfm_file(R_CT2Fem , self.transforms_dir, 'R_CT2Fem.tfm') # I used this to test it in Wrap
        self.e123_Fem2CT = tfm2euler123(R_Fem2CT)
        print(self.e123_Fem2CT)
        
        # Tibia
        TibMedXYZ = self.ct_data[self.ct_data['feature'] == 'Tib_Med']
        TibLatXYZ = self.ct_data[self.ct_data['feature'] == 'Tib_Lat']
        TibMidSpineXYZ = self.ct_data[self.ct_data['feature'] == 'Tib_MidSpine']
        TibAnkleXYZ = self.ct_data[self.ct_data['feature'] == 'Tib_Ankle']
        TibMed = np.array([TibMedXYZ['X (mm)'].values[0],
                               TibMedXYZ['Y (mm)'].values[0],
                               TibMedXYZ['Z (mm)'].values[0]])
        TibLat = np.array([TibLatXYZ['X (mm)'].values[0],
                               TibLatXYZ['Y (mm)'].values[0],
                               TibLatXYZ['Z (mm)'].values[0]])
        TibMidSpine = np.array([TibMidSpineXYZ['X (mm)'].values[0],
                                TibMidSpineXYZ['Y (mm)'].values[0],
                                TibMidSpineXYZ['Z (mm)'].values[0]])
        TibAnkle = np.array([TibAnkleXYZ['X (mm)'].values[0],
                             TibAnkleXYZ['Y (mm)'].values[0],
                             TibAnkleXYZ['Z (mm)'].values[0]])
        if self.side == 'L':
            MLAxis = TibMed - TibLat
        elif self.side == 'R':
            MLAxis = TibLat - TibMed
        else:
            raise ValueError("side must be 'L' or 'R'")
        y_tib = MLAxis / np.linalg.norm(MLAxis)
        PDAxis = (TibMidSpine - TibAnkle )/np.linalg.norm(TibMidSpine - TibAnkle)
        z_tib = np.cross(PDAxis, y_tib)/np.linalg.norm(np.cross(PDAxis, y_tib))
        x_tib = np.cross(y_tib, z_tib)/np.linalg.norm(np.cross(y_tib, z_tib))
        R_Tib2CT = create_transformation_matrix(TibMidSpine, x_tib, y_tib, z_tib) #CT = R_Tib2CT * Tib
        R_CT2Tib = np.linalg.inv(R_Tib2CT)
        write_tfm_file(R_CT2Tib , self.transforms_dir, 'R_CT2Tib.tfm')
        self.e123_Tib2CT = tfm2euler123(R_Tib2CT)


        # Patella
        R_CT2Pat, XForm_CT2Pat = read_tfm_file(self.transforms_dir / 'R_CT2Pat.tfm')
        R_Pat2CT = np.linalg.inv(R_CT2Pat)
        x_pat = R_Pat2CT[:3,0] 
        y_pat = R_Pat2CT[:3,1]
        z_pat = R_Pat2CT[:3,2]
        PatCenter = (R_Pat2CT @ np.append(np.array([0,0,0]), 1))[:3]
        self.e123_Pat2CT = tfm2euler123(R_Pat2CT)
        



        # Tibia with respect to Femur
        TwrtF = R_CT2Fem @ R_Tib2CT # TwrtF*Fem = Tib
        write_tfm_file(TwrtF , self.transforms_dir, 'TwrtF.tfm')
        TwrtF_123 = tfm2euler123(TwrtF)

        # Patella with respect to Femur
        PwrtF = R_CT2Fem @ R_Pat2CT # PwrtF*Fem = Pat
        write_tfm_file(PwrtF , self.transforms_dir, 'PwrtF.tfm')
        PwrtF_123 = tfm2euler123(PwrtF)

        if check_acs:
            plotter = pv.Plotter()
            # add Fem
            mesh_fem = pv.read(self.geom_dir / "Fem.stl")
            plotter.add_mesh(mesh_fem, color='lightgrey', opacity=0.7)
            for vecf, color, label in zip(
                [x_fem, y_fem, z_fem],
                ["red", "lime", "blue"],
                ["x", "y", "z"]):
                arrow_fem = pv.Arrow(
                        start=FemMidCond,
                        direction=vecf,
                        scale=50
                        ) 
                plotter.add_mesh(
                    arrow_fem, color=color, name=f"arrow_Fem_{color}"
                )
                
                                

            # add Tib
            mesh_tib = pv.read(self.geom_dir / "Tib.stl")
            plotter.add_mesh(mesh_tib, color='lightgrey', opacity=0.7)
            for vect, color in zip([x_tib, y_tib, z_tib], ["red", "lime", "blue"]):
                arrow_tib = pv.Arrow(
                        start=TibMidSpine,
                        direction=vect,
                        scale=50
                )
                plotter.add_mesh(
                    arrow_tib, color=color, name=f"arrow_Tib_{color}"
                )
            
            # add Pat
            mesh_pat = pv.read(self.geom_dir / "Pat.stl")
            plotter.add_mesh(mesh_pat, color='lightgrey', opacity=0.7)
            for vecp, color in zip([x_pat, y_pat, z_pat], ["red", "lime", "blue"]):
                arrow_pat = pv.Arrow(
                        start=PatCenter,
                        direction=vecp,
                        scale=50
                )
                plotter.add_mesh(
                    arrow_pat, color=color, name=f"arrow_Pat_{color}"
                )
            plotter.show()

    
    


    def _write_create_measures(self, fid):

        # Read binary model
        input_bin_name = f"{self.subject}_C2"
        fid.write(f'file bin read file="{self.bin_dir}/{input_bin_name}.bin" \n!\n!\n')


        fid.write('! ----- 1. Create Ref Markes ----- !\n')
        fid.write(f'marker create marker=.{self.model_name}.Tib.TibRef &\n')
        fid.write(f'    location = {self.e123_Tib2CT[0]:.6f}, {self.e123_Tib2CT[1]:.6f}, {self.e123_Tib2CT[2]:.6f} &\n')
        fid.write(f'     orientation = {self.e123_Tib2CT[3]:.6f}, {self.e123_Tib2CT[4]:.6f}, {self.e123_Tib2CT[5]:.6f}\n')
        fid.write('!\n')
        fid.write(f"marker attributes  marker_name =.{self.model_name}.Tib.TibRef &\n")
        fid.write("    visibility = off\n")
        fid.write("!\n")
        fid.write(f'marker create marker=.{self.model_name}.Fem.FemRef &\n')
        fid.write(f'    location = {self.e123_Fem2CT[0]:.6f}, {self.e123_Fem2CT[1]:.6f}, {self.e123_Fem2CT[2]:.6f} &\n')
        fid.write(f'     orientation = {self.e123_Fem2CT[3]:.6f}, {self.e123_Fem2CT[4]:.6f}, {self.e123_Fem2CT[5]:.6f}\n')
        fid.write('!\n')
        fid.write(f"marker attributes  marker_name =.{self.model_name}.Fem.FemRef &\n")
        fid.write("    visibility = off\n")
        fid.write("!\n")
        fid.write(f'marker create marker=.{self.model_name}.Pat.PatRef &\n')
        fid.write(f'    location = {self.e123_Pat2CT[0]:.6f}, {self.e123_Pat2CT[1]:.6f}, {self.e123_Pat2CT[2]:.6f} &\n')
        fid.write(f'     orientation = {self.e123_Pat2CT[3]:.6f}, {self.e123_Pat2CT[4]:.6f}, {self.e123_Pat2CT[5]:.6f}\n')
        fid.write('!\n')
        fid.write(f"marker attributes  marker_name =.{self.model_name}.Pat.PatRef &\n")
        fid.write("    visibility = off\n")


        fid.write(f'marker create marker=.{self.model_name}.Tib.TibRefatFem &\n')
        fid.write(f'    location = {self.e123_Fem2CT[0]:.6f}, {self.e123_Fem2CT[1]:.6f}, {self.e123_Fem2CT[2]:.6f} &\n')
        fid.write(f'     orientation = {self.e123_Fem2CT[3]:.6f}, {self.e123_Fem2CT[4]:.6f}, {self.e123_Fem2CT[5]:.6f}\n')
        fid.write('!\n')
        fid.write(f"marker attributes  marker_name =.{self.model_name}.Tib.TibRefatFem &\n")
        fid.write("    visibility = off\n")
        fid.write("!\n")
        fid.write(f'marker create marker=.{self.model_name}.Pat.PatRefatFem &\n')
        fid.write(f'    location = {self.e123_Fem2CT[0]:.6f}, {self.e123_Fem2CT[1]:.6f}, {self.e123_Fem2CT[2]:.6f} &\n')
        fid.write(f'     orientation = {self.e123_Fem2CT[3]:.6f}, {self.e123_Fem2CT[4]:.6f}, {self.e123_Fem2CT[5]:.6f}\n')
        fid.write('!\n')
        fid.write(f"marker attributes  marker_name =.{self.model_name}.Pat.PatRefatFem &\n")
        fid.write("    visibility = off\n")
        fid.write("!\n")


        fid.write('! ----- TwrtF Measures ----- !\r\n')
        fid.write('!\r\n')
        for iComp in range(1, 4):       # 1,2,3
            for jComp in range(1, 4):   # 1,2,3
                measure_name = 'TwrtF' + str(iComp) + str(jComp)
                component    = 'mat_' + str(iComp) + '_' + str(jComp) + '_component'
                fid.write(f'measure create orient  measure_name = .{self.model_name}.{measure_name} &\r\n')
                fid.write(f'    to_frame = .{self.model_name}.Tib.TibRef &\r\n')
                fid.write(f'    from_frame = .{self.model_name}.Fem.FemRef &\r\n')
                fid.write(f'    characteristic = direction_cosines &\r\n')
                fid.write(f'    component = {component} &\r\n')
                fid.write(f'    create_measure_display = no\r\n')
                fid.write(f'!\r\n')
                fid.write(f'data_element attributes  data_element_name = .{self.model_name}.{measure_name} &\r\n')
                fid.write(f'    color = WHITE\r\n')
                fid.write(f'!\r\n')
        
        fid.write('! ----- PwrtF Measures ----- !\r\n')
        fid.write('!\r\n')
        for iComp in range(1, 4):       # 1,2,3
            for jComp in range(1, 4):   # 1,2,3
                measure_name = 'PwrtF' + str(iComp) + str(jComp)
                component    = 'mat_' + str(iComp) + '_' + str(jComp) + '_component'
                fid.write(f'measure create orient  measure_name = .{self.model_name}.{measure_name} &\r\n')
                fid.write(f'    to_frame = .{self.model_name}.Pat.PatRef &\r\n')
                fid.write(f'    from_frame = .{self.model_name}.Fem.FemRef &\r\n')
                fid.write(f'    characteristic = direction_cosines &\r\n')
                fid.write(f'    component = {component} &\r\n')
                fid.write(f'    create_measure_display = no\r\n')
                fid.write(f'!\r\n')
                fid.write(f'data_element attributes  data_element_name = .{self.model_name}.{measure_name} &\r\n')
                fid.write(f'    color = WHITE\r\n')
                fid.write(f'!\r\n')



        fid.write('! ----- Translation Measures ----- !\r\n')
        fid.write('!\r\n')
        measures = ['ZTwrtFem', 'YTwrtFem', 'XTwrtFem']
        components = ['z', 'y', 'x']
        for i in range(3):  # 0,1,2 
            meas_name = measures[i]
            comp_name = components[i] + '_componen'   # note: keeping the typo as in original
            # 
            fid.write(f'measure create pt2pt  measure_name = .{self.model_name}.{meas_name} &\r\n')
            fid.write(f'    from_point = .{self.model_name}.Fem.FemRef &\r\n')
            fid.write(f'    to_point = .{self.model_name}.Tib.TibRef &\r\n')
            fid.write(f'    characteristic = translational_displacement &\r\n')
            fid.write(f'    component = {comp_name} &\r\n')
            fid.write(f'    coordinate_rframe = .{self.model_name}.Fem.FemRef &\r\n')
            fid.write('    create_measure_display = no\r\n')
            fid.write('!\r\n')

            fid.write(f'data_element attributes  data_element_name = .{self.model_name}.{meas_name} &\r\n')
            fid.write(f'    color = WHITE\r\n')
            fid.write('!\r\n')
        
        measures = ['ZPwrtFem', 'YPwrtFem', 'XPwrtFem']
        components = ['z', 'y', 'x']
        for i in range(3):  # 0,1,2 
            meas_name = measures[i]
            comp_name = components[i] + '_componen'   # note: keeping the typo as in original
            fid.write(f'measure create pt2pt  measure_name = .{self.model_name}.{meas_name} &\r\n')
            fid.write(f'    from_point = .{self.model_name}.Fem.FemRef &\r\n')
            fid.write(f'    to_point = .{self.model_name}.Pat.PatRef &\r\n')
            fid.write(f'    characteristic = translational_displacement &\r\n')
            fid.write(f'    component = {comp_name} &\r\n')
            fid.write(f'    coordinate_rframe = .{self.model_name}.Fem.FemRef &\r\n')
            fid.write('    create_measure_display = no\r\n')
            fid.write('!\r\n')

            fid.write(f'data_element attributes  data_element_name = .{self.model_name}.{meas_name} &\r\n')
            fid.write(f'    color = WHITE\r\n')
            fid.write('!\r\n')


        #
        fid.write('! ----- E2 vector Tibia ----- !\n')
        fid.write('!\n')
        # E2_X
        fun_str = f'-{self.model_name}.TwrtF31'
        fid.write(f'measure cre function measure = .{self.model_name}.Float_E2T_X function ="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # E2_Y
        fun_str = f'0.0'
        fid.write(f'measure cre function measure = .{self.model_name}.Float_E2T_Y function ="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # E2_Z
        fun_str = f'{self.model_name}.TwrtF11'
        fid.write(f'measure cre function measure = .{self.model_name}.Float_E2T_Z function ="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')

        fid.write('! ----- E2 vector Patella ----- !\n')
        fid.write('!\n')
        # E2_X
        fun_str = f'-{self.model_name}.PwrtF33'
        fid.write(f'measure cre function measure = .{self.model_name}.Float_E2P_X function ="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # E2_Y
        fun_str = f'0.0'
        fid.write(f'measure cre function measure = .{self.model_name}.Float_E2P_Y function ="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # E2_Z
        fun_str = f'{self.model_name}.PwrtF13'
        fid.write(f'measure cre function measure = .{self.model_name}.Float_E2P_Z function ="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')

        
        # Tibia with respect to Femur Rotations
        fid.write('! ----- Tibiofemoral Kinematics Rotations ----- !\n')
        # Alpha
        # fun_str = f'if(TwrtF33:PI+ASIN(Float_E2_X),PI/2,-ASIN(Float_E2_X))'
        # fun_str = f'-ASIN(.{self.model_name}.Float_E2_X)'
        # fun_str = f'if(ASIN(Float_E2_X):PI/2+ASIN(Float_E2_X),PI/2,PI/2-ASIN(Float_E2_X))'
        # fun_str = f'ACOS(TwrtF33)'
        # fun_str = f'if(ASIN(Float_E2_X):-ASIN(Float_E2_X),PI/2,PI/2-ASIN(Float_E2_X))'
        fun_str = f'-ASIN(Float_E2T_X)'
        fid.write(f'measure cre function measure = .{self.model_name}.AlphaTib function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        # Beta
        fun_str = f'(PI/2)-ACOS(.{self.model_name}.TwrtF21)'
        fid.write(f'measure cre function measure = .{self.model_name}.BetaTib function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        # Gamma
        fun_str = f'-ASIN(((.{self.model_name}.TwrtF12*.{self.model_name}.Float_E2T_X)+(.{self.model_name}.TwrtF22*.{self.model_name}.Float_E2T_Y)+(.{self.model_name}.TwrtF32*.{self.model_name}.Float_E2T_Z)))'
        fid.write(f'measure cre function measure = .{self.model_name}.GammaTib function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')

        # Tibia with respect to Femur Translations
        fid.write('! ----- Tibiofemoral Kinematics Translations ----- !\n')
        # q1
        fun_str = f'.{self.model_name}.YTwrtFem'
        fid.write(f'measure cre function measure = .{self.model_name}.q1Tib function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # q2
        fun_str = f'(.{self.model_name}.Float_E2T_X*.{self.model_name}.XTwrtFem)+(.{self.model_name}.Float_E2T_Y*.{self.model_name}.YTwrtFem)+(.{self.model_name}.Float_E2T_Z*.{self.model_name}.ZTwrtFem)'
        fid.write(f'measure cre function measure = .{self.model_name}.q2Tib function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # q3
        fun_str = f'(.{self.model_name}.XTwrtFem*.{self.model_name}.TwrtF11+.{self.model_name}.YTwrtFem*.{self.model_name}.TwrtF21+.{self.model_name}.ZTwrtFem*.{self.model_name}.TwrtF31)'
        fid.write(f'measure cre function measure = .{self.model_name}.q3Tib function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')

        # Patella with respect to Femur
        fid.write('! ----- Patellofemoral Kinematics Rotations ----- !\n')
        # Alpha
        fun_str = f'-ASIN(Float_E2P_Z)'
        fid.write(f'measure cre function measure = .{self.model_name}.AlphaPat function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        # Beta
        fun_str = f'ACOS(PwrtF23)'
        fid.write(f'measure cre function measure = .{self.model_name}.BetaPat function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        # Gamma
        fun_str = f'-ASIN(((.{self.model_name}.PwrtF12*.{self.model_name}.Float_E2P_X)+(.{self.model_name}.PwrtF22*.{self.model_name}.Float_E2P_Y)+(.{self.model_name}.PwrtF32*.{self.model_name}.Float_E2P_Z)))'
        fid.write(f'measure cre function measure = .{self.model_name}.GammaPat function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')

        fid.write('! ----- Patellofemoral Kinematics Translations ----- !\n')
        # q1
        fun_str = f'.{self.model_name}.YPwrtFem'
        fid.write(f'measure cre function measure = .{self.model_name}.q1Pat function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # q2
        fun_str = f'(.{self.model_name}.Float_E2P_X*.{self.model_name}.XPwrtFem)+(.{self.model_name}.Float_E2P_Y*.{self.model_name}.YPwrtFem)+(.{self.model_name}.Float_E2P_Z*.{self.model_name}.ZPwrtFem)'
        fid.write(f'measure cre function measure = .{self.model_name}.q2Pat function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')
        # q3
        fun_str = f'(.{self.model_name}.XPwrtFem*.{self.model_name}.PwrtF13+.{self.model_name}.YPwrtFem*.{self.model_name}.PwrtF23+.{self.model_name}.ZPwrtFem*.{self.model_name}.PwrtF33)'
        fid.write(f'measure cre function measure = .{self.model_name}.q3Pat function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')

        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C3"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        fid.write('!\n')

    def create_extforces(self):
        cmd_file = self.cmd_path("04_create_extforces")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_create_extforces(fid)
        self.run_adams(cmd_file)
    def _write_create_extforces(self, fid):
        # Read binary model
        input_bin_name = f"{self.subject}_C3"
        fid.write(f'file bin read file="{self.bin_dir}/{input_bin_name}.bin" \n!\n!\n')

        

        
        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C4"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        fid.write('!\n')


    def create_simulation(self):
        cmd_file = self.cmd_path("05_create_simulation")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_create_simulation(fid)
        self.run_adams(cmd_file)

    def _write_create_simulation(self, fid):
        # Read binary model
        input_bin_name = f"{self.subject}_C4"
        fid.write(f'file bin read file="{self.bin_dir}/{input_bin_name}.bin" \n!\n!\n')

        # Simulation
        fid.write('! ----- Inverse Kinematics Simulation ----- !\n')
        totalTime = self.mocap_data['Time'].values[-1]
        print(f"Total simulation time: {totalTime:.2f} seconds")
        # fid.write(f'simulation single_run transient type=dynamic initial_static=no duration={totalTime} step_size=0.01\n!\n')
        fid.write(f'simulation single_run transient type=dynamic initial_static=no duration={totalTime} number_of_steps = 2000\n!\n')

        
        # Export Analysis
        xvar = ['AlphaTib', 'BetaTib', 'GammaTib', 'q1Tib', 'q2Tib', 'q3Tib', 'AlphaPat', 'BetaPat', 'GammaPat', 'q1Pat', 'q2Pat', 'q3Pat']
        fid.write('! ----- Export Analysis ----- !\n')
        fid.write('xy_plot template modify plot=.plot_1 auto_title=yes auto_subtitle=yes auto_date=yes auto_analysis_name=yes table=no\n')
        fid.write('xy_plot template clear plot=.plot_1\n')
        for kvar in range(len(xvar)):
            fid.write(f'xy_plot curve create curve=.plot_1.curve_{kvar+1} \
                      create_page=no calculate_axis_limits=no dmeasure=.{self.model_name}.{xvar[kvar]} \
                      run=.{self.model_name}.Last_Run auto_axis=UNITS\n')
        fid.write('xy_plot template calculate_axis_limits plot_name=.plot_1\n')
        fid.write('file table write  &\n')
        fid.write(f'file_name = "{self.output_dir}/{self.model_name}" &\n')
        fid.write('plot_name = .plot_1 &\n')
        fid.write('format = spreadsheet\n!\n')

        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C5"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        fid.write('!\n')


    # ------------------------------------------------
    # ----------------- Create Motions ---------------
    # ------------------------------------------------
    def create_motions(self,check_motion=True):
        # ────────────────────────────────
        header = {}
        data_start_line = None
        lines = []

        trc_files = list(self.motion_dir.glob("*.trc"))
        trc_file = self.motion_dir / trc_files[0] if trc_files else None
        print(f"Found {len(trc_files)} .trc files in {self.motion_dir}")
        print("Files:", [f.name for f in trc_files])
        
        # --------- Header -----------------
        with open(trc_file, 'r', encoding='utf-8') as f:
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
            with open(trc_file, 'r', encoding='utf-8') as f:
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
        
        output_csv = str(self.motion_dir / f"{self.name}_markers.csv")
        df.to_csv(output_csv, index=False)
        self.mocap_data = df

        if check_motion:
            # Check if the motion file exists and is valid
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
            fig.suptitle(f'Six Markers – X, Y, Z Coordinates vs Time\n({trc_files[0]}.trc)', fontsize=14)
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # make room for suptitle
            plt.show()

    def postprocess(self):
        """Post-process the Inverse Kinematics data"""
        print(f"Post-processing inverse kinematics data for {self.name}")

        ik_output = pd.read_csv(self.output_dir / f"{self.model_name}.tab", sep='\t', skiprows=1)
        ik_output.columns = [col.strip() for col in ik_output.columns]  # Clean column names

        # Example: Plot Time vs. Alpha
        plt.figure(figsize=(10, 6))
        plt.plot(ik_output['Time'], ik_output['AlphaTib'], label='AlphaTib')
        plt.plot(ik_output['Time'], ik_output['BetaPat'], label='BetaPat')
        plt.plot(ik_output['Time'], ik_output['GammaTib'], label='GammaTib')
        plt.xlabel('Time')
        plt.ylabel('Angle (degrees)')
        plt.title('AlphaTib, BetaPat, and GammaTib over Time')
        plt.legend()
        plt.show()

        # Example: Basic stats
        print(ik_output.describe())

        # For correlations (useful for stats)
        print(ik_output.corr())

    def run(self):
        """Call this once per case – it does everything in the correct order"""
        print(f"\n=== Starting pipeline for {self.name} ===")


        self.create_motions(check_motion=False)            # uncomment when you need it
        # return
        # self.import_bones()      # step 1
        self.create_markers()    # step 2
        self.create_measures(check_acs=False)   # step 3
        # self.create_simulation()  # step 4
        self.postprocess()       # step 5

        print(f"=== Finished {self.name} ===\n")