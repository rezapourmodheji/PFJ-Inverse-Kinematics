from registrations import (
    define_coordinate_system,
    tfm2euler123,
    write_tfm_file,
)

import numpy as np
import pandas as pd


class MarkersMixin:
    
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
        landmrks_filename = self.landmarks_dir / (self.subject + '_' + 'landmarkBook_Trial1.xlsx')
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


        if self.subject == 'TKAS00' and self.case == 'Intact_cLatMenisc_CT2':
            bone_deact = 'Fem'
            marker_deact = 'F2'
            fid.write(f'entity attr entity_name=.{self.model_name}.BUSHING_{bone_deact}_{marker_deact} active=off dependents_active=off\n')
        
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