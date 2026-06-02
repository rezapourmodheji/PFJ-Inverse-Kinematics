import numpy as np
import pyvista as pv
from registrations import (
    create_transformation_matrix,
    tfm2euler123,
    write_tfm_file,
    read_tfm_file,
)

class MeasuresMixin:
    # ------------------------------------------------
    # ----------------- Create Measures --------------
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
        self.R_CT2Pat = R_CT2Pat
        self.R_Pat2CT = R_Pat2CT
        self.e123_Pat2CT = tfm2euler123(R_Pat2CT)
        self.e123_CT2Pat = tfm2euler123(R_CT2Pat)
        



        # Tibia with respect to Femur
        TwrtF = R_CT2Fem @ R_Tib2CT # TwrtF*Fem = Tib
        self.TwrtF = TwrtF
        write_tfm_file(TwrtF , self.transforms_dir, 'TwrtF.tfm')
        TwrtF_123 = tfm2euler123(TwrtF)
        self.TwrtF_123 = TwrtF_123

        # Patella with respect to Femur
        PwrtF = R_CT2Fem @ R_Pat2CT # PwrtF*Fem = Pat
        self.PwrtF = PwrtF
        write_tfm_file(PwrtF , self.transforms_dir, 'PwrtF.tfm')
        PwrtF_123 = tfm2euler123(PwrtF)
        self.PwrtF_123 = PwrtF_123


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
        # fun_str = f'if((Float_E2T_X+1):'
        # fun_str = f'if(TwrtF33:(PI+ASIN(Float_E2T_X)),PI/2,-ASIN(Float_E2T_X))'
        # fun_str = f'-ASIN(.{self.model_name}.Float_E2_X)'
        # fun_str = f'if(ASIN(Float_E2_X):PI/2+ASIN(Float_E2_X),PI/2,PI/2-ASIN(Float_E2_X))'
        # fun_str = f'(Float_E2T_X)'
        # fun_str = f'if(ASIN(Float_E2T_X):-ASIN(Float_E2T_X),PI/2,PI/2-ASIN(Float_E2T_X))'
        fun_str = f'(ACOS(TwrtF33))'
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
        if self.side == 'L':
            fun_str = f'ACOS(PwrtF23)-PI/2'
        elif self.side == 'R':
            fun_str = f'PI/2-ACOS(PwrtF23)'
        else:
            raise ValueError("Knee side must be 'L' or 'R'")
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
        fun_str = f'(-.{self.model_name}.XPwrtFem*.{self.model_name}.PwrtF13-.{self.model_name}.YPwrtFem*.{self.model_name}.PwrtF23-.{self.model_name}.ZPwrtFem*.{self.model_name}.PwrtF33)'
        fid.write(f'measure cre function measure = .{self.model_name}.q3Pat function="{fun_str}" &\n')
        fid.write(f'    create_measure_display = no\n')
        fid.write('!\n')

        
        
        fid.write('! ----- Other Measures ----- !\n')
        fun_str = f'if(TwrtF33:(PI+ASIN(Float_E2T_X)),PI/2,-ASIN(Float_E2T_X))'
        fun_str = f'(PI+ASIN(Float_E2T_X))'
        fid.write(f'measure cre function measure = .{self.model_name}.measure_test_1 function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        
        fun_str = f'(ASIN(Float_E2T_X))'
        fid.write(f'measure cre function measure = .{self.model_name}.measure_test_2 function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        
        fun_str = f'(ACOS(Float_E2T_X))'
        fid.write(f'measure cre function measure = .{self.model_name}.measure_test_3 function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        
        fun_str = f'(ACOS(TwrtF33))'
        fid.write(f'measure cre function measure = .{self.model_name}.measure_test_4 function="{fun_str}" &\n')
        fid.write(f'    units = angle   create_measure_display = no\n')
        fid.write('!\n')
        
        
        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C3"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        fid.write('!\n')
        
        