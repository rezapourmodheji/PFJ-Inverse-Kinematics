class BonesMixin:

    def import_bones(self):
        cmd_file = self.cmd_path("01_import_bones")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_import_bones(fid)
        self.run_adams(cmd_file)

    def _write_import_bones(self, fid):
        # paste only bone-related code here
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