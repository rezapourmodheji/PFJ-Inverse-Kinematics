import numpy as np
from registrations import (
    tfm2euler123
)


class ExternalForcesMixin:
    # ------------------------------------------------
    # ------------ Create External Forces ------------
    # ------------------------------------------------
    def create_extforces(self):
        self._force_markers()
        # return
        cmd_file = self.cmd_path("04_create_extforces")
        with open(cmd_file, "w", encoding="utf-8") as fid:
            self._write_create_extforces(fid)
        self.run_adams(cmd_file)
    
    def _force_markers(self):
        # Markers for PFJ forces
        # Marker Along Anterior Posterior (ap) direction (XForm):
        markersPat_AP = self.e123_Pat2CT
        # Marker Along Proximal Distal (pd) direction (XForm):
        markersPat_PD_Transform = self.R_Pat2CT @ np.array([[0,0,1,0],[0,1,0,0],[-1,0,0,0],[0,0,0,1]])
        markersPat_PD = tfm2euler123(markersPat_PD_Transform)

        # AP Forces
        self.ForcePatAP = {
            'name': 'ForcePatAP',
            'body i': 'Pat',
            'body j': 'Pat',
            'marker i': 'ForcePatAP_i',
            'marker j': 'ForcePatAP_j',
            'location i': markersPat_AP[0:3],
            'location j': markersPat_AP[0:3],
            'orientation i': markersPat_AP[3:6],
            'orientation j': markersPat_AP[3:6],
            'function': "100*step(time,0,0,40,1)",
            'initial activity': 'off'
            }
        # PD Forces
        self.ForcePatPD = {
            'name': 'ForcePatPD',
            'body i': 'Pat',
            'body j': 'Pat',
            'marker i': 'ForcePatPD_i',
            'marker j': 'ForcePatPD_j',
            'location i': markersPat_PD[0:3],
            'location j': markersPat_PD[0:3],
            'orientation i': markersPat_PD[3:6],
            'orientation j': markersPat_PD[3:6],
            'function': "100*step(time,0,0,40,1)",
            'initial activity': 'off'
            }
        self.ExtForcesPat = [self.ForcePatAP, self.ForcePatPD]



    def _write_create_extforces(self, fid):
        # Read binary model
        input_bin_name = f"{self.subject}_C3"
        fid.write(f'file bin read file="{self.bin_dir}/{input_bin_name}.bin" \n!\n!\n')
        fid.write(f'! ----- Setting Force Graphics ----- !\n')
        fid.write(f'default force force_scale=1.0 torque_scale=1.0 display_text=no decimal_places=4 display_wireframe=no always_in_front=no\n')
        
        for force in self.ExtForcesPat:
            # Create the markers and forces for the Patella
            fid.write(f'! ----- Create the external force: {force["name"]} ----- !\n')
            fid.write('!\n')
            fid.write(f'! ----- Create the marker i for the force: {force["name"]} ----- !\n')
            fid.write(f'marker create marker=.{self.model_name}.{force["body i"]}.{force["marker i"]}    &\n')
            fid.write(f'    location = {force["location i"][0]}, {force["location i"][1]}, {force["location i"][2]}    &\n')
            fid.write(f'    orientation = {force["orientation i"][0]}, {force["orientation i"][1]}, {force["orientation i"][2]}    \n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.{force['body i']}.{force['marker i']} &\n")
            fid.write("    visibility = off\n")
            fid.write(f'! ----- Create the marker j for the force: {force["name"]} ----- !\n')
            fid.write(f'marker create marker=.{self.model_name}.{force["body j"]}.{force["marker j"]}    &\n')
            fid.write(f'    location = {force["location j"][0]}, {force["location j"][1]}, {force["location j"][2]}    &\n')
            fid.write(f'    orientation = {force["orientation j"][0]}, {force["orientation j"][1]}, {force["orientation j"][2]}    \n')
            fid.write(f"marker attributes  marker_name =.{self.model_name}.{force['body j']}.{force['marker j']} &\n")
            fid.write("    visibility = off\n")
            fid.write('!\n')
            fid.write(f'! ----- Create the force: {force["name"]} ----- !\n')
            fid.write(f'force create direct single_component_force  single_component_force_name = .{self.model_name}.{force["name"]} &\n')
            fid.write(f'    type_of_freedom = translational &\n')
            fid.write(f'    i_marker_name = .{self.model_name}.{force["body i"]}.{force["marker i"]} &\n')
            fid.write(f'    j_marker_name = .{self.model_name}.{force["body j"]}.{force["marker j"]} &\n')
            fid.write(f'    action_only = on &\n')
            fid.write(f'    function = "{force["function"]}"\n')
            fid.write("!\n")
            fid.write(f'! ----- Create graphics for force: {force["name"]} ----- !\n')
            fid.write(f'force attributes &\n')
            fid.write(f'    force_name = .{self.model_name}.{force["name"]} &\n')
            fid.write(f'    size_of_icons = 25.0\n')
            fid.write("!\n")
            fid.write(f'geometry create shape force &\n')
            fid.write(f'    force_name = .{self.model_name}.{force["name"]}_force_graphic_1 &\n')
            fid.write(f'    force_element_name = .{self.model_name}.{force["name"]} &\n')
            fid.write(f'     applied_at_marker_name = .{self.model_name}.{force["body i"]}.{force["marker i"]}\n')
            fid.write(f'geometry attributes &\n')
            fid.write(f'    geometry_name = .{self.model_name}.{force["name"]}_force_graphic_1 &\n')
            fid.write(f'    active = off\n')
            fid.write("!\n")
            fid.write(f'entity attr entity_name = .{self.model_name}.{force["name"]} active = {force["initial activity"]} dependents_active={force["initial activity"]}\n')


        fid.write('! ----- Save the binary model ----- !\n')
        output_bin_name = f"{self.subject}_C4"
        fid.write(f'file bin write file="{self.bin_dir}/{output_bin_name}.bin" \n!\n!\n')
        fid.write('!\n')