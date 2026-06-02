# import adamotion as adm
# study = r'S:\BiomechanicsResearch\groupImhauser\Modeling\TKA modeling projects\Zimmer Persona PS - CPS -UC - MC\PFJ-Inverse-Kinematics'
# study = r'C:/temp/PFJ-Inverse-Kinematics/'
# adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"
# sub = "TTOS07"
# case = "T01"
# subcase = adm.Adamotion(sub, case, 'L', study, adams_exe)
# subcase.run()



study = r'C:/temp/PFJ-Inverse-Kinematics/'
adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"
sub = "TKAS00"
case = "Intact_cLatMenisc_TF1PF0_T1"
from adamotions import Adamotions
subcase = Adamotions(sub, case, 'L', study, adams_exe)

# subcase.process_load()          # step 6
subcase.create_motions(check_motion=True)      # step 0

# subcase.import_bones()      # step 1
subcase.create_markers()    #q step 2
subcase.create_measures(check_acs=True)   # step 3
# subcase.create_extforces()  # step 5

subcase.create_simulation()  # step 4
subcase.postprocess_ik()       # postprocessq