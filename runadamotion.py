import adamotion
# study = r'S:\BiomechanicsResearch\groupImhauser\Modeling\TKA modeling projects\Zimmer Persona PS - CPS -UC - MC\PFJ-Inverse-Kinematics'
study = r'C:/temp/PFJ-Inverse-Kinematics/'
adams_exe = r"C:/Program Files/MSC.Software\Adams/2021_4_856550/common/mdi.bat"

subcase = adamotion.Adamotion("TKAP01", "T02", 'L', study, adams_exe)
# subcase = adamotion.Adamotion("TKAP01", "T01", 'L', study, adams_exe)
# print(subcase.studydfs)
subcase.run()