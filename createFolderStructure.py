# -*- coding: utf-8 -*-
"""
createFolderStructure.py
Reza Pourmodheji - Jan 2026

Creates standardized folder structure for TKA modeling projects
"""

import os

# ── Configuration ──────────────────────────────────────────────────────────────
subjects = ['TKAS00']
cases = ['Intact-noMPA', 'Intact-MPA']

# Base study path (Windows style)
# study = r'S:\BiomechanicsResearch/groupImhauser/Modeling/TKA modeling projects\Zimmer Persona PS - CPS -UC - MC/PFJ-Inverse-Kinematics'
study = r'C:/temp/PFJ-Inverse-Kinematics/'


# ── Main ───────────────────────────────────────────────────────────────────────
def create_subject_structure():
    created_count = 0
    
    for subject in subjects:
        for case in cases:
        
            # Main subject directory
            base_path = os.path.join(
                study,
                'Data_Reduced',
                'Subjects',
                subject,
                case
            )
            
            # Create main folder
            os.makedirs(base_path, exist_ok=True)
            created_count += 1 if not os.path.exists(base_path) else 0
            
            print(f"Created/checked: {base_path}")
            
            # You can uncomment and extend the subfolder structure as needed
            subfolders = [
                'bin_models',
                'contact_incidents',
                'Macros and CMD',
                'model_inputs',
                'model_outputs',
                'results',
            ]
            
            # Optional deeper structure
            deeper = {
                'model_inputs': [
                    'Geometries',
                    'Transformations',
                    'Lig_update',
                    'ligOpt' ,
                    'Motions'
                ],
                'model_outputs': [
                    'Ligaments'
                ]
            }
            
            for folder in subfolders:
                path = os.path.join(base_path, folder)
                os.makedirs(path, exist_ok=True)
                
                # Create deeper folders when applicable
                if folder in deeper:
                    for sub in deeper[folder]:
                        os.makedirs(os.path.join(path, sub), exist_ok=True)
            
            # Optional: print more detailed creation info
            # print(f"  → {folder}")

    print(f"\nFinished. Total top-level folders created/checked: {created_count}\n")


if __name__ == "__main__":
    print("Starting TKA subject folder structure creation...")
    print(f"Base study path: {study}\n")
    
    create_subject_structure()
    
    print("All done ✓")