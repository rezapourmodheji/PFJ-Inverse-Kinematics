import geomagic.app.v3
from geomagic.app.v3.imports import *

import os
from os import path
import xlsxwriter
import numpy as np
import pandas
import shutil

'''This is a script that import the geometries and sphere to remesh and find the landmarks'''
'''Created by Reza Pourmodheji 01/22/2026'''


print(' ----------------------------------------------------------')
print(' ---------------- Running in Geomagic Wrap ----------------')
print(' ----------------------------------------------------------')
print('															  ')
print('															  ')


study = 'S:\\BiomechanicsResearch\\groupImhauser\\Modeling\\TKA modeling projects\\' + \
        'Zimmer Persona PS - CPS -UC - MC\\PFJ-Inverse-Kinematics\\'
study = r'C:\\temp\\PFJ-Inverse-Kinematics\\'



fem_spheres = ['F1','F2','F3','F4']
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# !!!!!!!!!!!!! Check here -
# !!!!!!!!!!!!! Check here -
# fem_spheres = ['F1-CT2','F2-CT2','F3-CT2','F4-CT2']
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
tib_spheres = ['T1','T2','T3','T4']
pat_spheres = ['P1','P2','P3','P4']
spheres = fem_spheres + tib_spheres + pat_spheres

subs = ['TKAS00']

def inspect_object(obj, max_value_len=60):
    """Quick & opinionated inspector"""
    print(f"Type: {type(obj).__name__}\n")
    
    print("→ Public / protected members (non-dunder):")
    public = [n for n in dir(obj) if not n.startswith('__')]
    for name in sorted(public):
        try:
            val = getattr(obj, name)
            val_str = str(val).replace('\n', ' ').strip()
            if len(val_str) > max_value_len:
                val_str = val_str[:max_value_len-3] + "..."
            print(f"  {name:<24} = {val_str}")
        except Exception as e:
            print(f"  {name:<24} → error: {e}")
    
    print("\n→ Private / magic members:")
    magic = [n for n in dir(obj) if n.startswith('__') and n.endswith('__')]
    print(", ".join(sorted(magic)) or "(none)")
    
    if hasattr(obj, '__dict__'):
        print("\n→ obj.__dict__ keys:", list(obj.__dict__.keys()))




for i in range (len(subs)):
    subject = subs[i]

    subdir = study + 'Data_Raw\\Subjects' + '\\' + subject + '\\' 
    geomdir = subdir + 'CT-Data' + '\\' + 'Geometries_CT2' + '\\'
    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    # !!!!!!!!!!!!! Check here -
    landmarkBookFile = geomdir + subject + '_' + 'landmarkBook_Trial1.xlsx'
    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    # ----------------------------------------------------------------------
    landmarkBook = xlsxwriter.Workbook(landmarkBookFile)
    landmarkSheet = landmarkBook.add_worksheet()
    data = [["feature", "X (mm)", "Y (mm)", "Z (mm)", "Body"]]
    # Open New Geomagic Wrap Session
    geo.new()
    for k in range(len(spheres)):
        sphere = spheres[k]
        geo.open(0, 1,  geomdir + 'markers' + '\\' + sphere + '.stl')
        activeModel = geoapp.getActiveModel()
        mesh = geoapp.getMesh(activeModel)
        spherecenter = mesh.centroid*1000
        data = data + [[sphere, spherecenter[0], spherecenter[1], spherecenter[2], sphere]]
    # Open New Geomagic Wrap Session
    geo.new()
    geoapp.openFile(geomdir + subject + '-Landmarks.wrp')
    # Get a list of all models in this file.
    models = geoapp.getModels()

    # Iterate through list of model.
    for model in models:
        if model.name == "Fem":
            geoapp.setActiveModel(model)

            # Get the currently selected model in the model manager.
            activeModel = geoapp.getActiveModel()
            # if activeModel.name == 'PatIntact-PC':
            print(' The active model is ', activeModel.name)
            features = geoapp.getFeatures(activeModel)
            TARGET_FEATURES = {
                # Femur landmarks
                'Fem_MidCond',
                'Fem_Head',
                'Fem_MedEpiCond',
                'Fem_LatEpiCond'
            }
            for feature in features:
                if feature.name not in TARGET_FEATURES:
                    continue
                print(f"feature = {feature.name}")
                # convert meters → mm once
                x, y, z = feature.position
                px, py, pz = x * 1000, y * 1000, z * 1000
                data.append([feature.name, px, py, pz, "Fem"])
        elif model.name == 'Tib':
            geoapp.setActiveModel(model)

            # Get the currently selected model in the model manager.
            activeModel = geoapp.getActiveModel()
            # if activeModel.name == 'PatIntact-PC':
            print(' The active model is ', activeModel.name)
            features = geoapp.getFeatures(activeModel)
            TARGET_FEATURES = {                    
                # Tibia / Fibula
                'Tib_Med',
                'Tib_Lat',
                'Tib_MidSpine',
                'Tib_Ankle'
            }
            for feature in features:
                if feature.name not in TARGET_FEATURES:
                    continue
                print(f"feature = {feature.name}")
                # convert meters → mm once
                x, y, z = feature.position
                px, py, pz = x * 1000, y * 1000, z * 1000
                data.append([feature.name, px, py, pz, "Tib"])



                    
                


    

    for row_idx, row in enumerate(data):
        for col_idx, value in enumerate(row):
            # print(row_idx, row)
            # print(col_idx, value)
            landmarkSheet.write(row_idx, col_idx, value)


    # Close the workbook to save the file
    landmarkBook.close()
    geo.new()