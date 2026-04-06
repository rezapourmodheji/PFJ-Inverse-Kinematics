%% Run Automatic Knee ACS

% This script runs the function that generates automatic knee anatomical
% coordinate system generation for each subject. Both case and control
% geometries should be complete before processing. 

% Update: 2/26/2025 Reza Pourmodheji
% Update: 1/6/2025 -- Added in patella ACS 

% Mitchell Wheatley
% November 15, 2021 

clear; close all; clc

%% Inputs 
subs  = {'TTOS07'};
cases = {'T01'};
leg = {'L'};
%%
% study = 'S:\BiomechanicsResearch\groupImhauser\Modeling\TKA modeling projects\Medacta\';
study = 'C:\temp\PFJ-Inverse-Kinematics\';
studydoublebs = strrep(study,'\','\\');
codePath = 'C:\Users\pourmodhejir\Documents\GitHub\PFJ-Inverse-Kinematics\';
codedoubles = strrep(codePath,'\','\\');



%% Ensure Code Paths 
restoredefaultpath
addpath('S:\BiomechanicsResearch\groupImhauser\Tool Box\RegistrationFunctions') %general functions
addpath([codePath 'Functions\']) %cmd functions 


%%
info.batch = true;
%% Run Function 
for i = 1:length(subs)
    subject = subs{i};
    for j = 1:length(cases)
        thecase = cases{j};
%             subjectDirectory = [study 'Data_Reduced\Subjects\' subject '\' thecase '\' height '\'];
            subjectDirectory = [study 'Data_Raw\Subjects\' subject '\'];
            AutoKneeACS(codePath,  subjectDirectory , leg{i} )
    end
    disp(['Done ' subs{i} '.'])
end



%% Manual Creation 
%You will need to manually select points, you can use DesignX or Wrist
%Visualizer to easily do this. 
% sub = 'S053';
% bone = 'Tib';
% casename = 'Case';
%  
% %Points (location in mm)
% ml_1 = [73.80 -71.48 -49.48]; %right
% ml_2 = [140.64 -64.03 -41.84]; %left
% si_1 = [103.54 -62.36 -30.93]; %superior
% si_2 = [115.78 -86.19 -108.85]; %inferior
% 
% %Calc T
% v1 = unit(ml_1-ml_2);
% v3 = unit(si_1-si_2);
% v2 = unit(cross(v1,v3));
% v1 = unit(cross(v2,v3));
% if strcmp(bone,'Fem')
%     origin = si_2;
% else
%     origin = si_1;
% end
% sacs = [v3' v1' v2' origin'; 0 0 0 1];
% sacs = inv(sacs); %For use in Adams
% 
% %Save T 
% savefld = ['\\hssmain\shares\BiomechanicsResearch\groupImhauser\Modeling\UVM_2018_Models\Data_Reduced\' sub '\' casename '\model_inputs'];
% fid = fopen(fullfile(savefld,[bone '_MRI2Build.tfm']),'w');
% for j = 1:4
%     fprintf(fid,'%f %f %f %f\n',sacs(j,:));
% end
% fclose('all');
return

%% Visualize 
figure
hold on
for i = 1:length(subs)
    subject = subs{i};
    for j = 1:length(cases)
        thecase = cases{j};
        for h = 1:length(heights)
            height = heights{h};
            subjectDirectory = [study 'Data_Raw\Subjects\' subject '\'];
            transDirectory = [subjectDirectory 'model_inputs\Transformations\'];
            geomDirectory = [subjectDirectory 'Pat-Processing\'];
            % read patella
            [pts.PatIntact{i,j,h},cns.PatIntact{i,j,h}] = ...
                read_vrml_fast([geomDirectory 'PatIntact-CT' '.iv']); 
            cns.PatIntact{i,j,h} = cns.PatIntact{i,j,h}(:,1:3)+1;
            % bring in the acs 
            acs.PatIntact{i,j,h} = dlmread( [transDirectory 'PatCT2PC_reduced.tfm'] );
            
            
%             subplot(3,1,1)
            patch('Faces',cns.PatIntact{i,j,h},'Vertices',pts.PatIntact{i,j,h},...
                'FaceColor',[0.5 0.5 0.5],'edgecolor','none','FaceAlpha',0.2); hold on 
            
            plotcs_colour(inv(acs.PatIntact{i,j,h}),50,[1 0 0;0 1 0;0 0 1]); 
            axis equal
%             view([0 0])
        end
    end
    disp(['Done ' subs{i} '.'])
end

