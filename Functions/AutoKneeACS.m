function AutoKneeACS(codePath, fld,leg)

% Automatic creation of anatomical coordinate systems at the femur and the
% tibia. This code will save out the text file transforms to be used later
% in ADAMS. 

%------------------------------INPUTS-------------------------------------%
% fld - folder that contains the femur and the tibia geometries 
% leg - left or right leg 

%-----------------------------OUTPUTS-------------------------------------%
% Writes the text file for the femur and the tibia saved in the
% 'model_inputs' folder of the subject file. 

% Mitchell Wheatley 
% November 15, 2021 
 
% addpath('\\hssmain\shares\BiomechanicsResearch\groupImhauser\Modeling\UVM_test\Code\Functions\')
addpath([codePath '\Functions\IVCode'])
addpath([codePath '\Functions\PolyfitnTools'])

c = dir([fld 'Pat-Processing\*.iv']); 
savefld = [fld 'model_inputs\Transformations\'];

for i = 1:size(c,1)
    %Get transform 
%     if contains(c(i).name,'Fem') && ~contains(c(i).name,'Cart') && ~contains(c(i).name,'crop')
%         femacs = getFemurACS(fullfile(c(i).folder,c(i).name),leg);
%         femacs = inv(femacs); %for use in adams
%         
%         fid = fopen(fullfile(savefld,'Fem_MRI2Build.tfm'),'w');
%         for j = 1:4
%             fprintf(fid,'%f %f %f %f\n',femacs(j,:));
%         end
%         fclose('all');
%     elseif contains(c(i).name,'Tib') && ~contains(c(i).name,'Cart') && ~contains(c(i).name,'crop')
%         tibacs = getTibiaACS(fullfile(c(i).folder,c(i).name));
%         tibacs = inv(tibacs); %for use in adams
% 
%         fid = fopen(fullfile(savefld,'Tib_MRI2Build.tfm'),'w');
%         for j = 1:4
%             fprintf(fid,'%f %f %f %f\n',tibacs(j,:));
%         end
%         fclose('all');
    if contains(c(i).name,'PatIntact-CT') %&& ~contains(c(i).name,'Cart')
        fprintf('-------------------- Here ----------------------- \n')
        patacs = patellaACS(c(i).folder,c(i).name,leg); 
        patacs = [patacs(:,3),patacs(:,1),patacs(:,2),patacs(:,4)]; 
        patacs = inv(patacs);
        
        
        % Write CT2PC with Unit for Wrap
        fid = fopen(fullfile(savefld,'PatCT2PC.tfm'),'w');
        for j = 1:4
            fprintf(fid,'%f %f %f %f\n',patacs(j,:));
            
        end
        fprintf(fid, '\n\n');
        angles = Xform2XYZ123(patacs);
        fprintf(fid, '\n');
        fprintf(fid, 'Units: mm\n');
        fprintf(fid, '# rotation x: %10.6f\n', angles(4));
        fprintf(fid, '# rotation y: %10.6f\n', angles(5));
        fprintf(fid, '# rotation z: %10.6f\n', angles(6));
        fprintf(fid, '# translation  x: %10.6f\n', angles(1));
        fprintf(fid, '# translation  y: %10.6f\n', angles(2));
        fprintf(fid, '# translation  z: %10.6f\n', angles(3));
        fclose(fid);
        
        
        % Create PC2FC with Unit for Wrap
        R_CT2FC = readXformFile([savefld 'FemCT2FC.tfm']);
        R_PC2FC = R_CT2FC*inv(patacs);
        
        fid = fopen(fullfile(savefld,'PatPC2FC.tfm'),'w');
        for j = 1:4
            fprintf(fid,'%f %f %f %f\n',R_PC2FC(j,:));
        end
        fprintf(fid, '\n\n');
        angles = Xform2XYZ123(R_PC2FC);
        fprintf(fid, '\n');
        fprintf(fid, 'Units: mm\n');
        fprintf(fid, '# rotation x: %10.6f\n', angles(4));
        fprintf(fid, '# rotation y: %10.6f\n', angles(5));
        fprintf(fid, '# rotation z: %10.6f\n', angles(6));
        fprintf(fid, '# translation  x: %10.6f\n', angles(1));
        fprintf(fid, '# translation  y: %10.6f\n', angles(2));
        fprintf(fid, '# translation  z: %10.6f\n', angles(3));
        fclose(fid);
        
        
        fid = fopen(fullfile(savefld,'PatCT2PC_reduced.tfm'),'w');
        for j = 1:4
            fprintf(fid,'%f %f %f %f\n',patacs(j,:));
            
        end
        fclose(fid);
    end
end

fclose('all');
end