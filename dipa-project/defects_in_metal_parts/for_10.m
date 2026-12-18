%% Project 2 - SEVERAL images: segmentation + IoU with their ground truth
%  DIPA - Digital Image Processing and Analysis
%  Press Run, select ALL the source images (Ctrl+A or Ctrl+click), then the
%  FOLDER of the ground truths (Cancel if there is no GT).
%  Nothing is displayed: figures and masks are saved in a 'results' folder
%  next to the source images, the IoU are printed in the Command Window.
%
%  Parameters: bestParams.mat (made by project2_scratches.m) if it is in the
%  current folder, otherwise the default ones (IoU 0.845 on Sc_300).
clear all
close all
clc
%% images
[files, p] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp;*.tif', 'Images'}, ...
                       'Choose the SOURCE images', 'MultiSelect', 'on');      % several images
if isequal(files, 0), return, end
if ischar(files), files = {files}; end                                        % one image -> cell too
gtDir = uigetdir(p, 'Choose the folder of the GROUND TRUTHS (Cancel if none)');
outDir = fullfile(p, 'results');                                              % results folder
if ~exist(outDir, 'dir'), mkdir(outDir); end
%% parameters
if exist('bestParams.mat', 'file')
    S = load('bestParams.mat', 'P');
    P = S.P;
    fprintf('Parameters from bestParams.mat:\n');
else
    P = struct('tophatRadius', 16, 'medianSize', 3, 'threshFactor', 0.7, ...
               'closeLength', 5, 'closeAngle', 0, 'minArea', 100, 'dilateRadius', 0);
    fprintf('Default parameters:\n');
end
disp(P);
ious = nan(numel(files), 1);                                                  % IoU of each image
for k = 1:numel(files)                                                        % loop over the images
    f = files{k};
    I = imread(fullfile(p, f));
    if size(I,3) == 3, I = rgb2gray(I); end
    if ~isa(I,'uint8'), I = im2uint8(I); end
    % ---- find the GT of this image: same name, otherwise same number
    hasGT = false;
    if ~isequal(gtDir, 0)
        fg = '';
        if exist(fullfile(gtDir, f), 'file')
            fg = f;                                                           % same file name
        else
            num = regexp(f, '\d+', 'match');                                  % e.g. Sc_300.jpg -> '300'
            gts = dir(fullfile(gtDir, '*.*'));
            for j = 1:numel(gts)
                gnum = regexp(gts(j).name, '\d+', 'match');
                if ~isempty(num) && ~isempty(gnum) && strcmp(gnum{end}, num{end})
                    fg = gts(j).name;  break
                end
            end
        end
        hasGT = ~isempty(fg);
    end
    if hasGT
        G = imread(fullfile(gtDir, fg));
        if size(G,3) == 3, G = rgb2gray(G); end
        if ~isa(G,'uint8'), G = im2uint8(G); end
        GT = im2bw(G, 0.5);                                   % jpg GT -> clean binary mask
        if ~isequal(size(GT), size(I))
            GT = imresize(GT, size(I), 'nearest');
        end
    end
    %% 1. top-hat: removes the uneven background (Lab 4)
    background = imopen(I, strel('disk', P.tophatRadius));
    T1 = imtophat(I, strel('disk', P.tophatRadius));          % = I - background
    %% 2. median filter: removes the noise (Lab 4)
    T = T1;
    if P.medianSize > 1
        T = medfilt2(T, [P.medianSize P.medianSize], 'symmetric');
    end
    %% 3. threshold = factor x Otsu (Lab 3)
    level = min(0.999, P.threshFactor * graythresh(T));
    BW0 = im2bw(T, level);
    %% 4. closing with a line: joins the pieces of a scratch (Lab 4)
    BW1 = BW0;
    if P.closeLength > 1
        BW1 = imclose(BW1, strel('line', P.closeLength, P.closeAngle));
    end
    %% 5. area filter: removes the small noisy components (Lab 7)
    BW = BW1;
    if P.minArea > 0
        [L, n] = bwlabel(BW, 8);
        if n > 0
            st = regionprops(L, 'Area');
            BW = ismember(L, find([st.Area] >= P.minArea));
        end
    end
    %% 6. optional dilation (Lab 4)
    if P.dilateRadius > 0
        BW = imdilate(BW, strel('disk', P.dilateRadius));
    end
    BW = logical(BW);
    %% IoU = |result AND GT| / |result OR GT| (Lecture 7)
    if hasGT
        inter = sum(BW(:) & GT(:));
        union = sum(BW(:) | GT(:));
        if union == 0
            iou = 1;
        else
            iou = inter / union;
        end
        ious(k) = iou;
        fprintf('%s : IoU = %.4f\n', f, iou);
    else
        fprintf('%s : no ground truth found\n', f);
    end
    %% figure of every step (not displayed, only saved)
    fig = figure('Visible', 'off', 'Name', f, 'Units', 'normalized', 'Position', [0.05 0.08 0.9 0.8]);
    subplot(2,5,1), imshow(I),          title('0. Source');
    subplot(2,5,2), imshow(background), title(sprintf('1a. Background (opening disk %d)', P.tophatRadius));
    subplot(2,5,3), imshow(T1, []),     title('1b. Top-hat = image - background');
    subplot(2,5,4), imshow(T, []),      title(sprintf('2. Median %dx%d', P.medianSize, P.medianSize));
    subplot(2,5,5), imhist(T); hold on
    yl = ylim; plot([level level] * 255, yl, 'r', 'LineWidth', 2); hold off
    title(sprintf('3a. Threshold %.2f x Otsu = %d', P.threshFactor, round(level * 255)));
    subplot(2,5,6), imshow(BW0),        title('3b. Thresholded');
    subplot(2,5,7), imshow(BW1),        title(sprintf('4. Closing (line %d px, %d deg)', P.closeLength, P.closeAngle));
    subplot(2,5,8), imshow(BW),         title(sprintf('5-6. Area >= %d px: RESULT', P.minArea));
    if hasGT
        TP = BW & GT;  FP = BW & ~GT;  FN = ~BW & GT;
        CMP = uint8(cat(3, 255*(TP|FP), 255*TP, 255*(TP|FN)));   % white ok, red false, blue missed
        subplot(2,5,9),  imshow(GT),  title('Ground truth');
        subplot(2,5,10), imshow(CMP), title(sprintf('IoU = %.3f (white ok, red false, blue missed)', iou));
    end
    %% save the figure and the mask, then close the figure
    [~, base] = fileparts(f);
    exportgraphics(fig, fullfile(outDir, [base '_steps.png']), 'Resolution', 150);  % R2020a+ (else: saveas)
    imwrite(BW, fullfile(outDir, [base '_mask.png']));
    close(fig);
end
%% summary
if any(~isnan(ious))
    fprintf('\nMean IoU on %d images = %.4f\n', sum(~isnan(ious)), mean(ious(~isnan(ious))));
end
% IoU of every image in a csv file
fid = fopen(fullfile(outDir, 'iou_results.csv'), 'w');
fprintf(fid, 'Image;IoU\n');
for k = 1:numel(files)
    fprintf(fid, '%s;%.4f\n', files{k}, ious(k));
end
fclose(fid);
fprintf('Figures, masks and iou_results.csv saved in %s\n', outDir);