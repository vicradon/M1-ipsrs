%% Project 2 - ONE image: segmentation + IoU with its ground truth
%  DIPA - Digital Image Processing and Analysis
%  Press Run, choose the source image, then its ground truth
%  (Cancel the second window if there is no GT: only the result is shown).
%
%  Parameters: bestParams.mat (made by project2_scratches.m) if it is in the
%  current folder, otherwise the default ones (IoU 0.845 on Sc_300).

clear all
close all
clc

%% images
[f, p] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp;*.tif', 'Images'}, 'Choose the SOURCE image');
if isequal(f, 0), return, end
I = imread(fullfile(p, f));
if size(I,3) == 3, I = rgb2gray(I); end
if ~isa(I,'uint8'), I = im2uint8(I); end

[fg, pg] = uigetfile({'*.jpg;*.jpeg;*.png;*.bmp;*.tif', 'Images'}, 'Choose its GROUND TRUTH (Cancel if none)', p);
hasGT = ~isequal(fg, 0);
if hasGT
    G = imread(fullfile(pg, fg));
    if size(G,3) == 3, G = rgb2gray(G); end
    if ~isa(G,'uint8'), G = im2uint8(G); end
    GT = im2bw(G, 0.5);                                   % jpg GT -> clean binary mask
    if ~isequal(size(GT), size(I))
        GT = imresize(GT, size(I), 'nearest');
    end
end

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
    fprintf('%s : IoU = %.4f\n', f, iou);
end

%% display of every step
figure('Name', f, 'Units', 'normalized', 'Position', [0.05 0.08 0.9 0.8]);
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
