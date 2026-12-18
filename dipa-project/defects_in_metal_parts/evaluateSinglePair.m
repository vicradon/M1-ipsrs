clear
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
    GT = imbinarize(G, 0.5);                                   % jpg GT -> clean binary mask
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

%% 1. top-hat: removes the uneven background
background = imopen(I, strel('disk', P.tophatRadius));
T1 = imtophat(I, strel('disk', P.tophatRadius));          % = I - background

%% 2. median filter: removes the noise
T = T1;
if P.medianSize > 1
    T = medfilt2(T, [P.medianSize P.medianSize], 'symmetric');
end

%% 3. threshold = factor x Otsu
level = min(0.999, P.threshFactor * graythresh(T));
BW0 = imbinarize(T, level);

%% 4. closing with a line: joins the pieces of a scratch
BW1 = BW0;
if P.closeLength > 1
    BW1 = imclose(BW1, strel('line', P.closeLength, P.closeAngle));
end

%% 5. area filter: removes the small noisy components
BW = BW1;
if P.minArea > 0
    [L, n] = bwlabel(BW, 8);
    if n > 0
        st = regionprops(L, 'Area');
        BW = ismember(L, find([st.Area] >= P.minArea));
    end
end

%% 6. further dilation
if P.dilateRadius > 0
    BW = imdilate(BW, strel('disk', P.dilateRadius));
end
BW = logical(BW);

%% IoU = |result AND GT| / |result OR GT| 
if hasGT
    intersection = sum(BW(:) & GT(:));
    union = sum(BW(:) | GT(:));
    if union == 0
        iou = 1;
    else
        iou = intersection / union;
    end
    fprintf('%s : IoU = %.4f\n', f, iou);
end

%% display of every step
fig = figure('Name', f, 'Units', 'pixels', 'Position', [50 50 1920 860]);
theme(fig, "light");                                       % dark text on a white background
tiledlayout(fig, 2, 5, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile, imshow(I),          title('0. Source');
nexttile, imshow(background), title(sprintf('1a. Background (disk %d)', P.tophatRadius));
nexttile, imshow(T1, []),     title('1b. Top-hat');
nexttile, imshow(T, []),      title(sprintf('2. Median %dx%d', P.medianSize, P.medianSize));
nexttile
counts = imhist(T);                                        % counts only, no plot
bar(0:255, counts, 1, 'EdgeColor', 'none'); hold on
xline(level * 255, 'r', 'LineWidth', 2); hold off
xlim([0 255]); axis square
title(sprintf('3a. %.2f x Otsu = %d', P.threshFactor, round(level * 255)));

nexttile, imshow(BW0),        title('3b. Thresholded');
nexttile, imshow(BW1),        title(sprintf('4. Closing (line %d px, %d°)', P.closeLength, P.closeAngle));
nexttile, imshow(BW),         title(sprintf('5-6. Area \\geq %d px', P.minArea));
if hasGT
    TP = BW & GT;  FP = BW & ~GT;  FN = ~BW & GT;
    CMP = uint8(cat(3, 255*(TP|FP), 255*TP, 255*(TP|FN)));   % white ok, red false, blue missed
    nexttile, imshow(GT),  title('Ground truth');
    nexttile, imshow(CMP), title(sprintf('IoU = %.3f', iou));
end

set(findall(fig, 'Type', 'axes'), 'FontSize', 14, 'Toolbar', []);
[~, base] = fileparts(f);
outDir = fullfile(pwd, 'results');
if ~isfolder(outDir), mkdir(outDir); end
exportgraphics(fig, fullfile(outDir, [base '_steps.png']), 'Resolution', 200);