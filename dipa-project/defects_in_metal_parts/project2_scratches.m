%% Project 2 - Scratch segmentation compared with the ground truth (IoU)
%  DIPA - Digital Image Processing and Analysis
%  ALL the images of a folder, no figure. Press Run.
%
%  1. Choose the folder of the SOURCE images, then the folder of the GT.
%  2. OPTIMIZE = true : the parameters are learnt on these images and saved
%     in bestParams.mat (fast search, a few minutes for 300 images).
%     OPTIMIZE = false: the saved parameters are used (professor's test images).
%  3. IoU of the images: mean, minimum, worst images; all in iou_results.csv.
%
%  Chain (only tools of the DIPA labs):
%    top-hat (Lab 4) -> median (Lab 4) -> factor x Otsu (Lab 3)
%    -> closing with a line (Lab 4) -> area filter regionprops/ismember (Lab 7)
%    -> optional dilation (Lab 4).   IoU = |A and B| / |A or B| (Lecture 7).
%
%  Search of the parameters: "one parameter at a time" (coordinate search).
%  Starting from the default values, each parameter is changed alone over its
%  list of values and the best one is kept; this is repeated until nothing
%  improves. About 60 evaluations instead of 10 800 for the full grid.

clear all
close all
clc

OPTIMIZE = true;    % true = learn the parameters, false = use bestParams.mat

%% folders and images
srcDir = uigetdir(pwd, 'Folder of the SOURCE images');
gtDir  = uigetdir(srcDir, 'Folder of the GROUND TRUTH images');
pairs  = findPairs(srcDir, gtDir);
pairs  = pairs(~cellfun(@isempty, {pairs.gt}));      % keep images with a GT
nIm    = numel(pairs);
if nIm == 0
    error('No source / ground-truth pair found.');
end
fprintf('%d image pairs found, reading...\n', nIm);

SRC = cell(nIm,1); GT = cell(nIm,1);
for i = 1:nIm
    I = imread(pairs(i).src);
    if size(I,3) == 3, I = rgb2gray(I); end
    if ~isa(I,'uint8'), I = im2uint8(I); end
    SRC{i} = I;
    GT{i}  = readGT(pairs(i).gt, size(I));
end

%% parameters
% values tried for each parameter (one list per parameter)
grids = { [6 10 16 24 32], ...            % 1. top-hat disk radius
          [1 3 5], ...                    % 2. median size (1 = none)
          0.4 : 0.1 : 1.5, ...            % 3. threshold = factor x Otsu
          1:6, ...                        % 4. closing option (see CLOSINGS)
          [0 20 50 100 150], ...          % 5. minimum area (pixels)
          [0 1] };                        % 6. final dilation radius
v0 = [16 3 0.7 2 100 0];                  % default values (IoU 0.845 on Sc_300)

if OPTIMIZE
    tic
    % honest estimate first: learn on half of the images, test on the other half
    if nIm >= 10
        train = 1:2:nIm;  test = 2:2:nIm;
        vT = coordinateSearch(SRC, GT, train, v0, grids);
        valIoU = mean(iouList(SRC, GT, test, vT));
        fprintf('Learnt on %d images, tested on %d OTHER images: mean IoU = %.4f (expected on new images)\n', ...
                numel(train), numel(test), valIoU);
        vStart = vT;
    else
        vStart = v0;
    end
    % final parameters: learnt on all the images
    [v, best] = coordinateSearch(SRC, GT, 1:nIm, vStart, grids);
    P = makeParams(v);
    save('bestParams.mat', 'P', 'best');
    fprintf('Optimisation done in %.0f s, parameters saved in bestParams.mat\n', toc);
else
    if exist('bestParams.mat', 'file')
        S = load('bestParams.mat', 'P');
        P = S.P;
    else
        P = makeParams(v0);
        fprintf('bestParams.mat not found: default parameters used\n');
    end
end

fprintf('\nParameters used:\n');
disp(P);

%% IoU of every image (no figure)
ious = zeros(nIm,1);
for k = 1:nIm
    ious(k) = computeIoU(segmentScratches(SRC{k}, P), GT{k});
end
fprintf('Mean IoU on %d images = %.4f   (min %.4f, max %.4f)\n', nIm, mean(ious), min(ious), max(ious));

[~, order] = sort(ious);
fprintf('Worst images:\n');
for k = 1:min(5, nIm)
    fprintf('   %-25s %.4f\n', pairs(order(k)).name, ious(order(k)));
end

fid = fopen(fullfile(srcDir, 'iou_results.csv'), 'w');
fprintf(fid, '%s;%s\n', 'Image', 'IoU');
for k = 1:nIm
    fprintf(fid, '%s;%.4f\n', pairs(k).name, ious(k));
end
fclose(fid);
fprintf('IoU of every image saved in %s\n', fullfile(srcDir, 'iou_results.csv'));


%% ======================= local functions =======================

function [v, best] = coordinateSearch(SRC, GT, idx, v, grids)
% change one parameter at a time, keep the value that improves the mean IoU,
% repeat until nothing improves (at most 4 passes)
best = mean(iouList(SRC, GT, idx, v));
for pass = 1:4
    improved = false;
    for p = 1:numel(grids)
        % the top-hat + median only depend on parameters 1 and 2:
        % for the other parameters they are computed once
        T = {};
        if p > 2
            T = filteredImages(SRC, idx, v);
        end
        for val = grids{p}
            w = v;  w(p) = val;
            if isequal(w, v), continue, end
            s = mean(iouList(SRC, GT, idx, w, T));
            if s > best + 1e-6
                best = s;  v = w;  improved = true;
                if p <= 2 && ~isempty(T), T = {}; end
            end
        end
    end
    fprintf('  pass %d: mean IoU = %.4f\n', pass, best);
    if ~improved, break, end
end
end

function T = filteredImages(SRC, idx, v)
% top-hat + median of the images idx (parameters 1 and 2 of v)
T = cell(numel(SRC),1);
for i = idx
    T{i} = imtophat(SRC{i}, strel('disk', v(1)));
    if v(2) > 1
        T{i} = medfilt2(T{i}, [v(2) v(2)], 'symmetric');
    end
end
end

function ious = iouList(SRC, GT, idx, v, T)
% IoU of the images idx with the parameter vector v
% (T = already filtered images, optional)
P = makeParams(v);
ious = zeros(numel(idx),1);
for k = 1:numel(idx)
    i = idx(k);
    if nargin > 4 && ~isempty(T) && ~isempty(T{i})
        BW = im2bw(T{i}, min(0.999, P.threshFactor * graythresh(T{i})));
        BW = postProcess(BW, P);
    else
        BW = segmentScratches(SRC{i}, P);
    end
    ious(k) = computeIoU(BW, GT{i});
end
end

function BW = segmentScratches(I, P)
% binary mask of the bright scratches
T = imtophat(I, strel('disk', P.tophatRadius));            % remove the background
if P.medianSize > 1
    T = medfilt2(T, [P.medianSize P.medianSize], 'symmetric');   % remove the noise
end
BW = im2bw(T, min(0.999, P.threshFactor * graythresh(T)));  % factor x Otsu
BW = postProcess(BW, P);
end

function BW = postProcess(BW, P)
% closing with a line, area filter, optional dilation
if P.closeLength > 1
    BW = imclose(BW, strel('line', P.closeLength, P.closeAngle));
end
if P.minArea > 0
    [L, n] = bwlabel(BW, 8);
    if n > 0
        st = regionprops(L, 'Area');
        BW = ismember(L, find([st.Area] >= P.minArea));
    end
end
if P.dilateRadius > 0
    BW = imdilate(BW, strel('disk', P.dilateRadius));
end
BW = logical(BW);
end

function P = makeParams(v)
% vector [radius median factor closingOption minArea dilate] -> structure
CLOSINGS = [1 0; 5 0; 9 0; 15 0; 5 90; 9 90];   % [length angle], length 1 = no closing
P = struct('tophatRadius', v(1), 'medianSize', v(2), 'threshFactor', v(3), ...
           'closeLength', CLOSINGS(v(4),1), 'closeAngle', CLOSINGS(v(4),2), ...
           'minArea', v(5), 'dilateRadius', v(6));
end

function iou = computeIoU(BW, GT)
% intersection over union
inter = sum(BW(:) & GT(:));
union = sum(BW(:) | GT(:));
if union == 0
    iou = 1;
else
    iou = inter / union;
end
end

function GT = readGT(file, sz)
% ground truth as a binary mask (jpg -> threshold at 128), same size as the image
G = imread(file);
if size(G,3) == 3, G = rgb2gray(G); end
if ~isa(G,'uint8'), G = im2uint8(G); end
GT = im2bw(G, 0.5);
if ~isequal(size(GT), sz(1:2))
    GT = imresize(GT, sz(1:2), 'nearest');
end
end

function pairs = findPairs(srcDir, gtDir)
% each source with its GT: same file name, otherwise same number in the name
ext = {'*.jpg','*.jpeg','*.png','*.bmp','*.tif'};
src = []; gt = [];
for e = 1:numel(ext)
    src = [src; dir(fullfile(srcDir, ext{e}))]; %#ok<AGROW>
    gt  = [gt;  dir(fullfile(gtDir,  ext{e}))]; %#ok<AGROW>
end
gtNames = {};
if ~isempty(gt), gtNames = {gt.name}; end

pairs = struct('name', {}, 'src', {}, 'gt', {});
for k = 1:numel(src)
    name = src(k).name;
    pairs(k).name = name;
    pairs(k).src  = fullfile(srcDir, name);
    pairs(k).gt   = '';
    idx = find(strcmpi(gtNames, name), 1);
    if isempty(idx)
        [~, base] = fileparts(name);
        num = regexp(base, '\d+', 'match');
        for j = 1:numel(gtNames)
            [~, gb] = fileparts(gtNames{j});
            gnum = regexp(gb, '\d+', 'match');
            if ~isempty(num) && ~isempty(gnum) && strcmp(gnum{end}, num{end})
                idx = j;
                break
            end
        end
    end
    if ~isempty(idx)
        pairs(k).gt = fullfile(gtDir, gtNames{idx});
    end
end
end