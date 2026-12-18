clear; close all; clc;

folder = "./";

% [resHull, scoreHull] = evaluateDataset(folder, @countSeedsHull,     "results/convex_hull_results.xlsx");
% [resDist, scoreDist] = evaluateDataset(folder, @countSeedsDistanceTransform, "results/distance_transform_results.xlsx");

evaluateImage(folder, "58.jpg", @countSeedsDistanceTransform);   % single image evaluation

function [total, CHo, differenceMask] = countSeedsHull(I)
    I = im2double(I);
    I = rgb2gray(I);
    I = imgaussfilt(I);                  % gaussian filtering

    % thresholds
    T  = 0.45;
    BW = I < T;

    se = strel("disk", 30);              % disk: no diagonal stair-steps
    BW = imclose(BW, se);                % fill narrow dents and gaps
    BW = imfill(BW, "holes");            % fill interior holes
    BW = imopen(BW, se);

    CHo = bwconvhull(BW, "objects");

    % measure circularity
    AreaStats = regionprops(CHo, "Area");
    A = [AreaStats.Area];
    minArea = 0.25 * median(A);
    CHo = bwareaopen(CHo, round(minArea));

    stats = regionprops(CHo, "Circularity");
    C = [stats.Circularity];
    thr = 0.831;                         % we'd tune this
    nCircular = sum(C >= thr);

    % take difference between hull and original
    originalObjects = bwareaopen(BW, 500);
    differenceMask = CHo & ~originalObjects;
    differenceMask = imopen(differenceMask, strel("disk", 3));              % erase thin slivers
    differenceMask = bwareaopen(differenceMask, round(0.02 * median(A)));   % keep notch-sized pieces

    [~, nNotches] = bwlabel(differenceMask);
    total = nCircular + nNotches;
end

function [total, BW, seedMarks] = countSeedsDistanceTransform(I)
    I = im2double(I);
    HSV = rgb2hsv(I);                     % saturation instead of gray (shadows are gray)
    I = imgaussfilt(HSV(:,:,2));          % gaussian filtering on the saturation

    % thresholds
    T  = graythresh(I);                  
    BW = I > T;                           % seeds are more saturated than the background

    BW = imclose(BW, strel("disk", 5));   % small closing 
    BW = imfill(BW, "holes");             % fill interior holes
    BW = imopen(BW, strel("disk", 30));   % disk

    CHo = bwconvhull(BW, "objects");

    % remove small objects
    AreaStats = regionprops(CHo, "Area");
    A = [AreaStats.Area];
    CHo = bwareaopen(CHo, round(0.25 * median(A)));
    BW = BW & CHo;                        % same small objects removed from BW

    % size of one seed
    R = sqrt(median(A) / pi);             % most objects are single seeds -> median = one seed

    % one seed = one maximum of the distance map (all objects)
    DF = imgaussfilt(bwdist(~BW), max(1, 0.1 * R));                      % distance to the background
    seedMarks = imregionalmax(DF) & DF > 0.5 * R;                        % centre of each seed
    seedMarks = imdilate(seedMarks, strel("disk", round(0.5 * R))) & BW; % merge maxima of the same seed
    [~, total] = bwlabel(seedMarks);
end