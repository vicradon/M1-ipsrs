clear; close all; clc;

folder = "./seeds/";
files = dir(fullfile(folder, "*.jpg"));
ids   = zeros(numel(files), 1);
pred  = zeros(numel(files), 1); % a zero array with the predicted count
gt = readtable(fullfile(folder, "seeds.xlsx"), "VariableNamingRule", "preserve");
gt.Properties.VariableNames = ["image", "truth"];

for k = 1:numel(files)
    [~, name] = fileparts(files(k).name);
    ids(k)  = str2double(name);
    I       = imread(fullfile(folder, files(k).name));
    pred(k) = countSeeds(I);
    fprintf("%s: %d\n", files(k).name, pred(k));
end

results = sortrows(table(ids, pred, 'VariableNames', ["image", "predicted"]), "image");
disp(results);

function total = countSeeds(I)
    I = im2double(I);
    I = rgb2gray(I);
    I = imgaussfilt(I); % gaussian filtering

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

    thr = 0.831;                              % we'd tune this
    nCircular    = sum(C >= thr);

    % take difference between hull and original
    originalObjects = bwareaopen(BW, 500);

    differenceMask = CHo & ~originalObjects;
    differenceMask = imopen(differenceMask, strel("disk", 3));      % erase thin slivers
    differenceMask = bwareaopen(differenceMask, round(0.02 * median(A)));  % keep notch-sized pieces

    [~, nNotches] = bwlabel(differenceMask);
    total = nCircular + nNotches;
end