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

% results = evaluateDataset(folder, 10);   % every 10th image, with overlays and error
% evaluateImage(folder, "17.jpg");         % one image, no true count

function results = evaluateDataset(folder, step)
    files = dir(fullfile(folder, "*.jpg"));
    [~, names] = fileparts(string({files.name}));
    [ids, order] = sort(str2double(names(:)));
    files = files(order);
    % we keep every step-th image
    files = files(1:step:end);
    ids   = ids(1:step:end);
    gt = readtable(fullfile(folder, "seeds.xlsx"), "VariableNamingRule", "preserve");
    gt.Properties.VariableNames = ["image", "truth"];
    pred  = zeros(numel(files), 1);   % predicted counts
    truth = nan(numel(files), 1);     % true counts
    figure("WindowState", "maximized");
    tiledlayout("flow", "TileSpacing", "compact", "Padding", "compact");
    for k = 1:numel(files)
        I = imread(fullfile(folder, files(k).name));
        [pred(k), hullMask, notchMask] = countSeeds(I);
        row = find(gt.image == ids(k), 1);
        if ~isempty(row)
            truth(k) = gt.truth(row);
        end
        % green = hull, red = counted notch
        L = uint8(hullMask) + uint8(notchMask);
        nexttile;
        imshow(labeloverlay(I, L, "Colormap", [0 1 0; 1 0 0], "Transparency", 0.6));
        if pred(k) == truth(k)
            c = [0 0.5 0];
        else
            c = [0.8 0 0];
        end
        title(sprintf("#%d: pred %d, true %d", ids(k), pred(k), truth(k)), "Color", c);
    end
    results = table(ids, truth, pred, pred - truth, ...
        'VariableNames', ["image", "truth", "predicted", "error"]);
    fprintf("Exact: %d/%d, MAE: %.2f\n", sum(pred == truth), numel(pred), ...
        mean(abs(pred - truth), "omitnan"));
end

function pred = evaluateImage(folder, filename)
    I = imread(fullfile(folder, filename));
    [pred, hullMask, notchMask] = countSeeds(I);

    % green = hull, red = counted notch
    L = uint8(hullMask) + uint8(notchMask);
    figure;
    imshow(labeloverlay(I, L, "Colormap", [0 1 0; 1 0 0], "Transparency", 0.6));
    title(sprintf("%s: %d seeds", filename, pred));

    fprintf("%s: %d seeds\n", filename, pred);
end

function [total, CHo, differenceMask] = countSeeds(I)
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
