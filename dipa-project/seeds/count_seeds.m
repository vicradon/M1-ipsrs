clear; close all; clc;
% results = evaluateDataset(folder, 10);   % every 10th image, with overlays and error
evaluateImage("./", "58.jpg");         % one image, no true count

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
        [pred(k), hullMask, seedMarks] = countSeeds(I);
        row = find(gt.image == ids(k), 1);
        if ~isempty(row)
            truth(k) = gt.truth(row);
        end
    % green = hull, red = one mark per seed inside a group             % changed: comment
        L = uint8(hullMask) + uint8(seedMarks);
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
    [pred, hullMask, seedMarks] = countSeeds(I);
% green = hull, red = one mark per seed inside a group                 % changed: comment
    L = uint8(hullMask) + uint8(seedMarks);
    figure;
    imshow(labeloverlay(I, L, "Colormap", [0 1 0; 1 0 0], "Transparency", 0.6));
    title(sprintf("%s: %d seeds", filename, pred));
    fprintf("%s: %d seeds\n", filename, pred);
end

function [total, CHo, seedMarks] = countSeeds(I)
    I = im2double(I);
    HSV = rgb2hsv(I);                     % saturation instead of gray (shadows are gray)
    I = imgaussfilt(HSV(:,:,2));          % gaussian filtering on the saturation
% thresholds
    T  = graythresh(I);                   % Otsu instead of fixed 0.45
    BW = I > T;                           % seeds are more saturated than the background
    BW = imclose(BW, strel("disk", 5));   % small closing (disk 30 merged separate seeds)
    BW = imfill(BW, "holes");             % fill interior holes
    BW = imopen(BW, strel("disk", 30));   % disk: no diagonal stair-steps
    CHo = bwconvhull(BW, "objects");
% remove small objects
    AreaStats = regionprops(CHo, "Area");
    A = [AreaStats.Area];
    CHo = bwareaopen(CHo, round(0.25 * median(A)));
    BW = BW & CHo;                        % changed: same small objects removed from BW
% size of one seed
    R = sqrt(median(A) / pi);             % changed: most objects are single seeds -> median = one seed
% one seed = one maximum of the distance map (all objects)            % changed: no circularity test
    DF = imgaussfilt(bwdist(~BW), max(1, 0.1 * R));                      % distance to the background
    seedMarks = imregionalmax(DF) & DF > 0.5 * R;                        % centre of each seed
    seedMarks = imdilate(seedMarks, strel("disk", round(0.5 * R))) & BW; % merge maxima of the same seed
    [~, total] = bwlabel(seedMarks);
end