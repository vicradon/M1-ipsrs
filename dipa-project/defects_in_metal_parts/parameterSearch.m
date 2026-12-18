clear
close all
clc

SEARCH_PARAMETERS = true; % true = search the parameters, false = use bestParams.csv

t = helpers;

%% Folders
srcDir = uigetdir(pwd, 'Folder of the SOURCE images');
gtDir = uigetdir(srcDir, 'Folder of the GROUND TRUTH images');

%% Parameter search
if SEARCH_PARAMETERS
    pairs = t.findPairs(srcDir, gtDir);
    pairs = pairs(~cellfun(@isempty, {pairs.gt})); % Keep images with a GT

    nIm = numel(pairs);

    if nIm == 0
        error('No source / ground-truth pair found.');
    end

    fprintf('%d image pairs found, reading...\n', nIm);

    SRC = cell(nIm, 1);
    GT = cell(nIm, 1);

    for i = 1:nIm
        SRC{i} = t.readSource(pairs(i).src);
        GT{i} = t.readGT(pairs(i).gt, size(SRC{i}));
    end

    % Values tried for each parameter (one list per parameter)
    candidateValues = {
        [6 10 16 24 32], ... % 1. Top-hat disk radius
        [1 3 5], ...         % 2. Median size (1 = none)
        0.4:0.1:1.5, ...     % 3. Threshold = factor x Otsu
        1:6, ...             % 4. Closing option (see CLOSINGS)
        [0 20 50 100 150], ... % 5. Minimum area (pixels)
        [0 1]                % 6. Final dilation radius
    };

    tic

    paramsStart = t.defaultParams;

    % Honest estimate first: choose the parameters on half of the images,
    % check them on the other half
    if nIm >= 10
        searchSet = 1:2:nIm;
        checkSet = 2:2:nIm;

        paramsHalf = sweepParameters(t, SRC, GT, searchSet, paramsStart, candidateValues);
        checkIoU = mean(iouList(t, SRC, GT, checkSet, paramsHalf));

        fprintf( ...
            ['Parameters chosen on %d images, checked on %d other images: ' ...
             'mean IoU = %.4f (expected on new images)\n'], ...
            numel(searchSet), numel(checkSet), checkIoU ...
        );

        paramsStart = paramsHalf;
    end

    % Final parameters: chosen on all the images
    [params, bestIoU] = sweepParameters(t, SRC, GT, 1:nIm, paramsStart, candidateValues);

    P = t.makeParams(params);

    T = struct2table(P);
    T.bestIoU = bestIoU;
    writetable(T, 'bestParams.csv');

    fprintf( ...
        'Parameter search done in %.0f s, parameters saved in bestParams.csv\n', ...
        toc ...
    );
end

%% Evaluate IoU of every image (no figure)
evaluateDataset(srcDir, gtDir);

%% ======================= Local functions =======================

function [params, bestIoU] = sweepParameters(t, SRC, GT, idx, params, candidateValues)
    % Change one parameter at a time, keep the value that improves
    % the mean IoU, repeat until nothing improves (at most 4 sweeps)

    bestIoU = mean(iouList(t, SRC, GT, idx, params));

    for sweep = 1:4
        improved = false;

        for p = 1:numel(candidateValues)

            % The top-hat + median only depend on parameters 1 and 2.
            % For the other parameters they are computed once.
            T = {};

            if p > 2
                T = filteredImages(SRC, idx, params);
            end

            for val = candidateValues{p}
                trial = params;
                trial(p) = val;

                if isequal(trial, params)
                    continue
                end

                s = mean(iouList(t, SRC, GT, idx, trial, T));

                if s > bestIoU + 1e-6
                    bestIoU = s;
                    params = trial;
                    improved = true;

                    if p <= 2 && ~isempty(T)
                        T = {};
                    end
                end
            end
        end

        fprintf('  sweep %d: mean IoU = %.4f\n', sweep, bestIoU);

        if ~improved
            break
        end
    end
end

function T = filteredImages(SRC, idx, params)
    % Top-hat + median of the images idx (parameters 1 and 2)

    T = cell(numel(SRC), 1);

    for i = idx
        T{i} = imtophat(SRC{i}, strel('disk', params(1)));

        if params(2) > 1
            T{i} = medfilt2( ...
                T{i}, [params(2) params(2)], 'symmetric' ...
            );
        end
    end
end

function ious = iouList(t, SRC, GT, idx, params, T)
    % IoU of the images idx with the parameter vector params
    % T = already filtered images (optional)

    P = t.makeParams(params);
    ious = zeros(numel(idx), 1);

    for k = 1:numel(idx)
        i = idx(k);

        if nargin > 5 && ~isempty(T) && ~isempty(T{i})
            BW = im2bw( ...
                T{i}, min(0.999, P.threshFactor * graythresh(T{i})) ...
            );

            BW = t.postProcess(BW, P);
        else
            BW = t.segment(SRC{i}, P);
        end

        ious(k) = t.iou(BW, GT{i});
    end
end