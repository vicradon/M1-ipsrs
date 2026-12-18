function ious = evaluateDataset(srcDir, gtDir)
    % IoU of every image with the parameters of bestParams.csv
    % (default parameters if the file is missing). No figure.
    % Without arguments, the two folders are asked.

    t = helpers;

    if nargin < 2
        srcDir = uigetdir(pwd, 'Folder of the SOURCE images');
        gtDir = uigetdir(srcDir, 'Folder of the GROUND TRUTH images');
    end

    pairs = t.findPairs(srcDir, gtDir);
    pairs = pairs(~cellfun(@isempty, {pairs.gt})); % Keep images with a GT

    nIm = numel(pairs);

    if nIm == 0
        error('No source / ground-truth pair found.');
    end

    %% Parameters
    if exist('bestParams.csv', 'file')
        T = readtable('bestParams.csv');
        P = table2struct(removevars(T, 'bestIoU'));
    else
        P = t.makeParams(t.defaultParams);
        fprintf('bestParams.csv not found: default parameters used\n');
    end

    fprintf('\nParameters used:\n');
    disp(P);

    %% IoU of every image
    ious = zeros(nIm, 1);

    for k = 1:nIm
        I = t.readSource(pairs(k).src);
        GT = t.readGT(pairs(k).gt, size(I));
        BW = t.segment(I, P);
        ious(k) = t.iou(BW, GT);
    end

    fprintf( ...
        'Mean IoU on %d images = %.4f   (median %.4f, min %.4f, max %.4f)\n', ...
        nIm, mean(ious), median(ious), min(ious), max(ious) ...
    );

    [~, order] = sort(ious);

    fprintf('Worst images:\n');

    for k = 1:min(5, nIm)
        fprintf('   %-25s %.4f\n', pairs(order(k)).name, ious(order(k)));
    end

    %% Export IoU results
    evaluationDir = fullfile(fileparts(srcDir), 'results', 'full_evaluation_results');
    if ~isfolder(evaluationDir), mkdir(evaluationDir); end
    xlsxFile = fullfile(evaluationDir, 'iou_results.xlsx');
    if isfile(xlsxFile), delete(xlsxFile); end % no leftover rows from older runs

    R = table(string({pairs.name})', round(ious, 4), 'VariableNames', ["Image", "IoU"]);
    writetable(R, xlsxFile);

    % summary under the entries, after one blank row
    summary = {"Mean IoU",   round(mean(ious), 4);
               "Median IoU", round(median(ious), 4)};
    writecell(summary, xlsxFile, "Range", sprintf("A%d", height(R) + 3));

    fprintf('IoU of every image saved in %s\n', xlsxFile);
end