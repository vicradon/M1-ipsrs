function [results, scores] = evaluateDataset(folder, counterFunction, outFile)
    files = dir(fullfile(folder, "*.jpg"));
    [~, names] = fileparts(string({files.name}));
    [~, order] = sort(str2double(names(:)));
    files = files(order);

    % True counts are optional
    gtFile = fullfile(folder, "seed_counts.csv");
    hasGT  = isfile(gtFile);

    if hasGT
        gt = readtable(gtFile, "TextType", "string"); % Columns: filename, count
    else
        warning("No true counts found at %s, skipping scoring.", gtFile);
    end

    fprintf("\n--- %s ---\n", func2str(counterFunction));

    pred  = zeros(numel(files), 1); % Predicted counts
    truth = nan(numel(files), 1);   % True counts

    for k = 1:numel(files)
        I = imread(fullfile(folder, files(k).name));
        pred(k) = counterFunction(I);

        if hasGT
            row = find(gt.filename == files(k).name, 1);

            if ~isempty(row)
                truth(k) = gt.count(row);
            end
        end

        fprintf("[%d/%d] %s: pred %d, true %d\n", ...
            k, numel(files), files(k).name, pred(k), truth(k));
    end

    filename = string({files.name})';

    results = table(filename, truth, pred, pred - truth, ...
        'VariableNames', ["filename", "truth", "predicted", "error"]);

    scores = [];

    if any(~isnan(truth))
        scores = scoreResults(results, fullfile(folder, outFile));
    end
end