function [results, scores] = evaluateDataset(folder, countFn, outFile)
    files = [dir(fullfile(folder, "*.jpg")); dir(fullfile(folder, "*.jpeg")); dir(fullfile(folder, "*.png"))];
    if isempty(files)
        warning("No images found in %s.", folder);
        results = table(); scores = [];
        return
    end
    [~, names] = fileparts(string({files.name}));
    [~, order] = sort(str2double(names(:)));
    files = files(order);

    % true counts are optional
    gtFile = fullfile(folder, "seed_counts.csv");
    hasGT  = isfile(gtFile);
    if hasGT
        gt = readtable(gtFile, "TextType", "string");   % columns: filename, count
    else
        fprintf("No true counts found at %s: saving counts only.\n", gtFile);
    end

    fprintf("\n--- %s ---\n", func2str(countFn));
    pred  = zeros(numel(files), 1);
    truth = nan(numel(files), 1);
    for k = 1:numel(files)
        I = imread(fullfile(folder, files(k).name));
        pred(k) = countFn(I);
        if hasGT
            row = find(gt.filename == files(k).name, 1);
            if ~isempty(row)
                truth(k) = gt.count(row);
            end
        end
        fprintf("[%d/%d] %s: %d seeds\n", k, numel(files), files(k).name, pred(k));
    end

    filename = string({files.name})';
    results = table(filename, truth, pred, pred - truth, ...
        'VariableNames', ["filename", "truth", "predicted", "error"]);

    scores = [];
    outPath = fullfile(folder, outFile);
    outDir = fileparts(outPath);
    if outDir ~= "" && ~isfolder(outDir), mkdir(outDir); end
    if isfile(outPath), delete(outPath); end

    if any(~isnan(truth))
        scores = scoreResults(results, outPath);
    else
        writetable(table(filename, pred, 'VariableNames', ["filename", "predicted count"]), outPath);
        fprintf("Counts saved in %s\n", outPath);
    end
end