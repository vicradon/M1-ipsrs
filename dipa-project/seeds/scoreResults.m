function scores = scoreResults(results, outFile)
    e   = results.predicted - results.truth;  % Signed error, in seeds
    pctErr = 100 * e ./ results.truth;            % Signed % error (+ = over-count)
    valid = ~isnan(e);                           % Images with a true count

    T = table(results.filename, results.truth, results.predicted, round(pctErr, 2), ...
        'VariableNames', ["filename", "true count", "predicted count", "percentage error"]);

    scores.avgPctErr = mean(abs(pctErr(valid)));  % Average percentage error
    scores.n     = sum(valid);

    outDir = fileparts(outFile);

    if outDir ~= "" && ~isfolder(outDir)
        mkdir(outDir);
    end

    if isfile(outFile)
        delete(outFile);  % No leftover rows from older runs
    end

    writetable(T, outFile);

    % Summary under the entries, after one blank row
    summary = {"Average percentage error (%)", round(scores.avgPctErr, 2)};
    writecell(summary, outFile, "Range", sprintf("A%d", height(T) + 3));

    fprintf("Average percentage error: %.2f%% over %d images -> %s\n", ...
        scores.avgPctErr, scores.n, outFile);
end