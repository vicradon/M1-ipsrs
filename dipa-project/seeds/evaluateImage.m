function pred = evaluateImage(folder, filename, counterFunction)
    I = imread(fullfile(folder, filename));
    [pred, mask, marks] = counterFunction(I);

    % Green = hull (hull method) or seed mask (distance method)
    % Red = notches or seed marks
    L = uint8(mask) + uint8(marks);

    figure;
    imshow(labeloverlay(I, L, "Colormap", [0 1 0; 1 0 0], "Transparency", 0.6));

    title(sprintf("%s (%s): %d seeds", filename, func2str(counterFunction), pred), "Interpreter", "none");

    fprintf("%s (%s): %d seeds\n", filename, func2str(counterFunction), pred);
end