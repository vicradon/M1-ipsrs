function t = helpers
    t.readSource    = @readSource;
    t.readGT        = @readGT;
    t.findPairs     = @findPairs;
    t.segment       = @segmentScratches;
    t.postProcess   = @postProcess;
    t.iou           = @computeIoU;
    t.makeParams    = @makeParams;
    t.defaultParams = [16 3 0.7 2 100 0]; % Default values (we get IoU 0.845 on Sc_300)
end

function I = readSource(file)
    % Source image as a uint8 gray image

    I = imread(file);

    if size(I, 3) == 3
        I = rgb2gray(I);
    end

    if ~isa(I, 'uint8')
        I = im2uint8(I);
    end
end

function GT = readGT(file, sz)
    % Ground truth as a binary mask (jpg -> threshold at 128),
    % same size as the image

    G = imread(file);

    if size(G, 3) == 3
        G = rgb2gray(G);
    end

    if ~isa(G, 'uint8')
        G = im2uint8(G);
    end

    GT = imbinarize(G, 0.5);

    if ~isequal(size(GT), sz(1:2))
        GT = imresize(GT, sz(1:2), 'nearest');
    end
end

function pairs = findPairs(srcDir, gtDir)
    % Each source with its GT: same file name,
    % otherwise same number in the name

    ext = {'*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif'};

    src = [];
    gt = [];

    for e = 1:numel(ext)
        src = [src; dir(fullfile(srcDir, ext{e}))]; %#ok<AGROW>
        gt = [gt; dir(fullfile(gtDir, ext{e}))]; %#ok<AGROW>
    end

    gtNames = {};

    if ~isempty(gt)
        gtNames = {gt.name};
    end

    pairs = struct('name', {}, 'src', {}, 'gt', {});

    for k = 1:numel(src)
        name = src(k).name;

        pairs(k).name = name;
        pairs(k).src = fullfile(srcDir, name);
        pairs(k).gt = '';

        idx = find(strcmpi(gtNames, name), 1);

        if isempty(idx)
            [~, base] = fileparts(name);
            num = regexp(base, '\d+', 'match');

            for j = 1:numel(gtNames)
                [~, gb] = fileparts(gtNames{j});
                gnum = regexp(gb, '\d+', 'match');

                if ~isempty(num) && ~isempty(gnum) && ...
                        strcmp(gnum{end}, num{end})
                    idx = j;
                    break
                end
            end
        end

        if ~isempty(idx)
            pairs(k).gt = fullfile(gtDir, gtNames{idx});
        end
    end
end

function BW = segmentScratches(I, P)
    % Binary mask of the bright scratches

    T = imtophat(I, strel('disk', P.tophatRadius));

    if P.medianSize > 1
        T = medfilt2( ...
            T, [P.medianSize P.medianSize], 'symmetric' ...
        );
    end

    BW = im2bw(T, min(0.999, P.threshFactor * graythresh(T)));

    BW = postProcess(BW, P);
end

function BW = postProcess(BW, P)
    % Closing with a line, area filter, optional dilation

    if P.closeLength > 1
        BW = imclose( ...
            BW, strel('line', P.closeLength, P.closeAngle) ...
        );
    end

    if P.minArea > 0
        [L, n] = bwlabel(BW, 8);

        if n > 0
            st = regionprops(L, 'Area');
            BW = ismember(L, find([st.Area] >= P.minArea));
        end
    end

    if P.dilateRadius > 0
        BW = imdilate(BW, strel('disk', P.dilateRadius));
    end

    BW = logical(BW);
end

function iou = computeIoU(BW, GT)
    % Intersection over union

    inter = sum(BW(:) & GT(:));
    union = sum(BW(:) | GT(:));

    if union == 0
        iou = 1;
    else
        iou = inter / union;
    end
end

function P = makeParams(params)
    % Vector [radius median factor closingOption minArea dilate]
    % converted to a structure

    CLOSINGS = [
        1  0
        5  0
        9  0
        15 0
        5  90
        9  90
    ]; % [length angle], length 1 = no closing

    P = struct( ...
        'tophatRadius', params(1), ...
        'medianSize', params(2), ...
        'threshFactor', params(3), ...
        'closeLength', CLOSINGS(params(4), 1), ...
        'closeAngle', CLOSINGS(params(4), 2), ...
        'minArea', params(5), ...
        'dilateRadius', params(6) ...
    );
end