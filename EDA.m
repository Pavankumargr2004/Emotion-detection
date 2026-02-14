%% Emotion Dataset EDA Script
clear;
clc;
close all;

% ---------------- SETTINGS ----------------
dataDir = "C:\Users\parun\Downloads\emotion_detection";
imageSize = [227 227 3];
emotions = {'happy', 'sad', 'angry', 'surprise', 'neutral', 'fear', 'disgust'};

% ---------------- CHECK DATA ----------------
if ~exist(dataDir, 'dir')
    error('Data directory "%s" not found.', dataDir);
end

trainDir = fullfile(dataDir, 'train');
if ~exist(trainDir, 'dir')
    error('Training subfolder "%s" not found.', trainDir);
end

fprintf('📂 Loading training images from: %s\n\n', trainDir);

% ---------------- LOAD IMAGES ----------------
imdsTrain = imageDatastore(trainDir, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Handle grayscale and resize
imdsTrain.ReadFcn = @(filename) repmat(imresize(imread(filename), imageSize(1:2)), [1 1 3]);

% ---------------- CLASS DISTRIBUTION ----------------
labelCount = countEachLabel(imdsTrain);
disp('================ CLASS DISTRIBUTION ================');
disp(labelCount);

% Calculate percentages
totalImages = sum(labelCount.Count);
labelCount.Percentage = (labelCount.Count / totalImages) * 100;

fprintf('\nTotal images: %d\n', totalImages);
disp(labelCount);

% Plot class distribution with percentages
figure('Name', 'Class Distribution', 'NumberTitle', 'off');
bar(labelCount.Count, 'FaceColor', [0.2 0.5 0.8]);
xticklabels(labelCount.Label);
xlabel('Emotion Class');
ylabel('Image Count');
title('📊 Class Distribution (Training Set)');
text(1:length(labelCount.Count), labelCount.Count, ...
    strcat(num2str(round(labelCount.Percentage, 1)), '%'), ...
    'vert', 'bottom', 'horiz', 'center', 'FontSize', 8);
grid on;

% ---------------- SAMPLE IMAGES ----------------
samplesPerClass = 5;
figure('Name', 'Sample Images per Emotion', 'NumberTitle', 'off');
for i = 1:length(emotions)
    idx = find(imdsTrain.Labels == emotions{i});
    if isempty(idx)
        continue;
    end
    for j = 1:min(samplesPerClass, numel(idx))
        subplot(length(emotions), samplesPerClass, (i-1)*samplesPerClass + j);
        imshow(readimage(imdsTrain, idx(j)));
        if j == 1
            ylabel(emotions{i}, 'FontWeight', 'bold', 'FontSize', 10);
        end
        axis off;
    end
end
sgtitle('🖼️ Sample Images from Each Emotion Class', 'FontWeight', 'bold');

% ---------------- IMAGE SIZE + COLOR ANALYSIS ----------------
numImagesToRead = min(1000, numel(imdsTrain.Files));
imgSizes = zeros(numImagesToRead, 2);
channels = zeros(numImagesToRead, 1);

for i = 1:numImagesToRead
    img = imread(imdsTrain.Files{i});
    imgSizes(i,:) = size(img, 1:2);
    channels(i) = size(img, 3);
end

% Image size stats
avgHeight = mean(imgSizes(:,1));
avgWidth = mean(imgSizes(:,2));
fprintf('\n================ IMAGE SIZE STATS ================\n');
fprintf('Average Height: %.2f px\n', avgHeight);
fprintf('Average Width : %.2f px\n', avgWidth);
fprintf('Min Height    : %d px\n', min(imgSizes(:,1)));
fprintf('Max Height    : %d px\n', max(imgSizes(:,1)));

% Plot distributions
figure('Name', 'Image Dimensions', 'NumberTitle', 'off');
subplot(1,2,1);
histogram(imgSizes(:,1), 30, 'FaceColor', [0.6 0.3 0.8]);
xlabel('Image Height (px)');
ylabel('Count');
title('Image Height Distribution');
grid on;

subplot(1,2,2);
histogram(imgSizes(:,2), 30, 'FaceColor', [0.3 0.7 0.4]);
xlabel('Image Width (px)');
ylabel('Count');
title('Image Width Distribution');
grid on;

% Plot grayscale vs RGB distribution
figure('Name', 'Image Color Mode', 'NumberTitle', 'off');
histogram(channels, 'FaceColor', [0.8 0.4 0.2]);
xticks([1 3]);
xticklabels({'Grayscale', 'RGB'});
xlabel('Color Channels');
ylabel('Count');
title('Image Color Mode Distribution');
grid on;

fprintf('\nEDA completed successfully ✅\n');
fprintf('==================================================\n');
