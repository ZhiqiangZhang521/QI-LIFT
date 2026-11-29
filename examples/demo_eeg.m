%% Synthetic end-to-end EEG extraction example; no participant recordings.
repo = fileparts(fileparts(mfilename('fullpath')));
output = fullfile(repo, 'outputs', 'demo_eeg');
input_dir = fullfile(output, 'input');
if ~exist(input_dir, 'dir'), mkdir(input_dir); end
rng(42);
samplingRate = 250;
t = (0:(samplingRate * 8 - 1)) ./ samplingRate;
eeg = zeros(128, numel(t));
for channel = 1:128
    phase = rand() * 2 * pi;
    eeg(channel, :) = ...
        6 * sin(2 * pi * 10 * t + phase) + ...
        2 * sin(2 * pi * 6 * t + phase / 2) + ...
        randn(size(t));
end
save(fullfile(input_dir, '00010001_rest.mat'), 'eeg', 'samplingRate');
metadata = table("00010001", "HC", 'VariableNames', {'subject_id', 'diagnosis'});
metadata_path = fullfile(output, 'participants.csv');
writetable(metadata, metadata_path);
source = fullfile(repo, 'signal_processing', 'extract_matlab_restingstate_channel_features.m');
script = fileread(source);
escape = @(s) strrep(s, '''', '''''');
script = strrep(script, "matched_path = '';", "matched_path = '" + escape(metadata_path) + "';");
script = strrep(script, "eeg_dir = '';", "eeg_dir = '" + escape(input_dir) + "';");
script = strrep(script, "chanloc_path = '';", "chanloc_path = '" + ...
    escape(fullfile(repo, 'signal_processing', 'AdultAverageNet128_v1.sfp')) + "';");
script = strrep(script, "out_root = '';", "out_root = '" + ...
    escape(fullfile(output, 'features')) + "';");
temporary_script = fullfile(output, 'configured_extractor.m');
fid = fopen(temporary_script, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Cannot create configured example.');
fprintf(fid, '%s', script);
fclose(fid);
% Run in the base workspace: the supplied extractor begins with clear; clc.
evalin('base', sprintf('run(''%s'')', escape(temporary_script)));
% Recover paths after the source's clear command.
repo = fileparts(fileparts(mfilename('fullpath')));
features = readtable(fullfile(repo, 'outputs', 'demo_eeg', 'features', ...
    'matched38_electrode_features_subject_wide.csv'));
names = features.Properties.VariableNames;
assert(sum(startsWith(names, 'eeg_')) == 2304, 'Expected 2304 EEG descriptors.');
assert(height(features) == 1, 'Expected one synthetic participant.');
fprintf('Synthetic EEG extraction passed: 128 electrodes, 2304 descriptors.\n');
