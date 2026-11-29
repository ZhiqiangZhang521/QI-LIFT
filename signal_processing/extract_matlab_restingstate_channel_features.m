%% Electrode-level resting-state EEG preprocessing and feature extraction.

clear; clc;

cfg = struct();
cfg.sfreq = 250;
cfg.bandpass_low = 1.0;
cfg.bandpass_high = 45.0;
cfg.notch_freq = 50.0;
cfg.notch_q = 35.0;
cfg.window_seconds = 4.0;
cfg.window_overlap = 0.0;
cfg.reject_peak_to_peak_uv = 250.0;
cfg.apply_average_reference = true;
cfg.compute_sample_entropy = true;
cfg.sample_entropy_m = 2;
cfg.sample_entropy_r_factor = 0.2;
cfg.sample_entropy_target_len = 48;  % downsampled approximation for runtime
cfg.neighbor_k = 4;                 % local scalp graph degree for spatial features
cfg.max_subjects = inf;             % set to 1 for a quick dry run

matched_path = '';
eeg_dir = '';
chanloc_path = '';
out_root = '';

if isempty(matched_path) || isempty(eeg_dir) || isempty(chanloc_path) || isempty(out_root)
    error('请填写 matched_path、eeg_dir、chanloc_path 和 out_root。');
end
cfg.chanloc_path = chanloc_path;

preproc_dir = fullfile(out_root, 'preprocessed');
denoised_dir = fullfile(out_root, 'denoised');
if ~exist(preproc_dir, 'dir'), mkdir(preproc_dir); end
if ~exist(denoised_dir, 'dir'), mkdir(denoised_dir); end

if exist('readlocs', 'file') == 2
    chanlocs = load_hydrocel_chanlocs(chanloc_path);
else
    chanlocs = load_hydrocel_chanlocs_fallback(chanloc_path);
end
channel_labels = string({chanlocs.labels})';

metadata = readtable(matched_path, 'TextType', 'string');
metadata.subject_id = normalize_subject_id_column(metadata.subject_id);
if ~ismember('diagnosis', metadata.Properties.VariableNames)
    error('The matched38 metadata table does not contain a diagnosis column.');
end
metadata.diagnosis = string(metadata.diagnosis);
metadata = metadata(:, {'subject_id', 'diagnosis'});
metadata = unique(metadata, 'rows', 'stable');

subject_files = find_subject_files(eeg_dir, metadata.subject_id);
subject_count = numel(subject_files);
subject_count = min(subject_count, cfg.max_subjects);

[feature_names, feature_dict] = build_feature_dictionary(channel_labels, cfg);
neighbor_table = build_neighbor_table(chanlocs, cfg.neighbor_k);

fprintf('Matched subjects: %d\n', subject_count);
fprintf('Channels: %d, features per channel: %d, total columns: %d\n', ...
    numel(channel_labels), numel(feature_names) / numel(channel_labels), numel(feature_names));
fprintf('Output root: %s\n\n', out_root);

window_tables = cell(subject_count, 1);
subject_tables = cell(subject_count, 1);
report_tables = cell(subject_count, 1);
failed_rows = {};

for si = 1:subject_count
    subject_id = metadata.subject_id(si);
    diagnosis = metadata.diagnosis(si);
    file_path = subject_files(si);

    fprintf('[%02d/%02d] %s | %s\n', si, subject_count, subject_id, file_path);
    if strlength(file_path) == 0
        warning('Skipping subject %s because no EEG file was found.', subject_id);
        failed_rows(end + 1, :) = {subject_id, diagnosis, "", "Missing EEG file"}; %#ok<SAGROW>
        continue;
    end
    try
        raw = load_primary_eeg_matrix(file_path, cfg.sfreq);
        sfreq = raw.sfreq;
        if abs(sfreq - cfg.sfreq) > 1e-6
            warning('Subject %s has sampling rate %.3f Hz, config expects %.3f Hz.', ...
                subject_id, sfreq, cfg.sfreq);
        end

        [preprocessed_data, denoised_data, preprocessing_info] = preprocess_subject_eeg( ...
            raw.data, sfreq, chanlocs, cfg);

        preproc_stage = make_eeg_stage_struct( ...
            subject_id, diagnosis, file_path, "preprocessed", sfreq, channel_labels, ...
            chanlocs, preprocessed_data, preprocessing_info.bad_channels, ...
            'After bad-channel interpolation, before band-pass/notch filtering.');
        denoised_stage = make_eeg_stage_struct( ...
            subject_id, diagnosis, file_path, "denoised", sfreq, channel_labels, ...
            chanlocs, denoised_data, preprocessing_info.bad_channels, ...
            'After band-pass, notch filtering, and average reference.');

        save(fullfile(preproc_dir, subject_id + "_preprocessed.mat"), 'preproc_stage', '-v7.3');
        save(fullfile(denoised_dir, subject_id + "_denoised.mat"), 'denoised_stage', '-v7.3');

        [window_table, subject_table, n_windows] = extract_subject_feature_tables( ...
            denoised_data, sfreq, channel_labels, subject_id, diagnosis, file_path, ...
            preprocessing_info.bad_channel_count, cfg, feature_names);

        window_tables{si} = window_table;
        subject_tables{si} = subject_table;
        report_tables{si} = build_report_table_row( ...
            subject_id, diagnosis, file_path, raw.n_channels, size(denoised_data, 1), ...
            preprocessing_info.bad_channel_count, n_windows, sfreq, ...
            fullfile(preproc_dir, subject_id + "_preprocessed.mat"), ...
            fullfile(denoised_dir, subject_id + "_denoised.mat"));

        fprintf('    windows=%d, bad_channels=%d\n', n_windows, preprocessing_info.bad_channel_count);
    catch ME
        warning('Failed subject %s: %s', subject_id, ME.message);
        failed_rows(end + 1, :) = {subject_id, diagnosis, string(file_path), string(ME.message)}; %#ok<SAGROW>
    end
end

window_tables = window_tables(~cellfun(@isempty, window_tables));
subject_tables = subject_tables(~cellfun(@isempty, subject_tables));
report_tables = report_tables(~cellfun(@isempty, report_tables));

if isempty(subject_tables)
    error('No subject was processed successfully.');
end

window_features = vertcat(window_tables{:});
subject_features = vertcat(subject_tables{:});
report_table = vertcat(report_tables{:});

subject_features_standardized = standardize_feature_columns(subject_features, feature_names);
subject_feature_matrix = table2array(subject_features(:, feature_names));
subject_feature_matrix_standardized = table2array(subject_features_standardized(:, feature_names));

window_csv = fullfile(out_root, 'matched38_electrode_features_window_wide.csv');
subject_csv = fullfile(out_root, 'matched38_electrode_features_subject_wide.csv');
subject_std_csv = fullfile(out_root, 'matched38_electrode_features_subject_wide_standardized.csv');
dictionary_csv = fullfile(out_root, 'matched38_electrode_feature_dictionary.csv');
neighbors_csv = fullfile(out_root, 'matched38_electrode_neighbors.csv');
report_csv = fullfile(out_root, 'matched38_electrode_preprocessing_report.csv');
failed_csv = fullfile(out_root, 'matched38_electrode_failed_files.csv');
readme_path = fullfile(out_root, 'README.md');

writetable(window_features, window_csv);
writetable(subject_features, subject_csv);
writetable(subject_features_standardized, subject_std_csv);
writetable(feature_dict, dictionary_csv);
writetable(neighbor_table, neighbors_csv);
writetable(report_table, report_csv);

if ~isempty(failed_rows)
    failed_table = cell2table(failed_rows, 'VariableNames', ...
        {'subject_id', 'diagnosis', 'source_file', 'error_message'});
    writetable(failed_table, failed_csv);
end

save(fullfile(out_root, 'matched38_electrode_feature_tables.mat'), ...
    'window_features', 'subject_features', 'subject_features_standardized', ...
    'feature_dict', 'neighbor_table', 'report_table', 'failed_rows', ...
    'subject_feature_matrix', 'subject_feature_matrix_standardized', '-v7.3');

write_output_readme(readme_path, cfg, feature_dict, neighbor_table, report_table);

fprintf('\nSaved outputs to:\n%s\n', out_root);
fprintf('Window table: %s\n', window_csv);
fprintf('Subject table: %s\n', subject_csv);
fprintf('Standardized subject table: %s\n', subject_std_csv);
fprintf('Dictionary: %s\n', dictionary_csv);
fprintf('Neighbor graph: %s\n', neighbors_csv);
fprintf('Preprocessing report: %s\n', report_csv);
if ~isempty(failed_rows)
    fprintf('Failed files: %s\n', failed_csv);
end


%% ------------------------------------------------------------------------
% Local functions
% -------------------------------------------------------------------------

function subject_ids = normalize_subject_id_column(subject_ids)
    subject_ids = string(subject_ids);
    for i = 1:numel(subject_ids)
        token = regexp(subject_ids(i), '\d+', 'match', 'once');
        if isempty(token)
            subject_ids(i) = subject_ids(i);
        else
            subject_ids(i) = pad(string(token), 8, 'left', '0');
        end
    end
end


function subject_files = find_subject_files(eeg_dir, subject_ids)
    mat_files = dir(fullfile(eeg_dir, '*.mat'));
    by_subject = containers.Map('KeyType', 'char', 'ValueType', 'char');
    for i = 1:numel(mat_files)
        file_path = fullfile(mat_files(i).folder, mat_files(i).name);
        subject_id = infer_subject_id(file_path);
        if ~isKey(by_subject, char(subject_id))
            by_subject(char(subject_id)) = file_path;
        end
    end

    subject_files = strings(numel(subject_ids), 1);
    for i = 1:numel(subject_ids)
        key = char(subject_ids(i));
        if ~isKey(by_subject, key)
            subject_files(i) = "";
            warning('Missing EEG .mat file for subject %s.', subject_ids(i));
        else
            subject_files(i) = string(by_subject(key));
        end
    end
end


function subject_id = infer_subject_id(file_path)
    [~, file_name, ~] = fileparts(file_path);
    token = regexp(file_name, '^(\d{4,})', 'tokens', 'once');
    if ~isempty(token)
        subject_id = string(token{1});
    else
        subject_id = string(strrep(file_name, ' ', '_'));
    end
end


function raw = load_primary_eeg_matrix(file_path, default_sfreq)
    loaded = load(file_path);
    raw.data = [];
    raw.sfreq = default_sfreq;
    raw.n_channels = 0;
    best_score = -inf;
    names = fieldnames(loaded);
    for i = 1:numel(names)
        value = loaded.(names{i});
        if isnumeric(value) && ismatrix(value) && ~isempty(value)
            score = numel(value);
            if score > best_score
                best_score = score;
                raw.data = double(value);
            end
        end
    end
    if isempty(raw.data)
        error('No 2D numeric EEG matrix was found in %s.', file_path);
    end
    if isfield(loaded, 'samplingRate') && isscalar(loaded.samplingRate)
        raw.sfreq = double(loaded.samplingRate);
    end
    if size(raw.data, 1) > size(raw.data, 2)
        raw.data = raw.data.';
    end
    raw.n_channels = size(raw.data, 1);
end


function [preprocessed_data, denoised_data, info] = preprocess_subject_eeg(data, sfreq, chanlocs, cfg)
    data = double(data);
    n_keep = min(size(data, 1), numel(chanlocs));
    data = data(1:n_keep, :);
    chanlocs = chanlocs(1:n_keep);

    bad_channels = detect_bad_channels(data);
    if ~isempty(bad_channels)
        data = interpolate_bad_channels(data, chanlocs, bad_channels);
    end
    preprocessed_data = data;

    denoised_data = apply_band_filters_and_reference(data, sfreq, cfg);

    info = struct();
    info.bad_channels = string({chanlocs(bad_channels).labels})';
    info.bad_channel_count = numel(bad_channels);
end


function bad_idx = detect_bad_channels(data)
    channel_std = std(data, 1, 2);
    channel_ptp = max(data, [], 2) - min(data, [], 2);
    z_std = robust_zscore(channel_std);
    z_ptp = robust_zscore(channel_ptp);
    bad_mask = abs(z_std) > 3.5 | abs(z_ptp) > 3.5 | channel_std < 1e-12 | channel_ptp < 1e-12;
    bad_idx = find(bad_mask);
end


function z = robust_zscore(x)
    x = double(x(:));
    med = median(x, 'omitnan');
    madv = median(abs(x - med), 'omitnan');
    if ~isfinite(madv) || madv < 1e-12
        z = zeros(size(x));
    else
        z = 0.6745 * (x - med) ./ madv;
    end
end


function data_out = interpolate_bad_channels(data_in, chanlocs, bad_idx)
    data_out = data_in;
    good_idx = setdiff(1:size(data_in, 1), bad_idx);
    if isempty(good_idx)
        return;
    end

    positions = channel_positions(chanlocs);
    good_pos = positions(good_idx, :);
    for i = 1:numel(bad_idx)
        ch = bad_idx(i);
        ch_pos = positions(ch, :);
        dist = sqrt(sum((good_pos - ch_pos) .^ 2, 2));
        [dist_sorted, order] = sort(dist, 'ascend');
        order = order(1:min(6, numel(order)));
        dist_sorted = dist_sorted(1:numel(order));
        weights = 1 ./ max(dist_sorted .^ 2, 1e-12);
        weights = weights ./ sum(weights);
        data_out(ch, :) = weights.' * data_in(good_idx(order), :);
    end
end


function data_out = apply_band_filters_and_reference(data_in, sfreq, cfg)
    data_out = data_in;
    data_out = data_out - mean(data_out, 2, 'omitnan');

    if cfg.notch_freq > 0 && cfg.notch_freq < sfreq / 2
        w0 = cfg.notch_freq / (sfreq / 2);
        bw = w0 / cfg.notch_q;
        [b_notch, a_notch] = iirnotch(w0, bw);
        data_out = filtfilt(b_notch, a_notch, data_out.').';
    end

    [b_hp, a_hp] = butter(4, cfg.bandpass_low / (sfreq / 2), 'high');
    [b_lp, a_lp] = butter(4, cfg.bandpass_high / (sfreq / 2), 'low');
    data_out = filtfilt(b_hp, a_hp, data_out.').';
    data_out = filtfilt(b_lp, a_lp, data_out.').';

    if cfg.apply_average_reference
        data_out = data_out - mean(data_out, 1, 'omitnan');
    end
end


function pos = channel_positions(chanlocs)
    pos = nan(numel(chanlocs), 3);
    for i = 1:numel(chanlocs)
        pos(i, :) = [chanlocs(i).X, chanlocs(i).Y, chanlocs(i).Z];
    end
end


function [window_table, subject_table, n_windows] = extract_subject_feature_tables( ...
    data, sfreq, channel_labels, subject_id, diagnosis, source_file, bad_channel_count, cfg, feature_names)
    windows = segment_windows(data, sfreq, cfg.window_seconds, cfg.window_overlap, ...
        cfg.reject_peak_to_peak_uv);
    n_windows = size(windows, 1);
    if n_windows == 0
        error('No valid windows remained for subject %s.', subject_id);
    end

    neighbor_graph = build_neighbor_graph_from_labels(channel_labels, cfg.neighbor_k, cfg.chanloc_path);
    n_features = numel(feature_names);
    window_matrix = nan(n_windows, n_features);

    for wi = 1:n_windows
        window_matrix(wi, :) = compute_window_feature_vector( ...
            squeeze(windows(wi, :, :)), sfreq, neighbor_graph, cfg);
    end

    feature_table = array2table(window_matrix, 'VariableNames', feature_names);
    metadata_table = table( ...
        repmat(subject_id, n_windows, 1), repmat(diagnosis, n_windows, 1), ...
        (0:n_windows - 1)', repmat(string(source_file), n_windows, 1), ...
        repmat(bad_channel_count, n_windows, 1), ...
        'VariableNames', {'subject_id', 'diagnosis', 'window_id', 'source_file', 'bad_channel_count'});
    window_table = [metadata_table, feature_table];

    subject_matrix = mean(window_matrix, 1, 'omitnan');
    subject_feature_table = array2table(subject_matrix, 'VariableNames', feature_names);
    subject_meta = table(subject_id, diagnosis, string(source_file), bad_channel_count, n_windows, ...
        'VariableNames', {'subject_id', 'diagnosis', 'source_file', 'bad_channel_count', 'window_count'});
    subject_table = [subject_meta, subject_feature_table];
end


function windows = segment_windows(data, sfreq, window_seconds, overlap, reject_peak_to_peak_uv)
    window_samples = round(window_seconds * sfreq);
    hop_samples = round(window_samples * (1.0 - overlap));
    if hop_samples <= 0
        error('Invalid window overlap: hop size must be positive.');
    end

    n_samples = size(data, 2);
    window_list = {};
    idx = 0;
    for start_sample = 1:hop_samples:(n_samples - window_samples + 1)
        idx = idx + 1;
        window = data(:, start_sample:(start_sample + window_samples - 1));
        ptp = max(window, [], 2) - min(window, [], 2);
        if any(ptp > reject_peak_to_peak_uv) || any(~isfinite(window), 'all')
            continue;
        end
        window_list{end + 1} = window; %#ok<AGROW>
    end

    if isempty(window_list)
        windows = zeros(0, size(data, 1), window_samples);
    else
        windows = cat(3, window_list{:});
        windows = permute(windows, [3, 1, 2]);
    end
end


function feature_vector = compute_window_feature_vector(window, sfreq, neighbor_graph, cfg)
    time_mat = compute_time_features(window, cfg);
    freq_mat = compute_frequency_features(window, sfreq);
    spatial_mat = compute_spatial_features(window, sfreq, neighbor_graph);
    channel_feature_mat = [time_mat, freq_mat, spatial_mat];
    feature_vector = reshape(channel_feature_mat.', 1, []);
end


function time_mat = compute_time_features(window, cfg)
    dx = diff(window, 1, 2);
    d2x = diff(dx, 1, 2);
    var0 = var(window, 1, 2);
    var1 = var(dx, 1, 2);
    var2 = var(d2x, 1, 2);
    mobility = sqrt(var1 ./ max(var0, 1e-12));
    complexity = sqrt(var2 ./ max(var1, 1e-12)) ./ max(mobility, 1e-12);

    std_v = std(window, 1, 2);
    rms_v = sqrt(mean(window .^ 2, 2));
    ptp_v = max(window, [], 2) - min(window, [], 2);
    line_length_v = mean(abs(dx), 2);
    sample_entropy_v = nan(size(std_v));

    if cfg.compute_sample_entropy
        for ch = 1:size(window, 1)
            sample_entropy_v(ch) = sample_entropy_fast(window(ch, :), cfg);
        end
    end

    time_mat = [std_v, rms_v, ptp_v, line_length_v, var0, mobility, complexity, sample_entropy_v];
end


function se = sample_entropy_fast(x, cfg)
    x = double(x(:));
    if numel(x) > cfg.sample_entropy_target_len
        step = max(1, ceil(numel(x) / cfg.sample_entropy_target_len));
        x = x(1:step:end);
    end

    m = cfg.sample_entropy_m;
    r = cfg.sample_entropy_r_factor * std(x, 1);
    if ~isfinite(r) || r <= 0 || numel(x) < m + 2
        se = 0;
        return;
    end

    tmpl_m = embed_templates(x, m);
    tmpl_m1 = embed_templates(x, m + 1);
    b = count_template_pairs(tmpl_m, r);
    a = count_template_pairs(tmpl_m1, r);

    if b == 0
        se = NaN;
    elseif a == 0
        se = -log(1.0 / (b + eps));
    else
        se = -log((a + eps) / (b + eps));
    end
end


function templates = embed_templates(x, order)
    n = numel(x);
    if n < order
        templates = zeros(0, order);
        return;
    end
    templates = zeros(n - order + 1, order);
    for k = 1:order
        templates(:, k) = x(k:(n - order + k));
    end
end


function count = count_template_pairs(templates, tol)
    n = size(templates, 1);
    if n < 2
        count = 0;
        return;
    end
    if exist('pdist2', 'file') == 2
        d = pdist2(templates, templates, 'chebychev');
        mask = triu(d <= tol, 1);
        count = sum(mask, 'all');
    else
        count = 0;
        for i = 1:n - 1
            dist = max(abs(templates((i + 1):end, :) - templates(i, :)), [], 2);
            count = count + sum(dist <= tol);
        end
    end
end


function freq_mat = compute_frequency_features(window, sfreq)
    n_samples = size(window, 2);
    nperseg = min(512, n_samples);
    welch_win = hann(nperseg, 'periodic');
    welch_noverlap = floor(nperseg / 2);
    welch_nfft = nperseg;

    [pxx, freqs] = pwelch(window.', welch_win, welch_noverlap, welch_nfft, sfreq);
    pxx = pxx.';  % channels x frequencies

    total = integrate_band(freqs, pxx, 1.0, 45.0) + 1e-12;
    theta = integrate_band(freqs, pxx, 4.0, 8.0);
    alpha = integrate_band(freqs, pxx, 8.0, 13.0);
    beta = integrate_band(freqs, pxx, 13.0, 30.0);

    theta_rel = theta ./ total;
    alpha_rel = alpha ./ total;
    beta_rel = beta ./ total;

    freq_mat = [ ...
        theta_rel(:), alpha_rel(:), beta_rel(:), ...
        log((theta_rel(:) + 1e-12) ./ (beta_rel(:) + 1e-12)), ...
        log((alpha_rel(:) + 1e-12) ./ (beta_rel(:) + 1e-12)), ...
        log((theta_rel(:) + 1e-12) ./ (alpha_rel(:) + 1e-12)), ...
        log(((theta_rel(:) + alpha_rel(:)) + 1e-12) ./ (beta_rel(:) + 1e-12))];
end


function band = integrate_band(freqs, pxx, fmin, fmax)
    mask = freqs >= fmin & freqs <= fmax;
    if ~any(mask)
        band = zeros(size(pxx, 1), 1);
        return;
    end
    band = trapz(freqs(mask), pxx(:, mask), 2);
end


function spatial_mat = compute_spatial_features(window, sfreq, neighbor_graph)
    n_channels = size(window, 1);
    nperseg = min(256, size(window, 2));
    coh_win = hann(nperseg, 'periodic');
    coh_noverlap = floor(nperseg / 2);
    coh_nfft = nperseg;
    coh_freqs = (0:coh_nfft / 2).' * (sfreq / coh_nfft);
    alpha_mask = coh_freqs >= 8.0 & coh_freqs <= 13.0;
    beta_mask = coh_freqs >= 13.0 & coh_freqs <= 30.0;

    spatial_mat = nan(n_channels, 3);
    for ch = 1:n_channels
        nbrs = neighbor_graph.indices{ch};
        weights = neighbor_graph.weights{ch};
        if isempty(nbrs)
            continue;
        end
        corr_vals = nan(numel(nbrs), 1);
        alpha_vals = nan(numel(nbrs), 1);
        beta_vals = nan(numel(nbrs), 1);
        x = window(ch, :);
        for ni = 1:numel(nbrs)
            y = window(nbrs(ni), :);
            if std(x, 1) < 1e-12 || std(y, 1) < 1e-12
                corr_vals(ni) = 0;
                alpha_vals(ni) = 0;
                beta_vals(ni) = 0;
                continue;
            end
            corr_vals(ni) = corr(x.', y.', 'Rows', 'complete');
            coh = mscohere(x, y, coh_win, coh_noverlap, coh_nfft, sfreq);
            alpha_vals(ni) = mean(coh(alpha_mask), 'omitnan');
            beta_vals(ni) = mean(coh(beta_mask), 'omitnan');
        end
        spatial_mat(ch, 1) = weighted_nanmean(corr_vals, weights);
        spatial_mat(ch, 2) = weighted_nanmean(alpha_vals, weights);
        spatial_mat(ch, 3) = weighted_nanmean(beta_vals, weights);
    end
end


function y = weighted_nanmean(values, weights)
    valid = isfinite(values) & isfinite(weights) & weights > 0;
    if ~any(valid)
        y = NaN;
        return;
    end
    w = weights(valid);
    v = values(valid);
    y = sum(v .* w) ./ sum(w);
end


function neighbor_graph = build_neighbor_graph_from_labels(channel_labels, k, chanloc_path)
    chanlocs = load_hydrocel_chanlocs_or_parse(channel_labels, chanloc_path);
    positions = channel_positions(chanlocs);
    dist_matrix = pdist2(positions, positions);
    n_channels = numel(channel_labels);
    indices = cell(n_channels, 1);
    weights = cell(n_channels, 1);
    for ch = 1:n_channels
        dist_row = dist_matrix(ch, :);
        dist_row(ch) = inf;
        [sorted_dist, sorted_idx] = sort(dist_row, 'ascend');
        sorted_idx = sorted_idx(1:min(k, numel(sorted_idx)));
        sorted_dist = sorted_dist(1:numel(sorted_idx));
        w = 1 ./ max(sorted_dist .^ 2, 1e-12);
        w = w ./ sum(w);
        indices{ch} = sorted_idx(:);
        weights{ch} = w(:);
    end
    neighbor_graph = struct();
    neighbor_graph.indices = indices;
    neighbor_graph.weights = weights;
    neighbor_graph.labels = channel_labels;
end


function neighbor_table = build_neighbor_table(chanlocs, k)
    labels = string({chanlocs.labels})';
    pos = channel_positions(chanlocs);
    dist_matrix = pdist2(pos, pos);
    n_channels = numel(labels);
    neighbor_names = strings(n_channels, k);
    neighbor_distances = nan(n_channels, k);
    neighbor_weights = nan(n_channels, k);

    for ch = 1:n_channels
        dist_row = dist_matrix(ch, :);
        dist_row(ch) = inf;
        [sorted_dist, sorted_idx] = sort(dist_row, 'ascend');
        sorted_idx = sorted_idx(1:min(k, numel(sorted_idx)));
        sorted_dist = sorted_dist(1:numel(sorted_idx));
        w = 1 ./ max(sorted_dist .^ 2, 1e-12);
        w = w ./ sum(w);
        for j = 1:numel(sorted_idx)
            neighbor_names(ch, j) = labels(sorted_idx(j));
            neighbor_distances(ch, j) = sorted_dist(j);
            neighbor_weights(ch, j) = w(j);
        end
    end

    vars = {'channel'};
    data = {labels};
    for j = 1:k
        vars{end + 1} = sprintf('neighbor_%d', j); %#ok<AGROW>
        data{end + 1} = neighbor_names(:, j); %#ok<AGROW>
    end
    for j = 1:k
        vars{end + 1} = sprintf('distance_%d', j); %#ok<AGROW>
        data{end + 1} = neighbor_distances(:, j); %#ok<AGROW>
    end
    for j = 1:k
        vars{end + 1} = sprintf('weight_%d', j); %#ok<AGROW>
        data{end + 1} = neighbor_weights(:, j); %#ok<AGROW>
    end
    neighbor_table = table(data{:}, 'VariableNames', vars);
end


function [feature_names, feature_dict] = build_feature_dictionary(channel_labels, cfg)
    time_metrics = { ...
        'std', ...
        'rms', ...
        'peak_to_peak', ...
        'line_length', ...
        'hjorth_activity', ...
        'hjorth_mobility', ...
        'hjorth_complexity', ...
        'sample_entropy'};
    freq_metrics = { ...
        'theta_relative_power', ...
        'alpha_relative_power', ...
        'beta_relative_power', ...
        'log_theta_beta_ratio', ...
        'log_alpha_beta_ratio', ...
        'log_theta_alpha_ratio', ...
        'log_slow_fast_ratio'};
    spatial_metrics = { ...
        'local_corr', ...
        'local_alpha_coherence', ...
        'local_beta_coherence'};

    n_channels = numel(channel_labels);
    total_rows = n_channels * (numel(time_metrics) + numel(freq_metrics) + numel(spatial_metrics));
    column_index = zeros(total_rows, 1);
    column_name = strings(total_rows, 1);
    feature_family = strings(total_rows, 1);
    channel = strings(total_rows, 1);
    metric = strings(total_rows, 1);
    description = strings(total_rows, 1);

    row = 0;
    for ch = 1:n_channels
        ch_name = channel_labels(ch);
        for m = 1:numel(time_metrics)
            row = row + 1;
            metric_name = string(time_metrics{m});
            column_index(row) = row;
            column_name(row) = "eeg_" + ch_name + "_" + metric_name;
            feature_family(row) = "time_domain";
            channel(row) = ch_name;
            metric(row) = metric_name;
            description(row) = describe_feature(ch_name, metric_name, "time_domain", cfg);
        end
        for m = 1:numel(freq_metrics)
            row = row + 1;
            metric_name = string(freq_metrics{m});
            column_index(row) = row;
            column_name(row) = "eeg_" + ch_name + "_" + metric_name;
            feature_family(row) = "frequency_domain";
            channel(row) = ch_name;
            metric(row) = metric_name;
            description(row) = describe_feature(ch_name, metric_name, "frequency_domain", cfg);
        end
        for m = 1:numel(spatial_metrics)
            row = row + 1;
            metric_name = string(spatial_metrics{m});
            column_index(row) = row;
            column_name(row) = "eeg_" + ch_name + "_" + metric_name;
            feature_family(row) = "spatial_domain";
            channel(row) = ch_name;
            metric(row) = metric_name;
            description(row) = describe_feature(ch_name, metric_name, "spatial_domain", cfg);
        end
    end

    feature_dict = table(column_index, column_name, feature_family, channel, metric, description, ...
        'VariableNames', {'column_index', 'column_name', 'feature_family', 'channel', 'metric', 'description'});
    feature_names = cellstr(feature_dict.column_name);
end


function description = describe_feature(channel_name, metric_name, family, cfg)
    switch family
        case 'time_domain'
            switch metric_name
                case 'std'
                    text = 'Population standard deviation';
                case 'rms'
                    text = 'Root mean square amplitude';
                case 'peak_to_peak'
                    text = 'Peak-to-peak amplitude';
                case 'line_length'
                    text = 'Mean absolute first difference';
                case 'hjorth_activity'
                    text = 'Hjorth activity (population variance)';
                case 'hjorth_mobility'
                    text = 'Hjorth mobility';
                case 'hjorth_complexity'
                    text = 'Hjorth complexity';
                case 'sample_entropy'
                    text = sprintf('Sample entropy on a downsampled window (target_len=%d)', cfg.sample_entropy_target_len);
                otherwise
                    text = 'Time-domain feature';
            end
        case 'frequency_domain'
            switch metric_name
                case 'theta_relative_power'
                    text = 'Theta 4-8 Hz power divided by total 1-45 Hz power';
                case 'alpha_relative_power'
                    text = 'Alpha 8-13 Hz power divided by total 1-45 Hz power';
                case 'beta_relative_power'
                    text = 'Beta 13-30 Hz power divided by total 1-45 Hz power';
                case 'log_theta_beta_ratio'
                    text = 'log(theta_relative_power / beta_relative_power)';
                case 'log_alpha_beta_ratio'
                    text = 'log(alpha_relative_power / beta_relative_power)';
                case 'log_theta_alpha_ratio'
                    text = 'log(theta_relative_power / alpha_relative_power)';
                case 'log_slow_fast_ratio'
                    text = 'log((theta_relative_power + alpha_relative_power) / beta_relative_power)';
                otherwise
                    text = 'Frequency-domain feature';
            end
        case 'spatial_domain'
            switch metric_name
                case 'local_corr'
                    text = sprintf('Weighted mean Pearson correlation to the %d nearest scalp neighbors', cfg.neighbor_k);
                case 'local_alpha_coherence'
                    text = sprintf('Weighted mean alpha coherence to the %d nearest scalp neighbors', cfg.neighbor_k);
                case 'local_beta_coherence'
                    text = sprintf('Weighted mean beta coherence to the %d nearest scalp neighbors', cfg.neighbor_k);
                otherwise
                    text = 'Spatial-domain feature';
            end
        otherwise
            text = 'Feature';
    end
    description = string(text + " for channel " + channel_name);
end


function table_out = standardize_feature_columns(table_in, feature_names)
    table_out = table_in;
    values = table2array(table_in(:, feature_names));
    mu = mean(values, 1, 'omitnan');
    sigma = std(values, 0, 1, 'omitnan');
    sigma(~isfinite(sigma) | sigma < 1e-12) = 1;
    z = (values - mu) ./ sigma;
    zero_var = std(values, 0, 1, 'omitnan') < 1e-12 | ~isfinite(std(values, 0, 1, 'omitnan'));
    z(:, zero_var) = 0;
    table_out(:, feature_names) = array2table(z, 'VariableNames', feature_names);
end


function report_row = build_report_table_row(subject_id, diagnosis, source_file, raw_channels, kept_channels, bad_count, window_count, sfreq, preproc_path, denoised_path)
    report_row = table(subject_id, diagnosis, string(source_file), raw_channels, kept_channels, bad_count, ...
        window_count, sfreq, string(preproc_path), string(denoised_path), ...
        'VariableNames', {'subject_id', 'diagnosis', 'source_file', 'raw_channel_count', ...
        'kept_channel_count', 'bad_channel_count', 'window_count', 'sampling_rate_hz', ...
        'preprocessed_file', 'denoised_file'});
end


function stage_struct = make_eeg_stage_struct(subject_id, diagnosis, source_file, stage_name, sfreq, channel_labels, chanlocs, data, bad_channels, notes)
    stage_struct = struct();
    stage_struct.subject_id = string(subject_id);
    stage_struct.diagnosis = string(diagnosis);
    stage_struct.source_file = string(source_file);
    stage_struct.stage = string(stage_name);
    stage_struct.sfreq = sfreq;
    stage_struct.channel_labels = string(channel_labels);
    stage_struct.chanlocs = chanlocs;
    stage_struct.data = data;
    stage_struct.bad_channels = string(bad_channels);
    stage_struct.notes = string(notes);
end


function write_output_readme(readme_path, cfg, feature_dict, neighbor_table, report_table)
    lines = {
        '# Electrode-level EEG features for matched38 resting-state data'
        ''
        'This directory contains channel-level feature tables and preserved preprocessing checkpoints.'
        ''
        '## Pipeline'
        ''
        sprintf('- Sampling rate: %.1f Hz', cfg.sfreq)
        sprintf('- Band-pass: %.1f-%.1f Hz', cfg.bandpass_low, cfg.bandpass_high)
        sprintf('- Notch: %.1f Hz (Q=%.1f)', cfg.notch_freq, cfg.notch_q)
        sprintf('- Window length: %.1f s', cfg.window_seconds)
        sprintf('- Window overlap: %.1f', cfg.window_overlap)
        sprintf('- Peak-to-peak rejection: %.1f uV', cfg.reject_peak_to_peak_uv)
        sprintf('- Spatial graph degree: %d nearest neighbors per channel', cfg.neighbor_k)
        sprintf('- Sample entropy target length: %d', cfg.sample_entropy_target_len)
        ''
        '## Output tables'
        ''
        '- matched38_electrode_features_window_wide.csv'
        '- matched38_electrode_features_subject_wide.csv'
        '- matched38_electrode_features_subject_wide_standardized.csv'
        '- matched38_electrode_feature_dictionary.csv'
        '- matched38_electrode_neighbors.csv'
        '- matched38_electrode_preprocessing_report.csv'
        ''
        '## Preprocessed files'
        ''
        '- preprocessed/<subject>_preprocessed.mat'
        '- denoised/<subject>_denoised.mat'
        ''
        '## Feature families'
        ''
        sprintf('- Total feature columns: %d', height(feature_dict))
        sprintf('- Subjects processed: %d', height(report_table))
        sprintf('- Electrode neighbors per channel: %d', cfg.neighbor_k)
        ''
        'Time-domain metrics: std, rms, peak_to_peak, line_length, hjorth_activity, hjorth_mobility, hjorth_complexity, sample_entropy.'
        'Frequency-domain metrics: theta/alpha/beta relative power and log ratios.'
        'Spatial-domain metrics: local correlation, local alpha coherence, local beta coherence to nearest scalp neighbors.'
        ''};
    fid = fopen(readme_path, 'w');
    if fid < 0
        warning('Could not write README: %s', readme_path);
        return;
    end
    cleaner = onCleanup(@() fclose(fid));
    for i = 1:numel(lines)
        fprintf(fid, '%s\n', lines{i});
    end
    clear cleaner;
end


function chanlocs = load_hydrocel_chanlocs(chanloc_path)
    all_locs = readlocs(chanloc_path, 'filetype', 'sfp');
    labels = string({all_locs.labels});
    expected = "E" + string(1:128);
    chanlocs = all_locs([]);
    for i = 1:numel(expected)
        idx = find(labels == expected(i), 1);
        if isempty(idx)
            error('Missing channel %s in %s.', expected(i), chanloc_path);
        end
        chanlocs(i) = all_locs(idx); %#ok<AGROW>
    end
end


function chanlocs = load_hydrocel_chanlocs_fallback(chanloc_path)
    fid = fopen(chanloc_path, 'r');
    if fid < 0
        error('Could not open chanloc file: %s', chanloc_path);
    end
    cleaner = onCleanup(@() fclose(fid));
    raw = textscan(fid, '%s %f %f %f', 'Delimiter', {' ', '\t'}, 'MultipleDelimsAsOne', true);
    labels = string(raw{1});
    x = raw{2}; y = raw{3}; z = raw{4};
    expected = "E" + string(1:128);
    chanlocs = struct('labels', cell(numel(expected), 1), 'X', [], 'Y', [], 'Z', []);
    for i = 1:numel(expected)
        idx = find(labels == expected(i), 1);
        if isempty(idx)
            error('Missing channel %s in %s.', expected(i), chanloc_path);
        end
        chanlocs(i).labels = char(expected(i));
        chanlocs(i).X = x(idx);
        chanlocs(i).Y = y(idx);
        chanlocs(i).Z = z(idx);
    end
    clear cleaner;
end


function chanlocs = load_hydrocel_chanlocs_or_parse(channel_labels, chanloc_path)
    % Helper used only for neighbor graph construction when readlocs is unavailable.
    if exist('readlocs', 'file') == 2

        chanlocs = load_hydrocel_chanlocs(chanloc_path);
    else
        % Fallback parse is only used if readlocs is unavailable.
        chanlocs = struct('labels', cell(numel(channel_labels), 1), 'X', [], 'Y', [], 'Z', []);

        parsed = load_hydrocel_chanlocs_fallback(chanloc_path);
        chanlocs = parsed(1:numel(channel_labels));
    end
end
