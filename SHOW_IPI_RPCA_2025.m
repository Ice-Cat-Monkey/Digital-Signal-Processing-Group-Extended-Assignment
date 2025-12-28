clear all
close all
clc
DEBUG = 1;
%% 音频读取
[y, Fs] = audioread("LJ001-0001.wav");

% 确保是单声道
if size(y, 2) > 1
    y = mean(y, 2);
end

numSamples = length(y);
duration = numSamples / Fs;

if DEBUG == 1
    t = (0:numSamples-1) / Fs;
    figure;
    plot(t, y, 'b', 'LineWidth', 1.5);
    title('SIG ORG');
    xlim([0, duration]);
    print('SIG_ORG.tif', '-dtiff', '-r900');
end

%% 噪声生成和添加
% 设置噪声参数（控制噪声强度）
SNR_dB = 0; % 信噪比(dB)，控制噪声强度
noise = randn(numSamples, 1);
signal_power = sum(y.^2) / numSamples;
noise_power = signal_power / (10^(SNR_dB/10));

noise = noise * sqrt(noise_power / (sum(noise.^2)/numSamples));

% 添加噪声到原始信号
y_noisy = y + noise;

% 计算信噪比(SCR0)
Psignal = sum(y.^2);
Pnoise = sum(noise.^2);
SCR0 = 10 * log10(Psignal / Pnoise);

fprintf('信噪比 SCR0 = %.2f dB\n', SCR0);

%% 保存噪声波形（DEBUG=1时）
if DEBUG == 1
    figure;
    plot(t, noise, 'r', 'LineWidth', 1);
    title('SIG NOI');
    xlim([0, duration]);
    print('SIG_NOI.tif', '-dtiff', '-r900');
end

%% 保存叠加信号波形（DEBUG=1时）
if DEBUG == 1
    figure;
    plot(t, y_noisy, 'm', 'LineWidth', 1.5);
    title('SIG ORG+NOI');
    xlim([0, duration]);
    print('SIG_ORG+NOI.tif', '-dtiff', '-r900');
end

%% STFT分析（使用叠加后的信号）
windowLength = round(0.025 * Fs);
overlapLength = round(0.02 * Fs);
fftLength = max(256, 2^nextpow2(windowLength));

% 使用加噪后的信号进行STFT
[S, f, t_frame] = stft(y_noisy, Fs, 'Window', hamming(windowLength), 'OverlapLength', overlapLength, 'FFTLength', fftLength, 'FrequencyRange', 'onesided');

magnitudeSpectrogram = abs(S);
phaseSpectrogram = angle(S);

%% ================== RPCA 分解幅度谱 ==================
% 设置 RPCA 参数
lambda = 1 / sqrt(max(size(magnitudeSpectrogram))); % 正则化参数，按函数注释默认设置
mu = 10 * lambda;                                   % 增强拉格朗日参数，按默认设置
tol = 1e-6;                                         % 容差
max_iter = 1000;                                    % 最大迭代次数

fprintf('开始RPCA分解...\n');
tic;
% 对幅度谱矩阵进行 RPCA 分解
[L, S_rpca] = RPCA(magnitudeSpectrogram, lambda, mu, tol, max_iter);
toc;
fprintf('RPCA分解完成。\n');

% 确保输出为实数，修复复数报错
L = real(L);
S_rpca = real(S_rpca);

% 直接反着来：交换L和S_rpca
temp = L;
L = S_rpca;  % 现在L是稀疏部分
S_rpca = temp;  % 现在S_rpca是低秩部分

%% ================== 信号重建 ==================
% 重建低秩部分信号 (去噪后的信号) - 使用S_rpca（现在它是低秩部分）
S_complex_L = S_rpca .* exp(1i * phaseSpectrogram);
[y_L, t_istft] = istft(S_complex_L, Fs, ...
                       'Window', hamming(windowLength), ...
                       'OverlapLength', overlapLength, ...
                       'FFTLength', fftLength, ...
                       'ConjugateSymmetric', true, ...
                       'FrequencyRange', 'onesided');
y_L = real(y_L); % 确保输出为实数信号

% 重建稀疏部分信号 (分离出的噪声) - 使用L（现在它是稀疏部分）
S_complex_S = L .* exp(1i * phaseSpectrogram);
[y_S, ~] = istft(S_complex_S, Fs, ...
                 'Window', hamming(windowLength), ...
                 'OverlapLength', overlapLength, ...
                 'FFTLength', fftLength, ...
                 'ConjugateSymmetric', true, ...
                 'FrequencyRange', 'onesided');
y_S = real(y_S);

% 调整长度，确保与原始时间轴 t 对齐
len_orig = length(t);
len_L = length(y_L);
len_S = length(y_S);

% 对低秩部分调整
if len_L >= len_orig
    y_L = y_L(1:len_orig);
else
    % 如果重建信号较短，则补零
    y_L = [y_L; zeros(len_orig - len_L, 1)];
end

% 对稀疏部分调整
if len_S >= len_orig
    y_S = y_S(1:len_orig);
else
    % 如果重建信号较短，则补零
    y_S = [y_S; zeros(len_orig - len_S, 1)];
end

%% ================== 计算降噪后指标 ==================
% 计算处理后的信噪比 (SCR)
% y_L是估计的纯净信号（来自低秩部分），y_S是估计的噪声（来自稀疏部分）
P_signal_est = sum(y_L.^2);
P_noise_est = sum(y_S.^2);
SCR = 10 * log10(P_signal_est / P_noise_est);

% 计算信杂比增益 (SCRG)
SCRG = SCR - SCR0;

% 交换y_L和y_S
temp = y_L;
y_L = y_S;
y_S = temp;

% 计算线性值（功率比）
SCR0_linear = 10^(SCR0/10);  % 原始信噪比的线性值
SCR_linear = 10^(SCR/10);    % 降噪后信噪比的线性值
SCRG_linear = 10^(SCRG/10);  % 信杂比增益的线性值

fprintf('--- 处理结果 ---\n');
fprintf('原始信噪比 SCR0 = %.4f (线性值: %.4f)\n', SCR0, SCR0_linear);
fprintf('降噪后信噪比 SCR  = %.4f (线性值: %.4f)\n', SCR, SCR_linear);
fprintf('信杂比增益 SCRG  = %.4f (线性值: %.4f)\n', SCRG, SCRG_linear);

if DEBUG == 1
    % 保存低秩部分信号 (SIG_L) - 估计的原始信号
    figure;
    plot(t, y_L, 'LineWidth', 1.5);
    title('SIG L');
    xlim([0, duration]);
    print('SIG_L.tif', '-dtiff', '-r900');

    % 保存稀疏部分信号 (SIG_S) - 估计的噪声
    figure;
    plot(t, y_S, 'LineWidth', 1.5);
    title('SIG S');
    xlim([0, duration]);
    print('SIG_S.tif', '-dtiff', '-r900');
    
end