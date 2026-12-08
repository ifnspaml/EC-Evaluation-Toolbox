"""
This is a legacy library scavenged from Max Strake's code.
"""

import math

import numpy as np
import soundfile as sf
from scipy import linalg
from scipy import signal

import torch
import torchaudio.functional as F


def read_raw_file(file_path, sampling_frequency, import_type):

    s = sf.read(file_path, channels=1, samplerate=sampling_frequency, subtype='PCM_16', dtype=import_type)[0]

    return s.astype('float64')


def write_raw_file(file_path, signal, sampling_frequency):

    sf.write(file_path, signal.astype('int16'), samplerate=sampling_frequency, subtype='PCM_16')


def get_fft_frame(signal, offset, window, framing_params):

    start_idx = offset
    end_idx = offset + framing_params['frame_length']

    signal_windowed = signal[start_idx:end_idx] * window
    signal_fft_full = np.fft.fft(signal_windowed, n=framing_params['K_fft'], axis=0)
    signal_fft = signal_fft_full[0: framing_params['K_mask']]

    return signal_fft


def get_ifft_frame(signal_fft_reduced, synthesis_window, w_norm, framing_params):

    signal_ifft_temp = np.fft.irfft(signal_fft_reduced, axis=0)
    if framing_params['K_fft'] > framing_params['frame_length']:
        signal_ifft_temp = signal_ifft_temp[0:framing_params['frame_length']]
    elif framing_params['K_fft'] < framing_params['frame_length']:
        raise ValueError('Length of FFT can not be smaller than frame length')

    if synthesis_window is None:
        signal_ifft = signal_ifft_temp
    else:
        signal_ifft = signal_ifft_temp * synthesis_window / w_norm

    return signal_ifft


def extract_features(signal_fft, framing_params, train_params, train_mean=None, train_std=None, feature_type="ABS_SPEC"):

    # feature extraction and normalization
    if feature_type == "ABS_SPEC":
        x_in = np.absolute(signal_fft).astype(dtype='float32')
    elif feature_type == "REAL_IMAG_SPEC":
        x_in_temp = np.hstack((np.real(signal_fft), np.imag(signal_fft[1:-1])))
        x_in = x_in_temp.astype(dtype='float32')
        if 'PREP_ABS_FEATURES' in train_params.keys() and train_params['PREP_ABS_FEATURES']:
            x_in = np.abs(x_in)

    if 'LOG_FEATURES' in train_params.keys() and train_params['LOG_FEATURES']:
        x_in = np.log(x_in + 10 ** (-20))

    if train_params['PREP_MVN'] is True:
        x_in = (x_in - train_mean) / train_std

    return x_in


def get_CELP_WF_coefficients_frame(signal_frame, framing_params, K_fft_in, gamma1=0.92, gamma2=0.6):

    # amount of filter coefficients needed depends on sampling frequency
    if framing_params['f_s'] == 8000:
        Np = 10
    elif framing_params['f_s'] == 16000:
        Np = 16
    else:
        raise ValueError('Sampling frequency not supported by CELP weighting filter computation!')

    # --- LPC analysis for current frame
    tmp = xcorr(signal_frame, signal_frame, Np)
    autocorr_coeff = tmp[Np:2*Np+1]
    if np.sum(autocorr_coeff) == 0:
        a_lpc = np.hstack((np.array((1)), np.zeros(Np)))  #[1 zeros(1, Np)];
    else:
        a_lpc = linalg.solve_toeplitz(autocorr_coeff[:-1], autocorr_coeff[1:])

    # --- compute CELP weighting filter coefficients from LP coefficients a_lpc
    a_gamma1 = np.zeros(Np + 1)
    a_gamma1[0] = 1
    a_gamma2 = np.zeros(Np + 1)
    a_gamma2[0] = 1
    for coeff_idx in range(Np):
        a_gamma1[coeff_idx + 1] = -1* a_lpc[coeff_idx] * gamma1**(coeff_idx + 1)     # *(-1) needed because of definition of WF Function as: 1-A(z/gamma1)/1-A(z/gamma2)
        a_gamma2[coeff_idx + 1] = -1* a_lpc[coeff_idx] * gamma2**(coeff_idx + 1)

    # --- get CELP weighting filter frequency response
    h_iir_temp = signal.freqz(a_gamma1, a_gamma2, worN=K_fft_in, whole=True)[1]
    h_fft_abs_half = np.abs(h_iir_temp[:int(K_fft_in/2 + 1)])

    return h_fft_abs_half


def xcorr(x, y, maxlags=10):
    Nx = len(x)
    if Nx != len(y):
        raise ValueError('x and y must be equal length')

    c = np.correlate(x, y, mode=2)

    if maxlags is None:
        maxlags = Nx - 1

    if maxlags >= Nx or maxlags < 1:
        raise ValueError('maxlags must be None or strictly positive < %d' % Nx)

    c = c[Nx - 1 - maxlags:Nx + maxlags]

    return c


def compute_fVAD_mean(s, window, framing_params):

    # initialization and dependant variables
    signal_length = s.size
    num_frames = math.floor((signal_length - framing_params['frame_length']) / framing_params['frame_shift'])
    N_nonredundant = int(framing_params['K_fft'] / 2 + 1)

    offset = 0
    frame_energy_per_bin = np.zeros((num_frames, N_nonredundant))

    for frame_idx in range(num_frames):
        # compute non-redundant fft bins for current frame
        s_fft = get_fft_frame(s, offset, window, framing_params)
        frame_energy_per_bin[frame_idx, :] = np.abs(s_fft)**2

        offset = offset + framing_params['frame_shift']

    # fig_1 = plt.figure(figsize=(10, 8))
    # axes_1 = fig_1.add_subplot(3, 1, 1)
    # mask_plot = axes_1.imshow(np.flipud(np.transpose(frame_energy_per_bin/np.max(frame_energy_per_bin))))
    # #mask_plot.set_cmap('seismic')
    # mask_plot.set_clim(0, 0.0001)

    # #test1 = np.mean(frame_energy_per_bin, axis=0)
    # test1 = np.percentile(frame_energy_per_bin, 50, axis=0)
    # diff = frame_energy_per_bin - test1 * 1
    # fig1 = VAD1 = 1*(diff > 0)
    # axes_2 = fig_1.add_subplot(3, 1, 2)
    # axes_2.imshow(np.flipud(np.transpose(VAD1)))
    #
    # #test2 = np.mean(frame_energy_per_bin)
    # test2 = np.percentile(frame_energy_per_bin, 60, axis=0)
    # diff2 = frame_energy_per_bin - test2 * 1
    # VAD2 = 1*(diff2 > 0)
    # axes_2 = fig_1.add_subplot(3, 1, 3)
    # axes_2.imshow(np.flipud(np.transpose(VAD2)))
    #
    # VADmix = np.concatenate((VAD2[:, :50], VAD1[:, 50:]), axis=1)
    # fig_2 = plt.figure(figsize=(10, 8))
    # axes_3 = fig_2.add_subplot(1, 1, 1)
    # axes_3.imshow(np.flipud(np.transpose(VADmix)))

    # plt.show()

    return np.percentile(frame_energy_per_bin, 60, axis=0)  # np.mean(frame_energy_per_bin)


def get_features_file(y, window, framing_params, train_params, train_mean=None, train_std=None, feature_type="ABS_SPEC"):

    # initialization and dependant variables
    signal_length = y.size
    num_frames = math.floor((signal_length - framing_params['frame_length']) / framing_params['frame_shift'])

    offset = 0
    features_file = np.zeros((framing_params['feature_dim'], num_frames))

    for frame_idx in range(num_frames):

        # compute non-redundant fft bins for current frame
        y_fft = get_fft_frame(y, offset, window, framing_params)
        x_in = extract_features(y_fft, framing_params, train_params, train_mean, train_std, feature_type)
        features_file[:, frame_idx] = x_in

        offset = offset + framing_params['frame_shift']

    # append padding of left and right context for first and last frames of file
    features_file = np.concatenate((np.tile(features_file[:, 0, np.newaxis], (1, train_params['NN_TEMP_CONTEXT'][0])),
                                    features_file, np.tile(features_file[:, -1, np.newaxis], (1, train_params['NN_TEMP_CONTEXT'][1]))), axis=1)

    return features_file


def apply_masks(signal_fft, masks, train_params, framing_params):

    N_nonredundant = int(framing_params['K_fft']/2 + 1)

    if train_params['NN_COMPLEX_MASKS'] == 1:           # real and imag of complex mask are estimated
        masks_complex = (masks[:, 0:N_nonredundant]).squeeze() + 1j * np.hstack((np.array([0]), masks[:, N_nonredundant:].squeeze(), np.array([0])))
        masked_signal_fft = masks_complex * signal_fft

    #elif train_params['NN_COMPLEX_MASKS'] == 2 or train_params['NN_PARALLEL_FULLBAND_MASK'] is True:         # separate masks for real and imag of signal_fft are estimated
    elif train_params['NN_COMPLEX_MASKS'] == 2:
        masked_signal_real = masks[:, 0:N_nonredundant].squeeze() * np.real(signal_fft)
        masked_signal_imag = np.hstack((np.array([0]), masks[:, N_nonredundant:].squeeze(), np.array([0]))) * np.imag(signal_fft)
        masked_signal_fft = masked_signal_real + 1j * masked_signal_imag

    elif train_params['NN_COMPLEX_MASKS'] == 3 or train_params['NN_COMPLEX_MASKS'] == 4:
        complex_mask = masks[:, 0:N_nonredundant].squeeze() + 1j * np.hstack((np.array([0]), masks[:, N_nonredundant:].squeeze(), np.array([0])))
        if train_params['NN_COMPLEX_MASKS'] == 3:
            complex_mask = np.tanh(np.abs(complex_mask)) * complex_mask/np.abs(complex_mask)
        masked_signal_fft = complex_mask * signal_fft

    else:                                               # real masks
        masked_signal_fft = np.squeeze(masks) * signal_fft

    return masked_signal_fft


def apply_masks_CNN(signal_fft, masks, train_params, framing_params, mask_smoothing_coeff=0, c_max=1, sn_norm_add=None):

    N_nonredundant = int(framing_params['K_fft']/2 + 1)

    if mask_smoothing_coeff > 0:
        masks_smoothed = np.zeros_like(masks)
        for frame_idx in range(masks.shape[0]):
            if frame_idx == 0:
                masks_smoothed[frame_idx, :] = masks[frame_idx, :]
            else:
                masks_smoothed[frame_idx] = mask_smoothing_coeff * masks_smoothed[frame_idx-1] \
                                            + (1-mask_smoothing_coeff) * masks[frame_idx]
        masks = masks_smoothed

    if sn_norm_add is not None:
        if train_params['CNN_MASK_TYPE'] == 'UNBOUNDED_cRM' or train_params['CNN_MASK_TYPE'] == 'POL_cRM':
            complex_mask_sn = masks[:, 0:N_nonredundant].squeeze() + 1j * np.hstack((np.zeros((masks.shape[0], 1)), masks[:, N_nonredundant:].squeeze(), np.zeros((masks.shape[0], 1))))
            complex_mask_sn2 = sn_norm_add[:, 0:N_nonredundant].squeeze() + 1j * np.hstack((np.zeros((sn_norm_add.shape[0], 1)), sn_norm_add[:, N_nonredundant:].squeeze(), np.zeros((sn_norm_add.shape[0], 1))))
            if train_params['CNN_MASK_TYPE'] == 'POL_cRM':
                complex_mask_sn = c_max * np.tanh(np.abs(complex_mask_sn)) * complex_mask_sn / np.abs(complex_mask_sn)
                complex_mask_sn2 = c_max * np.tanh(np.abs(complex_mask_sn2)) * complex_mask_sn2 / np.abs(complex_mask_sn2)
            if 'DFL_SN_MASK_NORM' in train_params.keys() and train_params['DFL_SN_MASK_NORM'] == 'MAG':
                complex_mask = complex_mask_sn / (np.abs(complex_mask_sn) + np.abs(complex_mask_sn2))
            else:
                complex_mask = complex_mask_sn / (complex_mask_sn + complex_mask_sn2)
            masked_signal_fft = complex_mask * signal_fft
        else:
            raise ValueError('Given mask type currently not implemented')
    else:
        if train_params['CNN_MASK_TYPE'] == 'cMSA':          # separate masks for real and imaginary part
            masked_signal_real = masks[:, 0:N_nonredundant].squeeze() * np.real(signal_fft)
            masked_signal_imag = np.hstack((np.zeros((masks.shape[0], 1)), masks[:, N_nonredundant:].squeeze(), np.zeros((masks.shape[0], 1)))) * np.imag(signal_fft)
            masked_signal_fft = masked_signal_real + 1j * masked_signal_imag
        elif train_params['CNN_MASK_TYPE'] == 'UNBOUNDED_cRM' or train_params['CNN_MASK_TYPE'] == 'POL_cRM':
            complex_mask = masks[:, 0:N_nonredundant].squeeze() + 1j * np.hstack((np.zeros((masks.shape[0], 1)), masks[:, N_nonredundant:].squeeze(), np.zeros((masks.shape[0], 1))))
            if train_params['CNN_MASK_TYPE'] == 'POL_cRM':
                complex_mask = c_max * np.tanh(np.abs(complex_mask)) * complex_mask / np.abs(complex_mask)
            masked_signal_fft = complex_mask * signal_fft
        elif train_params['CNN_MASK_TYPE'] == 'MSA':                         # real masks
            masked_signal_fft = np.squeeze(masks) * signal_fft
        else:
            raise ValueError('Given mask type currently not implemented')

    return masked_signal_fft


def write_wav(filename, signal, fs, int_range_flag=True):

    if int_range_flag:
        # renormalize audio data from int16 value domain to [-1, 1)
        max_value_int16 = 32768
        signal = signal / max_value_int16

    sf.write(("\\\\?\\" + filename + '.wav').replace('/', '\\'), signal, samplerate=fs)


def spec_win_2_time(spec_predict, frame_length, frame_shift, K_fft, RI_flag=False, mask_flag=False, window=None, window_norm=None, noisy=None, clean=None, noise=None, c_max=1):

    n_frames = spec_predict.shape[0]
    num_nonredundant = int(K_fft/2 + 1)
    s_hat = np.zeros(n_frames*frame_shift + frame_length)
    s_tilde_bb = np.zeros(n_frames*frame_shift + frame_length)
    n_tilde_bb = np.zeros(n_frames * frame_shift + frame_length)
    eps = 10 ** (-15)
    offset = 0

    for frame_idx in range(n_frames):

        if RI_flag is True and mask_flag is False:
            masked_signal_real = spec_predict[frame_idx, 0:num_nonredundant]
            masked_signal_imag = np.hstack((np.zeros((1,)), spec_predict[frame_idx, num_nonredundant:], np.zeros((1,))))
            s_hat_fft_complex = masked_signal_real + 1j * masked_signal_imag
        else:
            s_hat_fft_complex = spec_predict[frame_idx, :]

        s_rec_temp = np.fft.irfft(s_hat_fft_complex)
        if window is not None:
            s_rec = s_rec_temp[:frame_length] * window / window_norm
        else:
            s_rec = s_rec_temp[:frame_length]
        s_hat[offset:offset+frame_length] = s_hat[offset:offset+frame_length] + s_rec

        if clean is not None:
            # compute non-redundant fft bins for current frame
            s_fft = get_fft_frame(clean, offset, window, {'frame_length': frame_length, 'frame_shift': frame_shift, 'K_fft': K_fft, 'K_mask': num_nonredundant})
            n_fft = get_fft_frame(noise, offset, window, {'frame_length': frame_length, 'frame_shift': frame_shift, 'K_fft': K_fft, 'K_mask': num_nonredundant})
            y_fft = get_fft_frame(noisy, offset, window, {'frame_length': frame_length, 'frame_shift': frame_shift, 'K_fft': K_fft, 'K_mask': num_nonredundant})

            # --- compute blackbox test signals
            gain_bb = np.clip(np.abs(32768*s_hat_fft_complex) / (np.abs(y_fft) + eps), None, c_max) * (np.exp(1j * np.angle(s_hat_fft_complex)) / np.exp(1j * np.angle(y_fft)))
            s_fft_tilde_bb = gain_bb * s_fft
            n_fft_tilde_bb = gain_bb * n_fft

            s_ifft_tilde_temp_bb = np.fft.irfft(s_fft_tilde_bb)
            n_ifft_tilde_temp_bb = np.fft.irfft(n_fft_tilde_bb)
            if window is not None:
                s_ifft_tilde_bb = s_ifft_tilde_temp_bb[:frame_length] * window / window_norm
                n_ifft_tilde_bb = n_ifft_tilde_temp_bb[:frame_length] * window / window_norm
            else:
                s_ifft_tilde_bb = s_ifft_tilde_temp_bb[:frame_length]
                n_ifft_tilde_bb = n_ifft_tilde_temp_bb[:frame_length]

            s_tilde_bb[offset:(offset + frame_length)] = s_tilde_bb[offset:(offset + frame_length)] + s_ifft_tilde_bb
            n_tilde_bb[offset:(offset + frame_length)] = n_tilde_bb[offset:(offset + frame_length)] + n_ifft_tilde_bb
            # ---

        offset = offset + frame_shift

    if clean is None:
        return s_hat
    elif clean is not None:
        return s_hat, s_tilde_bb, n_tilde_bb


def spec_frame_2_time(spec_predict, y_fft_angle, frame_length, frame_shift, K_fft, last_bin_noisy_file, RI_flag=False, window=None):

    n_frames = spec_predict.shape[0]
    num_nonredundant = int(K_fft/2 + 1)
    s_hat = np.zeros(n_frames*frame_shift + frame_length)
    offset = 0

    for frame_idx in range(n_frames):

        if RI_flag:
            masked_signal_real = spec_predict[frame_idx, 0:num_nonredundant]
            masked_signal_imag = np.hstack((np.zeros((1,)), spec_predict[frame_idx, num_nonredundant:], np.zeros((1,))))
            s_fft_complex = masked_signal_real + 1j * masked_signal_imag
        else:
            #s_fft_complex = spec_predict[frame_idx, :num_nonredundant] * np.exp(1j*y_fft_angle[frame_idx, :num_nonredundant])
            s_fft_complex = np.hstack((spec_predict[frame_idx, :], last_bin_noisy_file[frame_idx, :])) * np.exp(1j * y_fft_angle[frame_idx, :num_nonredundant])
        s_rec_temp = np.fft.irfft(s_fft_complex)
        if window is not None:
            s_rec = s_rec_temp[:frame_length] * window
        else:
            s_rec = s_rec_temp[:frame_length]
        s_hat[offset:offset+frame_length] = s_hat[offset:offset+frame_length] + s_rec

        offset = offset + frame_shift

    return s_hat


def time_frame_2_time(time_predict, frame_length, frame_shift, win_type='standard'):

    n_frames = time_predict.shape[0]
    s_hat = np.zeros(n_frames * frame_shift + frame_length)
    if win_type == 'standard':
        win = signal.hann(frame_length, sym=False)
    elif win_type == 'sqrt':
        win = np.sqrt(signal.hann(frame_length, sym=False))
    elif win_type == 'rect':
        win = 1

    offset = 0

    for frame_idx in range(n_frames):
        s_frame_temp = time_predict[frame_idx, :] * win
        s_hat[offset:offset + frame_length] = s_hat[offset:offset + frame_length] + s_frame_temp

        offset = offset + frame_shift

    return s_hat


def get_mfccs_of_mel_spectogram(mel_spectogram, n_mfcc, take_log, n_mels = 80):
    dct_mat = F.create_dct(n_mfcc +1, n_mels=n_mels, norm=None)
    mel_spectogram = torch.Tensor(np.log10(mel_spectogram) if take_log else mel_spectogram)

    mfccs = torch.matmul(mel_spectogram.transpose(-1, -2), dct_mat).transpose(-1,-2)
    mfccs = mfccs[1:] / 2

    return mfccs


def get_mcd(mfccs_1, mfccs_2):
    """Mel cepstral distortion in dB: mean over frames of 10 / ln(10) * sqrt(2 * sum_d (c1_d - c2_d)^2). Inputs: [D, T]."""

    assert mfccs_1.shape == mfccs_2.shape

    K = 10 * np.sqrt(2) / np.log(10)
    mfccs_diff = mfccs_1 - mfccs_2
    mfccs_diff_norms = np.linalg.norm(mfccs_diff, axis=0)
    mcd = K * np.mean(mfccs_diff_norms)

    return mcd