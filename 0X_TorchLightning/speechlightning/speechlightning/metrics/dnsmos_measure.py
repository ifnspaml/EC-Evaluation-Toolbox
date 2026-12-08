import numpy as np
import soundfile as sf
import librosa as lb
import onnxruntime as ort

from .quality_measure import QualityMeasure
from speechlightning.utils import get_resources


class DNSMOS(QualityMeasure):
    """
    Based on https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS at Commit Nr. 5582dcf
    """

    NAME = "DNSMOS"

    INPUT_LENGTH = 9.01
    SAMPLING_RATE = 16000
    # This is meh
    MODEL_PATH = get_resources()/"DNSMOS/sig_bak_ovr.onnx"

    def __init__(self, sampling_rate=16000, primary_model_path=str(MODEL_PATH)) -> None:
        """
        Args:
            sampling_rate:      Audio sampling rate.
            primary_model_path: Path to ONNX model.
        """
        super().__init__(name=DNSMOS.NAME)

        self.onnx_sess = ort.InferenceSession(primary_model_path)
        self.sampling_rate = sampling_rate

    def measure(self, sample, reference=None, aux:any = None) -> dict:
        output = self(array=sample, input_fs=self.sampling_rate)
        return {
            "dnsmos.background_noise": output["BAK"],
            "dnsmos.speech_quality": output["SIG"],
            "dnsmos.overall_quality": output["OVRL"]
        }

    def get_polyfit_val(self, sig, bak, ovr, is_personalized_MOS):
        if is_personalized_MOS:
            p_ovr = np.poly1d([-0.00533021, 0.005101, 1.18058466, -0.11236046])
            p_sig = np.poly1d([-0.01019296, 0.02751166, 1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499, 0.44276479, -0.1644611, 0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
            p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
            p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

        sig_poly = p_sig(sig)
        bak_poly = p_bak(bak)
        ovr_poly = p_ovr(ovr)

        return sig_poly, bak_poly, ovr_poly

    def __call__(self, fpath=None, array=None, input_fs=SAMPLING_RATE, sampling_rate=SAMPLING_RATE,
                 input_lenght=INPUT_LENGTH, is_personalized_MOS=False):
        if not (fpath is None or array is None):
            raise ValueError("Filepath and array are mutually exclusive! ")
        if fpath:
            aud, input_fs = sf.read(fpath)
        elif array is not None:
            aud = array

        else:
            raise ValueError("Either filepath or array must be given")
        fs = sampling_rate
        if input_fs != fs:
            audio = lb.resample(aud, input_fs, fs)
        else:
            audio = aud
        actual_audio_len = len(audio)
        len_samples = int(self.INPUT_LENGTH * fs)
        while len(audio) < len_samples:
            audio = np.append(audio, audio)

        num_hops = int(np.floor(len(audio) / fs) - self.INPUT_LENGTH) + 1
        hop_len_samples = fs
        predicted_mos_sig_seg_raw = []
        predicted_mos_bak_seg_raw = []
        predicted_mos_ovr_seg_raw = []
        predicted_mos_sig_seg = []
        predicted_mos_bak_seg = []
        predicted_mos_ovr_seg = []

        for idx in range(num_hops):
            audio_seg = audio[int(idx * hop_len_samples): int((idx + self.INPUT_LENGTH) * hop_len_samples)]
            if len(audio_seg) < len_samples:
                continue

            input_features = np.array(audio_seg).astype('float32')[np.newaxis, :]
            oi = {'input_1': input_features}
            mos_sig_raw, mos_bak_raw, mos_ovr_raw = self.onnx_sess.run(None, oi)[0][0]
            mos_sig, mos_bak, mos_ovr = self.get_polyfit_val(mos_sig_raw, mos_bak_raw, mos_ovr_raw, is_personalized_MOS)
            predicted_mos_sig_seg_raw.append(mos_sig_raw)
            predicted_mos_bak_seg_raw.append(mos_bak_raw)
            predicted_mos_ovr_seg_raw.append(mos_ovr_raw)
            predicted_mos_sig_seg.append(mos_sig)
            predicted_mos_bak_seg.append(mos_bak)
            predicted_mos_ovr_seg.append(mos_ovr)

        clip_dict = {'filename': fpath, 'len_in_sec': actual_audio_len / fs, 'sr': fs}
        clip_dict['num_hops'] = num_hops
        clip_dict['OVRL_raw'] = np.mean(predicted_mos_ovr_seg_raw)
        clip_dict['SIG_raw'] = np.mean(predicted_mos_sig_seg_raw)
        clip_dict['BAK_raw'] = np.mean(predicted_mos_bak_seg_raw)
        clip_dict['OVRL'] = np.mean(predicted_mos_ovr_seg)
        clip_dict['SIG'] = np.mean(predicted_mos_sig_seg)
        clip_dict['BAK'] = np.mean(predicted_mos_bak_seg)
        return clip_dict