import numpy as np
import librosa as lb
import onnxruntime as ort

import torch

from .quality_measure import QualityMeasure
from speechlightning.utils import get_resources

ort.set_default_logger_severity(3)


class AECMOS(QualityMeasure):
    """
    Based on https://github.com/microsoft/AEC-Challenge/tree/main/AECMOS/AECMOS_local
    """

    NAME = "AECMOS"

    INPUT_LENGTH = 9.01
    SAMPLING_RATE = 16000
    # This is meh
    MODEL_PATH = get_resources()/"AECMOS/Run_1663915512_Stage_0.onnx"

    def __init__(self, primary_model_path=str(MODEL_PATH), talk_type='dt') -> None:
        """
        Args:
            primary_model_path: Path to ONNX model.
            talk_type:          'st'/'dt'.
        """
        super().__init__(name=AECMOS.NAME)

        self.talk_type = talk_type

        self.ort_session = ort.InferenceSession(primary_model_path)

        self.max_len = 20
        self.hop_fraction = 0.5

        if 'Run_1663915512_Stage_0' in primary_model_path:
            self.sampling_rate = 16000
            self.dft_size = 512
            self.transform = self._mel_transform
            self.need_scenario_marker = True
            self.hidden_size = (4, 1, 64)
        elif 'Run_1663829550_Stage_0' in primary_model_path:
            self.sampling_rate = 16000
            self.dft_size = 512
            self.transform = self._mel_transform
            self.need_scenario_marker = False
            self.hidden_size = (4, 1, 64)
        elif 'Run_1668423760_Stage_0' in primary_model_path:
            self.sampling_rate = 48000
            self.dft_size = 1536
            self.transform = self._mel_transform
            self.need_scenario_marker = True
            self.hidden_size = (4, 1, 96)
        else:
            ValueError, "Not a supported model."

    def measure(self, sample, reference=None, aux:any = None) -> dict:

        echo, other = self(talk_type=self.talk_type, lpb_sig=aux[0],mic_sig=reference,enh_sig=sample)

        output = {}
        if self.talk_type != 'nt':
            output['AECMOS_echo'] = echo
        if self.talk_type != 'fst':
            output['AECMOS_other'] = other

        return output

    def _mel_transform(self, sample, sr):
        mel_spec = lb.feature.melspectrogram(
            y=sample, sr=sr, n_fft=self.dft_size+1, hop_length=int(self.hop_fraction*self.dft_size), n_mels=160)
        mel_spec = (lb.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T

    def read_and_process_audio_files(self, lpb_path, mic_path, clip_path):
        lpb_sig, _ = lb.load(lpb_path, sr=self.sampling_rate)
        mic_sig, _ = lb.load(mic_path, sr=self.sampling_rate)
        enh_sig, _ = lb.load(clip_path, sr=self.sampling_rate)

        # Make the clips the same length
        min_len = np.min([len(lpb_sig), len(mic_sig), len(enh_sig)])
        lpb_sig = lpb_sig[:min_len]
        mic_sig = mic_sig[:min_len]
        enh_sig = enh_sig[:min_len]
        return lpb_sig, mic_sig, enh_sig

    def __call__(self, talk_type, lpb_sig, mic_sig, enh_sig):
        # assert len(lpb_sig) == len(mic_sig) == len(enh_sig) TODO

        min_len = min(len(lpb_sig), len(mic_sig), len(enh_sig))

        enh_sig     = enh_sig[:min_len]
        lpb_sig     = lpb_sig[:min_len]
        mic_sig     = mic_sig[:min_len]

        # cut segments if too long
        seg_nb_samples = self.max_len * self.sampling_rate
        if len(lpb_sig) >= seg_nb_samples:
            lpb_sig = lpb_sig[: seg_nb_samples]
            mic_sig = mic_sig[: seg_nb_samples]
            enh_sig = enh_sig[: seg_nb_samples]

        # feature transform
        lpb_sig = self.transform(lpb_sig, self.sampling_rate)
        mic_sig = self.transform(mic_sig, self.sampling_rate)
        enh_sig = self.transform(enh_sig, self.sampling_rate)

        # scenario marker
        if self.need_scenario_marker:
            assert talk_type in ['nst', 'st', 'dt']

            if talk_type == 'nst':
                ne_st = 1
                fe_st = 0
            elif talk_type == 'st':
                ne_st = 0
                fe_st = 1
            else:
                ne_st = 0
                fe_st = 0

            mic_sig = np.concatenate(
                (mic_sig, np.ones((20, mic_sig.shape[1])) * (1 - fe_st), np.zeros((20, mic_sig.shape[1]))), axis=0)
            lpb_sig = np.concatenate(
                (lpb_sig, np.ones((20, lpb_sig.shape[1])) * (1 - ne_st), np.zeros((20, lpb_sig.shape[1]))), axis=0)
            enh_sig = np.concatenate((enh_sig, np.ones(
                (20, enh_sig.shape[1])), np.zeros((20, enh_sig.shape[1]))), axis=0)

        # stack
        feats = np.stack((lpb_sig, mic_sig, enh_sig)).astype(np.float32)
        feats = np.expand_dims(feats, axis=0)

        # model_input = feats
        input_name = self.ort_session.get_inputs()[0].name

        # GRU hidden layer shape is in h0
        with torch.no_grad():
            h0 = torch.zeros(self.hidden_size, dtype=torch.float32).detach().numpy()
        result = self.ort_session.run([], {input_name: feats, 'h0': h0})
        result = result[0]

        echo_mos = float(result[0])
        deg_mos = float(result[1])
        return echo_mos, deg_mos