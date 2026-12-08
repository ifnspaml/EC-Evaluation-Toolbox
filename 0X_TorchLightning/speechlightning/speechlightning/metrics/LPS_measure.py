import numpy as np
import torch
from speechlightning.metrics.quality_measure import QualityMeasure
from speechlightning.models.other_models.w2v2_phoneme_predictor import W2V2PhonemePredictor as PhonemePredictor
import webrtcvad
from Levenshtein import distance


class LPS(QualityMeasure):
    """
    Intrusive metric that measures phoneme errors by passing the waveforms through a Wav2vec2 model pretrained on
    english language
    """
    NAME = "LPS"

    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.phoneme_predictor = PhonemePredictor(device=self.device)
        self.vad = webrtcvad.Vad(2)
        self.sampling_frequency = 16000

    def measure(self, sample: np.ndarray, reference=None, aux=None) -> dict:
        reference = reference[..., :sample.shape[-1]]

        sample = sample if torch.is_tensor(sample) else torch.tensor(sample)
        reference = reference if torch.is_tensor(reference) else torch.tensor(reference)

        if len(reference.shape) == 1:
            reference = torch.unsqueeze(reference, 0)
            sample = torch.unsqueeze(sample, 0)

        vad_decision = []
        for index, utterance in enumerate(reference.cpu()):
            vad_decision.append(torch.tensor(self.calculate_vad_framewise(utterance)))
        vad_decision = torch.stack(vad_decision).to(self.device)

        reference = reference.to(self.device)
        sample = sample.to(self.device)

        ref_result_dict = self.phoneme_predictor.forward(reference, signal_type='reference', aux_tensor=vad_decision)
        sample_result_dict = self.phoneme_predictor.forward(sample, signal_type='signal_under_test', aux_tensor=ref_result_dict['gt_phonemes_during_speech_pause'])

        ref_phonemes_string = ref_result_dict['decoded_phonemes']
        va_ref_phonemes_string = ref_result_dict['va_decoded_phonemes']
        sample_phonemes_string = sample_result_dict['decoded_phonemes']
        va_sample_phonemes_string = sample_result_dict['va_decoded_phonemes']

        lev_distances_in_batch = []
        va_lev_distances_in_batch = []

        for index, _ in enumerate(sample_phonemes_string):
            if len(ref_phonemes_string[index]) != 0:
                lev_distances_in_batch.append(distance(sample_phonemes_string[index], ref_phonemes_string[index]) / len(ref_phonemes_string[index]))
            else:
                lev_distances_in_batch.append(0)
        for index, _ in enumerate(va_sample_phonemes_string):
            if len(va_ref_phonemes_string[index]) != 0:
                va_lev_distances_in_batch.append(distance(va_sample_phonemes_string[index], va_ref_phonemes_string[index]) / len(va_ref_phonemes_string[index]))
            else:
                va_lev_distances_in_batch.append(0)

        lev_distance_mean = torch.mean(torch.tensor(lev_distances_in_batch))
        va_lev_distance_mean = torch.mean(torch.tensor(va_lev_distances_in_batch))

        return ({'LPD': lev_distance_mean.item(),  # LPD = Levenshtein Phoneme Distance ==> 0 is best
                'LPS': 1 - lev_distance_mean.item(),  # LPS = Levenshtein Phoneme Similarity ==> 1 is best
                'VALPS': 1 - va_lev_distance_mean.item()})  # Voice Activated LPS ==> Only segments of voice activity are considered

    def calculate_vad_framewise(self, audio):
        frame_duration_ms = 20
        audio = audio.cpu() if torch.is_tensor(audio) else torch.tensor(audio).cpu()
        frames = torch.split(audio, frame_duration_ms * self.sampling_frequency // 1000)

        framed_vad_decision = []
        for frame in frames:
            if frame.shape[0] != frame_duration_ms * self.sampling_frequency // 1000:
                frame = torch.nn.functional.pad(frame, (0, frame_duration_ms * self.sampling_frequency // 1000 - frame.shape[0]), mode='constant', value=0)
            frame = (frame.numpy() * 32767).astype(np.int16)
            is_speech = self.vad.is_speech(frame, self.sampling_frequency)
            framed_vad_decision.append(is_speech)

        return framed_vad_decision
