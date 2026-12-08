import torch
from torch.nn import Module
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

from pathlib import Path


def hard_softmax(logits, dim: int = -1):
    y_soft = logits.softmax(dim)
    # Straight through.
    index = y_soft.max(dim, keepdim=True)[1]
    y_hard = torch.zeros_like(logits, memory_format=torch.legacy_contiguous_format).scatter_(dim, index, 1.0)
    ret = y_hard - y_soft.detach() + y_soft
    return ret


class W2V2PhonemePredictor(Module):
    def __init__(self, checkpoint="facebook/wav2vec2-lv-60-espeak-cv-ft", sr=16000, device='cpu', normalize=False):
        super().__init__()
        self.device = device
        # self.processor = Wav2Vec2Processor.from_pretrained(checkpoint, device=self.device)
        # self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(self.device)
        checkpoint = Path(__file__).resolve().parent / "wav2vec2"
        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint, weights_only=False, do_phonemize=False, device=self.device)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint, weights_only=False).to(self.device)
        self.sr = sr
        self.normalize = normalize

    def forward(self, waveform, signal_type='reference', aux_tensor=None, decode_ipa=False):
        input_values = self.processor(waveform, return_tensors="pt", sampling_rate=self.sr).input_values.squeeze(0)
        gt_phonemes_during_spech_pause = None

        # retrieve logits
        logits = self.model(input_values.to(self.device)).logits

        # take argmax and decode
        predicted_ids = torch.argmax(logits, dim=-1)
        va_predicted_ids = predicted_ids

        if aux_tensor is not None:
            if aux_tensor.shape[-1] > predicted_ids.shape[-1]:
                aux_tensor = aux_tensor[..., :predicted_ids.shape[-1]]
            if aux_tensor.shape[-1] < predicted_ids.shape[-1]:
                predicted_ids = predicted_ids[..., :aux_tensor.shape[-1]]

            if signal_type == 'reference':
                # save classes for frames during speech pause
                # aux tensor contains the vad decision with 1=speech and 0=non-speech
                # frames of speech samples are copied, non-speech samples are filled with -1 (invalid class)
                gt_phonemes_during_spech_pause = torch.where(aux_tensor != 1, predicted_ids, torch.full_like(predicted_ids, -1))
            if signal_type == 'signal_under_test':
                # replace phonemes with reference for regions without speech activity in reference
                # aux_tensor contains gt_phonemes_during_spech_pause from previous signal
                # copy all values for non-speech frames, indicated by class -1
                va_predicted_ids = torch.where(aux_tensor != -1, aux_tensor, predicted_ids)

        if decode_ipa:
            decoded_phonemes = self.processor.batch_decode(predicted_ids)
            va_decoded_phonemes = self.processor.batch_decode(va_predicted_ids)
        else:
            excluded = {self.processor.tokenizer.pad_token_id, self.processor.tokenizer.word_delimiter_token_id}
            decoded_phonemes = [[token for token in ids.unique_consecutive().tolist() if token not in excluded] or [""] for ids in predicted_ids]
            va_decoded_phonemes = [[token for token in ids.unique_consecutive().tolist() if token not in excluded] or [""] for ids in va_predicted_ids]

        # for index, utterance in enumerate(decoded_phonemes):
        #     decoded_phonemes[index] = utterance.split(" ") #.replace(" ", "")

        # for index, utterance in enumerate(va_decoded_phonemes):
        #     va_decoded_phonemes[index] = utterance.split(" ") #.replace(" ", "")

        return (
            {
                'predicted_ids': predicted_ids,
                'decoded_phonemes': decoded_phonemes,
                'va_predicted_ids': va_predicted_ids,
                'va_decoded_phonemes': va_decoded_phonemes,
                'gt_phonemes_during_speech_pause': gt_phonemes_during_spech_pause
            }
        )

    def differentiable_forward(self, waveform):  # -> tuple | Any:
        # retrieve logits, skip preprocessor
        input_values = waveform

        if self.normalize:
            m = waveform.mean(dim=-1, keepdim=True)
            v = waveform.var(dim=-1, keepdim=True)
            input_values = (waveform - m) / (v + 1e-7).sqrt()

        logits = self.model(input_values).logits

        return logits.to(self.device), self.processor.batch_decode(torch.sum(hard_softmax(logits.to(self.device), dim=-1) * torch.arange(0, 392).to(self.device), axis=-1))
