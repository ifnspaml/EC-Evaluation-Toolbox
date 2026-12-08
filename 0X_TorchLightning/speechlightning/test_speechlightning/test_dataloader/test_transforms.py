import unittest
import os

import numpy as np

import torch, torchaudio

from speechlightning.dataloader import TorchDataset, ModularDataset, ShuffledDatasetMeta
from speechlightning.dataloader.transforms.transforms import Transform
from speechlightning.dataloader import NormalizeTransform
from speechlightning.dataloader import STFTTransform, InverseSTFTTransform
from speechlightning.dataloader import MelTransform
from speechlightning.dataloader import Transform2Module

from speechlightning.dataloader import NonlinearTransform
from speechlightning.dataloader.transforms.reverberate import ReverberateBaseTransform
from speechlightning.dataloader import RevExTransform

from speechlightning.dataloader import SeqExpansionTransform, SeqReductionTransform

from speechlightning.utils import get_resources


class TestTransforms(unittest.TestCase):

    def setUp(self) -> None:
        self.folder_path_clean = get_resources() / 'test_resources/AEC/general/nearend'
        self.folder_path_noise = get_resources() / 'test_resources/AEC/general/noise'
        self.f_s = 16000
        self.clean_wavdata = TorchDataset(self.folder_path_clean, debug=True)
        self.noise_wavdata = TorchDataset(self.folder_path_noise, debug=True)
        self.rng = np.random.default_rng(1234)

    def test_base(self):

        base = Transform()

        data = []

        # ins = [[['sig']], ['sig']]
        # outs = [[['out']], ['']]

        for datapoint in self.clean_wavdata:
            signal = base.apply_transform_to_batch({'data': datapoint}, [['data']], [['out']])
            data.append(signal['out'])

    def test_graph(self):

        dset = ShuffledDatasetMeta(component_datasets={'clean': self.clean_wavdata, 'noise': self.noise_wavdata})

        ins = [[['clean']], ['clean']]
        outs = ins

        with self.subTest('single'):
            for in_sig in ins:
                for out_sig in outs:
                    module = ModularDataset(dset,
                                            {'base': Transform()}, {'test': {'base': {'input_keys': in_sig, 'output_keys': out_sig}}},
                                            split='test')
                    for i, datapoint in enumerate(self.clean_wavdata):
                        output_sig = module[i]
                        self.assertEqual(sum(output_sig['clean']-datapoint), 0)

        ins = [[['clean'], ['noise']], ['clean', 'noise'], [['clean'], 'noise']]
        outs = ins

        with self.subTest('separate'):
            for in_sig in ins:
                for out_sig in outs:
                    module = ModularDataset(dset,
                                            {'base': Transform()}, {'test': {'base': {'input_keys': in_sig, 'output_keys': out_sig}}},
                                            split='test')
                    for i, datapoint in enumerate(self.clean_wavdata):
                        output_sig = module[i]
                        self.assertEqual(sum(output_sig['clean']-datapoint), 0)
                        self.assertEqual(sum(output_sig['noise']-self.noise_wavdata[i]), 0)

        ins = [['clean','noise'], 'clean', ['noise']]
        outs = ins

        with self.subTest('multi'):
            module = ModularDataset(dset,
                                    {'base': Transform()}, {'test': {'base': {'input_keys': in_sig, 'output_keys': out_sig}}},
                                    split='test')
            for i, datapoint in enumerate(self.clean_wavdata):
                output_sig = module[i]
                self.assertEqual(sum(output_sig['clean']-datapoint), 0)
                self.assertEqual(sum(output_sig['noise']-self.noise_wavdata[i]), 0)

        ins = ['clean', 'noise']
        outs = [['clean', 'noise']]

        with self.subTest('interpret'):
            module = ModularDataset(dset,
                                    {'base': Transform()}, {'test': {'base': {'input_keys': in_sig, 'output_keys': out_sig}}},
                                    split='test')
            for i, datapoint in enumerate(self.clean_wavdata):
                output_sig = module[i]
                self.assertEqual(sum(output_sig['clean']-datapoint), 0)
                self.assertEqual(sum(output_sig['noise']-self.noise_wavdata[i]), 0)

    def test_normalize(self):

        normalize = NormalizeTransform(fs=self.f_s, level=-26, rms_flag=False)

        norm_data = []

        for datapoint in self.clean_wavdata:
            norm_signal, _ = normalize.apply_transform(signals=[datapoint])
            norm_data.append(norm_signal[0])

        self.assertEqual(len(norm_data), len(self.clean_wavdata))

    def test_stft_and_Mel(self):
        n_fft = 512
        hop_size = 256
        sr = 16000

        cfg = {
            'sampling_rate': sr,
            'win_size': n_fft,
            'hop_size': hop_size,
            'n_fft': n_fft
            }

        stft = STFTTransform(
            cfg,
        )
        out_batch = stft.apply_transform_to_batch({
            "clean": self.clean_wavdata[0],
            "noise": self.noise_wavdata[0]
        }, target_keys=[['clean']], output_keys=[['clean_stft']])
        with self.subTest("STFT result"):
            self.assertSetEqual(set(out_batch.keys()), {"clean", "noise", "clean_stft", "meta"})
            self.assertEqual(out_batch["clean_stft"].shape, (n_fft // 2 + 1, len(self.clean_wavdata[0]) // hop_size + 1))

        nmel = 80
        mel = MelTransform(
            n_fft=n_fft,
            sampling_rate=sr,
            num_mels=nmel,
            fmin=0,
            fmax=8000
        )
        out_batch = mel.apply_transform_to_batch(
            out_batch, target_keys=[['clean_stft']], output_keys=[['clean_mel']]
        )
        with self.subTest("Mel result"):
            self.assertSetEqual(set(out_batch.keys()), {"clean", "noise", "clean_stft", "clean_mel", "meta"})
            self.assertEqual(out_batch["clean_mel"].shape, (nmel, len(self.clean_wavdata[0]) // hop_size + 1))

        istft = InverseSTFTTransform(
            cfg,
        )

        synthesized = istft.apply_transform_to_batch(out_batch, target_keys=[['clean_stft', 'clean']], output_keys=[['reconstructed']])

        with self.subTest("iSTFT result"):
            self.assertSetEqual(set(synthesized.keys()), {"clean", "noise", "clean_stft", "clean_mel", "reconstructed", "meta"})
            self.assertAlmostEqual(sum((synthesized["reconstructed"]-self.clean_wavdata[0]).numpy()),0, places=5)

    def test_stft_and_istft_modules(self):
        n_fft = 512
        hop_size = 256
        sr = 16000

        cfg = {
            'sampling_rate': sr,
            'win_size': n_fft,
            'hop_size': hop_size,
            'n_fft': n_fft
            }

        stft = STFTTransform(
            cfg,
        )

        istft = InverseSTFTTransform(
            cfg,
        )

        meta = {'testKey': ['testValue']}

        signal = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "nearend.wav"))[0]  # [1, L]
        stft_mod = Transform2Module(stft)
        istft_mod = Transform2Module(istft)

        # modules take and return lists of batched signals [B, ...]; the 2nd iSTFT input sets the output length
        stft_result_0 = stft_mod([signal], meta)[0]
        istft_result = signal
        for i in range(10):
            stft_result = stft_mod([istft_result], meta)[0]
            istft_result = istft_mod([stft_result, signal], meta)[0]

        with self.subTest("iSTFT result"):
            self.assertEqual(istft_result.shape, signal.shape)
            self.assertLess((istft_result - signal).abs().max().item(), 1e-5)
            self.assertLess((stft_result - stft_result_0).abs().max().item(), 1e-4)


class TestAECTransforms(unittest.TestCase):

    def setUp(self) -> None:
        self.nearend = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "nearend.wav"))[0][0]
        self.noise = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "noise.wav"))[0][0]
        self.echo = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "echo.wav"))[0][0]
        self.farend = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "farend.wav"))[0][0]
        self.mic = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "mic.wav"))[0][0]

        self.fe_sigmoid = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "farend_sigmoid.wav"))[0][0]
        self.fe_arctan  = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "farend_arctan.wav"))[0][0]
        self.fe_SEF     = torchaudio.load(os.path.join(get_resources(), "test_resources", "AEC", "general", "farend_SEF.wav"))[0][0]

        self.rng = np.random.default_rng(1234)

    def test_NL(self):

        sig         = self.farend
        sig_list    = [self.fe_arctan, self.fe_SEF, self.fe_sigmoid]
        cond_list   = ["atan", "SEF", "sigmoid"]

        for cond, ref_sig in zip(cond_list, sig_list):
            nl_transform = NonlinearTransform(1.0, cond, 1.0)

            # float test
            sig_nl, _ = nl_transform.apply_transform([sig])
            sig_nl = sig_nl[0]

            with self.subTest(cond):
                self.assertEqual(len(sig_nl), len(sig))
                #self.assertAlmostEqual(sum(abs((sig_nl-ref_sig).numpy())/len(ref_sig)), 0.0, places=4)
                self.assertAlmostEqual(max(abs((sig_nl-ref_sig).numpy())), 0.0, places=4)

            # int test
            sig_nl, _ = nl_transform.apply_transform([torch.tensor(sig*32768, dtype=torch.int16)])
            sig_nl = sig_nl[0]
            ref_sig = torch.tensor(ref_sig*32768, dtype=torch.int16)

            with self.subTest(cond):
                self.assertEqual(len(sig_nl), len(sig))
                #self.assertAlmostEqual(sum(abs((sig_nl-ref_sig).numpy())/len(ref_sig)), 0.0, places=4)
                self.assertAlmostEqual(max(abs((sig_nl-ref_sig).numpy())/32768), 0.0, places=4)

    def test_reverb(self):

        rev_trafo = ReverberateBaseTransform(0.5, 128)

        rev_sig, _ = rev_trafo.apply_transform([self.farend])

        self.assertEqual(len(rev_sig[0]), len(self.farend))
        self.assertEqual(sum((rev_sig[0]-self.farend).numpy()), 0.0)

        rev_trafo = RevExTransform(0.5, 256)

        rev_sig, _ = rev_trafo.apply_transform([self.farend])

        self.assertEqual(len(rev_sig[0]), len(self.farend))

    def test_sequence_reduction_section_lengths(self):
        """Section lengths from .mat meta files (1 x N arrays, batched by Transform2Module) select the last section."""
        signal = self.nearend
        lengths = [len(signal) // 4, len(signal) // 4, len(signal) - 2 * (len(signal) // 4)]
        seq_red = SeqReductionTransform(key='section_lengths')
        for value in [lengths, np.array([lengths]), torch.tensor([lengths])]:
            reduced, _ = seq_red.apply_transform([signal], {'section_lengths': value})
            self.assertTrue(torch.equal(reduced[0], signal[lengths[0] + lengths[1]:]))
        reduced = Transform2Module(seq_red)([signal.unsqueeze(0)], {'section_lengths': torch.tensor([[lengths]])})[0]
        self.assertTrue(torch.equal(reduced[0], signal[lengths[0] + lengths[1]:]))
        with self.assertRaises(KeyError):
            seq_red.apply_transform([signal], {})

    def test_sequence_expansion(self):

        seq_red = SeqReductionTransform()

        for method in ['repeat', 'split', 'mask']:
            for scenario in ['ST', 'DTNE', 'DTFE']:
                seq_exp = SeqExpansionTransform(scenario=scenario, method=method)

                signal = self.nearend

                expanded, meta = seq_exp.apply_transform([signal])

                reduced, _ = seq_red.apply_transform(expanded, meta)

                expanded = expanded[0]
                reduced = reduced[0]

                match scenario:
                    case 'ST':
                        sec_len = meta[seq_red.key]
                        added = expanded[:sec_len]
                    case 'DTFE':
                        sec_len = meta[seq_red.key]//2
                        added = expanded[:sec_len]
                    case 'DTNE':
                        sec_len = meta[seq_red.key]//2
                        signal = signal[-sec_len-len(reduced):]
                        added = expanded[sec_len:meta[seq_red.key]]

                first_half  = signal[:sec_len]
                last_half   = signal[-len(reduced):]

                with self.subTest(method):
                    self.assertEqual(sum((reduced-last_half).numpy()),0)
                    self.assertEqual(sum((added-first_half).numpy()),0)

        signal = self.nearend

        test_len = len(signal)//2

        reduced, _ = seq_red.apply_transform([signal], {seq_red.key: test_len})

        with self.subTest('simple reduction'):
            self.assertEqual(len(reduced[0]), len(signal)-test_len)