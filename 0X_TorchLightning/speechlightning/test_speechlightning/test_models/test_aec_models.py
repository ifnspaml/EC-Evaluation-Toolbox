import os
import tempfile
import unittest

import torch
from omegaconf import OmegaConf

from speechlightning.models.AEC_models import CGGN, CGGNEncoder, CGGNBottleneck, CGGNDecoder
from speechlightning.models.AEC_models import VQE, VQEEncoder, VQEBottleneck, VQEDecoder

STFT = dict(sampling_rate=16000, n_fft=512, hop_size=128, win_size=512)
CGGN_CFG = dict(STFT, featuremap_F=16, N_split=4)
VQE_CFG = dict(STFT, in_compo_fac=0.3, rnn_nodes=32, use_align=False,
               featuremap_C=[8, 16, 16, 8], featuremap_D=[27, 16, 16, 16], featuremap_X=[8, 8],
               stride_enc=[1, 2], stride_dec=[1, 1], kernel_enc=[4, 3], kernel_dec=[1, 3])


def run_parts(parts, mic, ref):
    encoder, bottleneck, decoder = parts
    encoder_outputs, skips = encoder([mic, ref])
    return decoder([mic, bottleneck([encoder_outputs])[0], skips])[0]


class TestAECModels(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.mic = torch.randn(2, 257, 24, dtype=torch.complex64)
        self.ref = torch.randn(2, 257, 24, dtype=torch.complex64)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _save_lightning(self, name, modules):
        """Write a checkpoint in the layout of LitModel: 'state_dict' with 'model.<module name>.' prefixes."""
        path = os.path.join(self.tmp.name, name)
        torch.save({'state_dict': {f'model.{n}.{k}': v for n, m in modules.items() for k, v in m.state_dict().items()}}, path)
        return path

    def _check_exchange(self, full_cls, part_classes, cfg):
        full = full_cls(cfg).eval()
        with torch.no_grad():
            reference = full([self.mic, self.ref])[0]
        self.assertEqual(reference.shape, self.mic.shape)

        # parts from a Lightning checkpoint of the full model
        parts = [cls(cfg).eval() for cls in part_classes]
        for part in parts:
            part.load_pretrained(self._save_lightning('full.ckpt', {'AEC': full}))
        with torch.no_grad():
            self.assertTrue(torch.equal(run_parts(parts, self.mic, self.ref), reference))

        # full model from per-module checkpoints (as written by SaveModular)
        paths = []
        for i, part in enumerate(parts):
            paths.append(os.path.join(self.tmp.name, f'part{i}.ckpt'))
            torch.save(part.state_dict(), paths[-1])
        full2 = full_cls(cfg).eval()
        full2.load_pretrained(paths)
        with torch.no_grad():
            self.assertTrue(torch.equal(full2([self.mic, self.ref])[0], reference))

        # incomplete checkpoints are rejected unless explicitly allowed
        with self.assertRaises(RuntimeError):
            full_cls(cfg).load_pretrained(paths[0])
        full_cls(cfg).load_pretrained(paths[0], allow_partial=True)

    def test_cggn_weight_exchange(self):
        self._check_exchange(CGGN, [CGGNEncoder, CGGNBottleneck, CGGNDecoder], OmegaConf.create(CGGN_CFG))

    def test_vqe_weight_exchange(self):
        self._check_exchange(VQE, [VQEEncoder, VQEBottleneck, VQEDecoder], OmegaConf.create(VQE_CFG))

    def test_ambiguous_checkpoint(self):
        cfg = OmegaConf.create(CGGN_CFG)
        path = self._save_lightning('two.ckpt', {'Student': CGGNEncoder(cfg), 'Teacher': CGGNEncoder(cfg)})
        with self.assertRaises(ValueError):
            CGGNEncoder(cfg).load_pretrained(path)
        CGGNEncoder(cfg).load_pretrained(path, prefix='model.Teacher.')

    def test_cggn_rt_mode_matches_offline(self):
        for extra in [{}, {'output_type': 'ccm'}, {'N_split': [4, 2], 'featuremap_G': [16, 16], 'recurrent_strat': 'LSTM'}]:
            with self.subTest(**extra):
                offline = CGGN(OmegaConf.create({**CGGN_CFG, **extra})).eval()
                streaming = CGGN(OmegaConf.create({**CGGN_CFG, **extra, 'rt_mode': True})).eval()
                streaming.load_state_dict(offline.state_dict())
                with torch.no_grad():
                    reference = offline([self.mic, self.ref])[0]
                    streaming.reset_state()
                    frames = [streaming([self.mic[..., t:t+1], self.ref[..., t:t+1]])[0] for t in range(self.mic.shape[-1])]
                torch.testing.assert_close(torch.cat(frames, -1), reference, rtol=1e-4, atol=1e-5)

    def test_cggn_keyword_overrides(self):
        """Keyword arguments override the shared config per module (e.g. a larger teacher next to a student)."""
        cfg = OmegaConf.create(CGGN_CFG)
        teacher = CGGN(cfg, featuremap_F=24, N_split=6, num_in=4, output_type='ccm')
        self.assertEqual(teacher.encoder.AEC_module.encoder_blocks[0].upper_encoder_conv.in_channels, 8)  # 4 complex inputs
        self.assertEqual(teacher.bottleneck.N_split, [6])
        self.assertEqual(teacher.decoder.output_type, 'ccm')
        self.assertEqual(CGGN(cfg).bottleneck.N_split, [4])  # shared config unchanged
        with torch.no_grad():
            out = teacher([self.mic, self.ref, self.mic, self.ref])[0]
        self.assertEqual(out.shape, self.mic.shape)
        with self.assertRaises(TypeError):
            CGGN(cfg, featuremapF=24)  # typo

    def test_cggn_rt_mode_rejects_time_kernels(self):
        with self.assertRaises(ValueError):
            CGGN(OmegaConf.create({**CGGN_CFG, 'kernel_N': [[(3, 2)] * 3], 'rt_mode': True}))

    def test_vqe_mask_on_uncompressed_mic(self):
        cfg = OmegaConf.create(VQE_CFG)
        encoder, bottleneck, decoder = VQEEncoder(cfg).eval(), VQEBottleneck(cfg).eval(), VQEDecoder(cfg).eval()
        with torch.no_grad():
            encoder_outputs, skips = encoder([self.mic, self.ref])
            features = bottleneck([encoder_outputs])[0]
            # with fixed network features the output is linear in the microphone signal
            torch.testing.assert_close(decoder([2 * self.mic, features, skips])[0], 2 * decoder([self.mic, features, skips])[0])


if __name__ == '__main__':
    unittest.main()
