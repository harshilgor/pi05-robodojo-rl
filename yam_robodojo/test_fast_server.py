import sys, types, unittest
from types import SimpleNamespace
import torch


def masks(pad, att):
    return pad[:, None, :] & pad[:, :, None]


pi = types.ModuleType('openpi.models_pytorch.pi0_pytorch'); pi.make_att_2d_masks = masks
for name in ('openpi', 'openpi.models_pytorch'):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules['openpi.models_pytorch.pi0_pytorch'] = pi
from fast_server import sample_shared


class Cache:
    def __init__(self, x): self.x = x
    def batch_repeat_interleave(self, n): self.x = self.x.repeat_interleave(n, 0)


class Net:
    """Small stand-in with the same call order as the openpi sampler."""
    def __init__(self):
        self.encoded = 0
        self.paligemma_with_expert = SimpleNamespace(forward=self.forward, paligemma=SimpleNamespace(language_model=SimpleNamespace(config=SimpleNamespace())))
    def _preprocess_observation(self, o, train): return o['image'], None, None, None, o['state']
    def embed_prefix(self, image, *_): return image*2, torch.ones(image.shape[:2], dtype=torch.bool), None
    def _prepare_attention_masks_4d(self, m): return m[:, None]
    def forward(self, inputs_embeds, **k):
        self.encoded += len(inputs_embeds[0])
        return None, Cache(torch.tanh(inputs_embeds[0]).mean((1, 2)))
    def denoise_step(self, state, pad, cache, x, t):
        assert len(state) == len(pad) == len(cache.x) == len(x) == len(t)
        return torch.sin(x+cache.x[:, None, None]+state.mean(1)[:, None, None]+t[:, None, None])


class Shared(unittest.TestCase):
    def test_same_actions_with_a_quarter_of_the_encoding(self):
        torch.manual_seed(1)
        obs = dict(image=torch.randn(3, 5, 8), state=torch.randn(3, 14))
        noise = torch.randn(12, 50, 32)
        a, b = Net(), Net()
        repeated = {k: v.repeat_interleave(4, 0) for k, v in obs.items()}
        expected = sample_shared(a, 'cpu', repeated, noise, 1)
        got = sample_shared(b, 'cpu', obs, noise, 4)
        self.assertTrue(torch.allclose(expected, got, atol=1e-6))
        self.assertEqual((a.encoded, b.encoded), (12, 3))


if __name__ == '__main__':
    unittest.main()
