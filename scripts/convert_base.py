"""Use upstream tensor mappings on CPU with meta allocation to fit 32 GB RAM."""

import base64
import json
import struct
from pathlib import Path

import google_crc32c

for obj in json.load(open("manifest2.json"))["items"]:
    with open(obj["name"], "rb") as f:
        crc = google_crc32c.Checksum()
        for block in iter(lambda: f.read(8388608), b""):
            crc.update(block)
        assert base64.b64encode(crc.digest()).decode() == obj["crc32c"], obj

source = Path("openpi/examples/convert_jax_model_to_pytorch.py").read_text()
start = "pi0_model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_config)"
load = "pi0_model.load_state_dict(all_params, strict=False)"
assert start in source and load in source
source = source.replace(start, "with torch.device('meta'):\n        " + start)
source = source.replace(
    load,
    """
    # Expert outputs hidden states only. No expert vocabulary projection in Orbax.
    pi0_model.paligemma_with_expert.gemma_expert.lm_head = None
    prefix = 'paligemma_with_expert.paligemma.'
    all_params[prefix+'lm_head.weight'] = all_params[prefix+'model.language_model.embed_tokens.weight']
    print(pi0_model.load_state_dict(all_params, strict=True, assign=True))
    pi0_model.paligemma_with_expert.paligemma.tie_weights()
    assert not any(t.is_meta for t in pi0_model.parameters())
    """,
)


def stream_model(model, path):
    # Avoid a second 13 GB in-memory copy during safetensors serialization.
    import torch

    tensors = dict(model.named_parameters())
    header = {}
    offset = 0
    for k, t in tensors.items():
        assert t.dtype == torch.float32
        end = offset + t.numel() * 4
        header[k] = dict(dtype="F32", shape=list(t.shape), data_offsets=[offset, end])
        offset = end
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path + ".part", "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for t in tensors.values():
            t.detach().contiguous().numpy().tofile(f)
    Path(path + ".part").replace(path)


source = source.replace(
    "safetensors.torch.save_model(pi0_model,", "stream_model(pi0_model,"
)
ns = {"__name__": "upstream", "stream_model": stream_model}
exec(compile(source, "upstream", "exec"), ns)
ns["main"](
    "checkpoints/pi05_base", "pi05_aloha", "checkpoints/pretrained/pi05", "float32"
)
