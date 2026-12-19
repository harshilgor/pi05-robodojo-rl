import json, struct, re, sys
from collections import defaultdict
f = open(sys.argv[1], "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); h.pop("__metadata__", None)
def size(s): r = 1; [r := r * d for d in s]; return r
groups = defaultdict(int); dt = defaultdict(set)
rules = [("frozen | vision encoder (SigLIP)", r"paligemma\.model\.vision_tower"), ("frozen | image projector", r"paligemma\.model\.multi_modal_projector"),
  ("frozen | language model: embeddings", r"paligemma\.(model\.)?language_model\..*embed_tokens|paligemma\.lm_head"),
  ("frozen | language model: attention", r"paligemma\..*language_model.*self_attn"), ("frozen | language model: feed-forward", r"paligemma\..*language_model.*mlp"),
  ("frozen | language model: norms", r"paligemma\..*language_model.*norm"),
  ("TRAINED | action expert: attention (q,k,v,o)", r"gemma_expert.*self_attn"), ("TRAINED | action expert: feed-forward", r"gemma_expert.*mlp"),
  ("TRAINED | action expert: adaptive norms (time conditioning)", r"gemma_expert.*norm"), ("TRAINED | action expert: other", r"gemma_expert"),
  ("TRAINED | action input/output projections", r"^action_(in|out)_proj"), ("TRAINED | time MLP", r"^time_mlp"), ("other", r".")]
for k, v in h.items():
    for name, pat in rules:
        if re.search(pat, k): groups[name] += size(v["shape"]); dt[name].add(v["dtype"]); break
tot = sum(groups.values()); tr = sum(v for k, v in groups.items() if k.startswith("TRAINED"))
for k, v in groups.items(): print(f"{k:58s} {v:>14,d}  {100*v/tot:5.2f}%  {sorted(dt[k])}")
print(f"{'total':58s} {tot:>14,d}\n{'trained':58s} {tr:>14,d}  {100*tr/tot:5.2f}%")
print("LoRA tensors in checkpoint:", sum("lora" in k.lower() for k in h))
