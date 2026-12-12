import os, dataclasses, collections
os.environ.setdefault("HF_LEROBOT_HOME", "/home/xunwang2/project/xle_kitchen_data/lerobot")
import torch, safetensors.torch, jax
import openpi.training.config as _config, openpi.training.data_loader as _dl
import openpi.models_pytorch.pi0_pytorch as pi0p
def main():
    cfg = dataclasses.replace(_config.get_config("pi05_xlerobot_kitchen"), batch_size=2, num_workers=0)
    obs, act = next(iter(_dl.create_data_loader(cfg, framework="pytorch", shuffle=True, num_batches=1)))
    dev = torch.device("cuda:0")
    obs = jax.tree.map(lambda x: x.to(dev) if isinstance(x, torch.Tensor) else x, obs); act = act.float().to(dev)
    m = pi0p.PI0Pytorch(dataclasses.replace(cfg.model, dtype="bfloat16")).to(dev); m.gradient_checkpointing_enable()
    for n, p in m.named_parameters():
        if any(s in n for s in cfg.pytorch_freeze_patterns): p.requires_grad_(False)
    m.train(); m(obs, act).mean().backward()
    unused = [(n, p.numel()) for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    agg = collections.Counter()
    for n, k in unused: agg[".".join(n.split(".")[:5])] += k
    print("UNUSED", len(unused), "tensors,", sum(k for _, k in unused) / 1e6, "M params")
    for k, v in agg.most_common(20): print(f"   {v/1e6:8.2f}M {k}")
    print("examples:", [n for n, _ in unused[:12]])
if __name__ == "__main__":
    main()
