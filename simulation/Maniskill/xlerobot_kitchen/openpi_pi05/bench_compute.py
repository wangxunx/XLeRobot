"""Pure compute benchmark: fixed real batch, fwd+bwd+AdamW(foreach=False) on one R9700, no data loader."""
import os, sys, time, dataclasses
os.environ.setdefault("HF_LEROBOT_HOME", "/home/xunwang2/project/xle_kitchen_data/lerobot")
import torch, safetensors.torch
import openpi.training.config as _config, openpi.training.data_loader as _dl
import openpi.models.pi0_config, openpi.models_pytorch.pi0_pytorch as pi0p

def main():
    bs = int(sys.argv[1]); steps = int(sys.argv[2])
    cfg = _config.get_config("pi05_xlerobot_kitchen")
    cfg = dataclasses.replace(cfg, batch_size=bs, num_workers=0)
    nb = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    loader = _dl.create_data_loader(cfg, framework="pytorch", shuffle=True, num_batches=nb)
    batches = list(loader)
    dev = torch.device("cuda:0")
    mc = dataclasses.replace(cfg.model, dtype="bfloat16")
    model = pi0p.PI0Pytorch(mc).to(dev)
    model.gradient_checkpointing_enable()
    safetensors.torch.load_model(model, os.path.join(cfg.pytorch_weight_path, "model.safetensors"))
    for n, p in model.named_parameters():
        if any(s in n for s in cfg.pytorch_freeze_patterns):
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6, foreach=False)
    import jax
    batches = [(jax.tree.map(lambda x: x.to(dev) if isinstance(x, torch.Tensor) else x, o), a.to(torch.float32).to(dev))
               for o, a in batches]
    def shapes(o):
        return {k: tuple(v.shape) for k, v in jax.tree_util.tree_flatten_with_path(o)[0] and
                {jax.tree_util.keystr(p): x for p, x in jax.tree_util.tree_flatten_with_path(o)[0]}.items()
                if "token" in k or "state" in k}
    print("input shapes per batch:", set(str(shapes(o)) for o, _ in batches), flush=True)
    model.train()
    ts = []
    for i in range(steps):
        torch.cuda.synchronize(); t = time.time()
        obs, act = batches[i % len(batches)]
        loss = model(obs, act).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); ts.append(time.time() - t)
        print(f"step {i} {ts[-1]:.2f}s loss {loss.item():.3f} peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB reserved {torch.cuda.memory_reserved() / 2**30:.1f}GB", flush=True)
    w = ts[3:]
    print(f"RESULT batch={bs}: median {sorted(w)[len(w) // 2]:.2f} s/step, mean {sum(w) / len(w):.2f}, min {min(w):.2f}, max {max(w):.2f}")

if __name__ == "__main__":
    main()
