"""DDP compute benchmark without data loader: fixed batch per rank, fwd+bwd+allreduce+AdamW.
torchrun --nproc_per_node=N bench_ddp.py <find_unused 0|1> <steps>"""
import os, sys, time, dataclasses
os.environ.setdefault("HF_LEROBOT_HOME", "/home/xunwang2/project/xle_kitchen_data/lerobot")
import torch, torch.distributed as dist, safetensors.torch, jax
import openpi.training.config as _config, openpi.training.data_loader as _dl
import openpi.models_pytorch.pi0_pytorch as pi0p

def main():
    find_unused = bool(int(sys.argv[1])); steps = int(sys.argv[2])
    dist.init_process_group("nccl"); rank = dist.get_rank(); lr = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr); dev = torch.device(f"cuda:{lr}")
    cfg = dataclasses.replace(_config.get_config("pi05_xlerobot_kitchen"), batch_size=4 * dist.get_world_size(), num_workers=0)
    obs, act = next(iter(_dl.create_data_loader(cfg, framework="pytorch", shuffle=True, num_batches=1)))
    obs = jax.tree.map(lambda x: x.to(dev) if isinstance(x, torch.Tensor) else x, obs); act = act.float().to(dev)
    model = pi0p.PI0Pytorch(dataclasses.replace(cfg.model, dtype="bfloat16")).to(dev)
    model.gradient_checkpointing_enable()
    safetensors.torch.load_model(model, os.path.join(cfg.pytorch_weight_path, "model.safetensors"))
    for n, p in model.named_parameters():
        if any(s in n for s in cfg.pytorch_freeze_patterns): p.requires_grad_(False)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[lr], find_unused_parameters=find_unused,
                                                      gradient_as_bucket_view=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6, foreach=False)
    model.train(); ts = []
    for i in range(steps):
        torch.cuda.synchronize(); t = time.time()
        loss = model(obs, act).mean(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); ts.append(time.time() - t)
        if rank == 0: print(f"step {i} {ts[-1]:.2f}s", flush=True)
    if rank == 0:
        w = sorted(ts[3:]); print(f"RESULT world={dist.get_world_size()} find_unused={find_unused} threads={torch.get_num_threads()}: median {w[len(w)//2]:.2f} s/step, min {w[0]:.2f}, max {w[-1]:.2f}")
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
