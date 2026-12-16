# Head-camera visibility of pick/target at frame 0 of a converted pilot (segmentation). Paths hard-coded: pilot dir in D.
import sys, json, glob, numpy as np, gymnasium as gym, h5py
sys.path.insert(0, "/home/xunwang2/project/XLeRobot/simulation/Maniskill")
import xlerobot_kitchen
from xlerobot_kitchen.to_lerobot import pick_render_devices, h5_group_to_dict, index_state
dev = pick_render_devices(1)[0]
D = "/home/xunwang2/project/xle_kitchen_data/pilot_v6c"
src = [json.loads(l) for l in open(f"{D}/lerobot/pilot/meta/sim_sources.jsonl")]
envs, rows = {}, []
for s in src:
    if s["task"] not in envs:
        envs[s["task"]] = gym.make(s["task"], sim_backend="cpu", obs_mode="rgb+segmentation", render_backend=dev, reconfiguration_freq=1,
                                   control_mode="pd_joint_pos_dual_arm", sensor_configs={"fetch_head": dict(width=480, height=360)})
    env = envs[s["task"]]; u = env.unwrapped
    env.reset(seed=s["seed"], options=dict(arm=s["arm"]))
    h5 = glob.glob(f"{D}/raw/{s['task'][14:-3].lower()}/w*/ep_{s['seed']}.h5")[0]
    with h5py.File(h5) as f: st = h5_group_to_dict(f["env_states"])
    u.set_state_dict(index_state(st, 0))
    obs = u.get_obs()
    seg = obs["sensor_data"]["fetch_head"]["segmentation"][0, ..., 0].cpu().numpy()
    r = dict(task=s["task"][11:-3], arm=s["arm"], seed=s["seed"])
    for role in ("pick", "target"):
        sid = u.task_objs[role].actor.per_scene_id[0].item()
        r[role] = int((seg == sid).sum())
    rows.append(r)
pk = np.array([r["pick"] for r in rows]); tg = np.array([r["target"] for r in rows])
print(f"head view @480x360, visible pixels at frame 0 over {len(rows)} episodes")
print(f"  pick:   median {np.median(pk):.0f}, <50 px: {(pk < 50).sum()}, 0 px: {(pk == 0).sum()}")
print(f"  target: median {np.median(tg):.0f}, <200 px: {(tg < 200).sum()}, 0 px: {(tg == 0).sum()}")
for r in rows:
    if r["pick"] < 50 or r["target"] < 200: print("   ", r)
json.dump(rows, open(f"{D}/visibility.json", "w"))
