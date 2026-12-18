import sys, json, numpy as np, sapien, cv2
sys.path.insert(0,"."); sys.path.insert(0,"/home/xunwang2/project/XLeRobot/simulation/Maniskill")
import compare_real as cr
from xlerobot_kitchen.kitchen_env import QPOS_NAMES
from xlerobot_kitchen.to_lerobot import pick_render_devices
from scipy.spatial.transform import Rotation as Rot
from transforms3d.quaternions import mat2quat
from PIL import Image, ImageDraw, ImageFont
scene=json.load(open("/tmp/cmp_root/scene.json")); scene.update(black_parity=0, board_near_edge_from_base_front_m=6.0)
W,H=1000,800
env=cr.build_env(scene,{"fetch_head":(W,H),"fetch_left_arm_camera":(64,48),"fetch_right_arm_camera":(64,48)},{"fetch_head":np.radians(40),"fetch_left_arm_camera":1.0,"fetch_right_arm_camera":1.0},pick_render_devices(1)[0])
env.reset(seed=0); u=env.unwrapped; robot=u.agent.robot
D=np.radians
start={"Rotation":D(4.5),"Pitch":D(-65.0),"Elbow":D(62.4),"Wrist_Pitch":D(52.6),"Wrist_Roll":D(-87.2),
       "Rotation_2":D(-12.8),"Pitch_2":D(-65.0),"Elbow_2":D(62.4),"Wrist_Pitch_2":D(52.6),"Wrist_Roll_2":D(-87.2),
       "head_tilt_joint":D(45.4),"head_pan_joint":0.0}
q=robot.get_qpos()[0].cpu().numpy().copy()
for k,v in start.items(): q[QPOS_NAMES.index(k)]=v
robot.set_qpos(q[None]); u.scene.update_render()
L={l.name:l for l in robot.get_links()}
P=lambda n: L[n].pose.sp.p
desk=scene["desk_height_m"]
info={}
for side,sfx in (("left","_2"),("right","")):
    wrist=P(f"Fixed_Jaw{sfx}"); tip=0.5*(P(f"Fixed_Jaw_tip{sfx}")+P(f"Moving_Jaw_tip{sfx}"))
    ax=tip-wrist; ang=np.degrees(np.arccos(-ax[2]/np.linalg.norm(ax)))
    info[side]=dict(wrist=wrist,tip=tip,ang=ang,h=tip[2]-desk)
    print(side,"gripper axis vs vertical %.1f deg, fingertips %.1f cm above desk, wrist %.1f cm above desk"%(ang,(tip[2]-desk)*100,(wrist[2]-desk)*100))
sensor=u.scene.sensors["fetch_head"]; rc=sensor.camera._render_cameras[0]
def look(eye,target):
    f=target-eye; f/=np.linalg.norm(f); l=np.cross([0,0,1],f); l/=np.linalg.norm(l); up=np.cross(f,l)
    return np.c_[np.stack([f,l,up],1),eye]
def shoot(T):
    Pe=rc.entity.pose; Tm=np.eye(4); Tm[:3,:3]=Rot.from_quat([Pe.q[1],Pe.q[2],Pe.q[3],Pe.q[0]]).as_matrix(); Tm[:3,3]=Pe.p
    Tw=np.eye(4); Tw[:3,:4]=T; Lc=np.linalg.inv(Tm)@Tw; rc.set_local_pose(sapien.Pose(Lc[:3,3],mat2quat(Lc[:3,:3])))
    u.scene.update_render(); sensor.capture(); prm=sensor.get_params()
    return sensor.get_obs(rgb=True)["rgb"][0].cpu().numpy(), prm["intrinsic_cv"][0].cpu().numpy(), prm["extrinsic_cv"][0].cpu().numpy()
def proj(Kc,E,p):
    pc=E[:3,:3]@p+E[:3,3]; return (Kc@pc)[:2]/pc[2]
font=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",26); fs=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",22)
tiles=[]
c=info["left"]["wrist"]
for name,eye,target in (("侧面（从机器人左侧看左臂）",c+np.array([0.02,0.55,0.0]),c+np.array([0.02,0,-0.05])),
                        ("正面（从机器人正前方看）",np.array([1.15,0.0,1.0]),np.array([0.30,0.0,0.82]))):
    img,Kc,E=shoot(look(eye,target)); im=Image.fromarray(img); d=ImageDraw.Draw(im)
    for side in ("left","right"):
        a,b=info[side]["wrist"],info[side]["tip"]
        pa,pb=proj(Kc,E,a),proj(Kc,E,b); top=proj(Kc,E,a+np.array([0,0,0.12])); bot=proj(Kc,E,np.array([b[0],b[1],desk]))
        d.line([tuple(proj(Kc,E,a+np.array([0,0,0.10]))),tuple(proj(Kc,E,np.array([a[0],a[1],desk])))],fill=(0,170,255),width=3)
        d.line([tuple(pa),tuple(pb)],fill=(255,60,60),width=6)
        d.line([tuple(pb),tuple(bot)],fill=(0,200,0),width=3)
        if name.startswith("侧面") and side=="left" or name.startswith("正面"):
            d.text((pb[0]+10,(pb[1]+bot[1])/2-14),f"指尖离桌面 {info[side]['h']*100:.0f} cm",font=fs,fill=(0,140,0))
            d.text((pa[0]+12,pa[1]-40),f"夹爪与竖直线夹角 {info[side]['ang']:.0f}°",font=fs,fill=(220,40,40))
    d.rectangle([0,0,W,40],fill=(0,0,0)); d.text((10,4),"v6 起始姿态 · "+name+"：红=夹爪方向（手腕→指尖） 蓝=竖直线 绿=指尖到桌面",font=fs,fill=(255,255,255))
    tiles.append(im)
sheet=Image.new("RGB",(W*2,H))
for k,t in enumerate(tiles): sheet.paste(t,(k*W,0))
sheet.save("/tmp/start_pose_side.jpg",quality=88)
