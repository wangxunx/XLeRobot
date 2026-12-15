"""Build the XLeRobot 0.4.0 gripper visual meshes (soft fin-ray fingers) for the sim.

Source: hardware/step/XLeRobot_040/XLeRobot040_armbase.step, sub-assembly ``035hand``:
  solid 0 = gripper body (printed fixed jaw, no motor), 1 = moving jaw,
  2 = soft finger on the body (fixed side, +x in Fixed_Jaw), 3 = soft finger on the moving jaw.
Each part is registered onto the stock SO-101 link meshes (Fixed_Jaw + motor, Moving_Jaw) by
trimmed ICP over the 24 axis-aligned starts, so the outputs live in the sim link frames (metres):

  assets/gripper_v040/fixed_jaw_v040.stl   body + fixed finger   (Fixed_Jaw frame)
  assets/gripper_v040/moving_jaw_v040.stl  moving jaw + finger   (Moving_Jaw frame)
  assets/gripper_v040/registration.json    transforms + residuals
  assets/gripper_v040/wrist_camera_v040.stl official Hex-Nut 32x32 wrist camera mount + camera body
                                           (Fixed_Jaw frame), from TheRobotStudio/SO-ARM100
                                           Simulation/SO101/assets (Apache-2.0)

Two steps / two venvs (OpenCascade is only needed to read the STEP):
  ~/project/xle_kitchen_env/cadvenv/bin/python build_gripper_v040.py split  OUT_DIR
  ~/project/xle_kitchen_env/venv/bin/python   build_gripper_v040.py fit    OUT_DIR
  ~/project/xle_kitchen_env/venv/bin/python   build_gripper_v040.py camera SO101_ASSETS_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
STEP = REPO / "hardware/step/XLeRobot_040/XLeRobot040_armbase.step"
OUT = Path(__file__).resolve().parents[1] / "assets/gripper_v040"


def split(tmp: Path):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_ChildIterator, TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    r.ReadFile(str(STEP))
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(l):
        a = TDataStd_Name()
        return a.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(), a) else ""

    def find(l):  # first component instance of the 035hand sub-assembly (with its placement)
        lab = l
        if st.IsReference_s(l):
            lab = TDF_Label()
            st.GetReferredShape_s(l, lab)
        if st.IsComponent_s(l) and name(lab) == "035hand.step":
            return st.GetShape_s(l)
        it = TDF_ChildIterator(lab)
        while it.More():
            if st.IsComponent_s(it.Value()):
                s = find(it.Value())
                if s is not None:
                    return s
            it.Next()

    it = TDF_ChildIterator(st.Label())
    hand = None
    while it.More() and hand is None:
        if st.IsTopLevel(it.Value()) and st.IsFree_s(it.Value()):
            hand = find(it.Value())
        it.Next()
    assert hand is not None, "035hand not found"
    tmp.mkdir(parents=True, exist_ok=True)
    ex, i = TopExp_Explorer(hand, TopAbs_SOLID), 0
    while ex.More():
        s = TopoDS.Solid(ex.Current())
        BRepMesh_IncrementalMesh(s, 0.1, False, 0.2, True)
        w = StlAPI_Writer()
        w.ASCIIMode = False
        w.Write(s, str(tmp / f"s{i:02d}.stl"))
        i += 1
        ex.Next()
    print(f"wrote {i} solids to {tmp}")


def trimmed_icp(src, tree, T, iters=60, keep=0.7):
    for _ in range(iters):
        d, idx = tree.query(src @ T[:3, :3].T + T[:3, 3])
        sel = d <= np.quantile(d, keep)
        a, b = src[sel], tree.data[idx[sel]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        Rm = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rm, cb - Rm @ ca
    d, _ = tree.query(src @ T[:3, :3].T + T[:3, 3])
    return T, float(np.quantile(d, keep)), float(np.median(d))


def fit(tmp: Path):
    import trimesh
    from mani_skill import ASSET_DIR
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    meshes = Path(ASSET_DIR) / "robots/xlerobot/meshes"
    parts = []
    for i in range(4):
        m = trimesh.load(tmp / f"s{i:02d}.stl")
        m.apply_scale(0.001)
        parts.append(m)
    targets = {
        "Fixed_Jaw": trimesh.util.concatenate([trimesh.load(meshes / "Fixed_Jaw.stl"), trimesh.load(meshes / "Fixed_Jaw_Motor.stl")]),
        "Moving_Jaw": trimesh.load(meshes / "Moving_Jaw.stl"),
    }
    report = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for link, base, finger, out in (("Fixed_Jaw", 0, 2, "fixed_jaw_v040.stl"), ("Moving_Jaw", 1, 3, "moving_jaw_v040.stl")):
        src = parts[base].sample(4000, seed=1)
        tgt = targets[link].sample(20000, seed=2)
        tree = cKDTree(tgt)
        best = None
        for r in Rotation.create_group("O"):
            T0 = np.eye(4)
            T0[:3, :3] = r.as_matrix()
            T0[:3, 3] = tgt.mean(0) - r.apply(src.mean(0))
            res = trimmed_icp(src, tree, T0)
            if best is None or res[1] < best[1]:
                best = res
        T, cost, med = best
        mesh = trimesh.util.concatenate([parts[base].copy(), parts[finger].copy()])
        mesh.apply_transform(T)
        mesh.export(OUT / out)
        report[link] = dict(mesh=out, step_solids=[base, finger], T_link_from_step_m=np.round(T, 6).tolist(),
                            residual_median_mm=round(med * 1000, 2), residual_trimmed70_mm=round(cost * 1000, 2))
        print(f"{link}: median residual {med * 1000:.2f} mm -> {OUT / out}")
    json.dump(report, open(OUT / "registration.json", "w"), indent=1)


def camera(assets: Path):
    """Mount + camera meshes placed with the official URDF chain (robot.T_* constants)."""
    import trimesh

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from xlerobot_kitchen.robot import T_FIXEDJAW_GRIPPERLINK, T_GRIPPERLINK_MOUNT, T_MOUNT_CAMERA

    mount = trimesh.load(assets / "wrist_camera_mount_so101_v1.stl")
    mount.apply_scale(0.001)
    mount.apply_transform(T_FIXEDJAW_GRIPPERLINK @ T_GRIPPERLINK_MOUNT)
    cam = trimesh.load(assets / "wrist_camera_so101_v1.stl")
    cam.apply_transform(T_FIXEDJAW_GRIPPERLINK @ T_GRIPPERLINK_MOUNT @ T_MOUNT_CAMERA)
    trimesh.util.concatenate([mount, cam]).export(OUT / "wrist_camera_v040.stl")
    print(f"wrote {OUT / 'wrist_camera_v040.stl'}")


if __name__ == "__main__":
    {"split": split, "fit": fit, "camera": camera}[sys.argv[1]](Path(sys.argv[2]))
