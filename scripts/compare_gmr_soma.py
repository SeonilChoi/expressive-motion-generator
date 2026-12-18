"""Retarget the same Kimodo SOMA motion with GMR and SOMA Retargeter and compare the results.

Both retargeters get the same SOMA BVH, the same human->robot joint mapping, offsets, scale and IK weights
(the GMR IK config is derived from the SOMA robot config), and are evaluated on the same MuJoCo model.
The remaining differences are the solver (mink QP vs Newton LM) and SOMA's smoothing / foot-contact post-processing.

Examples:
    python scripts/compare_gmr_soma.py --prompt "A person walks forward and waves with the right hand." --duration 6
    python scripts/compare_gmr_soma.py --bvh assets/soma/motions/bvh/Neutral_walk_forward_002__A057.bvh
"""
import argparse
import html
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

GMR_SRC_HUMAN = "bvh_soma"
FOOT_JOINTS = {"left": "LeftFoot", "right": "RightFoot"}
PLOT_JOINTS = [
    "left_knee_joint",
    "left_hip_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_joint",
    "waist_yaw_joint",
]
METHOD_COLORS = {"GMR": "#e4572e", "SOMA": "#2e86ab", "Target": "#888888"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", type=str, help="Generate the source motion with Kimodo-SOMA from this text.")
    src.add_argument("--bvh", type=str, help="Existing SOMA-skeleton BVH (Kimodo export or BONES-SEED).")
    parser.add_argument("--model", type=str, default="Kimodo-SOMA-RP-v1.1", help="Kimodo SOMA model for --prompt.")
    parser.add_argument("--duration", type=str, default="6", help="Duration in seconds for --prompt.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for --prompt.")
    parser.add_argument("--diffusion_steps", type=int, default=100, help="Diffusion steps for --prompt.")
    parser.add_argument("--no_postprocess", action="store_true",
                        help="Skip Kimodo foot-skate post-processing (needed without the motion_correction extension).")
    parser.add_argument("--robot", type=str, default="unitree_g1", help="SOMA Retargeter robot name (MJCF robots).")
    parser.add_argument("--robots_path", type=str, action="append", default=[],
                        help="Extra directory to scan for robot manifest.json files (repeatable).")
    parser.add_argument("--out_dir", type=str, default=None, help="Output folder (default: outputs/compare/<name>).")
    parser.add_argument("--no_video", action="store_true", help="Skip the side-by-side video.")
    parser.add_argument("--video_fps", type=int, default=30)
    parser.add_argument("--video_size", type=int, nargs=2, default=[640, 720], metavar=("W", "H"))
    return parser.parse_args()


def generate_kimodo_bvh(args, out_dir):
    stem = out_dir / "source"
    cmd = [
        sys.executable, "-m", "kimodo.scripts.generate", args.prompt,
        "--model", args.model,
        "--duration", args.duration,
        "--seed", str(args.seed),
        "--diffusion_steps", str(args.diffusion_steps),
        "--bvh",
        "--output", str(stem),
    ]
    if args.no_postprocess:
        cmd.append("--no-postprocess")
    print("[compare] Generating source motion:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    return stem.with_suffix(".bvh")


def load_soma_robot_config(robot, out_dir):
    from soma_retargeter.io import utils as io_utils
    from soma_retargeter.pipelines import utils as pipeline_utils
    from soma_retargeter.robotics import robot_registry

    asset_root = robot_registry.get_robot_asset_root(robot)
    retargeter_config = pipeline_utils.get_retargeter_config("soma", robot)
    scaler_config = io_utils.load_json(os.path.join(asset_root, retargeter_config["human_robot_scaler_config"]))
    asset = pipeline_utils.get_target_asset_path(robot)
    if "xml_path" in asset:
        xml_path = asset["xml_path"]
    elif "urdf_path" in asset:
        urdf_path = pathlib.Path(asset["urdf_path"]).resolve()
        spec = mj.MjSpec.from_file(str(urdf_path))
        spec.meshdir = str(urdf_path.parent)
        spec.compiler.fusestatic = False
        root = spec.worldbody.first_body()
        if not any(j.type == mj.mjtJoint.mjJNT_FREE for j in root.joints):
            root.add_freejoint(name="floating_base_joint")
        xml_path = str((out_dir / f"{robot}_mujoco.xml").resolve())
        pathlib.Path(xml_path).write_text(spec.to_xml(), encoding="utf-8")
    else:
        raise ValueError(f"[compare] {robot} has neither xml_path nor urdf_path.")
    return retargeter_config, scaler_config, xml_path


def build_gmr_ik_config(retargeter_config, scaler_config):
    """GMR IK config with the same mapping / offsets / scale / weights as the SOMA robot config.

    SOMA effector: p = s*root + s*(p_j - root) + R(q_j*q_off) t_off, q = q_j*q_off.
    GMR target:    identical formula via human_scale_table + ik_match_table offsets.
    Table 1 (warm-up) keeps only Hips/feet positions plus all rotations, table 2 uses the full SOMA weights.
    """
    scale = scaler_config["human_scale_ratio"]
    offsets = scaler_config["human_joint_offsets"]
    root = scaler_config["human_root"]
    table1, table2 = {}, {}
    for joint, entry in retargeter_config["ik_match_table"].items():
        if entry["t_body"] != entry["r_body"]:
            raise ValueError(f"[compare] {joint}: different t_body/r_body is not supported by GMR.")
        t, q_xyzw = offsets[joint]
        q_wxyz = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        body = entry["t_body"]
        table2[body] = [joint, entry["t_weight"], entry["r_weight"], list(t), q_wxyz]
        warm_pos = entry["t_weight"] if joint in (root, *FOOT_JOINTS.values()) else 0.0
        table1[body] = [joint, warm_pos, entry["r_weight"], list(t), q_wxyz]

    return {
        "robot_root_name": scaler_config["robot_root"],
        "human_root_name": root,
        "ground_height": 0.0,
        "human_height_assumption": 1.0,
        "use_ik_match_table1": True,
        "use_ik_match_table2": True,
        "human_scale_table": {joint: scale for joint in retargeter_config["ik_match_table"]},
        "ik_match_table1": table1,
        "ik_match_table2": table2,
    }


def compute_targets(bvh_path, retargeter_config, scaler_config):
    """Scaled effector targets (same as SOMA HumanToRobotScaler) for every mapped joint."""
    from general_motion_retargeting.utils.soma import load_soma_global_poses

    names, _, gpos, gquat, fps = load_soma_global_poses(str(bvh_path))
    scale = scaler_config["human_scale_ratio"]
    root = gpos[:, names.index(scaler_config["human_root"])]
    targets = {}
    for joint, entry in retargeter_config["ik_match_table"].items():
        t, q_xyzw = scaler_config["human_joint_offsets"][joint]
        j = names.index(joint)
        rot = R.from_quat(gquat[:, j], scalar_first=True) * R.from_quat(q_xyzw)
        pos = root * scale + (gpos[:, j] - root) * scale + rot.apply(t)
        targets[joint] = {"body": entry["t_body"], "pos": pos, "rot": rot}
    return targets, fps


def _gaussian_smooth(x, sigma):
    if sigma <= 0 or len(x) < 2:
        return x
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(np.pad(x, r, mode="edge"), k / k.sum(), mode="valid")


def condition_targets(bvh_path, out_path, retargeter_config, scaler_config):
    """Write a copy of the BVH with robot-specific target conditioning; both retargeters read the result.

    Retargeter config keys (all optional):
      "level_foot_targets": [joint, ...]  map the foot to a level robot foot (human yaw kept, pitch/roll
          dropped). Long rigid foot plates with limited ankles (e.g. BDX) cannot follow heel strike /
          toe-off roll without digging into the floor and driving hip/knee/ankle into their limits.
      "relative_yaw_limits": {joint: deg}  soft-limit (L * tanh(yaw / L)) the joint's mapped yaw relative
          to the human root so the robot's yaw joints stay inside their range.
      "relative_yaw_smoothing": sigma  Gaussian smoothing (frames) of those relative yaws, removing
          snap twists of the source motion.
    """
    level = set(retargeter_config.get("level_foot_targets") or [])
    yaw_limits = retargeter_config.get("relative_yaw_limits") or {}
    sigma = float(retargeter_config.get("relative_yaw_smoothing", 0.0))
    joints = sorted(level | set(yaw_limits))
    if not joints:
        return pathlib.Path(bvh_path)
    from general_motion_retargeting.utils.soma import _parse_bvh, load_soma_global_poses

    names, parents, _, channels, data, _ = _parse_bvh(str(bvh_path))
    _, _, _, gquat, _ = load_soma_global_poses(str(bvh_path))
    data = data.copy()
    col = np.cumsum([0] + [len(c) for c in channels])

    def effector(joint):
        q_off = R.from_quat(scaler_config["human_joint_offsets"][joint][1])
        return R.from_quat(gquat[:, names.index(joint)], scalar_first=True) * q_off, q_off

    root_eff, _ = effector(scaler_config["human_root"])
    root_yaw = R.from_euler("z", root_eff.as_euler("ZYX")[:, 0])
    for joint in joints:
        j = names.index(joint)
        eff, q_off = effector(joint)
        rel = root_yaw.inv() * eff
        yaw, pitch, roll = np.unwrap(rel.as_euler("ZYX")[:, 0]), rel.as_euler("ZYX")[:, 1], rel.as_euler("ZYX")[:, 2]
        if joint in yaw_limits:
            lim = np.radians(yaw_limits[joint])
            yaw = _gaussian_smooth(lim * np.tanh(yaw / lim), sigma)
        if joint in level:
            pitch, roll = np.zeros_like(pitch), np.zeros_like(roll)
        eff = root_yaw * R.from_euler("ZYX", np.stack([yaw, pitch, roll], axis=1))
        local = R.from_quat(gquat[:, parents[j]], scalar_first=True).inv() * (eff * q_off.inv())
        rot_idx = [k for k, c in enumerate(channels[j]) if c.endswith("rotation")]
        order = "".join(channels[j][k][0].upper() for k in rot_idx)
        data[:, col[j] + np.array(rot_idx)] = local.as_euler(order, degrees=True)

    with open(bvh_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    header_end = next(i for i, line in enumerate(lines) if line.strip().startswith("Frame Time:")) + 1
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines[:header_end]) + "\n")
        for row in data:
            f.write(" ".join(f"{v:.6f}" for v in row) + "\n")
    return pathlib.Path(out_path)


def run_soma(bvh_path, robot, out_dir):
    import newton
    import warp as wp
    from soma_retargeter.io import bvh as bvh_io
    from soma_retargeter.io import csv as csv_io
    from soma_retargeter.pipelines.soma_retargeting_pipeline import SomaRetargetingPipeline
    from soma_retargeter.utils.newton_utils import get_filtered_joint_names
    from soma_retargeter.utils.space_conversion_utils import SpaceConverter, get_facing_direction_type_from_str

    skeleton, animation = bvh_io.load_bvh(str(bvh_path))
    offset = SpaceConverter(get_facing_direction_type_from_str("Mujoco")).transform(wp.transform_identity())

    start = time.perf_counter()
    pipeline = SomaRetargetingPipeline(skeleton=skeleton, source_type="soma", robot_type=robot)
    pipeline.add_input_motions([animation], [offset], scale_animation=True)
    buffers = pipeline.execute()
    elapsed = time.perf_counter() - start

    joint_names = get_filtered_joint_names(pipeline.robot_builder, [newton.JointType.REVOLUTE])
    csv_io.save_csv(str(out_dir / "soma.csv"), joint_names, buffers[0])
    joint_q = np.asarray(buffers[0].data, dtype=np.float64)
    root_pos = joint_q[:, 0:3]
    root_quat_wxyz = joint_q[:, [6, 3, 4, 5]]
    dof = {name: joint_q[:, 7 + i] for i, name in enumerate(joint_names)}
    return {"root_pos": root_pos, "root_quat": root_quat_wxyz, "dof": dof, "time": elapsed}


def run_gmr(bvh_path, ik_config, xml_path, out_dir, fps):
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting import params
    from general_motion_retargeting.utils.soma import load_soma_bvh_file

    config_path = out_dir / "gmr_bvh_soma_ik_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(ik_config, f, indent=2)
    robot_key = "compare_target"
    params.ROBOT_XML_DICT[robot_key] = pathlib.Path(xml_path)
    params.IK_CONFIG_DICT.setdefault(GMR_SRC_HUMAN, {})[robot_key] = config_path

    frames, _ = load_soma_bvh_file(str(bvh_path))
    start = time.perf_counter()
    retargeter = GeneralMotionRetargeting(src_human=GMR_SRC_HUMAN, tgt_robot=robot_key, verbose=False)
    qpos = np.array([retargeter.retarget(frame) for frame in frames])
    elapsed = time.perf_counter() - start

    model = retargeter.model
    dof = {}
    for j in range(model.njnt):
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
            dof[mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j)] = qpos[:, model.jnt_qposadr[j]]

    with open(out_dir / "gmr.pkl", "wb") as f:
        pickle.dump({
            "fps": fps,
            "root_pos": qpos[:, :3],
            "root_rot": qpos[:, [4, 5, 6, 3]],
            "dof_pos": qpos[:, 7:],
            "local_body_pos": None,
            "link_body_list": None,
        }, f)
    return {"root_pos": qpos[:, :3], "root_quat": qpos[:, 3:7], "dof": dof, "time": elapsed}


def make_eval_model(xml_path):
    spec = mj.MjSpec.from_file(str(xml_path))
    if not any(g.type == mj.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.85, 0.85, 0.85, 1],
                                contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], castshadow=False)
    model = spec.compile()
    model.vis.global_.offwidth = 2048
    model.vis.global_.offheight = 2048
    return model


def to_qpos(model, result):
    n = len(result["root_pos"])
    qpos = np.tile(model.qpos0, (n, 1))
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE][0]
    adr = model.jnt_qposadr[free]
    qpos[:, adr:adr + 3] = result["root_pos"]
    qpos[:, adr + 3:adr + 7] = result["root_quat"]
    for j in range(model.njnt):
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE:
            qpos[:, model.jnt_qposadr[j]] = result["dof"][mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j)]
    return qpos


def ground_feet(model, qpos, foot_bodies, smooth_sigma=3.0, max_penetration=0.003):
    """Shift the root height so the lowest sole point stays on z = 0.

    Only applies to models with "<side>_sole_*" contact sites (e.g. BDX). The correction is smoothed
    over time (Gaussian, smooth_sigma frames) but never lets a sole sink more than max_penetration.
    """
    sole_sites = {}
    for b in foot_bodies:
        side = b.split("_")[0]
        sites = [s for s in range(model.nsite)
                 if (mj.mj_id2name(model, mj.mjtObj.mjOBJ_SITE, s) or "").startswith(f"{side}_sole")]
        if sites:
            sole_sites[b] = sites
    if len(sole_sites) != len(foot_bodies):
        return qpos

    qpos = qpos.copy()
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE][0]
    z_idx = model.jnt_qposadr[free] + 2
    lift = np.zeros(len(qpos))
    data = mj.MjData(model)
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mj.mj_kinematics(model, data)
        lift[t] = -min(float(data.site_xpos[s, 2]) for sites in sole_sites.values() for s in sites)

    if smooth_sigma > 0 and len(lift) > 1:
        r = int(3 * smooth_sigma)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / smooth_sigma) ** 2)
        smooth = np.convolve(np.pad(lift, r, mode="edge"), k / k.sum(), mode="valid")
        lift = np.maximum(smooth, lift - max_penetration)
    qpos[:, z_idx] += lift
    return qpos


def forward_kinematics(model, qpos, bodies):
    data = mj.MjData(model)
    ids = {b: mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, b) for b in bodies}
    pos = {b: np.zeros((len(qpos), 3)) for b in bodies}
    quat = {b: np.zeros((len(qpos), 4)) for b in bodies}
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        for b, i in ids.items():
            pos[b][t] = data.xpos[i]
            quat[b][t] = data.xquat[i]
    return pos, quat


def rest_foot_height(model, scaler_config, foot_body):
    data = mj.MjData(model)
    ref = scaler_config.get("reference_joint_q")
    if ref is not None:
        data.qpos[:3] = ref[:3]
    mj.mj_kinematics(model, data)
    return float(data.xpos[mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, foot_body)][2])


def hand_error_cm(tracking):
    """Mean hand position error; NaN when the robot has no mapped hands (e.g. BDX)."""
    errs = [tracking[j]["pos_err_cm"].mean() for j in ("LeftHand", "RightHand") if j in tracking]
    return float(np.mean(errs)) if errs else float("nan")


def compute_metrics(model, qpos, targets, fps, contact_masks, foot_rest):
    bodies = [t["body"] for t in targets.values()]
    pos, quat = forward_kinematics(model, qpos, bodies)

    tracking = {}
    for joint, tgt in targets.items():
        b = tgt["body"]
        pos_err = np.linalg.norm(pos[b] - tgt["pos"], axis=1)
        rot_err = (R.from_quat(quat[b], scalar_first=True).inv() * tgt["rot"]).magnitude()
        tracking[joint] = {"pos_err_cm": pos_err * 100, "rot_err_deg": np.degrees(rot_err)}

    feet = {}
    for side, joint in FOOT_JOINTS.items():
        b = targets[joint]["body"]
        z = pos[b][:, 2]
        vel_xy = np.linalg.norm(np.diff(pos[b][:, :2], axis=0), axis=1) * fps
        vel_xy = np.concatenate([vel_xy[:1], vel_xy])
        mask = contact_masks[side]
        feet[side] = {
            "z": z,
            "vel_xy": vel_xy,
            "skate_cm_s": float(vel_xy[mask].mean() * 100) if mask.any() else 0.0,
            "skate_dist_cm": float(vel_xy[mask].sum() / fps * 100),
            "penetration_cm": float(np.clip(foot_rest[side] - z, 0, None).max() * 100),
            "contact_float_cm": float(np.abs(z[mask] - foot_rest[side]).mean() * 100) if mask.any() else 0.0,
        }

    hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE]
    dof = qpos[:, [model.jnt_qposadr[j] for j in hinge]]
    vel = np.diff(dof, axis=0) * fps
    acc = np.diff(vel, axis=0) * fps
    jerk = np.diff(acc, axis=0) * fps
    lo, hi = model.jnt_range[hinge, 0], model.jnt_range[hinge, 1]
    viol = np.maximum(lo - dof, 0) + np.maximum(dof - hi, 0)

    def summary(key):
        all_vals = np.concatenate([v[key] for v in tracking.values()])
        return float(all_vals.mean()), float(all_vals.max())

    pos_mean, pos_max = summary("pos_err_cm")
    rot_mean, rot_max = summary("rot_err_deg")
    return {
        "tracking": tracking,
        "feet": feet,
        "dof": dof,
        "summary": {
            "pos_err_mean_cm": pos_mean,
            "pos_err_max_cm": pos_max,
            "rot_err_mean_deg": rot_mean,
            "rot_err_max_deg": rot_max,
            "hand_pos_err_mean_cm": hand_error_cm(tracking),
            "foot_pos_err_mean_cm": float(np.mean([tracking[j]["pos_err_cm"].mean() for j in FOOT_JOINTS.values()])),
            "foot_skate_cm_s": float(np.mean([f["skate_cm_s"] for f in feet.values()])),
            "foot_skate_dist_cm": float(sum(f["skate_dist_cm"] for f in feet.values())),
            "foot_penetration_max_cm": float(max(f["penetration_cm"] for f in feet.values())),
            "contact_foot_height_err_cm": float(np.mean([f["contact_float_cm"] for f in feet.values()])),
            "joint_vel_rms_rad_s": float(np.sqrt((vel ** 2).mean())),
            "joint_acc_rms_rad_s2": float(np.sqrt((acc ** 2).mean())),
            "joint_jerk_rms_rad_s3": float(np.sqrt((jerk ** 2).mean())),
            "joint_limit_violations": int((viol > 1e-3).sum()),
            "joint_limit_max_violation_deg": float(np.degrees(viol.max())),
        },
    }


def human_contact_masks(targets, fps, foot_rest):
    """Planted-foot frames from the human targets (same mask for both methods)."""
    masks = {}
    for side, joint in FOOT_JOINTS.items():
        p = targets[joint]["pos"]
        vel_xy = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) * fps
        vel_xy = np.concatenate([vel_xy[:1], vel_xy])
        masks[side] = (p[:, 2] < foot_rest[side] + 0.03) & (vel_xy < 0.25)
    return masks


METRIC_ROWS = [
    ("pos_err_mean_cm", "Effector position error, mean (cm)", "lower"),
    ("pos_err_max_cm", "Effector position error, max (cm)", "lower"),
    ("rot_err_mean_deg", "Effector rotation error, mean (deg)", "lower"),
    ("hand_pos_err_mean_cm", "Hand position error, mean (cm)", "lower"),
    ("foot_pos_err_mean_cm", "Foot position error, mean (cm)", "lower"),
    ("foot_skate_cm_s", "Foot skating speed while planted (cm/s)", "lower"),
    ("foot_skate_dist_cm", "Foot skating distance, total (cm)", "lower"),
    ("foot_penetration_max_cm", "Foot ground penetration, max (cm)", "lower"),
    ("contact_foot_height_err_cm", "Planted foot height error (cm)", "lower"),
    ("joint_vel_rms_rad_s", "Joint velocity RMS (rad/s)", None),
    ("joint_acc_rms_rad_s2", "Joint acceleration RMS (rad/s^2)", "lower"),
    ("joint_jerk_rms_rad_s3", "Joint jerk RMS (rad/s^3)", "lower"),
    ("joint_limit_violations", "Joint limit violations (frame x joint)", "lower"),
    ("joint_limit_max_violation_deg", "Joint limit max violation (deg)", "lower"),
    ("runtime_s", "Runtime (s)", "lower"),
    ("runtime_fps", "Throughput (frames/s)", "higher"),
]


def svg_chart(title, t, series, y_label="", shade=None, width=900, height=260):
    pad_l, pad_r, pad_t, pad_b = 60, 140, 30, 35
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    ys = np.concatenate([np.asarray(s[1]) for s in series])
    y0, y1 = float(np.nanmin(ys)), float(np.nanmax(ys))
    if y1 - y0 < 1e-9:
        y1 = y0 + 1.0
    y0, y1 = y0 - 0.05 * (y1 - y0), y1 + 0.05 * (y1 - y0)
    t0, t1 = float(t[0]), float(t[-1]) if t[-1] > t[0] else float(t[0]) + 1

    def sx(v):
        return pad_l + (v - t0) / (t1 - t0) * w

    def sy(v):
        return pad_t + (1 - (v - y0) / (y1 - y0)) * h

    out = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="background:#fff">',
           f'<text x="{pad_l}" y="18" font-size="14" font-weight="bold">{html.escape(title)}</text>']
    if shade is not None:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], shade.astype(int), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            out.append(f'<rect x="{sx(t[a]):.1f}" y="{pad_t}" width="{max(sx(t[b - 1]) - sx(t[a]), 1):.1f}" '
                       f'height="{h}" fill="#2e86ab" opacity="0.08"/>')
    for k in range(5):
        v = y0 + (y1 - y0) * k / 4
        out.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="#eee"/>')
        out.append(f'<text x="{pad_l - 6}" y="{sy(v) + 4:.1f}" font-size="11" text-anchor="end">{v:.3g}</text>')
    for k in range(6):
        v = t0 + (t1 - t0) * k / 5
        out.append(f'<text x="{sx(v):.1f}" y="{pad_t + h + 16}" font-size="11" text-anchor="middle">{v:.1f}s</text>')
    out.append(f'<text x="14" y="{pad_t + h / 2}" font-size="11" transform="rotate(-90 14 {pad_t + h / 2})" '
               f'text-anchor="middle">{html.escape(y_label)}</text>')
    step = max(1, len(t) // 1500)
    for i, (label, values, color, dash) in enumerate(series):
        dash_attr = 'stroke-dasharray="5,4"' if dash else ""
        pts = " ".join(f"{sx(t[k]):.1f},{sy(values[k]):.1f}" for k in range(0, len(t), step))
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.6" {dash_attr} points="{pts}"/>')
        ly = pad_t + 14 + i * 18
        out.append(f'<line x1="{pad_l + w + 12}" x2="{pad_l + w + 32}" y1="{ly}" y2="{ly}" stroke="{color}" '
                   f'stroke-width="2" {dash_attr}/>')
        out.append(f'<text x="{pad_l + w + 38}" y="{ly + 4}" font-size="12">{html.escape(label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def write_report(out_dir, info, results, metrics, targets, contact_masks, fps, has_video):
    n = len(next(iter(metrics.values()))["dof"])
    t = np.arange(n) / fps
    rows = []
    for key, label, better in METRIC_ROWS:
        g, s = results["GMR"]["summary"][key], results["SOMA"]["summary"][key]
        cls_g = cls_s = ""
        if better and not np.isclose(g, s, rtol=0.02):
            win_g = (g < s) if better == "lower" else (g > s)
            cls_g, cls_s = ("win", "") if win_g else ("", "win")
        fmt = "{:d}" if isinstance(g, int) else "{:.3f}"
        show = lambda v: "n/a" if isinstance(v, float) and np.isnan(v) else fmt.format(v)
        rows.append(f"<tr><td>{label}</td><td class='{cls_g}'>{show(g)}</td>"
                    f"<td class='{cls_s}'>{show(s)}</td></tr>")

    per_effector = []
    for joint in targets:
        cells = "".join(
            f"<td>{metrics[m]['tracking'][joint]['pos_err_cm'].mean():.2f} / "
            f"{metrics[m]['tracking'][joint]['rot_err_deg'].mean():.1f}</td>" for m in ("GMR", "SOMA"))
        per_effector.append(f"<tr><td>{joint} &rarr; {targets[joint]['body']}</td>{cells}</tr>")

    charts = []
    for side, joint in FOOT_JOINTS.items():
        charts.append(svg_chart(
            f"{side.capitalize()} foot height ({targets[joint]['body']}), shaded = human foot planted", t,
            [("Target", targets[joint]["pos"][:, 2], METHOD_COLORS["Target"], True)] +
            [(m, metrics[m]["feet"][side]["z"], METHOD_COLORS[m], False) for m in ("GMR", "SOMA")],
            "z (m)", shade=contact_masks[side]))
        charts.append(svg_chart(
            f"{side.capitalize()} foot horizontal speed, shaded = human foot planted", t,
            [(m, metrics[m]["feet"][side]["vel_xy"], METHOD_COLORS[m], False) for m in ("GMR", "SOMA")],
            "m/s", shade=contact_masks[side]))
    for joint in ("RightHand", "LeftHand"):
        if joint not in targets:
            continue
        charts.append(svg_chart(
            f"{joint} position tracking error", t,
            [(m, metrics[m]["tracking"][joint]["pos_err_cm"], METHOD_COLORS[m], False) for m in ("GMR", "SOMA")],
            "cm"))
    for jname in PLOT_JOINTS:
        if jname in info["dof_names"]:
            k = info["dof_names"].index(jname)
            charts.append(svg_chart(
                f"{jname}", t,
                [(m, np.degrees(metrics[m]["dof"][:, k]), METHOD_COLORS[m], False) for m in ("GMR", "SOMA")],
                "deg"))

    diff = np.degrees(np.sqrt(((metrics["GMR"]["dof"] - metrics["SOMA"]["dof"]) ** 2).mean(axis=0)))
    top = np.argsort(diff)[::-1][:8]
    diff_rows = "".join(f"<tr><td>{info['dof_names'][k]}</td><td>{diff[k]:.2f}</td></tr>" for k in top)

    video = ('<video src="compare.mp4" controls loop autoplay muted style="max-width:100%"></video>'
             if has_video else "<p>(video skipped)</p>")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>GMR vs SOMA Retargeter</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;max-width:1000px;color:#222}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #ddd;padding:5px 10px;font-size:13px}}
th{{background:#f4f4f4}}td.win{{background:#d9f2d9;font-weight:bold}}code{{background:#f4f4f4;padding:1px 4px}}
</style></head><body>
<h1>GMR vs SOMA Retargeter</h1>
<p><b>Source:</b> <code>{html.escape(info['source'])}</code><br>
<b>Robot:</b> {info['robot']} &nbsp; <b>Frames:</b> {n} @ {fps:.1f} fps ({n / fps:.1f}s)</p>
<p>Both methods receive identical effector targets (same SOMA BVH, joint mapping, offsets, scale {info['scale']:.3f}
and IK weights) and are evaluated on the same MJCF. Differences come from the solver
(GMR: MuJoCo + mink QP, per-frame; SOMA: Newton/Warp Levenberg-Marquardt on GPU) and SOMA's smooth joint filter,
limb stabilization and foot-plant correction. Green = better.</p>
{video}
<h2>Summary</h2>
<table><tr><th>Metric</th><th style="color:{METHOD_COLORS['GMR']}">GMR</th>
<th style="color:{METHOD_COLORS['SOMA']}">SOMA</th></tr>{''.join(rows)}</table>
<h2>Per-effector tracking (mean position cm / rotation deg)</h2>
<table><tr><th>Effector</th><th>GMR</th><th>SOMA</th></tr>{''.join(per_effector)}</table>
<h2>Charts</h2>
{''.join(f'<div>{c}</div>' for c in charts)}
<h2>Largest joint differences between methods (RMS deg)</h2>
<table><tr><th>Joint</th><th>RMS diff (deg)</th></tr>{diff_rows}</table>
<p>Files: <code>soma.csv</code>, <code>gmr.pkl</code>, <code>gmr_bvh_soma_ik_config.json</code>, <code>metrics.json</code></p>
</body></html>"""
    (out_dir / "report.html").write_text(page, encoding="utf-8")


def render_video(model, qpos_by_method, targets, root_joint, fps, out_path, video_fps, size):
    import cv2
    import imageio.v2 as imageio

    w, h = size
    renderer = mj.Renderer(model, height=h, width=w)
    datas = {m: mj.MjData(model) for m in qpos_by_method}
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 150, -12
    root_target = targets[root_joint]["pos"]

    # Frame the camera to the robot height (G1 ~1.2 m keeps the original framing; smaller robots zoom in)
    first = next(iter(qpos_by_method.values()))[0]
    data = datas[next(iter(datas))]
    data.qpos[:] = first
    mj.mj_kinematics(model, data)
    robot_height = float(data.xpos[:, 2].max())
    scale = min(1.0, robot_height / 1.2)
    cam.distance = 3.2 * scale
    look_z = 0.75 * scale

    n = len(next(iter(qpos_by_method.values())))
    step = max(1, int(round(fps / video_fps)))
    writer = imageio.get_writer(str(out_path), fps=fps / step, codec="libx264", quality=7, macro_block_size=8)
    for t in range(0, n, step):
        tiles = []
        for method, qpos in qpos_by_method.items():
            data = datas[method]
            data.qpos[:] = qpos[t]
            mj.mj_kinematics(model, data)
            cam.lookat[:] = [root_target[t, 0], root_target[t, 1], look_z]
            renderer.update_scene(data, cam)
            scn = renderer.scene
            for tgt in targets.values():
                if scn.ngeom >= scn.maxgeom:
                    break
                mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([0.025, 0, 0]),
                                tgt["pos"][t], np.eye(3).flatten(), np.array([0.1, 0.8, 0.2, 0.8], dtype=np.float32))
                scn.ngeom += 1
            img = renderer.render().copy()
            for text, org, size in ((method, (16, 40), 1.2), (f"t={t / fps:5.2f}s", (16, h - 16), 0.7)):
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(img)
        writer.append_data(np.concatenate(tiles, axis=1))
    writer.close()
    renderer.close()


def to_jsonable(summary):
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in summary.items()}


def main():
    args = parse_args()
    sys.path.insert(0, str(REPO_ROOT))
    from soma_retargeter.robotics import robot_registry

    # Robots added with the SOMA Robot Configurator live here (e.g. assets/soma/robotics/bdx)
    robot_registry.register_robots_path(str(REPO_ROOT / "assets" / "soma" / "robotics"))
    for path in args.robots_path:
        robot_registry.register_robots_path(path)

    name = pathlib.Path(args.bvh).stem if args.bvh else "_".join(args.prompt.lower().split()[:5]).strip(".")
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else REPO_ROOT / "outputs" / "compare" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    bvh_path = pathlib.Path(args.bvh) if args.bvh else generate_kimodo_bvh(args, out_dir)
    print(f"[compare] Source BVH: {bvh_path}")

    retargeter_config, scaler_config, xml_path = load_soma_robot_config(args.robot, out_dir)
    ik_config = build_gmr_ik_config(retargeter_config, scaler_config)
    retarget_bvh = condition_targets(bvh_path, out_dir / "source_conditioned.bvh", retargeter_config, scaler_config)
    if retarget_bvh != bvh_path:
        print(f"[compare] Robot-conditioned targets: {retarget_bvh}")
    targets, fps = compute_targets(retarget_bvh, retargeter_config, scaler_config)

    print("[compare] Running SOMA Retargeter ...")
    soma = run_soma(retarget_bvh, args.robot, out_dir)
    print("[compare] Running GMR ...")
    gmr = run_gmr(retarget_bvh, ik_config, xml_path, out_dir, fps)

    model = make_eval_model(xml_path)
    qpos = {"GMR": to_qpos(model, gmr), "SOMA": to_qpos(model, soma)}
    n = min(len(q) for q in qpos.values())
    qpos = {m: q[:n] for m, q in qpos.items()}
    targets = {j: {"body": v["body"], "pos": v["pos"][:n], "rot": v["rot"][:n]} for j, v in targets.items()}

    foot_bodies = [targets[j]["body"] for j in FOOT_JOINTS.values() if j in targets]
    qpos = {m: ground_feet(model, q, foot_bodies) for m, q in qpos.items()}

    foot_rest = {side: rest_foot_height(model, scaler_config, targets[j]["body"]) for side, j in FOOT_JOINTS.items()}
    contact_masks = human_contact_masks(targets, fps, foot_rest)

    metrics, results = {}, {}
    for method, raw in (("GMR", gmr), ("SOMA", soma)):
        metrics[method] = compute_metrics(model, qpos[method], targets, fps, contact_masks, foot_rest)
        summary = metrics[method]["summary"]
        summary["runtime_s"] = raw["time"]
        summary["runtime_fps"] = n / raw["time"]
        results[method] = {"summary": summary}

    hinge = [j for j in range(model.njnt) if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE]
    info = {
        "source": str(bvh_path),
        "robot": args.robot,
        "scale": scaler_config["human_scale_ratio"],
        "dof_names": [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in hinge],
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "source": info["source"],
            "robot": args.robot,
            "frames": n,
            "fps": fps,
            "GMR": to_jsonable(results["GMR"]["summary"]),
            "SOMA": to_jsonable(results["SOMA"]["summary"]),
        }, f, indent=2)

    has_video = not args.no_video
    if has_video:
        print("[compare] Rendering side-by-side video ...")
        render_video(model, qpos, targets, scaler_config["human_root"], fps, out_dir / "compare.mp4",
                     args.video_fps, args.video_size)

    write_report(out_dir, info, results, metrics, targets, contact_masks, fps, has_video)

    print(f"\n[compare] {'Metric':45s} {'GMR':>10s} {'SOMA':>10s}")
    for key, label, _ in METRIC_ROWS:
        print(f"[compare] {label:45s} {results['GMR']['summary'][key]:10.3f} {results['SOMA']['summary'][key]:10.3f}")
    print(f"\n[compare] Report: {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
