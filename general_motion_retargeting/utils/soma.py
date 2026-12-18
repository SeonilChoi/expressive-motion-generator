import numpy as np
from scipy.spatial.transform import Rotation as R

# SOMA BVH files are Y-up, centimeters. GMR works Z-up, meters.
# Same root transform as soma_retargeter's SpaceConverter("Mujoco"): +90 deg about X.
Y_UP_TO_Z_UP = R.from_euler("x", 90, degrees=True)


def _parse_bvh(bvh_file):
    names, parents, offsets, channels = [], [], [], []
    stack = []
    end_site = False
    with open(bvh_file, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    i = 0
    while i < len(lines):
        tokens = lines[i].split()
        i += 1
        if not tokens:
            continue
        key = tokens[0]
        if key in ("ROOT", "JOINT"):
            names.append(tokens[1].split(":")[-1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3))
            channels.append([])
            stack.append(len(names) - 1)
        elif key == "End":
            end_site = True
        elif key == "OFFSET" and not end_site:
            offsets[stack[-1]] = np.array([float(v) for v in tokens[1:4]])
        elif key == "CHANNELS":
            channels[stack[-1]] = tokens[2:]
        elif key == "}":
            if end_site:
                end_site = False
            else:
                stack.pop()
        elif key == "MOTION":
            break

    num_frames, frame_time = 0, 1.0 / 30.0
    data_rows = []
    for line in lines[i:]:
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "Frames:":
            num_frames = int(tokens[1])
        elif tokens[0] == "Frame" and tokens[1] == "Time:":
            frame_time = float(tokens[2])
        else:
            data_rows.append([float(v) for v in tokens])

    data = np.asarray(data_rows[:num_frames], dtype=np.float64)
    return names, np.asarray(parents), np.asarray(offsets), channels, data, 1.0 / frame_time


def load_soma_global_poses(bvh_file):
    """Global joint poses of a SOMA BVH in GMR world (Z-up, meters).

    Returns (names, parents, positions [T, J, 3], quats_wxyz [T, J, 4], fps).
    """
    names, parents, offsets, channels, data, fps = _parse_bvh(bvh_file)
    num_frames, num_joints = data.shape[0], len(names)

    local_pos = np.repeat(offsets[None] * 0.01, num_frames, axis=0)
    local_rot = np.empty((num_frames, num_joints), dtype=object)

    col = 0
    for j, chans in enumerate(channels):
        pos_idx = [k for k, c in enumerate(chans) if c.endswith("position")]
        rot_idx = [k for k, c in enumerate(chans) if c.endswith("rotation")]
        block = data[:, col:col + len(chans)]
        col += len(chans)
        if pos_idx:
            axis_of = {c[0].lower(): k for k, c in enumerate(chans) if c.endswith("position")}
            local_pos[:, j] = np.stack([block[:, axis_of[a]] for a in "xyz"], axis=-1) * 0.01
        if rot_idx:
            order = "".join(chans[k][0].upper() for k in rot_idx)
            local_rot[:, j] = list(R.from_euler(order, block[:, rot_idx], degrees=True))
        else:
            local_rot[:, j] = [R.identity()] * num_frames

    global_pos = np.zeros((num_frames, num_joints, 3))
    global_quat = np.zeros((num_frames, num_joints, 4))
    global_rot = [None] * num_joints
    for j in range(num_joints):
        rot_j = R.concatenate(list(local_rot[:, j]))
        p = parents[j]
        if p < 0:
            global_rot[j] = Y_UP_TO_Z_UP * rot_j
            global_pos[:, j] = Y_UP_TO_Z_UP.apply(local_pos[:, j])
        else:
            global_rot[j] = global_rot[p] * rot_j
            global_pos[:, j] = global_pos[:, p] + global_rot[p].apply(local_pos[:, j])
        global_quat[:, j] = global_rot[j].as_quat(scalar_first=True)

    return names, parents, global_pos, global_quat, fps


def load_soma_bvh_file(bvh_file):
    """Load a SOMA (Kimodo / BONES-SEED) BVH as GMR human frames.

    Returns (frames, fps) where each frame is {joint_name: [position, quat_wxyz]}.
    """
    names, _, global_pos, global_quat, fps = load_soma_global_poses(bvh_file)
    frames = []
    for t in range(global_pos.shape[0]):
        frames.append({name: [global_pos[t, j], global_quat[t, j]] for j, name in enumerate(names)})
    return frames, fps
