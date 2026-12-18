"""Generate Kimodo animations (SOMA77 master clips) and retarget/bake them into any rigged .glb character.

Subcommands:
  generate  Prompt(s) -> master SOMA77 .npz clip(s) using Qwen3-0.6B adapter + Kimodo
  bake      Target .glb + master clip(s) -> animated .glb (CPU only, <1 s)
  animate   Prompt(s) + target .glb -> animated .glb in one command

Supports Mixamo, ReadyPlayerMe/Unity, VRM, Unreal, SOMA77, and unnamed humanoid rigs
(e.g. SkinTokens bone_0..N) via automatic 3D topology detection + optional --bone-map JSON.
"""

import argparse
import json
from pathlib import Path
import struct
import sys
from typing import Optional

import numpy as np

# Canonical SOMA77 joint indices (from nvidia/Kimodo-SOMA-RP-v1.2)
SOMA = {
    "Hips": 0,
    "Spine1": 1,
    "Spine2": 2,
    "Chest": 3,
    "Neck": 4,
    "Head": 6,
    "LeftShoulder": 11,
    "LeftArm": 12,
    "LeftForeArm": 13,
    "LeftHand": 14,
    "RightShoulder": 39,
    "RightArm": 40,
    "RightForeArm": 41,
    "RightHand": 42,
    "LeftUpLeg": 67,
    "LeftLeg": 68,
    "LeftFoot": 69,
    "LeftToe": 70,
    "RightUpLeg": 72,
    "RightLeg": 73,
    "RightFoot": 74,
    "RightToe": 75,
}

# Known humanoid naming presets (normalized lowercase without mixamorig:/armature prefixes)
NAME_ALIASES = {
    "Hips": ["hips", "pelvis", "j_bip_c_hips", "root"],
    "Spine1": ["spine", "spine1", "spine_01", "j_bip_c_spine"],
    "Spine2": ["spine1", "spine2", "spine_02", "j_bip_c_chest"],
    "Chest": ["spine2", "chest", "spine_03", "upperchest", "j_bip_c_upperchest"],
    "Neck": ["neck", "neck1", "neck_01", "j_bip_c_neck"],
    "Head": ["head", "j_bip_c_head"],
    "LeftShoulder": ["leftshoulder", "clavicle_l", "shoulder_l", "j_bip_l_shoulder"],
    "LeftArm": ["leftarm", "upperarm_l", "leftupperarm", "j_bip_l_upperarm"],
    "LeftForeArm": ["leftforearm", "lowerarm_l", "leftlowerarm", "j_bip_l_lowerarm"],
    "LeftHand": ["lefthand", "hand_l", "j_bip_l_hand"],
    "RightShoulder": ["rightshoulder", "clavicle_r", "shoulder_r", "j_bip_r_shoulder"],
    "RightArm": ["rightarm", "upperarm_r", "rightupperarm", "j_bip_r_upperarm"],
    "RightForeArm": ["rightforearm", "lowerarm_r", "rightlowerarm", "j_bip_r_lowerarm"],
    "RightHand": ["righthand", "hand_r", "j_bip_r_hand"],
    "LeftUpLeg": ["leftupleg", "leftleg_upper", "thigh_l", "leftupperleg", "j_bip_l_upperleg"],
    "LeftLeg": ["leftleg", "leftshin", "calf_l", "leftlowerleg", "j_bip_l_lowerleg"],
    "LeftFoot": ["leftfoot", "foot_l", "j_bip_l_foot"],
    "LeftToe": ["lefttoebase", "lefttoe", "ball_l", "j_bip_l_toebase"],
    "RightUpLeg": ["rightupleg", "rightleg_upper", "thigh_r", "rightupperleg", "j_bip_r_upperleg"],
    "RightLeg": ["rightleg", "rightshin", "calf_r", "rightlowerleg", "j_bip_r_lowerleg"],
    "RightFoot": ["rightfoot", "foot_r", "j_bip_r_foot"],
    "RightToe": ["righttoebase", "righttoe", "ball_r", "j_bip_r_toebase"],
}


def quat_xyzw_to_mat3(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert [..., 3, 3] rotation matrices to unit quaternions [..., 4] (x, y, z, w)."""
    orig = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    n = Rm.shape[0]
    q = np.zeros((n, 4), dtype=np.float32)
    tr = Rm[:, 0, 0] + Rm[:, 1, 1] + Rm[:, 2, 2]

    m0 = tr > 0
    if np.any(m0):
        s = np.sqrt(tr[m0] + 1.0) * 2.0
        q[m0, 3] = 0.25 * s
        q[m0, 0] = (Rm[m0, 2, 1] - Rm[m0, 1, 2]) / s
        q[m0, 1] = (Rm[m0, 0, 2] - Rm[m0, 2, 0]) / s
        q[m0, 2] = (Rm[m0, 1, 0] - Rm[m0, 0, 1]) / s

    m1 = (~m0) & (Rm[:, 0, 0] > Rm[:, 1, 1]) & (Rm[:, 0, 0] > Rm[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(1.0 + Rm[m1, 0, 0] - Rm[m1, 1, 1] - Rm[m1, 2, 2]) * 2.0
        q[m1, 3] = (Rm[m1, 2, 1] - Rm[m1, 1, 2]) / s
        q[m1, 0] = 0.25 * s
        q[m1, 1] = (Rm[m1, 0, 1] + Rm[m1, 1, 0]) / s
        q[m1, 2] = (Rm[m1, 0, 2] + Rm[m1, 2, 0]) / s

    m2 = (~m0) & (~m1) & (Rm[:, 1, 1] > Rm[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(1.0 + Rm[m2, 1, 1] - Rm[m2, 0, 0] - Rm[m2, 2, 2]) * 2.0
        q[m2, 3] = (Rm[m2, 0, 2] - Rm[m2, 2, 0]) / s
        q[m2, 0] = (Rm[m2, 0, 1] + Rm[m2, 1, 0]) / s
        q[m2, 1] = 0.25 * s
        q[m2, 2] = (Rm[m2, 1, 2] + Rm[m2, 2, 1]) / s

    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(1.0 + Rm[m3, 2, 2] - Rm[m3, 0, 0] - Rm[m3, 1, 1]) * 2.0
        q[m3, 3] = (Rm[m3, 1, 0] - Rm[m3, 0, 1]) / s
        q[m3, 0] = (Rm[m3, 0, 2] + Rm[m3, 2, 0]) / s
        q[m3, 1] = (Rm[m3, 1, 2] + Rm[m3, 2, 1]) / s
        q[m3, 2] = 0.25 * s

    q /= np.linalg.norm(q, axis=-1, keepdims=True) + 1e-9
    return q.reshape(*orig, 4)


def rot_between(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / (np.linalg.norm(v_from) + 1e-8)
    b = v_to / (np.linalg.norm(v_to) + 1e-8)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.99999:
        return np.eye(3, dtype=np.float32)
    if c < -0.99999:
        return np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float32)
    return (np.eye(3, dtype=np.float32) + K + (K @ K) * ((1.0 - c) / (s * s + 1e-8))).astype(np.float32)


def node_local_mat(node) -> np.ndarray:
    if node.matrix is not None:
        return np.array(node.matrix, dtype=np.float32).reshape(4, 4).T
    M = np.eye(4, dtype=np.float32)
    R = quat_xyzw_to_mat3(node.rotation) if node.rotation is not None else np.eye(3, dtype=np.float32)
    S = np.diag(node.scale).astype(np.float32) if node.scale is not None else np.eye(3, dtype=np.float32)
    M[:3, :3] = R @ S
    if node.translation is not None:
        M[:3, 3] = np.array(node.translation, dtype=np.float32)
    return M


def _normalize_bone_name(name: str) -> str:
    n = name.strip().lower()
    if ":" in n:
        n = n.split(":", 1)[1]
    return n.replace(" ", "").replace("-", "_")


def _chain_descendants(children_of: list[list[int]], start: int) -> list[int]:
    out = [start]
    cur = start
    while len(children_of[cur]) == 1:
        cur = children_of[cur][0]
        out.append(cur)
    return out


def _subtree_size(children_of: list[list[int]], idx: int) -> int:
    return 1 + sum(_subtree_size(children_of, c) for c in children_of[idx])


def _max_branch_in_subtree(children_of: list[list[int]], idx: int) -> int:
    m = len(children_of[idx])
    for c in children_of[idx]:
        m = max(m, _max_branch_in_subtree(children_of, c))
    return m


def auto_map_bones(j_names: list[str], j_parents: list[int], rest_pos: np.ndarray) -> tuple[dict[int, int], float]:
    """Map target joint indices -> SOMA77 joint indices. Also returns facing_sign (+1 for +Z, -1 for -Z)."""
    n_j = len(j_names)
    children_of: list[list[int]] = [[] for _ in range(n_j)]
    roots = []
    for i, p in enumerate(j_parents):
        if p == -1:
            roots.append(i)
        else:
            children_of[p].append(i)
    root = roots[0]

    # 1) Try standard humanoid name matching first (Mixamo, RPM, Unity, VRM, Unreal, SOMA)
    norm_to_idx = {_normalize_bone_name(n): i for i, n in enumerate(j_names)}
    name_map: dict[int, int] = {}
    used_j = set()

    # Exact Mixamo spine distinction: Spine, Spine1, Spine2 -> Spine1, Spine2, Chest
    has_mixamo_spine = all(k in norm_to_idx for k in ("spine", "spine1", "spine2"))
    for canon, aliases in NAME_ALIASES.items():
        if has_mixamo_spine and canon == "Spine1":
            aliases = ["spine"]
        elif has_mixamo_spine and canon == "Spine2":
            aliases = ["spine1"]
        elif has_mixamo_spine and canon == "Chest":
            aliases = ["spine2"]
        elif canon == "LeftUpLeg" and "leftleg" in norm_to_idx and "leftshin" in norm_to_idx:
            aliases = ["leftleg"]  # SOMA77 native
        elif canon == "RightUpLeg" and "rightleg" in norm_to_idx and "rightshin" in norm_to_idx:
            aliases = ["rightleg"]  # SOMA77 native

        for al in aliases:
            if al in norm_to_idx and norm_to_idx[al] not in used_j:
                j_idx = norm_to_idx[al]
                name_map[j_idx] = SOMA[canon]
                used_j.add(j_idx)
                break

    if len(name_map) >= 12:
        # Detect facing direction from LeftArm.x vs RightArm.x (in +Z forward, LeftArm.x > RightArm.x)
        la = next((j for j, s in name_map.items() if s == SOMA["LeftArm"]), None)
        ra = next((j for j, s in name_map.items() if s == SOMA["RightArm"]), None)
        facing = 1.0 if (la is None or ra is None or rest_pos[la, 0] > rest_pos[ra, 0]) else -1.0
        return name_map, facing

    # 2) Fallback: 3D topology auto-detection for unnamed rigs (e.g. SkinTokens bone_0..N)
    topo_map: dict[int, int] = {root: SOMA["Hips"]}

    # Root children: 2 downward chains = legs, 1 upward chain = spine
    root_ch = children_of[root]
    up_ch = max(root_ch, key=lambda c: rest_pos[c, 1])
    leg_chs = [c for c in root_ch if c != up_ch]

    # Detect facing from foot->toe Z delta (toes point forward!)
    facing = 1.0
    for lc in leg_chs:
        chain = _chain_descendants(children_of, lc)
        if len(chain) >= 4:
            dz = rest_pos[chain[3], 2] - rest_pos[chain[2], 2]
            if abs(dz) > 1e-3:
                facing = 1.0 if dz > 0 else -1.0
                break

    # Assign Left vs Right legs (in +Z forward, Left has larger X; in -Z forward, Left has smaller X)
    if len(leg_chs) >= 2:
        leg_chs = sorted(leg_chs, key=lambda c: rest_pos[c, 0] * facing, reverse=True)
        for side, lc in (("Left", leg_chs[0]), ("Right", leg_chs[1])):
            chain = _chain_descendants(children_of, lc)
            slots = [SOMA[f"{side}UpLeg"], SOMA[f"{side}Leg"], SOMA[f"{side}Foot"], SOMA[f"{side}Toe"]]
            for j_idx, s_idx in zip(chain, slots):
                topo_map[j_idx] = s_idx

    # Walk central spine chain upward (always follow child closest to x=root.x with highest y)
    spine_nodes = []
    cur = up_ch
    arm_candidates = []
    while True:
        spine_nodes.append(cur)
        chs = children_of[cur]
        if not chs:
            break
        if len(chs) == 1:
            cur = chs[0]
        else:
            # Central child continues spine/neck; lateral symmetric pairs are arms or wings
            central = min(chs, key=lambda c: abs(rest_pos[c, 0] - rest_pos[root, 0]))
            laterals = [c for c in chs if c != central]
            if len(laterals) >= 2:
                arm_candidates.append(laterals)
            cur = central

    # Map spine nodes -> Spine1, Spine2, Chest, Neck, Head
    if len(spine_nodes) >= 5:
        topo_map[spine_nodes[0]] = SOMA["Spine1"]
        topo_map[spine_nodes[1]] = SOMA["Spine2"]
        topo_map[spine_nodes[2]] = SOMA["Chest"]
        topo_map[spine_nodes[-2]] = SOMA["Neck"]
        topo_map[spine_nodes[-1]] = SOMA["Head"]
    elif len(spine_nodes) >= 3:
        topo_map[spine_nodes[0]] = SOMA["Spine1"]
        topo_map[spine_nodes[-2]] = SOMA["Neck"]
        topo_map[spine_nodes[-1]] = SOMA["Head"]

    # Pick the lateral pair that represents ARMS (highest subtree/finger branching, or highest Y if tied)
    if arm_candidates:
        best_pair = max(
            arm_candidates,
            key=lambda pair: (
                sum(_max_branch_in_subtree(children_of, c) for c in pair),
                sum(_subtree_size(children_of, c) for c in pair),
                sum(rest_pos[c, 1] for c in pair),
            ),
        )
        best_pair = sorted(best_pair, key=lambda c: rest_pos[c, 0] * facing, reverse=True)
        for side, ac in (("Left", best_pair[0]), ("Right", best_pair[1])):
            chain = _chain_descendants(children_of, ac)
            slots = [SOMA[f"{side}Shoulder"], SOMA[f"{side}Arm"], SOMA[f"{side}ForeArm"], SOMA[f"{side}Hand"]]
            if len(chain) == 3:
                slots = slots[1:]  # No clavicle/shoulder bone
            for j_idx, s_idx in zip(chain, slots):
                topo_map[j_idx] = s_idx

    return topo_map, facing


def generate_master_clips(
    prompts: list[str],
    out_paths: list[Path],
    adapter_repo: str = "ubaada/kimodo-qwen3-0.6b-adapter",
    quant: str = "bf16",
    num_frames: int = 150,
    num_steps: int = 50,
    seed: int = 42,
    kimodo_repo: Optional[str] = None,
) -> list[Path]:
    """Generate SOMA77 master motion clips (.npz) with Kimodo + Qwen3-0.6B adapter."""
    if kimodo_repo:
        sys.path.insert(0, str(Path(kimodo_repo).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    import torch
    from kimodo.model.load_model import load_model
    from kimodo.skeleton import batch_rigid_transform
    from kimodo_qwen_encoder import QwenKimodoEncoder, quantize_kimodo

    enc = QwenKimodoEncoder.from_pretrained(adapter_repo, device="cuda", quant=quant)
    model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=enc)
    if quant in ("bf16", "fp16", "q4", "q8"):
        model = quantize_kimodo(model, quant)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        out = model(
            prompts=prompts,
            num_frames=num_frames,
            num_denoising_steps=num_steps,
            post_processing=False,
            return_numpy=False,
            progress_bar=lambda x: x,
        )

    skel77 = model.output_skeleton
    lrot = out["local_rot_mats"].cpu()  # [B, T, 77, 3, 3]
    jpos = out["posed_joints"].cpu()    # [B, T, 77, 3]
    bs, t_len, n_j = lrot.shape[:3]
    neut = skel77.neutral_joints.cpu()[None].expand(bs * t_len, -1, -1)
    _, grot = batch_rigid_transform(lrot.reshape(bs * t_len, n_j, 3, 3), neut, skel77.joint_parents.cpu(), skel77.root_idx)
    grot = grot.reshape(bs, t_len, n_j, 3, 3).numpy()
    root_pos = jpos[:, :, 0].numpy()
    soma_hip_y = float(-skel77.neutral_joints[71, 1].item())

    for i, path in enumerate(out_paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            soma_global_rots=grot[i].astype(np.float32),
            soma_root_pos=root_pos[i].astype(np.float32),
            soma_hip_y=np.float32(soma_hip_y),
            fps=np.float32(30.0),
            prompt=prompts[i],
        )
        print(f"Saved master clip: {path} ({t_len} frames @ 30fps)", flush=True)
    return out_paths


def bake_clips_into_glb(
    glb_path: Path,
    clip_paths: list[Path],
    out_path: Path,
    bone_map_json: Optional[Path] = None,
    anims_only: bool = False,
) -> Path:
    """Retarget SOMA77 master .npz clips onto any rigged .glb and bake as glTF Animation tracks."""
    try:
        from pygltflib import (
            ARRAY_BUFFER,
            Accessor,
            Animation,
            AnimationChannel,
            AnimationChannelTarget,
            AnimationSampler,
            BufferView,
            GLTF2,
        )
    except ImportError as exc:
        raise ImportError("GLB baking requires pygltflib: pip install pygltflib") from exc

    gltf = GLTF2().load(str(glb_path))
    blob = bytearray(gltf.binary_blob() or b"")
    if not gltf.skins:
        raise ValueError(f"{glb_path} has no skin/skeleton to animate.")

    n_nodes = len(gltf.nodes)
    parent_of = [-1] * n_nodes
    for idx, nd in enumerate(gltf.nodes):
        for ch in nd.children or []:
            parent_of[ch] = idx

    local_mats = [node_local_mat(nd) for nd in gltf.nodes]
    world_mats = [None] * n_nodes

    def get_world(i):
        if world_mats[i] is not None:
            return world_mats[i]
        p = parent_of[i]
        world_mats[i] = local_mats[i] if p == -1 else (get_world(p) @ local_mats[i])
        return world_mats[i]

    for i in range(n_nodes):
        get_world(i)

    skin = gltf.skins[0]
    joint_nodes = list(skin.joints)
    node_to_jidx = {n: i for i, n in enumerate(joint_nodes)}
    n_j = len(joint_nodes)
    j_names = [gltf.nodes[n].name or f"bone_{i}" for i, n in enumerate(joint_nodes)]
    j_parents = [node_to_jidx.get(parent_of[n], -1) for n in joint_nodes]

    # World rest pose
    raw_rest_pos = np.zeros((n_j, 3), dtype=np.float32)
    raw_rest_rot = np.zeros((n_j, 3, 3), dtype=np.float32)
    for i, n in enumerate(joint_nodes):
        W = world_mats[n]
        raw_rest_pos[i] = W[:3, 3]
        R = W[:3, :3].copy()
        raw_rest_rot[i] = R / np.maximum(np.linalg.norm(R, axis=0, keepdims=True), 1e-8)

    # Determine bone mapping + facing
    if bone_map_json is not None:
        raw_map = json.loads(bone_map_json.read_text(encoding="utf-8"))
        name_to_j = {n: i for i, n in enumerate(j_names)}
        j_to_soma = {}
        for target_b, soma_b in raw_map.items():
            j_idx = int(target_b) if str(target_b).isdigit() else name_to_j[target_b]
            s_idx = int(soma_b) if str(soma_b).isdigit() else SOMA[soma_b]
            j_to_soma[j_idx] = s_idx
        la = next((j for j, s in j_to_soma.items() if s == SOMA["LeftArm"]), None)
        ra = next((j for j, s in j_to_soma.items() if s == SOMA["RightArm"]), None)
        facing = 1.0 if (la is None or ra is None or raw_rest_pos[la, 0] > raw_rest_pos[ra, 0]) else -1.0
    else:
        j_to_soma, facing = auto_map_bones(j_names, j_parents, raw_rest_pos)

    soma_to_j = {s: j for j, s in j_to_soma.items()}
    print(f"Mapped {len(j_to_soma)} bones (facing={'+Z' if facing > 0 else '-Z'}):", flush=True)
    inv_soma = {v: k for k, v in SOMA.items()}
    for j_idx, s_idx in sorted(j_to_soma.items()):
        print(f"  {j_names[j_idx]:24s} -> SOMA:{inv_soma.get(s_idx, s_idx)}", flush=True)

    # Align rest pose into SOMA +Z world space if character faces -Z
    R_align = np.eye(3, dtype=np.float32) if facing > 0 else np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
    rest_pos = (R_align @ raw_rest_pos.T).T
    rest_rot = np.einsum("ij,njk->nik", R_align, raw_rest_rot)

    # Compute A-pose -> T-pose alignment for arm bones
    a2t = {i: np.eye(3, dtype=np.float32) for i in range(n_j)}
    for side, tdir in (("Left", np.array([1.0, 0.0, 0.0], dtype=np.float32)), ("Right", np.array([-1.0, 0.0, 0.0], dtype=np.float32))):
        arm_j = soma_to_j.get(SOMA[f"{side}Arm"])
        fa_j = soma_to_j.get(SOMA[f"{side}ForeArm"])
        hand_j = soma_to_j.get(SOMA[f"{side}Hand"])
        if arm_j is not None and fa_j is not None:
            a2t[arm_j] = rot_between(rest_pos[fa_j] - rest_pos[arm_j], tdir)
        if fa_j is not None and hand_j is not None:
            a2t[fa_j] = rot_between(rest_pos[hand_j] - rest_pos[fa_j], tdir)
            a2t[hand_j] = a2t[fa_j]

    # Root node parent world transform (for converting retargeted world root -> glTF node-local TRS)
    root_j = soma_to_j[SOMA["Hips"]]
    root_node_idx = joint_nodes[root_j]
    root_parent_node = parent_of[root_node_idx]
    if root_parent_node != -1:
        Wp = world_mats[root_parent_node]
        Rp = Wp[:3, :3].copy()
        sp = float(np.linalg.norm(Rp[:, 0]))
        Rp /= max(sp, 1e-8)
        tp = Wp[:3, 3].copy()
    else:
        Rp, sp, tp = np.eye(3, dtype=np.float32), 1.0, np.zeros(3, dtype=np.float32)

    # Compute target hip height above feet
    foot_ys = [rest_pos[soma_to_j[s], 1] for s in (SOMA["LeftToe"], SOMA["RightToe"], SOMA["LeftFoot"], SOMA["RightFoot"]) if s in soma_to_j]
    min_y = min(foot_ys) if foot_ys else 0.0
    target_hip_h = max(float(rest_pos[root_j, 1] - min_y), 0.1)

    topo = []
    vis = set()
    while len(topo) < n_j:
        for i in range(n_j):
            if i not in vis and (j_parents[i] == -1 or j_parents[i] in vis):
                topo.append(i)
                vis.add(i)

    rest_rot_local = np.zeros((n_j, 3, 3), dtype=np.float32)
    for i in range(n_j):
        p = j_parents[i]
        rest_rot_local[i] = rest_rot[i] if p == -1 else (rest_rot[p].T @ rest_rot[i])

    # Strip geometry if --anims-only
    if anims_only:
        gltf.meshes = []
        gltf.materials = []
        gltf.textures = []
        gltf.images = []
        gltf.samplers = []
        for nd in gltf.nodes:
            nd.mesh = None
            nd.skin = None
        gltf.skins = []
        gltf.animations = []
        gltf.accessors = []
        gltf.bufferViews = []
        blob = bytearray()

    # glTF 2.0 forbids animating a node that defines `matrix`; decompose to TRS if present
    for j in j_to_soma:
        nd = gltf.nodes[joint_nodes[j]]
        if nd.matrix is not None:
            M = np.array(nd.matrix, dtype=np.float32).reshape(4, 4).T
            t = M[:3, 3]
            sx = float(np.linalg.norm(M[:3, 0]))
            sy = float(np.linalg.norm(M[:3, 1]))
            sz = float(np.linalg.norm(M[:3, 2]))
            R = M[:3, :3].copy()
            R[:, 0] /= max(sx, 1e-8)
            R[:, 1] /= max(sy, 1e-8)
            R[:, 2] /= max(sz, 1e-8)
            q = mat3_to_quat_xyzw(R[None])[0]
            nd.translation = [float(t[0]), float(t[1]), float(t[2])]
            nd.rotation = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
            nd.scale = [sx, sy, sz]
            nd.matrix = None

    def append_accessor(arr: np.ndarray, acc_type: str, include_minmax: bool = False) -> int:
        # 4-byte align
        while len(blob) % 4 != 0:
            blob.append(0)
        raw = arr.astype(np.float32).tobytes()
        bv_idx = len(gltf.bufferViews)
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=len(raw)))
        blob.extend(raw)
        acc = Accessor(
            bufferView=bv_idx,
            componentType=5126,  # FLOAT
            count=len(arr),
            type=acc_type,
        )
        if include_minmax:
            acc.min = [float(arr.min())]
            acc.max = [float(arr.max())]
        acc_idx = len(gltf.accessors)
        gltf.accessors.append(acc)
        return acc_idx

    if gltf.animations is None:
        gltf.animations = []

    for cpath in clip_paths:
        clip = np.load(cpath, allow_pickle=True)
        soma_grot = clip["soma_global_rots"].astype(np.float32)  # [T, 77, 3, 3]
        soma_rpos = clip["soma_root_pos"].astype(np.float32)     # [T, 3]
        soma_hip_y = float(clip["soma_hip_y"])
        fps = float(clip["fps"])
        t_len = soma_grot.shape[0]
        y_scale = target_hip_h / max(soma_hip_y, 0.5)

        # Compute retargeted global rotations in SOMA +Z space, then rotate back by R_align^T into glTF world
        g_rot_soma = np.zeros((t_len, n_j, 3, 3), dtype=np.float32)
        for j in topo:
            p = j_parents[j]
            s_idx = j_to_soma.get(j)
            if s_idx is not None:
                g_rot_soma[:, j] = soma_grot[:, s_idx] @ (a2t[j] @ rest_rot[j])
            elif p == -1:
                g_rot_soma[:, j] = rest_rot[j][None]
            else:
                g_rot_soma[:, j] = g_rot_soma[:, p] @ rest_rot_local[j]

        # Back to glTF world space
        g_rot_world = np.einsum("ij,tnjk->tnik", R_align.T, g_rot_soma)
        r_pos_world = (R_align.T @ (soma_rpos * y_scale).T).T
        r_pos_world[:, 1] += min_y  # keep feet planted at target's ground level

        # Convert to glTF node-local translation (root) and rotations (all mapped joints)
        root_local_t = (Rp.T @ (r_pos_world - tp).T).T / max(sp, 1e-8)
        times = (np.arange(t_len, dtype=np.float32) / fps)
        time_acc = append_accessor(times, "SCALAR", include_minmax=True)

        samplers = []
        channels = []

        # Root translation channel
        t_acc = append_accessor(root_local_t, "VEC3")
        s_idx_t = len(samplers)
        samplers.append(AnimationSampler(input=time_acc, output=t_acc, interpolation="LINEAR"))
        channels.append(AnimationChannel(sampler=s_idx_t, target=AnimationChannelTarget(node=root_node_idx, path="translation")))

        # Rotation channels for every mapped joint
        for j in sorted(j_to_soma.keys()):
            p = j_parents[j]
            if p == -1:
                lrot = np.einsum("ij,tjk->tik", Rp.T, g_rot_world[:, j])
            else:
                lrot = np.einsum("tji,tjk->tik", g_rot_world[:, p], g_rot_world[:, j])
            quats = mat3_to_quat_xyzw(lrot)  # [T, 4] xyzw
            # Ensure hemisphere continuity across frames for clean SLERP
            for f in range(1, t_len):
                if np.dot(quats[f - 1], quats[f]) < 0:
                    quats[f] = -quats[f]
            r_acc = append_accessor(quats, "VEC4")
            s_idx_r = len(samplers)
            samplers.append(AnimationSampler(input=time_acc, output=r_acc, interpolation="LINEAR"))
            channels.append(
                AnimationChannel(sampler=s_idx_r, target=AnimationChannelTarget(node=joint_nodes[j], path="rotation"))
            )

        gltf.animations.append(Animation(name=cpath.stem, channels=channels, samplers=samplers))
        print(f"Baked animation '{cpath.stem}' ({t_len} frames, {len(channels)} channels)", flush=True)

    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(out_path))
    print(f"Wrote animated GLB: {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Kimodo master animations and bake them into any rigged .glb.")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate SOMA77 master clip(s) (.npz) from text prompt(s)")
    g.add_argument("--prompt", action="append", required=True, help="Text prompt (pass multiple times for a batch)")
    g.add_argument("--out", action="append", required=True, help="Output .npz path(s), matching --prompt count")
    g.add_argument("--adapter", default="ubaada/kimodo-qwen3-0.6b-adapter")
    g.add_argument("--quant", default="bf16", choices=["bf16", "fp16", "q8", "q4"])
    g.add_argument("--frames", type=int, default=150)
    g.add_argument("--steps", type=int, default=50)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--kimodo-repo", default=None)

    b = sub.add_parser("bake", help="Retarget & bake SOMA77 master clip(s) into a target rigged .glb (CPU)")
    b.add_argument("--glb", required=True, help="Input rigged character .glb")
    b.add_argument("--clip", action="append", required=True, help="Input master .npz clip(s)")
    b.add_argument("--out", required=True, help="Output animated .glb")
    b.add_argument("--bone-map", default=None, help="Optional JSON mapping target bone name/idx -> SOMA bone name")
    b.add_argument("--anims-only", action="store_true", help="Strip meshes/textures and export animation-only .glb")

    a = sub.add_parser("animate", help="Generate from prompt(s) and bake directly into a target .glb")
    a.add_argument("--glb", required=True, help="Input rigged character .glb")
    a.add_argument("--prompt", action="append", required=True, help="Text prompt(s)")
    a.add_argument("--name", action="append", default=None, help="Optional animation clip name(s)")
    a.add_argument("--out", required=True, help="Output animated .glb")
    a.add_argument("--save-clips-dir", default=None, help="Optional dir to keep master SOMA77 .npz clips")
    a.add_argument("--adapter", default="ubaada/kimodo-qwen3-0.6b-adapter")
    a.add_argument("--quant", default="bf16", choices=["bf16", "fp16", "q8", "q4"])
    a.add_argument("--frames", type=int, default=150)
    a.add_argument("--steps", type=int, default=50)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--bone-map", default=None)
    a.add_argument("--anims-only", action="store_true")
    a.add_argument("--kimodo-repo", default=None)

    args = p.parse_args()
    if args.cmd == "generate":
        assert len(args.prompt) == len(args.out), "--prompt and --out counts must match"
        generate_master_clips(
            args.prompt, [Path(x) for x in args.out], args.adapter, args.quant, args.frames, args.steps, args.seed, args.kimodo_repo
        )
    elif args.cmd == "bake":
        bake_clips_into_glb(
            Path(args.glb),
            [Path(x) for x in args.clip],
            Path(args.out),
            Path(args.bone_map) if args.bone_map else None,
            args.anims_only,
        )
    elif args.cmd == "animate":
        import tempfile

        names = args.name or [f"clip_{i}" for i in range(len(args.prompt))]
        assert len(names) == len(args.prompt), "--name and --prompt counts must match"
        clip_dir = Path(args.save_clips_dir) if args.save_clips_dir else Path(tempfile.mkdtemp(prefix="kimodo_clips_"))
        clip_paths = [clip_dir / f"{n}.npz" for n in names]
        generate_master_clips(
            args.prompt, clip_paths, args.adapter, args.quant, args.frames, args.steps, args.seed, args.kimodo_repo
        )
        bake_clips_into_glb(
            Path(args.glb),
            clip_paths,
            Path(args.out),
            Path(args.bone_map) if args.bone_map else None,
            args.anims_only,
        )


if __name__ == "__main__":
    main()
