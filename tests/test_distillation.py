"""Distillation pipeline tests on tiny SYNTHETIC fixtures (never S3DIS results); CPU only, no teacher download."""
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import baseline.common as common  # noqa: E402
from baseline.data import CachedRooms, prepare, synthetic_fixture  # noqa: E402
from data import s3dis  # noqa: E402
from distillation import stanford2d3ds as s2d  # noqa: E402
from distillation.config import read_distill_config, read_finetune_config, read_teacher_config  # noqa: E402
from distillation.loss import masked_cosine_loss  # noqa: E402
from distillation.model import DistillStudent, load_encoder, save_encoder  # noqa: E402
from distillation.pipeline import build_targets, extract_features  # noqa: E402
from distillation.targets import TargetStore, build_room_targets, save_room_targets  # noqa: E402
from distillation.teacher import (DinoV2Teacher, Preprocess, load_room_features, pixel_to_patch,  # noqa: E402
                                  save_room_features)
from distillation import finetune, trainer  # noqa: E402
from models.graph_variants import DGCNNSegWithGraphPolicy  # noqa: E402

OPENCV_FORWARD_Y = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])    # camera looks along +y, image y = -z
OPENCV_BACKWARD_Y = np.array([[-1., 0, 0], [0, 0, -1], [0, -1, 0]])  # camera looks along -y


class FakeDino(nn.Module):
    """Stands in for dinov2_vits14: 14-px patch tokens of width 384 plus a CLS token that must be dropped."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.proj = nn.Conv2d(3, 384, 14, 14)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=g) * 0.05)
            self.proj.bias.copy_(torch.randn(384, generator=g))
        self.cls = nn.Parameter(torch.full((1, 384), 7.))

    def forward_features(self, x):
        return {"x_norm_clstoken": self.cls.expand(len(x), -1),
                "x_norm_patchtokens": self.proj(x).flatten(2).transpose(1, 2)}


def rt(R, centre):
    return np.hstack([R, (-R @ np.asarray(centre, float))[:, None]])


K = np.array([[30., 0, 28], [0, 30., 28], [0, 0, 1]])


# ----------------------------------------------------------------------------- teacher
def test_teacher_patch_shape_frozen_and_deterministic():
    pre = Preprocess(image_size=56)
    teacher = DinoV2Teacher(FakeDino(), pre, amp=True)
    teacher.train()
    assert not teacher.training and not teacher.backbone.training
    assert all(not p.requires_grad for p in teacher.parameters())
    image = np.random.default_rng(0).integers(0, 256, (70, 90, 3), dtype=np.uint8)
    x = pre.image_to_tensor(image)[None]
    assert x.shape == (1, 3, 56, 56)
    before = [p.clone() for p in teacher.parameters()]
    a, b = teacher(x), teacher(x)
    assert a.shape == (1, 384, 4, 4) and torch.equal(a, b)
    assert not a.requires_grad
    assert not torch.isclose(a, torch.full_like(a, 7.)).all()   # CLS token is not in the map
    assert all(torch.equal(p, q) for p, q in zip(before, teacher.parameters()))
    with pytest.raises(ValueError, match="expected 56x56"):
        teacher(torch.zeros(1, 3, 42, 42))


def test_pixel_to_patch_is_a_per_axis_scale():
    pre = Preprocess(image_size=518)
    assert pre.grid == 37
    uv = np.array([[0., 0.], [1079.999, 1079.999], [540., 0.], [29.18, 29.18], [29.20, 0.]])
    patch = pixel_to_patch(uv, (1080, 1080), pre)
    assert patch[0].tolist() == [0, 0] and patch[1].tolist() == [36, 36]
    assert patch[2].tolist() == [0, 18]
    # One 14-px processed patch spans 14 * 1080 / 518 = 29.19 original pixels.
    assert patch[3].tolist() == [0, 0] and patch[4].tolist() == [0, 1]
    rect = pixel_to_patch(np.array([[99.9, 49.9]]), (50, 100), Preprocess(image_size=56))
    assert rect.tolist() == [[3, 3]]


def test_feature_cache_roundtrip(tmp_path):
    feats = np.random.default_rng(1).standard_normal((3, 384, 4, 4)).astype(np.float32)
    save_room_features(tmp_path, "Area_1/office_1", ["a", "b", "c"], feats, [(56, 56)] * 3, {"m": 1})
    loaded, meta = load_room_features(tmp_path, "Area_1/office_1")
    assert loaded.dtype == np.float16 and np.allclose(loaded, feats, atol=2e-3)
    assert meta["view_ids"] == ["a", "b", "c"] and meta["image_hw"] == [[56, 56]] * 3
    with pytest.raises(FileExistsError):
        save_room_features(tmp_path, "Area_1/office_1", ["a", "b", "c"], feats, [(56, 56)] * 3, {})


# ----------------------------------------------------------------------------- geometry
def test_projection_conventions():
    pose = rt(OPENCV_FORWARD_Y, [1., -2., 1.5])
    uv, z = s2d.project(np.array([[1., 0., 1.5], [1., -3., 1.5]]), K, pose, "w2c_opencv")
    assert np.allclose(uv[0], [28, 28]) and np.isclose(z[0], 2.) and z[1] < 0
    gl = np.diag([1., -1., -1.]) @ pose   # the same camera written in OpenGL axes
    uv_gl, z_gl = s2d.project(np.array([[1.2, 0., 1.6]]), K, gl, "w2c_opengl")
    uv_cv, z_cv = s2d.project(np.array([[1.2, 0., 1.6]]), K, pose, "w2c_opencv")
    assert np.allclose(uv_gl, uv_cv) and np.allclose(z_gl, z_cv)
    c2w = np.hstack([OPENCV_FORWARD_Y.T, np.array([[1.], [-2.], [1.5]])])
    assert np.allclose(s2d.project(np.array([[1.2, 0., 1.6]]), K, c2w, "c2w_opencv")[0], uv_cv)
    assert np.allclose(s2d.camera_center(pose, "w2c_opencv"), [1., -2., 1.5])


def test_frame_name_parsing():
    assert s2d.parse_frame_name("camera_0a1b_office_10_frame_3_domain_rgb.png") == {
        "uuid": "0a1b", "room": "office_10", "frame": "3", "domain": "rgb"}
    assert s2d.parse_frame_name("camera_0a1b__WC_1_frame_12_domain__pose.json")["room"] == "WC_1"
    assert s2d.parse_frame_name("camera_0a1b_office_1_frame_equirectangular_domain_rgb.png") is None


# ----------------------------------------------------------------------------- targets
def _depth_from(points, pose, H=56, W=56, missing=()):
    depth = np.full((H, W), np.nan, np.float32)
    uv, z = s2d.project(points, K, pose, "w2c_opencv")
    for (u, v), d in zip(uv, z):
        if d > 0 and 0 <= u < W and 0 <= v < H:
            r, c = int(v), int(u)
            if not np.isfinite(depth[r, c]) or d < depth[r, c]:
                depth[r, c] = d
    for r, c in missing:
        depth[r, c] = np.nan
    return depth


def test_targets_single_multi_view_masks_and_mean():
    pre = Preprocess(image_size=56)
    p_both = [1.0, 0.5, 1.5]      # seen by both cameras
    p_one = [1.0, 0.9, 3.9]       # inside view 0 only (view 1 sees it out of bounds)
    p_occluded = [1.0, 1.5, 1.5]  # behind p_both along view 0's ray: depth mismatch in view 0
    p_behind = [1.0, -3.0, 1.5]   # behind camera 0, out of view 1
    xyz = np.array([p_both, p_one, p_occluded, p_behind])
    v0, v1 = rt(OPENCV_FORWARD_Y, [1., -2., 1.5]), rt(OPENCV_BACKWARD_Y, [1., 2.6, 1.5])
    d0 = _depth_from(xyz[[0, 1]], v0)
    d1 = _depth_from(xyz[[0]], v1)
    assert np.isnan(s2d.project(xyz[[1]], K, v1, "w2c_opencv")[0]).any() or \
        not (0 <= s2d.project(xyz[[1]], K, v1, "w2c_opencv")[0][0, 1] < 56)
    feats = np.random.default_rng(2).standard_normal((2, 384, 4, 4)).astype(np.float32)
    result = build_room_targets(xyz, [(K, v0, d0), (K, v1, d1)], feats, pre, "w2c_opencv", 0.1)
    assert result["valid"].tolist() == [True, True, False, False]
    assert result["n_views"].tolist() == [2, 1, 0, 0]
    t = result["target"].astype(np.float32)

    def feature(view, point):
        uv, _ = s2d.project(xyz[[point]], K, [v0, v1][view], "w2c_opencv")
        r, c = pixel_to_patch(uv, (56, 56), pre)[0]
        return F.normalize(torch.from_numpy(feats[view][:, r, c]), dim=0).numpy()

    expected_both = feature(0, 0) + feature(1, 0)
    assert np.allclose(t[0], expected_both / np.linalg.norm(expected_both), atol=2e-3)
    assert np.allclose(t[1], feature(0, 1), atol=2e-3)                    # single view: its own feature
    assert np.all(t[2:] == 0)
    assert np.allclose(np.linalg.norm(t[result["valid"]], axis=1), 1, atol=2e-3)
    assert np.isfinite(t).all()
    assert sorted(zip(result["obs_point"].tolist(), result["obs_view"].tolist())) == [(0, 0), (0, 1), (1, 0)]
    assert result["stats"]["single_view_points"] == 1 and result["stats"]["multi_view_points"] == 1
    # Missing depth invalidates an otherwise visible point.
    r, c = (int(x) for x in s2d.project(xyz[[1]], K, v0, "w2c_opencv")[0][0, ::-1])
    missing = build_room_targets(xyz, [(K, v0, _depth_from(xyz[[0, 1]], v0, missing=[(r, c)])), (K, v1, d1)],
                                 feats, pre, "w2c_opencv", 0.1)
    assert missing["valid"].tolist() == [True, False, False, False]


def test_opposed_views_average_to_an_invalid_target():
    pre = Preprocess(image_size=56)
    xyz = np.array([[1.0, 0.5, 1.5]])
    v0, v1 = rt(OPENCV_FORWARD_Y, [1., -2., 1.5]), rt(OPENCV_BACKWARD_Y, [1., 2.6, 1.5])
    feats = np.zeros((2, 384, 4, 4), np.float32)
    feats[0, 0], feats[1, 0] = 1., -1.
    result = build_room_targets(xyz, [(K, v0, _depth_from(xyz, v0)), (K, v1, _depth_from(xyz, v1))],
                                feats, pre, "w2c_opencv", 0.1)
    assert result["n_views"].tolist() == [2] and result["valid"].tolist() == [False]
    assert result["degenerate_mean_points"] == 1


# ----------------------------------------------------------------------------- loss, student, checkpoint
def test_masked_cosine_loss():
    s = torch.randn(2, 384, 16, requires_grad=True)
    t = F.normalize(torch.randn(2, 16, 384), dim=2)
    none = torch.zeros(2, 16, dtype=torch.bool)
    loss, cos = masked_cosine_loss(s, t, none)
    assert loss.item() == 0 and torch.isnan(cos)
    loss.backward()
    assert torch.equal(s.grad, torch.zeros_like(s))
    valid = torch.zeros(2, 16, dtype=torch.bool)
    valid[0, :5] = True
    loss, _ = masked_cosine_loss(s, t, valid)
    manual = (1 - F.cosine_similarity(s[0, :, :5].T, t[0, :5], dim=1)).mean()
    assert torch.isclose(loss, manual)
    aligned, cos = masked_cosine_loss(t.transpose(1, 2) * 3., t, valid)
    assert aligned.abs().item() < 1e-6 and torch.isclose(cos, torch.tensor(1.))
    with pytest.raises(ValueError):
        masked_cosine_loss(s, t.transpose(1, 2), valid)


def test_student_gradients_and_encoder_checkpoint(tmp_path):
    torch.manual_seed(0)
    student = DistillStudent(k=4, emb_dims=32)
    teacher = DinoV2Teacher(FakeDino(), Preprocess(image_size=56))
    frozen = [p.clone() for p in teacher.parameters()]
    x = torch.randn(2, 6, 32)
    out = student(x)
    assert out.shape == (2, 384, 32)
    valid = torch.rand(2, 32) > .3
    loss, _ = masked_cosine_loss(out, F.normalize(torch.randn(2, 32, 384), dim=2), valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in student.projection.parameters())
    assert sum(float(p.grad.abs().sum()) for p in student.encoder.parameters() if p.grad is not None) > 0
    assert all(torch.equal(p, q) for p, q in zip(frozen, teacher.parameters()))
    path = tmp_path / "encoder.pt"
    save_encoder(path, student, {"k": 4}, {"epoch": 1})
    seg = DGCNNSegWithGraphPolicy(k=4, emb_dims=32)
    classifier = seg.classifier.weight.clone()
    info = load_encoder(seg, path, torch.device("cpu"))
    assert info["loaded_tensors"] == len(student.encoder.state_dict())
    for key, value in student.encoder.state_dict().items():
        assert torch.equal(seg.encoder.state_dict()[key], value)
    assert torch.equal(seg.classifier.weight, classifier)
    seg.eval()
    assert seg(x).shape == (2, 13, 32)
    assert not any("projection" in k for k in torch.load(path, weights_only=True)["encoder"])


# ----------------------------------------------------------------------------- synthetic end-to-end
def _write_views(raw: Path, s2d_root: Path, rooms: list[str]) -> None:
    """Render two registered 56x56 frames per room from its own annotation points (z-buffered depth)."""
    from PIL import Image
    rng = np.random.default_rng(3)
    for room_id in rooms:
        area, name = room_id.split("/")
        room = s3dis.load_room(raw, area, name)
        base = s2d_root / f"area_{area[-1]}" / "data"
        for frame, (R, centre) in enumerate([(OPENCV_FORWARD_Y, [1., -1.5, 1.5]), (OPENCV_BACKWARD_Y, [1., 3.5, 1.5])]):
            pose = rt(R, centre)
            depth = np.full((56, 56), np.nan, np.float32)
            uv, z = s2d.project(room.xyz, K, pose, "w2c_opencv")
            for (u, v), d in zip(uv, z):
                if d > 0 and 0 <= u < 56 and 0 <= v < 56:
                    sl = (slice(max(0, int(v) - 1), int(v) + 2), slice(max(0, int(u) - 1), int(u) + 2))
                    depth[sl] = np.fmin(depth[sl], d)
            stem = f"camera_{uuid.UUID(int=int(rng.integers(2 ** 62))).hex}_{name}_frame_{frame}_domain_"
            for d in ("rgb", "depth", "pose"):
                (base / d).mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (56, 56, 3), dtype=np.uint8)).save(base / "rgb" / f"{stem}rgb.png")
            raw_depth = np.where(np.isfinite(depth), np.round(depth * 512), 65535).astype(np.uint16)
            Image.fromarray(raw_depth).save(base / "depth" / f"{stem}depth.png")
            (base / "pose" / f"{stem}pose.json").write_text(json.dumps(
                {"camera_k_matrix": K.tolist(), "camera_rt_matrix": pose.tolist(),
                 "camera_location": centre, "room": f"{name}_{area[-1]}"}))


def test_synthetic_end_to_end_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "NAS_ROOT", tmp_path)
    raw, cache_root = tmp_path / "raw", tmp_path / "cache"
    synthetic_fixture(raw)
    base = json.loads((REPO / "configs_exp/nick-baseline/synthetic-smoke.json").read_text())
    base.update(data_root=str(raw), cache_root=str(cache_root))
    prepare(base)
    manifest = json.loads(next(cache_root.glob("split-*.json")).read_text())
    area1 = [r for r in manifest["train_pool"] + manifest["val"] if r.startswith("Area_1/")]
    _write_views(raw, tmp_path / "s2d", area1)
    shared = {"cache_root": str(cache_root), "split_seed": 0, "val_fraction": 0.2}

    def write(name, config):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(config))
        return path

    teacher_path = write("teacher", {
        "kind": "SYNTHETIC_SMOKE", **shared, "stanford2d3ds_root": str(tmp_path / "s2d"), "areas": ["Area_1"],
        "splits": ["train_pool", "val"], "feature_root": str(tmp_path / "features"),
        "target_root": str(tmp_path / "targets"), "image_size": 56, "amp": True, "batch_size": 3,
        "camera_convention": "w2c_opencv", "depth_tolerance_m": 0.1, "candidate_views": "same_room",
        "patch_assignment": "direct", "aggregation": "mean", "device": "cpu"})
    tconfig = read_teacher_config(teacher_path)
    summary = extract_features(tconfig, backbone=FakeDino(), log=lambda *_: None)
    assert summary["determinism_checked"] and summary["teacher_parameters_unchanged"]
    assert set(summary["rooms"]) == set(area1)
    targets = build_targets(tconfig, log=lambda *_: None)
    assert targets["overall"]["valid_points"] > 0 and not targets["missing_features"]
    with pytest.raises(ValueError, match="cached targets were built"):   # never mix rooms built with other settings
        build_targets({**tconfig, "depth_tolerance_m": 0.05}, log=lambda *_: None)

    # Point identity: target row i belongs to cached point i; recompute one observation from scratch.
    store = TargetStore(tmp_path / "targets", cache_root)
    rooms = CachedRooms(cache_root)
    room_id = area1[0]
    t, room = store.get(room_id), rooms.get(room_id)
    assert len(t["target"]) == len(room) and t["valid"].any()
    obs = {n: np.load(tmp_path / "targets/rooms" / room_id / f"{n}.npy") for n in ("obs_point", "obs_view", "obs_patch")}
    feats, fmeta = load_room_features(tmp_path / "features", room_id)
    i = int(np.flatnonzero(t["n_views"] == 1)[0]) if (t["n_views"] == 1).any() else int(obs["obs_point"][0])
    rows_for_i = np.flatnonzero(obs["obs_point"] == i)
    zs = [F.normalize(torch.from_numpy(feats[obs["obs_view"][j]][:, obs["obs_patch"][j, 0], obs["obs_patch"][j, 1]]
                                       .astype(np.float32)), dim=0) for j in rows_for_i]
    mean = torch.stack(zs).mean(0)
    assert np.allclose(t["target"][i], F.normalize(mean, dim=0).numpy(), atol=3e-3)
    # make_sample indices pick the same rows for student input and target.
    feats_s, _, info = s3dis.make_sample(room, n=32, seed=5)
    assert np.allclose(feats_s[:, :3] + info["origin"], room.xyz[info["indices"]], atol=1e-6)
    assert np.array_equal(np.asarray(t["valid"][info["indices"]]), np.asarray(t["valid"])[info["indices"]])
    # A target cache built for other points is refused.
    meta_path = tmp_path / "targets/rooms" / room_id / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "s3dis_xyz_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="different xyz"):
        TargetStore(tmp_path / "targets", cache_root).get(room_id)
    meta_path.write_text(json.dumps(meta))

    train_common = {"seed": 0, "num_points": 32, "block_size": 1.5, "voxel_size": 0.02, "batch_size": 2,
                    "epochs": 1, "steps_per_epoch": 2, "lr": 0.001, "k": 4, "emb_dims": 32,
                    "graph_mode": "dynamic", "device": "cpu"}
    distill_path = write("distill", {"kind": "SYNTHETIC_SMOKE", **shared, **train_common,
                                     "target_root": str(tmp_path / "targets"), "areas": ["Area_1"],
                                     "train_split": "train_pool", "monitor_split": "val", "teacher_dim": 384,
                                     "output_dir": str(tmp_path / "runs/distill")})
    dout = trainer.run(distill_path, read_distill_config(distill_path))
    epoch = json.loads((dout / "epochs.jsonl").read_text().splitlines()[0])
    assert epoch["grad_norm_encoder_mean"] > 0 and epoch["grad_norm_projection_mean"] > 0
    assert 0 < epoch["sampled_valid_fraction"] <= 1 and epoch["monitor"]["valid_points"] > 0
    rooms_json = json.loads((dout / "rooms.json").read_text())
    assert set(rooms_json["train_rooms"]) <= set(manifest["train_pool"]) and 0 < rooms_json["train_target_coverage"] <= 1
    assert json.loads((dout / "run.json").read_text())["status"] == "complete"

    finetune_path = write("finetune", {"kind": "SYNTHETIC_SMOKE", **shared, **train_common, "data_root": str(raw),
                                       "label_fraction": 0.25, "init_encoder": str(dout / "encoder.pt"),
                                       "dropout": 0.5, "output_dir": str(tmp_path / "runs/finetune")})
    fconfig = read_finetune_config(finetune_path)
    fout = finetune.run(finetune_path, fconfig)
    validation = json.loads((fout / "validation.json").read_text())
    assert 0 <= validation["mIoU"] <= 1 and validation["split"] == "val"
    assert (fout / "best.pt").is_file() and (fout / "last.pt").is_file()
    run_info = json.loads((fout / "run.json").read_text())
    assert run_info["init"]["init_encoder"] == str((dout / "encoder.pt").resolve())
    with pytest.raises(ValueError, match="disagree"):   # an encoder distilled under another split is refused
        load_encoder(DGCNNSegWithGraphPolicy(k=4, emb_dims=32), dout / "encoder.pt", torch.device("cpu"),
                     {**fconfig, "split_seed": 1})
    eout = finetune.run(finetune_path, {**fconfig, "output_dir": str(tmp_path / "runs/eval")}, checkpoint=fout / "best.pt")
    assert json.loads((eout / "evaluation.json").read_text())["mIoU"] == validation["mIoU"]
    with pytest.raises(ValueError, match="Area_5"):
        finetune.run(finetune_path, {**fconfig, "output_dir": str(tmp_path / "runs/test")},
                     checkpoint=fout / "best.pt", split="test")

def _p2_policy(**overrides):
    policy = {"candidate_views": "same_room", "patch_assignment": "direct", "view_selection": "all",
              "reliability": "none", "aggregation": "mean", "max_views": None,
              "consistency_min_cosine": 0.5, "selection_seed": 0}
    policy.update(overrides)
    return policy


def _two_view_scene():
    pre = Preprocess(image_size=56)
    xyz = np.array([[1.0, 0.5, 1.5]])
    v0, v1 = rt(OPENCV_FORWARD_Y, [1., -2., 1.5]), rt(OPENCV_BACKWARD_Y, [1., 2.6, 1.5])
    cameras = [(K, v0, _depth_from(xyz, v0)), (K, v1, _depth_from(xyz, v1))]
    return pre, xyz, cameras


def test_bilinear_centers_and_halfway_split():
    from distillation.p2 import bilinear_support
    row = np.array([0.5, 1.5, 3.5, 0.5])
    col = np.array([0.5, 1.5, 3.5, 1.0])
    r0, c0, r1, c1, w00, w01, w10, w11 = bilinear_support(row, col, 4)
    assert r0[:3].tolist() == [0, 1, 3] and c0[:3].tolist() == [0, 1, 3]
    assert np.allclose(w00[:3], 1) and np.allclose(w01[:3] + w10[:3] + w11[:3], 0)
    assert (r0[3], c0[3], c1[3]) == (0, 0, 1)
    assert w00[3] == pytest.approx(0.5) and w01[3] == pytest.approx(0.5)
    assert w10[3] == pytest.approx(0) and w11[3] == pytest.approx(0)


def test_patch_and_view_reliability_ends():
    from distillation.p2 import patch_reliability, view_reliability
    assert patch_reliability(np.array([1.5]), np.array([2.5]), 4)[0] == pytest.approx(1)
    assert patch_reliability(np.array([1.0]), np.array([2.0]), 4)[0] == pytest.approx(0, abs=1e-6)
    assert view_reliability(np.array([0.0]), 0.1)[0] == pytest.approx(1)
    assert view_reliability(np.array([0.1]), 0.1)[0] == pytest.approx(0)


def test_p2_direct_policy_matches_baseline_targets():
    pre, xyz, cameras = _two_view_scene()
    feats = np.random.default_rng(2).standard_normal((2, 384, 4, 4)).astype(np.float32)
    base = build_room_targets(xyz, cameras, feats, pre, "w2c_opencv", 0.1)
    other = build_room_targets(xyz, cameras, feats, pre, "w2c_opencv", 0.1, policy=_p2_policy())
    assert base["valid"].tolist() == other["valid"].tolist()
    assert np.allclose(base["target"].astype(np.float32), other["target"].astype(np.float32), atol=2e-3)


def test_consistency_keeps_one_view_when_features_oppose():
    pre, xyz, cameras = _two_view_scene()
    feats = np.zeros((2, 384, 4, 4), np.float32)
    feats[0, 0], feats[1, 0] = 1., -1.
    result = build_room_targets(xyz, cameras, feats, pre, "w2c_opencv", 0.1,
                                policy=_p2_policy(view_selection="consistency"))
    assert result["n_views"].tolist() == [1]
    assert result["valid"].tolist() == [True]
    assert np.allclose(np.linalg.norm(result["target"][0].astype(np.float32)), 1, atol=2e-3)


def test_random_view_cap_is_deterministic():
    pre, xyz, cameras = _two_view_scene()
    feats = np.random.default_rng(4).standard_normal((2, 384, 4, 4)).astype(np.float32)
    policy = _p2_policy(view_selection="random", max_views=1)
    first = build_room_targets(xyz, cameras, feats, pre, "w2c_opencv", 0.1, policy=policy)
    second = build_room_targets(xyz, cameras, feats, pre, "w2c_opencv", 0.1, policy=policy)
    assert first["n_views"].tolist() == [1]
    assert np.array_equal(first["target"], second["target"])
    assert np.array_equal(first["obs_view"], second["obs_view"])


def test_joint_reliability_drops_a_boundary_observation():
    pre = Preprocess(image_size=56)
    xyz = np.array([[1.0, 0.5, 1.5]])
    pose = rt(OPENCV_FORWARD_Y, [1., -2., 1.5])
    uv, z = s2d.project(xyz, K, pose, "w2c_opencv")
    depth = _depth_from(xyz, pose)
    r, c = int(uv[0, 1]), int(uv[0, 0])
    depth[r, c] = np.float32(z[0] - 0.1)
    feats = np.random.default_rng(5).standard_normal((1, 384, 4, 4)).astype(np.float32)
    policy = _p2_policy(reliability="joint", aggregation="weighted")
    result = build_room_targets(xyz, [(K, pose, depth)], feats, pre, "w2c_opencv", 0.1, policy=policy)
    assert result["valid"].tolist() == [False]
    assert result["n_views"].tolist() == [0]


def test_teacher_config_p2_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "NAS_ROOT", tmp_path)
    root = tmp_path / "data"
    root.mkdir()
    base = {
        "kind": "SYNTHETIC_SMOKE", "cache_root": str(root / "cache"), "split_seed": 3, "val_fraction": 0.2,
        "stanford2d3ds_root": str(root / "s2d"), "areas": ["Area_1"], "splits": ["train_pool"],
        "feature_root": str(root / "features"), "target_root": str(root / "targets"), "image_size": 56,
        "amp": False, "batch_size": 2, "camera_convention": "w2c_opencv", "depth_tolerance_m": 0.1,
        "candidate_views": "same_room", "patch_assignment": "direct", "aggregation": "mean", "device": "cpu"}
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(base))
    loaded = read_teacher_config(plain)
    assert loaded["view_selection"] == "all" and loaded["reliability"] == "none"
    assert loaded["selection_seed"] == 3 and loaded["max_views"] is None
    bad = dict(base)
    bad["reliability"] = "patch"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="aggregation=weighted"):
        read_teacher_config(path)
    bilinear = dict(base)
    bilinear.update(patch_assignment="bilinear", view_selection="random", max_views=2)
    path.write_text(json.dumps(bilinear))
    loaded = read_teacher_config(path)
    assert loaded["patch_assignment"] == "bilinear" and loaded["max_views"] == 2


def test_consistency_keeps_every_identical_view():
    pre = Preprocess(image_size=56)
    xyz = np.array([[1.0, 0.5, 1.5]])
    pose = rt(OPENCV_FORWARD_Y, [1., -2., 1.5])
    depth = _depth_from(xyz, pose)
    cameras = [(K, pose, depth)] * 3
    feats = np.zeros((3, 384, 4, 4), np.float32)
    feats[:, 0] = 1.
    result = build_room_targets(xyz, cameras, feats, pre, "w2c_opencv", 0.1,
                                policy=_p2_policy(view_selection="consistency"))
    assert result["n_views"].tolist() == [3]
    assert result["valid"].tolist() == [True]


def test_consistency_tie_break_uses_the_exact_maximum():
    from distillation.p2 import selection_mask
    point = np.array([0, 0])
    view = np.array([0, 1], np.int32)
    cosine = np.array([0.4, 0.400001])
    mask = selection_mask(point, view, cosine, _p2_policy(view_selection="consistency", consistency_min_cosine=0.5))
    assert mask.tolist() == [False, True]


def test_baseline_cache_rejects_a_random_selection_cache():
    from distillation.pipeline import cached_target_identity, requested_target_identity
    requested = requested_target_identity({
        "camera_convention": "w2c_opencv", "depth_tolerance_m": 0.1, "candidate_views": "same_room",
        "patch_assignment": "direct", "aggregation": "mean", "image_size": 518,
        "view_selection": "all", "reliability": "none", "max_views": None,
        "consistency_min_cosine": 0.5, "selection_seed": 0})
    legacy = {"teacher": {"preprocess": {"image_size": 518}}, "camera_convention": "w2c_opencv",
              "depth_tolerance_m": 0.1, "candidate_views": "same_room", "patch_assignment": "direct",
              "aggregation": "mean"}
    assert cached_target_identity(legacy, requested) == requested
    random_cache = {**legacy, "view_selection": "random", "max_views": 4, "selection_seed": 0}
    assert cached_target_identity(random_cache, requested) != requested


def test_resume_requires_an_incomplete_run(tmp_path):
    from distillation.finetune import capture_training_rng, restore_training_rng
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="existing incomplete run"):
        from distillation import finetune
        finetune._resume_or_reject(missing, resume=True, evaluating=False)
    with pytest.raises(ValueError, match="cannot be combined"):
        finetune._resume_or_reject(tmp_path, resume=True, evaluating=True)
    rng = np.random.default_rng(0)
    rng.integers(5)
    torch.manual_seed(0)
    _ = torch.rand(1)
    saved = capture_training_rng(rng)
    nxt = int(rng.integers(1000))
    torch_nxt = torch.rand(1).clone()
    other = np.random.default_rng(1)
    torch.manual_seed(1)
    restore_training_rng(other, saved)
    assert int(other.integers(1000)) == nxt
    assert torch.equal(torch.rand(1), torch_nxt)

