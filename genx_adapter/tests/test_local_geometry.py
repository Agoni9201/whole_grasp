from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from genx_adapter.energy_guidance import MultiViewEvidenceField, ONLINE_GUIDANCE, OnlineGraspEnergy
from genx_adapter.infer import adapter_residual, sample
from genx_adapter.local_geometry import LocalGeometry, gripper_anchors, nearest_target_distance
from genx_adapter.model import AdapterConfig, ConditionalResMLP, load_adapter
from genx_adapter.train_stage2 import anchor_losses, guide_batch, guide_errors, local_anchor_batch, stage2_optimizer


def inputs():
    rng = torch.Generator().manual_seed(7)
    x, base = torch.randn(2, 4, 6, generator=rng)
    t = torch.arange(4)
    cond = torch.randn(4, 17, generator=rng)
    features = torch.randn(4, 32, 11, generator=rng)
    return (x, base, t, cond), features


def global_adapter():
    model = ConditionalResMLP(AdapterConfig(hidden_dim=32, condition_dim=16, scene_dim=17))
    # Stage 1 has a learned output projection, so parity must survive a nonzero head.
    torch.nn.init.normal_(model.output_proj.weight)
    return model.eval()


def test_b1_shared_weights_and_immediate_local_gradient():
    model = global_adapter()
    b1 = model.with_local_geometry()
    shared, features = inputs()
    assert all(torch.equal(value, b1.state_dict()[key]) for key, value in model.state_dict().items())
    residual, ratios = b1(*shared, features, report_local_state=True)
    local = b1.local_geo_proj(b1.local_geo_encoder(features))
    state = b1.state_proj(torch.cat(shared[:2], dim=-1))
    torch.testing.assert_close(ratios, local.norm(dim=-1) / state.norm(dim=-1))
    assert (ratios > 0.).all()
    residual.square().mean().backward()
    assert b1.local_geo_proj.weight.grad.abs().sum() > 0
    assert b1.local_geo_encoder.anchor_mlp[0].weight.grad.abs().sum() > 0
    upstream = torch.nn.Linear(6, 6)
    cfg = SimpleNamespace(lr=5e-5, local_lr=7.5e-4, weight_decay=1e-4)
    global_group, local_group = stage2_optimizer(b1, upstream, cfg).param_groups
    assert (global_group["lr"], local_group["lr"]) == (cfg.lr, cfg.local_lr)
    assert {id(param) for param in local_group["params"]} == {
        id(param) for layer in (b1.local_geo_proj, b1.local_geo_encoder) for param in layer.parameters()
    }


@pytest.mark.parametrize(("query_s1", "pool"), [(False, "part_pool"), (True, "flatten")])
def test_b1_forward_save_load(tmp_path, query_s1, pool):
    stage1 = global_adapter()
    model = stage1.with_local_geometry(local_geo_query_s1=query_s1, local_geo_pool=pool)
    with torch.no_grad():
        model.local_geo_proj.weight.normal_(std=.01)
    shared, features = inputs()
    path = tmp_path / "b1.pt"
    model.save(path, {"genx": {"identity": "test"}})
    loaded, metadata = load_adapter(path, expected_genx={"identity": "test"})
    assert loaded.config == model.config
    assert loaded.config.local_geo_dim == 128
    assert loaded.config.local_geo_normalized
    assert loaded.config.local_geo_query_s1 is query_s1
    assert loaded.config.local_geo_pool == pool
    assert isinstance(loaded.local_geo_encoder.embedding_norm, torch.nn.LayerNorm)
    assert metadata == {"genx": {"identity": "test"}}
    assert all(torch.equal(value, loaded.state_dict()[key]) for key, value in model.state_dict().items())
    assert torch.equal(loaded(*shared, features), model(*shared, features))
    assert torch.equal(loaded(*shared, global_only=True), stage1(*shared))


def test_flatten_encoder_backpropagates_through_ordered_anchors():
    stage1 = global_adapter()
    flatten = stage1.with_local_geometry(local_geo_pool="flatten").local_geo_encoder
    part_pool = stage1.with_local_geometry().local_geo_encoder
    _, anchors = inputs()
    anchors.requires_grad_()
    permutation = [1, 0, *range(2, 32)]
    embedding = flatten(anchors)
    assert embedding.shape == (4, 128)
    assert flatten.flatten_proj.in_features == 32 * 32
    assert not torch.allclose(embedding, flatten(anchors[:, permutation]))
    torch.testing.assert_close(part_pool(anchors), part_pool(anchors[:, permutation]))
    embedding[:, 0].sum().backward()
    assert torch.isfinite(anchors.grad).all()
    assert (anchors.grad.norm(dim=-1) > 0).all()
    assert flatten.anchor_mlp[0].weight.grad.norm() > 0
    assert flatten.flatten_proj.weight.grad.norm() > 0


def test_legacy_checkpoints_and_global_save(tmp_path):
    model = global_adapter()
    shared, _ = inputs()
    architecture = asdict(model.config)
    for key in ("local_geo_dim", "local_geo_normalized", "local_geo_query_s1", "local_geo_pool"):
        del architecture[key]
    for metadata in ({}, {"stage1_sha256": "legacy"}):
        path = tmp_path / "legacy.pt"
        torch.save({"format": "genx-film-resmlp-v1", "architecture": architecture,
                    "metadata": metadata, "state_dict": model.state_dict()}, path)
        loaded, loaded_meta = load_adapter(path)
        assert loaded_meta == metadata
        assert loaded.config.local_geo_dim == 0
        assert torch.equal(loaded(*shared), model(*shared))
        loaded.save(path, loaded_meta)
        assert torch.load(path, weights_only=True)["architecture"] == architecture


def test_legacy_b1_keeps_raw_features_and_exact_prediction(tmp_path):
    legacy = ConditionalResMLP(AdapterConfig(hidden_dim=32, condition_dim=16, scene_dim=17, local_geo_dim=128))
    with torch.no_grad():
        legacy.local_geo_proj.weight.normal_()
        legacy.output_proj.weight.normal_()
    architecture = asdict(legacy.config)
    for key in ("local_geo_normalized", "local_geo_query_s1", "local_geo_pool"):
        del architecture[key]
    path = tmp_path / "legacy_b1.pt"
    torch.save({"format": "genx-film-resmlp-v1", "architecture": architecture,
                "metadata": {}, "state_dict": legacy.state_dict()}, path)
    loaded, _ = load_adapter(path)
    shared, raw = inputs()

    def query_step(_genx, noisy, base, timestep, *, normalized):
        assert not normalized
        return raw

    assert torch.equal(adapter_residual(None, loaded, *shared, SimpleNamespace(query_step=query_step), strength=.5),
                       legacy(*shared, raw))


@pytest.mark.parametrize("query_s1", [False, True])
def test_inference_queries_with_sampler_strength(monkeypatch, query_s1):
    from genx_adapter import eval_stage2

    stage1 = global_adapter()
    adapter = stage1.with_local_geometry(local_geo_query_s1=query_s1, local_geo_pool="flatten")
    (x, base, _, cond), features = inputs()
    timestep = torch.tensor(0)
    geometry = torch.tensor([.1, .2])
    observation = cond[:, :-2]
    cond = torch.cat((observation, geometry.expand(len(x), -1)), dim=-1)
    strength = .75
    with torch.no_grad():
        eps_s1 = base + strength * stage1(x, base, timestep, cond)
        residual = adapter(x, base, timestep, cond, features)
    assert not torch.allclose(eps_s1, base)
    queries = []

    def query_step(_genx, noisy, eps, t, *, normalized):
        assert noisy is x and t is timestep and normalized
        torch.testing.assert_close(eps, eps_s1 if query_s1 else base)
        queries.append(eps)
        return features

    class Head(torch.nn.Module):
        def forward(self, observation, timestep, noisy):
            return base

    head = Head()
    genx = SimpleNamespace(device=torch.device("cpu"), volume=None, identity={"inference_steps": 1},
                           generator=SimpleNamespace(diffusion_head=head, num_grasps_per_object=len(x)))

    def infer(_):
        applied = head(observation, timestep, x)
        torch.testing.assert_close(applied, base + strength * residual)
        return {"grasps_pred": torch.eye(4).expand(1, len(x), 4, 4),
                "grasp_confidence": torch.full((1, len(x), 1), .5)}, None, None

    genx.model = SimpleNamespace(infer=infer)
    scene = SimpleNamespace(points=torch.zeros(1, 3), geometry=geometry,
                            meta={"T_base_genx_centered_camera": torch.eye(4).tolist()})
    local = SimpleNamespace(query_step=query_step)
    with torch.no_grad():
        torch.testing.assert_close(adapter_residual(genx, adapter, x, base, timestep, cond, local,
                                                   strength=strength), residual)
    sample(genx, scene, adapter, strength, 42, len(x), 1, local_geometry=local)

    def sample_one_pass(genx, scene, adapter, strength, seed, count, passes, *, local_geometry):
        assert strength == 0.
        return sample(genx, scene, adapter, strength, seed, len(x), 1, local_geometry=local_geometry)

    monkeypatch.setattr(eval_stage2, "sample", sample_one_pass)
    eval_stage2.sample_mode(genx, scene, adapter, strength, 42, object(), None, local_geometry=local)
    assert len(queries) == 3


def test_tcp_features_under_rigid_scene_motion():
    # Build a linear SDF with a known gradient and nonconstant evidence.
    z, y, x = torch.meshgrid(*(torch.linspace(0, 1, 5) for _ in range(3)), indexing="ij")
    gradient = torch.tensor([1., 2., -1.])
    sdf = x + 2 * y - z
    volume = torch.stack((sdf, *(g.expand_as(sdf) for g in gradient), 1 - y, .5 * z))
    origin = torch.zeros(3)
    to_voxel = 4 * torch.eye(3)
    last = torch.full((3,), 4.)
    states = torch.zeros_like(sdf, dtype=torch.uint8)
    field = MultiViewEvidenceField(sdf, states, origin, to_voxel, last, volume)

    tcp = torch.eye(4)
    tcp[:3, :3] = torch.tensor([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    tcp[:3, 3] = torch.tensor([.002, 0., .133])
    pose = torch.eye(4).repeat(2, 1, 1)
    pose[:, :3, 3] = torch.tensor([[.3, .4, .5], [.5, .6, .7]])
    obj = torch.tensor([[.3, .34, .63], [.42, .4, .6]])
    plane = torch.tensor([0., 0., 1., -.41])
    scene = LocalGeometry.from_scene(None, obj, None, torch.eye(4), plane, tcp, .05, "cpu", field=field)

    # Change the base frame, including the table normal and the evidence grid.
    rigid = torch.eye(4)
    rigid[:3, :3] = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    rigid[:3, 3] = torch.tensor([.2, -.1, .4])
    r, shift = rigid[:3, :3], rigid[:3, 3]
    transformed_volume = volume.clone()
    transformed_volume[1:4] = (r @ gradient)[:, None, None, None]
    transformed_field = MultiViewEvidenceField(sdf, states, shift, r @ to_voxel, last, transformed_volume)
    normal = r @ plane[:3]
    transformed_plane = torch.cat((normal, (plane[3] - normal @ shift).view(1)))
    transformed_scene = LocalGeometry.from_scene(None, obj @ r.T + shift, None, rigid, transformed_plane,
                                                 tcp, .05, "cpu", field=transformed_field)

    features = scene.query_poses(pose.requires_grad_())
    assert features.shape == (2, 32, 11)
    assert not features.requires_grad
    torch.testing.assert_close(features[..., 4:7], (gradient @ tcp[:3, :3]).expand(2, 32, 3))
    torch.testing.assert_close(features, transformed_scene.query_poses(rigid @ pose), atol=1e-6, rtol=0)
    normalized = scene.query_poses(pose, normalized=True)
    torch.testing.assert_close(normalized[..., :3], features[..., :3] / .10)
    torch.testing.assert_close(normalized[..., 3], (features[..., 3] / .05).clamp(-3., 3.))
    torch.testing.assert_close(normalized[..., 4:9], features[..., 4:9])
    torch.testing.assert_close(normalized[..., 9], (features[..., 9] / .10).clamp(-2., 3.))
    torch.testing.assert_close(normalized[..., 10], (features[..., 10] / .05).clamp(0., 4.))
    anchors = gripper_anchors(tcp, .05)
    assert (anchors[:12, 0] < 0).all() and (anchors[12:24, 0] > 0).all()
    torch.testing.assert_close(anchors[8:12, 2], anchors[2:4, 2].repeat(2) - torch.tensor([.025, .05]).repeat_interleave(2))
    assert len(anchors.unique(dim=0)) == 32


def test_target_distance_matches_reference_on_deterministic_subset():
    rng = torch.Generator().manual_seed(10)
    obj = torch.randn(1500, 3, generator=rng) * .04 + 2.
    scene = LocalGeometry.from_scene(None, obj, None, torch.eye(4), [0., 0., 1., 0.], torch.eye(4),
                                     .05, "cpu", field=object())
    sampled = obj[torch.linspace(0, len(obj) - 1, 256, dtype=torch.float64).long()]
    torch.testing.assert_close(scene.target_center + scene.target_offsets, sampled)
    points = torch.randn(96, 3, generator=rng) * .10 + 2.
    expected = torch.cdist(points, sampled, compute_mode="donot_use_mm_for_euclid_dist").amin(-1)
    torch.testing.assert_close(nearest_target_distance(points, scene.target_center, scene.target_offsets),
                               expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("query_s1", [False, True])
def test_distillation_queries_at_teacher_estimate_when_enabled(monkeypatch, query_s1):
    from genx_adapter import train_stage2

    x0 = torch.full((2, 6), .25)
    x = torch.ones_like(x0)
    base = torch.full_like(x0, .1)
    t = torch.tensor([5, 16])
    cond = torch.zeros(2, 1)
    alpha = torch.full_like(x0, .5)
    residual = torch.full_like(x0, .4)
    eps_s1 = base + .5 * residual
    improved = x0 + .05

    def clean_estimate(_genx, noisy, eps, timestep):
        assert noisy is x and timestep is t
        torch.testing.assert_close(eps, eps_s1)
        return x0, alpha

    def penetration(poses, margin):
        assert poses is x0 or torch.equal(poses, x0)
        return poses.new_tensor([0., 1.]) if margin == 0. else poses.new_tensor([2., 3.])

    def energy(poses, query):
        return query(poses, .008)

    def descend(estimate, energy_fn, _genx, step, tcp):
        assert estimate is x0
        assert (step.eta_pos, step.eta_rot, step.clip_pos, step.clip_rot, step.pivot_mode) == (
            3., 4.5, .15, .15, "tcp")
        torch.testing.assert_close(energy_fn(estimate, None), torch.tensor([2., 3.]))
        return improved, None, None

    def query(_genx, noisy, eps, timestep, *, normalized):
        assert noisy is x and timestep is t and normalized
        torch.testing.assert_close(eps, eps_s1 if query_s1 else base)
        assert not torch.is_grad_enabled()
        return torch.zeros(2, 32, 11)

    def training_batch(poses, observation, condition, timestep, noise):
        assert timestep.min() >= 5 and timestep.max() <= 16
        return x, base, t, cond, None

    monkeypatch.setattr(train_stage2, "clean_estimate", clean_estimate)
    monkeypatch.setattr(train_stage2, "guidance_descent", descend)
    scene = SimpleNamespace(observation=cond[:1], condition=cond[:1], energy=energy,
                            geometry=SimpleNamespace(field=SimpleNamespace(penetration=penetration),
                                                     query_step=query))
    scene.energy.tcp_local = torch.tensor([0., 0., .133])
    frozen = lambda *args: residual
    batch = guide_batch(SimpleNamespace(training_batch=training_batch), frozen, scene, x,
                        torch.Generator().manual_seed(42), strength=.5, local=True, local_geo_query_s1=query_s1)
    torch.testing.assert_close(batch.eps_teacher, x / alpha.sqrt() - improved)
    assert batch.features.shape == (2, 32, 11)
    assert batch.colliding.tolist() == [False, True]
    cfg = SimpleNamespace(residual_strength=.5, position_weight=1., rotation_weight=1., corr_weight=.5)

    class FixedAdapter:
        config = SimpleNamespace(local_geo_dim=0)

        def __call__(self, *args, **kwargs):
            return (batch.eps_teacher - base) / .5

    torch.testing.assert_close(guide_errors(FixedAdapter(), batch, cfg), torch.zeros(2))
    anchor = ((*batch.inputs, (batch.eps_teacher - base) / .5 - 1.), torch.ones(2))
    torch.testing.assert_close(torch.stack(anchor_losses(FixedAdapter(), (anchor, anchor), cfg)),
                               torch.tensor([.5, .5, .75]))
    assert ONLINE_GUIDANCE.w_obs == 12. and ONLINE_GUIDANCE.obstacle_mode == "sdf"


@pytest.mark.parametrize("query_s1", [False, True])
def test_local_anchor_batch_queries_grouped_poses_at_stage1_estimate(query_s1):
    shared, features = inputs()
    x, base, t, _ = shared
    strength = .5
    residual = x * .5
    eps_query = base + strength * residual if query_s1 else base
    indices = torch.tensor([0, 1, 2, 1])
    batch = (*shared, torch.zeros_like(x)), torch.ones(len(x))
    genx = object()
    calls = []

    def frozen(*args):
        assert all(actual is expected for actual, expected in zip(args, shared, strict=True))
        assert not torch.is_grad_enabled()
        calls.append("stage1")
        return residual

    def geometry(rows):
        def query_step(upstream, noisy, eps, timestep, *, normalized):
            assert upstream is genx and normalized
            torch.testing.assert_close(noisy, x[rows])
            torch.testing.assert_close(eps, eps_query[rows])
            torch.testing.assert_close(timestep, t[rows])
            return features[rows]

        return SimpleNamespace(query_step=query_step)

    left = geometry([0, 2])
    right = geometry([1, 3])
    actual_inputs, weights, actual_features = local_anchor_batch(
        genx, frozen, batch, indices, [left, right, left], strength=strength, local_geo_query_s1=query_s1)
    assert actual_inputs is batch[0] and weights is batch[1]
    assert torch.equal(actual_features, features)
    assert calls == (["stage1"] if query_s1 else [])


@pytest.mark.parametrize(("config_name", "query_s1", "pool", "run_name", "weight_decay"), [
    ("stage2_1207_reg_j15.yaml", True, "flatten", "stage1_1207_reg", .01),
    ("stage2_1207_v2.yaml", False, "part_pool", "stage1_1207_run01", 1e-4),
])
def test_stage2_cli_config_and_locked_teacher(monkeypatch, tmp_path, config_name, query_s1, pool,
                                              run_name, weight_decay):
    from genx_adapter import train_stage2

    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    config = root / "genx_adapter/configs" / config_name

    def run(cfg, output, device, *, b1_output):
        assert cfg.init_weights == str(root / "genx_adapter/outputs" / run_name / "best.pt")
        assert cfg.weight_decay == weight_decay
        assert cfg.local_geo_query_s1 is query_s1
        assert cfg.local_geo_pool == pool
        assert cfg.residual_strength == .5
        assert (cfg.guide_s_min, cfg.guide_s_max) == (5, 16)
        assert (output, b1_output, device) == (tmp_path / "b0", tmp_path / "b1", torch.device("cpu"))

    monkeypatch.setattr(train_stage2, "run", run)
    monkeypatch.setattr(sys, "argv", ["train_stage2", "--config", str(config), "--device", "cpu",
                                     "--output", str(tmp_path / "b0"), "--b1-output", str(tmp_path / "b1")])
    train_stage2.main()
    assert train_stage2.TEACHER is ONLINE_GUIDANCE
    recorded_teacher = asdict(train_stage2.TEACHER)
    j15 = dict(obs_margin_m=.008, w_table=12., table_margin_m=.015, support_mode="jaws")
    assert {key: recorded_teacher[key] for key in j15} == j15


def test_shared_teacher_energy_matches_worker_formula():
    from genx_adapter.energy_guidance import mean_squared_penetration

    rng = torch.Generator().manual_seed(2)
    verts = torch.randn(8, 3, generator=rng) / 20
    target = torch.randn(12, 3, generator=rng) / 20
    jaws = torch.tensor([[-.025, 0., .133], [.025, 0., .133]])
    plane = torch.tensor([0., 0., 1., -.025])
    world = torch.eye(4)
    world[2, 3] = .04
    with torch.enable_grad():
        pose = torch.eye(4).repeat(2, 1, 1).requires_grad_()
        teacher = OnlineGraspEnergy(world, verts, target, jaws, plane[:3], plane[3],
                                    jaws.mean(0), .085, .005)

        def obstacle(sweep, margin):
            return mean_squared_penetration(margin - sweep[..., 0])

        shared = teacher(pose, obstacle)
        poses = world @ pose
        rotation, translation = poses[:, :3, :3], poses[:, None, :3, 3]
        cad = verts @ rotation.transpose(1, 2) + translation
        sweep = torch.cat([cad - h * rotation[:, None, :, 2] for h in (0., .5 * .085, .085)], dim=1)
        table = mean_squared_penetration(.015 - sweep @ plane[:3] - plane[3])
        fingers = jaws @ rotation.transpose(1, 2) + translation
        support = torch.cdist(fingers, target, compute_mode="donot_use_mm_for_euclid_dist").amin(2).square().mean(1)
        expected = 12. * table + 12. * obstacle(sweep, .008) + support
        assert torch.equal(shared, expected)
        assert torch.equal(torch.autograd.grad(shared.sum(), pose)[0], torch.autograd.grad(expected.sum(), pose)[0])
