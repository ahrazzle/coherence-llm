import numpy as np
import pytest

from video_compression.adapters.base import HookSite, ProcessorSite
from video_compression.adapters.motif import (
    EXPECTED_CONFIG,
    MOTIF_TRANSFORMER_SOURCE_BYTES,
    MOTIF_TRANSFORMER_SOURCE_SHA256,
    MOTIF_TRANSFORMER_CONFIG_SHA256,
    Motif2BTopology,
)
from video_compression.contracts import (
    ConditioningBranch,
    GenerationSettings,
    ModuleKind,
    SpatialFrequencyBand,
    Stage,
    TemporalFrequencyBand,
    VF001_FROZEN_SETTINGS,
)
from video_compression.hooks import (
    ActivationRecorder,
    CausalInterventionBridge,
    DenoisingContext,
    SCHEDULER_SEQUENCE_HASH_SCHEMA,
    SchedulerTrajectory,
    denoising_scope,
    scheduler_sequence_sha256,
    seal_scheduler_trajectory,
    summarize_array,
)
from video_compression.interventions import (
    InterventionKind,
    InterventionPlan,
    InterventionSelector,
    InterventionUnit,
)


_TEST_SIGMAS = tuple(1.0 - index / 50.0 for index in range(51))
_TEST_TIMESTEPS = tuple(sigma * 1_000.0 for sigma in _TEST_SIGMAS[:-1])


def _generation_settings(
    *,
    timesteps_sha256: str | None = None,
    sigmas_sha256: str | None = None,
) -> GenerationSettings:
    return GenerationSettings(
        **VF001_FROZEN_SETTINGS,
        timesteps_sha256=timesteps_sha256 or scheduler_sequence_sha256(_TEST_TIMESTEPS),
        sigmas_sha256=sigmas_sha256 or scheduler_sequence_sha256(_TEST_SIGMAS),
        device_class="cpu-test",
        dependency_lock_sha256="a" * 64,
    )


_TEST_TRAJECTORY = seal_scheduler_trajectory(
    _generation_settings(), timesteps=_TEST_TIMESTEPS, sigmas=_TEST_SIGMAS
)


def _denoising_context(
    case_id: str,
    step_index: int,
    *,
    branch: ConditioningBranch = ConditioningBranch.CONDITIONAL,
    spatial_band: SpatialFrequencyBand = SpatialFrequencyBand.ALL,
    temporal_band: TemporalFrequencyBand = TemporalFrequencyBand.ALL,
) -> DenoisingContext:
    return DenoisingContext.from_trajectory(
        _TEST_TRAJECTORY,
        case_id=case_id,
        step_index=step_index,
        branch=branch,
        spatial_band=spatial_band,
        temporal_band=temporal_band,
    )


def test_motif_topology_refuses_caller_mapping_plus_public_digest():
    assert MOTIF_TRANSFORMER_SOURCE_BYTES == 41_610
    assert MOTIF_TRANSFORMER_SOURCE_SHA256 == "67658ccec6b5b057206f9e76e755ec3e727c098a5f539d11ebbcc751d17bc5b4"

    with pytest.raises(TypeError, match="caller mappings"):
        Motif2BTopology.from_config(EXPECTED_CONFIG, config_byte_sha256="0" * 64)
    extra = dict(EXPECTED_CONFIG, invented=True)
    with pytest.raises(TypeError, match="caller mappings"):
        Motif2BTopology.from_config(extra, config_byte_sha256=MOTIF_TRANSFORMER_CONFIG_SHA256)


def test_motif_guidance_branch_is_explicit():
    assert Motif2BTopology.branch_from_guidance_identifier("pred_cond") is ConditioningBranch.CONDITIONAL
    assert Motif2BTopology.branch_from_guidance_identifier("pred_uncond") is ConditioningBranch.UNCONDITIONAL
    with pytest.raises(ValueError, match="unknown"):
        Motif2BTopology.branch_from_guidance_identifier("mystery")


def test_scheduler_trajectory_seals_exact_bytes_and_factory_derives_context():
    assert SCHEDULER_SEQUENCE_HASH_SCHEMA == "video-compression/scheduler-f64le/v1"
    assert scheduler_sequence_sha256((1.0, 0.5, 0.0)) == (
        "8095e3163ad559f684f76c54b226f796ca32c2aabb5eec3711f50b0d05a709b5"
    )
    with pytest.raises(TypeError, match="seal_scheduler_trajectory"):
        SchedulerTrajectory()
    with pytest.raises(TypeError, match="from_trajectory"):
        DenoisingContext()

    timestep_source = list(_TEST_TIMESTEPS)
    sigma_source = list(_TEST_SIGMAS)
    trajectory = seal_scheduler_trajectory(
        _generation_settings(), timesteps=timestep_source, sigmas=sigma_source
    )
    timestep_source[12] = -1.0
    sigma_source[12] = 0.0
    assert trajectory.timesteps[12] == _TEST_TIMESTEPS[12]
    assert trajectory.sigmas[12] == _TEST_SIGMAS[12]

    context = DenoisingContext.from_trajectory(
        trajectory,
        case_id="sealed-case",
        step_index=12,
        branch=ConditioningBranch.CONDITIONAL,
    )
    assert context.num_steps == trajectory.generation_settings.steps == 50
    assert context.scheduler_timestep == trajectory.timesteps[12]
    assert context.progress == 12 / 50
    assert context.sigma == context.flow_time == trajectory.sigmas[12]
    assert context.log_snr == pytest.approx(
        2.0 * np.log((1.0 - trajectory.sigmas[12]) / trajectory.sigmas[12])
    )
    assert context.trajectory_sha256 == trajectory.receipt_sha256

    with pytest.raises(ValueError, match="inside the sealed"):
        DenoisingContext.from_trajectory(
            trajectory,
            case_id="bad-step",
            step_index=50,
            branch=ConditioningBranch.CONDITIONAL,
        )
    with pytest.raises(TypeError, match="ConditioningBranch"):
        DenoisingContext.from_trajectory(
            trajectory,
            case_id="bad-branch",
            step_index=12,
            branch="conditional",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="finite"):
        seal_scheduler_trajectory(
            _generation_settings(),
            timesteps=(*_TEST_TIMESTEPS[:-1], np.nan),
            sigmas=_TEST_SIGMAS,
        )
    with pytest.raises(ValueError, match="crossed GenerationSettings"):
        seal_scheduler_trajectory(
            _generation_settings(timesteps_sha256="b" * 64),
            timesteps=_TEST_TIMESTEPS,
            sigmas=_TEST_SIGMAS,
        )

    short_timesteps = _TEST_TIMESTEPS[:-1]
    with pytest.raises(ValueError, match="lengths crossed"):
        seal_scheduler_trajectory(
            _generation_settings(
                timesteps_sha256=scheduler_sequence_sha256(short_timesteps)
            ),
            timesteps=short_timesteps,
            sigmas=_TEST_SIGMAS,
        )

    corrupted = seal_scheduler_trajectory(
        _generation_settings(), timesteps=_TEST_TIMESTEPS, sigmas=_TEST_SIGMAS
    )
    corrupted_context = DenoisingContext.from_trajectory(
        corrupted,
        case_id="corrupted-after-seal",
        step_index=12,
        branch=ConditioningBranch.CONDITIONAL,
    )
    object.__setattr__(
        corrupted,
        "timesteps",
        (*corrupted.timesteps[:12], -1.0, *corrupted.timesteps[13:]),
    )
    with pytest.raises(ValueError, match="non-increasing|crossed"):
        with denoising_scope(corrupted_context):
            pass


class _Handle:
    def __init__(self, callbacks, callback):
        self.callbacks = callbacks
        self.callback = callback

    def remove(self):
        self.callbacks.remove(self.callback)


class _Module:
    def __init__(self):
        self.pre = []
        self.post = []

    def register_forward_pre_hook(self, callback):
        self.pre.append(callback)
        return _Handle(self.pre, callback)

    def register_forward_hook(self, callback):
        self.post.append(callback)
        return _Handle(self.post, callback)

    def emit(self, value):
        inputs = (value,)
        for callback in tuple(self.pre):
            replacement = callback(self, inputs)
            if replacement is not None:
                inputs = replacement
        output = inputs[0]
        for callback in tuple(self.post):
            replacement = callback(self, inputs, output)
            if replacement is not None:
                output = replacement
        return output


class _Model:
    def __init__(self, name):
        self.module = _Module()
        self.name = name

    def named_modules(self):
        return [(self.name, self.module)]


def test_pre_o_hook_is_context_bound_bounded_and_removed():
    site = HookSite(
        "block.attn.to_out.0",
        Stage.SINGLE_STREAM,
        3,
        ModuleKind.PRE_O_HEADS,
        2,
        capture="input",
        tensor_role="pre_o_head_concat",
        tuple_index=0,
    )
    model = _Model(site.name)
    recorder = ActivationRecorder(max_records=1)
    recorder.install(model, [site])
    with pytest.raises(RuntimeError, match="outside denoising_scope"):
        model.module.emit(np.ones((1, 4, 8)))
    context = _denoising_context(
        "case-1",
        10,
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.FAST,
    )
    with denoising_scope(context):
        model.module.emit(np.ones((1, 4, 8)))
    assert recorder.records[0].context.layer_index == 3
    assert recorder.records[0].context.noise.sigma == 0.8
    assert recorder.records[0].scheduler_trajectory_sha256 == _TEST_TRAJECTORY.receipt_sha256
    assert recorder.records[0].shape == (1, 4, 8)
    recorder.close()
    assert not model.module.pre


def test_hooks_restore_on_exception_and_tuple_outputs_are_explicit():
    site = HookSite(
        "block",
        Stage.DUAL_STREAM,
        0,
        ModuleKind.BLOCK,
        tensor_role="text_module_output",
        tuple_index=1,
        record_name="block::text_output",
    )
    model = _Model(site.name)
    context = _denoising_context("case-exception", 0)
    recorder = ActivationRecorder()
    with pytest.raises(RuntimeError, match="deliberate"):
        with recorder:
            recorder.install(model, [site])
            with denoising_scope(context):
                model.module.emit((np.zeros((1, 2)), np.ones((1, 2))))
            raise RuntimeError("deliberate")
    assert recorder.records[0].site_name == "block::text_output"
    assert not model.module.post

    ambiguous = HookSite("block", Stage.DUAL_STREAM, 0, ModuleKind.BLOCK)
    with ActivationRecorder() as unsafe:
        unsafe.install(model, [ambiguous])
        with denoising_scope(context), pytest.raises(ValueError, match="tuple_index"):
            model.module.emit((np.zeros((1, 2)), np.ones((1, 2))))


def test_bounded_capture_refuses_full_tensor_and_bridge_mutates_only_selected_scope():
    with pytest.raises(ValueError, match="bounded summary"):
        summarize_array(np.ones(4097))

    context = _denoising_context("case-bridge", 12)
    head_site = HookSite(
        "block.attn.to_out.0",
        Stage.SINGLE_STREAM,
        3,
        ModuleKind.PRE_O_HEADS,
        2,
        capture="input",
        tensor_role="pre_o_head_concat",
        tuple_index=0,
    )
    selector = InterventionSelector(
        progress_start=0.2,
        progress_stop=0.3,
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({3}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        module_kinds=frozenset({ModuleKind.PRE_O_HEADS}),
    )
    plan = InterventionPlan(
        head_site.site_id,
        selector,
        InterventionKind.ZERO,
        InterventionUnit.HEAD,
        7,
        head_indices=(1,),
    )
    model = _Model(head_site.name)
    bridge = CausalInterventionBridge(plan)
    original = np.ones((1, 3, 8))
    with pytest.raises(RuntimeError, match="deliberate"):
        with bridge:
            bridge.install(model, [head_site])
            with denoising_scope(context):
                changed = model.module.emit(original)
            np.testing.assert_array_equal(changed.reshape(1, 3, 2, 4)[..., 1, :], 0)
            np.testing.assert_array_equal(changed.reshape(1, 3, 2, 4)[..., 0, :], 1)
            raise RuntimeError("deliberate")
    assert not model.module.pre

    processor = ProcessorSite(
        "block.attn::post_sdpa_heads",
        "block.attn",
        Stage.SINGLE_STREAM,
        3,
        ModuleKind.PRE_O_HEADS,
        2,
        "post_sdpa_pre_flatten_heads",
    )
    processor_plan = InterventionPlan(
        processor.name,
        selector,
        InterventionKind.ZERO,
        InterventionUnit.HEAD,
        7,
        head_indices=(0,),
    )
    with denoising_scope(context):
        processor_changed = CausalInterventionBridge(processor_plan).intervene_processor_tensor(
            processor, np.ones((1, 3, 2, 4))
        )
    np.testing.assert_array_equal(processor_changed[..., 0, :], 0)
    with denoising_scope(context), pytest.raises(ValueError, match=r"\[B, T, H, D\]"):
        CausalInterventionBridge(processor_plan).intervene_processor_tensor(
            processor, np.ones((1, 3, 8))
        )
    with denoising_scope(context), pytest.raises(ValueError, match=r"\[B, T, H, D\]"):
        CausalInterventionBridge(processor_plan).intervene_processor_tensor(
            processor, np.ones((1, 3, 3, 4))
        )

    for unit, kind, module_kind, token_indices in (
        (InterventionUnit.MODULE, InterventionKind.ZERO, ModuleKind.BLOCK, ()),
        (InterventionUnit.TOKEN, InterventionKind.ZERO, ModuleKind.TOKEN, (1,)),
    ):
        named_site = HookSite("mutable", Stage.SINGLE_STREAM, 3, module_kind)
        named_selector = InterventionSelector(
            progress_start=0.2,
            progress_stop=0.3,
            stages=frozenset({Stage.SINGLE_STREAM}),
            layers=frozenset({3}),
            branches=frozenset({ConditioningBranch.CONDITIONAL}),
            module_kinds=frozenset({module_kind}),
        )
        named_plan = InterventionPlan(
            named_site.site_id,
            named_selector,
            kind,
            unit,
            9,
            token_indices=token_indices,
            token_axis=1,
        )
        named_model = _Model(named_site.name)
        named_bridge = CausalInterventionBridge(named_plan)
        with named_bridge:
            named_bridge.install(named_model, [named_site])
            with denoising_scope(context):
                named_changed = named_model.module.emit(np.ones((1, 3, 4)))
        if unit is InterventionUnit.MODULE:
            np.testing.assert_array_equal(named_changed, 0)
        else:
            np.testing.assert_array_equal(named_changed[:, 1], 0)
            np.testing.assert_array_equal(named_changed[:, (0, 2)], 1)


def test_frequency_bridge_maps_only_video_tokens_and_obeys_every_selector_axis():
    site = HookSite("joint-block", Stage.SINGLE_STREAM, 3, ModuleKind.BLOCK)
    selector = InterventionSelector(
        progress_start=0.2,
        progress_stop=0.3,
        stages=frozenset({Stage.SINGLE_STREAM}),
        layers=frozenset({3}),
        branches=frozenset({ConditioningBranch.CONDITIONAL}),
        spatial_bands=frozenset({SpatialFrequencyBand.LOW}),
        temporal_bands=frozenset({TemporalFrequencyBand.SLOW}),
        module_kinds=frozenset({ModuleKind.BLOCK}),
    )
    plan = InterventionPlan(
        site.site_id,
        selector,
        InterventionKind.ZERO,
        InterventionUnit.FREQUENCY,
        23,
        video_token_start=2,
        frequency_grid_shape=(8, 1, 1),
        frequency_spatial_band=SpatialFrequencyBand.LOW,
        frequency_temporal_band=TemporalFrequencyBand.SLOW,
    )
    time = np.arange(8, dtype=np.float64)
    video = np.sin(2.0 * np.pi * time / 8.0)[:, None]
    original = np.concatenate(
        (np.full((2, 1), -7.0), video, np.full((1, 1), 13.0)), axis=0
    )[None]
    matching = _denoising_context(
        "frequency-case",
        12,
        spatial_band=SpatialFrequencyBand.LOW,
        temporal_band=TemporalFrequencyBand.SLOW,
    )
    model = _Model(site.name)
    bridge = CausalInterventionBridge(plan)
    with pytest.raises(RuntimeError, match="restore-frequency-hook"):
        with bridge:
            bridge.install(model, [site])
            with denoising_scope(matching):
                changed = model.module.emit(original)
            np.testing.assert_array_equal(changed[:, :2], original[:, :2])
            np.testing.assert_allclose(changed[:, 2:10], 0.0, atol=1e-12)
            np.testing.assert_array_equal(changed[:, 10:], original[:, 10:])

            for mismatch in (
                _denoising_context(
                    "frequency-case",
                    12,
                    branch=ConditioningBranch.UNCONDITIONAL,
                    spatial_band=SpatialFrequencyBand.LOW,
                    temporal_band=TemporalFrequencyBand.SLOW,
                ),
                _denoising_context(
                    "frequency-case",
                    12,
                    spatial_band=SpatialFrequencyBand.HIGH,
                    temporal_band=TemporalFrequencyBand.SLOW,
                ),
                _denoising_context(
                    "frequency-case",
                    12,
                    spatial_band=SpatialFrequencyBand.LOW,
                    temporal_band=TemporalFrequencyBand.FAST,
                ),
                _denoising_context(
                    "frequency-case",
                    0,
                    spatial_band=SpatialFrequencyBand.LOW,
                    temporal_band=TemporalFrequencyBand.SLOW,
                ),
            ):
                with denoising_scope(mismatch):
                    np.testing.assert_array_equal(model.module.emit(original), original)
            raise RuntimeError("restore-frequency-hook")
    assert not model.module.post

    too_short = original[:, :-2]
    with CausalInterventionBridge(plan) as hostile:
        hostile.install(model, [site])
        with denoising_scope(matching), pytest.raises(ValueError, match="boundary"):
            model.module.emit(too_short)
    assert not model.module.post
