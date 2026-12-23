"""Dataset-independent readout heads over the persistent world ledger."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
import torch.nn.functional as F

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import (
    TASK_HEAD_INTERFACE_VERSION,
    ForecastQuery,
    TaskHeadConfig,
    WorldTaskHeadOutput,
)
from geoproof.world_ledger.types import WorldLedgerBatchState


class WorldStateTaskHeads(nn.Module):
    """Lightweight detection, semantic, tracking, and forecast readouts.

    The module consumes only frozen-interface world state.  It has no target or
    dataset argument, which keeps canonical labels strictly on the loss side.
    """

    _time_basis_embedding_dim = 16

    def __init__(self, config: TaskHeadConfig = TaskHeadConfig()) -> None:
        super().__init__()
        self.config = config
        self.world_trunk = nn.Sequential(
            nn.LayerNorm(config.world_embedding_dim),
            nn.Linear(config.world_embedding_dim, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
        )
        self.objectness = nn.Linear(config.hidden_dim, 1)
        self.center_residual = nn.Linear(config.hidden_dim, 3)
        self.dimensions = nn.Linear(config.hidden_dim, 3)
        self.orientation = nn.Linear(config.hidden_dim, 4)
        self.semantic_projection = nn.Sequential(
            nn.LayerNorm(config.hidden_dim + config.world_semantic_dim),
            nn.Linear(
                config.hidden_dim + config.world_semantic_dim,
                config.world_semantic_dim,
            ),
            nn.GELU(),
            nn.LayerNorm(config.world_semantic_dim),
        )
        self.semantic_classifier = nn.Linear(
            config.world_semantic_dim, config.canonical_class_count
        )
        self.tracking_projection = nn.Linear(
            config.hidden_dim, config.tracking_embedding_dim
        )
        self.persistence = nn.Linear(config.hidden_dim, 1)
        self.lifecycle = nn.Linear(config.hidden_dim, 5)
        self.time_basis_embedding = nn.Embedding(3, self._time_basis_embedding_dim)
        self.horizon_projection = nn.Sequential(
            nn.Linear(3 + self._time_basis_embedding_dim, config.horizon_embedding_dim),
            nn.GELU(),
            nn.LayerNorm(config.horizon_embedding_dim),
        )
        self.forecast_decoder = nn.Sequential(
            nn.Linear(config.hidden_dim + config.horizon_embedding_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.trajectory_mode_count * 5),
        )
        self.trajectory_mode = nn.Linear(
            config.hidden_dim, config.trajectory_mode_count
        )

    @staticmethod
    def _count(module: nn.Module) -> dict[str, int]:
        return {
            "parameters": sum(parameter.numel() for parameter in module.parameters()),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in module.parameters()
                if parameter.requires_grad
            ),
        }

    def parameter_accounting(self) -> Mapping[str, Mapping[str, int]]:
        detection = (
            self.objectness,
            self.center_residual,
            self.dimensions,
            self.orientation,
        )
        semantic = (self.semantic_projection, self.semantic_classifier)
        tracking = (self.tracking_projection, self.persistence, self.lifecycle)
        forecasting = (
            self.time_basis_embedding,
            self.horizon_projection,
            self.forecast_decoder,
            self.trajectory_mode,
        )

        def summed(modules: tuple[nn.Module, ...]) -> dict[str, int]:
            return {
                key: sum(self._count(module)[key] for module in modules)
                for key in ("parameters", "trainable_parameters")
            }

        return {
            "shared_world_trunk": self._count(self.world_trunk),
            "detection_readout": summed(detection),
            "semantic_readout": summed(semantic),
            "tracking_readout": summed(tracking),
            "forecasting_readout": summed(forecasting),
            "total": self._count(self),
        }

    @staticmethod
    def _concatenate_sample_outputs(
        outputs: tuple[WorldTaskHeadOutput, ...],
    ) -> WorldTaskHeadOutput:
        """Restore canonical packed order after sample-independent readout calls."""

        if not outputs or any(
            output.interface_version != TASK_HEAD_INTERFACE_VERSION
            or len(output.sequence_uids) != 1
            for output in outputs
        ):
            raise ContractValidationError(
                "Independent task-head sample outputs are malformed"
            )

        slots = max(output.hypothesis_valid.shape[1] for output in outputs)
        hypotheses = outputs[0].hypothesis_valid.shape[2]

        def concatenate(field_name: str) -> torch.Tensor:
            values = []
            for output in outputs:
                tensor = getattr(output, field_name)
                missing = slots - tensor.shape[1]
                if missing:
                    padding = tensor.new_zeros((1, missing, *tensor.shape[2:]))
                    tensor = torch.cat((tensor, padding), dim=1)
                values.append(tensor)
            return torch.cat(values, dim=0)

        return WorldTaskHeadOutput(
            interface_version=TASK_HEAD_INTERFACE_VERSION,
            sequence_uids=tuple(
                value for output in outputs for value in output.sequence_uids
            ),
            ledger_frame_ids=tuple(
                value for output in outputs for value in output.ledger_frame_ids
            ),
            slot_generation=concatenate("slot_generation"),
            slot_uid_table=tuple(
                row + (None,) * (slots - len(row))
                for output in outputs for row in output.slot_uid_table
            ),
            hypothesis_uid_table=tuple(
                row + ((None,) * hypotheses,) * (slots - len(row))
                for output in outputs for row in output.hypothesis_uid_table
            ),
            hypothesis_valid=concatenate("hypothesis_valid"),
            lifecycle=concatenate("lifecycle"),
            objectness_logits=concatenate("objectness_logits"),
            center_xyz=concatenate("center_xyz"),
            dimensions_lwh=concatenate("dimensions_lwh"),
            orientation_quaternion_xyzw=concatenate(
                "orientation_quaternion_xyzw"
            ),
            semantic_logits=concatenate("semantic_logits"),
            semantic_embedding=concatenate("semantic_embedding"),
            tracking_embedding=concatenate("tracking_embedding"),
            persistence_logit=concatenate("persistence_logit"),
            lifecycle_logits=concatenate("lifecycle_logits"),
            trajectory_mode_logits=concatenate("trajectory_mode_logits"),
            trajectory_mean_xy=concatenate("trajectory_mean_xy"),
            trajectory_cholesky_xy=concatenate("trajectory_cholesky_xy"),
            forecast_query=ForecastQuery(
                horizon_values=torch.cat(
                    tuple(
                        output.forecast_query.horizon_values for output in outputs
                    ),
                    dim=0,
                ),
                horizon_valid=torch.cat(
                    tuple(
                        output.forecast_query.horizon_valid for output in outputs
                    ),
                    dim=0,
                ),
                time_basis=torch.cat(
                    tuple(output.forecast_query.time_basis for output in outputs),
                    dim=0,
                ),
            ),
        )

    def forward(
        self, world: WorldLedgerBatchState, forecast_query: ForecastQuery
    ) -> WorldTaskHeadOutput:
        states = world.states
        if not states:
            raise ContractValidationError("Task heads require at least one world state")
        batch_size = len(states)
        if len({state.sequence_uid for state in states}) != batch_size:
            raise ContractValidationError(
                "Task heads require at most one current world state per sequence"
            )
        forecast_query.validate(batch_size)
        shapes = {(state.embeddings.shape[1], state.semantic.shape[1]) for state in states}
        if len(shapes) != 1:
            raise ContractValidationError("World states disagree on hypothesis capacity")
        if any(
            state.embeddings.shape[-1] != self.config.world_embedding_dim
            or state.semantic.shape[-1] != self.config.world_semantic_dim
            for state in states
        ):
            raise ContractValidationError("World state and task-head dimensions disagree")

        # W1-B2 and W2-B1 equivalence requires each canonical sample to reach
        # identical BF16 kernels.  Batched GEMM implementations may select a
        # different numerical path for B=2 than for two B=1 calls even though
        # the readouts are mathematically sample-independent.  Execute the
        # public single-sample path and concatenate without detaching so both
        # forward values and gradients retain exact canonical sample order.
        if batch_size > 1:
            sample_outputs = tuple(
                self(
                    WorldLedgerBatchState(world.interface_version, (state,)),
                    ForecastQuery(
                        horizon_values=forecast_query.horizon_values[
                            sample_index : sample_index + 1
                        ],
                        horizon_valid=forecast_query.horizon_valid[
                            sample_index : sample_index + 1
                        ],
                        time_basis=forecast_query.time_basis[
                            sample_index : sample_index + 1
                        ],
                    ),
                )
                for sample_index, state in enumerate(states)
            )
            return self._concatenate_sample_outputs(sample_outputs)

        embeddings = torch.stack([state.embeddings for state in states])
        semantics = torch.stack([state.semantic for state in states])
        valid = torch.stack([state.hypothesis_valid for state in states])
        lifecycle = torch.stack([state.lifecycle for state in states])
        geometry = torch.stack([state.geometry.parameters for state in states])
        geometry_valid = torch.stack([state.geometry.parameter_valid for state in states])
        hidden = self.world_trunk(embeddings)
        valid_scalar = valid.unsqueeze(-1)

        objectness = self.objectness(hidden).squeeze(-1)
        base_center_valid = geometry_valid[..., :3]
        base_center = torch.where(
            base_center_valid,
            geometry[..., :3].to(dtype=hidden.dtype),
            torch.zeros_like(geometry[..., :3], dtype=hidden.dtype),
        )
        center = base_center + self.center_residual(hidden)
        dimensions = F.softplus(self.dimensions(hidden)) + self.config.minimum_dimension_m
        orientation_raw = self.orientation(hidden)
        # Unit-quaternion construction is a numerical invariant, not ordinary
        # BF16 feature compute.  Normalize in FP32 so the public task-head
        # boundary remains valid under XPU autocast.
        with torch.autocast(device_type=orientation_raw.device.type, enabled=False):
            orientation_fp32 = orientation_raw.to(dtype=torch.float32)
            identity = torch.zeros_like(orientation_fp32)
            identity[..., 3] = 1.0
            orientation = F.normalize(
                orientation_fp32 + identity, dim=-1, eps=1.0e-8
            )
        semantic_embedding = self.semantic_projection(
            torch.cat((hidden, semantics.to(dtype=hidden.dtype)), dim=-1)
        )
        semantic_logits = self.semantic_classifier(semantic_embedding)
        tracking_raw = self.tracking_projection(hidden)
        # Tracking cosine geometry is part of the declared FP32-sensitive
        # objective contract.  Casting after BF16 normalization cannot recover
        # unit-norm precision, so normalize the projected vector in FP32.
        with torch.autocast(device_type=tracking_raw.device.type, enabled=False):
            tracking = F.normalize(
                tracking_raw.to(dtype=torch.float32), dim=-1, eps=1.0e-8
            )
        persistence = self.persistence(hidden).squeeze(-1)
        lifecycle_logits = self.lifecycle(hidden)

        # Exact native forecast horizons are supervision identities.  Preserve
        # their original dtype and values in the public output; a separate FP32
        # copy conditions the neural decoder without allowing BF16 rounding.
        # In particular, common float64 identities such as 0.1 or 0.2 must not
        # be silently changed before the target-side exact-horizon join.
        horizon_identity = forecast_query.horizon_values.to(device=hidden.device)
        horizon_fp32 = horizon_identity.to(dtype=torch.float32)
        horizon_valid = forecast_query.horizon_valid.to(device=hidden.device)
        basis = forecast_query.time_basis.to(device=hidden.device, dtype=torch.long)
        horizon_count = horizon_identity.shape[1]
        if horizon_count == 0:
            # An empty forecast query is a valid request for non-forecast task
            # readouts.  Some CPU backends (including Aurora oneDNN) cannot
            # construct LayerNorm/Linear primitives for zero-length token
            # axes, so do not send an empty tensor through either forecast
            # network.  Preserve the public shape, feature dtype/device, and
            # the FP32 covariance boundary explicitly.
            forecast_shape = (
                hidden.shape[0],
                hidden.shape[1],
                hidden.shape[2],
                self.config.trajectory_mode_count,
                0,
            )
            mean_xy = hidden.new_zeros((*forecast_shape, 2))
            cholesky = torch.zeros(
                (*forecast_shape, 3),
                device=hidden.device,
                dtype=torch.float32,
            )
        else:
            safe_horizon = torch.where(
                horizon_valid, horizon_fp32, torch.zeros_like(horizon_fp32)
            )
            horizon_scalar = torch.stack(
                (
                    safe_horizon,
                    torch.log1p(safe_horizon.clamp_min(0.0)),
                    torch.reciprocal(1.0 + safe_horizon.clamp_min(0.0)),
                ),
                dim=-1,
            )
            basis_embedding = self.time_basis_embedding(basis.clamp(min=0, max=2))
            horizon_features = self.horizon_projection(
                torch.cat((horizon_scalar, basis_embedding), dim=-1)
            )
            expanded_world = hidden.unsqueeze(-2).expand(
                *hidden.shape[:-1], horizon_count, hidden.shape[-1]
            )
            expanded_horizon = horizon_features[:, None, None, :, :].expand(
                hidden.shape[0],
                hidden.shape[1],
                hidden.shape[2],
                horizon_count,
                horizon_features.shape[-1],
            )
            decoded = self.forecast_decoder(
                torch.cat((expanded_world, expanded_horizon), dim=-1)
            ).reshape(
                hidden.shape[0],
                hidden.shape[1],
                hidden.shape[2],
                horizon_count,
                self.config.trajectory_mode_count,
                5,
            )
            decoded = decoded.permute(0, 1, 2, 4, 3, 5)
            mean_xy = (
                base_center[..., :2].unsqueeze(-2).unsqueeze(-2) + decoded[..., :2]
            )
            # The decoder may run under BF16 autocast, but positive covariance
            # parameterization itself is a required FP32 numerical island.
            with torch.autocast(device_type=decoded.device.type, enabled=False):
                covariance_raw = decoded[..., 2:].to(dtype=torch.float32)
                cholesky = torch.stack(
                    (
                        F.softplus(covariance_raw[..., 0])
                        + self.config.covariance_epsilon,
                        covariance_raw[..., 1],
                        F.softplus(covariance_raw[..., 2])
                        + self.config.covariance_epsilon,
                    ),
                    dim=-1,
                )

            query_mask = horizon_valid[:, None, None, None, :]
            forecast_mask = valid[:, :, :, None, None] & query_mask
            mean_xy = torch.where(
                forecast_mask.unsqueeze(-1), mean_xy, torch.zeros_like(mean_xy)
            )
            cholesky = torch.where(
                forecast_mask.unsqueeze(-1), cholesky, torch.zeros_like(cholesky)
            )
        mode_logits = self.trajectory_mode(hidden)

        return WorldTaskHeadOutput(
            interface_version=TASK_HEAD_INTERFACE_VERSION,
            sequence_uids=tuple(state.sequence_uid for state in states),
            ledger_frame_ids=tuple(state.ledger_frame_id for state in states),
            slot_generation=torch.stack([state.slot_generation for state in states]),
            slot_uid_table=tuple(state.slot_uid_table for state in states),
            hypothesis_uid_table=tuple(
                state.hypothesis_uid_table for state in states
            ),
            hypothesis_valid=valid,
            lifecycle=lifecycle,
            # Retain logits for unused hypothesis capacity so the explicit
            # conflict-preservation objective can train suppression.  Every
            # other state readout remains gated by hypothesis_valid.
            objectness_logits=objectness,
            center_xyz=torch.where(valid_scalar, center, torch.zeros_like(center)),
            dimensions_lwh=torch.where(
                valid_scalar, dimensions, torch.zeros_like(dimensions)
            ),
            orientation_quaternion_xyzw=torch.where(
                valid_scalar, orientation, torch.zeros_like(orientation)
            ),
            semantic_logits=torch.where(
                valid_scalar, semantic_logits, torch.zeros_like(semantic_logits)
            ),
            semantic_embedding=torch.where(
                valid_scalar, semantic_embedding, torch.zeros_like(semantic_embedding)
            ),
            tracking_embedding=torch.where(
                valid_scalar, tracking, torch.zeros_like(tracking)
            ),
            persistence_logit=torch.where(
                valid, persistence, torch.zeros_like(persistence)
            ),
            lifecycle_logits=torch.where(
                valid_scalar, lifecycle_logits, torch.zeros_like(lifecycle_logits)
            ),
            trajectory_mode_logits=torch.where(
                valid_scalar, mode_logits, torch.zeros_like(mode_logits)
            ),
            trajectory_mean_xy=mean_xy,
            trajectory_cholesky_xy=cholesky,
            forecast_query=ForecastQuery(
                horizon_values=horizon_identity,
                horizon_valid=horizon_valid,
                time_basis=basis,
            ),
        )


__all__ = ["WorldStateTaskHeads"]
