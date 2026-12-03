from dataclasses import dataclass

import torch
from torch import nn
from boiling_data.flashx.batch import FlashXBatch
from boiling_data.tasks.forecast.flashx_augmentation import (
    FlipAugmentation,
    ForecastAugmentation,
    GaussianNoiseAugmentation,
)
from boiling_data.tasks.forecast.flashx_batch import FlashXForecastBatch

from nucleus.models.nucleus2_moe_staggered import Nucleus2MoEStaggered
from nucleus.training.field_dropout import FieldDropout
from nucleus.training.loop import Metrics, StepOutput
from nucleus.training.modules.common import (
    PredictionTargetPairs,
    normalize_forecast_batch,
    per_field_mae,
    pooled_l1_loss,
)
from nucleus.training.moe import moe_metrics, router_loss, update_router_bias
from nucleus.training.push_forward import push_forward, sample_num_unrolls
from nucleus.models.nucleus2_moe_divfree_projection import continuity_source, divfree_physics
from nucleus.physics.poisson import advect_centers, divergence_centers_from_faces, laplacian_centers


def _physical_time(batch: FlashXBatch) -> torch.Tensor:
    """Physical start time of the prediction window for each batch sample, shape ``(B,)``.

    Reconstructed from the discretization config since ``FlashXBatch`` does not store
    absolute time directly.  ``t_initial`` is the simulation time at the first stored
    frame; ``dt * num_timesteps`` advances it to the start of the prediction window."""
    dt = batch.parameter("discretization", "dt")                     # (B,)
    try:
        t_initial = batch.parameter("discretization", "t_initial")   # (B,)
    except Exception:
        t_initial = torch.zeros_like(dt)
    return (t_initial + dt * batch.num_timesteps).float()


@dataclass(frozen=True)
class Nucleus2MoEStaggeredTrainingSettings:
    target_timesteps: int
    continuity_loss_weight: float = 0.0
    ns_loss_weight: float = 0.0
    energy_loss_weight: float = 0.0
    load_balance_loss_weight: float = 1e-5
    z_loss_weight: float = 1e-5
    flip_probability: float = 0.5
    field_drop_probability: float = 0.04
    min_noise_std: float = 1e-3
    max_noise_std: float = 5e-2
    # unrolls past the first target window; the dataset's unroll_steps minus one
    max_unrolls: int = 0
    push_forward_probability: float = 0.0


class Nucleus2MoEStaggeredTraining(nn.Module):
    """Trains a Nucleus2MoEStaggered as Nucleus2MoETraining trains a Nucleus2MoE:
    flips the raw batch, normalizes it, drops fields and adds noise to the
    normalized input, optionally pushes the input forward through the model, then
    takes the L1 loss over every predicted field on its own grid, plus the
    continuity loss (weighted by continuity_loss_weight) and the router loss."""

    def __init__(self, model: Nucleus2MoEStaggered, settings: Nucleus2MoEStaggeredTrainingSettings):
        super().__init__()
        self.model = model
        self.settings = settings
        # flips negate velocities and mirror the heater about the domain bounds,
        # which only holds for raw values
        self.raw_augmentation = ForecastAugmentation([FlipAugmentation(settings.flip_probability)])
        self.normalized_augmentation = ForecastAugmentation([
            FieldDropout(settings.field_drop_probability),
            GaussianNoiseAugmentation(settings.min_noise_std, settings.max_noise_std),
        ])

    def training_step(self, batch: FlashXForecastBatch, step: int) -> StepOutput:
        batch = self.normalized_augmentation(normalize_forecast_batch(self.model.normalizer, self.raw_augmentation(batch)))
        num_unrolls = sample_num_unrolls(self.settings.max_unrolls, self.settings.push_forward_probability)
        batch = push_forward(self._next_window, batch, num_unrolls, self.settings.target_timesteps)

        # Compute physical time for NS/energy losses; only pay the autograd overhead
        # when at least one physics loss is active.
        physics_active = self.settings.ns_loss_weight > 0 or self.settings.energy_loss_weight > 0
        t = _physical_time(batch.input).requires_grad_(physics_active) if physics_active else None

        output = self.model(batch.input, t=t)
        pairs = self._prediction_target_pairs(output.prediction, batch.target)
        data_loss = pooled_l1_loss(pairs)
        continuity_loss = self._continuity_loss(output.prediction, batch.target)
        ns_loss = self._ns_loss(output.prediction, batch.target, t)
        energy_loss = self._energy_loss(output.prediction, batch.target, t)
        loss = (
            data_loss
            + self.settings.continuity_loss_weight * continuity_loss
            + self.settings.ns_loss_weight * ns_loss
            + self.settings.energy_loss_weight * energy_loss
            + router_loss(output.moe_outputs, self.settings.load_balance_loss_weight, self.settings.z_loss_weight)
        )
        update_router_bias(self.model, output.moe_outputs)
        metrics = {
            "train/loss": loss,
            "train/data_loss": data_loss,
            "train/continuity_loss": continuity_loss,
            "train/ns_loss": ns_loss,
            "train/energy_loss": energy_loss,
            "train/num_unrolls": num_unrolls,
        }
        metrics |= per_field_mae(pairs, "train") | moe_metrics(output.moe_outputs, "train")
        return StepOutput(loss, metrics)

    def validation_step(self, batch: FlashXForecastBatch) -> Metrics:
        batch = normalize_forecast_batch(self.model.normalizer, batch)
        target = batch.target.head_time_window(self.settings.target_timesteps)
        output = self.model(batch.input)
        pairs = self._prediction_target_pairs(output.prediction, target)
        data_loss = pooled_l1_loss(pairs)
        metrics = {"val/loss": data_loss, "val/data_loss": data_loss}
        return metrics | per_field_mae(pairs, "val") | moe_metrics(output.moe_outputs, "val")

    def gradient_metrics(self) -> Metrics:
        return {}

    def _next_window(self, window: FlashXBatch) -> FlashXBatch:
        return self.model(window).prediction.tail_time_window(self.settings.target_timesteps)

    def _continuity_loss(self, prediction, target):
        # Physics params + grid from target's config (shared between pred and target)
        raw_target = self.model.normalizer.unnormalize(target.with_fields({"dfun": target.fields["dfun"]}))
        physics = divfree_physics(raw_target)
        grid = physics.grid

        # Unnormalize predicted temperature and sdf to physical units for continuity_source
        raw_pred = self.model.normalizer.unnormalize(
            prediction.with_fields({
                "dfun": prediction.fields["dfun"],
                "temperature": prediction.fields["temperature"],
            })
        )
        S = continuity_source(raw_pred.fields["temperature"], raw_pred.fields["dfun"], physics)

        # Normalize S to match div(u_pred): velocities have zero offset so div(v_norm) = div(v_phys) / vel_scale
        _, vel_scale = self.model.normalizer.field_offset_and_scale("velfacex")
        S_norm = S / vel_scale

        div_pred = divergence_centers_from_faces(
            prediction.fields["velfacex"], prediction.fields["velfacey"], grid.dx, grid.dy)

        residual = div_pred - S_norm
        return residual.pow(2).mean()

    def _ns_loss(self, prediction: FlashXBatch, target: FlashXBatch, t) -> torch.Tensor:
        """Navier-Stokes residual loss: MSE of ``u_t + u·∇u − Re⁻¹∇²u``.

        Returns zero when ``t`` is ``None`` (NS loss disabled or base model in use).
        Time derivatives are computed via autograd through the model's time conditioning;
        spatial terms use finite differences on cell-centered velocities.
        """
        if t is None:
            return prediction.fields["velfacex"].new_zeros(())

        raw_target = self.model.normalizer.unnormalize(target.with_fields({"dfun": target.fields["dfun"]}))
        physics = divfree_physics(raw_target)
        dx, dy = physics.grid.dx, physics.grid.dy
        Re_inv = 1.0 / physics.reynolds  # (B, 1, 1, 1)

        raw_pred = self.model.normalizer.unnormalize(prediction.with_fields({
            "velfacex": prediction.fields["velfacex"],
            "velfacey": prediction.fields["velfacey"],
        }))
        facex = raw_pred.fields["velfacex"]  # (B, T, H, W+1)
        facey = raw_pred.fields["velfacey"]  # (B, T, H+1, W)

        # Average face velocities to cell centers for the residual computation
        u = 0.5 * (facex[..., :-1] + facex[..., 1:])          # (B, T, H, W)
        v = 0.5 * (facey[..., :-1, :] + facey[..., 1:, :])    # (B, T, H, W)

        # Time derivatives via autograd.
        # t is a global (B,) scalar, so the gradient of the sum equals
        # T*H*W times the per-cell derivative; divide to recover the pointwise value.
        n_cells = u.shape[1] * u.shape[2] * u.shape[3]
        u_t_raw = torch.autograd.grad(u.sum(), t, create_graph=True, allow_unused=True)[0]
        v_t_raw = torch.autograd.grad(v.sum(), t, create_graph=True, allow_unused=True)[0]
        if u_t_raw is None:
            # model does not depend on t (base staggered model); derivative is 0
            return u.new_zeros(())
        u_t = (u_t_raw / n_cells)[:, None, None, None]  # (B, 1, 1, 1) → broadcasts to (B, T, H, W)
        v_t = (v_t_raw / n_cells)[:, None, None, None]

        res_u = u_t + advect_centers(u, facex, facey, dx, dy) - Re_inv * laplacian_centers(u, dx, dy)
        res_v = v_t + advect_centers(v, facex, facey, dx, dy) - Re_inv * laplacian_centers(v, dx, dy)
        return (res_u.pow(2) + res_v.pow(2)).mean()

    def _energy_loss(self, prediction: FlashXBatch, target: FlashXBatch, t) -> torch.Tensor:
        """Energy equation residual loss: MSE of ``T_t + u·∇T − (Re·Pr)⁻¹∇²T``.

        Returns zero when ``t`` is ``None`` (energy loss disabled or base model in use).
        """
        if t is None:
            return prediction.fields["temperature"].new_zeros(())

        raw_target = self.model.normalizer.unnormalize(target.with_fields({"dfun": target.fields["dfun"]}))
        physics = divfree_physics(raw_target)
        dx, dy = physics.grid.dx, physics.grid.dy
        RePr_inv = 1.0 / (physics.reynolds * physics.prandtl)  # (B, 1, 1, 1)

        raw_pred = self.model.normalizer.unnormalize(prediction.with_fields({
            "temperature": prediction.fields["temperature"],
            "velfacex": prediction.fields["velfacex"],
            "velfacey": prediction.fields["velfacey"],
        }))
        T_field = raw_pred.fields["temperature"]    # (B, T, H, W)
        facex = raw_pred.fields["velfacex"]         # (B, T, H, W+1)
        facey = raw_pred.fields["velfacey"]         # (B, T, H+1, W)

        n_cells = T_field.shape[1] * T_field.shape[2] * T_field.shape[3]
        T_t_raw = torch.autograd.grad(T_field.sum(), t, create_graph=True, allow_unused=True)[0]
        if T_t_raw is None:
            return T_field.new_zeros(())
        T_t = (T_t_raw / n_cells)[:, None, None, None]  # (B, 1, 1, 1)

        res_T = T_t + advect_centers(T_field, facex, facey, dx, dy) - RePr_inv * laplacian_centers(T_field, dx, dy)
        return res_T.pow(2).mean()

    def _prediction_target_pairs(self, prediction: FlashXBatch, target: FlashXBatch) -> PredictionTargetPairs:
        prediction = prediction.tail_time_window(target.num_timesteps)
        return {name: (prediction.fields[name], target.fields[name]) for name in self.model.field_names}
