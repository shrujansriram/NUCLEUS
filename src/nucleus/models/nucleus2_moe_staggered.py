from typing import Optional

import torch
from boiling_data.flashx.batch import FlashXBatch
from boiling_data.flashx.normalizer import NormalizerWrapper

from nucleus.models.flashx_io import num_cell_channels, num_config_columns, NUCLEUS2_CONFIG_KEYS, require_normalized
from nucleus.models.nucleus2_moe import Nucleus2MoEOutput
from nucleus.models.nucleus2_moe_base import Nucleus2MoEBase, Nucleus2MoEBaseConfig, config_from_dict, patch_debed

from ._api import register_model

__all__ = ["Nucleus2MoEStaggered", "Nucleus2MoEStaggeredConfig", "Nucleus2MoEStaggeredTimed"]

Nucleus2MoEStaggeredConfig = Nucleus2MoEBaseConfig


def _config_from_dict(config_dict: dict) -> Nucleus2MoEStaggeredConfig:
    return config_from_dict(Nucleus2MoEStaggeredConfig, config_dict)


@register_model("nucleus2_moe_staggered")
class Nucleus2MoEStaggered(Nucleus2MoEBase):
    """Predicts dfun, temperature and the face velocities on their natural grids, but
    does not enforce any physics.
    """
    config_class = Nucleus2MoEStaggeredConfig
    config_from_dict = staticmethod(_config_from_dict)
    field_names = ("dfun", "temperature", "velfacex", "velfacey")

    def __init__(self, config: Nucleus2MoEStaggeredConfig, normalizer: NormalizerWrapper):
        # the prediction is laid out on the cells like the input
        channels = num_cell_channels(self.field_names)
        super().__init__(config, normalizer, in_channels=channels)
        self.debed = patch_debed(config, out_channels=channels)

    def forward(self, batch: FlashXBatch, t: Optional[torch.Tensor] = None) -> Nucleus2MoEOutput:
        """batch: normalized, holding field_names and a config tensor of config_keys.
        t is accepted but ignored; use Nucleus2MoEStaggeredTimed for time conditioning."""
        require_normalized(batch)
        cells, moe_outputs = self.step(batch.stack_field_cells(self.field_names), batch.config_tensor())
        return Nucleus2MoEOutput(batch.from_stacked_field_cells(cells, self.field_names), moe_outputs)


@register_model("nucleus2_moe_staggered_timed")
class Nucleus2MoEStaggeredTimed(Nucleus2MoEStaggered):
    """Nucleus2MoEStaggered extended with physical-time conditioning.

    Physical time ``t`` (shape ``(B,)``) is appended to the config tensor as a
    14th conditioning scalar, making ``sim_params_embed`` a ``Linear(14, embed_dim)``
    instead of the base 13-dimensional one. This allows ``torch.autograd.grad`` to
    compute temporal derivatives of the model output with respect to ``t``, which
    is used by the Navier-Stokes and energy-equation physics losses.

    When ``t`` is ``None`` the slot is zero-padded so the model still receives a
    consistent 14-dimensional conditioning vector.
    """

    # Override so Nucleus2MoEBase.__init__ builds sim_params_embed as Linear(14, embed_dim)
    num_sim_params = num_config_columns(NUCLEUS2_CONFIG_KEYS) + 1  # 14

    def forward(self, batch: FlashXBatch, t: Optional[torch.Tensor] = None) -> Nucleus2MoEOutput:
        """batch: normalized; t: physical time ``(B,)`` with requires_grad for autograd losses."""
        require_normalized(batch)
        config = batch.config_tensor()                              # (B, 13)
        if t is not None:
            time_col = t.unsqueeze(-1).to(config.dtype)            # (B, 1)
        else:
            time_col = torch.zeros(config.shape[0], 1, device=config.device, dtype=config.dtype)
        config = torch.cat([config, time_col], dim=-1)             # (B, 14)
        cells, moe_outputs = self.step(batch.stack_field_cells(self.field_names), config)
        return Nucleus2MoEOutput(batch.from_stacked_field_cells(cells, self.field_names), moe_outputs)
