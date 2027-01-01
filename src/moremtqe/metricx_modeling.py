# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Vendored MT5ForRegression model head for MetricX-24 inference.

Adapted from ``google-research/metricx`` (``metricx24/models.py``) so that the
Hugging Face checkpoint can be loaded without installing the research package.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from moremtqe.setup import activate_active_runtime

activate_active_runtime()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers.modeling_outputs import ModelOutput  # noqa: E402
from transformers.models.mt5.modeling_mt5 import (  # noqa: E402
    MT5Config,
    MT5PreTrainedModel,
    MT5Stack,
)


@dataclass
class MT5ForRegressionOutput(ModelOutput):
    loss: torch.Tensor | None = None
    predictions: torch.Tensor | None = None


class MT5ForRegression(MT5PreTrainedModel):
    """MT5 encoder-decoder with a scalar regression head for MetricX."""

    def __init__(self, config: MT5Config):
        super().__init__(config)
        self.model_dim = config.d_model

        self.shared = nn.Embedding(config.vocab_size, config.d_model)

        encoder_config = copy.deepcopy(config)
        encoder_config.is_decoder = False
        encoder_config.use_cache = False
        encoder_config.is_encoder_decoder = False
        self.encoder = MT5Stack(encoder_config, self.shared)

        decoder_config = copy.deepcopy(config)
        decoder_config.is_decoder = True
        decoder_config.is_encoder_decoder = False
        decoder_config.num_layers = config.num_decoder_layers
        self.decoder = MT5Stack(decoder_config, self.shared)

        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **_: object,
    ) -> MT5ForRegressionOutput:
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden_states = encoder_outputs[0]

        batch_size = input_ids.size(0)
        decoder_start_token_id = self.config.decoder_start_token_id
        if decoder_start_token_id is None:
            decoder_start_token_id = 0
        decoder_input_ids = torch.full(
            (batch_size, 1),
            decoder_start_token_id,
            dtype=torch.long,
            device=input_ids.device,
        )
        decoder_outputs = self.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        sequence_output = decoder_outputs[0]

        if self.config.tie_word_embeddings:
            sequence_output = sequence_output * (self.model_dim**-0.5)

        lm_logits = self.lm_head(sequence_output)
        # 250089 is <extra_id_10>, the token whose logit is the regression value.
        predictions = lm_logits[:, 0, 250089]
        predictions = torch.clamp(predictions, 0, 25)

        loss = None
        if labels is not None:
            labels = labels.to(predictions.device)
            loss = nn.functional.mse_loss(predictions.reshape(-1), labels.reshape(-1))

        return MT5ForRegressionOutput(loss=loss, predictions=predictions)
