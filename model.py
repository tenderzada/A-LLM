from __future__ import annotations

from typing import Optional, Dict, Tuple

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from transformers import LlamaForCausalLM, BitsAndBytesConfig


class ComplexityPredictor(nn.Module):
    """Two-layer MLP that predicts per-adaptive-layer execution logits.

    Inputs: hidden states [batch, seq, hidden_dim]. We mean-pool over seq and
    produce logits of shape [batch, num_adaptive_layers].
    """

    def __init__(self, hidden_dim: int, num_adaptive_layers: int, mlp_hidden: Optional[int] = None) -> None:
        super().__init__()
        if mlp_hidden is None:
            mlp_hidden = max(256, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, num_adaptive_layers),
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        # hidden_states: [batch, seq, hidden]
        pooled = hidden_states.mean(dim=1)
        logits = self.net(pooled)
        return logits


class ALlamaForCausalLM(nn.Module):
    """A-LLM with adaptive skip layers guided by a complexity predictor.

    We split the transformer into a fixed prefix of layers (always executed) and
    a tail of `num_adaptive_layers` that can be conditionally skipped per sample.
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-hf",
        num_fixed_layers: int = 8,
        num_adaptive_layers: int = 8,
        use_4bit: bool = True,
    ) -> None:
        super().__init__()

        quant_config = None
        if use_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.backbone: LlamaForCausalLM = LlamaForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map=None,  # Disable automatic device mapping
            torch_dtype=torch.bfloat16,
        )

        self.num_fixed_layers = num_fixed_layers
        self.num_adaptive_layers = num_adaptive_layers

        hidden_dim = self.backbone.get_input_embeddings().embedding_dim
        self.predictor = ComplexityPredictor(
            hidden_dim=hidden_dim, num_adaptive_layers=num_adaptive_layers
        )
        
        # For quantized models, don't move them as they're already on correct devices
        # Only move the predictor if it's not quantized
        if not use_4bit and torch.cuda.is_available():
            device = torch.device("cuda:0")
            self.predictor = self.predictor.to(device)

    def _prepare_masks_and_positions(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor],
        inputs_embeds: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        batch, seq = input_ids.shape
        device = input_ids.device

        if attention_mask is None:
            attention_mask = torch.ones((batch, seq), dtype=torch.long, device=device)

        position_ids = torch.arange(seq, dtype=torch.long, device=device).unsqueeze(0).expand(batch, -1)

        # Create causal mask manually for simplicity
        causal_mask = torch.tril(torch.ones((batch, 1, seq, seq), device=device))
        # Apply attention mask
        causal_mask = causal_mask * attention_mask.view(batch, 1, 1, seq)

        return causal_mask, position_ids

    def _run_layers(
        self,
        start: int,
        end: int,
        hidden_states: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor,
    ) -> Tensor:
        layers = self.backbone.model.model.layers
        for idx in range(start, end):
            layer = layers[idx]
            out = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_attentions=False,
                use_cache=False,
            )
            hidden_states = out[0] if isinstance(out, (tuple, list)) else out
        return hidden_states

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        execution_plan_override: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        # Get the actual device from the model (works for both quantized and non-quantized)
        try:
            device = next(self.backbone.get_input_embeddings().parameters()).device
        except:
            # Fallback to cuda:0 if available
            device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        
        inputs_embeds = self.backbone.get_input_embeddings()(input_ids)
        attn_mask_4d, position_ids = self._prepare_masks_and_positions(
            input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds
        )

        # Step 1: run fixed prefix layers
        hidden_states = self._run_layers(
            start=0,
            end=self.num_fixed_layers,
            hidden_states=inputs_embeds,
            attention_mask=attn_mask_4d,
            position_ids=position_ids,
        )

        # Step 2/3: predictor or override execution plan
        if execution_plan_override is not None:
            execution_plan = execution_plan_override.to(device=device, dtype=hidden_states.dtype)
        else:
            execution_logits = self.predictor(hidden_states)
            if self.training:
                probs = torch.sigmoid(execution_logits)
                hard = torch.bernoulli(probs)
                execution_plan = (hard + probs - probs.detach()).to(device)
            else:
                execution_plan = (torch.sigmoid(execution_logits) > 0.5).float().to(device)

        # Step 4: run adaptive tail with conditional residual gating
        start_adapt = self.num_fixed_layers
        end_adapt = min(start_adapt + self.num_adaptive_layers, len(self.backbone.model.model.layers))
        for i, layer_idx in enumerate(range(start_adapt, end_adapt)):
            layer = self.backbone.model.model.layers[layer_idx]
            out = layer(
                hidden_states,
                attention_mask=attn_mask_4d,
                position_ids=position_ids,
                output_attentions=False,
                use_cache=False,
            )
            layer_out = out[0] if isinstance(out, (tuple, list)) else out
            gate = execution_plan[:, i].view(-1, 1, 1)
            hidden_states = hidden_states + gate * layer_out

        # Step 5: final norm and lm head
        hidden_states = self.backbone.model.model.norm(hidden_states)
        logits = self.backbone.lm_head(hidden_states)

        return {"logits": logits, "execution_plan": execution_plan}


