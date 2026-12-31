"""Per-cycle recurrent adapter over the upstream tiny-chess-networks square transformer.

Re-runs the upstream ``SquareTransformerBody`` recurrence step by step (same operations, same
order) and decodes the policy after every cycle with the native ``final_norm`` + policy head +
legal mask. The final cycle must reproduce the native forward pass; see tests/test_adapter_parity.py.

Requires the upstream package (``tiny_chess``) and its Rust extension; run with the upstream
environment at vendor/tiny-chess-networks/.venv.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ILLEGAL_LOGIT = -1e9


@dataclass
class CycleTrace:
    """Masked policy logits (cycles, batch, moves) and pre-norm token states per cycle."""

    logits: torch.Tensor
    states: torch.Tensor


def _embed(body, inputs: torch.Tensor) -> torch.Tensor:
    split = body.planes * body.squares
    planes = inputs[:, :split].reshape(-1, body.planes, body.squares).transpose(1, 2)
    scalars = inputs[:, split:].unsqueeze(1).expand(-1, body.squares, -1)
    tokens = body.input_layer(torch.cat((planes, scalars), dim=-1))
    if body.input_activation == "relu":
        tokens = torch.nn.functional.relu(tokens)
    elif body.input_activation == "gelu":
        tokens = torch.nn.functional.gelu(tokens)
    return tokens + body.square_embedding


def _decode(network, tokens: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    features = network.body.final_norm(tokens)
    logits = network.policy_head(features)
    if network.temperature != 1.0:
        logits = logits / network.temperature
    return logits.float().masked_fill(~masks, ILLEGAL_LOGIT)


@torch.no_grad()
def trace_cycles(
    network, inputs: torch.Tensor, masks: torch.Tensor, cycles: int | None = None
) -> CycleTrace:
    """Run up to ``cycles`` recurrent passes (default: native count), decoding after each.

    Cycles beyond the native count are not defined by upstream (no loop embedding / momentum
    parameters exist for them) and are rejected rather than extrapolated.
    """
    body = network.body
    native = body.loops
    cycles = native if cycles is None else cycles
    if not 1 <= cycles <= native:
        raise ValueError(f"cycles must be in [1, {native}], not {cycles}")
    if native == 1:
        tokens = _embed(body, inputs)
        for block in body.blocks:
            tokens = block(tokens, body.relative_keys)
        return CycleTrace(_decode(network, tokens, masks)[None], tokens[None])

    tokens = _embed(body, inputs)
    embedded = tokens
    prev_delta = None
    all_logits, all_states = [], []
    for loop in range(cycles):
        tokens_before = tokens
        x_in = tokens
        if body.later_passes:
            if loop:
                x_in = x_in + body.loop_embedding[loop - 1]
        else:
            x_in = x_in + body.loop_embedding[loop]
        if loop:
            if body.input_injection == "add":
                x_in = x_in + embedded
            elif body.input_injection == "gated":
                gate = torch.sigmoid(body.input_gate[loop - 1]).to(x_in.dtype)
                x_in = x_in + gate * embedded
        y = x_in
        for block in body.blocks:
            y = block(y, body.relative_keys)
        if body.loop_dynamics == "momentum":
            alpha = torch.exp(body.loop_step_log_scale[loop]).to(tokens.dtype)
            new_tokens = x_in + alpha * (y - x_in)
            if loop > 0:
                beta = torch.tanh(body.loop_momentum[loop - 1]).to(tokens.dtype)
                new_tokens = new_tokens + beta * prev_delta
            prev_delta = new_tokens - tokens_before
            tokens = new_tokens
        else:
            tokens = y
        all_states.append(tokens)
        all_logits.append(_decode(network, tokens, masks))
    return CycleTrace(torch.stack(all_logits), torch.stack(all_states))
