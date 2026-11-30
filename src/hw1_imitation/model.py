"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        model_list = []
        model_list.append(nn.Linear(state_dim, hidden_dims[0]))
        for i in range(len(hidden_dims) - 1):
            model_list.append(nn.ReLU())
            model_list.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
        model_list.append(nn.ReLU())
        model_list.append(nn.Linear(hidden_dims[-1], chunk_size * action_dim))
        self.model = nn.Sequential(*model_list)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        B = state.shape[0]
        pred_chunk = self.model(state).reshape(B, self.chunk_size, self.action_dim)
        loss = nn.functional.mse_loss(pred_chunk, action_chunk)
        return loss


    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        with torch.no_grad():
            B = state.shape[0]
            pred_chunk = self.model(state).reshape(B, self.chunk_size, self.action_dim)
        return pred_chunk


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)
        model_list = []
        model_list.append(nn.Linear(state_dim + action_dim + 1, hidden_dims[0]))
        for i in range(len(hidden_dims) - 1):
            model_list.append(nn.ReLU())
            model_list.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
        model_list.append(nn.ReLU())
        model_list.append(nn.Linear(hidden_dims[-1], action_dim))
        self.model = nn.Sequential(*model_list)

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        B = state.shape[0]
        t = torch.rand(1, device=state.device)
        rand = torch.randn(B, self.chunk_size, self.action_dim, device=action_chunk.device)
        action_chunk_t = action_chunk * t.item() + rand * (1 - t.item())

        t = t.expand(B, self.chunk_size, 1)
        state_expanded = state.unsqueeze(1).expand(-1, self.chunk_size, -1)
        input_tensor = torch.cat([state_expanded, action_chunk_t, t], dim=-1)
        pred_chunk = self.model(input_tensor).reshape(B, self.chunk_size, self.action_dim)
        loss = nn.functional.mse_loss(pred_chunk, action_chunk - rand)
        return loss

    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        with torch.no_grad():
            B = state.shape[0]
            pred_chunk = torch.randn(B, self.chunk_size, self.action_dim, device=state.device)

            for i in range(num_steps):
                t = torch.tensor(i / num_steps, device=state.device).float()
                t = t.expand(B, self.chunk_size, 1)
                state_expanded = state.unsqueeze(1).expand(-1, self.chunk_size, -1)
                input_tensor = torch.cat([state_expanded, pred_chunk, t], dim=-1)
                pred_chunk = self.model(input_tensor).reshape(B, self.chunk_size, self.action_dim) * 1/num_steps + pred_chunk

        return pred_chunk

PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
