"""Chapter 3: coding attention mechanisms.

Run with: uv run src/scratch/ch03_attention.py
"""

import torch
import torch.nn as nn

torch.manual_seed(123)

# six tokens, three dimensions, the book's running example
X = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # Your
        [0.55, 0.87, 0.66],  # journey
        [0.57, 0.85, 0.64],  # starts
        [0.22, 0.58, 0.33],  # with
        [0.77, 0.25, 0.10],  # one
        [0.05, 0.80, 0.55],  # step
    ]
)

# ---- part A: 3.3.1, no trainable weights ---------------------------------
# the loop from the book and the matrix form must agree exactly
scores = X[1] @ X.T  # similarity of every token to the query, token 1
weights = torch.softmax(scores, dim=0)
loop = sum(weights[i] * X[i] for i in range(len(X)))
matrix = (torch.softmax(X @ X.T, dim=-1) @ X)[1]

print("scores ", [round(v, 4) for v in scores.tolist()])
print(
    "weights",
    [round(v, 4) for v in weights.tolist()],
    "sum",
    round(weights.sum().item(), 6),
)
print("loop   ", [round(v, 4) for v in loop.tolist()])
print("matrix ", [round(v, 4) for v in matrix.tolist()])
assert torch.allclose(loop, matrix), "the loop and the matrix disagree"

attn = torch.softmax(X @ X.T, dim=-1)
assert torch.allclose(attn.sum(-1), torch.ones(len(X))), "a row does not sum to one"
print("scores symmetric :", torch.allclose(X @ X.T, (X @ X.T).T))
print("weights symmetric:", torch.allclose(attn, attn.T))
print("argmax per row   :", attn.argmax(-1).tolist())

# ---- part B: 3.4, self-attention with trainable weights -------------------


class SelfAttention(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO: project the inputs with the three matrices
        # TODO: score queries against keys, divide by sqrt(d_out), softmax over the last dim
        # TODO: return (context, weights)
        raise NotImplementedError


context, weights = SelfAttention(3, 2)(X)
assert tuple(context.shape) == (len(X), 2), context.shape
assert tuple(weights.shape) == (len(X), len(X)), weights.shape
assert torch.allclose(weights.sum(-1), torch.ones(len(X))), "each row must sum to one"
assert not torch.allclose(weights, weights.T), (
    "with W_query != W_key the weights stop being symmetric"
)
print(context)
