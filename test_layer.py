import torch
from self_pruning_network import PrunableLinear

def test_prunable_linear():
    print("Testing PrunableLinear...")
    layer = PrunableLinear(10, 5)
    x = torch.randn(2, 10)
    out = layer(x)
    assert out.shape == (2, 5)
    
    loss = out.sum() + layer.sparsity_loss()
    loss.backward()
    
    assert layer.gate_scores.grad is not None
    assert layer.weight.grad is not None
    print("PrunableLinear test passed! Gradients flow to both weights and gates.")

if __name__ == "__main__":
    test_prunable_linear()
