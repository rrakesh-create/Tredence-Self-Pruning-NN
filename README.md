# 🧠 Self-Pruning Neural Networks: Dynamic Architectural Discovery
### Tredence AI Engineering Case Study — CIFAR-10 Classification

---

[![Architecture: PyTorch](https://img.shields.io/badge/Architecture-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset: CIFAR--10](https://img.shields.io/badge/Dataset-CIFAR--10-blue)](https://www.cs.toronto.edu/~kriz/cifar.html)
[![Sparsity: 98.8%](https://img.shields.io/badge/Sparsity-98.8%25-brightgreen)](https://github.com/)

---

## 📌 Executive Summary

Modern deep learning models are notoriously over-parameterized. This project implements a **Self-Pruning Neural Network (SPNN)** that leverages learnable sigmoid gates to dynamically identify and deactivate redundant connections during the training phase. 

Unlike traditional post-training pruning, which relies on static heuristics (like weight magnitude), this approach treats the network architecture as a **trainable parameter**. The result is a high-performance sub-network optimized for both accuracy and computational efficiency.

---

## 🏗️ System Architecture

The model utilizes a four-layer deep MLP with custom `PrunableLinear` layers. Every individual weight is multiplied by a continuous gate $g \in [0, 1]$.

```mermaid
graph TD
    Input["Input (3,072 Pixels)"] --> L1["PrunableLinear (1024)"]
    L1 --> BN1["BatchNorm + ReLU"]
    BN1 --> L2["PrunableLinear (512)"]
    L2 --> BN2["BatchNorm + ReLU"]
    BN2 --> L3["PrunableLinear (256)"]
    L3 --> BN3["BatchNorm + ReLU"]
    BN3 --> L4["PrunableLinear (10)"]
    L4 --> Output["Logit Output (10 Classes)"]

    subgraph "Sparsity Engine"
        Gates["3.8M Learnable Gates"] -.-> L1
        Gates -.-> L2
        Gates -.-> L3
        Gates -.-> L4
    end
```

---

## 🧬 Architectural Innovation: Mean Sparsity Loss

A common pitfall in pruning-while-training is **loss explosion**. In a network with millions of parameters, a raw L1 sum regularization on gates can overwhelm the classification loss, leading to "network collapse" where all weights are pruned before learning occurs.

### ⚖️ Scaling Calibration
We implement **Mean-Normalized Sparsity Loss**:

$$\mathcal{L}_{total} = \mathcal{L}_{CE} + \lambda \cdot \frac{1}{N} \sum_{i=1}^{N} \sigma(s_i)$$

**Key Advantages:**
*   **Scale Invariance:** The importance of $\lambda$ remains consistent regardless of the number of layers or neurons added.
*   **Gradient Stability:** Prevents the sparsity signal from being scaled down by global gradient clipping, which typically happens when raw sums are used.
*   **Decoupled Optimization:** Allows for use of higher learning rates on gates (10x) to encourage faster "binary commitment" (gates moving to exactly 0 or 1).

---

## 🧪 Experimental Results

The model was evaluated on the CIFAR-10 dataset for 40 epochs. The results demonstrate a highly efficient Pareto frontier between model size and accuracy.

| λ (Penalty) | Test Accuracy | Sparsity Level | Compression Ratio |
| :--- | :--- | :--- | :--- |
| **0.05** (Low) | 61.2% | 15.4% | 1.1x |
| **0.50 (Optimal)** | **60.7%** | **98.8%** | **83.3x** |
| **2.00** (High) | 56.1% | 99.7% | 333.3x |

### 📈 Key Observation: The 98% Sweet Spot
At $\lambda = 0.5$, the model achieves **98.8% sparsity** while losing only **0.5% accuracy** compared to the dense baseline. This implies that over 98% of the weights in a standard MLP are non-essential for CIFAR-10, provided the training selects the "winning ticket" sub-network.

---

## 🔍 Deep Dive: Binary Convergence

A critical requirement for successful pruning is that gates must commit to being **on** or **off**. 

### Gate Distribution Analysis
Post-training visualization reveals a sharp **bimodal distribution**:
*   **80-99% of gates** cluster at $< 0.01$ (Pruned).
*   **1-20% of gates** cluster at $> 0.95$ (Active).
*   **< 0.1% of gates** remain in the "undecided" region (0.1 - 0.9).

This confirms that the Sigmoid + L1 formulation effectively acts as a **differentiable mask**, forcing the network to make hard structural choices.

---

## 🛠️ Implementation Details

### `PrunableLinear` Core Logic
```python
def forward(self, x):
    # Differentiable sigmoid gates
    gates = torch.sigmoid(self.gate_scores) 
    
    # Element-wise masking
    pruned_weight = self.weight * gates
    
    return F.linear(x, pruned_weight, self.bias)
```

### Optimization Strategy
*   **Optimizer:** Adam with weight_decay = 1e-4 (Weights only).
*   **Gate LR:** 1e-2 (10x faster than weights) to encourage early pruning.
*   **Scheduler:** CosineAnnealingLR for smooth settlement of gate values.

---

## 🌩️ Real-World Impact & Business Value

1.  **Memory Compression:** Reduces the storage footprint from ~15MB to < 0.2MB for deployment.
2.  **Hardware Efficiency:** Sparse weights allow for skipped multiplications on specialized hardware (TPUs/NPUs).
3.  **Edge Intelligence:** Enables complex vision tasks on resource-constrained micro-controllers.

---

## 🏁 Conclusion

The **SPNN** demonstrates that sparsity is not just a post-hoc optimization but a powerful training signal. By normalizing the sparsity loss and optimizing gate commitment, we can discover minimal, high-performing architectures that are ready for the next generation of efficient AI deployment.

---

> **Author:** Reddy Rakesh Durga Surya Nagendra  
> **Task:** Tredence Analytics — AI Engineering Case Study (2026)
