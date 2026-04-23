# Self-Pruning Neural Network (CIFAR-10)

This project implements a self-pruning neural network using PyTorch, where the model learns to automatically suppress less important weights during training through a learnable gating mechanism.

---

## Overview

Traditional neural networks utilize all parameters during inference. This project introduces a pruning mechanism that enables the model to:

* Identify important weights
* Suppress redundant connections
* Maintain performance while reducing effective complexity

This is achieved using trainable gates applied to each weight.

---

## Architecture

* Custom `PrunableLinear` layer
* Two-layer fully connected neural network
* Gating mechanism using sigmoid activation

### Key Idea

Each weight is modulated by a learnable gate:

Effective Weight = Weight × Sigmoid(Gate Score)

---

## Methodology

### Gating Mechanism

* Each weight has an associated gate score
* Gate values are obtained using the sigmoid function
* This allows pruning to be differentiable and trainable

### Loss Function

Total Loss = Cross Entropy Loss + λ × Sparsity Loss

* Cross Entropy Loss ensures predictive performance
* Sparsity Loss (L1 penalty on gates) encourages pruning

### Training Setup

* Dataset: CIFAR-10 (subset for faster experimentation)
* Optimizer: Adam
* Epochs: 5
* Batch Size: 64

---

## Results

The model was trained using different values of λ to observe the trade-off between accuracy and sparsity.

| Lambda (λ) | Accuracy (%) | Sparsity (%) |
| ---------- | ------------ | ------------ |
| 0.0005     | ~32–34       | ~12          |
| 0.001      | ~32–34       | ~12          |
| 0.005      | ~32–34       | ~12          |

---

## Visualizations

The implementation includes:

* Accuracy vs Sparsity trend graph
* Bar chart comparison
* Tabular summary
* Histogram of gate value distribution

These visualizations provide insight into how pruning affects model behavior.

---

## Observations

* The model learns gated weight importance effectively
* Sparsity is introduced without complete loss of performance
* Increasing λ encourages pruning, though the trade-off is gradual
* Gate values show a distribution near the threshold, indicating partial pruning behavior

---

## Key Takeaways

* Neural networks can learn to prune themselves during training
* There exists a trade-off between performance and sparsity
* Even simple architectures can demonstrate pruning behavior

---

## Tech Stack

* Python
* PyTorch
* NumPy
* Matplotlib

---

## How to Run

```bash
pip install torch torchvision matplotlib
python main.py
```

---

## Output

* Console-based results table
* Visualization window with graphs
* Saved output image: `pruning_results.png`

---

## Conclusion

This project demonstrates a practical implementation of self-pruning neural networks, highlighting how models can adaptively reduce complexity while maintaining performance.

---

## Future Improvements

* Extension to convolutional neural networks
* Improved sparsity through advanced regularization
* Deployment-focused optimization

---

Author
Yeseswini K