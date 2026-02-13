# CLAUDE.md - XAI Timeseries Model Development Guide

## Project Overview

**XAI Timeseries Model** is an Explainable AI (XAI) research project focused on probabilistic time series predictions with uncertainty estimation. The project investigates how deep learning models can make interpretable predictions on biological timeseries data, specifically mapping enhancer-promoter (EP) interactions to active transcription (MS2 intensities).

### Core Objectives

1. **Probabilistic Predictions**: Generate time series predictions with uncertainty estimates using calibrated loss functions
2. **Feature Attribution**: Understand which input features are most important for predictions using Captum and saliency-based techniques
3. **Biological Application**: Map enhancer-promoter regulatory interactions to transcription dynamics (MS2 intensities)
4. **Architecture Exploration**: Test various deep learning architectures (Transformers, U-Nets, VAEs, ResNets) for different data mappings
5. **Self-Supervised Learning**: Explore using output signals for self-supervision to improve model learning

### Technology Stack

- **Deep Learning**: PyTorch, Captum (interpretability)
- **Data Processing**: NumPy, SciPy, Scikit-learn
- **Visualization**: Matplotlib, Seaborn, TensorBoard
- **Configuration**: YAML
- **Utilities**: tqdm, fbm (Fractional Brownian Motion)

---

## Repository Structure

### Directory Organization

```
XAI_Timeseries_model/
├── explAInTracks/                          # Core ML module (structured)
│   ├── model.py                            # TimeSeriesTransformer implementation
│   ├── train.py                            # Training pipeline with YAML config support
│   ├── simulate_datasets.py                # Synthetic dataset generation
│   ├── parameters.yaml                     # Training hyperparameters config
│   └── utils.py                            # Placeholder for utilities
│
├── helper_functions_toyUnet.py             # Shared utilities (~614 lines)
│   ├── Loss functions (CalibratedGaussianNLL, CrossEntropy, etc.)
│   ├── Neural network components (U-Net blocks, ResNet blocks)
│   ├── Dataset utilities and data loaders
│   └── Visualization functions (saliency maps, attributions)
│
├── playground_*.py                         # Experimental scripts (~8000+ lines total)
│   ├── playground_EP_to_MS2_XAI.py         # Main XAI experiment (1111 lines)
│   ├── playground_EP_to_MS2.py             # Direct mapping: EP → MS2 intensities
│   ├── playground_EPMS2_to_MS2*.py         # Multi-input: Both EP & MS2 → MS2
│   ├── playground_MS2_to_MS2*.py           # Self-supervision experiments
│   ├── playground_*_to_states.py           # Predicting gene regulatory states
│   └── plot_playground_*.py                # Plotting and analysis scripts
│
├── read_data.ipynb                         # Data loading and preprocessing notebook
├── README.md                               # Project documentation
├── CLAUDE.md                               # This file
└── LICENSE                                 # MIT License

```

### File Naming Conventions

**Playground Scripts**: `playground_{INPUT}_to_{OUTPUT}[_SUFFIX].py`
- `{INPUT}`: Input data type (EP, MS2, EPMS2, etc.)
- `{OUTPUT}`: Prediction target (MS2, states, etc.)
- `{SUFFIX}`: Optional modifiers (_XAI, _VAEstyle, _conditioned_decoder)

**Examples**:
- `playground_EP_to_MS2.py` - Basic mapping
- `playground_EP_to_MS2_XAI.py` - With explainability analysis
- `playground_EPMS2_to_MS2_conditioned_decoder.py` - Specialized architecture

---

## Codebase Architecture

### Core Module: `explAInTracks/`

#### `model.py`
- **TimeSeriesTransformer**: Main architecture class
  - Positional encoding for sequence position awareness
  - Multi-head attention for feature relationships
  - Hooks for attention visualization and attribution
  - Flexible input/output dimensions

#### `train.py`
- **Training Pipeline**:
  - YAML configuration loading (hyperparameters, model specs)
  - Dataset creation and data loader setup
  - Training loop with validation monitoring
  - TensorBoard logging for visualization
  - Model checkpointing

#### `simulate_datasets.py`
- **Dataset Generators**:
  - Brownian motion (random walk)
  - Directed motion (trend-based)
  - Confined motion (bounded trajectories)
  - Anomalous diffusion (non-linear dynamics)
  - Useful for testing when real data unavailable

#### `parameters.yaml`
- Hyperparameter configuration
- Model architecture specifications
- Training settings (learning rate, batch size, epochs)
- Data preprocessing parameters

### Utilities: `helper_functions_toyUnet.py`

This file contains reusable components used across playground scripts:

**Loss Functions**:
- `CalibratedGaussianNLL`: Custom probabilistic loss with uncertainty estimation
- `CrossEntropyLoss`: Classification tasks
- Custom entropy-based losses
- Normalized cut loss for specific applications

**Neural Network Blocks**:
- U-Net encoder/decoder blocks
- ResNet residual blocks with various configurations
- Attention mechanisms
- Masking and gating layers

**Data Utilities**:
- Dataset loading and preprocessing
- Train/test/validation splitting
- Normalization and feature scaling
- Batch processing utilities

**Visualization Functions**:
- Saliency map generation
- Attribution visualization using Captum
- Loss plotting and training curves
- Prediction uncertainty visualization
- Feature importance plots

### Playground Scripts

These are experimental scripts testing different architectures and input/output combinations:

**Main Research Direction**:
- `playground_EP_to_MS2_XAI.py` - Primary XAI investigation
  - Maps enhancer-promoter interactions to MS2 intensities
  - Includes Captum attribution analysis
  - Visualizes feature importance
  - ~1111 lines of comprehensive analysis

**Architecture Variants**:
- **Direct Prediction**: Single input → output
  - EP → MS2
  - MS2 → MS2
  - EP → States

- **Multi-Input**: Multiple inputs → single output
  - EPMS2 → MS2
  - With variants (conditioned decoder, VAE-style)

- **Self-Supervised**: Output-based supervision
  - MS2 → MS2 with reconstruction
  - VAE-style learning

**Status**: These are research-grade exploratory scripts, not production code. They test different approaches and may contain duplicated logic across variants.

---

## Development Workflows

### Setting Up Development Environment

1. **Clone and Branch**:
   ```bash
   git clone <repo-url>
   cd XAI_Timeseries_model
   git checkout -b claude/your-feature-name
   ```

2. **Install Dependencies**:
   ```bash
   pip install torch pytorch-cuda=12.1  # or appropriate CUDA version
   pip install numpy scipy scikit-learn
   pip install matplotlib seaborn tensorboard
   pip install captum pyyaml tqdm fbm
   ```

3. **Verify Setup**:
   ```bash
   python -c "import torch; print(torch.__version__)"
   python -c "import captum; print(captum.__version__)"
   ```

### Running Experiments

**Using Playground Scripts**:
```bash
# Run a basic experiment
python playground_EP_to_MS2.py

# Run with visualization
python plot_playground_toyUnet_n_Tranformer.py

# Run main XAI experiment
python playground_EP_to_MS2_XAI.py
```

**Using Core Module**:
```bash
# Load and modify parameters.yaml, then:
python -c "from explAInTracks.train import Trainer; trainer = Trainer('explAInTracks/parameters.yaml'); trainer.train()"
```

**Data Loading**:
```bash
# Open read_data.ipynb to understand data format and loading
jupyter notebook read_data.ipynb
```

### Typical Development Cycle

1. **Exploration**: Run existing playground scripts to understand data and baselines
2. **Hypothesis**: Design new architecture or loss function based on findings
3. **Implementation**:
   - Start with new playground script (copy and modify existing one)
   - Test with synthetic data first (from `simulate_datasets.py`)
   - Iterate on architecture and training
4. **Analysis**:
   - Generate visualizations
   - Compute attribution/saliency maps
   - Compare uncertainty estimates
5. **Documentation**: Update README with findings
6. **Commit**: Create clear commit messages describing approach and results

### Adding New Experiments

1. **Copy** relevant playground script as template
2. **Modify** architecture in the script's model definition
3. **Update** loss function if exploring new objectives
4. **Test** with synthetic data first
5. **Iterate** on hyperparameters
6. **Visualize** results using provided plotting functions
7. **Document** key findings in comments or README

---

## Key Code Conventions

### Imports and Structure

All playground scripts follow this general structure:

```python
# Standard imports
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

# Project imports
from helper_functions_toyUnet import (
    loss_function,
    plot_results,
    prepare_data
)

# Optional: explAInTracks module
from explAInTracks.model import TimeSeriesTransformer
```

### Model Definition

Models should inherit from `torch.nn.Module`:

```python
class CustomModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.encoder = nn.Linear(input_size, hidden_size)
        self.decoder = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h = self.encoder(x)
        return self.decoder(h)
```

### Training Loop Pattern

Standard PyTorch training pattern used across scripts:

```python
model = CustomModel(...)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = CalibratedGaussianNLL(...)  # or other loss from helper functions

for epoch in range(num_epochs):
    # Training
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    with torch.no_grad():
        val_loss = compute_loss(model, val_loader)
```

### Attribution/Explainability

When using Captum for feature attribution:

```python
from captum.attr import IntegratedGradients, Saliency

# Create interpreter
saliency = Saliency(model)

# Compute attributions
attr = saliency.attribute(input_tensor, target=output_class)

# Visualize using helper function
plot_saliency(attr, input_data)
```

### Data Handling

- **Shapes**: (batch_size, sequence_length, features)
- **Normalization**: Apply to input features before training
- **Device**: Move data and models to GPU when available
- **Batching**: Use DataLoader for efficient training

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x_train = torch.tensor(x_data, dtype=torch.float32).to(device)
y_train = torch.tensor(y_data, dtype=torch.float32).to(device)

dataset = TensorDataset(x_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=True)
```

### Visualization Standards

Use consistent plotting with helper functions:

```python
# From helper_functions_toyUnet.py
plot_results(predictions, ground_truth, uncertainties)
plot_saliency(attribution_scores)
plot_training_curves(train_losses, val_losses)
```

---

## Key Directories and Their Responsibilities

### `explAInTracks/`
- **Purpose**: Structured, reusable ML training infrastructure
- **Responsibility**: General-purpose model training with YAML config
- **When to Use**: When you need reproducible, configurable training pipelines
- **Maintenance**: Core algorithms, not experimental code

### `playground_*.py` Scripts
- **Purpose**: Research exploration and hypothesis testing
- **Responsibility**: One-off experiments for new ideas
- **When to Use**: Testing new architectures, loss functions, or input combinations
- **Maintenance**: Self-contained; can be messy or have duplicate code

### `helper_functions_toyUnet.py`
- **Purpose**: Shared utilities across playground scripts
- **Responsibility**: Reusable components (losses, blocks, visualization)
- **When to Use**: Implementing common functionality
- **Maintenance**: Keep this clean as it's imported by many scripts

---

## Important Conventions for AI Assistants

### When Making Changes

1. **Read Before Modifying**: Always read the full file before suggesting changes to understand context and patterns
2. **Follow Existing Patterns**: Match the code style, naming conventions, and structure of surrounding code
3. **Preserve Research Intent**: This is active research code—experimental variations are intentional
4. **Modularize Properly**: Add reusable components to `helper_functions_toyUnet.py`, not playground scripts
5. **Document Architectures**: When adding new models, document their purpose in comments

### Key Patterns to Maintain

- **PyTorch conventions**: Use standard nn.Module, DataLoader patterns
- **Loss functions**: Store probabilistic/custom losses in helper functions
- **Visualization**: Use plotting functions from helper_functions_toyUnet
- **Naming**: Follow `playground_{input}_to_{output}[_suffix].py` for new scripts
- **Configuration**: Use YAML for hyperparameters in structured module

### When Proposing New Features

- **Validate with Synthetic Data First**: Test with `simulate_datasets.py` before real data
- **Keep Code Exploratory**: Playground scripts can be experimental
- **Document Findings**: Add results to README.md
- **Use Captum for XAI**: When analyzing feature importance, use Captum tools
- **Consider Uncertainty**: This project emphasizes probabilistic predictions—include uncertainty estimates

### Debugging Approach

1. **Start with Synthetic Data**: Use simulated datasets to isolate issues
2. **Check Shapes**: Verify tensor dimensions match expectations (batch, seq_len, features)
3. **Validate Normalization**: Ensure inputs are properly normalized
4. **Monitor Loss**: Watch for NaN/Inf values in custom loss functions
5. **Use TensorBoard**: Visualize training with existing logging infrastructure
6. **Visualize Attributions**: Use saliency maps to understand model behavior

---

## Common Tasks and How to Handle Them

### Task: Add a New Architecture

1. Define the model in the playground script or in `explAInTracks/model.py`
2. Use standard PyTorch nn.Module
3. Add docstring explaining the architecture
4. Test with synthetic data
5. Visualize attributions if exploring XAI aspects

### Task: Implement New Loss Function

1. Add to `helper_functions_toyUnet.py`
2. Inherit from nn.Module or implement `forward()` method
3. Document the loss function's purpose and parameters
4. Test with dummy data
5. Add to playground script that uses it

### Task: Create New Input/Output Combination

1. Copy relevant playground script
2. Modify data loading to match new input/output
3. Adjust model architecture if needed
4. Run with synthetic data first
5. Compare against baseline using existing metrics

### Task: Improve Visualization

1. Modify or add functions in `helper_functions_toyUnet.py`
2. Use Matplotlib/Seaborn for consistency
3. Consider both uncertainty and point estimates
4. Test with actual data shapes
5. Document optional parameters

### Task: Debug Model Performance

1. Verify data shapes and normalization
2. Start with simpler architecture
3. Check loss function for numerical issues
4. Visualize predictions vs ground truth
5. Inspect attributions to understand what model learned

---

## Git Workflow

### Branch Naming
- Feature branches should start with `claude/` and end with session ID
- Example: `claude/add-claude-documentation-RXr18`

### Commit Messages
- Be descriptive: explain what changed and why
- Reference specific files or experiments affected
- Examples:
  - "Add TimeSeriesTransformer with attention hooks for XAI"
  - "Implement CalibratedGaussianNLL loss function"
  - "Add playground_EP_to_MS2_VAEstyle.py with new architecture"

### Push/Pull
- Push to the designated branch: `git push -u origin <branch-name>`
- Pull latest before starting new work: `git pull origin <branch-name>`

---

## Resources and References

### Key Files to Understand First
1. `README.md` - High-level project overview and motivation
2. `explAInTracks/model.py` - Core Transformer architecture
3. `helper_functions_toyUnet.py` - Shared utilities
4. `playground_EP_to_MS2_XAI.py` - Main research experiment

### Documentation Standards
- Add docstrings to new functions and classes
- Document model architecture in comments
- Explain custom loss functions
- Note any non-obvious hyperparameter choices

### Testing Approach
- Use synthetic data from `simulate_datasets.py` for quick testing
- Validate architecture with toy examples first
- Check numerical stability of custom losses
- Visualize at least one complete prediction example

---

## Troubleshooting

### Common Issues

**Issue**: Model outputs NaN values
- **Check**: Loss function for numerical instability
- **Try**: Add small epsilon to prevent division by zero
- **Verify**: Input data is normalized

**Issue**: Training loss doesn't decrease
- **Check**: Learning rate (try reducing by 10x)
- **Try**: Simplify architecture first
- **Verify**: Loss function is correctly implemented

**Issue**: Attributions are all zeros
- **Check**: Model is actually learning (not random)
- **Try**: Use different attribution method (IntegratedGradients vs Saliency)
- **Verify**: Input data has variation

**Issue**: Out of memory (OOM)
- **Reduce**: Batch size
- **Reduce**: Sequence length
- **Reduce**: Model hidden dimensions
- **Try**: Move to GPU if not already

---

## Contributing New Work

When adding new features or experiments:

1. **Create descriptive branch** from this branch
2. **Implement changes** following conventions
3. **Test thoroughly** with synthetic and real data
4. **Visualize results** and document findings
5. **Commit with clear messages**
6. **Update README** with new findings if relevant
7. **Push** to designated branch

---

**Last Updated**: February 2025
**License**: MIT
**Maintainer**: XAI Timeseries Model Research Team
