# Medical Qwen v2

Enterprise-grade knowledge distillation and optimization workflow for building smaller medical language models from larger teacher models.

`medical-qwen-v2` packages the NorthernTribe Medical Models (NTMM) workflow into a repo that is easier to evaluate, extend, and operationalize. It combines dataset preparation, teacher training, student distillation, evaluation, optimization, and deployment guidance in one codebase.

## Executive Summary

This repository is designed for teams that need to:

- build medical-domain text models with a smaller inference footprint
- standardize training and distillation workflows across experiments
- produce reproducible artifacts, tests, and model documentation
- move from research iteration toward controlled deployment

The codebase is centered on a teacher-student architecture using Qwen-family models, with support for:

- data preparation and dataset adapters
- teacher fine-tuning and student distillation
- evaluation and reporting
- model optimization for smaller runtime targets
- model card generation and deployment documentation

## Why This Repository Exists

Medical AI teams often face a tradeoff between model quality and operating cost. Larger models can perform well but are harder to deploy in latency-sensitive, cost-sensitive, or resource-constrained environments. `medical-qwen-v2` addresses that gap by providing a structured distillation pipeline that helps teams compress medical reasoning models into smaller, more deployable variants.

The repository is organized so engineering teams can treat model development as a product workflow rather than an ad hoc notebook exercise.

## Platform Capabilities

### Core Workflow

- prepare and normalize medical datasets
- train or fine-tune a teacher model
- distill a smaller student model from teacher outputs
- evaluate student quality with repeatable checks
- optimize trained artifacts for practical deployment targets

### Engineering Features

- Python package metadata via [`pyproject.toml`](pyproject.toml)
- runnable shell automation via [`run_all_steps.sh`](run_all_steps.sh)
- examples for inference, training, and advanced distillation in [`examples/`](examples/)
- tests for imports, adapters, and model-card behavior in [`tests/`](tests/)
- deployment, FAQ, and architecture guidance in [`docs/`](docs/)

### Operational Focus

- model size reduction through distillation
- optimization paths including quantization and ONNX export
- structured project documentation for security, contribution, and release hygiene
- a repo layout that supports CI/CD and production hardening

## Reference Architecture

The current workflow is built around a Qwen-based teacher-student setup documented in [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md):

- teacher: `Qwen/Qwen2-1.5B`
- student: `Qwen/Qwen2-0.5B`
- distillation objectives: KL divergence, cosine similarity, and optional logit matching

At a high level, the lifecycle is:

1. ingest and prepare medical-domain datasets
2. train or fine-tune the teacher model
3. distill the student model
4. evaluate task performance
5. optimize and package artifacts for deployment

## Repository Structure

```text
medical-qwen-v2/
├── data/                # local training and validation inputs
├── docs/                # deployment, FAQ, and architecture notes
├── examples/            # runnable usage examples
├── saved_models/        # generated model artifacts
├── src/                 # pipeline implementation
├── tests/               # test suite
├── QUICKSTART.md        # guided first run
├── FEATURES.md          # feature inventory
├── run_all_steps.sh     # end-to-end workflow entrypoint
└── setup.sh             # local environment bootstrap
```

Key modules under [`src/`](src/):

- [`prepare_data.py`](src/prepare_data.py)
- [`train_teacher.py`](src/train_teacher.py)
- [`distil_student.py`](src/distil_student.py)
- [`evaluate_student.py`](src/evaluate_student.py)
- [`optimize_model.py`](src/optimize_model.py)
- [`run_pipeline.py`](src/run_pipeline.py)

## Getting Started

### Prerequisites

- Python 3.10+
- Linux, macOS, or Windows with WSL2
- enough disk for model downloads and intermediate artifacts
- GPU recommended for training workloads

### Clone

```bash
git clone https://github.com/734ai/medical-qwen-v2.git
cd medical-qwen-v2
```

### Setup

```bash
chmod +x setup.sh
./setup.sh
```

### Validate the Environment

```bash
pytest tests -v
```

### Run the Pipeline

Quick validation run:

```bash
./run_all_steps.sh quick
```

Full run:

```bash
./run_all_steps.sh
```

## Example Usage

### Inference Example

```bash
python examples/inference_example.py \
  --text "Patient presents with fever, cough, and shortness of breath."
```

### Optimization

```bash
python src/optimize_model.py --optimization quantize
python src/optimize_model.py --optimization onnx
python src/optimize_model.py --optimization benchmark --benchmark-samples 1000
```

### Python Import Surface

```python
from src import NTMMConfig

config = NTMMConfig()
print(config)
```

## Documentation Map

- product walkthrough: [`QUICKSTART.md`](QUICKSTART.md)
- feature inventory: [`FEATURES.md`](FEATURES.md)
- deployment guidance: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- architecture details: [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md)
- security policy: [`SECURITY.md`](SECURITY.md)
- contribution guide: [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Quality, Governance, and Release Readiness

This repository includes several signals that make it suitable for public engineering review and internal platform adoption:

- versioned Python package metadata
- automated bootstrap and end-to-end run scripts
- targeted tests in the repository
- code of conduct, license, security policy, and changelog
- model-card support for downstream release documentation

For production teams, the recommended next steps are:

1. wire the pipeline into CI with deterministic test and lint jobs
2. externalize runtime configuration and secrets management
3. publish signed model artifacts separately from source control
4. add benchmark baselines for target hardware tiers

## Security and Clinical Use Notice

This repository is intended for research, engineering, and controlled product development. It is not presented as a medical device, clinical decision system, or substitute for licensed medical judgment.

Before any real-world healthcare deployment, teams should complete:

- data governance and access reviews
- privacy and compliance review
- domain validation with qualified medical stakeholders
- model risk assessment and monitoring design

## Contributing

Contributions are welcome through pull requests and issue reports. Start with [`CONTRIBUTING.md`](CONTRIBUTING.md) and review [`SECURITY.md`](SECURITY.md) before reporting sensitive issues.

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).
