# Contributing to Adaptive Quantization Toolkit

Thank you for your interest in contributing to the Adaptive Quantization Toolkit! This document provides guidelines and information for contributors.

## Getting Started

### Development Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/adaptive-quant-toolkit.git
cd adaptive-quant-toolkit
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install in development mode:
```bash
pip install -e ".[dev]"
```

4. Run tests to verify setup:
```bash
pytest tests/ -v
```

## Code Style

We follow these coding standards:

- **Black** for code formatting (line length: 100)
- **isort** for import sorting
- **flake8** for linting
- **mypy** for type checking

Before submitting, run:
```bash
black aqt/
isort aqt/
flake8 aqt/
mypy aqt/
```

## Project Structure

```
adaptive-quant-toolkit/
├── aqt/
│   ├── core/           # Core modules (classifier, advisor, router)
│   ├── data/           # Data selection modules (ACDM, task matcher, mixer)
│   ├── algorithms/     # Quantization algorithms (AWQ, GPTQ)
│   └── utils/          # Utility functions
├── configs/            # Configuration files
├── examples/           # Usage examples
├── tests/              # Test files
└── docs/               # Documentation
```

## Making Changes

### Branch Naming

- `feature/` - New features
- `fix/` - Bug fixes
- `docs/` - Documentation updates
- `refactor/` - Code refactoring
- `test/` - Test additions/updates

### Commit Messages

Follow conventional commits:
```
type(scope): description

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Examples:
```
feat(acdm): add caching for computed centroids
fix(gptq): correct group size handling for per-channel mode
docs(readme): update installation instructions
```

## Pull Request Process

1. Create a branch from `main`
2. Make your changes
3. Add/update tests as needed
4. Update documentation if needed
5. Run the test suite
6. Submit PR with clear description

### PR Checklist

- [ ] Code follows project style guidelines
- [ ] Tests pass locally
- [ ] New features have tests
- [ ] Documentation updated
- [ ] Commit messages follow conventions

## Testing

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_core.py -v

# Run with coverage
pytest tests/ --cov=aqt --cov-report=html
```

### Writing Tests

- Place tests in `tests/` directory
- Name test files as `test_*.py`
- Use pytest fixtures for setup
- Mock external dependencies (models, datasets)

Example:
```python
def test_classifier_code_model():
    from aqt.core.classifier import ModelClassifier, ModelType
    
    classifier = ModelClassifier()
    result = classifier.classify("deepseek-coder-6.7b")
    
    assert result.model_type == ModelType.DOMAIN
```

## Adding New Features

### New Quantization Algorithm

1. Create module in `aqt/algorithms/`
2. Implement the algorithm class
3. Add to `aqt/algorithms/__init__.py`
4. Update `aqt/main.py` to support new algorithm
5. Add tests in `tests/`
6. Add documentation

### New Data Selection Method

1. Create module in `aqt/data/`
2. Implement the selector class
3. Add to `aqt/data/__init__.py`
4. Update router if needed
5. Add tests and documentation

## Reporting Issues

### Bug Reports

Include:
- Python version
- Package versions (`pip freeze`)
- Minimal reproduction code
- Expected vs actual behavior
- Error messages/tracebacks

### Feature Requests

Include:
- Use case description
- Proposed solution
- Alternatives considered

## Questions?

- Open a GitHub issue for questions
- Check existing issues first
- Tag with `question` label

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.

Thank you for contributing! 🎉
