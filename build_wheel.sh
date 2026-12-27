#!/bin/bash

set -e

echo "=========================================="
echo "Building TheMol wheel"
echo "=========================================="

rm -rf build/ dist/ *.egg-info/

PYTHON_VERSION=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null || echo "unknown")
CUDA_VERSION=$(python -c "import torch; print(torch.version.cuda.replace('.', ''))" 2>/dev/null || echo "cpu")

echo "Python version: ${PYTHON_VERSION}"
echo "PyTorch version: ${TORCH_VERSION}"
echo "CUDA version: ${CUDA_VERSION}"

pip install build wheel setuptools --upgrade
python -m build --wheel

WHEEL_FILE=$(ls dist/*.whl | head -1)
if [ -n "$WHEEL_FILE" ]; then
    NEW_NAME=$(echo "$WHEEL_FILE" | sed "s/themol-/themol-/" | sed "s/-py3/-cu${CUDA_VERSION}torch${TORCH_VERSION}-py${PYTHON_VERSION//.}/")
    echo ""
    echo "=========================================="
    echo "Build successful!"
    echo "Wheel file: ${WHEEL_FILE}"
    echo "=========================================="
    echo ""
    echo "To install:"
    echo "  pip install ${WHEEL_FILE}"
    echo ""
    echo "To upload to GitHub Releases:"
    echo "  gh release upload v0.1.0 ${WHEEL_FILE}"
fi
