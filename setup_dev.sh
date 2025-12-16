#!/bin/bash
#
# Development setup script for robot-learning-framework
# This script installs the project and its dependencies in editable mode
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==========================================="
echo "Robot Learning Framework - Dev Setup"
echo "==========================================="
echo ""

# Install lerobot in editable mode first
echo "Installing lerobot (editable mode)..."
pip install -e "${SCRIPT_DIR}/third_parts/lerobot"

# Install the main project in editable mode
echo ""
echo "Installing robot-learning-framework (editable mode)..."
pip install -e "${SCRIPT_DIR}"

echo ""
echo "==========================================="
echo "✓ Development setup completed!"
echo "==========================================="
echo ""
echo "Both lerobot and robot-learning-framework are installed in editable mode."
echo "Changes to source code will take effect immediately without reinstalling."
echo ""
