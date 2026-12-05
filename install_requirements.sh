#!/usr/bin/env bash
# Setup script for Debian/Ubuntu-based Linux distributions.
set -e

echo "Installing Python 3, pip, and Tkinter..."
sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-tk

echo "Installing Python libraries..."
pip3 install -r requirements.txt

echo "Done. Run the app with: python3 app.py"
