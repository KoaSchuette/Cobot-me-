# Cobot-me-

## Requirements
- Python 3.11

## Setup

1. Create a virtual environment:
```powershell
py -3.11 -m venv .venv
```
(Alternatively: `python3.11 -m venv .venv`)

2. Activate the virtual environment:
- PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
## Common commands
-Please run this to install pytorch to connect to your gpu
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 --trusted-host download.pytorch.org --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

then 
```powershell
pip install ultralytics
```
