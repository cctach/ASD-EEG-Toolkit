# 安装 / Installation

从 `ASD-EEG-Toolkit` 根目录运行。建议使用 Python 3.12，项目配置要求 Python 3.10 或更高版本。依赖见 [requirements.txt](../requirements.txt)。

## 已有依赖 / Use an existing environment

若当前 Python 已有全部依赖，在当前 PowerShell 窗口设置源码路径即可。设置只在本次终端会话内生效。

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m unittest discover -s tests -v
python examples/synthetic_eeg_demo.py
```

## 独立安装 / Isolated installation

以下命令在副本内新建环境。无需激活，后续命令中的 `python` 可替换为 `.\.venv\Scripts\python.exe`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe examples/synthetic_eeg_demo.py
```

Run the commands from the toolkit root. Use the first option when dependencies are available. The second option creates a separate environment and installs the package in editable mode. Run experiments from the source checkout.
