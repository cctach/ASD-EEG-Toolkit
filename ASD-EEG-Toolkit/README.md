# ASD-EEG-Toolkit

用于 ASD / TD 脑电研究的 Python 工具包。支持从原始 EEG 提取分段特征，再按被试分组比较三种分类方法。仅供科研，不能据此作临床诊断。

A Python toolkit for EEG feature extraction and subject-grouped ASD/TD research. The example uses synthetic signals. Its scores have no clinical meaning.

## 快速开始 / Quick start

在本目录的 PowerShell 中执行以下命令。已有依赖时，可跳过安装，使用[免安装方式](docs/installation.md)。

```powershell
python -m pip install -e .
python examples/synthetic_eeg_demo.py
python -m unittest discover -s tests -v
```

| 任务 / Task | 入口 / Entry point |
| --- | --- |
| 预处理与特征提取 | `python -m asd_eeg.preprocessing --help` |
| mRMR + RBF-SVM | [run_mrmr_svm.py](experiments/run_mrmr_svm.py) |
| mRMR + 粒球分类 | [run_granular_ball.py](experiments/run_granular_ball.py) |
| mRMR + 核空间粒球特征选择 + SVM | [run_kernel_granular_ball.py](experiments/run_kernel_granular_ball.py) |

[安装 / Installation](docs/installation.md) · [运行 / Usage](docs/usage.md) · [方法 / Methods](docs/methodology.md) · [贡献 / Contributing](CONTRIBUTING.md)

## 版本范围 / Scope

本副本只收录三个主实验及其公共模块。修正前的粒球脚本、未完成的加权 SVM 分支、原始数据、旧结果及环境文件均未纳入。测试和演示不需要真实数据。

Only the three main experiments are included. Keep data and derived results private. The [license notice](LICENSE) and [citation metadata](CITATION.cff) are pending confirmation before release.
