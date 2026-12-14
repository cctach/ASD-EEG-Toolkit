# 运行实验 / Usage

先按[安装说明](installation.md)配置 Python。以下命令均从工具包根目录执行。

## 1. 从记录生成特征 / Extract features

将示例路径换成有权使用的本地目录。输入可按 `ASD GROUP`、`TD GROUP` 分组，或使用 BIDS 的 `participants.tsv`。输出放在输入目录之外，以免再次扫描时读入生成的 CSV。

```powershell
python -m asd_eeg.preprocessing --input "D:\EEG\Data" --output .\features
```

支持 EDF、BDF、BrainVision VHDR、EEGLAB SET、FIF 和 CSV。CSV 每列一个通道，默认单位 µV、采样率 256 Hz。若有时间列，使用 `--time-column time` 指定列名。BIDS 可指定 `--participants-label-column diagnosis`。

先查看 `features/processing_log.csv` 中各文件的状态和有效分段数，再核对 `epoch_features.csv` 的 `subject` 与 `group`。同一被试的所有记录必须使用同一编号，不同被试不可重名。已有分段特征表时可以直接进行下一步。

## 2. 三个实验 / Run classifiers

```powershell
$f = ".\features\epoch_features.csv"
python experiments/run_mrmr_svm.py --features $f --output .\results\svm --n-features 50
python experiments/run_granular_ball.py --features $f --output .\results\gb --n-features 50 --n-jobs 1
python experiments/run_kernel_granular_ball.py --features $f --output .\results\kernel --mrmr-features 100
```

各入口可用 `--help` 查看参数。默认外层 5 折、内层 3 折。请确保各训练折和验证折均包含两类被试。Windows 下粒球分类默认单进程，若路径过长，可用 `--cache-dir` 指定新的短路径。

## 3. 检查输出 / Inspect results

- `overall_metrics.csv` 中 `level=subject` 是被试级汇总，`level=epoch` 是分段级汇总。
- `fold_metrics.csv`、`selected_features.csv` 和 `run_config.json` 用于复查每折表现、入选特征和参数。
- `subject_predictions.csv`、`epoch_predictions.csv` 含被试信息，应和源数据一样保密。更换实验时请使用新输出目录，避免覆盖上一次结果。

Use an input folder with group subdirectories or BIDS labels. Verify the log and subject IDs before training. Each subject must have one consistent label. Use separate output folders, report subject-level metrics, and keep all participant-level files private.
