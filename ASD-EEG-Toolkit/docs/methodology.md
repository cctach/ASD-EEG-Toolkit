# 方法 / Methods

## 信号与特征

[读取模块](../src/asd_eeg/data_loader.py)统一信号单位为伏特。[预处理](../src/asd_eeg/preprocessing.py)默认采用 1–45 Hz 带通，检测并尝试插值坏导联，执行 ICA、平均参考和 256 Hz 重采样。仅当陷波频率在保留频带内且低于奈奎斯特频率时才执行陷波。

按 4 秒无重叠窗口切段。[特征提取](../src/asd_eeg/feature_extraction.py)为每个通道计算 32 项特征，包括时域统计量、Hjorth 参数、排列熵、五频带功率、短时频谱统计量和谱熵。

## 三条分类流程

- **mRMR + SVM** 在训练折中做中位数填补、标准化及[特征选择](../src/asd_eeg/feature_selection.py)。mRMR 以互信息估计相关性，以绝对相关系数衡量冗余。[SVM](../src/asd_eeg/svm_classifier.py)使用 RBF 核及平衡类别权重，内层按被试划分，以分段级 ROC AUC 选择 C 和 gamma。
- **粒球分类** 在 mRMR 特征空间递归分球，依据纯度和样本数筛选粒球。决策分数为到 TD 和 ASD 两类粒球的最小归一化距离之差。
- **核空间粒球特征选择** 默认构造类别条件超球，按删除候选特征引起的结构质量变化排序，再用 SVM 分类。无法形成有效的两类正域时，按原流程回退至 mRMR + SVM。两种粒球实现见 [granular_ball.py](../src/asd_eeg/granular_ball.py)。

## 评价

外层按被试分组。同一被试的分段分数取平均后，以 0 为阈值生成被试预测。两种粒球实验在内层调参时采用被试级 AUC。比较方法前应核对数据版本、分折、随机种子和参数范围。[评价模块](../src/asd_eeg/evaluation.py)输出准确率、精确率、召回率、F1、AUC 和混淆矩阵。

The default pipeline extracts 32 features per channel from non-overlapping four-second epochs. The baseline tunes an RBF-SVM on epoch AUC with subject-grouped splits. The granular-ball methods tune on subject AUC. The direct classifier compares normalized distances, while the kernel selector ranks features for an SVM. Outer folds hold out subjects. Average epoch scores within each subject before interpreting the final metrics.
