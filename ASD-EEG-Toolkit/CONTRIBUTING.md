# 贡献指南 / Contributing

1. 请按[安装说明](docs/installation.md)配置环境，用合成数据重现问题。请勿附上被试标识、原始记录、真实特征表或含本地路径的日志。
2. 算法改动请注明参数、随机种子及受影响的实验。保持训练折和测试折的被试互斥。
3. 在项目根目录执行 `python -m unittest discover -s tests -v`，并为新增行为补充测试。

Use synthetic examples in bug reports. Omit participant identifiers, recordings, real feature tables and private paths. Document parameter changes and seeds, preserve subject separation, and include regression tests. Check licensing and authorship before any public release.
