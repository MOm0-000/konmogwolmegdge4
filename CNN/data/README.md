# Data
本学生包已经提供转换后的 `train.json`、`test.json` 和 `relation2id.txt`，可以直接运行实验。
下面保留原材料的数据转换说明，只有自行取得原始数据并需要重新转换时才使用；正常实验无需执行 `preprocess.py`。

1. Download raw data and decompress it into `data` folder.
2. Run the following commands to convert the raw data to the specified format.
```shell
python preprocess.py
```
3. The conversion results are `train.json` and `test.json`.
4. In addition, create a file `relation2id.txt`.
