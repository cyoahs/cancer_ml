# 结直肠癌 H&E 图块预测 MSI-H：可复现实验

本工程依据项目申请书中的机器学习任务，实际执行“从结直肠癌 H&E
病理图像预测患者级 MSI 状态”。实验采用 Kather 团队公开的
TCGA-CRC-DX 图块与预定义患者级 TRAIN/TEST，并比较：

1. 冻结 ImageNet Inception-v3 特征 + 患者内切片等权均值池化逻辑回归；
2. 冻结 ImageNet Inception-v3 特征 + 门控注意力多实例学习（MIL，主模型）。

这是公开数据上的独立再分析与方法扩展，不是 Kather 2019 ResNet18
图块分类器的严格复现。

## 数据

- 数据记录：<https://zenodo.org/records/3832231>
- DOI：`10.5281/zenodo.3832231`
- 许可：CC BY 4.0
- 图像：人工圈定肿瘤区，512×512 px，0.5 µm/px，Macenko 标准化
- 标签：`MSIH = MSI-H`；`NonMSIH = MSS + MSI-L`
- 划分：发布者预定义患者级 TRAIN/TEST，训练图块经过欠采样平衡

| 文件 | 精确大小（byte） | MD5 |
|---|---:|---|
| `TRAIN.zip` | 1,279,103,781 | `b93b040fb6057b91f0524dd71a73273e` |
| `TEST.zip` | 2,084,051,578 | `cf2f738a256da1a9353decb79663ebba` |

## 环境

本次运行环境为 Python 3.11.4、PyTorch 2.0.1+cu118、
torchvision 0.15.2+cu118、RTX 3060 12 GB。安装等价依赖：

```powershell
python -m pip install -r requirements.txt
```

## 运行

以下命令均在仓库根目录执行。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$env:TORCH_HOME = "$PWD\.cache\torch"

python -m crc_msi extract `
  --train-zip data\raw\TRAIN.zip `
  --test-zip data\raw\TEST.zip `
  --output data\tiles

python -m crc_msi index `
  --tiles data\tiles `
  --manifest data\manifests\tiles.csv `
  --summary data\manifests\dataset_summary.json

python -m crc_msi features `
  --manifest data\manifests\tiles.csv `
  --output data\features\inception_v3 `
  --device cuda `
  --batch-size 32 `
  --workers 4 `
  --seed 20260725

python -m crc_msi train `
  --features data\features\inception_v3 `
  --output artifacts\tcga_crc_msi `
  --device cuda `
  --folds 5 `
  --seed 20260725 `
  --bootstrap 2000 `
  --target-sensitivity 0.95 `
  --mil-epochs 50 `
  --mil-patience 8 `
  --max-instances 512
```

## 严格隔离的统计协议

程序在实验开始时，以固定随机种子从原 TRAIN 内按类别留出 20% 患者作为
独立校准集。剩余建模患者执行嵌套患者级交叉验证，外折 OOF 只用于报告建模
性能，内折只选择训练轮数。最终模型也只在建模患者上拟合。

同一个最终模型随后预测校准集和预定义 TEST。Platt 参数及 95% 灵敏度工作点
只在校准集确定，再原样应用 TEST；TEST 不参与训练、调参、校准或阈值选择。
MIL 训练和推理预设相同的 512 实例上限：仅当患者 bag 超过 512 个图块时，
患者预测才采用 5 次确定性 capped-bag 子采样平均；若 bag 不超过 512（本次
真实索引每患者最多 500 个图块），每次均使用同一完整 bag，5 次重复结果
相同，数值上等价于一次完整 bag 推理。

## 输出

主要输出位于 `artifacts/tcga_crc_msi/`：

- `development_split.csv`：原 TRAIN 中 modeling/calibration 患者角色；
- `REPORT.md`：中文实验报告；
- `experiment_results.json`：完整结构化结果与运行元数据；
- `paired_model_comparison.json`：两模型患者级配对 bootstrap；
- 每个模型的 `patient_predictions.csv`：清楚标注 `modeling_oof`、
  `calibration_holdout` 和 `predefined_test`；
- 每个模型的外折清单、模型权重、ROC/PR/校准图；
- MIL 高注意力图块清单（仅作探索性质控）。

测试集校准截距/斜率遇到单类别、无预测变化、不收敛或（准）完全分离时，
结构化结果会记录 `status=not_estimable` 与原因，数值字段为 JSON `null`。

## 测试

```powershell
python -m unittest discover -s tests -v
python -m crc_msi smoke --output artifacts\smoke
```

smoke 固定使用 90% 灵敏度目标以缩短合成测试，并在报告和元数据中明确标记
`synthetic_smoke_test`；其数字不是真实实验结果。

## 解释边界

公开图块已由原作者人工圈定肿瘤区域并标准化颜色，因此结果不能代表
原始 WSI 自动肿瘤检测、跨医院染色/扫描仪泛化或本院外部临床验证。
模型不能替代 MMR-IHC、MSI-PCR 或 NGS，也不能从 MSI 概率直接推断
免疫治疗疗效、免疫逃逸机制或生存获益。注意力权重不是病灶真值或因果解释。

## 主要参考

- Kather JN, et al. *Nature Medicine*. 2019.
  DOI: `10.1038/s41591-019-0462-y`.
- Ilse M, et al. Attention-based Deep Multiple Instance Learning. ICML 2018.
- Macenko M, et al. ISBI 2009. DOI: `10.1109/ISBI.2009.5193250`.
