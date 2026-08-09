# 结直肠癌 H&E 图块预测 MSI-H：可复现实验

本工程依据项目申请书中的机器学习任务，实际执行“从结直肠癌 H&E
病理图像预测患者级 MSI 状态”。实验采用 Kather 团队公开的
TCGA-CRC-DX 图块与预定义患者级训练/测试划分，并比较：

1. 冻结 ImageNet Inception-v3 特征 + 患者内切片等权均值池化逻辑回归；
2. 冻结 ImageNet Inception-v3 特征 + 门控注意力多实例学习（MIL，主模型）。

这是一项基于公开数据的独立再分析与方法扩展，不是 Kather 2019
ResNet18 图块分类器的严格复现。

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
  --batch-size 48 `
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

训练协议使用患者级嵌套交叉拟合：每个外折只生成一次 OOF 预测，
内折负责选择训练轮数；随后用外折全部训练患者按固定轮数重训。
开发集 OOF 概率用于 Platt 校准及 95% 灵敏度阈值选择，预定义测试集
不参与调参、校准或阈值选择。MIL 训练和推理均使用相同的 512
实例上限，推理为 5 次确定性子采样平均。

## 输出

主要输出位于 `artifacts/tcga_crc_msi/`：

- `REPORT.md`：中文实验报告；
- `experiment_results.json`：完整结构化结果与运行元数据；
- `paired_model_comparison.json`：两模型患者级配对 bootstrap；
- 每个模型的 `patient_predictions.csv`、外折清单、模型权重、
  ROC/PR/校准图；
- MIL 的高注意力图块清单（仅作探索性质控）。

## 测试

```powershell
python -m unittest discover -s tests -v
python -m crc_msi smoke --output artifacts\smoke
```

## 解释边界

公开图块已由原作者人工圈定肿瘤区域并标准化颜色，因此结果不能代表
原始 WSI 自动肿瘤检测、跨医院染色/扫描仪泛化或本院外部临床验证。
模型不能替代 MMR-IHC、MSI-PCR 或 NGS，也不能从 MSI 概率直接推断
免疫治疗疗效、免疫逃逸机制或生存获益。注意力权重不是病灶真值或
因果解释。

## 主要参考

- Kather JN, et al. *Nature Medicine*. 2019.
  DOI: `10.1038/s41591-019-0462-y`.
- Ilse M, et al. Attention-based Deep Multiple Instance Learning.
  ICML 2018.
- Macenko M, et al. ISBI 2009.
  DOI: `10.1109/ISBI.2009.5193250`.
