# Phase 2：几何投影与条件预测诊断

本轮在固定的旧训练/验证日志上，完成质量筛选、投影解码器和两个从头训练的匹配消融。投影版本提高了数值指标，但固定窗口动图仍有孔洞、条纹和前景变形，**没有通过视觉验收，尚未正式采用**。新日期日志保持未评分。

## 协议

训练使用质量筛选后的15条日志、6,224帧、6,059个窗口；验证两条日志、416个窗口保持不变。原训练0093的运动一致性超出预先规定阈值，因此整条日志排除。此举同时改变场景暴露，不能孤立证明标签错误的因果影响。

所有试验仅使用一张物理GPU并串行执行；h=256、z=64、历史4帧、未来8帧、batch16、AdamW lr=0.0003、FP32、种子42、最多6000次更新。验证间隔200，连续8次无足够改善早停，累计时间上限1800秒。按联合验证重建损失选择检查点，表格为完整验证集的**先验均值**诊断；随机采样成绩单独保存在JSON，不能混用。预测时间约0.83秒，图像32×96。

完整协议：[一致栅格化试验](../configs/phase2_projective_area3_protocol.json)。所有检查点与原始日志保留在对应 `runs/` 目录，本报告的公开摘要包含检查点、数据及源报告SHA256。

## 完整验证结果

| 模型 | 先验PSNR ↑ dB | RGB L1 ↓ | 图像梯度L1 ↓ |
|---|---:|---:|---:|
| 保持末帧 | 14.2900 | 0.126011 | 0.088109 |
| 清洗后空间V2 | 17.1554 | 0.094638 | 0.070946 |
| DGGT投影与学习修复 | 17.8495 | 0.084019 | 0.064559 |
| 去几何特征及投影先验 | 17.0037 | 0.097601 | 0.069152 |
| 去未来运动条件 | 17.7101 | 0.085811 | 0.066265 |

投影版本相对清洗后V2高0.6941 dB，两条验证日志的L1均降低。三个投影变体的参数量均为756,313、训练预算一致。去几何后下降0.8459 dB，去未来运动后下降0.1394 dB；这是**单种子、组合模块**贡献证据，不能直接宣称DGGT信息的独立贡献或稳定的动作建模优势。历史运动及速度在未来运动消融中仍可见。

几何消融同时取消几何输入与物理先验，保留同容量的学习采样头。几何辅助目标变得更困难，联合验证损失也显著上升，因此不能跨变体用联合损失数值排名；各自按相同规则选点仍可能选择不同RGB折中。完整模型及两个消融均实际完成6000次更新，未将旧的部分训练计作结果。

![验证训练曲线与分步预测](experiments/phase2_projective/validation_curves.png)

左图仅供观察各自训练选择过程；右图为固定随机采样评估下各步PSNR，与表格的先验均值诊断分别记录。高度重叠窗口不是独立样本，不给出按窗口计算的显著性结论。固定种子也不保证GPU原子散射操作的位级一致。

## 固定窗口视觉检查

每条验证日志固定取中间窗口，不能按效果挑选。下列动图依次展示真值、静态DGGT投影、学习预测、保持末帧与偏航扰动；扰动列没有反事实真值。

![0013固定窗口](experiments/phase2_projective/projective_val_0.gif)

![0056固定窗口](experiments/phase2_projective/projective_val_1.gif)

静态插值深度和近似相机/车体配准会留下孔洞及遮挡误差。修复后的建筑边缘仍有条纹、散斑，前景车辆也有模糊或变形；残差采样场折叠率为零并不证明物理投影正确。因此数值通过不能替代视觉通过。

消融动图及逐日志元数据见[公开实验目录](experiments/phase2_projective/)。其“去几何”图明确标记末帧锚点，不将它误标为有效DGGT投影。

## 复现与证据

```bash
# 完成README中的原始数据与DGGT缓存准备后，首次创建训练质量视图。
PYTHONPATH=. python scripts/audit_motion_quality.py \
  --dataset data/processed/kitti_driving_dggt_full \
  --output runs/motion_audit.json \
  --view data/processed/kitti_driving_dggt_quality_v1

# 已有相同视图时跳过上一步；这里不重新下载或缓存DGGT。
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_phase2_study.py \
  --output runs/reproduce_baseline --stages v2
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/run_phase2_study.py \
  --output runs/reproduce_projective \
  --projection-samples 3 --normalize-visibility \
  --stages projective projective_no_geometry projective_no_future_motion

PYTHONPATH=. python scripts/summarize_phase2.py \
  --baseline runs/reproduce_baseline/v2 --study runs/reproduce_projective \
  --candidate projective --output runs/reproduce_projective/selection.json
```

`--visual-reviewed` 表示视觉检查已经通过；本轮不应添加。不同种子、数据或模型参数必须用新目录；续跑会拒绝配置不匹配。由`STOP`保存的阶段恢复前需要移除阶段及根目录中的STOP，使用完全一致的配置。当前试验已完成，无需重复启动。

- [机器可读摘要与哈希](experiments/phase2_projective/summary.json)
- 原始结果：`runs/phase2_projective_area3_20261203/`，本机与实验服务器各保留一份完整检查点、训练曲线和报告。
- 混合精度：原始数据单批FP16/BF16前向与反向均通过，梯度有限，未更新权重；记录在该目录的`precision_smoke.json`。这是数值冒烟检查，不代表混合精度训练收敛验证。

## 下一项有界试验及解释边界

匹配消融说明几何投影的数值贡献值得保留。下一候选使用两条图像采样路径：投影残差采样，以及较大范围的历史锚点采样；学习可信度在两者之间混合，缺失区域使用历史纹理。两条采样场都受相同权重的平均正则约束。它不包含无条件大幅图像重绘，也不保证真实生成遮挡后出现的内容。新候选按[预登记协议](../configs/phase2_hybrid_protocol.json)重新训练并进行相同视觉验收，不能提前视为有效修复。

现有验证全部为较高速、弱转弯，低速/大偏航分层为空；仅两条日志，不能代表城市复杂交通。未来条件来自OXTS运动差分，属于给定情景预测，不是实测执行器命令。几何成绩针对DGGT伪标签，不能代替真实占据或稠密三维精度；随机样本变化不证明校准。系统没有闭环策略、奖励或完整Dreamer强化学习。

新日期2011_09_30_drive_0016_sync共279帧，已完成同协议DGGT缓存，但只有在架构与自车策略冻结后才评分。它是KITTI内部日期/日志留出，不是跨数据集泛化；旧测试日志只能用于已知日志诊断。当前仍需完成候选验收、多种子确认和独立评估，项目持续开发尚未结束。


## 纹理补齐候选：进入复验，尚未正式采用

该候选在6000步后，完整旧验证先验均值PSNR为 **18.1057 dB**、RGB L1为 **0.081874**、梯度L1为 **0.063667**。两条日志PSNR分别16.1663/19.0172 dB，两个采样场折叠率均为零。相对清洗后V2高0.9503 dB、相对颜色填充投影版高0.2562 dB；这是单种子结果。

每条日志的中间窗口全部8步均与V2及颜色填充版逐帧比较：局部折叠减少，孔洞条纹减轻，未见相对V2新增的明显前景撕裂，达到原相对视觉标准下的**复验条件**。这不是绝对画质验收：车辆细节模糊、建筑标识内容错误、遮挡补全与车道线误差仍很明显。尤其0013日志的白色前景结构在较远步仍不正确，不能称为高保真未来生成。

![0013全部预测步对比](experiments/phase2_hybrid/val_0_all_steps.png)

![0056全部预测步对比](experiments/phase2_hybrid/val_1_all_steps.png)

[数值与训练来源](experiments/phase2_hybrid/summary.json)和[逐帧评审记录](experiments/phase2_hybrid/visual_review.json)公开保留。接下来按既定预算进行同容量的两个混合头消融，并用种子17/303分别与相同种子的V2配对确认。最终检查点预先固定种子42，保守使用解析自车运动；不从多个种子中择优。若配对改善或视觉条件未能复现，应报告失败，不放宽验收门槛。

确认完成、架构及自车策略冻结前，新日期数据仍不评分。当前进度不能作为完成多种子验证或独立泛化的结论。
