# Dreamer 风格 RSSM 世界模型

本工程使用连续对角高斯 RSSM，研究给定历史观测及未来自车运动条件的场景预测。不包含完整 Dreamer 的 actor、critic、奖励或 continuation 预测。

## 观测与状态

图像 CNN 输出 64 维特征，Gaussian token MLP 和 masked mean 输出 48 维特征，拼接归一化速度为 113 维观测。确定性 h=256，随机 z=64；历史 4 帧，未来 8 帧（约 0.83 秒）。构造器保留旧默认值，以便读取已有检查点，正式训练参数由配置指定。

默认空间 V2 版本的历史过滤读取前一 z、历史加速度、偏航率、dt 和速度。历史动作只有 history−1 个，切片严格止于最后观测帧之前的转移；第一帧未知控制置零。旧解码器配置保持零历史控制，兼容原实验。未来控制特征为 `[a/5, yaw_rate, dt, speed/20]`。先验 p(z|h) 与后验 q(z|h,o) 均为 MLP，标准差为 softplus(raw)+0.1。训练重参数采样；推理仅从先验生成，`sample=False` 使用均值进行诊断。

## 空间运动解码器

此前全局特征反卷积残差头几乎退化为保持末帧。新解码器额外保留最后两张观测图像，结合潜状态与累计运动，预测相对最后观测图像的采样位移和外观残差。

1. hidden+4 维条件经 MLP 投影为 16 维并平铺，与两帧 RGB 拼接为 22 通道。
2. 卷积编码通道 32→48→64，后两层 stride=2；解码两次双线性上采样，输出 5 通道。
3. 2 通道位移经 tanh 限为水平 ±24、垂直 ±8 像素；`grid_sample` 使用反向采样、border 填充、align_corners=True。
4. 3 通道外观残差幅度限为 0.1，RGB 裁剪至 [0,1]；末层零初始化，从恒等映射开始。

累计条件为 `[Σspeed·dt/10, Σa·dt/5, Σyaw_rate·dt, Σdt]`。每个未来时刻直接重采样同一锚点，避免递归采样模糊。该模块是学习图像运动补偿，不能保证正确生成出视野、遮挡后出现的内容；也未显式建模物体身份。

Gaussian 头将状态、16 维槽位 embedding 和解析运动后的 16 维几何先验拼接，经 96 隐藏维 MLP 输出 16 属性及 1 个 mask logit。自车头 hidden→32→3，叠加解析运动，新配置末层零初始化。RGB 与几何独立解码，没有通过可微 Gaussian 渲染保证一致。

## 训练与模型选择

```text
L_rec = L_rgb_L1 + 2 L_geometry + 0.2 L_attributes + 0.05 L_mask + 0.1 L_ego
L_total = L_rec_posterior + L_rec_prior
          + 2 (MSE_rgb_posterior + MSE_rgb_prior) + 0.01 L_balanced_KL
          + 0.05 (L_flow_posterior + L_flow_prior)
```

新配置显式从历史独立执行先验开环 rollout，并对该路径直接监督。V2 的位移正则为一阶差分绝对值均值、二阶差分绝对值均值，加上 5×relu(0.1−det(J)) 的均值；J 为像素逆采样映射的局部 Jacobian。它减少局部折叠，但不能保证全局可逆或遮挡正确。

KL 动力学项固定后验，表征项固定先验，权重 0.8/0.2；潜变量维度求和后应用 free nats=1。旧基线仍由显式 legacy 配置复现，不与新模型权重混用。

验证固定随机种子，按公共联合重建损失选择 best.pt；训练目标中的附加 MSE 和 KL 不进入该选择指标。`scripts/diagnose_prediction.py` 在完整验证集比较先验均值、读取未来的后验诊断和末帧保持。后验诊断不得作为预测成绩。偏航率扰动仅测响应，不证明反事实准确性。

## 数据与评估边界

KITTI 20 条日志按 train/val/test=16/2/2 划分，7,915 帧，stride=1。缓存只读当前及历史图像，尺度由同一时刻 stereo 锚定；失败几何明确无效，不做未来插值。动作来自运动差分，不是实际执行器命令。DGGT 标签不是独立几何真值。既有测试日志已经用于诊断旧模型，后续结果必须标记为已知日志诊断，不作为新的盲测或跨数据集泛化证据。

`CUDA_VISIBLE_DEVICES` 必须只包含一张卡，缓存与训练串行运行。训练、验证诊断和动图脚本默认限制分配器预算为单卡 15%，不代表预留显存。全量缓存已完成，见 [缓存清单](DGGT_CACHE_MANIFEST.json)。结果见 [空间模型实验](SPATIAL_RESULTS.md)。

## 参考

[PlaNet 原论文](https://proceedings.mlr.press/v97/hafner19a.html)；[Dreamer 原论文](https://arxiv.org/abs/1912.01603)。这是面向行车预测的 RSSM 适配，未声称完整复现论文系统。
