# Project 4 · NumPy 多模态图文检索

完成版使用 P1 已通过验证的图像编码器，补齐 P4 的文本编码、余弦相似度和对称 CLIP 损失。使用课程完整图文权重进行本地推理。

## 环境与运行

需要 Python 3.9 或更新版本、NumPy 与 Pillow。验证环境为 Python 3.14.6 / NumPy 2.4.6 / Pillow 12.3.0。无需 GPU，运行过程使用本地文件。在本 README 所在目录打开终端。

```powershell
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --interactive
python -B test.py --text "a panda" --output results
```

交互模式输入文字或图片路径，输入 q 退出。可以用 text: 或 image: 前缀明确输入类型。test.py 的命令行检索默认返回 Top-1，输出图片路径或 caption 和 headline，--output 同时导出匹配图片、文字和 JSON。

## 当前结果

- 预处理 token 与教师参考完全一致。
- 图像和文本编码均通过 FP32 参考比较，十个精选检索案例通过 10/10。
- 图像最大绝对误差 3.576279e-7，文本最大绝对误差 2.626330e-7。
- 对称 CLIP loss 为 1.2921942248535493e-5。
- a panda 查询返回第 8 条，余弦相似度 0.713279。
- 熊猫图查询返回第 8 条完整文本，余弦相似度 0.811886。

实际日志在 results/check.txt、results/retrieval.txt，详细测量结果在 results/metrics.json，独立损失检查在 results/verification.json。测试图库有十个候选，测试结果对应这十个案例。

## 实现范围

| 练习 | 实现位置 | 内容 |
| --- | --- | --- |
| TODO-01 至 TODO-06 | image_encoder.py、helpers.py | 复用本人 P1 完成版的 Patch、Attention、Transformer 和图像归一化 |
| TODO-07 | text_encoder.py | 因果 Transformer、首个 EOT 池化、投影和单位化 |
| TODO-08 | clip.py / similarity | 图像矩阵乘文本矩阵转置 |
| TODO-09 | clip.py / contrastive_loss | 温度缩放、逐行稳定化、两个方向的交叉熵平均 |

四个文本步骤及七个 CLIP 步骤保留英文 Step 注释。预处理、测试入口、模型权重和教师参考文件与课程包一致。参考数组只在测试中读取，编码器根据权重计算特征。

## 模型与目录

openclip.npz、全部 Python 模块、requirements.txt 应放在同一目录，demo_data 子目录整体保留。本目录已附课程完整权重约 613 MB、十张演示图片与参考文件。根 data.csv 保留 20,000 条元数据，实际本地图像库为十张。

源码压缩包排除了 openclip.npz。使用压缩包时，请把课程原包的完整 openclip.npz 复制到 本 README 所在目录，再运行检查。保留完整图文权重，使用 P1 的权重会缺失文本参数。

report/Project4-Report.pdf 为直接排版的实验报告，report/report.html 为对应可编辑源码。README-course.md、CHECKS.json、SOURCE-MANIFEST.json 来自课程学生包，后两者记录发放时状态；当前完成结果请看 results/。源码仓库为 [https://github.com/xizixuan0103/project4-multimodal-retrieval](https://github.com/xizixuan0103/project4-multimodal-retrieval)，提交标签为 v1.0.0。

## 文件与素材来源

图像编码器复用已完成的 P1，文本与损失按 P4 Step 实现，开发和报告整理使用 AI 辅助。课程权重、图片、文本与参考数据由教学材料提供，图片和文章的来源链接保留在 demo_data/cases.json。原始发放说明见 README-course.md。

## 提交材料

[实验报告 PDF](report/Project4-Report.pdf) · [可编辑报告源码](report/report.html)

先从课程原包获取 openclip.npz，再按上方步骤运行。课程权重保存在完整本地目录中。
