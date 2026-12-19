# 山野之间：多模态图文检索系统

深圳大学 Python 程序设计，Project 4 / Final Project。席梓轩，人工智能专业，指导教师樊超。

[实验报告 PDF](report/Final-Report.pdf) · [演示说明](面试演示.md) · [提交版本 v2.1.2](https://github.com/xizixuan0103/final-multimodal-retrieval/tree/v2.1.2)

同一套 NumPy OpenCLIP 模型同时支持命令行和 FastAPI 网页。输入英文找图片，上传图片查找图库已有的英文描述。网页返回前 K 个结果，并用 Matplotlib 显示每条候选记录的余弦分数。

![实际网站首页](screenshots/preview.png)

## 从 GitHub 复现

1. 下载本仓库并解压，使用 Python 3.10 或更新版本。实测环境见 [依赖记录](results/tested-environment.txt)。
2. 从课程 P4 学生包复制完整的 **openclip.npz** 到本仓库根目录，与 clip.py 同级。GitHub 和源码压缩包均不含该文件。P1 权重缺少文本参数。完整文件为 613,030,292 字节，SHA-256 为 `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`。
3. Windows 可双击 start.cmd 自动建环境、安装依赖并打开浏览器。也可以在仓库根目录逐行执行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B test.py --check
.\.venv\Scripts\python.exe -B verify_gallery.py
.\.venv\Scripts\python.exe launch.py
```

macOS 和 Linux 使用 python3 创建环境，随后将解释器路径换成 `.venv/bin/python`。依赖安装后，模型可在 CPU 上离线运行。访问 <http://127.0.0.1:8766/>，等待“模型就绪”。保持窗口开启，按 Ctrl+C 结束。仅供本机演示，图库写入使用单进程。

## 核对结果

- `test.py --check` 检查教师 FP32 参考、双向交叉熵与 5 个文搜图、5 个图搜文案例。预期输出 `Passed 10/10`。每次查询在 10 个候选中比较，结果仅适用于这组样例。
- `verify_gallery.py` 使用临时图库测试双向检索、全库检索、向量归一化、新增照片、重启读取和写入失败回退，结束后清理临时文件。对照 [模型日志](results/check.txt)、[误差与维度](results/metrics.json)、[浏览器记录](results/browser-checks.json) 和 [图库自测](results/gallery-check.txt)。
- 命令行在激活环境后执行 `python test.py --text "a panda"` 或 `python test.py --image gallery/images/course-08.jpg`。两者首位都是 08，分数约为 0.713279 和 0.811886。网页对上传图片重存 JPEG 后得到 0.811976。
- 在第 1 页输入 `a panda`，第 2 页的第 08 行仍排第一。选择 Top 10 可看到全部 10 条候选的排名。
- [报告对照实验](results/pairing-check.json) 固定第 08 行，交叉比较原图、网页重存图与短语、完整描述。再用 10 对图文分别计算原始配对、仅交换 05 与 08 的图注、图文同时交换时的双向损失。

## 模型实现与原始练习

| 练习 | 入口 | 本人实现与复用 |
| --- | --- | --- |
| 01–06 | [图像编码](image_encoder.py) | 沿用 P1 的图像分块、多头注意力、残差与图像特征归一化 |
| 07 | [文本编码](text_encoder.py) | 12 层因果注意力，提取首个 EOT 的向量，投影后归一化 |
| 08 | [相似度](clip.py) | N 张图和 M 段文本通过 images @ texts.T 得到 N × M 分数矩阵 |
| 09 | [对称损失](clip.py) | 对配对样本缩放分数，按行减最大值，分别计算两个方向的交叉熵后取平均 |

模型文件中的 TODO 编号与 Step 注释保留课程题号，计算已实现。教师提供权重及参考数据，未重新训练。根目录 data.csv 有 20,000 条元数据，实际演示照片使用 demo_data 下的 10 条课程样本。[原始说明](README-course.md)、CHECKS.json 和 SOURCE-MANIFEST.json 记录课程发放时状态。当前版本的执行结果以 results/ 为准。

## 使用

- 文字找图。在英文描述中输入 a panda，选择课程样例，开始检索。
- 图片找描述。选择本地 JPG、PNG、WebP 照片，选择候选图库，开始检索。结果返回数据库中存储的文字。
- 首页每页 5 条。点击上下方的页码、上一页或下一页浏览 [第 1 页](screenshots/home.png) 和 [第 2 页](screenshots/gallery-page2.png)。检索后点击“返回图库”可回到原页。切换分组后回到第 1 页。
- 返回数量可以选 Top 1、3、5、10。候选数量较少时返回所有候选。
- 图表横轴是原始图库行号，结果卡片按分数降序排列。最高分柱用深色显示，可下载图表。手机端可以左右滚动查看整张图。
- 管理图库中填写照片标题与英文描述，选择照片后添加并编码。保存成功即可在新增照片或全部图库中检索。
- 图片最大 15 MB，支持最多 4000 万像素。上传时按 EXIF 方向转正并重新保存为 JPEG，查询图片只作临时计算，查询结束移除临时文件。

模型主要使用英文文本，英文描述应准确概括照片内容。画面相近、候选数变化都可能影响排序。余弦分数与成功概率是不同的量。

## 图库与持久化

初始图库仅包含教师提供的 10 对图文，首页背景复用第 05 张。gallery/seed.json 按原始顺序保存图片文件名、标题、英文文本、分组和来源。前端 previewGallery 只对当前分组的显示列表切片，后端始终对整个所选分组评分。新增记录会按顺序进入后续页面。

gallery/images 保存初始图像。data/images 保存通过页面新增的图像。首次启动生成 data/ 下的一组 JSON 与 NPZ，记录和特征的行序严格一致，向量各为 [N,512]。

每次添加图文记录，先写完整的新 JSON 和 NPZ 文件，再通过原子替换 current.json 发布新版本。进程内锁串行处理编码与提交。提交前出错时，旧记录和特征继续有效，未发布的上传图片会清理。旧版本文件保留，便于备份。

重启时核对模型、种子记录及图片的 SHA-256，相同则加载已有特征。模型或图片变化时重算特征。备份个人图库时一起复制 gallery/ 和 data/，请保留原始照片。data/ 默认不会进入 Git 仓库。

自动化测试使用独立的临时图库。正式网站初始为 10 条，不含自动化测试新增记录。

## 项目整合

| 原项目 | 本项目使用方式 |
| --- | --- |
| P1 | 原 NumPy 图像编码器、LayerNorm、GELU、多头注意力及残差 |
| P2 | 沿用 Agg 后台绘图、坐标轴和颜色标注方法，新增余弦分数柱状图 |
| P3 | 沿用网页表单与上传交互经验，独立实现图库浏览和分页 |
| P4 | 原文本编码器、CLIP 相似度、排序，完整图文权重及数值检查 |

app.py 负责页面、表单文件接收和 API，retrieval.py 负责模型及查询，gallery_store.py 保存一致的图库版本，visualization.py 绘图，static/ 为前端。P3 的 Django 博客保留为独立作业。

## 资料来源

课程提供模型权重与样例，原始图文链接见 [图库记录](gallery/seed.json)。课程图片及英文描述保留原始出处。代码开发与报告整理使用 AI 辅助。[实验报告可编辑源文件](report/report.html) 可在本地打开，打印时选择 A4 并启用背景图形。报告版式参考[深圳大学实验报告模板](https://github.com/ChaoFan996/Experiment-Report-Template-SZU)，文件上传接口参考 [FastAPI 文档](https://fastapi.tiangolo.com/tutorial/request-forms-and-files/)。
