# 山野之间 · 多模态图文检索

Final 综合项目。输入英文文字找图片，上传照片找已有文字描述，网页展示 Top-K、余弦分数和 Matplotlib 柱状图。模型沿用本人完成的 NumPy OpenCLIP，网页使用课程 Final 课件指定的 FastAPI 和 Uvicorn。

## 启动

本机完整目录已附 openclip.npz。双击 start.cmd，首次运行会创建 .venv、安装 requirements.txt，然后打开 <http://127.0.0.1:8766/>。保留启动窗口，按 Ctrl+C 关闭。依赖安装完成后可在本地离线运行。

源码压缩包排除了约 613 MB 的 openclip.npz。使用压缩包时，将课程 P4 完整图文权重复制到 README 所在目录。P1 的图像专用权重不能替代 P4 的完整权重。

手动启动时，在本 README 所在目录打开 PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe launch.py
```

Python 3.10 以上。FastAPI、Uvicorn、NumPy、Pillow、python-multipart 和 Matplotlib 为运行依赖。默认 CPU 执行，单个服务进程，BLAS 线程数为 4。不要启用多个 Uvicorn worker 同时修改同一份图库。

## 使用

- 文字找图。在英文描述中输入 a panda，选择课程样例，开始检索。
- 图片找描述。选择本地 JPG、PNG、WebP 照片，选择候选图库，开始检索。结果返回数据库中存储的文字。
- 旅行照片。输入 a snowy ski resort at night 可检索阿勒泰照片，输入 a rocky cliff by the sea 可检索三亚照片。
- 返回数量可以选 Top 1、3、5、10。候选数量较少时返回所有候选。
- 图表横轴是原始图库行号，结果卡片按分数降序排列。最高分柱用深色显示，可下载图表。手机端可以左右滚动查看整张图。
- 管理图库中填写照片标题与英文描述，选择照片后添加并编码。保存成功即可在新增照片或全部图库中检索。
- 图片最大 15 MB，支持最多 4000 万像素。上传时按 EXIF 方向转正并重新保存为 JPEG，查询图片只作临时计算，查询结束移除临时文件。

模型主要使用英文文本，英文描述应准确概括照片内容。画面相近、候选数变化都可能影响排序。余弦分数与成功概率是不同的量。

## 图库与持久化

初始图文记录有 14 条，gallery/seed.json 保存图片文件名、标题、英文文本、分组、来源。前 10 条为课程原样例，后 4 条复制自本人的 P3 旅行博客封面。旅行标题来自原博客，英文描述按照片内容整理，可以在 seed.json 中修改后重启重建特征。

gallery/images 保存初始图像。data/images 保存通过页面新增的图像。首次启动生成 data/ 下的一组 JSON 与 NPZ，记录和特征的行序严格一致，向量各为 [N,512]。

每次添加图文记录，先写完整的新 JSON 和 NPZ 文件，再通过原子替换 current.json 发布新版本。进程内锁串行处理编码与提交。提交前出错时，旧记录和特征继续有效，未发布的上传图片会清理。旧版本文件保留，便于备份。

重启时核对模型、种子记录及图片的 SHA-256，相同则加载已有特征。模型或图片变化时重算特征。备份个人图库时一起复制 gallery/ 和 data/，请保留原始照片。data/ 默认不会进入 Git 仓库。

测试在 work 下的独立目录运行。正式网站初始为 14 条，不含自动化测试新增记录。

## 项目整合

| 原项目 | 本项目使用方式 |
| --- | --- |
| P1 | 原 NumPy 图像编码器、LayerNorm、GELU、多头注意力及残差 |
| P2 | 沿用 Agg 后台绘图、坐标轴和颜色标注方法，新增余弦分数柱状图 |
| P3 | 复用旅行照片、雪山视觉方向及网页上传交互经验 |
| P4 | 原文本编码器、CLIP 相似度、排序，完整图文权重及数值检查 |

app.py 负责页面、表单文件接收和 API，retrieval.py 负责模型及查询，gallery_store.py 保存一致的图库版本，visualization.py 绘图，static/ 为前端。P3 的 Django 博客保留为独立作业。

## 检查与材料

```powershell
.\.venv\Scripts\python.exe -B test.py --check
```

该命令运行 P4 的教师参考与十案例检查。浏览器实际测试结果在 results/browser-checks.json，缓存重载和失败提交检查在 results/storage-checks.json，模型检查日志在 results/model-check.txt。

screenshots/ 为实际界面截图。report/ 为直接排版 PDF 和可编辑 HTML 报告。报告中个人贡献标红，包含架构、数据库、实际检索与验证结果。

本服务默认仅监听本机地址，适用于课程展示。网页管理入口供本机使用。将来如需公网运行，应先增加用户认证与相应部署配置。

## 来源

模型与前十条记录来自课程 P4 学生包，原始来源链接保留在 demo_data/cases.json 与 gallery/seed.json。四张旅行照片和雪山背景由 Xi Zixuan 提供。英文检索描述、应用开发和报告整理使用 AI 辅助。

FastAPI 的表单与文件接收参考官方文档 <https://fastapi.tiangolo.com/tutorial/request-forms-and-files/>。报告版式参考 <https://github.com/ChaoFan996/Experiment-Report-Template-SZU>。

## 提交版本

公有仓库 <https://github.com/xizixuan0103/final-multimodal-retrieval>，版本标签 v1.0.0。报告在 [report/Final-Report.pdf](report/Final-Report.pdf)，本地实测环境见 results/tested-environment.txt。
