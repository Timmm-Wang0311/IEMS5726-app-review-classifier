# App Review Classifier 项目规格

## 项目目标

给 App 开发团队一个分类入口，从英文商店评论中筛出值得跟进的 Bug 和功能请求。每条非空评论输出一个预测类别，供开发人员逐条查看和筛选。本文描述目前可供组内评审的版本。 [GitHub 开发分支](https://github.com/Timmm-Wang0311/IEMS5726-app-review-classifier/tree/wtc/lstm-training)

| 类别 | 含义 |
| --- | --- |
| `bug_report` | 描述崩溃、卡顿或功能异常 |
| `feature_request` | 希望新增功能或修改现有功能 |
| `user_experience` | 描述使用过程中的体验 |
| `rating` | 给出整体评价或评分 |

## 页面行为

- **Single review** 接受一条英文评论，点击 **Classify review** 后显示预测类别。页面内置 **App crash** 和 **Dark mode** 两条示例。
- **CSV batch** 接受 UTF-8 CSV。文件需要一个名为 `review` 的列，其他列可以保留。输出按输入记录的顺序展示，`review` 为空的记录标为 **Empty review**。页面支持按预测类别筛选，超过 25 条匹配记录时分页。
- 每条评论最多 10,000 个字符。每个 CSV 最多 5,000 条记录，大小上限为 5 MiB。格式错误或超限时，页面显示相应错误。

## 架构与接口

```mermaid
flowchart LR
    UI["浏览器"] -->|评论或 CSV| API["FastAPI"]
    Weights["TF-IDF + Logistic Regression 权重"] -->|启动时加载| API
    API -->|类别或批量结果| UI
```

| 接口 | 输入 | 成功响应 |
| --- | --- | --- |
| `GET /` | 浏览器访问 | 分类网页 |
| `POST /api/predict` | JSON 字段 `review` | 带 `label` 的 JSON 对象 |
| `POST /api/predict-batch` | Multipart 字段 `file` 中的 CSV | JSON 数组，每条含 `row`、`review`、`label`。记录编号从 1 开始，空评论的 `label` 为 `null` |

后端先做 Unicode NFKC 和空白规范化，再调用已经训练好的模型进行预测。单条评论为空或 CSV 格式不合要求时返回 `422`，CSV 文件大小或记录数超限时返回 `413`。

## 数据和模型

- 清洗后的 Maalej 数据有 2,811 条去重评论。固定切分为 1,969 条训练、421 条验证和 421 条测试，随机种子为 `5726`。词表和模型用训练集拟合，验证集用于模型选择，测试集用于最终比较。 [Maalej 数据集](https://doi.org/10.17632/5fk732vkwr.2)
- 网页默认使用按验证集 Macro-F1 选定的 **TF-IDF + Logistic Regression**。LSTM 参与模型对比。

| 模型 | 测试准确率 | 测试 Macro-F1 | Bug 召回率 | 功能请求召回率 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 73.63% | 0.5764 | 55.10% | 40.00% |
| LSTM | 66.75% | 0.5126 | 32.65% | 56.67% |

## 本地运行

使用 Python 3.11，在项目根目录解压权重包。确认基线权重位于 `artifacts/baseline/model.joblib`。 [下载模型权重](https://drive.google.com/file/d/1H6Nyooy1Ujt-rc7Lp8AdKc61REpUWNnC/view)

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn application.app:app --host 127.0.0.1 --port 8000
```

网页与后端分别位于 `application/index.html` 和 `application/app.py`。数据准备、训练及评估入口位于 `source_code/`。Docker 启动配置随完整源码交付 ZIP 提供。 [打开本地演示](http://127.0.0.1:8000/)

## 验收检查

| 场景 | 预期结果 |
| --- | --- |
| 选择 **App crash** 后点击 **Classify review** | 显示 **Bug report** |
| 选择 **Dark mode** 后点击 **Classify review** | 显示 **Feature request** |
| 选择 **CSV batch** 并点击 **Try sample CSV** | 显示 4 条结果，筛选 **Bug report** 后显示 2 条 |
| 上传含空评论、逗号或引号的合法 CSV | 非空记录正常分类，空记录显示 **Empty review** |
| 上传没有 `review` 列的 CSV | 页面提示检查列名 |

## 本轮评审

从 `wtc/lstm-training` 开自己的修改分支，提交 PR 时说明改动范围和跑过的验收场景。功能或接口需要调整时，把规格和代码放在同一个 PR。改动涉及训练流程时，重新评估受影响的模型，并记录新权重对应的结果。
