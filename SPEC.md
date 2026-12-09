# App Review Classifier 项目规格

## 项目目标

给 App 开发团队一个分类入口，从英文商店评论中筛出值得跟进的 Bug 和功能请求。每条非空评论输出一个预测类别，供开发人员逐条查看和筛选。

| 类别 | 含义 |
| --- | --- |
| `bug_report` | 描述崩溃、卡顿或功能异常 |
| `feature_request` | 希望新增功能或修改现有功能 |
| `user_experience` | 描述使用过程中的体验 |
| `rating` | 给出整体评价或评分 |

## 页面行为

- **Single review** 接受一条英文评论，点击 **Classify review** 后显示预测类别和说明。
- **CSV batch** 接受含 `review` 列的 UTF-8 CSV。提供 `app` 和 `source_url` 时，结果表的 **Source** 列会显示可点击的 App 名称。输出按输入顺序排列，空评论标为 **Empty review**。页面支持按预测类别筛选，超过 25 条匹配记录时分页。
- 每条评论最多 10,000 个字符。每个 CSV 最多 5,000 条记录，大小上限为 5 MiB。格式错误或超限时，页面显示相应错误。

## 架构与接口

```mermaid
flowchart LR
    UI["浏览器"] -->|评论或 CSV| API["FastAPI"]
    API -->|规范化评论| Encoder["MiniLM 句向量"]
    Encoder --> Classifier["逻辑回归"]
    Classifier -->|预测类别| API
    API -->|类别或批量结果| UI
```

| 接口 | 输入 | 成功响应 |
| --- | --- | --- |
| `GET /` | 浏览器访问 | 分类网页 |
| `POST /api/predict` | JSON 字段 `review` | 带 `label` 的 JSON 对象 |
| `POST /api/predict-batch` | Multipart 字段 `file` 中的 CSV | JSON 数组，每条含 `row`、`review`、`label`，有来源时带上 `app` 或 `source_url`。记录编号从 1 开始，空评论的 `label` 为 `null` |

后端先做 Unicode NFKC 和空白规范化，再调用已经训练好的模型进行预测。单条评论为空或 CSV 格式不合要求时返回 `422`，CSV 文件大小或记录数超限时返回 `413`。

## 数据和模型

- 清洗后的 Maalej 数据有 2,811 条去重评论。固定切分为 1,969 条训练、421 条验证和 421 条测试，随机种子为 `5726`。词表和模型用训练集拟合，验证集用于模型选择，测试集用于最终比较。 [Maalej 数据集](https://doi.org/10.17632/5fk732vkwr.2)
- MiniLM 的编码器采用预训练权重。训练时冻结编码器，用其 384 维句向量拟合带类别权重的逻辑回归，并按验证集 Macro-F1 选定 `C=0.3`。验证集 Macro-F1 为 `0.6094`。 [训练说明](README.md#train-the-minilm-classifier)
- 网页使用 MiniLM。TF-IDF 和从零训练的单层 LSTM 保留用于对比。下表使用相同的 421 条测试评论。

| 模型 | 测试准确率 | 测试 Macro-F1 | Bug 召回率 | 功能请求召回率 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 73.63% | 0.5764 | 55.10% | 40.00% |
| LSTM | 66.75% | 0.5126 | 32.65% | 56.67% |
| MiniLM + Logistic Regression | 73.87% | 0.5907 | 67.35% | 40.00% |

和 TF-IDF 相比，MiniLM 在 49 条 Bug 评论中多找回 6 条。两个模型都找回了 30 条功能请求中的 12 条，MiniLM 把更多其他评论判成了功能请求，该类别的精确率由 41.38% 降到 35.29%。

## 本地运行

使用 Python 3.11，在项目根目录解压包含三个模型的权重包。默认加载 `artifacts/minilm` 下的编码器、分词器和分类头。 [部署说明](application/README.md)

```bash
python3 -m pip install -r application/requirements.txt
python3 -m uvicorn application.app:app --host 127.0.0.1 --port 8000
```

网页与后端分别位于 `application/index.html` 和 `application/app.py`。数据准备、训练及评估入口位于 `source_code/`。Docker 启动配置随完整源码交付 ZIP 提供。 [打开本地演示](http://127.0.0.1:8000/)

## 验收检查

| 场景 | 预期结果 |
| --- | --- |
| 在 **Single review** 粘贴英文评论并点击 **Classify review** | 显示评论的预测类别和说明 |
| 在 **CSV batch** 上传含 `review` 列的 CSV 并点击 **Classify CSV** | 按文件顺序显示分类结果，筛选 **Bug report** 后只显示预测为 Bug 的记录 |
| 上传同时含 `app` 和 `source_url` 的 CSV | **Source** 列显示 App 名称，点击名称可打开对应的来源页 |
| 上传含空评论、逗号或引号的合法 CSV | 非空记录正常分类，空记录显示 **Empty review** |
| 上传没有 `review` 列的 CSV | 页面提示检查列名 |

## 本轮评审

从 `wtc/lstm-training` 开自己的修改分支，提交 PR 时说明改动范围和跑过的验收场景。功能或接口需要调整时，把规格和代码放在同一个 PR。改动涉及训练流程时，重新评估受影响的模型，并记录新权重对应的结果。
