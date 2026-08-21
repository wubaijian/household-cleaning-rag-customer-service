# 家庭清洁电商 RAG 智能客服

一个面向家庭清洁电商场景的可运行 RAG 客服 MVP。项目覆盖知识库构建、数据清洗、分块、向量检索、可验证引用、无关问题拒答、高风险转人工、自动评测、FastAPI 接口和 Web 聊天页面。

> 本项目使用模拟电商政策数据，用于学习、本地演示和面试展示，不代表真实店铺政策。

## 核心能力

- 26 份家庭清洁政策、使用说明、故障排除和安全文档。
- 根据文档类型选择章节、递归、步骤和安全规则保留分块。
- Parent/Child 分块：小块负责检索，完整父块负责回答。
- PostgreSQL + pgvector 余弦相似度检索。
- AIHubMix 兼容接口，Embedding 使用 `text-embedding-v4`，生成默认使用 `qwen-plus-latest`。
- 返回文档名、章节和唯一条款 ID。
- 阈值拒答，不回答天气、股票等超出知识库的问题。
- 消毒液混用、电器冒烟等安全场景使用受控模板，强制转人工。
- 检索评测与回答质量评测。
- 桌面端与移动端可用的客服聊天页。

## 已验证指标

| 指标 | 结果 |
|---|---:|
| 检索 Hit@1 | 90.62% |
| 检索 Hit@5 | 100% |
| 无关问题拒答 | 100% |
| 安全转人工召回 | 100% |
| 回答质量用例 | 12/12 通过 |

评测集和报告位于 [`data/`](data/)。

## 处理链路

```text
原始知识文档
→ 数据清洗
→ Parent/Child 分块
→ Embedding 向量化
→ pgvector 入库
→ 用户问题向量化
→ 相似度检索与阈值判断
→ 知识库约束回答
→ 引用 / 拒答 / 安全转人工
```

## 项目结构

```text
├── rag_app/          # RAG 核心、API 和数据库模型
├── scripts/          # 清洗、分块、入库、检索和评测脚本
├── knowledge_base/   # 家庭清洁知识文档与中间数据
├── data/             # 评测集与评测报告
├── test/             # Python 自动测试
├── frontend/         # TypeScript Web 客服页
└── docs/             # 技术适配和阶段开发文档
```

## 本地运行

### 1. 启动数据库

```bash
docker compose up -d db
```

### 2. 安装 Python 依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
```

在 `.env` 中填写你的 `RAG_OPENAI_API_KEY`。

### 3. 准备知识库

```bash
python scripts/clean_knowledge.py
python scripts/chunk_knowledge.py
python scripts/ingest_parent_chunks.py
python scripts/ingest_child_embeddings.py
```

### 4. 启动后端

```bash
uvicorn rag_app.api:app --host 127.0.0.1 --port 8001
```

### 5. 启动前端

```bash
cd frontend
npm install
npm run dev
```

如果 3000 端口已被占用，开发服务会显示新的实际访问地址。

## 测试

```bash
pytest -q test/test_rag_api.py test/test_generator.py test/test_retriever.py
python scripts/evaluate_retrieval.py
python scripts/evaluate_answers.py

cd frontend
npm run lint
npm run typecheck
npm run test
```

Embedding 和回答评测会调用 AIHubMix API，可能产生少量费用。

## 安全说明

- API Key 只保存在后端 `.env`，不会进入前端。
- 高风险问题不调用自由生成话术，避免幻觉出现危险步骤。
- 知识库为演示数据，正式商用前需由法务、售后和安全专业人员审核。

## License

[MIT](LICENSE)
