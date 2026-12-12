# HowToCook 开发问题记录

> 项目：`D:\projects\HowToCook` —— 菜谱 RAG 问答 Demo
> 数据：`dishes/` 下 375 篇 Markdown 菜谱，切成 2075 个 chunk，`index/` 落盘（faiss.index 6.37 MB、metadata.pkl 6.6 MB）
> 整理范围：2026-12-04 ~ 2026-12-12 的 34 个开发会话（另有 1 个 BM25 教程写作会话、1 个子代理会话、1 个本次整理会话未计入）
> 写法：每条按「现象 → 根因 → 处理」记录，并标注现状。标注依据是 2026-12-12 时仓库里的实际代码。

## 链路速览

```
DocumentParser 解析 dishes/**.md
  → Chunker 按 Markdown 标题切父子块（uuid chunk_id → doc_id 映射存 hash_map）
  → Embedder（BAAI/bge-base-zh-v1.5，normalize_embeddings=True）
  → VectorStore（faiss IndexFlatIP + rank_bm25 + pickle 落盘）
  → Retriever：RRF 融合 bi-encoder 与 BM25 → CrossEncoder(bge-reranker-base) 精排
    → MMR 去重 → child_to_parent 映射回整篇菜谱
  → Generater（DeepSeek OpenAI 兼容接口，System Prompt 约束"只依据菜谱"）
  → main.py 命令行问答
```

## 分类统计

| 章节 | 条目 | 其中仍未解决 |
|---|---|---|
| 1 环境与依赖 | 7 | 1 |
| 2 文档解析 | 4 | 1 |
| 3 切块 | 4 | 0 |
| 4 向量库与索引持久化 | 6 | 0 |
| 5 索引完整性与启动流程 | 4 | 0 |
| 6 检索链路（RRF / 精排 / MMR） | 8 | 1 |
| 7 生成质量与 Prompt | 4 | 3 |
| 8 测试 | 5 | 1 |
| 9 Windows 沙箱与文件权限 | 4 | 0（靠切权限绕过） |
| 10 性能 | 3 | 3 |
| 11 概念澄清与工程习惯 | 8 | — |

---

## 1. 环境与依赖

### 1.1 `uv init` 默认生成"包项目"，构建缺模块文件
- **现象**：`uv add dotenv` 依赖解析成功后，构建项目自身报
  `error: Failed to build 'howtocook @ file:///D:/projects/HowToCook'`，
  cause 为 `Expected a Python module at: src\howtocook\__init__.py`。
- **根因**：`uv init` 默认生成可打包的库项目，`uv_build` 后端 `module-root` 默认是 `src`，只找 `src/howtocook/__init__.py`；而当时项目根目录只有空的 `main.py`，没有 `src/`。
- **处理**：先建 `src/howtocook/__init__.py` 让构建通过；后来改成 flat 布局——包目录放到根目录，并在 `pyproject.toml` 加 `[tool.uv.build-backend] module-root = "."`（现状即如此，`pyproject.toml:29-30`）。
- **现状**：【已解决】

### 1.2 `dotenv` 是废弃包，真正要装的是 `python-dotenv`
- **现象**：`uv add dotenv` 后依赖里多出 `dotenv`，PyPI 上该包摘要直接写着 "Deprecated package"。
- **根因**：PyPI 的 `dotenv` 0.9.9 已废弃，唯一作用就是依赖 `python-dotenv`；项目 `config.py` 里 `from dotenv import load_dotenv` 实际来自 `python-dotenv`。
- **处理**：`uv add python-dotenv`，从 `pyproject.toml` 移除 `dotenv`。
- **现状**：【已解决】

### 1.3 改 flat 布局后可编辑安装的 `.pth` 不更新
- **现象**：把 `src/howtocook/` 挪到根目录、`module-root` 改成 `"."` 后，`uv run howtocook` 仍按旧路径加载，导入失效。
- **根因**：可编辑安装生成的 `howtocook.pth` 内容仍指向 `D:\projects\HowToCook\src`，搬目录不会自动更新这个指针。
- **处理**：`uv sync --reinstall-package howtocook` 重装，`.pth` 变为 `D:\projects\HowToCook\`。
- **现状**：【已解决】

### 1.4 `faiss` 旧包没有 Python 3.12 的 wheel
- **现象**：`uv add faiss` 报
  `error: Failed to add dependencies` →
  `No solution found when resolving dependencies for split (markers: python_full_version >= '3.13')` →
  `faiss==1.5.3 has no wheels with a matching Python version tag`。
- **根因**：PyPI 的 `faiss` 停在 2017 年的 1.5.3，只有 cp27m–cp37m 的 wheel；项目 `requires-python = ">=3.12"`，uv 需要对 `>=3.13` 分支单独求解，该分支无解。
- **处理**：改用仍在维护的 `faiss-cpu`，并把 Python 范围收紧（现状 `requires-python = ">=3.12"` + `faiss-cpu>=1.16.1`）。uv 提示的 `--frozen` 只是跳过锁定，不算修好。
- **现状**：【已解决】

### 1.5 HuggingFace 缓存写入报 `WinError 5 拒绝访问`
- **现象**：`uv run pytest tests/test_embedder.py` 失败：
  `rag/embedder.py:11` 调 `SentenceTransformer(...)` 时抛
  `PermissionError: [WinError 5] 拒绝访问。: 'C:\Users\lishuyang\.cache\huggingface\hub'`。
- **根因**：`D:\projects` 目录树与 `.venv\Scripts\python.exe` 带 **Low 完整性标签**，Low 进程不能写 Medium 完整性的 `.cache` 目录；目录 ACL 本身正常。一开始误判成 DSH 沙箱限制（见 9.4）。
- **处理**：
  1. 管理员 PowerShell 执行 `icacls "D:\projects" /setintegritylevel "(OI)(CI)M" /T /C` 递归改回 Medium；
  2. 更省事的做法：`HF_HOME=D:\projects\HowToCook\.cache\hf` 把模型下到项目内（约 1.5 GB，已 `.gitignore`），运行时 `HF_HUB_OFFLINE=1` 离线加载；
  3. 写 `icacls` 时参数必须整体加引号，否则 PowerShell 会把 `(OI)(CI)M` 当子表达式解析，报"无法将 'OI' 项识别为 cmdlet"。
- **现状**：【已解决】

### 1.6 venv 里没有 pytest
- **现象**：`ModuleNotFoundError: No module named 'pytest'`。
- **根因**：项目用 uv 管理，但 `.venv` 里还没装 pytest。
- **处理**：`uv add --dev pytest`，之后用 `uv run pytest -v`。`--dev` 写入 `[dependency-groups].dev`，不进入发布元数据；`uv sync` 默认包含 dev 组，只装正式依赖用 `uv sync --no-dev`。
- **现状**：【已解决】（`pyproject.toml:32-35`）

### 1.7 langchain 社区包拆分带来的"缺依赖"连锁
- **现象**：`ImportError: PyPDFLoader requires the pypdf package`、`ImportError: unstructured package not found`。
- **根因**：0.2 起社区集成从 `langchain` 主包拆成独立的 `langchain-community`，且它对各家 SDK 是 lazy import，不会自带 `pypdf`、`unstructured` 等底层库。
- **处理**：`uv add langchain-community` 之后再按 loader 补底层库。`unstructured` 目前仍未装（见 2.4）。
- **现状**：【部分解决】

---

## 2. 文档解析

### 2.1 类体里引用 `self` 报 `NameError`，dataclass 又禁止可变默认值
- **现象**：想写 `PARSE_DICT = {".md": self.markdown_parser, ...}`，报
  `NameError: name 'self' is not defined`；给字段加注解后报
  `ValueError: mutable default <class 'dict'> for field PARSE_DICT is not allowed: use default_factory`。
- **根因**：类体在**定义时**执行一次，此时没有实例也没有 `self`（`self` 只是方法第 0 个形参，调用时才绑定）；而且 `PARSE_DICT` 写在方法定义之前，`markdown_parser` 这个名字还没进入类命名空间。band-aid 方案 `DocumentParser.markdown_parser` 也不对——那是未绑定的普通函数。dataclass 会把带注解的类属性当字段，`dict` 可变默认值会被所有实例共享，故直接禁止。
- **处理**：`parse_dict: dict = field(init=False)`，在 `__post_init__` 里构建，此时取到的是已绑定方法（`rag/document_parser.py:7-13`）。
- **现状**：【已解决】

### 2.2 把根目录当文件传给解析函数，730 个菜谱等于白读
- **现象**：`test_document.py` 改写后 4 个用例失败：每个 `Document.content` 为空，`metadata["source"]` 指向目录本身。
- **根因**：`parser()` 的循环变量是 `file`，但 `documents.append(parse_fn(path))` 传的是外层根目录 `path`（`rag/document_parser.py:21` 旧代码）。
- **处理**：改成 `parse_fn(file)`（`rag/document_parser.py:22`）。这个 bug 只在测试里暴露——线上 `build_index` 一直扫错目录，从没真正解析过菜谱（见 5.1）。
- **现状**：【已解决】

### 2.3 `pdf_parser` 把 LangChain 的 `Document` 当成 `str` 塞进自己的 dataclass
- **现象**：`content = loader.load()[0]` 赋给 `rag.models.Document.content`（声明 `str`），构造时不报错，后面 `len()`/`split()`/embedding 才炸。
- **根因**：dataclass 不做类型校验；`mode="single"` 下 `load()[0]` 不会 IndexError，问题更隐蔽。
- **处理**：取 `loader.load()[0].page_content` 再构造（`rag/document_parser.py:51`）。另外 `UnstructuredPDFLoader` 的返回条数由 `mode` 决定：`single` 整篇 1 条、`elements` 每个版面元素 1 条、`paged` 才每页 1 条（已 deprecated，建议 `chunking_strategy="by_page"`）。
- **现状**：【已解决】

### 2.4 PDF 依赖 `unstructured` 未安装
- **现象**：加载 PDF 报 `ImportError: unstructured package not found, please install it with 'pip install unstructured'`。
- **根因**：`UnstructuredPDFLoader` 的依赖未打包进项目；同时 `langchain-community` 已被标记 sunset。
- **处理**：按提示安装 `unstructured` 可临时解决；长期应改用独立集成包（`langchain-unstructured`）或换 `pypdf`。目前项目只处理 `.md`，所以没阻塞主流程。
- **现状**：【未解决】（`rag/document_parser.py:44`）

---

## 3. 切块

### 3.1 `MarkdownHeaderTextSplitter` 不继承 `TextSplitter`，没有长度上限
- **现象**：按标题切出来的某一节过长（整节是一块），或全文没有标题时只有 1 块，"等于没切"。
- **根因**：该类的签名是 `split_text -> list[Document]`，不是 `TextSplitter` 子类，也没有 `chunk_size`；metadata 只有累加的标题。
- **处理**：采用两段式——先 `MarkdownHeaderTextSplitter(strip_headers=False)` 切节，再对每节用 `RecursiveCharacterTextSplitter` 限长；输出侧再转成自定义 `Chunk`（`rag/chunker.py:15-31`）。现状只保留了第一段，超长节问题仍在。
- **现状**：【部分解决】

### 3.2 `RecursiveCharacterTextSplitter` 默认分隔符让中文退化成按字切
- **现象**：中文菜谱被从句子中间劈开。
- **根因**：默认 `separators=["\n\n", "\n", " ", ""]` 里没有中文标点，中文没有空格，最终兜底 `""` 逐字符切。
- **处理**：显式传 `separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]`，配 `keep_separator=True`、`add_start_index=True`、`length_function=len`、`chunk_size=150`、`chunk_overlap=50`（`rag/chunker.py:34-41`）。注意 `langchain-text-splitters==1.2.0` 里分隔符存在私有属性 `_separators`，访问 `s.separators` 会 `AttributeError`。
- **现状**：【已解决】

### 3.3 `split_documents` 要求 `list[Document]`，传字符串报错
- **现象**：`AttributeError: 'str' object has no attribute 'page_content'`。
- **根因**：`split_documents(doc.content)` 传的是字符串；该 API 需要 `list[Document]`，元素要有 `page_content`。
- **处理**：字符串走 `splitter.split_text(doc.content)`（`rag/chunker.py:43`）。
- **现状**：【已解决】

### 3.4 测试里把 `content` 写成 `lambda`，切块函数当场崩
- **现象**：`AttributeError: 'function' object has no attribute 'split'`，栈在 `rag/chunker.py:22`。
- **根因**：`Document.content` 声明是 `str`，测试却传了 `lambda`；`Chunker` 不调用它，原样交给 `MarkdownHeaderTextSplitter.split_text`，其内部 `text.split("\n")` 直接崩——md 文件一次都没被读。附带问题：`lambda _: ...` 的 `_` 是必填位置参数，无参调用报 `missing 1 required positional argument: '_'`；`lambda` 体只能是表达式，里面写 `with` 是 `SyntaxError`。
- **处理**：测试改为 `content=Path(file_path).read_text(encoding="utf-8")`。放实例属性里的函数不会自动绑 `self`，要绑定得放进 `type()` 的属性字典。
- **现状**：【已解决】

---

## 4. 向量库与索引持久化

### 4.1 `faiss.write_index` 收到目录路径，Windows 报成 `Permission denied`
- **现象**：`RuntimeError: Error in __cdecl faiss::FileIOWriter::FileIOWriter(const char *) ... could not open index\faiss.index for writing: Permission denied`，排查时 `icacls` 又显示 `index` 目录带 DENY 条目，一度误以为是权限问题。
- **根因**：`index_path` 语义不一致——`__post_init__` 按目录 `mkdir`、`load` 按目录读，`save` 却把目录直接交给 faiss。faiss 用 `fopen` 打开目录，Windows 把 "Is a directory" 报成 `Permission denied`（POSIX 会报 `Is a directory`）。
- **处理**：`faiss.write_index(self.faiss_index, str(self.index_path / "faiss.index"))`（`rag/vector_store.py:54`）。
- **现状**：【已解决】

### 4.2 `faiss.write_index(None, path)` 不报错，静默写出 4 字节 `"null"`
- **现象**：`build_index()` "成功"结束，`ask()` 才炸；`index/faiss.index` 内容为 `6E 75 6C 6C`，`chunk.pkl` 是 5 字节空列表。
- **根因**：faiss 对 `None` 不抛异常，只写入字符串 `"null"`，之后 `read_index` 得到不可用索引。
- **处理**：`save()` 在 `faiss_index is None` 或 `not self._chunks` 时直接 `RuntimeError`，拒绝保存；并加 `faiss_index.ntotal != len(self._chunks)` 校验（`rag/vector_store.py:41-52`）。
- **现状**：【已解决】

### 4.3 FAISS 只接受二维 `float32`，`encode` 单条返回一维
- **现象**：`ValueError: not enough values to unpack (expected 2, got 1)`，栈在 faiss 的 `n, d = x.shape`；另一处是 `IndexError`（用 `emb.shape[1]` 取维度）。
- **根因**：`Index.add` 要求 `(n, d)` 的 `float32`；`SentenceTransformer.encode` 单条返回 `(768,)`，不会自动升维。
- **处理**：用 `emb.shape[-1]` 取维度，`add()` 内统一 `np.asarray(..., dtype="float32")` 并在需要时 `reshape(1, -1)`（`rag/vector_store.py:26-36`）。
- **现状**：【已解决】

### 4.4 metadata 里有 `Path` / `UUID` / `ndarray`，`json.dump` 必炸
- **现象**：`TypeError: Object of type WindowsPath is not JSON serializable`；另有 `Object of type UUID is not JSON serializable`。
- **根因**：`document_parser.py` 的 metadata 存 `Path`，`chunker.py` 存 `uuid.uuid4()` 对象，`add()` 里又塞 `ndarray` embedding；JSON 都不认。另外 `json.dump` 默认 `ensure_ascii=True`，中文会被转义成 `\uXXXX`。测试里传的是字符串 `"12345"`，所以早期没暴露。
- **处理**：源头 `str(uuid.uuid4())`（`rag/chunker.py:24`），持久化整体改 `pickle`（`chunk.pkl`、`metadata.pkl`、`hash_map.pkl`）。补充：`_metadata` 是 `list[dict]`，`self._metadata.update(**chunk.metadata)` 会报 `AttributeError: 'list' object has no attribute 'update'`，应为 `append(chunk.metadata)`。
- **现状**：【已解决】

### 4.5 `save` / `load` 参数写反：二进制模式带 `encoding`、拿 `pickle.load` 读 faiss 文件
- **现象**：`ValueError: binary mode doesn't take an encoding argument`；`load` 对 faiss 文件 `pickle.load` 报 `UnpicklingError`；测试读 `chunks.pkl`（实际是 `chunk.pkl`）且用文本模式 `"r"`。
- **根因**：读写模式与文件类型没有对齐。
- **处理**：pickle 一律 `"wb"`/`"rb"`；faiss 用 `faiss.read_index` / `write_index`；测试改用 `index_path / "chunk.pkl"` + `"rb"`。
- **现状**：【已解决】

### 4.6 `load()` 不恢复 `hash_map`，加载已有索引后检索 `KeyError`
- **现象**：从磁盘加载索引后，`pipeline.hash_map` 直接 `AttributeError`（`Pipeline` 没有这个属性）；检索时 `hash_map.id_to_chunk_map[chunk_id]` 报 `KeyError`。
- **根因**：`load()` 只恢复 faiss、`_chunks`、`_metadata`，三张内存映射表（`id_to_chunk_map`、`child_to_parent_map`、`id_to_doc_map`）全是空的。
- **处理**：`save()` 把 `docs` 与 `child_to_parent` 一起 pickle 进 `hash_map.pkl`；`load()` 成功后用 `zip(chunks, metadata)` 按 `chunk_id` 重建 `id_to_chunk_map`（`rag/vector_store.py:60-68`、`106-112`）。选择重建而不是整表 pickle 的理由：`Chunk` 只等于正文 + metadata，二者已在 `chunk.pkl`/`metadata.pkl` 里，整表再存一份会让同一数据存两遍，且任一边单独更新就会静默漂移。
- **现状**：【已解决】

---

## 5. 索引完整性与启动流程

### 5.1 `build_index` 默认扫 `.index`，0 篇文档却一路"成功"
- **现象**：`ask()` 时 `vectorstore.faiss_index` 是 `None`，`retriever.py` 的 `.search()` 报 `AttributeError: 'NoneType' object has no attribute 'search'`。
- **根因**：`build_index(file_path=".index")` 扫的是不存在的目录，而菜谱在 `dishes/`；`Path(...).rglob("*.md")` 对不存在目录**静默返回空列表** → 0 篇文档 → 0 个 chunk → 索引为 `None` → 4.2 的 `"null"` 索引。三个错误叠在一起，报错点离根因隔了两层。
- **处理**：默认路径改 `"dishes"`；`build_index` 发现 `docs` 为空直接抛 `FileNotFoundError`，写明"在 X 下没有找到可解析的菜谱文件"（`rag/pipeline.py:34-41`）。
- **现状**：【已解决】

### 5.2 `bm25_index` 从未被构建，`load()` 路径还会跳过建库分支
- **现象**：`AttributeError: 'NoneType' object has no attribute 'get_scores'`，栈在 `rag/retriever.py:96`。
- **根因**：字段默认 `None`，`_build_bm25_index()` 只在测试里被调用；`build_index()` 与 `load()` 都不建。更隐蔽的是：索引文件已存在时 `load()` 返回 `True`，整个建库 `if` 块被跳过，补在建库分支里也没用。
- **处理**：`load()` 成功后统一重建 BM25，`build_index` 的建库分支末尾也建一次（`rag/pipeline.py:29-32`、`53`）。BM25 语料来自 `_chunks`，每次启动重建 2075 条约 1.1 s，暂可接受。
- **现状**：【已解决】

### 5.3 空索引 / 数量不一致时 `save()` 静默成功
- **现象**：见 4.2；另有"索引 N 条、chunk M 条"错位的隐患。
- **根因**：缺少保存前的前置校验。
- **处理**：`save()` 加两道校验（空索引、`ntotal != len(_chunks)`）；`load()` 校验 4 个文件齐全、反序列化异常与数量不符时打印原因并返回 `False`，触发重建（`rag/vector_store.py:41-52`、`88-99`）。
- **现状**：【已解决】

### 5.4 索引保存不是原子操作
- **现象**：4 个文件依次写入，中途失败会留下"半套索引"。
- **根因**：无事务、无临时文件替换。
- **处理**：`load()` 的数量校验能挡住多数坏状态（本次只诊断，未做原子替换）。若要彻底解决，写临时文件再 `os.replace`。
- **现状**：【未解决·低优先级】

---

## 6. 检索链路（RRF / 精排 / MMR）

### 6.1 裸模块名 `import cross_encoder_rerank` 只在 `rag/` 目录内可解析
- **现象**：`ModuleNotFoundError: No module named 'cross_encoder_rerank'`。
- **根因**：`retriever.py:6` 用了裸模块名；且 `Retriever` 一被导入就会连带加载 `sentence_transformers`。
- **处理**：改为 `from rag.cross_encoder_rerank import CrossEncoderRerank` 并放进 `if TYPE_CHECKING:`，仅用于类型标注（`rag/retriever.py:13-15`），导入期不再加载模型库。
- **现状**：【已解决】

### 6.2 用字符串 `chunk_id` 当 numpy 数组下标排序
- **现象**：`IndexError: only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean arrays are valid indices`。
- **根因**：`cross_score_list` 是与 `coarse_id_list` 按下标对齐的数组，`x` 却是 `chunk_id` 字符串。
- **处理**：先 `zip` 配对再按分数排序：
  `[cid for cid, _ in sorted(zip(coarse_id_list, cross_score_list), key=lambda p: p[1], reverse=True)]`（`rag/retriever.py:30-35`）。
- **现状**：【已解决】

### 6.3 FAISS 的 `-1` 填充 + Python 负索引，静默把同一 chunk 刷进 RRF
- **现象**：`k > ntotal` 时 `search` 返回 `id=-1`、`score=-3.4028235e+38`；`_metadata[-1]` 取到最后一条，同一 chunk 被重复塞入十几次，RRF 分数被刷满，**没有任何异常**。
- **根因**：faiss 候选不足时用 `-1` 补齐，而 Python 负索引合法，掩盖了越界（只有 `reconstruct(-1)` 会抛 `RuntimeError`）。
- **处理**：请求前 `k = min(k, faiss_index.ntotal)` 或事后过滤 `if idx >= 0`（`rag/retriever.py:95`）。
- **现状**：【已解决】

### 6.4 MMR 一开始是空函数，调用缺参
- **现象**：`rag/retriever.py:20` 调用 `_mmr` 未传参，函数体只有 `pass`；追问"MMR 是否该用 `coarse_score_list`"。
- **根因**：函数没实现；且 `coarse_score_list` 是按 `bi_idx_list` 位置对齐的 `(1,k)` 数组，只覆盖向量召回，按 `chunk_id` 下标取会 `TypeError`，BM25-only 候选没有分。
- **处理**：实现贪心 MMR：每次选 `λ·sim(q, d) - (1-λ)·max_{s∈S} sim(d, s)`（`rag/retriever.py:41-69`）。
- **现状**：【已解决】

### 6.5 MMR 矩阵相乘顺序写反导致维度不匹配
- **现象**：`ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0`（仅当 `n == d` 时巧合通过）。
- **根因**：`question_embedding @ reranked_similarity_list` 写反了；list 被转成 `(n,d)`，`(d,)` 又被当成行向量 `(1,d)`。
- **处理**：先 `np.asarray` 成 `(n,d)`，再 `embs @ q`；补贪心循环维护 `selected` 与 `mutual_cosine_similarity[:, selected].max(axis=1)`；点积要在归一化向量上才是余弦（`rag/retriever.py:50-68`）。
- **现状**：【已解决】

### 6.6 MMR 的"相关性项"到底用什么分
- **现象**：`coarse_score_list`（粗排/精排分）与余弦混用会量纲不一致。
- **根因**：候选来自两路召回（向量 + BM25），只有向量一路带回分数；精排分与余弦不是同一尺度。
- **处理/结论**：`cross_score_list` 只用于决定候选顺序，MMR 的相关性项用"问题与 chunk 的余弦"，缺向量的候选要 `reconstruct` 补算；若坚持用精排分，需先池内 min-max 归一化再加权。注意 `faiss.remove_ids` 会紧凑重排，行号映射要重建。
- **现状**：【已实现，口径待复核】

### 6.7 `cross_encoder.predict` 返回的不是余弦相似度
- **现象**：误以为 `cross_score_list = self.cross_encoder.predict(pairs)` 是问题与文档的余弦。
- **根因**：query 与 doc 拼成一条序列编码后过一个 `Linear(hidden→1)`，全程不产生两个向量，无从算 cos；输出是无界标量。补充：本机 `sentence-transformers 6.3.0` 在 `num_labels==1` 时默认 `activation=nn.Sigmoid`，`predict` 实际输出 `(0,1)` 概率——会话里先答"原始 logit、需 sigmoid"，随后自行更正。
- **处理**：排序可直接用（单调变换不改变顺序）；做阈值要确认是否已 sigmoid；作 MMR 相关项时仍需归一化，不可与 cos/BM25 直接加权。
- **现状**：【已澄清】

### 6.8 RRF 与精排、MMR 的层级不能颠倒
- **现象**：讨论"能不能把 rerank 结果再喂给 RRF"。
- **根因**：RRF 只看名次（`Σ 1/(k+rank)`，k 常取 60），精排输出的是相关性分；把最强信号降级回名次是误用。
- **处理/结论**：多路召回 → RRF → 精排 top-N → MMR；RRF 会丢分差，需要 tie-breaker；精排只对几十到两百条候选做，深度就是"延迟 vs 质量"的旋钮。
- **现状**：【已澄清】

---

## 7. 生成质量与 Prompt

### 7.1 检索结果在 chunk 粒度做 MMR，映射回父文档后没去重（**当前最该修的 bug**）
- **现象**：实测 12 条查询，**5 条 top-3 是同一道菜重复**——"清蒸鲈鱼"三条全是同一份，"酸辣土豆丝"三条全一样。
- **根因**：`retriever.py:36-39` 在 chunk 粒度做完 MMR 后直接 `child_to_parent_map` 映射成 `doc_id`，没有按父文档去重；一份菜谱被切成约 5.5 个 chunk（2075/375），同文档 chunk 之间"不相似"，很容易一起进 top-3。后果是 3 个名额被一份菜占掉 2–3 个，喂给模型的上下文翻倍但信息量不变。
- **处理**：未修。建议在映射后按 `doc_id` 去重再截断；或 MMR 选择时把同父文档的 chunk 相似度置为 1 强制互斥。
- **现状**：【未解决·P0】

### 7.2 System Prompt 要求用 `<recipe source="菜名">` 包裹，实际只是 `"\n\n".join()`
- **现象**：Prompt 里写明"每道菜用 `<recipe source="菜名">` 包裹"，模型却拿不到"哪段是哪道菜"，`参考菜谱` 只能靠猜。
- **根因**：`rag/pipeline.py:78` 只是 `"\n\n".join(doc.content for doc in recipes)`，没有按 `source` 拼标签；`Document.metadata["source"]` 是 `Path`，可取出菜名。
- **处理**：未修。建议拼成 `<recipe source="文件 Stem">...</recipe>` 列表，并补上 `<recipes>` 外层标签。
- **现状**：【未解决·P1】

### 7.3 System Prompt 承诺"记住整段对话"，`ask()` 是无状态单轮
- **现象**：Prompt 第 7 条要求记住忌口、人数、设备等约束，但每次 `ask()` 都新建 messages，没有历史。
- **根因**：`Generater.generate(question, recipes)` 只接收单轮输入，`Retriever.retrieve` 也不做 query 改写。
- **处理**：未做。要做多轮需引入对话历史 + 查询改写（把"那要多少糖"补全成完整问题）。
- **现状**：【未解决·P2】

### 7.4 `Config.__post_init__` 报错文案复制粘贴写错
- **现象**：`llm_base_url` 为空时抛的也是 `ValueError("请配置llm_api_key")`。
- **根因**：两个 `if` 复制粘贴，第二处没改文案。
- **处理**：该 `__post_init__` 目前整段被注释（`config.py:7-11`），改由 `pipeline.ask()` 分别校验并给出正确文案（`rag/pipeline.py:57-60`）。若恢复 `__post_init__`，注意同事。
- **现状**：【已规避】

---

## 8. 测试

### 8.1 pytest 把测试函数参数一律当 fixture
- **现象**：`ERROR at setup of test_chunker`，提示 `fixture 'doc' not found`，测试跑不到 `assert`。
- **根因**：`def test_chunker(doc)` 里的 `doc` 是模块级全局变量，不是 fixture；`tests/` 下没有 `conftest.py`。
- **处理**：改成 `def test_chunker()` 直接用全局 `doc`。
- **现状**：【已解决】

### 8.2 调试用的提前 `return` 让测试"假通过"
- **现象**：`assert chunker.split(doc) == ".md"` 能通过，看似正常。
- **根因**：`rag/chunker.py:14` 留了 `return file_path.suffix`（上一行还有 `print`），真正的切分逻辑成了死代码；测试把 bug 固化成预期。
- **处理**：删掉调试代码、恢复切分逻辑，测试改为断言返回的 chunk 列表。现状代码已无该 `return`。
- **现状**：【已解决】

### 8.3 pytest 临时目录被 ACL 拒绝，用例全 error
- **现象**：`PermissionError: [WinError 5] 拒绝访问。: 'C:\Users\lishuyang\AppData\Local\Temp\dsh-W2IeP2\pytest-of-lishuyang'`；`_rmtree_unsafe` 处理 `.pytest-tmp` 失败，`icacls` 与 `Get-Acl` 都被拒。
- **根因**：workspace-write 模式下 shell 子进程以低完整性运行，`%TEMP%` 下已存在的 `pytest-of-*` 目录带 NW 标签不可写（详见第 9 节）。
- **处理**：测试改用 pytest 内置 `tmp_path`；跑回归时把文件策略切到 `danger-full-access`。
- **现状**：【已规避】

### 8.4 `test_vector_store.py` 会覆盖线上索引
- **现象**：测试直接写 `./index`，跑一次就覆盖线上索引；还读错文件名、用错打开模式。
- **根因**：测试与生产共用同一 `index_path`，且断言链路（`add` 签名、`encode` 单条返回一维、`save` 未调用）多处不通。
- **处理**：`add` 补齐 `chunk` 参数、维度用 `shape[-1]`、`save` 写 `index_path/"faiss.index"`，测试改 `tmp_path`。**目前测试仍未隔离 `index_path`**，跑之前先备份或用 `tmp_path` 注入。
- **现状**：【部分解决】

### 8.5 `test_embedder.py` 只 `return` 不断言
- **现象**：`PytestReturnNotNoneWarning: Test functions should return None, but tests/test_embedder.py::test_embedder returned <class 'numpy.ndarray'>`。
- **根因**：函数体是 `return embedder.embed([...])`，没有 `assert`；pytest 会把返回值当"疑似写错"并警告，用例实际上没有校验任何东西。
- **处理**：改为断言 `shape == (1, 768)` 或至少 `assert emb is not None`。
- **现状**：【未解决·P2】

---

## 9. Windows 沙箱与文件权限

> 这一段不是业务 bug，但开发中反复挡路，值得记一笔。判断依据：`whoami /groups | findstr /i "Mandatory Level"`。

### 9.1 工作区子目录写入被拒，根目录却正常
- **现象**：`write-denied: 对路径"D:\projects\HowToCook\rag\__dsh_probe.tmp"的访问被拒绝`；`dishes`、`tests`、`.vscode` 同样 DENY，而 `D:\projects\HowToCook\.` 与 `.cache` 可写。
- **根因**：`workspace-write` 策略下，已存在目录的 ACL/完整性标签与新建目录不一致；DSH 只保证"可写工作区"，不保证历史目录的完整性级别。
- **处理**：需要写这些目录时把文件策略切到 `danger-full-access`（本会话权限为 `workspace-write`，遇到时需显式升级）。
- **现状**：【已规避】

### 9.2 `index/` 与 `.pytest_cache` 写入被拒，导致 `--rebuild` 直接失败
- **现象**：`index/_probe.txt` 写入被拒；`faiss.index` 报 `Permission denied`；`git status` 报 `pytest-of-lishuyang/ Permission denied`。
- **根因**：同上，目录被打了 DENY/低完整性标签。
- **处理**：管理员执行 `icacls "<目录>" /setintegritylevel "(OI)(CI)M" /T /C`，或改用 `danger-full-access` 跑一次重建。
- **现状**：【已规避】

### 9.3 `.git/FETCH_HEAD` 不可写，`git fetch` / `git pull` 全部失败
- **现象**：`git : error: cannot open '.git/FETCH_HEAD': Permission denied`，本地一直停在 `## main...origin/main [behind 1]`，拉不到 `9593f08 继续完善retrieve，剩下mmr`。
- **根因**：`.git` 目录不在可写范围，`git fetch` 需要写 `FETCH_HEAD`。
- **处理**：切 `danger-full-access` 后再 `git fetch`；日常拉取建议 `git pull --ff-only`（本地无提交）或 `git pull --rebase`（个人分支），不要用默认 merge 让 git 替你决定合并方式。
- **现状**：【已规避】

### 9.4 容易把"低完整性令牌"误判成 DSH 沙箱
- **现象**：同样的 `PermissionError` 在普通命令行里也能复现，于是先怪罪 DSH。
- **根因**：DSH 沙箱只约束它派生的进程树，不改系统 ACL；用户自己的 PowerShell 是 Medium，DSH 里 python 是 Low，两者不是同一上下文。真正的根因是 `.venv\Scripts\python.exe` 自带 Low 标签（见 1.5）。
- **处理**：先看 `Mandatory Level` 再定位；`Low` 才是沙箱/完整性问题的特征。
- **现状**：【已澄清】

---

## 10. 性能

### 10.1 启动 ≈ 17.3 秒
- **实测**（CPU 10 线程、torch 2.15.0+cpu）：

  | 阶段 | 耗时 |
  |---|---|
  | `import rag.pipeline`（sentence_transformers + torch） | 7.72 s |
  | `Pipeline()` 加载 bge-base-zh-v1.5 + bge-reranker-base | 8.48 s |
  | `build_index()` 读索引 + 建 BM25（2075 chunks） | 1.10 s |

- **根因**：两个 BERT 模型都常驻加载；`bge-reranker-base` 权重约 1.1 GB。
- **处理**：未优化。可考虑延迟加载 reranker（首次问答再加载）、换更小模型，或把 BM25 语料落盘。
- **现状**：【未解决】

### 10.2 单次提问 ≈ 17.4 秒，79% 耗在非流式 LLM
- **实测**："红烧肉怎么做"

  | 阶段 | 耗时 | 占比 |
  |---|---|---|
  | 问题向量化 | 0.54 s | 3% |
  | RRF 召回（FAISS + BM25） | 0.01 s | ~0 |
  | Cross-Encoder 精排（13 对，CPU） | 3.08 s | 18% |
  | LLM 非流式生成（935 字） | 13.78 s | 79% |

- **根因**：`genernator.py` 用 `client.chat.completions.create(...)` 没开 `stream=True`，`main.py` 等整段返回才打印，回车后屏幕长时间无输出。
- **处理**：未做。改流式输出（`for chunk in stream: print(..., end="")`）能立刻改善体感；精排可换 GPU 或减小候选数。
- **现状**：【未解决·P1】

### 10.3 重建索引时逐 chunk 调 `encode`
- **现象**：`pipeline.py:43-46` 对每个 chunk 单独 `embedder.embed([chunk.content])`，2075 个 chunk 就是 2075 次前向。
- **根因**：没有攒批；`SentenceTransformer.encode` 本身支持 `batch_size` 批量。
- **处理**：未做。改成先收集 chunk 再分 batch `encode`（如 32/64）能省掉大部分时间。
- **现状**：【未解决·P2】

---

## 11. 概念澄清与工程习惯

这些会话没有踩坑，但结论对后续开发有用。

| 主题 | 结论 |
|---|---|
| git 拉取合并 | `git pull` = fetch + merge/rebase。只读跟远端用 `--ff-only`；个人分支用 `--rebase`；共享 main 禁止自动 merge；特性分支合主干用 `git merge --no-ff`。可一次性配 `pull.ff only`、`rebase.autoStash true`、`merge.conflictStyle zdiff3`，但**不要全局默认 rebase**——会重写别人已推送的提交 |
| merge vs rebase | merge 保留真实分叉 + 合并提交；rebase 复制提交、改写 hash，历史变直线。已推送到共享分支的提交绝不能 rebase |
| 类型检查严格度 | 仓库没配检查器。mypy 逐档打开 `check_untyped_defs` → `disallow_untyped_defs` → `--strict`；Pylance 用 `typeCheckingMode: off/basic/standard/strict`。faiss / sentence-transformers / rank-bm25 无类型桩，需要在 `diagnosticSeverityOverrides` 里降噪 |
| `hash_map` 类属性当单例 | 模块只 import 一次，类属性 dict 等于进程内全局单例；但实例上 `=` 赋值会遮蔽类属性，重置要用 `.clear()`；多进程各一份，多线程需加锁 |
| VS Code 隐藏 `.venv` | `.vscode/settings.json` 加 `"files.exclude": {"**/.venv": true}`；全局搜索还需 `search.exclude` |
| NumPy `shape` | `shape` 是按维度顺序的长度元组，`len(a) == shape[0]`；0 维标量 `len()` 抛 `TypeError: len() of unsized object`。嵌入维度统一用 `emb.shape[-1]`，对 `(d,)` 与 `(n,d)` 都成立 |
| ndarray 序列化 | pickle / `np.save` 保留 dtype 与 shape；`savez_compressed` 适合多数组；`tobytes` 要自带 shape/dtype；`json.tolist` 会丢 dtype；object dtype 需 `allow_pickle=True` |
| pytest 参数 | `-v` 详细列用例，`-q` 安静，`-s` 关闭 stdout 捕获（调试时看 `print` 必用，或 `-rA`）；默认捕获下通过用例的 `print` 不显示 |
| `uuid4` 用不了 | 先 `python -c "import uuid; print(uuid.__file__)"`：若指向项目内同名文件，说明标准库被遮蔽，改名并删 `__pycache__` |
| Python 匿名内部类 | 没有 Java 那种语法；最接近的是 `type("", (Base,), {...})()`；单方法接口直接传函数即可 |

---

## 12. 遗留问题清单（按优先级）

| 优先级 | 问题 | 位置 |
|---|---|---|
| P0 | top-3 出现同一道菜的重复父文档（MMR 只在 chunk 粒度去重） | `rag/retriever.py:36-39` |
| P0 | 没有评测集，调参全凭感觉；建议先做 30–50 条查询的命中率/答案准确率基线 | 无 |
| P1 | 没有流式输出，单次问答体感 17 s | `rag/genernator.py:90-95`、`main.py:19-20` |
| P1 | `<recipe source>` 未真正包裹，模型分不清资料边界 | `rag/pipeline.py:78` |
| P1 | 测试写生产 `index/`，跑一次覆盖线上索引 | `tests/test_vector_store.py` |
| P2 | 重建索引逐 chunk encode，未批量化 | `rag/pipeline.py:43-46` |
| P2 | `test_embedder.py` 只 return 不断言 | `tests/test_embedder.py` |
| P2 | 无多轮对话，Prompt 的"记住约束"无实际支撑 | `rag/pipeline.py:55-80` |
| P2 | PDF 依赖 `unstructured` 未装；`langchain-community` 已 sunset | `rag/document_parser.py:44` |
| P3 | 索引保存非原子；BM25 每次启动重建 | `rag/vector_store.py:38-68` |
| P3 | 代码里遗留调试注释与未使用的 `Config.__post_init__` | `config.py:7-11` |

## 13. 经验条目

1. **静默失败最贵**：`rglob` 空目录返回 `[]`、`faiss.write_index(None)` 写 `"null"`、`faiss.search` 返回 `-1` 被负索引吃掉——三个"不报错"叠在一起，把 5 分钟能发现的配置错误伪装成检索算法 bug。凡是"没数据也应该炸"的地方，补前置校验。
2. **路径语义要单一**：`index_path` 既是目录又是文件，直接导致 `Permission denied` 误判与两轮无效排查。
3. **先验证再归因**：`PermissionError` 先怀疑权限，也可能只是 `fopen` 打开了目录；先 `icacls`、`whoami /groups`、`os.listdir` 各验证一遍，再改代码或改权限。
4. **测试要能失败**：调试 `return`、只 `return` 不断言、断言写死调试返回值，都会把 bug 固化成"预期行为"。
5. **分数不能直接混用**：BM25、余弦、cross-encoder sigmoid 三者量纲不同，融合前想清楚是"按名次（RRF）"还是"归一化后加权"。
6. **检索去重要在父文档层再做一次**：chunk 级 MMR 只保证片段不相似，不保证不来自同一道菜。
