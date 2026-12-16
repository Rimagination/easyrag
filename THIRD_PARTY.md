# 第三方软件及资料

本项目自行编写的代码、说明和合成示例采用 [MIT 协议](LICENSE)。分发 EasyRAG 的副本时请保留相应声明。第三方组件和用户文献仍由其权利人各自授权。

Windows 构建包包含 EasyRAG 源码、清单与安装脚本，不附带 Python、uv、依赖安装包、向量模型、论文、原始数据库或 Codex。默认通过锁文件安装基础依赖。起始安装工具缺失时下载校验过的 [uv 0.11.17](https://pypi.org/project/uv/0.11.17/)，Python 由本机提供或由 uv 准备。运行时库的许可文件随各自安装包保留。自行打包运行库或模型时，请单独核对原项目的许可与再分发要求。

## 标准组件和其他本地工具

Windows 独显安装在同意后准备 [Qwen3-Embedding-0.6B Q8](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF)、[Qwen3-Reranker-0.6B Q8](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF)、[PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) 及所需运行组件，包括 [llama.cpp Vulkan](https://github.com/ggml-org/llama.cpp/releases/tag/b13146)、[PyTorch](https://pytorch.org/)、[TorchVision](https://github.com/pytorch/vision) 和 [Transformers](https://pypi.org/project/transformers/5.27.1/)。版本、下载来源和模型摘要见 `src/easyrag/components.py`、`local_encoder.py` 和 `research.py`。各组件按原项目的许可使用。

- 语义重搜可复用本机 [Ollama](https://github.com/ollama/ollama) 或用户选定的已有模型。可按需选择 [Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) 和 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13146) CPU 运行时。版本和摘要在 src/easyrag/local_encoder.py 中。
- 可选的 Sentence Transformers、用户自备的 Jev-Style 决策模型、表格识别与 OCR 组件均未随包提供。其权重、运行库与输出另按供应方规定处理。
- Codex 和第三方文献服务的账号、数据政策及使用费用由对应提供方决定。本地索引不代表宿主将所有处理限制在本机。

## Windows x64 基础环境

以下列出除 EasyRAG 外 41 项直接或传递依赖的包元数据，供查找原始声明。以具体发行版中的许可及附带组件说明为准。它不覆盖所有可选组件，不能替代逐项法律审查。

| 项目 | 版本 | 包元数据提供的许可标识 |
| --- | --- | --- |
| [PyJWT](https://pypi.org/project/PyJWT/2.15.1/) | 2.15.1 | MIT |
| [annotated-types](https://pypi.org/project/annotated-types/0.8.0/) | 0.8.0 | MIT |
| [anyio](https://pypi.org/project/anyio/4.16.0/) | 4.16.0 | MIT |
| [attrs](https://pypi.org/project/attrs/26.1.0/) | 26.1.0 | MIT |
| [bibtexparser](https://pypi.org/project/bibtexparser/1.4.4/) | 1.4.4 | LGPLv3 or BSD |
| [certifi](https://pypi.org/project/certifi/2026.11.20/) | 2026.11.20 | Mozilla Public License 2.0 (MPL 2.0) |
| [cffi](https://pypi.org/project/cffi/2.1.1/) | 2.1.1 | MIT-0 |
| [charset-normalizer](https://pypi.org/project/charset-normalizer/3.5.3/) | 3.5.3 | MIT |
| [click](https://pypi.org/project/click/8.5.1/) | 8.5.1 | BSD-3-Clause |
| [cryptography](https://pypi.org/project/cryptography/51.0.1/) | 51.0.1 | Apache-2.0 OR BSD-3-Clause |
| [defusedxml](https://pypi.org/project/defusedxml/0.7.1/) | 0.7.1 | Python Software Foundation License |
| [h11](https://pypi.org/project/h11/0.16.0/) | 0.16.0 | MIT License |
| [httpcore](https://pypi.org/project/httpcore/1.0.9/) | 1.0.9 | BSD-3-Clause |
| [httpx](https://pypi.org/project/httpx/0.29.0/) | 0.29.0 | BSD-3-Clause |
| [httpx-sse](https://pypi.org/project/httpx-sse/0.4.3/) | 0.4.3 | MIT |
| [idna](https://pypi.org/project/idna/3.21/) | 3.21 | BSD-3-Clause |
| [jsonschema](https://pypi.org/project/jsonschema/4.26.0/) | 4.26.0 | MIT |
| [jsonschema-specifications](https://pypi.org/project/jsonschema-specifications/2025.9.1/) | 2025.9.1 | MIT |
| [mcp](https://pypi.org/project/mcp/1.30.0/) | 1.30.0 | MIT License |
| [numpy](https://pypi.org/project/numpy/2.4.6/) | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [pdfminer.six](https://pypi.org/project/pdfminer.six/20260107/) | 20260107 | MIT |
| [pdfplumber](https://pypi.org/project/pdfplumber/0.11.11/) | 0.11.11 | MIT License |
| [pillow](https://pypi.org/project/pillow/13.0.0/) | 13.0.0 | MIT-CMU |
| [pycparser](https://pypi.org/project/pycparser/3.12/) | 3.12 | BSD-3-Clause |
| [pydantic](https://pypi.org/project/pydantic/2.14.4/) | 2.14.4 | MIT |
| [pydantic-settings](https://pypi.org/project/pydantic-settings/2.16.4/) | 2.16.4 | MIT |
| [pydantic_core](https://pypi.org/project/pydantic_core/2.50.5/) | 2.50.5 | MIT |
| [pyparsing](https://pypi.org/project/pyparsing/3.3.3/) | 3.3.3 | MIT |
| [pypdf](https://pypi.org/project/pypdf/6.21.4/) | 6.21.4 | BSD-3-Clause |
| [pypdfium2](https://pypi.org/project/pypdfium2/5.15.2/) | 5.15.2 | BSD-3-Clause, Apache-2.0, dependency licenses |
| [python-dotenv](https://pypi.org/project/python-dotenv/1.2.4/) | 1.2.4 | BSD-3-Clause |
| [python-multipart](https://pypi.org/project/python-multipart/0.0.34/) | 0.0.34 | Apache-2.0 |
| [pywin32](https://pypi.org/project/pywin32/312/) | 312 | Python Software Foundation License |
| [referencing](https://pypi.org/project/referencing/0.37.0/) | 0.37.0 | MIT |
| [rpds-py](https://pypi.org/project/rpds-py/2026.9.1/) | 2026.9.1 | MIT |
| [sqlite-vec](https://pypi.org/project/sqlite-vec/0.1.9/) | 0.1.9 | MIT License, Apache License, Version 2.0 |
| [sse-starlette](https://pypi.org/project/sse-starlette/3.7.1/) | 3.7.1 | BSD-3-Clause |
| [starlette](https://pypi.org/project/starlette/1.10.0/) | 1.10.0 | BSD-3-Clause |
| [typing-inspection](https://pypi.org/project/typing-inspection/0.4.5/) | 0.4.5 | MIT |
| [typing_extensions](https://pypi.org/project/typing_extensions/4.16.0/) | 4.16.0 | PSF-2.0 |
| [uvicorn](https://pypi.org/project/uvicorn/0.56.0/) | 0.56.0 | BSD-3-Clause |
