# Third-Party Source Notices

This project vendors selected source from permissively licensed GitHub repositories.

## local-llm-pdf-ocr

- Repository: https://github.com/ahnafnafee/local-llm-pdf-ocr
- License: MIT
- Local license copy: `third_party/licenses/local-llm-pdf-ocr-MIT-LICENSE`
- Vendored use: `app/vendor/local_llm_pdf_ocr/aligner.py`
- Notes: DP text-to-box alignment was copied from `src/pdf_ocr/core/aligner.py` and patched only to remove Surya detection imports. GPL Surya code is not vendored into core.

## RAG-Anything

- Repository: https://github.com/HKUDS/RAG-Anything
- License: MIT
- Local license copy: `third_party/licenses/RAG-Anything-MIT-LICENSE`
- Vendored use: `app/vendor/raganything/cache_keys.py`
- Notes: cache-key normalization helpers were copied from `raganything/query.py` and `raganything/processor.py`.

## PaperQA2

- Repository: https://github.com/Future-House/paper-qa
- License: Apache-2.0
- Local license copy: `third_party/licenses/paper-qa-APACHE-2.0-LICENSE`
- Vendored use: `app/vendor/paperqa/agent_flow.py`
- Notes: the chat pipeline step ordering follows the deterministic `run_fake_agent` flow: propose searches, gather evidence, generate answer, complete.
