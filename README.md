# Hindi-English Byte-Level BPE Tokenizer Suite (Built from Scratch)

A standalone, installable **Byte-Level Byte-Pair Encoding (BPE)** tokenization library engineered from scratch in Python for **Devanagari Hindi** and **English** Neural Machine Translation (NMT) and Large Language Model (LLM) pipelines.

---

### Architectural Highlights

1. **Three-Tier Multi-Package Architecture (`hindi_bpe`, `english_bpe`, `bilingual_bpe`):**
   * **`HindiBPETokenizer` (32k Pure Devanagari):** Trained exclusively on Devanagari corpora with explicit script-purity governance (`verify_pure_hindi_vocab.py`) to prevent Latin character contamination and eliminate Unicode fragmentation.
   * **`EnglishBPETokenizer` (32k Pure English):** Dedicated Latin/ASCII byte-level BPE model with isolated merge tables.
   * **`HindiEnglishBPETokenizer` (Unified Collision-Free Bilingual Engine):** Combines both 32k tokenizers into a single deterministic vocabulary space without ID collisions or retraining.

2. **Collision-Free Unified ID Layout:**
   ```text
   [ 0 ... 255 ]               -> Shared Base UTF-8 Bytes
   [ 256 ... base_offset - 1 ] -> Shared Control Tokens (<pad>, <s>, </s>, <sep>, <unk>)
   [ base_offset ... en_end ]  -> Pure English Merged Subwords (Unshifted IDs)
   [ en_end + 1 ... total - 1] -> Pure Hindi Merged Subwords (Shifted by _hi_id_shift)
   ```

3. **Script-Aware Routing & Leading-Space Preservation:**
   * Uses Unicode range regex segmentation (`[\u0900-\u097F\uA8E0-\uA8FF\u200C\u200D]+`) to route Devanagari spans to `HindiBPETokenizer` and Latin spans to `EnglishBPETokenizer`, preserving leading whitespace so BPE merge boundaries match standalone training 100%.

4. **High-Throughput Multiprocessing & Translation Formatting:**
   * Built-in `ProcessPoolExecutor` batch encoders (`encode_batch`, `encode_hi_to_en_batch`) for multi-core dataset preparation.
   * Native `encode_hi_to_en_pair()` helper formatting `[<s>] + hi_ids + [<sep>] + en_ids + [</s>]` with `-100` source-prompt label masking for autoregressive translation training.

---

### Repository Structure

```text
hindi-english-bpe-tokenizer/
├── hindi_bpe/
│   ├── hindiBPE_tokenizer.py        # Pure Devanagari Byte-Level BPE implementation
│   ├── verify_pure_hindi_vocab.py   # Script-purity & vocabulary governance audit script
│   └── pretrained/                  # Bundled Hindi BPE package artifacts (*.json)
├── english_bpe/
│   ├── englishBPE_tokenizer.py      # Pure English Byte-Level BPE implementation
│   └── pretrained/                  # Bundled English BPE package artifacts (*.json)
├── bilingual_bpe/
│   ├── bilingualBPE_tokenizer.py    # Unified script-routed bilingual BPE coordinator
│   └── pretrained/                  # Bundled bilingual metadata & artifacts
├── hindi_bpe_final/                 # Exported production Hindi tokenizer.json
├── english_bpe_final/               # Exported production English tokenizer.json
├── bilingual_bpe_final/             # Exported production bilingual artifacts & metadata
├── pyproject.toml                   # Multi-package setuptools config with bundled package-data
└── requirements.txt
```

---

### Installation Across Virtual Environments

Because all pretrained vocabulary and merge files (`pretrained/*.json`) are bundled as Python package data in `pyproject.toml`, you can install this suite directly into any downstream NMT or LLM virtual environment:

#### Option A: Install Directly from GitHub
```bash
pip install git+https://github.com/kumardsp/hindi-english-bpe-tokenizer

```

#### Option B: Local Editable Install (Ubuntu / VSCode Development)
```bash
pip install -e . --no-build-isolation --no-deps
```

---

### Quickstart & Verification

#### 1. Standalone Hindi & English Tokenizers (Encoder-Decoder NMT)
```python
from hindi_bpe import HindiBPETokenizer
from english_bpe import EnglishBPETokenizer

hi_tok = HindiBPETokenizer.from_pretrained()
en_tok = EnglishBPETokenizer.from_pretrained()

hi_ids = hi_tok.encode("भारत एक विशाल देश है।", add_bos=True, add_eos=True)
hi_text = hi_tok.decode(hi_ids, skip_special_tokens=True)

en_ids = en_tok.encode("India is a vast country.", add_bos=True, add_eos=True)
```

#### 2. Unified Bilingual Tokenizer (Decoder-Only / Mixed-Script Pipelines)
```python
from bilingual_bpe import HindiEnglishBPETokenizer

bilingual_tok = HindiEnglishBPETokenizer()

# Encode mixed Hindi-English text seamlessly
ids = bilingual_tok.encode("मुझे Data Science और AI पसंद है", add_bos=True, add_eos=True)

# Format Hindi -> English pair with -100 prompt masking for training
sample = bilingual_tok.encode_hi_to_en_pair(
    hindi_src="भारत एक विशाल देश है।",
    english_tgt="India is a vast country."
)
```

---

*Architected & engineered by **Kumardsp** — Principal AI, Data Science & Data Architecture Consultant (`kumardsp17@gmail.com`).*
