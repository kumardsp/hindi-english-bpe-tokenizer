import os
import json
import time
import pickle
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple, Iterable, Optional, Union
import regex as re
from importlib.resources import files

# Optional streaming dependencies (only needed for stream_sangraha_hindi)
try:
    from datasets import load_dataset 
    from requests.exceptions import RequestException
    from aiohttp.client_exceptions import ClientError

    _HAS_STREAMING_DEPS = True 
except ImportError:
    _HAS_STREAMING_DEPS = False


# Module-level worker state for fast parallel batch encoding
_WORKER_TOKENIZER: Optional["HindiBPETokenizer"] = None


def _init_worker(tokenizer: "HindiBPETokenizer") -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = tokenizer


def _encode_worker(args: Tuple[str, bool, bool]) -> List[int]:
    text, add_bos, add_eos = args
    return _WORKER_TOKENIZER.encode(text, add_bos=add_bos, add_eos=add_eos)


class HindiBPETokenizer:
    """
    Production-grade, from-scratch Byte-Level BPE Tokenizer tailored for Devanagari Hindi.
    """

    # GPT-4 style Unicode pattern preserving Devanagari marks (\p{M}) alongside letters (\p{L})
    # Pure Devanagari pre-tokenization regex (no English contractions or ASCII digits)
    SPLIT_PATTERN = re.compile(
        r"""[^\r\n\u0900-\u097F\uA8E0-\uA8FF]?[\u0900-\u097F\uA8E0-\uA8FF\u200C\u200D]+| ?[^\s\u0900-\u097F\uA8E0-\uA8FF]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    # Matches anything outside (Devanagari \u0900-\u097F, Devanagari Extended \uA8E0-\uA8FF, whitespace, and standard punctuation)
    NON_HINDI_RE = re.compile(r"[^\u0900-\u097F\uA8E0-\uA8FF\u200C\u200D\s.,!?\"'()\-:;।॥]+")
    
    # Matches consecutive horizontal spaces left behind after stripping non-Hindi words
    MULTI_SPACE_RE = re.compile(r" {2,}")
    
    # Matches actual Devanagari characters (used to measure document purity)
    DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF]")
    
    DEFAULT_SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>", "<mask>"]

    def __init__(self, special_tokens: Optional[List[str]] = None):
        self._special_token_list: List[str] = (
            list(dict.fromkeys(special_tokens))
            if special_tokens is not None
            else list(self.DEFAULT_SPECIAL_TOKENS)
        )
        # Base 256 UTF-8 byte vocabulary
        self._vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._inverse_vocab: Dict[bytes, int] = {bytes([i]): i for i in range(256)}
        self._merges: Dict[Tuple[int, int], int] = {}
        self._special_tokens: Dict[str, int] = {}
        self._special_regex: Optional[re.Pattern] = None

        self._register_special_tokens(self._special_token_list)

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        """Total number of tokens (256 base bytes + learned merges + special tokens)."""
        return len(self._vocab)

    @property
    def vocabulary(self) -> Dict[int, str]:
        """Mapping of Token ID -> Human-readable UTF-8 string representation."""
        return {
            idx: tok_bytes.decode("utf-8", errors="replace")
            for idx, tok_bytes in self._vocab.items()
        }

    @property
    def raw_vocabulary(self) -> Dict[int, bytes]:
        """Mapping of Token ID -> Exact raw UTF-8 bytes."""
        return dict(self._vocab)

    @property
    def inverse_vocabulary(self) -> Dict[str, int]:
        """Mapping of UTF-8 token string -> Token ID."""
        inv: Dict[str, int] = {}
        for idx, tok_bytes in self._vocab.items():
            decoded = tok_bytes.decode("utf-8", errors="replace")
            if decoded not in inv:
                inv[decoded] = idx
        inv.update(self._special_tokens)
        return inv

    @property
    def merges(self) -> Dict[Tuple[int, int], int]:
        """Ordered dictionary of learned BPE byte-pair merges: (id1, id2) -> new_id."""
        return dict(self._merges)

    @property
    def special_tokens(self) -> Dict[str, int]:
        """Mapping of special token string -> Token ID."""
        return dict(self._special_tokens)

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------
    def _register_special_tokens(self, tokens: List[str]) -> None:
        """Registers special tokens into the vocabulary without colliding with learned merges."""
        for tok in tokens:
            if tok not in self._special_tokens:
                tok_bytes = tok.encode("utf-8")
                new_id = len(self._vocab)
                self._vocab[new_id] = tok_bytes
                self._inverse_vocab[tok_bytes] = new_id
                self._special_tokens[tok] = new_id

        if self._special_tokens:
            escaped = [
                re.escape(k)
                for k in sorted(self._special_tokens.keys(), key=len, reverse=True)
            ]
            self._special_regex = re.compile("(" + "|".join(escaped) + ")")

    def add_special_tokens(self, new_tokens: List[str]) -> None:
        """Dynamically adds new special tokens at any point."""
        for tok in new_tokens:
            if tok not in self._special_token_list:
                self._special_token_list.append(tok)
        self._register_special_tokens(new_tokens)
        
    def _is_pure_hindi_doc(self, text: str, min_ratio: float = 0.85) -> bool:
        """Returns True only if at least `min_ratio` of non-whitespace characters are Devanagari."""
        non_ws = re.sub(r"\s+", "", text)
        if not non_ws:
            return False
        dev_chars = len(self.DEVANAGARI_CHAR_RE.findall(non_ws))
        return (dev_chars / len(non_ws)) >= min_ratio

    def _normalize_and_pretokenize(self, text: str) -> List[str]:
        """Applies NFC normalization, strips any remaining non-Hindi characters, and splits into chunks."""
        text = unicodedata.normalize("NFC", text)
        # Remove all non-Hindi words and characters before training
        text = self.NON_HINDI_RE.sub(" ", text)
         # 3. Collapse multiple consecutive spaces into one so vocab doesn't learn multi-space tokens
        text = self.MULTI_SPACE_RE.sub(" ", text)
        return self.SPLIT_PATTERN.findall(text)

    def _encode_chunk_with_current_merges(self, byte_seq: List[int]) -> List[int]:
        """Applies learned merges in priority order to a single UTF-8 byte sequence."""
        while len(byte_seq) >= 2:
            best_pair = None
            best_rank = float("inf")
            for i in range(len(byte_seq) - 1):
                pair = (byte_seq[i], byte_seq[i + 1])
                rank = self._merges.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            new_id = self._merges[best_pair]
            p0, p1 = best_pair
            merged: List[int] = []
            i = 0
            while i < len(byte_seq):
                if i < len(byte_seq) - 1 and byte_seq[i] == p0 and byte_seq[i + 1] == p1:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(byte_seq[i])
                    i += 1
            byte_seq = merged
        return byte_seq

    # -------------------------------------------------------------------------
    # Resilient Hugging Face Sangraha Streamer
    # -------------------------------------------------------------------------
    @staticmethod
    def stream_sangraha_hindi(
        max_docs: int = 250_000,
        split_dir: str = "verified/hin",
        skip_docs: int = 0,
        max_retries: int = 25,
        base_wait: float = 2.0,
    ) -> Iterable[str]:
        """
        Streams Hindi documents directly from Hugging Face 'ai4bharat/sangraha'
        without downloading the full 40+ GB dataset to disk, automatically
        recovering from network drops.
        """
        if not _HAS_STREAMING_DEPS:
            raise ImportError(
                "Streaming requires 'datasets', 'requests', and 'aiohttp'. "
                "Install them with: pip install -e '.[train]'"
            )

        valid_docs_yielded = 0
        total_rows_seen = skip_docs
        retries = 0
        saved_state = None

        while valid_docs_yielded < max_docs:
            try:
                ds = load_dataset(
                    "ai4bharat/sangraha",
                    data_dir=split_dir,
                    split="train",
                    streaming=True,
                )

                if saved_state is not None:
                    ds.load_state_dict(saved_state)
                elif total_rows_seen > 0:
                    ds = ds.skip(total_rows_seen)

                for row in ds:
                    total_rows_seen += 1
                    retries = 0

                    text = row.get("text", "")
                    if text and text.strip():
                        yield text
                        valid_docs_yielded += 1

                    if total_rows_seen % 500 == 0:
                        saved_state = ds.state_dict()

                    if valid_docs_yielded >= max_docs:
                        return

            except (
                RequestException,
                ClientError,
                ConnectionError,
                TimeoutError,
                OSError,
            ) as e:
                retries += 1
                if retries > max_retries:
                    raise RuntimeError(
                        f"Stream aborted after {max_retries} consecutive network failures "
                        f"(yielded {valid_docs_yielded}/{max_docs} docs)."
                    ) from e

                wait_time = min(base_wait * (2 ** (retries - 1)), 60.0)
                print(
                    f"[Network drop after {valid_docs_yielded} docs]: {type(e).__name__}. "
                    f"Retrying in {wait_time:.0f}s (attempt {retries}/{max_retries})..."
                )
                time.sleep(wait_time)

    # -------------------------------------------------------------------------
    # Training & Checkpointing
    # -------------------------------------------------------------------------
    def train(
        self,
        texts: Iterable[str],
        target_vocab_size: int = 32000,
        min_frequency: int = 2,
        checkpoint_dir: str = "./bpe_checkpoints",
        checkpoint_interval: int = 500,
        resume: bool = True,
    ) -> None:
        """
        Trains or continues training the BPE tokenizer on an iterable of Hindi documents.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_state_path = os.path.join(checkpoint_dir, "checkpoint_state.pkl")
        ckpt_tmp_path = os.path.join(checkpoint_dir, "checkpoint_state.tmp")

        word_seqs: List[List[int]] = []
        word_freqs: List[int] = []

        # 1. Resume from existing checkpoint if available
        resumed_from_ckpt = False
        if resume and os.path.exists(ckpt_state_path):
            print(f"[Checkpoint] Found existing checkpoint at '{ckpt_state_path}'. Resuming...")
            with open(ckpt_state_path, "rb") as f:
                state = pickle.load(f)
            self._vocab = state["vocab"]
            self._inverse_vocab = state["inverse_vocab"]
            self._merges = state["merges"]
            self._special_tokens = state["special_tokens"]
            self._special_token_list = state["special_token_list"]
            word_seqs = state["word_seqs"]
            word_freqs = state["word_freqs"]
            self._register_special_tokens(self._special_token_list)
            resumed_from_ckpt = True
            print(
                f"[Checkpoint] Resumed at vocab_size={self.vocab_size} "
                f"({len(self._merges)} merges)."
            )

        # 2. Stream and pre-tokenize the input text corpus if not resuming mid-run
        if not resumed_from_ckpt:
            print("[Pre-tokenize] Streaming and deduplicating Hindi corpus...")
            t0 = time.time()
            raw_word_counts: Counter = Counter()
            doc_count = 0
            skipped_docs = 0

            for doc in texts:
                parts = self._special_regex.split(doc) if self._special_regex else [doc]
                regular_parts = [p for p in parts if p and p not in self._special_tokens]
                
                # Check Hindi purity only on regular text (ignoring special tokens like <s>, <pad>)
                if not self._is_pure_hindi_doc("".join(regular_parts), min_ratio=0.85):
                    skipped_docs += 1
                    continue
                
                for part in regular_parts:
                    if not part or part in self._special_tokens:
                        continue
                    for chunk in self._normalize_and_pretokenize(part):
                        raw_word_counts[chunk.encode("utf-8")] += 1
                doc_count += 1
                if doc_count % 50_000 == 0:
                    print(
                        f"  Processed {doc_count:,} docs | "
                        f"Unique chunks: {len(raw_word_counts):,}"
                    )

            print(
                f"[Pre-tokenize] Completed {doc_count:,} docs -> "
                f"{len(raw_word_counts):,} unique chunks in {time.time() - t0:.2f}s."
            )

            for word_bytes, freq in raw_word_counts.items():
                seq = list(word_bytes)
                if self._merges:
                    seq = self._encode_chunk_with_current_merges(seq)
                word_seqs.append(seq)
                word_freqs.append(freq)

            self._save_checkpoint(
                ckpt_state_path, ckpt_tmp_path, checkpoint_dir, word_seqs, word_freqs
            )

        if self.vocab_size >= target_vocab_size:
            print(
                f"[Info] Current vocab_size ({self.vocab_size}) already meets or exceeds "
                f"target_vocab_size ({target_vocab_size}). Nothing to train."
            )
            return

        # 3. Build initial pair frequencies & inverted index
        print("[Index] Building pair frequency tables...")
        pair_counts: Counter = Counter()
        pair_to_words: Dict[Tuple[int, int], set] = defaultdict(set)

        for w_idx, (seq, freq) in enumerate(zip(word_seqs, word_freqs)):
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(w_idx)

        # 4. Iterative BPE Merge Loop
        merges_needed = target_vocab_size - self.vocab_size
        print(
            f"[Train] Starting BPE merges: current={self.vocab_size}, "
            f"target={target_vocab_size} ({merges_needed} merges)..."
        )
        t_start = time.time()
        step = 0

        while self.vocab_size < target_vocab_size and pair_counts:
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_frequency:
                print(
                    f"[Stop] Highest pair frequency ({best_freq}) < "
                    f"min_frequency ({min_frequency})."
                )
                break

            new_id = len(self._vocab)
            p0, p1 = best_pair
            new_bytes = self._vocab[p0] + self._vocab[p1]

            self._vocab[new_id] = new_bytes
            self._inverse_vocab[new_bytes] = new_id
            self._merges[best_pair] = new_id

            affected_words = list(pair_to_words.pop(best_pair, ()))
            del pair_counts[best_pair]

            for w_idx in affected_words:
                seq = word_seqs[w_idx]
                freq = word_freqs[w_idx]
                if len(seq) < 2:
                    continue

                for i in range(len(seq) - 1):
                    old_pair = (seq[i], seq[i + 1])
                    if old_pair != best_pair:
                        pair_counts[old_pair] -= freq
                        if pair_counts[old_pair] <= 0:
                            del pair_counts[old_pair]
                            pair_to_words.pop(old_pair, None)

                new_seq: List[int] = []
                i = 0
                while i < len(seq):
                    if i < len(seq) - 1 and seq[i] == p0 and seq[i + 1] == p1:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                word_seqs[w_idx] = new_seq

                for i in range(len(new_seq) - 1):
                    npair = (new_seq[i], new_seq[i + 1])
                    pair_counts[npair] += freq
                    pair_to_words[npair].add(w_idx)

            step += 1
            if step % 250 == 0:
                sample_str = new_bytes.decode("utf-8", errors="replace")
                elapsed = time.time() - t_start
                print(
                    f"  Vocab: {self.vocab_size}/{target_vocab_size} | "
                    f"Merged: '{sample_str}' (freq={best_freq:,}) | {elapsed:.1f}s"
                )

            if step % checkpoint_interval == 0:
                self._save_checkpoint(
                    ckpt_state_path, ckpt_tmp_path, checkpoint_dir, word_seqs, word_freqs
                )

        self._save_checkpoint(
            ckpt_state_path, ckpt_tmp_path, checkpoint_dir, word_seqs, word_freqs
        )
        print(
            f"[Complete] Training finished! Final vocab_size={self.vocab_size} "
            f"in {time.time() - t_start:.2f}s."
        )

    def _save_checkpoint(
        self,
        ckpt_state_path: str,
        ckpt_tmp_path: str,
        checkpoint_dir: str,
        word_seqs: List[List[int]],
        word_freqs: List[int],
    ) -> None:
        """Atomically writes binary resume state + human-readable JSON artifacts."""
        state = {
            "vocab": self._vocab,
            "inverse_vocab": self._inverse_vocab,
            "merges": self._merges,
            "special_tokens": self._special_tokens,
            "special_token_list": self._special_token_list,
            "word_seqs": word_seqs,
            "word_freqs": word_freqs,
        }
        with open(ckpt_tmp_path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(ckpt_tmp_path, ckpt_state_path)
        self.save(checkpoint_dir)

    # -------------------------------------------------------------------------
    # Encode, Batch Encode, File Encode & Decode
    # -------------------------------------------------------------------------
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encodes any Hindi (or mixed) document into a list of integer token IDs."""
        if not text:
            ids: List[int] = []
        else:
            ids = []
            chunk_cache: Dict[str, List[int]] = {}
            parts = self._special_regex.split(text) if self._special_regex else [text]

            for part in parts:
                if not part:
                    continue
                if part in self._special_tokens:
                    ids.append(self._special_tokens[part])
                else:
                    for chunk in self._normalize_and_pretokenize(part):
                        cached = chunk_cache.get(chunk)
                        if cached is None:
                            byte_ids = list(chunk.encode("utf-8"))
                            cached = self._encode_chunk_with_current_merges(byte_ids)
                            chunk_cache[chunk] = cached
                        ids.extend(cached)

        if add_bos and "<s>" in self._special_tokens:
            ids = [self._special_tokens["<s>"]] + ids
        if add_eos and "</s>" in self._special_tokens:
            ids = ids + [self._special_tokens["</s>"]]
        return ids

    def encode_batch(
        self,
        texts: List[str],
        add_bos: bool = False,
        add_eos: bool = False,
        num_workers: int = 4,
    ) -> List[List[int]]:
        """Encodes a list of Hindi documents in parallel across multiple CPU cores."""
        if len(texts) < 64 or num_workers <= 1:
            return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(self,),
        ) as executor:
            tasks = ((t, add_bos, add_eos) for t in texts)
            return list(executor.map(_encode_worker, tasks, chunksize=64))

    def encode_file(
        self,
        file_path: Union[str, Path],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Reads and encodes any UTF-8 Hindi text file from disk."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return self.encode(content, add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decodes a list of token IDs back into a clean UTF-8 Hindi string."""
        special_ids = set(self._special_tokens.values()) if skip_special_tokens else set()
        unk_bytes = self._vocab.get(self._special_tokens.get("<unk>", -1), b"")

        byte_chunks = []
        for idx in ids:
            if idx in special_ids:
                continue
            byte_chunks.append(self._vocab.get(idx, unk_bytes))
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> List[str]:
        """Returns the list of human-readable subword token strings for a Hindi text."""
        return [
            self._vocab[idx].decode("utf-8", errors="replace")
            for idx in self.encode(text)
        ]

    # -------------------------------------------------------------------------
    # Lossless Save & Load
    # -------------------------------------------------------------------------
    def save(self, save_dir: Union[str, Path]) -> None:
        """Atomically saves vocabulary, merges, and special tokens to save_dir."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        merges_list = [[p0, p1, new_id] for (p0, p1), new_id in self._merges.items()]
        vocab_serialized = {
            str(idx): tok_bytes.decode("latin1")
            for idx, tok_bytes in self._vocab.items()
        }

        payload = {
            "version": "1.0",
            "type": "HindiByteLevelBPE",
            "vocab_size": self.vocab_size,
            "special_tokens": self._special_tokens,
            "special_token_list": self._special_token_list,
            "merges": merges_list,
            "vocab": vocab_serialized,
        }

        tmp_file = save_path / "tokenizer.json.tmp"
        final_file = save_path / "tokenizer.json"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_file, final_file)

    @classmethod
    def load(cls, load_dir: Union[str, Path]) -> "HindiBPETokenizer":
        """Loads a saved HindiBPETokenizer from load_dir."""
        final_file = Path(load_dir) / "tokenizer.json"
        if not final_file.exists():
            raise FileNotFoundError(f"No tokenizer found at '{final_file}'.")

        with open(final_file, "r", encoding="utf-8") as f:
            payload = json.load(f)

        instance = cls(special_tokens=payload.get("special_token_list", []))
        instance._vocab = {
            int(idx): tok_str.encode("latin1")
            for idx, tok_str in payload["vocab"].items()
        }
        instance._inverse_vocab = {v: k for k, v in instance._vocab.items()}
        instance._merges = {
            (int(p0), int(p1)): int(new_id)
            for p0, p1, new_id in payload["merges"]
        }
        instance._special_tokens = {
            k: int(v) for k, v in payload["special_tokens"].items()
        }
        instance._special_token_list = list(payload.get("special_token_list", []))
        instance._register_special_tokens(instance._special_token_list)
        return instance
    
    @classmethod
    def from_pretrained(cls):
        checkpoint_path = files("hindi_bpe").joinpath("pretrained")
        return cls.load(str(checkpoint_path))
    
    # -------------------------------------------------------------------------
    # Full Vocabulary & Round-Trip Quality Audit
    # -------------------------------------------------------------------------
    def run_full_vocab_audit(self, preview_limit: int = 20) -> List[Tuple[int, str, bytes]]:
        """
        Runs a comprehensive universal quality audit on the vocabulary:
        1. Structural & merge consistency
        2. Pure Devanagari purity, matra-leading & whitespace bloat checks
        3. First and last learned merges progression
        4. Cross-domain round-trip & fertility (General, Legal, Scientific, Conversational)
        5. NFD/NFC equivalence, morphology splits, special-token boundary & batch parity
        """
        special_ids = set(self._special_tokens.values())

        # 1. Structural & Merge Consistency
        expected_size = 256 + len(self._special_tokens) + len(self._merges)
        unique_bytes = len(set(self._vocab.values()))
        print("\n=== 1. STRUCTURAL INTEGRITY ===")
        print(f"  Total vocab size   : {self.vocab_size:,} (expected: {expected_size:,})")
        print(f"  Unique byte entries: {unique_bytes:,}")
        assert self.vocab_size == expected_size, (
            f"Vocab size mismatch! Got {self.vocab_size}, expected {expected_size}"
        )
        assert unique_bytes == self.vocab_size, "Duplicate byte sequences found in _vocab!"

        # 2. Pure Devanagari, Matra-Leading & Whitespace Bloat Check
        non_hindi_tokens: List[Tuple[int, str, bytes]] = []
        matra_leading: List[Tuple[int, str]] = []
        whitespace_tokens: List[Tuple[int, str]] = []
        partial_byte_tokens = 0

        for idx, b in self._vocab.items():
            if idx < 256 or idx in special_ids:
                continue

            txt = b.decode("utf-8", errors="replace")
            clean_txt = txt.replace("\ufffd", "")

            if not clean_txt:
                partial_byte_tokens += 1
                continue

            if self.NON_HINDI_RE.search(clean_txt):
                non_hindi_tokens.append((idx, clean_txt, b))

            if clean_txt.strip() == "":
                whitespace_tokens.append((idx, repr(clean_txt)))
            elif unicodedata.category(clean_txt[0]) in ("Mn", "Mc") and len(clean_txt) > 1:
                matra_leading.append((idx, clean_txt))

        print("\n=== 2. PURE DEVANAGARI & TOKEN QUALITY ===")
        print(f"  Partial UTF-8 prefix tokens : {partial_byte_tokens:,}")
        print(f"  Non-Hindi merged tokens     : {len(non_hindi_tokens):,}")
        print(f"  Whitespace-only tokens      : {len(whitespace_tokens)} -> {whitespace_tokens[:10]}")
        print(f"  Matra-leading tokens        : {len(matra_leading)} (sample: {matra_leading[:10]})")

        if non_hindi_tokens:
            print(f"  [WARN] Non-Hindi tokens found (showing up to {preview_limit}):")
            for idx, t, raw in non_hindi_tokens[:preview_limit]:
                print(f"    ID {idx:5d}: {t!r:15s} (raw: {raw})")
        else:
            print("  [PASS] 100% pure Devanagari vocabulary!")

        # 3. First & Last Merges Progression
        print("AUDIT #3")
        merged_ids = sorted(i for i in self._vocab if i >= 256 and i not in special_ids)
        if merged_ids:
            first_15 = [self._vocab[i].decode("utf-8", errors="replace") for i in merged_ids[:15]]
            last_15 = [self._vocab[i].decode("utf-8", errors="replace") for i in merged_ids[-15:]]
            print("\n=== 3. MERGE PROGRESSION ===")
            print(f"  First 15 merges : {first_15}")
            print(f"  Last 15 merges  : {last_15}")

        # 4. Cross-Domain Round-Trip & Fertility Test
        domain_sentences = {
            "General"       : "भारत एक विशाल और विविधताओं से भरा देश है।",
            "Conversational": "अरे भाई, कल शाम को तुम कहाँ चले गए थे? मैंने तुम्हें बहुत ढूँढा!",
            "Legal/Admin"   : "संविधान के अनुच्छेद २१ के अंतर्गत प्रत्येक नागरिक को जीवन का अधिकार प्राप्त है।",
            "Science/Tech"  : "प्रकाश-संश्लेषण की प्रक्रिया में पौधे सूर्य के प्रकाश से ऊर्जा बनाते हैं।",
            "Nukta/Conjunct": "फ़ैज़ अहमद फ़ैज़ की ग़ज़लें, क्षत्रिय, त्रिशूल और ज्ञानी - ये उत्कृष्ट उदाहरण हैं॥",
        }

        print("\n=== 4. CROSS-DOMAIN ROUND-TRIP & FERTILITY ===")
        total_words = 0
        total_content_tokens = 0
        for domain, s in domain_sentences.items():
            nfc_s = unicodedata.normalize("NFC", s)
            ids_with_special = self.encode(nfc_s, add_bos=True, add_eos=True)
            decoded = self.decode(ids_with_special, skip_special_tokens=True)

            assert decoded == nfc_s, (
                f"Round-trip failed in {domain}!\n  Orig: {nfc_s!r}\n  Dec : {decoded!r}"
            )

            content_token_count = len(ids_with_special) - 2
            words = len(nfc_s.split())
            total_words += words
            total_content_tokens += content_token_count
            print(
                f"  [{domain:14s} | {content_token_count:2d} toks / {words:2d} words "
                f"({content_token_count / words:.2f})] {nfc_s}"
            )

        print(f"\n  Overall Average Fertility : {total_content_tokens / total_words:.2f} tokens/word")

        # 5. Universal Edge Cases: NFD Equivalence, Morphology, Special Boundaries & Batch Parity
        print("\n=== 5. UNIVERSAL COMPATIBILITY CHECKS ===")
        # 5a. NFD vs NFC invariance
        nfd_sample = unicodedata.normalize("NFD", domain_sentences["Nukta/Conjunct"])
        nfc_sample = unicodedata.normalize("NFC", domain_sentences["Nukta/Conjunct"])
        assert self.encode(nfd_sample) == self.encode(nfc_sample), "NFD vs NFC encoding mismatch!"
        print("  [PASS] NFD == NFC encoding equivalence")

        # 5b. Special token boundary isolation (no spaces around special tokens)
        boundary_text = "<s>नमस्ते भारत</s><pad>"
        b_ids = self.encode(boundary_text)
        assert b_ids[0] == self._special_tokens["<s>"]
        assert b_ids[-2] == self._special_tokens["</s>"]
        assert b_ids[-1] == self._special_tokens["<pad>"]
        assert self.decode(b_ids, skip_special_tokens=False) == boundary_text
        print("  [PASS] Special token boundary isolation")

        # 5c. Batch encode parity
        all_sents = list(domain_sentences.values())
        single_res = [self.encode(t, add_bos=True, add_eos=True) for t in all_sents]
        batch_res = self.encode_batch(all_sents, add_bos=True, add_eos=True, num_workers=2)
        assert single_res == batch_res, "encode_batch() output differs from encode()!"
        print("  [PASS] Single vs. batch encoding parity")

        # 5d. Morphological inflection sample
        morph_words = ["लड़का", "लड़के", "लड़कियाँ", "लड़कियों", "करना", "करता", "करती", "करेंगे"]
        morph_splits = {w: self.tokenize(w) for w in morph_words}
        print(f"  Morphology splits : {morph_splits}")
        print("\n  [ALL CHECKS PASSED] Tokenizer is verified for universal Hindi usage!")
        
        # 5e. Edge-case inputs & out-of-range decode safety
        assert self.encode("") == []
        assert self.encode("", add_bos=True, add_eos=True) == [
            self._special_tokens["<s>"],
            self._special_tokens["</s>"],
        ]
        assert isinstance(self.decode([-1, 999_999]), str)
        print("  [PASS] Empty string & out-of-range ID decode safety")

        # 5f. Reachability check: verify learned tokens aren't blocked by SPLIT_PATTERN
        unreachable = 0
        for idx, b in self._vocab.items():
            if idx < 256 or idx in special_ids:
                continue
            try:
                tok_str = b.decode("utf-8")
            except UnicodeDecodeError:
                continue  # partial multi-byte prefix (e.g. b'\xe0\xa4')
            # A complete token string should re-encode into 1 token (itself)
            if len(self.encode(tok_str)) != 1:
                unreachable += 1
        print(f"  Unreachable merged tokens   : {unreachable:,}")

        # 5g. GPU Tensor Core alignment check
        aligned_128 = (self.vocab_size % 128 == 0)
        print(f"  GPU 128-multiple alignment  : {aligned_128} (vocab_size={self.vocab_size})")

        return non_hindi_tokens
    
    def promote_to_pretrained(self) -> Path:
        """
        Audits `self` via `run_full_vocab_audit()` and atomically saves `tokenizer.json`
        directly into the package's `pretrained/` directory.
        """
        # Run complete structural, Devanagari purity, merge progression, and fertility audit
        non_hindi = self.run_full_vocab_audit()
        if non_hindi:
            raise ValueError(
                f"Refusing to promote tokenizer: found {len(non_hindi)} non-Hindi tokens."
            )

        dest_dir = Path(str(files("hindi_bpe").joinpath("pretrained")))
        self.save(dest_dir)
        final_file = dest_dir / "tokenizer.json"
        print(f"\n[Promoted] Verified tokenizer saved to '{final_file}'.")
        return final_file

if __name__ == "__main__":
    tokenizer = HindiBPETokenizer(
        special_tokens=["<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>"]
    )

    hindi_corpus_stream = tokenizer.stream_sangraha_hindi(
        max_docs=300_000,
        split_dir="verified/hin",
    )

    print("Started training........")
    
    tokenizer.train(
        texts=hindi_corpus_stream,
        target_vocab_size=32000,
        min_frequency=2,
        checkpoint_dir="./hindi_bpe_checkpoints",
        checkpoint_interval=500,
        resume=True, 
    )
    
    print("Completed training.")

    tokenizer.save("./hindi_bpe_final")

    loaded_tok = HindiBPETokenizer.load("./hindi_bpe_final")
    print("\n--- Tokenizer Properties ---")
    print("Vocab Size:", loaded_tok.vocab_size)
    print("Total Learned Merges:", len(loaded_tok.merges))
    print("Special Tokens:", loaded_tok.special_tokens)
    print("ID of 'भारत':", loaded_tok.inverse_vocabulary.get("भारत"))

    promoted_path = loaded_tok.promote_to_pretrained()
    reloaded_pretrained = HindiBPETokenizer.from_pretrained()
    assert reloaded_pretrained.vocab_size == loaded_tok.vocab_size
    assert reloaded_pretrained.merges == loaded_tok.merges
    print(f"[Verified] `from_pretrained()` successfully loaded {reloaded_pretrained.vocab_size:,} tokens from '{promoted_path}'.")

