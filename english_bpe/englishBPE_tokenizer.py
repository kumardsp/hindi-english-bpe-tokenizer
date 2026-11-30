import json
import os
import pickle
import shutil
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import regex as re

try:
    from aiohttp import ClientError
    from datasets import load_dataset
    from requests import RequestException

    _HAS_STREAMING_DEPS = True
except ImportError:
    _HAS_STREAMING_DEPS = False


def _init_worker(tokenizer: "EnglishBPETokenizer") -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = tokenizer


def _encode_worker(args: Tuple[str, bool, bool]) -> List[int]:
    text, add_bos, add_eos = args
    return _WORKER_TOKENIZER.encode(text, add_bos=add_bos, add_eos=add_eos)


class EnglishBPETokenizer:
    """
    Production-grade, from-scratch Byte-Level BPE Tokenizer tailored strictly for English.
    """

    # GPT-4 style English pre-tokenization pattern preserving contractions, words, and 1-3 digit numbers
    SPLIT_PATTERN = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    # Matches anything outside printable ASCII English letters, digits, whitespace, and standard punctuation
    NON_ENGLISH_RE = re.compile(
        r"[^A-Za-z0-9\s.,!?\"'()\-:;/@#$%&*+=\[\]{}<>_\\|~`^]+"
    )

    # Matches consecutive horizontal spaces left behind after stripping non-English text
    MULTI_SPACE_RE = re.compile(r" {2,}")

    # Matches core English alphabetic characters (used to measure document purity)
    ENGLISH_CHAR_RE = re.compile(r"[A-Za-z]")

    DEFAULT_SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>", "<mask>"]
    
    # Normalizes curly quotes, dashes, and ellipsis to clean ASCII equivalents
    PUNCT_NORMALIZE_MAP = str.maketrans({
        "\u2018": "'",   # ‘
        "\u2019": "'",   # ’ (curly apostrophe in it’s, don’t)
        "\u201C": '"',   # “
        "\u201D": '"',   # ”
        "\u2013": "-",   # – (en-dash)
        "\u2014": "-",   # — (em-dash)
        "\u2026": "...", # … (ellipsis)
        "\u00A0": " ",   # non-breaking space
    })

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

    def _is_pure_english_doc(self, text: str, min_ratio: float = 0.75) -> bool:
        """Returns True only if at least `min_ratio` of non-whitespace characters are English letters."""
        non_ws = re.sub(r"\s+", "", text)
        if not non_ws:
            return False
        eng_chars = len(self.ENGLISH_CHAR_RE.findall(non_ws))
        return (eng_chars / len(non_ws)) >= min_ratio

    def _normalize_and_pretokenize(self, text: str) -> List[str]:
        """Normalizes Unicode/punctuation, folds accented Latin to ASCII, strips non-English, and splits."""
        # 1. Normalize curly quotes, dashes, and ellipsis to ASCII
        text = text.translate(self.PUNCT_NORMALIZE_MAP)
        # 2. Decompose accented Latin letters (e.g. 'é' -> 'e' + combining accent) and drop combining marks
        text = "".join(
            ch for ch in unicodedata.normalize("NFKD", text)
            if unicodedata.category(ch) != "Mn"
        )
        # 3. Strip any remaining non-English scripts/symbols and collapse spaces
        text = self.NON_ENGLISH_RE.sub(" ", text)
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
    # Corpus Streaming
    # -------------------------------------------------------------------------
    @staticmethod
    def stream_fineweb_edu_english(
        max_docs: int = 300_000,
        subset_name: str = "sample-10BT",
        skip_docs: int = 0,
        max_retries: int = 25,
        base_wait: float = 2.0,
    ) -> Iterable[str]:
        """
        Streams clean English documents directly from Hugging Face 'HuggingFaceFW/fineweb-edu'
        without downloading the full dataset to disk, automatically recovering from network drops.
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
                    "HuggingFaceFW/fineweb-edu",
                    name=subset_name,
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
    # Training
    # -------------------------------------------------------------------------
    def train(
        self,
        texts: Iterable[str],
        target_vocab_size: int = 32000,
        min_frequency: int = 2,
        checkpoint_dir: str = "./english_bpe_checkpoints",
        checkpoint_interval: int = 500,
        resume: bool = True,
    ) -> None:
        """
        Trains or continues training the BPE tokenizer on an iterable of English documents.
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
            print("[Pre-tokenize] Streaming and deduplicating English corpus...")
            t0 = time.time()
            raw_word_counts: Counter = Counter()
            doc_count = 0
            skipped_docs = 0

            for doc in texts:
                parts = self._special_regex.split(doc) if self._special_regex else [doc]
                regular_parts = [p for p in parts if p and p not in self._special_tokens]

                # Check English purity only on regular text (ignoring special tokens like <s>, <pad>)
                if not self._is_pure_english_doc("".join(regular_parts), min_ratio=0.75):
                    skipped_docs += 1
                    continue

                for part in regular_parts:
                    for chunk in self._normalize_and_pretokenize(part):
                        raw_word_counts[chunk.encode("utf-8")] += 1

                doc_count += 1
                if doc_count % 50_000 == 0:
                    print(
                        f"  Processed {doc_count:,} pure docs (skipped {skipped_docs:,}) | "
                        f"Unique chunks: {len(raw_word_counts):,}"
                    )

            print(
                f"[Pre-tokenize] Completed {doc_count:,} docs (skipped {skipped_docs:,}) -> "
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
        """Encodes any English document into a list of integer token IDs."""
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
        """Encodes a list of English documents in parallel across multiple CPU cores."""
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
        """Reads and encodes any UTF-8 English text file from disk."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return self.encode(content, add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decodes a list of token IDs back into a clean UTF-8 English string."""
        special_ids = set(self._special_tokens.values()) if skip_special_tokens else set()
        unk_bytes = self._vocab.get(self._special_tokens.get("<unk>", -1), b"")

        byte_chunks = []
        for idx in ids:
            if idx in special_ids:
                continue
            byte_chunks.append(self._vocab.get(idx, unk_bytes))
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> List[str]:
        """Returns the list of human-readable subword token strings for an English text."""
        return [
            self._vocab[idx].decode("utf-8", errors="replace")
            for idx in self.encode(text)
        ]

    # -------------------------------------------------------------------------
    # Lossless Save, Load & Promotion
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
            "type": "EnglishByteLevelBPE",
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
    def load(cls, load_dir: Union[str, Path]) -> "EnglishBPETokenizer":
        """Loads a saved EnglishBPETokenizer from load_dir."""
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
    def from_pretrained(cls) -> "EnglishBPETokenizer":
        checkpoint_path = files("english_bpe").joinpath("pretrained")
        return cls.load(str(checkpoint_path))

    # -------------------------------------------------------------------------
    # Full Vocabulary & Round-Trip Quality Audit
    # -------------------------------------------------------------------------
    def run_full_vocab_audit(self, preview_limit: int = 20) -> List[Tuple[int, str, bytes]]:
        """
        Runs a comprehensive universal quality audit on the vocabulary:
        1. Structural & merge consistency
        2. Pure English purity & whitespace bloat checks
        3. First and last learned merges progression
        4. Cross-domain round-trip & fertility (General, Conversational, Legal, Science, Numbers/Punct)
        5. NFD/NFC equivalence, morphology splits, special-token boundaries, reachability & GPU alignment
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

        # 2. Pure English & Whitespace Bloat Check
        non_english_tokens: List[Tuple[int, str, bytes]] = []
        whitespace_tokens: List[Tuple[int, str]] = []

        for idx, b in self._vocab.items():
            if idx < 256 or idx in special_ids:
                continue

            txt = b.decode("utf-8", errors="replace")
            if self.NON_ENGLISH_RE.search(txt):
                non_english_tokens.append((idx, txt, b))

            if txt.strip() == "":
                whitespace_tokens.append((idx, repr(txt)))

        print("\n=== 2. PURE ENGLISH & TOKEN QUALITY ===")
        print(f"  Non-English merged tokens : {len(non_english_tokens):,}")
        print(f"  Whitespace-only tokens    : {len(whitespace_tokens)} -> {whitespace_tokens[:10]}")

        if non_english_tokens:
            print(f"  [WARN] Non-English tokens found (showing up to {preview_limit}):")
            for idx, t, raw in non_english_tokens[:preview_limit]:
                print(f"    ID {idx:5d}: {t!r:15s} (raw: {raw})")
        else:
            print("  [PASS] 100% pure English vocabulary!")

        # 3. First & Last Merges Progression
        merged_ids = sorted(i for i in self._vocab if i >= 256 and i not in special_ids)
        if merged_ids:
            first_15 = [self._vocab[i].decode("utf-8", errors="replace") for i in merged_ids[:15]]
            last_15 = [self._vocab[i].decode("utf-8", errors="replace") for i in merged_ids[-15:]]
            print("\n=== 3. MERGE PROGRESSION ===")
            print(f"  First 15 merges : {first_15}")
            print(f"  Last 15 merges  : {last_15}")

        # 4. Cross-Domain Round-Trip & Fertility Test
        domain_sentences = {
            "General"       : "India is a vast country known for its rich cultural diversity and heritage.",
            "Conversational": "Hey, I've been waiting at the station since 10:30 AM - where'd you go?",
            "Legal/Admin"   : "Pursuant to Article 21 of the Constitution, every citizen has the right to life.",
            "Science/Tech"  : "Photosynthesis converts solar energy into chemical energy using chlorophyll.",
            "Numbers/Punct" : "In 2026, revenue grew by 14.75% across 1,250 enterprise accounts!",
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

        # 5. Universal Compatibility & Edge-Case Checks
        print("\n=== 5. UNIVERSAL COMPATIBILITY CHECKS ===")
        # 5a. NFD vs NFC invariance
        nfd_sample = unicodedata.normalize("NFD", "She ordered a warm croissant at the cafe.")
        nfc_sample = unicodedata.normalize("NFC", "She ordered a warm croissant at the cafe.")
        assert self.encode(nfd_sample) == self.encode(nfc_sample), "NFD vs NFC encoding mismatch!"
        print("  [PASS] NFD == NFC encoding equivalence")

        # 5b. Special token boundary isolation
        boundary_text = "<s>Hello world</s><pad>"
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

        # 5d. Empty string & out-of-range decode safety
        assert self.encode("") == []
        assert self.encode("", add_bos=True, add_eos=True) == [
            self._special_tokens["<s>"],
            self._special_tokens["</s>"],
        ]
        assert isinstance(self.decode([-1, 999_999]), str)
        print("  [PASS] Empty string & out-of-range ID decode safety")

        # 5e. Reachability check
        unreachable = 0
        for idx, b in self._vocab.items():
            if idx < 256 or idx in special_ids:
                continue
            tok_str = b.decode("utf-8", errors="ignore")
            if tok_str and len(self.encode(tok_str)) != 1:
                unreachable += 1
        print(f"  Unreachable merged tokens   : {unreachable:,}")
        
        assert self.encode("It’s “great”—yes!") == self.encode('It\'s "great"-yes!')

        # 5f. GPU Tensor Core alignment check
        aligned_128 = (self.vocab_size % 128 == 0)
        print(f"  GPU 128-multiple alignment  : {aligned_128} (vocab_size={self.vocab_size})")

        # 5g. Morphological & contraction splits sample
        morph_words = ["running", "runner", "runs", "unbelievable", "don't", "we're", "translation"]
        morph_splits = {w: self.tokenize(w) for w in morph_words}
        print(f"  Morphology splits : {morph_splits}")
        print("\n  [ALL CHECKS PASSED] Tokenizer is verified for universal English usage!")
        
        return non_english_tokens

    def promote_to_pretrained(self) -> Path:
        """
        Audits self via run_full_vocab_audit() and atomically saves tokenizer.json
        directly into the package's pretrained/ directory.
        """
        non_english = self.run_full_vocab_audit()
        if non_english:
            raise ValueError(
                f"Refusing to promote tokenizer: found {len(non_english)} non-English tokens."
            )

        dest_dir = Path(str(files("english_bpe").joinpath("pretrained")))
        self.save(dest_dir)
        final_file = dest_dir / "tokenizer.json"
        print(f"\n[Promoted] Verified tokenizer saved to '{final_file}'.")
        return final_file

if __name__ == "__main__":
    tokenizer = EnglishBPETokenizer(
        special_tokens=["<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>"]
    )

    english_corpus_stream = tokenizer.stream_fineweb_edu_english(
        max_docs=300_000,
        subset_name="sample-10BT",
    )

    print("Started training........")
    tokenizer.train(
        texts=english_corpus_stream,
        target_vocab_size=32000,
        min_frequency=2,
        checkpoint_dir="./english_bpe_checkpoints",
        checkpoint_interval=500,
        resume=True,
    )
    print("Completed training.")

    tokenizer.save("./english_bpe_final")

    loaded_tok = EnglishBPETokenizer.load("./english_bpe_final")
    print("\n--- Tokenizer Properties ---")
    print("Vocab Size:", loaded_tok.vocab_size)
    print("Total Learned Merges:", len(loaded_tok.merges))
    print("Special Tokens:", loaded_tok.special_tokens)
    print("ID of 'India':", loaded_tok.inverse_vocabulary.get("India"))

    promoted_path = loaded_tok.promote_to_pretrained()
    reloaded_pretrained = EnglishBPETokenizer.from_pretrained()
    assert reloaded_pretrained.vocab_size == loaded_tok.vocab_size
    assert reloaded_pretrained.merges == loaded_tok.merges
    print(
        f"[Verified] from_pretrained() successfully loaded "
        f"{reloaded_pretrained.vocab_size:,} tokens from '{promoted_path}'."
    )
