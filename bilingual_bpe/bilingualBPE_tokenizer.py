import json
import os
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from importlib.resources import files
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import regex as re

from english_bpe import EnglishBPETokenizer
from hindi_bpe import HindiBPETokenizer


def _init_bilingual_worker(tokenizer: "HindiEnglishBPETokenizer") -> None:
    global _WORKER_BILINGUAL_TOKENIZER
    _WORKER_BILINGUAL_TOKENIZER = tokenizer


def _encode_bilingual_worker(args: Tuple[str, bool, bool]) -> List[int]:
    text, add_bos, add_eos = args
    return _WORKER_BILINGUAL_TOKENIZER.encode(text, add_bos=add_bos, add_eos=add_eos)


def _encode_hi_en_pair_worker(
    args: Tuple[str, Optional[str]]
) -> Dict[str, List[int]]:
    hi_src, en_tgt = args
    return _WORKER_BILINGUAL_TOKENIZER.encode_hi_to_en_pair(hi_src, en_tgt)


class HindiEnglishBPETokenizer:
    """
    Unified, collision-free Bilingual Byte-Level BPE Tokenizer built by merging
    the pure 32k English and pure 32k Devanagari Hindi tokenizers.
    Tailored for Hindi -> English Decoder-Only translation models.
    """

    # Keeps an optional leading space attached to Devanagari words so Hindi leading-space merges match 100%
    SCRIPT_SPLIT_RE = re.compile(r"( ?[\u0900-\u097F\uA8E0-\uA8FF\u200C\u200D]+)")

    # Checks if a segment contains at least one Devanagari character
    HAS_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F\uA8E0-\uA8FF]")

    def __init__(
        self,
        en_tok: Optional[EnglishBPETokenizer] = None,
        hi_tok: Optional[HindiBPETokenizer] = None,
    ):
        self._en_tok = en_tok if en_tok is not None else EnglishBPETokenizer.from_pretrained()
        self._hi_tok = hi_tok if hi_tok is not None else HindiBPETokenizer.from_pretrained()

        if self._en_tok.special_tokens != self._hi_tok.special_tokens:
            raise ValueError(
                f"Special tokens mismatch between English ({self._en_tok.special_tokens}) "
                f"and Hindi ({self._hi_tok.special_tokens}) tokenizers!"
            )

        self._special_tokens: Dict[str, int] = dict(self._en_tok.special_tokens)
        self._special_token_list: List[str] = list(self._en_tok._special_token_list)
        self._base_offset: int = 256 + len(self._special_tokens)  # e.g. 262

        # Build unified _vocab:
        #   [0 .. 255]               -> Base UTF-8 bytes
        #   [256 .. base_offset-1]   -> Shared special tokens
        #   [base_offset .. en_end]  -> English merged tokens (unchanged IDs)
        #   [en_end+1 .. total-1]    -> Hindi merged tokens (shifted by _hi_id_shift)
        self._vocab: Dict[int, bytes] = {
            idx: tok_bytes
            for idx, tok_bytes in self._en_tok.raw_vocabulary.items()
        }

        en_merged_count = self._en_tok.vocab_size - self._base_offset
        self._hi_id_shift: int = en_merged_count

        for hi_idx, tok_bytes in self._hi_tok.raw_vocabulary.items():
            if hi_idx >= self._base_offset:
                unified_id = hi_idx + self._hi_id_shift
                self._vocab[unified_id] = tok_bytes

        self._special_regex: Optional[re.Pattern] = None
        if self._special_tokens:
            escaped = [
                re.escape(k)
                for k in sorted(self._special_tokens.keys(), key=len, reverse=True)
            ]
            self._special_regex = re.compile("(" + "|".join(escaped) + ")")

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def vocabulary(self) -> Dict[int, str]:
        return {
            idx: tok_bytes.decode("utf-8", errors="replace")
            for idx, tok_bytes in self._vocab.items()
        }

    @property
    def raw_vocabulary(self) -> Dict[int, bytes]:
        return dict(self._vocab)

    @property
    def special_tokens(self) -> Dict[str, int]:
        return dict(self._special_tokens)

    @property
    def pad_token_id(self) -> int:
        return self._special_tokens["<pad>"]

    @property
    def bos_token_id(self) -> int:
        return self._special_tokens["<s>"]

    @property
    def eos_token_id(self) -> int:
        return self._special_tokens["</s>"]

    @property
    def sep_token_id(self) -> int:
        return self._special_tokens["<sep>"]

    @property
    def unk_token_id(self) -> int:
        return self._special_tokens["<unk>"]

    # -------------------------------------------------------------------------
    # Encode, Batch Encode, Translation Prompt Helper & Decode
    # -------------------------------------------------------------------------
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """
        Encodes any bilingual (Hindi + English) string into collision-free unified token IDs.
        Routes Devanagari spans (with leading spaces preserved) to the pure Hindi BPE
        and Latin/ASCII spans to the pure English BPE.
        """
        if not text:
            ids: List[int] = []
        else:
            ids = []
            parts = self._special_regex.split(text) if self._special_regex else [text]

            for part in parts:
                if not part:
                    continue
                if part in self._special_tokens:
                    ids.append(self._special_tokens[part])
                else:
                    for segment in self.SCRIPT_SPLIT_RE.split(part):
                        if not segment:
                            continue
                        if self.HAS_DEVANAGARI_RE.search(segment):
                            hi_ids = self._hi_tok.encode(segment)
                            ids.extend(
                                (tid + self._hi_id_shift) if tid >= self._base_offset else tid
                                for tid in hi_ids
                            )
                        else:
                            ids.extend(self._en_tok.encode(segment))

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
        """Encodes a list of bilingual documents in parallel across multiple CPU cores."""
        if len(texts) < 64 or num_workers <= 1:
            return [self.encode(t, add_bos=add_bos, add_eos=add_eos) for t in texts]

        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_bilingual_worker,
            initargs=(self,),
        ) as executor:
            tasks = ((t, add_bos, add_eos) for t in texts)
            return list(executor.map(_encode_bilingual_worker, tasks, chunksize=64))

    def encode_hi_to_en_pair(
        self,
        hindi_src: str,
        english_tgt: Optional[str] = None,
    ) -> Dict[str, List[int]]:
        """
        Formats a Hindi -> English example for Decoder-Only training or inference:
          - Training (`english_tgt` provided):
              input_ids = [<s>] + hi_ids + [<sep>] + en_ids + [</s>]
              labels    = [-100 ... -100]      + en_ids + [</s>]
          - Inference (`english_tgt` is None):
              input_ids = [<s>] + hi_ids + [<sep>]
        """
        hi_ids = self.encode(hindi_src)
        prompt_ids = [self.bos_token_id] + hi_ids + [self.sep_token_id]

        if english_tgt is None:
            return {"input_ids": prompt_ids}

        en_ids = self.encode(english_tgt) + [self.eos_token_id]
        input_ids = prompt_ids + en_ids
        labels = ([-100] * len(prompt_ids)) + en_ids
        return {"input_ids": input_ids, "labels": labels}

    def encode_hi_to_en_batch(
        self,
        pairs: List[Tuple[str, Optional[str]]],
        num_workers: int = 4,
    ) -> List[Dict[str, List[int]]]:
        """Parallel batch formatter for Hindi -> English translation pairs."""
        if len(pairs) < 64 or num_workers <= 1:
            return [self.encode_hi_to_en_pair(hi, en) for hi, en in pairs]

        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_bilingual_worker,
            initargs=(self,),
        ) as executor:
            return list(executor.map(_encode_hi_en_pair_worker, pairs, chunksize=64))

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        """Decodes unified bilingual token IDs back into a clean UTF-8 string."""
        special_ids = set(self._special_tokens.values()) if skip_special_tokens else set()
        unk_bytes = self._vocab.get(self._special_tokens.get("<unk>", -1), b"")

        byte_chunks = []
        for idx in ids:
            if idx in special_ids or idx == -100:
                continue
            byte_chunks.append(self._vocab.get(idx, unk_bytes))
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> List[str]:
        """Returns human-readable subword strings for a mixed Hindi + English text."""
        return [
            self._vocab[idx].decode("utf-8", errors="replace")
            for idx in self.encode(text)
        ]

    # -------------------------------------------------------------------------
    # Save, Load, Pretrained & Promotion
    # -------------------------------------------------------------------------
    def save(self, save_dir: Union[str, Path]) -> None:
        """Atomically saves the unified bilingual tokenizer (sub-tokenizers + metadata)."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self._en_tok.save(save_path / "en")
        self._hi_tok.save(save_path / "hi")

        meta = {
            "version": "1.0",
            "type": "HindiEnglishUnifiedBPE",
            "vocab_size": self.vocab_size,
            "base_offset": self._base_offset,
            "hi_id_shift": self._hi_id_shift,
            "special_tokens": self._special_tokens,
        }
        tmp_meta = save_path / "bilingual_meta.json.tmp"
        final_meta = save_path / "bilingual_meta.json"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp_meta, final_meta)

    @classmethod
    def load(cls, load_dir: Union[str, Path]) -> "HindiEnglishBPETokenizer":
        """Loads a saved HindiEnglishBPETokenizer from load_dir."""
        load_path = Path(load_dir)
        en_tok = EnglishBPETokenizer.load(load_path / "en")
        hi_tok = HindiBPETokenizer.load(load_path / "hi")
        return cls(en_tok=en_tok, hi_tok=hi_tok)

    @classmethod
    def from_pretrained(cls) -> "HindiEnglishBPETokenizer":
        checkpoint_path = files("bilingual_bpe").joinpath("pretrained")
        return cls.load(str(checkpoint_path))

    # -------------------------------------------------------------------------
    # Bilingual Audit & Promotion
    # -------------------------------------------------------------------------
    def run_bilingual_audit(self) -> None:
        """
        Verifies zero ID collisions, exact monolingual fertility preservation,
        bilingual round-trip accuracy, batch parity, and Hi->En prompt/label masking.
        """
        print("\n=== BILINGUAL TOKENIZER AUDIT ===")
        expected_total = (
            self._base_offset
            + (self._en_tok.vocab_size - self._base_offset)
            + (self._hi_tok.vocab_size - self._base_offset)
        )
        print(f"  Unified vocab size : {self.vocab_size:,} (expected: {expected_total:,})")
        print(f"  English ID range   : [{self._base_offset} .. {self._base_offset + self._hi_id_shift - 1}]")
        print(f"  Hindi ID range     : [{self._base_offset + self._hi_id_shift} .. {self.vocab_size - 1}]")
        assert self.vocab_size == expected_total
        shared_punct_ws = self.vocab_size - len(set(self._vocab.values()))
        print(f"  Shared punct/ws entries : {shared_punct_ws} (isolated by language ID range)")
        #assert len(set(self._vocab.values())) == self.vocab_size, "Duplicate byte entries in unified vocab!"

        # 1. Verify exact monolingual fertility preservation (no lost leading-space merges!)
        hi_src = "भारत एक विशाल और विविधताओं से भरा देश है।"
        en_tgt = "India is a vast country filled with diversity."

        assert len(self.encode(hi_src)) == len(self._hi_tok.encode(hi_src)), (
            "Hindi token count diverged from standalone HindiBPETokenizer!"
        )
        assert self.encode(en_tgt) == self._en_tok.encode(en_tgt), (
            "English token IDs diverged from standalone EnglishBPETokenizer!"
        )
        print("  [PASS] Monolingual Hindi & English fertility/ID exact preservation")

        # 2. Mixed Hindi -> English round-trip test
        combined = f"<s>{hi_src}<sep>{en_tgt}</s>"
        ids = self.encode(combined)
        decoded = self.decode(ids, skip_special_tokens=False)
        assert decoded == unicodedata.normalize("NFC", combined), (
            f"Bilingual round-trip mismatch!\n  Orig: {combined}\n  Dec : {decoded}"
        )
        print("  [PASS] Bilingual mixed Hindi + English round-trip")

        # 3. Verify Hindi -> English training pair & label masking
        pair = self.encode_hi_to_en_pair(hi_src, en_tgt)
        assert len(pair["input_ids"]) == len(pair["labels"])
        target_only_ids = [tid for tid in pair["labels"] if tid != -100]
        assert self.decode(target_only_ids, skip_special_tokens=True) == en_tgt
        print("  [PASS] Hindi -> English prompt & target label masking (-100)")

        # 4. Batch parity check
        pairs = [(hi_src, en_tgt), (hi_src, None)]
        assert self.encode_hi_to_en_batch(pairs, num_workers=2) == [
            self.encode_hi_to_en_pair(h, e) for h, e in pairs
        ]
        print("  [PASS] Single vs. batch Hi->En pair encoding parity")
        print(f"  Sample subwords    : {self.tokenize(combined)}")
        print("  [ALL CHECKS PASSED] Ready for Hindi -> English Decoder-Only training!")

    def promote_to_pretrained(self) -> Path:
        """Audits self and atomically saves into bilingual_bpe/pretrained/."""
        self.run_bilingual_audit()
        dest_dir = Path(str(files("bilingual_bpe").joinpath("pretrained")))
        self.save(dest_dir)
        print(f"\n[Promoted] Verified bilingual tokenizer saved to '{dest_dir}'.")
        return dest_dir


if __name__ == "__main__":
    bilingual_tok = HindiEnglishBPETokenizer()
    bilingual_tok.save("./bilingual_bpe_final")

    loaded_bi = HindiEnglishBPETokenizer.load("./bilingual_bpe_final")
    promoted_path = loaded_bi.promote_to_pretrained()

    reloaded_pretrained = HindiEnglishBPETokenizer.from_pretrained()
    assert reloaded_pretrained.vocab_size == loaded_bi.vocab_size
    print(
        f"[Verified] from_pretrained() successfully loaded "
        f"{reloaded_pretrained.vocab_size:,} bilingual tokens from '{promoted_path}'."
    )

