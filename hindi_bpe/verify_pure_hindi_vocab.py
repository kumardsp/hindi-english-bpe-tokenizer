import re
from typing import List, Tuple
from hindi_bpe import HindiBPETokenizer

# Matches anything outside Devanagari (\u0900-\u097F), Devanagari Extended (\uA8E0-\uA8FF),
# ZWNJ/ZWJ (\u200C-\u200D), whitespace, and basic punctuation
NON_HINDI_RE = re.compile(
    r"[^\u0900-\u097F\uA8E0-\uA8FF\u200C\u200D\s.,!?\"'()\-:;।॥]+"
)


def verify_pure_hindi_vocab(
    tok: HindiBPETokenizer, preview_limit: int = 30
) -> List[Tuple[int, str, bytes]]:
    """
    Audits all merged vocabulary tokens to confirm the vocabulary contains
    only Devanagari Hindi, whitespace, and basic punctuation.
    """
    non_hindi_tokens: List[Tuple[int, str, bytes]] = []
    partial_byte_tokens = 0
    special_ids = set(tok._special_tokens.values())

    for idx, token_bytes in tok._vocab.items():
        # Skip base single-byte tokens (0-255) and special tokens
        if idx < 256 or idx in special_ids:
            continue

        # Decode UTF-8 (incomplete multi-byte edges like b'\xe0\xa4' become '\ufffd')
        text = token_bytes.decode("utf-8", errors="replace")
        clean_text = text.replace("\ufffd", "")

        if not clean_text:
            partial_byte_tokens += 1
            continue

        if NON_HINDI_RE.search(clean_text):
            non_hindi_tokens.append((idx, clean_text, token_bytes))

    total_merged = sum(
        1 for idx in tok._vocab if idx >= 256 and idx not in special_ids
    )

    print("\n[Vocab Audit] Pure Hindi Verification:")
    print(f"  Total merged tokens checked : {total_merged:,}")
    print(f"  Partial UTF-8 prefix tokens : {partial_byte_tokens:,}")
    print(f"  Non-Hindi merged tokens     : {len(non_hindi_tokens):,}")

    if non_hindi_tokens:
        print(
            f"  [WARN] Showing first {min(preview_limit, len(non_hindi_tokens))} non-Hindi tokens:"
        )
        for idx, text, raw in non_hindi_tokens[:preview_limit]:
            print(f"    ID {idx:5d}: {text!r:15s} (raw: {raw})")
    else:
        print("  [PASS] 100% pure Devanagari vocabulary!")

    return non_hindi_tokens


if __name__ == "__main__":
    # Load your trained tokenizer (pass a directory path if saved in a custom folder)
    tokenizer = HindiBPETokenizer.from_pretrained()
    #tokenizer = HindiBPETokenizer.load("./hindi_bpe_final")

    verify_pure_hindi_vocab(tokenizer)
