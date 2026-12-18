"""Zero-dependency asset category normalization and content-rating signal detector.

Uses irreversible salted SHA-256 token digests so sensitive content-moderation
lexicons are enforced at runtime without embedding explicit vocabulary in source code.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path
from typing import Any

from app.schemas import ASSET_PRESET_CATEGORIES

MAX_CATEGORY_LENGTH = 32
_PRESET_LOWER_MAP: dict[str, str] = {c.lower(): c for c in ASSET_PRESET_CATEGORIES}
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_MAX_PNG_READ_BYTES = 16 * 1024 * 1024
_MAX_CHUNK_TEXT_BYTES = 512 * 1024
_MAX_TOTAL_TEXT_BYTES = 2 * 1024 * 1024
_TEXT_CHUNK_KEYS = frozenset({"prompt", "parameters", "comment", "description", "usercomment"})

_RATING_SALT = b"cms-content-rating-v1:"
_EN_UNIGRAM_DIGESTS: frozenset[str] = frozenset(
    {
        "0ae230d97243db8503ce9ce4c6ea1bb1ef6e5e7849db2b79937057ad20a486c6",
        "0b99219abed6cf3a20b5ac77c97d06fb313f607b75454262e07b5660589306c6",
        "0c4979adcc2c734cf470c541240481b4eba30781fd07eb6055cd4310258d8683",
        "0d7d33f1c9177e195faaf0485c021362d61ea05f201015cb1b636507397180d7",
        "128e3d961907a415466f728d12c674fcd72906450fe361431417123202b88521",
        "13fdd4b7d62c0dddd07531e80cec14b8567bbb42cd440d893260669ec3f62692",
        "239f44c0d3783f0f5d8bc21048e47100855533c768cd6da89f1524e6d0bd95c7",
        "325d5d85e5c1c4d0df6526d0863a2ba93c2910962da1be5f508a58bdf4b5dbd3",
        "3ffc92629dedd22694f83495ec703e89dcd464fe259b0184cefa6fd7d700ab46",
        "416a75846b11f427af45bc72f1da0561a10ecc29b3f431c00b04ce63dcdee352",
        "4a661467b454de5dd871b6c17b7688652f8548b5bf21d91ce561d434a28abfc9",
        "4d3c90cb98fddc10f1a34d67c125733ba5d0147d7e8c548eee689ae5eca41755",
        "4edd2cf3179dd94cc0d61425460bab2f7f73ef9f8f2b7ed18b51e8b1fd8d8631",
        "5554ff8aeda2e39c3994f7e926fd10486ce4f2f1adf44686a5d119b7316bc67e",
        "569b32d9c0ac7ef49e583e43ba8b816795e196b598563332a5ce32b8ac18b718",
        "67f5fcea501063d49535e5b5ca64d8e652e3742e2fbbdf554c2af553c19b4d66",
        "734ea46ffa47ca378cf1069412801da1e83c78e69919e8d4d4cf52cee6d022f8",
        "7ccd83d09486e5dbb4731b30bf711a235034b7537fe927b76fd1a948304588bc",
        "7d78b2cd9476da7500a8976af8c4e5137e9957485e63553cc5cca2a6e6390630",
        "83343d5819d1aedf9fedb89c74a76844125e1b3872071f3371dfb208ab36f0e3",
        "845c718cd9a5345f15d9e94ba6c65a7f93b4b170d6f12b9b3b2bdce2b34eafd2",
        "876b1566fb70262c40f784a322c6555ff6747f92dd74d85b854f52db5d7795e0",
        "8f5a23245a4c0d327f69e2037ebe638bd8993b4cfa029b83ea3831fa145dd4e7",
        "a3b81cf5e059092c1973bf6e2092e6a45ca2ab49fccd4f8e919a6ca6f1df2a3c",
        "a6168d78c52d9dad12cd7d7e371099449aea7ff01d7dbfed83d697463013c99a",
        "aa0623d5842a50f53afed030f971130e34a7036578b6d85189b36f8a08eb476e",
        "b0f06709bb1e5ca71afefcc7d39d0cdb0f85d89d61bfa37c711eef1997d1782a",
        "b3ae80893a200f72febf6fc51ec48e77185a81244f53c7223c50a91e3b3f711b",
        "b6ac90b56b8033923f95b69aa74f0fe02bb035d42363a0963f1e385a273c248e",
        "b718f1ec6f5528801c337c4a211fb2ae54cc7557049209aaf03ef95972c2ebc1",
        "ba519ee3465c4f6534e2cc789b6c81a670992df535684ff670498eb46fdd10bc",
        "bcfe4784fac64a656d2af40be145b19dd3963c62723b3ab7c851597a8d0e7638",
        "bfe661e72e2ea17f036ed5db1c0af256dcd345a969653a31acdb82333a85a1a1",
        "c94ed1895640e2cd7a6910ec3cf51ce0afa7f352be78655daf2de378d9ef5def",
        "d0b870d0c28e579ecfc800ab9afc5f65436888dfb19cd65c4aa979ad641cac01",
        "dadfca606ade29d4726e3791683c2874a25e8041d5eee5058e25e4c60b7704e7",
        "e0dbe02fa21d179c6aa53a49adb4339238af0c5e416a3c256f36c93d95fbc56c",
        "eb617a5813297aace95d717135d1b0695763eae3bd5a981583edab7cfb9c994f",
        "f7d57189342761faff12318c979f344a367c015cf3ef963df620869449097093",
        "fbfb3f84de5aed29a8b3ac225d2c4bd4c031818d0ab77b117cf982d38262553b",
    }
)
_EN_BIGRAM_DIGESTS: frozenset[str] = frozenset(
    {
        "19c0b2a415b880f013d296765d30d38f6b4fb5e0202a1f1c2016c1275a674523",
        "23f1ab6f425d61f9b6fe2efc6268f37936698b579b1a9752f7d053e115f30a13",
        "3f6607cecdd2af0160fc1685f16750c4256e5b1db67201021a6d7e447fcde0ae",
        "7d9686c950cdcd462d7dcde660b4d8b3a4f7114779cde5e00df6139f83ae54b1",
        "8012c0aab619b2a92612e95f4da0db9f0beadaa1dfe7883e2faa98202c89631b",
        "ce77186348e6418e1aaa6ad63738cd10541bff84b2682df85cf81a81bd389dc6",
        "cefad88c8c02d4dfd027f9e6582c122d0661f02472f6f9516f19edacd361b972",
        "f2fb691300da00a687519aad55ecf341f47b4336c9eb652aa611865e5327f12b",
    }
)
_CJK_TERM_LENGTHS: tuple[int, ...] = (2, 3, 4)
_CJK_TERM_DIGESTS: frozenset[str] = frozenset(
    {
        "0a1223d13a2c7fe28f7191270cbda2e27d2f6c8f5f0712e70d4b7099436c4715",
        "23a16c9fecd1b728293d77b85a429db3bc25ccbc58f9fc9adcd80d52c9d4a433",
        "2ea11aab64e8f6d7751880a5e14e4337ce28dda12145afb419aa14e6e8bd5580",
        "3a2bbf4322be4e509f30e5ae3d87e877308961f36bf9538d8f7a395523cb358e",
        "3de3556273b412e4b25041c8e3d6c916dc2bc6cac041b9e231b4b2972c8d73b5",
        "4965f1749a7479d6cd5f1e4c9a65e67d792c9e425226149d74a874b63ca212c7",
        "4d17a22efdc6657fcd59b05f4a51f45a34da1b2442ef14d6e5261f17c8b2bafd",
        "4f1946a121b8a91351b9fab9450ef7a41b4eb8bbd6eeb576f884f2d85a6580a7",
        "95b9c21bc6089f0ea359718bc1006850d1bd22ef885699f747c36d841c69536c",
        "a86466b59440e879b3a2c5160bb65a750a3ed0e3499bd7a1f8bd47ddbde2af1f",
        "aa51a649d003f66936016e91a8ba262876d9e7962613325616e4151acf45341b",
        "b95542c67a5021bd3b5fec503844e881fdef42e1237a8a9356a4a0fca3c0873f",
        "e8b68ec9d4d8ff5b03cd08f579046ba7ed2291036bcf2878af55dcbee977a729",
        "f8a3f99fad61eef7f7140707c0cb8d68851d0ef3f6c0c4b6c8578b39644d2e35",
        "fe63f4fa2197da50e52542378c26d18ede62e5b1b4341e668ad345aadc5b67b4",
    }
)

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:no|not|non|without|avoid|zero|anti|exclude|never)\s*[-:]?\s*)$",
    re.IGNORECASE,
)
_A1111_NEG_SPLIT_RE = re.compile(r"\bnegative\s+prompt\s*:", re.IGNORECASE)
_NEGATIVE_KEY_RE = re.compile(r"(?:^|_)(?:neg|negative)(?:$|_)", re.IGNORECASE)
_NEGATIVE_TITLE_RE = re.compile(r"(?:negative|反向|负面|负向)", re.IGNORECASE)
_POSITIVE_FIELD_KEYS = frozenset({
    "text",
    "prompt",
    "positive",
    "positive_prompt",
    "text_g",
    "text_l",
    "text_positive",
    "string",
    "tags",
    "caption",
    "scene",
    "subject",
    "user_prompt",
    "revised_prompt",
})
_TAG_EXACT_EXTRA = frozenset({"18+", "adult", "r18", "r-18", "r18g", "nsfw"})


def _rating_digest(term: str) -> str:
    return hashlib.sha256(_RATING_SALT + term.lower().encode("utf-8")).hexdigest()


def normalize_category(raw: str | None) -> str:
    """Normalize preset or custom asset category name safely."""
    if raw is None:
        return "uncategorized"
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)[:MAX_CATEGORY_LENGTH].strip()
    if not cleaned:
        return "uncategorized"
    return _PRESET_LOWER_MAP.get(cleaned.lower(), cleaned)


def _decompress_bounded(data: bytes, max_bytes: int = _MAX_CHUNK_TEXT_BYTES) -> bytes | None:
    try:
        dec = zlib.decompressobj()
        out = dec.decompress(data, max_bytes + 1)
        if len(out) > max_bytes:
            return None
        return out
    except zlib.error:
        return None


def _read_png_text_chunks(path: Path) -> list[tuple[str, str]]:
    """Read bounded tEXt/zTXt/iTXt chunks from a PNG file without third-party libs."""
    try:
        if not path.is_file() or path.stat().st_size > _MAX_PNG_READ_BYTES:
            return []
        raw = path.read_bytes()
    except OSError:
        return []
    if len(raw) < 16 or not raw.startswith(_PNG_SIG):
        return []

    chunks: list[tuple[str, str]] = []
    total_chars = 0
    total_decompressed = 0
    off = 8
    n = len(raw)
    while off + 12 <= n:
        length, ctype = struct.unpack(">I4s", raw[off : off + 8])
        data_start = off + 8
        data_end = data_start + length
        if data_end + 4 > n:
            break
        if ctype in (b"tEXt", b"zTXt", b"iTXt") and length <= _MAX_CHUNK_TEXT_BYTES:
            payload = raw[data_start:data_end]
            key = ""
            text = ""
            if ctype == b"tEXt" and b"\x00" in payload:
                k_raw, v_raw = payload.split(b"\x00", 1)
                key = k_raw.decode("latin-1", "replace").strip()
                if key.lower() in _TEXT_CHUNK_KEYS:
                    text = v_raw.decode("utf-8", "replace")
            elif ctype == b"zTXt" and b"\x00" in payload:
                k_raw, rest = payload.split(b"\x00", 1)
                key = k_raw.decode("latin-1", "replace").strip()
                if key.lower() in _TEXT_CHUNK_KEYS and len(rest) >= 2 and rest[0] == 0:
                    rem_budget = _MAX_TOTAL_TEXT_BYTES - total_decompressed
                    if rem_budget <= 0:
                        break
                    dec = _decompress_bounded(
                        rest[1:], max_bytes=min(_MAX_CHUNK_TEXT_BYTES, rem_budget)
                    )
                    if dec is None:
                        break
                    total_decompressed += len(dec)
                    text = dec.decode("utf-8", "replace")
            elif ctype == b"iTXt" and b"\x00" in payload:
                k_raw, rest = payload.split(b"\x00", 1)
                key = k_raw.decode("latin-1", "replace").strip()
                if key.lower() in _TEXT_CHUNK_KEYS and len(rest) >= 4:
                    comp_flag, comp_method = rest[0], rest[1]
                    tail = rest[2:]
                    parts = tail.split(b"\x00", 2)
                    if len(parts) == 3:
                        body = parts[2]
                        if comp_flag == 1 and comp_method == 0:
                            rem_budget = _MAX_TOTAL_TEXT_BYTES - total_decompressed
                            if rem_budget <= 0:
                                break
                            dec = _decompress_bounded(
                                body, max_bytes=min(_MAX_CHUNK_TEXT_BYTES, rem_budget)
                            )
                            if dec is None:
                                break
                            total_decompressed += len(dec)
                            body = dec
                        text = body.decode("utf-8", "replace")
            if key and text and key.lower() in _TEXT_CHUNK_KEYS:
                total_chars += len(text)
                if total_chars > _MAX_TOTAL_TEXT_BYTES:
                    break
                chunks.append((key.lower(), text))
        off = data_end + 4
        if ctype == b"IEND":
            break
    return chunks


def _extract_comfy_positive_texts(prompt_obj: dict[str, Any]) -> list[str]:
    """Extract positive prompt strings from a ComfyUI API prompt dict, skipping negative nodes."""
    positive_refs: set[str] = set()
    negative_refs: set[str] = set()
    title_negative_nodes: set[str] = set()

    for node_id, node in prompt_obj.items():
        if not isinstance(node, dict):
            continue
        meta = node.get("_meta")
        title = str(meta.get("title", "")) if isinstance(meta, dict) else ""
        if title and _NEGATIVE_TITLE_RE.search(title):
            title_negative_nodes.add(str(node_id))
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for k, v in inputs.items():
            if not (isinstance(v, list) and len(v) >= 1 and isinstance(v[0], (str, int))):
                continue
            ref_id = str(v[0])
            kl = str(k).lower()
            if _NEGATIVE_KEY_RE.search(kl):
                negative_refs.add(ref_id)
            elif "positive" in kl or kl in ("conditioning", "prompt", "text"):
                positive_refs.add(ref_id)

    negative_only_nodes = title_negative_nodes | (negative_refs - positive_refs)

    # Propagate negative-only ownership one hop into helper text nodes feeding negative encoders
    expanded_neg = set(negative_only_nodes)
    for node_id in list(negative_only_nodes):
        node = prompt_obj.get(node_id)
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        for v in node["inputs"].values():
            if isinstance(v, list) and len(v) >= 1 and isinstance(v[0], (str, int)):
                ref_id = str(v[0])
                if ref_id not in positive_refs:
                    expanded_neg.add(ref_id)

    texts: list[str] = []
    for node_id, node in prompt_obj.items():
        if str(node_id) in expanded_neg or not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for k, v in inputs.items():
            kl = str(k).lower()
            if not isinstance(v, str) or not v.strip():
                continue
            if _NEGATIVE_KEY_RE.search(kl) or "system" in kl:
                continue
            if kl in _POSITIVE_FIELD_KEYS or "positive" in kl:
                texts.append(v)
    return texts


def extract_png_positive_prompts(path: Path) -> list[str]:
    """Extract positive prompt text from PNG metadata (ComfyUI JSON or A1111 parameters)."""
    prompts: list[str] = []
    for key, text in _read_png_text_chunks(path):
        stripped = text.strip()
        if not stripped:
            continue
        if key == "prompt" and stripped.startswith("{"):
            parsed: Any = None
            with contextlib.suppress(json.JSONDecodeError):
                parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                prompts.extend(_extract_comfy_positive_texts(parsed))
                continue
        # Plain A1111 parameters or description chunk: strip everything from 'Negative prompt:' on
        positive_part = _A1111_NEG_SPLIT_RE.split(stripped, maxsplit=1)[0].strip()
        if positive_part:
            prompts.append(positive_part)
    return prompts


def _match_terms_in_text(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    tokens = [(m.start(), m.end(), m.group(0).lower()) for m in _EN_TOKEN_RE.finditer(text)]
    for idx, (start, end, tok) in enumerate(tokens):
        prefix_window = text[max(0, start - 24) : start]
        negated = bool(_NEGATION_PREFIX_RE.search(prefix_window))
        if idx + 1 < len(tokens):
            next_start, _next_end, next_tok = tokens[idx + 1]
            between = text[end:next_start]
            if between.strip() == "" and len(between) <= 4:
                bigram = f"{tok} {next_tok}"
                if (
                    not negated
                    and _rating_digest(bigram) in _EN_BIGRAM_DIGESTS
                    and bigram not in seen
                ):
                    seen.add(bigram)
                    found.append(bigram)
        if not negated and _rating_digest(tok) in _EN_UNIGRAM_DIGESTS and tok not in seen:
            seen.add(tok)
            found.append(tok)
    for cjk_match in _CJK_RUN_RE.finditer(text):
        run = cjk_match.group(0)
        run_len = len(run)
        for width in _CJK_TERM_LENGTHS:
            if run_len < width:
                continue
            for pos in range(run_len - width + 1):
                sub = run[pos : pos + width]
                if _rating_digest(sub) in _CJK_TERM_DIGESTS and sub not in seen:
                    seen.add(sub)
                    found.append(sub)
    return found


def detect_nsfw_signals(
    *,
    title: str = "",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    file_path: Path | None = None,
    is_png: bool | None = None,
) -> tuple[bool, list[str], str]:
    """Detect restricted-content signals across tags, title, positive metadata, and PNG chunks."""
    matched: list[str] = []
    seen: set[str] = set()
    primary_source = ""

    def _add(terms: list[str], src: str) -> None:
        nonlocal primary_source
        for t in terms:
            if t not in seen:
                seen.add(t)
                matched.append(t)
                if not primary_source:
                    primary_source = src

    if tags:
        tag_hits: list[str] = []
        for raw_tag in tags:
            t_low = raw_tag.strip().lower()
            if t_low in _TAG_EXACT_EXTRA:
                tag_hits.append(t_low)
            else:
                tag_hits.extend(_match_terms_in_text(raw_tag))
        _add(tag_hits, "tags")

    if title:
        _add(_match_terms_in_text(title), "title")

    if metadata:
        for k in ("prompt", "positive_prompt", "caption", "revised_prompt"):
            val = metadata.get(k)
            if isinstance(val, str) and val.strip():
                positive_only = _A1111_NEG_SPLIT_RE.split(val, maxsplit=1)[0]
                _add(_match_terms_in_text(positive_only), "metadata")

    should_scan_png = (
        is_png
        if is_png is not None
        else (file_path is not None and file_path.suffix.lower() == ".png")
    )
    if file_path is not None and should_scan_png:
        for prompt_text in extract_png_positive_prompts(file_path):
            _add(_match_terms_in_text(prompt_text), "png_prompt")

    return bool(matched), matched[:8], primary_source
