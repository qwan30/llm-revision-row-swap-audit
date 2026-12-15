from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

HOST_PII_PATTERNS = (
    re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s\"')]+", re.I),
    re.compile(r"[A-Za-z]:/Users/[^/\s\"')]+", re.I),
    re.compile(r"(?:^|[\s(\"'=/])/(?:Users|home)/[A-Za-z0-9._-]+", re.I),
    re.compile(r"/mnt/[A-Za-z]/Users/[^/\s\"')]+", re.I),
    re.compile(r"\\\\[^\\\s\"')]+\\Users\\[^\\\s\"')]+", re.I),
    re.compile(r"Redacted\s+Author\s+Name", re.I),
)
TEXT_SUFFIXES = {".py", ".md", ".tex", ".bib", ".csv", ".tsv", ".json", ".txt", ".yaml", ".yml", ".rst", ".sh", ".ps1"}
PREPRINT_TRACKS = {"preprint", "single-blind", "camera-ready", "arxiv"}

PDF_TOKEN_RE = re.compile(
    rb"""
    \((?:\\.|[^\\()])*\) |
    <[0-9A-Fa-f\s]*> |
    \[ | \] |
    /[A-Za-z0-9._+-]+ |
    [+-]?(?:\d+\.\d*|\.\d+|\d+) |
    [A-Za-z*'"][A-Za-z0-9*'"_]*
    """,
    re.X | re.S,
)
BACKMATTER_HEADING_RE = re.compile(
    r"(?m)^\s*(?:(?:\d+(?:\.\d+)?\.?\s+)?(?:Limitations|References)(?:\s+\d{3,4})?\s*|(?:Limitations|References)\s*[:.]\s+[A-Z1])"
)
APPENDIX_HEADING_RE = re.compile(
    r"(?m)^\s*(?:Appendix\b|[A-Z](?:\.\d+)?\s+[A-Z][A-Za-z0-9\s,()/-]{2,})"
)
NUMBERED_MAIN_SECTION_RE = re.compile(
    r"^\s*(?:[1-9]\d?(?:\.[1-9]\d?)?\s+[A-Z][A-Za-z0-9\s,()/:–—-]{2,90}|[1-9]\d?\.\s+(?:Introduction|Related\s+Work|Background|Preliminaries|Method(?:s|ology)?|Approach|Experiment(?:s|al\s+\w+)?|Results?|Analysis|Ablation(?:s)?|Discussion|Conclusion(?:s)?|Summary)\b.*)$"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_identity_term(term: str) -> str:
    return " ".join(term.strip().lower().split())


def hash_identity_term(term: str) -> str:
    return hashlib.sha256(normalize_identity_term(term).encode("utf-8")).hexdigest()


def hash_identity_terms(terms: list[str]) -> list[str]:
    seen: set[str] = set()
    digests: list[str] = []
    for raw in terms:
        norm = normalize_identity_term(raw)
        if not norm:
            continue
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            digests.append(digest)
    return digests


def extract_identity_candidate_hashes(text: str) -> set[str]:
    dehyph = re.sub(r"-\s*(?:\d{3,4}\s*)?\n\s*", "", text)
    no_lineno = re.sub(r"(?m)\s+\d{3,4}\s*$", "", dehyph)
    candidates: set[str] = set()

    for variant in dict.fromkeys((text, dehyph, no_lineno)):
        for tok in re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[A-Za-z0-9_.-]{2,}", variant):
            low = tok.lower()
            candidates.add(low)
            stripped = low.strip("._-")
            if stripped:
                candidates.add(stripped)
            if "@" in low:
                local_part, _, domain_part = low.partition("@")
                if local_part:
                    candidates.add(local_part)
                if domain_part:
                    candidates.add(domain_part)

        camel_split = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", variant)
        for word_src in dict.fromkeys((variant, camel_split)):
            words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", word_src)]
            n_words = len(words)
            for idx in range(n_words):
                max_k = min(5, n_words - idx)
                for width in range(1, max_k + 1):
                    span = words[idx : idx + width]
                    candidates.add(" ".join(span))
                    candidates.add("".join(span))

    return {hashlib.sha256(cand.encode("utf-8")).hexdigest() for cand in candidates if cand}


def _expand_tex_ligatures(text: str) -> str:
    text = re.sub(r"(?<=[A-Za-z])\x02|\x02(?=[A-Za-z])", "fi", text)
    return re.sub(r"(?<=[A-Za-z])\x03|\x03(?=[A-Za-z])", "fl", text)


def _decode_pdf_bytes(raw: bytes | bytearray, *, utf16_hint: bool = False) -> str:
    data = bytes(raw)
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace")
    if len(data) >= 2 and len(data) % 2 == 0:
        if utf16_hint or (any(b == 0 for b in data[0::2]) and all(b != 0 for b in data[1::2])):
            return data.decode("utf-16-be", errors="replace")
    return _expand_tex_ligatures(data.decode("latin1", errors="replace"))


def _unescape_pdf_literal(raw: bytes, *, utf16_hint: bool = False) -> str:
    out = bytearray()
    i = 0
    while i < len(raw):
        b = raw[i]
        if b == 92 and i + 1 < len(raw):
            nxt = raw[i + 1]
            if 48 <= nxt <= 55:
                oct_digits = raw[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
            esc_map = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
            if nxt in (10, 13):
                step = 3 if (nxt == 13 and i + 2 < len(raw) and raw[i + 2] == 10) else 2
                i += step
                continue
        out.append(b)
        i += 1
    return _decode_pdf_bytes(out, utf16_hint=utf16_hint)


def _decode_pdf_hex_string(token: bytes, *, utf16_hint: bool = False) -> str:
    hx = re.sub(rb"\s+", b"", token[1:-1])
    if not hx:
        return ""
    if len(hx) % 2 == 1:
        hx += b"0"
    raw = bytes.fromhex(hx.decode("ascii"))
    return _decode_pdf_bytes(raw, utf16_hint=utf16_hint)


def _extract_pdf_literals(data: bytes) -> list[str]:
    literals: list[str] = []
    i = 0
    n = len(data)
    while i < n:
        pos = data.find(b"(", i)
        if pos == -1:
            break
        depth = 1
        j = pos + 1
        while j < n and depth > 0:
            b = data[j]
            if b == 92:
                j += 2
                continue
            if b == 40:
                depth += 1
            elif b == 41:
                depth -= 1
            j += 1
        if depth == 0:
            literals.append(_unescape_pdf_literal(data[pos + 1 : j - 1]))
        i = j
    return literals


def _mat_mul(m1: tuple[float, ...], m2: tuple[float, ...]) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def _is_num_token(tok: bytes) -> bool:
    if not tok:
        return False
    if tok[:1].isdigit():
        return True
    return tok[:1] in (b"+", b"-", b".") and len(tok) > 1


MAX_FORM_XOBJECT_DEPTH = 12


def _extract_pdf_subdict(dict_bytes: bytes, key: bytes, objs: dict[int, bytes]) -> bytes:
    src = dict_bytes.strip()
    if not src:
        return b""
    i = 2 if src.startswith(b"<<") else 0
    end = len(src) - 2 if src.endswith(b">>") else len(src)
    sub_depth = 0
    klen = len(key)
    while i < end:
        b = src[i]
        if b == 40:
            lit_depth = 1
            i += 1
            while i < end and lit_depth > 0:
                if src[i] == 92:
                    i += 2
                    continue
                if src[i] == 40:
                    lit_depth += 1
                elif src[i] == 41:
                    lit_depth -= 1
                i += 1
            continue
        if src[i : i + 2] == b"<<":
            sub_depth += 1
            i += 2
            continue
        if src[i : i + 2] == b">>":
            sub_depth = max(0, sub_depth - 1)
            i += 2
            continue
        if sub_depth == 0 and src[i : i + klen] == key:
            after = i + klen
            next_ch = src[after : after + 1]
            if not next_ch or next_ch in b" \t\r\n/<[":
                j = after
                while j < end and src[j] in b" \t\r\n":
                    j += 1
                ref_m = re.match(rb"(\d+)\s+\d+\s+R\b", src[j:end])
                if ref_m:
                    return objs.get(int(ref_m.group(1)), b"")
                if src[j : j + 2] == b"<<":
                    d = 0
                    k = j
                    while k < end:
                        if src[k] == 40:
                            ld = 1
                            k += 1
                            while k < end and ld > 0:
                                if src[k] == 92:
                                    k += 2
                                    continue
                                if src[k] == 40:
                                    ld += 1
                                elif src[k] == 41:
                                    ld -= 1
                                k += 1
                            continue
                        if src[k : k + 2] == b"<<":
                            d += 1
                            k += 2
                            continue
                        if src[k : k + 2] == b">>":
                            d -= 1
                            k += 2
                            if d == 0:
                                return src[j:k]
                            continue
                        k += 1
        i += 1
    return b""


def _resolve_scope_resources(dict_bytes: bytes, objs: dict[int, bytes]) -> tuple[dict[str, int], set[str]]:
    res_bytes = _extract_pdf_subdict(dict_bytes, b"/Resources", objs)
    cur = dict_bytes
    seen_parents: set[int] = set()
    for _ in range(4):
        if res_bytes:
            break
        pm = re.search(rb"/Parent\s+(\d+)\s+\d+\s+R\b", cur)
        if not pm:
            break
        pid = int(pm.group(1))
        if pid in seen_parents or pid not in objs:
            break
        seen_parents.add(pid)
        cur = objs[pid]
        res_bytes = _extract_pdf_subdict(cur, b"/Resources", objs)

    if not res_bytes:
        return {}, set()

    xobj_bytes = _extract_pdf_subdict(res_bytes, b"/XObject", objs)
    xobjects = {
        m.group(1).decode("latin1"): int(m.group(2))
        for m in re.finditer(rb"/([A-Za-z0-9._+-]+)\s+(\d+)\s+\d+\s+R\b", xobj_bytes)
    }

    font_bytes = _extract_pdf_subdict(res_bytes, b"/Font", objs)
    utf16_fonts: set[str] = set()
    for m in re.finditer(rb"/([A-Za-z0-9._+-]+)\s+(\d+)\s+\d+\s+R\b", font_bytes):
        fname = m.group(1).decode("latin1")
        fdict = objs.get(int(m.group(2)), b"")
        if b"/Identity-H" in fdict or b"/Identity-V" in fdict:
            utf16_fonts.add(fname)
    return xobjects, utf16_fonts


def _parse_form_matrix(dict_bytes: bytes, objs: dict[int, bytes]) -> tuple[float, float, float, float, float, float]:
    mat_raw = b""
    m_inline = re.search(rb"/Matrix\s*\[\s*([^\]]+)\]", dict_bytes)
    if m_inline:
        mat_raw = m_inline.group(1)
    else:
        m_ref = re.search(rb"/Matrix\s+(\d+)\s+\d+\s+R\b", dict_bytes)
        if m_ref:
            ref_body = objs.get(int(m_ref.group(1)), b"").strip()
            if ref_body.startswith(b"[") and ref_body.endswith(b"]"):
                mat_raw = ref_body[1:-1]
    if mat_raw:
        try:
            vals = tuple(float(x) for x in mat_raw.split())
            if len(vals) == 6:
                return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])
        except ValueError:
            pass
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _parse_pdf_stream_impl(
    data: bytes,
    *,
    initial_ctm: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    objs: dict[int, bytes] | None = None,
    streams: dict[int, bytes] | None = None,
    xobjects: dict[str, int] | None = None,
    utf16_fonts: set[str] | None = None,
    active_forms: frozenset[int] = frozenset(),
    depth: int = 0,
) -> tuple[str, float | None, float | None]:
    ctm = initial_ctm
    tm: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    stack: list[tuple[tuple[float, float, float, float, float, float], float, float, str]] = []
    font_size = 0.0
    font_name = ""
    tz = 1.0
    min_word_pt: float | None = None
    min_any_pt: float | None = None
    lines: list[str] = []
    cur_line: list[str] = []
    operands: list[bytes | list[bytes]] = []
    u16_set = utf16_fonts or set()

    tokens = PDF_TOKEN_RE.findall(data)
    idx = 0
    total = len(tokens)
    while idx < total:
        tok = tokens[idx]
        if tok == b"[":
            arr: list[bytes] = []
            idx += 1
            while idx < total and tokens[idx] != b"]":
                arr.append(tokens[idx])
                idx += 1
            operands.append(arr)
        elif tok.startswith((b"(", b"<", b"/")) or _is_num_token(tok):
            operands.append(tok)
        else:
            op = tok.decode("latin1")
            if op == "q":
                stack.append((ctm, font_size, tz, font_name))
            elif op == "Q":
                if stack:
                    ctm, font_size, tz, font_name = stack.pop()
            elif op == "cm" and len(operands) >= 6:
                try:
                    vals = tuple(float(x) for x in operands[-6:] if isinstance(x, bytes))
                    if len(vals) == 6:
                        ctm = _mat_mul(vals, ctm)
                except ValueError:
                    pass
            elif op == "BT":
                tm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            elif op == "Tm" and len(operands) >= 6:
                try:
                    vals = tuple(float(x) for x in operands[-6:] if isinstance(x, bytes))
                    if len(vals) == 6:
                        tm = vals
                        if cur_line:
                            lines.append("".join(cur_line))
                            cur_line = []
                except ValueError:
                    pass
            elif op in ("Td", "TD") and len(operands) >= 2:
                try:
                    dx = float(operands[-2]) if isinstance(operands[-2], bytes) else 0.0
                    dy = float(operands[-1]) if isinstance(operands[-1], bytes) else 0.0
                    if abs(dy) > 1.0:
                        if cur_line:
                            lines.append("".join(cur_line))
                            cur_line = []
                    elif abs(dx) > 3.0 and cur_line and not cur_line[-1].endswith(" "):
                        cur_line.append(" ")
                except ValueError:
                    pass
            elif op == "T*":
                if cur_line:
                    lines.append("".join(cur_line))
                    cur_line = []
            elif op == "Tf" and len(operands) >= 2 and isinstance(operands[-1], bytes):
                try:
                    font_size = abs(float(operands[-1]))
                    if isinstance(operands[-2], bytes) and operands[-2].startswith(b"/"):
                        font_name = operands[-2][1:].decode("latin1")
                except ValueError:
                    pass
            elif op == "Tz" and len(operands) >= 1 and isinstance(operands[-1], bytes):
                try:
                    tz = abs(float(operands[-1])) / 100.0
                except ValueError:
                    pass
            elif op == "Do" and operands and objs is not None and streams is not None and xobjects and depth < MAX_FORM_XOBJECT_DEPTH:
                last_tok = operands[-1]
                if isinstance(last_tok, bytes) and last_tok.startswith(b"/"):
                    xname = last_tok[1:].decode("latin1")
                    xoid = xobjects.get(xname)
                    if xoid is not None and xoid not in active_forms and xoid in streams:
                        xdict = objs.get(xoid, b"")
                        if re.search(rb"/Subtype\s*/Form\b", xdict):
                            if cur_line:
                                lines.append("".join(cur_line))
                                cur_line = []
                            form_mat = _parse_form_matrix(xdict, objs)
                            child_ctm = _mat_mul(form_mat, ctm)
                            child_xobjs, child_u16 = _resolve_scope_resources(xdict, objs)
                            c_txt, c_word_pt, c_any_pt = _parse_pdf_stream_impl(
                                streams[xoid],
                                initial_ctm=child_ctm,
                                objs=objs,
                                streams=streams,
                                xobjects={**xobjects, **child_xobjs},
                                utf16_fonts=u16_set | child_u16,
                                active_forms=active_forms | {xoid},
                                depth=depth + 1,
                            )
                            if c_txt:
                                lines.append(c_txt)
                            if c_word_pt is not None and (min_word_pt is None or c_word_pt < min_word_pt):
                                min_word_pt = c_word_pt
                            if c_any_pt is not None and (min_any_pt is None or c_any_pt < min_any_pt):
                                min_any_pt = c_any_pt
            elif op in ("Tj", "TJ", "'", '"') and operands:
                if op in ("'", '"') and cur_line:
                    lines.append("".join(cur_line))
                    cur_line = []
                rendered_parts: list[str] = []
                last_op = operands[-1]
                u16_hint = font_name in u16_set
                if op == "TJ" and isinstance(last_op, list):
                    for item in last_op:
                        if item.startswith(b"("):
                            rendered_parts.append(_unescape_pdf_literal(item[1:-1], utf16_hint=u16_hint))
                        elif item.startswith(b"<"):
                            rendered_parts.append(_decode_pdf_hex_string(item, utf16_hint=u16_hint))
                        elif _is_num_token(item):
                            try:
                                if float(item) <= -120.0:
                                    rendered_parts.append(" ")
                            except ValueError:
                                pass
                elif isinstance(last_op, bytes):
                    if last_op.startswith(b"("):
                        rendered_parts.append(_unescape_pdf_literal(last_op[1:-1], utf16_hint=u16_hint))
                    elif last_op.startswith(b"<"):
                        rendered_parts.append(_decode_pdf_hex_string(last_op, utf16_hint=u16_hint))

                chunk_text = "".join(rendered_parts)
                if chunk_text:
                    cur_line.append(chunk_text)
                if chunk_text.strip() and font_size > 0.0:
                    combined = _mat_mul(tm, ctm)
                    scale_y = math.hypot(combined[2], combined[3])
                    scale_x = math.hypot(combined[0], combined[1]) * tz
                    eff_pt = font_size * (min(scale_y, scale_x) if scale_x > 0.0 else scale_y)
                    if eff_pt > 0.0:
                        if min_any_pt is None or eff_pt < min_any_pt:
                            min_any_pt = eff_pt
                        alpha_count = sum(1 for ch in chunk_text if ch.isalpha())
                        if alpha_count >= 2 and (min_word_pt is None or eff_pt < min_word_pt):
                            min_word_pt = eff_pt
            operands.clear()
        idx += 1

    if cur_line:
        lines.append("".join(cur_line))
    return "\n".join(lines), min_word_pt, min_any_pt


def _parse_pdf_content_stream(data: bytes) -> tuple[str, float | None]:
    txt, min_word_pt, min_any_pt = _parse_pdf_stream_impl(data)
    return txt, (min_word_pt if min_word_pt is not None else min_any_pt)


def _decompress_pdf_stream(raw_stream: bytes) -> bytes | None:
    for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
        try:
            return zlib.decompress(raw_stream, wbits)
        except Exception:
            continue
    return None


def inspect_pdf_bytes(raw: bytes) -> dict:
    objs: dict[int, bytes] = {}
    streams: dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)endobj", raw, re.S):
        oid = int(m.group(1))
        body = m.group(2)
        sm = re.match(rb"^\s*(<<.*?>>)\s*stream\r?\n(.*?)\r?\nendstream\s*$", body, re.S)
        if sm:
            dict_bytes, stream_bytes = sm.group(1), sm.group(2)
            objs[oid] = dict_bytes
            dec = _decompress_pdf_stream(stream_bytes) if b"/FlateDecode" in dict_bytes else stream_bytes
            streams[oid] = dec if dec is not None else stream_bytes
        else:
            objs[oid] = body.strip()

    for oid, dict_bytes in list(objs.items()):
        if re.search(rb"/Type\s*/ObjStm\b", dict_bytes) and oid in streams:
            n_match = re.search(rb"/N\s+(\d+)", dict_bytes)
            first_match = re.search(rb"/First\s+(\d+)", dict_bytes)
            if not n_match or not first_match:
                continue
            n_objs = int(n_match.group(1))
            first_off = int(first_match.group(1))
            stm_data = streams[oid]
            header_nums = [int(x) for x in stm_data[:first_off].split() if x.isdigit()]
            for idx in range(min(n_objs, len(header_nums) // 2)):
                sub_oid = header_nums[2 * idx]
                rel_off = header_nums[2 * idx + 1]
                end_off = header_nums[2 * (idx + 1) + 1] if idx + 1 < n_objs and 2 * (idx + 1) + 1 < len(header_nums) else len(stm_data) - first_off
                if sub_oid not in objs:
                    objs[sub_oid] = stm_data[first_off + rel_off : first_off + end_off].strip()

    page_oids: list[int] = []
    cat_oid = next((oid for oid, d in objs.items() if re.search(rb"/Type\s*/Catalog\b", d)), None)
    if cat_oid is not None:
        pm = re.search(rb"/Pages\s+(\d+)\s+\d+\s+R", objs[cat_oid])
        if pm:
            visited_nodes: set[int] = set()

            def _walk_pages(node_oid: int) -> None:
                if node_oid in visited_nodes:
                    return
                visited_nodes.add(node_oid)
                d = objs.get(node_oid, b"")
                if re.search(rb"/Type\s*/Page\b(?!s)", d):
                    page_oids.append(node_oid)
                    return
                km = re.search(rb"/Kids\s*\[(.*?)\]", d, re.S)
                if km:
                    for ref in re.findall(rb"(\d+)\s+\d+\s+R", km.group(1)):
                        _walk_pages(int(ref))

            _walk_pages(int(pm.group(1)))

    if not page_oids:
        page_oids = [oid for oid, d in sorted(objs.items()) if re.search(rb"/Type\s*/Page\b(?!s)", d)]

    page_texts: list[str] = []
    page_min_font_pt: dict[int, float] = {}
    for page_num, poid in enumerate(page_oids, 1):
        pdict = objs.get(poid, b"")
        cm = re.search(rb"/Contents\s+(?:\[(.*?)\]|(\d+)\s+\d+\s+R)", pdict, re.S)
        content_oids: list[int] = []
        if cm:
            if cm.group(1) is not None:
                content_oids = [int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", cm.group(1))]
            elif cm.group(2) is not None:
                content_oids = [int(cm.group(2))]
        page_stream = b"\n".join(streams[cid] for cid in content_oids if cid in streams)
        page_xobjs, page_u16 = _resolve_scope_resources(pdict, objs)
        ptext, p_word_pt, p_any_pt = _parse_pdf_stream_impl(
            page_stream,
            objs=objs,
            streams=streams,
            xobjects=page_xobjs,
            utf16_fonts=page_u16,
        )
        pmin = p_word_pt if p_word_pt is not None else p_any_pt
        page_texts.append(ptext)
        if pmin is not None:
            page_min_font_pt[page_num] = pmin

    blobs = [raw, *objs.values(), *streams.values()]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        dec = _decompress_pdf_stream(m.group(1))
        if dec is not None:
            blobs.append(dec)
    merged = b"\n".join(blobs)

    page_objs_cnt = len(re.findall(rb"/Type\s*/Page\b(?!s)", merged))
    counts = [int(a or b) for a, b in re.findall(rb"/Type\s*/Pages\b[^>]{0,160}/Count\s+(\d+)|/Count\s+(\d+)[^>]{0,160}/Type\s*/Pages\b", merged)]
    pages = len(page_oids) if page_oids else (max([page_objs_cnt, *counts]) if (page_objs_cnt or counts) else 0)

    authors = [_unescape_pdf_literal(a) for a in re.findall(rb"/Author\s*\(([^()\\]*(?:\\.[^()\\]*)*)\)", merged)]
    titles = [_unescape_pdf_literal(t) for t in re.findall(rb"/Title\s*\(([^()\\]*(?:\\.[^()\\]*)*)\)", merged)]

    text_blocks = [*authors, *titles, *(page_texts if any(t.strip() for t in page_texts) else _extract_pdf_literals(merged))]
    body_text = "\n".join(text_blocks)
    dehyphenated = (
        re.sub(r"-\s*(?:\d{3,4}\s*)?\n\s*", "", body_text)
        + "\n"
        + re.sub(r"-\s*(?:\d{3,4}\s*)?\n\s*", "-", body_text)
    )

    min_rendered_pt = min(page_min_font_pt.values()) if page_min_font_pt else None
    min_rendered_page = min(page_min_font_pt, key=lambda k: page_min_font_pt[k]) if page_min_font_pt else None

    return {
        "pages": pages,
        "authors": authors,
        "titles": titles,
        "page_texts": page_texts,
        "page_min_font_pt": page_min_font_pt,
        "min_rendered_font_pt": min_rendered_pt,
        "min_rendered_font_page": min_rendered_page,
        "text": body_text,
        "dehyphenated_text": dehyphenated,
        "compact_text": re.sub(r"\s+", "", body_text).lower(),
    }


def scan_text_for_host_pii(text: str, usernames: list[str]) -> list[str]:
    hits: list[str] = []
    for pat in HOST_PII_PATTERNS:
        hits.extend(m.group(0).strip() for m in pat.finditer(text))
    for uname in usernames:
        if uname and re.search(rf"(?<![A-Za-z0-9]){re.escape(uname)}(?![A-Za-z0-9])", text):
            hits.append(uname)
    return hits


def contains_term(text: str, compact_text: str, term: str) -> bool:
    if term.lower() in text.lower():
        return True
    compact_term = re.sub(r"\s+", "", term).lower()
    return bool(compact_term and compact_term in compact_text)


CLAIM_PAREN_ADVERB_RE = re.compile(
    r",\s*(?:however|in\s+fact|therefore|thus|moreover|indeed|for\s+instance|for\s+example|at\s+[0-9.a-zA-Z%=+\-\s]+)\s*,",
    re.I,
)
CLAIM_CLAUSE_SPLIT_RE = re.compile(
    r"[;!?:\n]+|(?<!\d)\.(?!\d)|\u2014|--|\b(?:but|yet|however|whereas|nevertheless|nonetheless|instead)\b|,\s*(?=(?:and|so)\s+(?:it|we|they|this|these|that|those|the|our|a|an)\b)",
    re.I,
)
CLAIM_CONCESSIVE_HEAD_RE = re.compile(r"^\s*(?:although|though|even\s+though|while)\b", re.I)
CLAIM_PRE_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:did|does|do|can|could|would|should|will|may|might|is|are|was|were|be|been|being|has|have|had)\s+not\b|"
    r"\b(?:cannot|didn't|doesn't|don't|can't|couldn't|wouldn't|shouldn't|won't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't)\b|"
    r"\bnot\b(?!\s+(?:only|merely|just|simply)\b)|"
    r"\b(?:neither|nor|without)\b|"
    r"\bno\s+(?:[a-z0-9_-]+\s+){0,2}(?:evidence|support|proof|indication|claim|claims|finding|sign|guarantee)?|"
    r"\bnever\b(?:\s+(?:even|ever))?(?:\s+(?:claim\w*|establish\w*|show\w*|prov\w*|demonstrat\w*|support\w*|confirm\w*|assert\w*|imply|implies|implied|reach\w*|achiev\w*|attain\w*|pass\w*|pareto[-\s]*dominat\w*|dominat\w*))?|"
    r"\b(?:fail(?:s|ed|ing)?\s+to|unable\s+to|insufficient\s+to|(?:fall(?:s|ing)?|fell|stop(?:s|ped|ping)?)\s+short\s+of|lack(?:s|ed|ing)?(?:\s+of)?|absence\s+of|free\s+of|rule(?:s|d)?\s+out|ruling\s+out|reject(?:s|ed|ing)?|refut(?:e|es|ed|ing)|disprov(?:e|es|ed|ing)|contradict(?:s|ed|ing)?|inconclusive)"
    r")"
    r"(?:\s+[A-Za-z0-9_()/%=+.\-$\\]+){0,6}\s*$"
    r"|"
    r"\bnon[-\s]+$",
    re.I,
)
CLAIM_POST_NEGATION_RE = re.compile(
    r"^\s*(?:[A-Za-z0-9_()/%=+.\-$\\]+\s+){0,5}"
    r"(?:"
    r"(?:was|were|is|are|remained|remains|proved|stay(?:s|ed)?)\s+(?:not\b|inconclusive\b|unestablished\b|unsupported\b|unproven\b|rejected\b|refuted\b|insufficient\b|ruled\s+out\b)|"
    r"(?:did|does|do)\s+not\s+(?:hold|apply|pass|succeed)\b|"
    r"(?:didn't|doesn't|don't)\s+(?:hold|apply|pass|succeed)\b|"
    r"(?:failed|fails)\b|"
    r"inconclusive\b"
    r")",
    re.I,
)
CLAIM_EPISTEMIC_AFTER_NEVER_RE = re.compile(
    r"^\s*(?:even\s+|ever\s+)?"
    r"(?:claim\w*|establish\w*|assert\w*|stat\w*|argu\w*|suggest\w*|imply|implies|implied|prov\w*|show\w*|"
    r"demonstrat\w*|support\w*|confirm\w*|conclud\w*|report\w*|reach\w*|attain\w*|achiev\w*|pass\w*|"
    r"pareto[-\s]*dominat\w*|dominat\w*|equivalen\w*)\b",
    re.I,
)


def _normalize_pdf_text_for_clauses(text: str) -> str:
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-")
    cleaned = re.sub(r"(?<=[A-Za-z])-\s*(?:\d{3,4})?\s*\r?\n\s*(?=[A-Za-z])", "", cleaned)
    cleaned = re.sub(r"(?m)(?:(?<=[A-Za-z.,;:)!?\"'\]}])\d{3,4}|\s+\d{3,4})\s*$", "", cleaned)
    cleaned = re.sub(r"\r?\n\s*\r?\n+", "\n\n", cleaned)
    cleaned = re.sub(r"(?<!\n)\r?\n(?!\n)", " ", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned)


def _iter_claim_clauses(text: str) -> list[str]:
    norm = _normalize_pdf_text_for_clauses(text)
    norm = re.sub(r"\b(?:e\.g|i\.e|vs|cf|al)\.", lambda m: m.group(0).replace(".", ""), norm, flags=re.I)
    norm = CLAIM_PAREN_ADVERB_RE.sub(" ", norm)
    clauses: list[str] = []
    for raw_clause in CLAIM_CLAUSE_SPLIT_RE.split(norm):
        chunk = raw_clause.strip()
        if not chunk:
            continue
        if CLAIM_CONCESSIVE_HEAD_RE.match(chunk) and "," in chunk:
            head, _, tail = chunk.partition(",")
            if head.strip():
                clauses.append(head.strip())
            if tail.strip():
                clauses.append(tail.strip())
        else:
            clauses.append(chunk)
    return clauses


def _compile_claim_phrase_re(phrase: str) -> re.Pattern[str]:
    parts = [p for p in re.split(r"[\s\-\u2010-\u2015]+", phrase.strip()) if p]
    if not parts:
        return re.compile(r"(?!x)x")
    regex_parts = [re.escape(p) for p in parts[:-1]]
    last = parts[-1]
    low_last = last.lower()
    if low_last.endswith("e") and len(last) >= 4 and low_last not in {"equivalence", "none", "true", "false", "same", "more"}:
        regex_parts.append(re.escape(last[:-1]) + r"(?:e|es|ed|ing)\b")
    elif last[-1].isalpha():
        regex_parts.append(re.escape(last) + r"(?:s|es|ed|ing)?\b")
    else:
        regex_parts.append(re.escape(last))
    lead = r"(?<![A-Za-z0-9])" if parts[0][0].isalnum() else ""
    return re.compile(lead + r"[\s\-\u2010-\u2015]*".join(regex_parts), re.I)


def contains_affirmative_claim_phrase(text: str, phrase: str) -> bool:
    clean_phrase = phrase.strip()
    if not clean_phrase:
        return False
    is_never = clean_phrase.lower() == "never"
    phrase_re = re.compile(r"\bnever\b", re.I) if is_never else _compile_claim_phrase_re(clean_phrase)
    for clause in _iter_claim_clauses(text):
        for match in phrase_re.finditer(clause):
            prefix = clause[: match.start()]
            suffix = clause[match.end() :]
            if is_never:
                if CLAIM_PRE_NEGATION_RE.search(prefix) or CLAIM_EPISTEMIC_AFTER_NEVER_RE.search(suffix):
                    continue
            else:
                if CLAIM_PRE_NEGATION_RE.search(prefix) or CLAIM_POST_NEGATION_RE.search(suffix):
                    continue
            return True
    return False


def _resolve_zip_artifact_member(
    rel_path: str,
    name_set: set[str],
    receipt_rel_dir: str,
    freeze_member: str | None,
) -> str | None:
    rel_clean = rel_path.replace("\\", "/").strip().lstrip("./").rstrip("/")
    if not rel_clean:
        return None
    prefixes: list[str] = ["", "study"]
    if freeze_member:
        f_parts = [p for p in freeze_member.replace("\\", "/").split("/") if p]
        if len(f_parts) > 1 and f_parts[0] not in prefixes:
            prefixes.append(f_parts[0])
    top_dirs = {n.split("/", 1)[0] for n in name_set if "/" in n}
    for td in sorted(top_dirs):
        if td not in prefixes:
            prefixes.append(td)

    rel_candidates = [rel_clean]
    clean_rec_dir = receipt_rel_dir.replace("\\", "/").strip().strip("./")
    if clean_rec_dir and not rel_clean.startswith(clean_rec_dir + "/"):
        rel_candidates.append(f"{clean_rec_dir}/{rel_clean}")

    for cand in rel_candidates:
        for pref in prefixes:
            member = f"{pref}/{cand}" if pref else cand
            if member in name_set:
                return member
    return None


def load_identity_file(path: Path) -> tuple[list[str], list[str], set[str]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return [], [], set()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            terms = [str(x).strip() for x in parsed if str(x).strip()]
            return terms, [], set()
        if isinstance(parsed, dict):
            terms = [str(x).strip() for x in (parsed.get("forbidden_identity_terms") or []) if str(x).strip()]
            users = [str(x).strip() for x in (parsed.get("forbidden_host_usernames") or []) if str(x).strip()]
            hashes = {str(x).strip().lower() for x in (parsed.get("forbidden_identity_sha256") or []) if str(x).strip()}
            return terms, users, hashes
    except json.JSONDecodeError:
        pass
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return lines, [], set()


def check_main_body_pages(pdf_info: dict, max_main_body_pages: int, errors: list[str]) -> None:
    page_texts: list[str] = pdf_info.get("page_texts") or []
    if not page_texts:
        return

    backmatter_page: int | None = None
    backmatter_offset = 0
    for pno, ptxt in enumerate(page_texts, 1):
        m = BACKMATTER_HEADING_RE.search(ptxt)
        if m:
            backmatter_page = pno
            backmatter_offset = m.start()
            break

    if backmatter_page is None or backmatter_page > max_main_body_pages + 1:
        errors.append(
            f"main-body page cap exceeded: neither Limitations nor References appears by page {max_main_body_pages + 1} (max_main_body_pages={max_main_body_pages})"
        )

    for pno in range(max_main_body_pages + 1, len(page_texts) + 1):
        ptxt = page_texts[pno - 1]
        if backmatter_page is not None and pno > backmatter_page:
            app_m = APPENDIX_HEADING_RE.search(ptxt)
            if app_m and app_m.start() == 0:
                continue
        scan_slice = ptxt[:backmatter_offset] if (backmatter_page == pno) else ptxt
        if backmatter_page is not None and pno > backmatter_page:
            app_m = APPENDIX_HEADING_RE.search(scan_slice)
            if app_m:
                scan_slice = scan_slice[: app_m.start()]
        for raw_line in scan_slice.splitlines():
            clean_line = re.sub(r"\s+\d{3,4}\s*$", "", raw_line).strip()
            if clean_line and NUMBERED_MAIN_SECTION_RE.match(clean_line):
                errors.append(
                    f"numbered main section appears after max_main_body_pages {max_main_body_pages} on page {pno}: {clean_line[:60]}"
                )
                break


def verify_zip_amendments(zf: zipfile.ZipFile, freeze_member: str, errors: list[str]) -> None:
    if freeze_member not in zf.namelist():
        errors.append(f"freeze file missing in zip: {freeze_member}")
        return
    freeze = json.loads(zf.read(freeze_member).decode("utf-8"))
    frozen_map = freeze.get("frozen_files") or freeze.get("hashes") or {}
    parent_parts = list(Path(freeze_member).parent.parts)
    candidate_bases = ["/".join(parent_parts[:k]) for k in range(len(parent_parts), -1, -1)]
    name_set = set(zf.namelist())

    base = ""
    if frozen_map:
        first_rel = next(iter(frozen_map)).lstrip("./")
        base = next((b for b in candidate_bases if (f"{b}/{first_rel}" if b else first_rel) in name_set), candidate_bases[0])
    elif candidate_bases:
        base = candidate_bases[0]

    def member_path(rel: str) -> str:
        rel_clean = rel.strip().lstrip("./").rstrip("/")
        if rel_clean in name_set or any(n.startswith(rel_clean + "/") for n in name_set):
            return rel_clean
        return f"{base}/{rel_clean}" if base else rel_clean

    for rel, expected in frozen_map.items():
        m = member_path(rel)
        if m not in name_set:
            errors.append(f"frozen member missing in zip: {rel}")
        elif sha256_bytes(zf.read(m)) != expected:
            errors.append(f"frozen member hash mismatch in zip: {rel}")

    amendments = freeze.get("amendments") or (freeze.get("post_inference_audit_amendments") or {}).get("amended_files") or []
    if amendments:
        orig_map = freeze.get("original_frozen_files") or freeze.get("original_pre_inference_hashes") or {}
        snap_dir = freeze.get("pre_freeze_snapshots_dir")
        if not snap_dir:
            errors.append("zip freeze declares amendments without pre_freeze_snapshots_dir")
            return
        snap_prefix = member_path(snap_dir) + "/"
        for entry in amendments:
            rel = (entry.get("file", "") if isinstance(entry, dict) else str(entry)).lstrip("./")
            rel_no_base = rel[len(base) + 1 :] if base and rel.startswith(base + "/") else rel
            candidates = (snap_prefix + rel, snap_prefix + rel_no_base, snap_prefix + Path(rel).name)
            snap_member = next((c for c in candidates if c in name_set), None)
            if not snap_member:
                errors.append(f"missing pre_freeze snapshot in zip for amended file: {rel}")
            elif rel in orig_map and sha256_bytes(zf.read(snap_member)) != orig_map[rel]:
                errors.append(f"pre_freeze snapshot hash mismatch in zip for: {rel}")


def check_urls(urls: list[str], errors: list[str]) -> None:
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": "wf-research-release-gate/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status >= 400:
                    errors.append(f"URL returned HTTP {resp.status}: {url}")
        except urllib.error.HTTPError as err:
            if err.code != 403:
                errors.append(f"URL returned HTTP {err.code}: {url}")
        except Exception as err:
            errors.append(f"URL unreachable ({err}): {url}")


def validate_review_receipt(receipt: dict, track: str) -> None:
    """Validate the reviewer's own statement against the released artifact digests."""
    kind = receipt.get("receipt_kind")
    if kind == "automated_packaging_integrity_check":
        if receipt.get("independent_review_claimed") is not False:
            raise ValueError("automated packaging cannot attest to independent review")
        return
    if kind is None and "independent_review_claimed" not in receipt:
        return  # Historical receipts only bind artifact digests.
    if kind != "bound_external_review_report" or receipt.get("independent_review_claimed") is not True:
        raise ValueError("invalid review receipt provenance")
    raw = receipt.get("external_review_report_text")
    if not isinstance(raw, str) or sha256_bytes(raw.encode("utf-8")) != receipt.get("external_review_report_sha256"):
        raise ValueError("external review report missing or digest mismatch")
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get("verdict") != "pass" or report.get("independent_review_claimed") is not True:
        raise ValueError("external reviewer must explicitly attest to independence and return pass")
    session = report.get("reviewer_session")
    if not isinstance(session, str) or not session.strip() or session != receipt.get("reviewer_session"):
        raise ValueError("missing or mismatched external reviewer session")
    if report.get("track") != track:
        raise ValueError("external review track mismatch")
    if receipt.get("checked_sections") != report.get("checked_sections"):
        raise ValueError("external review scope differs from the reviewer's statement")
    if "checked_sections" in report:
        sections = report["checked_sections"]
        if not isinstance(sections, list) or not all(isinstance(s, str) and s.strip() for s in sections):
            raise ValueError("external review checked_sections must be a list of section names")
    for key in ("pdf_sha256", "zip_sha256", "analysis_receipt_sha256"):
        digest = report.get(key)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != receipt.get(key):
            raise ValueError(f"external review {key} mismatch")


def verify_release(
    manifest_path: Path,
    *,
    check_live_urls: bool = False,
    repo_root: Path | None = None,
    identity_file: Path | None = None,
    strict_blind_manifest: bool = False,
) -> None:
    root = manifest_path.resolve().parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    track = str(manifest.get("track") or "").strip().lower()
    if track not in {"double-blind", *PREPRINT_TRACKS}:
        raise ValueError(f"track must be double-blind or one of {sorted(PREPRINT_TRACKS)}: got {track!r}")

    errors: list[str] = []
    pdf_path = (root / manifest["pdf_path"]).resolve()
    pdf_bytes = pdf_path.read_bytes()
    pdf_info = inspect_pdf_bytes(pdf_bytes)

    max_pages = manifest.get("max_total_pages")
    if isinstance(max_pages, int) and pdf_info["pages"] > max_pages:
        errors.append(f"PDF page count {pdf_info['pages']} exceeds max_total_pages {max_pages}")

    max_main_pages = manifest.get("max_main_body_pages")
    if isinstance(max_main_pages, int) and max_main_pages > 0:
        check_main_body_pages(pdf_info, max_main_pages, errors)

    raw_min_font = manifest.get("min_font_pt", 6.0)
    if raw_min_font is not None and float(raw_min_font) > 0.0:
        min_font_floor = float(raw_min_font)
        for pno, mpt in sorted(pdf_info["page_min_font_pt"].items()):
            if mpt + 1e-6 < min_font_floor:
                errors.append(f"PDF contains unreadable text at {mpt:.2f} pt (< min_font_pt {min_font_floor:.2f} pt) on page {pno}")

    manifest_id_terms = [t for t in manifest.get("forbidden_identity_terms") or [] if isinstance(t, str) and t.strip()]
    manifest_host_users = [u for u in manifest.get("forbidden_host_usernames") or [] if isinstance(u, str) and u.strip()]
    manifest_id_hashes = {
        h.strip().lower()
        for h in (manifest.get("forbidden_identity_sha256") or [])
        if isinstance(h, str) and h.strip()
    }

    ext_terms: list[str] = []
    ext_users: list[str] = []
    ext_hashes: set[str] = set()
    if identity_file is not None:
        id_file_res = identity_file.resolve()
        if track == "double-blind":
            if id_file_res.is_relative_to(root) or (repo_root is not None and id_file_res.is_relative_to(repo_root.resolve())):
                errors.append(f"identity_file must be stored outside the double-blind workspace: {identity_file}")
        ext_terms, ext_users, ext_hashes = load_identity_file(id_file_res)

    if track == "double-blind":
        in_git_repo = any((anc / ".git").exists() for anc in (root, *root.parents))
        explicit_forbid = manifest.get("forbid_plaintext_identity_in_manifest")
        enforce_hashed_manifest = bool(
            strict_blind_manifest
            or manifest.get("require_hashed_identity_manifest")
            or repo_root is not None
            or explicit_forbid is True
            or (in_git_repo and explicit_forbid is not False)
        )
        if enforce_hashed_manifest and (manifest_id_terms or manifest_host_users):
            leaked_keys = [
                key
                for key, vals in (
                    ("forbidden_identity_terms", manifest_id_terms),
                    ("forbidden_host_usernames", manifest_host_users),
                )
                if vals
            ]
            errors.append(
                f"plaintext author identity forbidden in double-blind manifest ({', '.join(leaked_keys)}); use forbidden_identity_sha256 or --identity-file"
            )

    id_terms = [*manifest_id_terms, *ext_terms]
    host_usernames = [*manifest_host_users, *ext_users]
    id_hashes = manifest_id_hashes | ext_hashes

    if track == "double-blind":
        for term in id_terms:
            if contains_term(pdf_info["dehyphenated_text"], pdf_info["compact_text"], term):
                errors.append(f"double-blind identity leak in PDF: {term}")
        if id_hashes:
            matched_pdf_hashes = sorted(id_hashes & extract_identity_candidate_hashes(pdf_info["text"]))
            if matched_pdf_hashes:
                errors.append(f"double-blind hashed identity leak in PDF: sha256:{matched_pdf_hashes[0][:12]}")
    else:
        for marker in ("Anonymous Authors", "Double-Blind Review Submission"):
            if contains_term(pdf_info["dehyphenated_text"], pdf_info["compact_text"], marker):
                errors.append(f"{track} PDF still contains double-blind placeholder: {marker}")

    pdf_pii = scan_text_for_host_pii(pdf_info["text"], host_usernames)
    if pdf_pii:
        errors.append(f"host PII detected in PDF: {pdf_pii[:3]}")

    extra_forbidden_phrases: list[str] = []
    analysis_rel = manifest.get("analysis_receipt")
    strict_analysis_receipt = manifest.get("strict_analysis_receipt") is True
    require_bound_artifacts = manifest.get("require_bound_analysis_artifacts") is True
    has_req_analysis_secs = "required_analysis_sections" in manifest and manifest["required_analysis_sections"] is not None
    receipt_bytes = b""
    receipt_sha = ""
    receipt_artifact_shas: dict[str, str] = {}
    receipt_rel_dir = ""

    if not analysis_rel and (strict_analysis_receipt or require_bound_artifacts or has_req_analysis_secs):
        errors.append(
            "analysis_receipt is required when strict_analysis_receipt, required_analysis_sections, or require_bound_analysis_artifacts is set"
        )

    req_analysis_secs: list[str] = []
    if has_req_analysis_secs:
        raw_req_secs = manifest.get("required_analysis_sections")
        if (
            not isinstance(raw_req_secs, list)
            or not raw_req_secs
            or any(not isinstance(s, str) or not s.strip() for s in raw_req_secs)
        ):
            errors.append("required_analysis_sections must be a non-empty list of section names")
        else:
            req_analysis_secs = [s.strip() for s in raw_req_secs]
    elif strict_analysis_receipt:
        errors.append("required_analysis_sections must be a non-empty list when strict_analysis_receipt is true")

    if analysis_rel:
        receipt_rel_dir = Path(str(analysis_rel)).parent.as_posix()
        analysis_path = (root / str(analysis_rel)).resolve()
        if not analysis_path.is_file():
            errors.append(f"analysis_receipt file missing: {analysis_rel}")
        else:
            receipt_bytes = analysis_path.read_bytes()
            receipt_sha = sha256_bytes(receipt_bytes)
            receipt = json.loads(receipt_bytes.decode("utf-8"))
            if not isinstance(receipt, dict) or receipt.get("verdict") != "pass":
                verdict_val = receipt.get("verdict") if isinstance(receipt, dict) else receipt
                errors.append(f"analysis_receipt verdict is not pass: {verdict_val!r}")
            if isinstance(receipt, dict):
                extra_forbidden_phrases.extend(
                    str(p).strip() for p in (receipt.get("forbidden_claim_phrases") or []) if str(p).strip()
                )
                if req_analysis_secs:
                    checked_raw = receipt.get("checked_sections")
                    checked_set = (
                        {str(s).strip() for s in checked_raw if isinstance(s, str) and s.strip()}
                        if isinstance(checked_raw, list)
                        else set()
                    )
                    missing_secs = [s for s in req_analysis_secs if s not in checked_set]
                    if missing_secs:
                        errors.append(
                            f"analysis_receipt missing required_analysis_sections: {missing_secs} (checked_sections={sorted(checked_set)})"
                        )

                raw_art_shas = receipt.get("artifact_sha256s")
                if raw_art_shas is not None and not isinstance(raw_art_shas, dict):
                    errors.append("analysis_receipt artifact_sha256s must be an object")
                elif isinstance(raw_art_shas, dict):
                    for k, v in raw_art_shas.items():
                        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
                            errors.append(f"analysis_receipt invalid artifact_sha256s entry {k!r}: {v!r}")
                        else:
                            receipt_artifact_shas[k.strip()] = v.strip().lower()

                if require_bound_artifacts and not receipt_artifact_shas:
                    errors.append("analysis_receipt artifact_sha256s cannot be empty when require_bound_analysis_artifacts is true")

    claim_phrases = [
        *(str(p).strip() for p in (manifest.get("forbidden_claim_phrases") or []) if isinstance(p, str) and p.strip()),
        *extra_forbidden_phrases,
    ]
    for phrase in claim_phrases:
        if contains_affirmative_claim_phrase(pdf_info["text"], phrase):
            errors.append(f"forbidden claim phrase in PDF: {phrase}")

    zip_rel = manifest.get("reproducibility_zip")
    if require_bound_artifacts and not zip_rel:
        errors.append("reproducibility_zip is required when require_bound_analysis_artifacts is true")
    zip_bytes = b""
    if zip_rel:
        zip_path = (root / zip_rel).resolve()
        zip_bytes = zip_path.read_bytes()
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            name_set = set(names)
            has_license = any(Path(n).name.upper().startswith(("LICENSE", "COPYING")) for n in names)
            if manifest.get("require_license", True) and not has_license:
                errors.append("reproducibility_zip is missing a LICENSE or COPYING file")

            notice_blob: list[str] = []
            for name in names:
                raw = zf.read(name)
                suffix = Path(name).suffix.lower()
                upper_name = Path(name).name.upper()
                if suffix == ".pdf":
                    zpdf = inspect_pdf_bytes(raw)
                    text, scan_txt, compact = zpdf["text"], zpdf["dehyphenated_text"], zpdf["compact_text"]
                elif suffix in TEXT_SUFFIXES or upper_name.startswith(("README", "LICENSE", "NOTICE", "COPYING")):
                    text = raw.decode("utf-8", errors="replace")
                    scan_txt = text
                    compact = re.sub(r"\s+", "", text).lower()
                else:
                    continue

                if "NOTICE" in upper_name or upper_name.startswith(("README", "LICENSE", "COPYING")):
                    notice_blob.append(text)
                if upper_name == "README.MD" and track in PREPRINT_TRACKS and "double-blind" in text.lower():
                    errors.append(f"{track} reproducibility_zip {name} contradicts track by claiming double-blind")
                if track == "double-blind":
                    for term in id_terms:
                        if contains_term(scan_txt, compact, term):
                            errors.append(f"double-blind identity leak in {name}: {term}")
                    if id_hashes:
                        matched_member_hashes = sorted(id_hashes & extract_identity_candidate_hashes(text))
                        if matched_member_hashes:
                            errors.append(f"double-blind hashed identity leak in {name}: sha256:{matched_member_hashes[0][:12]}")
                pii_hits = scan_text_for_host_pii(text, host_usernames)
                if pii_hits:
                    errors.append(f"host PII in {name}: {pii_hits[:3]}")

            combined_notices = "\n".join(notice_blob)
            for req_notice in manifest.get("required_notices") or []:
                if req_notice.lower() not in combined_notices.lower():
                    errors.append(f"required third-party notice missing in zip docs: {req_notice}")

            freeze_in_zip = manifest.get("freeze_file_in_zip")
            if freeze_in_zip:
                verify_zip_amendments(zf, freeze_in_zip, errors)

            for rel_art, expected_art_sha in receipt_artifact_shas.items():
                resolved_member = _resolve_zip_artifact_member(rel_art, name_set, receipt_rel_dir, freeze_in_zip)
                if resolved_member is None:
                    errors.append(f"analysis_receipt bound artifact missing in zip: {rel_art}")
                else:
                    actual_art_sha = sha256_bytes(zf.read(resolved_member))
                    if actual_art_sha != expected_art_sha:
                        errors.append(
                            f"analysis_receipt bound artifact hash mismatch in zip for {rel_art} ({resolved_member}): "
                            f"expected {expected_art_sha}, got {actual_art_sha}"
                        )

    review_rel = manifest.get("final_review")
    if review_rel:
        review = json.loads((root / review_rel).resolve().read_text(encoding="utf-8"))
        validate_review_receipt(review, track)
        if review.get("receipt_kind") == "bound_external_review_report" and not (zip_rel and analysis_rel):
            errors.append("external review requires reproducibility_zip and analysis_receipt in the manifest")
        if review.get("verdict") != "pass":
            errors.append("final_review verdict is not pass")
        if review.get("pdf_sha256") != sha256_bytes(pdf_bytes):
            errors.append("PDF sha256 changed after final_review approval")
        if zip_rel and review.get("zip_sha256") != sha256_bytes(zip_bytes):
            errors.append("reproducibility_zip sha256 changed after final_review approval")
        if analysis_rel:
            rev_receipt_sha = review.get("analysis_receipt_sha256")
            if rev_receipt_sha is not None or require_bound_artifacts:
                if not isinstance(rev_receipt_sha, str) or not rev_receipt_sha.strip():
                    errors.append("final_review missing analysis_receipt_sha256")
                elif not receipt_sha or rev_receipt_sha.strip().lower() != receipt_sha:
                    errors.append("analysis_receipt sha256 changed after final_review approval")

    if repo_root is not None:
        proc = subprocess.run(["git", "-C", str(repo_root), "ls-files"], capture_output=True, text=True)
        if proc.returncode == 0:
            for rel in proc.stdout.splitlines():
                fpath = repo_root / rel
                if fpath.is_file() and fpath.suffix.lower() in TEXT_SUFFIXES:
                    content = fpath.read_text(encoding="utf-8", errors="replace")
                    hits = scan_text_for_host_pii(content, host_usernames)
                    if hits:
                        errors.append(f"host PII in git-tracked {rel}: {hits[:2]}")
                    if track == "double-blind" and id_hashes:
                        matched_repo_hashes = sorted(id_hashes & extract_identity_candidate_hashes(content))
                        if matched_repo_hashes:
                            errors.append(f"double-blind hashed identity leak in git-tracked {rel}: sha256:{matched_repo_hashes[0][:12]}")

    if check_live_urls and manifest.get("release_urls"):
        check_urls(manifest["release_urls"], errors)

    if errors:
        raise ValueError("; ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify venue format, PII/anonymity, licenses, archive snapshots, and post-review hashes.")
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("--check-urls", action="store_true")
    parser.add_argument("--repo", type=Path, default=None)
    parser.add_argument("--identity-file", type=Path, default=None)
    parser.add_argument("--strict-blind-manifest", action="store_true")
    parser.add_argument("--hash-identity-terms", nargs="+", metavar="TERM")
    args = parser.parse_args()
    try:
        if args.hash_identity_terms:
            print(json.dumps({"forbidden_identity_sha256": hash_identity_terms(args.hash_identity_terms)}, indent=2))
            return
        if args.manifest is None:
            parser.error("manifest path is required unless --hash-identity-terms is set")
        verify_release(
            args.manifest,
            check_live_urls=args.check_urls,
            repo_root=args.repo,
            identity_file=args.identity_file,
            strict_blind_manifest=args.strict_blind_manifest,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, zipfile.BadZipFile) as err:
        parser.exit(1, f"BLOCKED: {err}\n")
    print(f"PASS release {args.manifest}")


if __name__ == "__main__":
    main()
