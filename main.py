
import os
import re
import json
import uuid
import math
import time
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Union, Tuple

import fitz  # pymupdf
import pdfplumber
from PIL import Image
import pytesseract

from pydantic import BaseModel, Field, ValidationError

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END


# ============================================================
# 1) SCHEMAS
# ============================================================

AttrValue = Union[str, int, float, List[str]]

class Evidence(BaseModel):
    raw_row_text: Optional[str] = None
    raw_text_snippet: Optional[str] = None


class Product(BaseModel):
    sku: Optional[str] = None
    name: str

    description: Optional[str] = None
    category: Optional[str] = None
    brand: Optional[str] = None

    price: Optional[Decimal] = None
    price_type: Optional[str] = None
    currency: Optional[str] = None
    uom: Optional[str] = None

    attributes: Dict[str, AttrValue] = Field(default_factory=dict)
    images: List[str] = Field(default_factory=list)

    source_pages: List[int]
    evidence: Evidence = Field(default_factory=Evidence)
    confidence: float = 0.0
    warnings: List[str] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    source_file: str
    page_count: int
    extracted_at: str
    model: str


class ExtractionReport(BaseModel):
    page_map: Dict[int, str]
    contract_summary: Dict[str, Any]
    stats: Dict[str, Any]


class ExtractionResult(BaseModel):
    document: DocumentInfo
    products: List[Product]
    extraction_report: ExtractionReport


class PageArtifact(BaseModel):
    page_number: int
    image_path: str
    text_raw: str = ""
    ocr_text: str = ""
    signals: Dict[str, Any] = Field(default_factory=dict)


class PageClassification(BaseModel):
    page_number: int
    page_type: str
    confidence: float
    notes: str = ""


class ExtractionContract(BaseModel):
    canonical_fields: List[str]
    field_aliases: Dict[str, str]
    price_preference: List[str]
    attribute_candidates: List[Dict[str, Any]]
    parsing_rules: List[str]


class DocState(BaseModel):
    # Inputs
    pdf_path: str
    source_file: str

    # Artifacts
    out_dir: str
    doc_id: str

    pages: List[PageArtifact] = Field(default_factory=list)
    page_map: Dict[int, PageClassification] = Field(default_factory=dict)

    contract: Optional[ExtractionContract] = None

    # Results
    products: List[Product] = Field(default_factory=list)
    invalid_products: List[Dict[str, Any]] = Field(default_factory=list)  # keep raw dicts for repair
    repaired_count: int = 0
    failed_pages: List[int] = Field(default_factory=list)

    # Controls
    repair_attempts: int = 0
    max_repair_attempts: int = 2

    # Debug/metrics
    stats: Dict[str, Any] = Field(default_factory=dict)


# ============================================================
# 2) PROMPTS
# ============================================================

PAGE_CLASSIFY_SYSTEM = """You are a precise document parsing assistant.
You will classify PDF pages by their role in a product document.
Return ONLY valid JSON, no markdown, no commentary.
"""

PAGE_CLASSIFY_USER = """Classify this PDF page.

Allowed page_type values:
- INSTRUCTIONS
- PRODUCT_LISTING
- PRODUCT_DETAIL
- CATEGORY_OVERVIEW
- TERMS
- INDEX
- UNKNOWN

JSON schema:
{{
  "page_number": number,
  "page_type": string,
  "confidence": number,
  "notes": string
}}

PAGE_NUMBER: {page_number}

TEXT_DIGEST:
{text_digest}

OCR_DIGEST:
{ocr_digest}

SIGNALS:
{signals_json}
"""

CONTRACT_SYSTEM = """You are an expert at interpreting product catalogs and vendor PDFs.
You will generate an extraction contract for the current document.
Return ONLY valid JSON, no markdown.
"""

CONTRACT_USER = """Build an extraction contract for this vendor PDF catalog.
Product attributes are not known in advance.

Return ONLY valid JSON.

JSON schema:
{{
  "canonical_fields": [string],
  "field_aliases": {{ "alias": "canonical_field" }},
  "price_preference": [string],
  "attribute_candidates": [
    {{ "label": string, "type": string, "notes": string }}
  ],
  "parsing_rules": [string]
}}

DOCUMENT SNIPPETS:
{snippets}

NOTES:
- If no explicit instructions exist, infer from product pages.
- Prefer stable canonical fields: sku/name/price/uom/category/brand/description.
- Keep field_aliases only for things you are confident about.
"""

EXTRACT_LISTING_SYSTEM = """You extract structured product data from a page.
Return ONLY valid JSON matching the schema.
Do not add commentary.
"""

EXTRACT_LISTING_USER = """Extract product rows from this page.

Return ONLY valid JSON matching this schema:
{{
  "page_number": number,
  "products": [
    {{
      "sku": string|null,
      "name": string,
      "description": string|null,
      "category": string|null,
      "brand": string|null,
      "price": number|null,
      "price_type": string|null,
      "currency": string|null,
      "uom": string|null,
      "attributes": {{ "string": (string|number|array[string]) }},
      "images": [string],
      "source_pages": [number],
      "evidence": {{ "raw_row_text": string|null, "raw_text_snippet": string|null }},
      "confidence": number,
      "warnings": [string]
    }}
  ]
}}

Rules:
- Use the extraction contract.
- Populate canonical fields when present.
- Put all other properties in "attributes".
- If multiple prices exist, choose according to contract.price_preference.
- Do NOT hallucinate missing facts.
- Always include source_pages=[{page_number}] for every product.

CONTRACT:
{contract_json}

PAGE_NUMBER: {page_number}

PAGE_TEXT_DIGEST:
{text_digest}

PAGE_OCR_DIGEST:
{ocr_digest}

OPTIONAL_TABLE_ROWS:
{table_rows}
"""

REPAIR_SYSTEM = """You repair invalid extracted products using only provided evidence.
Return ONLY valid JSON.
"""

REPAIR_USER = """Some extracted products failed validation or parsing.

Return ONLY valid JSON:
{{
  "repaired_products": [
    {{
      "sku": string|null,
      "name": string,
      "description": string|null,
      "category": string|null,
      "brand": string|null,
      "price": number|null,
      "price_type": string|null,
      "currency": string|null,
      "uom": string|null,
      "attributes": {{ "string": (string|number|array[string]) }},
      "images": [string],
      "source_pages": [number],
      "evidence": {{ "raw_row_text": string|null, "raw_text_snippet": string|null }},
      "confidence": number,
      "warnings": [string]
    }}
  ]
}}

Rules:
- Do not invent values.
- If uncertain, set fields null and add a warning.
- Ensure numeric fields are numeric if present.

CONTRACT:
{contract_json}

INVALID_PRODUCTS_JSON:
{invalid_products_json}
"""


# ============================================================
# 3) UTILITIES
# ============================================================

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_json_loads(s: str) -> Any:
    # Gemini sometimes returns leading/trailing junk. Try to recover.
    s = s.strip()
    # If it wraps in ```json blocks, strip them.
    s = re.sub(r"^```json\s*", "", s)
    s = re.sub(r"^```\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return json.loads(s)


def digest_text(text: str, max_chars: int = 1600) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[TRUNCATED]"


def compute_signals(text_raw: str, ocr_text: str) -> Dict[str, Any]:
    def count_currency(t: str) -> int:
        return t.count("$") + t.count("€") + t.count("£")

    def count_numbers(t: str) -> int:
        return len(re.findall(r"\d", t or ""))

    tlen = len(text_raw or "")
    olen = len(ocr_text or "")
    return {
        "text_char_count": tlen,
        "ocr_char_count": olen,
        "currency_symbols": count_currency((text_raw or "") + " " + (ocr_text or "")),
        "digit_count": count_numbers((text_raw or "") + " " + (ocr_text or "")),
        "has_sku_keyword": bool(re.search(r"\b(SKU|Item\s*#|Part\s*#|Model)\b", (text_raw or "") + " " + (ocr_text or ""), re.I)),
        "has_price_keyword": bool(re.search(r"\b(Price|MSRP|List|Net)\b", (text_raw or "") + " " + (ocr_text or ""), re.I)),
    }


def parse_decimal_or_none(x: Any) -> Optional[Decimal]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return Decimal(str(x))
    if isinstance(x, str):
        s = x.strip()
        # remove currency symbols and commas
        s = re.sub(r"[$,]", "", s)
        try:
            return Decimal(s)
        except Exception:
            return None
    return None


def normalize_product_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    # Ensure expected keys exist. Keep unknowns out.
    d = dict(d)
    if "attributes" not in d or d["attributes"] is None:
        d["attributes"] = {}
    if "images" not in d or d["images"] is None:
        d["images"] = []
    if "warnings" not in d or d["warnings"] is None:
        d["warnings"] = []
    if "evidence" not in d or d["evidence"] is None:
        d["evidence"] = {}
    if "confidence" not in d or d["confidence"] is None:
        d["confidence"] = 0.0

    # price normalization to Decimal later via Product model
    return d


# ============================================================
# 4) PDF INGESTION (render + text + OCR fallback)
# ============================================================

def render_pdf_pages(pdf_path: str, out_pages_dir: str, dpi: int = 170) -> List[str]:
    """
    Render each page to PNG. Returns list of image paths in page order.
    """
    ensure_dir(out_pages_dir)
    doc = fitz.open(pdf_path)
    paths = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        p = os.path.join(out_pages_dir, f"{i+1:03d}.png")
        pix.save(p)
        paths.append(p)
    doc.close()
    return paths


def extract_text_per_page(pdf_path: str) -> List[str]:
    texts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            texts.append(t)
    return texts


def ocr_image(image_path: str) -> str:
    img = Image.open(image_path)
    # You can tune config: e.g. --psm 6 for blocks
    return pytesseract.image_to_string(img)


# ============================================================
# 5) MODEL WRAPPER (Gemini)
# ============================================================

def build_llm(model_name: str = "gemini-3-pro-preview", temperature: float = 0.0):
    # Keep temperature low for extraction determinism
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        max_output_tokens=4096,
    )


def llm_json_call(llm, system: str, user: str) -> Any:
    msgs = [
        SystemMessage(content=system),
        HumanMessage(content=user),
    ]
    resp = llm.invoke(msgs)
    return safe_json_loads(resp.content)


# ============================================================
# 6) NODE IMPLEMENTATIONS
# ============================================================

def ingest_pdf_node(state: DocState) -> DocState:
    pages_dir = os.path.join(state.out_dir, state.doc_id, "pages")
    ensure_dir(pages_dir)

    # Render pages
    img_paths = render_pdf_pages(state.pdf_path, pages_dir)

    # Extract text
    page_texts = extract_text_per_page(state.pdf_path)

    pages: List[PageArtifact] = []
    for idx, img_path in enumerate(img_paths):
        page_no = idx + 1
        raw_text = page_texts[idx] if idx < len(page_texts) else ""

        # OCR only if text looks too small
        ocr_txt = ""
        if len((raw_text or "").strip()) < 30:
            ocr_txt = ocr_image(img_path)

        # Write artifacts for replay/debug
        txt_path = os.path.join(pages_dir, f"{page_no:03d}.txt")
        ocr_path = os.path.join(pages_dir, f"{page_no:03d}.ocr.txt")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(raw_text or "")
        with open(ocr_path, "w", encoding="utf-8") as f:
            f.write(ocr_txt or "")

        signals = compute_signals(raw_text, ocr_txt)

        pages.append(PageArtifact(
            page_number=page_no,
            image_path=img_path,
            text_raw=raw_text,
            ocr_text=ocr_txt,
            signals=signals
        ))

    state.pages = pages
    state.stats["page_count"] = len(pages)
    return state


def classify_pages_node(state: DocState) -> DocState:
    llm = build_llm()

    page_map: Dict[int, PageClassification] = {}

    for p in state.pages:
        text_digest = digest_text(p.text_raw)
        ocr_digest = digest_text(p.ocr_text)
        signals_json = json.dumps(p.signals, ensure_ascii=False)

        user = PAGE_CLASSIFY_USER.format(
            page_number=p.page_number,
            text_digest=text_digest,
            ocr_digest=ocr_digest,
            signals_json=signals_json
        )

        try:
            out = llm_json_call(llm, PAGE_CLASSIFY_SYSTEM, user)
            pc = PageClassification(**out)
        except Exception as e:
            pc = PageClassification(
                page_number=p.page_number,
                page_type="UNKNOWN",
                confidence=0.0,
                notes=f"classification_error: {e}"
            )

        page_map[p.page_number] = pc

    state.page_map = page_map
    return state


def build_contract_node(state: DocState) -> DocState:
    llm = build_llm()

    # Pick pages for contract discovery:
    # - up to 2 instruction pages
    # - 2 product pages (listing/detail)
    instruction_pages = [p for p in state.page_map.values() if p.page_type == "INSTRUCTIONS"]
    listing_pages = [p for p in state.page_map.values() if p.page_type == "PRODUCT_LISTING"]
    detail_pages  = [p for p in state.page_map.values() if p.page_type == "PRODUCT_DETAIL"]

    chosen = []
    chosen.extend(sorted(instruction_pages, key=lambda x: -x.confidence)[:2])
    chosen.extend(sorted(listing_pages, key=lambda x: -x.confidence)[:2])
    chosen.extend(sorted(detail_pages,  key=lambda x: -x.confidence)[:1])

    snippets = []
    for c in chosen:
        page = state.pages[c.page_number - 1]
        snippets.append({
            "page_number": c.page_number,
            "page_type": c.page_type,
            "text_digest": digest_text(page.text_raw, 1200),
            "ocr_digest": digest_text(page.ocr_text, 1200),
        })

    user = CONTRACT_USER.format(snippets=json.dumps(snippets, ensure_ascii=False))

    try:
        out = llm_json_call(llm, CONTRACT_SYSTEM, user)
        contract = ExtractionContract(**out)
    except Exception as e:
        # fallback contract: still usable
        contract = ExtractionContract(
            canonical_fields=["sku", "name", "description", "category", "brand", "price", "uom", "currency"],
            field_aliases={},
            price_preference=["Customer Price", "Net Price", "Price", "List Price", "MSRP"],
            attribute_candidates=[],
            parsing_rules=[f"contract_generation_failed: {e}"]
        )

    state.contract = contract
    return state


def _dummy_table_rows(page: PageArtifact, max_lines: int = 80) -> str:
    """
    Placeholder: You can swap this out with Camelot/Tabula extraction.
    For now, we just pass OCR/text lines.
    """
    text = (page.text_raw or "").strip()
    if len(text) < 50:
        text = (page.ocr_text or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[:max_lines])


def extract_products_node(state: DocState) -> DocState:
    llm = build_llm()

    if not state.contract:
        raise RuntimeError("contract missing")

    contract_json = state.contract.model_dump_json()

    extracted: List[Product] = []
    invalid_raw: List[Dict[str, Any]] = []

    # Choose extraction pages
    product_pages = [
        pc for pc in state.page_map.values()
        if pc.page_type in ("PRODUCT_LISTING", "PRODUCT_DETAIL")
    ]

    for pc in sorted(product_pages, key=lambda x: x.page_number):
        page = state.pages[pc.page_number - 1]

        text_digest = digest_text(page.text_raw)
        ocr_digest = digest_text(page.ocr_text)

        table_rows = _dummy_table_rows(page)

        user = EXTRACT_LISTING_USER.format(
            contract_json=contract_json,
            page_number=page.page_number,
            text_digest=text_digest,
            ocr_digest=ocr_digest,
            table_rows=table_rows
        )

        try:
            out = llm_json_call(llm, EXTRACT_LISTING_SYSTEM, user)
            # out = {"page_number": N, "products": [...]}
            for prod_dict in out.get("products", []):
                prod_dict = normalize_product_dict(prod_dict)

                # Normalize numeric price
                if "price" in prod_dict:
                    prod_dict["price"] = parse_decimal_or_none(prod_dict["price"])

                # Build Product
                try:
                    pmodel = Product(**prod_dict)
                    extracted.append(pmodel)
                except ValidationError:
                    invalid_raw.append(prod_dict)

        except Exception as e:
            state.failed_pages.append(page.page_number)

    state.products = extracted
    state.invalid_products = invalid_raw
    return state


def normalize_merge_node(state: DocState) -> DocState:
    """
    Merge duplicates by SKU if present; otherwise keep all.
    Apply alias normalization if desired.
    """
    if not state.contract:
        return state

    alias_map = state.contract.field_aliases or {}

    # (Optional) normalize attribute keys (alias → canonical) within attributes
    normalized: List[Product] = []
    for p in state.products:
        attrs = dict(p.attributes or {})
        new_attrs = {}
        for k, v in attrs.items():
            kk = alias_map.get(k, k)
            new_attrs[kk] = v
        p.attributes = new_attrs
        normalized.append(p)

    # Deduplicate by SKU when possible
    by_sku: Dict[str, Product] = {}
    no_sku: List[Product] = []

    for p in normalized:
        if p.sku and p.sku.strip():
            sku = p.sku.strip()
            if sku not in by_sku:
                by_sku[sku] = p
            else:
                # merge strategy: prefer higher confidence, merge attributes
                existing = by_sku[sku]
                if p.confidence > existing.confidence:
                    winner, loser = p, existing
                else:
                    winner, loser = existing, p

                merged_attrs = dict(loser.attributes)
                merged_attrs.update(winner.attributes)

                winner.attributes = merged_attrs
                winner.source_pages = sorted(set(existing.source_pages + p.source_pages))
                by_sku[sku] = winner
        else:
            no_sku.append(p)

    state.products = list(by_sku.values()) + no_sku
    return state


def validate_products_node(state: DocState) -> DocState:
    """
    Validate products and collect invalids for repair.
    """
    invalid: List[Dict[str, Any]] = []

    for p in state.products:
        # Hard rules
        if not p.name or not p.name.strip():
            invalid.append(p.model_dump())
            continue
        if not p.source_pages:
            invalid.append(p.model_dump())
            continue
        if p.confidence < 0.0 or p.confidence > 1.0:
            invalid.append(p.model_dump())
            continue

        # Soft rules -> warnings
        if p.price is not None and p.price < 0:
            p.warnings.append("negative_price")

    # Also carry forward invalid_raw collected earlier
    invalid.extend(state.invalid_products)

    # Reset invalid_products to the raw dicts needing repair
    state.invalid_products = invalid
    return state


def repair_invalid_node(state: DocState) -> DocState:
    """
    Ask model to repair only invalid products.
    """
    if not state.contract:
        return state

    if not state.invalid_products:
        return state

    llm = build_llm()

    contract_json = state.contract.model_dump_json()
    invalid_json = json.dumps(state.invalid_products[:40], ensure_ascii=False)  # cap for safety

    user = REPAIR_USER.format(
        contract_json=contract_json,
        invalid_products_json=invalid_json
    )

    try:
        out = llm_json_call(llm, REPAIR_SYSTEM, user)
        repaired = out.get("repaired_products", [])

        repaired_models: List[Product] = []
        for prod_dict in repaired:
            prod_dict = normalize_product_dict(prod_dict)
            if "price" in prod_dict:
                prod_dict["price"] = parse_decimal_or_none(prod_dict["price"])
            try:
                repaired_models.append(Product(**prod_dict))
            except ValidationError:
                # still invalid, drop it (or keep for later analysis)
                pass

        # Replace invalids by appending repaired; we won't delete originals here
        # A stricter approach: match by evidence/raw_row_text or sku to replace.
        state.products.extend(repaired_models)

        state.repaired_count += len(repaired_models)

    except Exception:
        # If repair fails, we just stop repairing
        pass

    state.repair_attempts += 1
    # After repair attempt, clear invalid_products to avoid infinite loop,
    # validate step will repopulate if needed.
    state.invalid_products = []
    return state


def finalize_output_node(state: DocState) -> ExtractionResult:
    # Basic stats
    page_map_simple = {k: v.page_type for k, v in state.page_map.items()}

    contract_summary = {}
    if state.contract:
        contract_summary = {
            "canonical_fields": state.contract.canonical_fields,
            "attribute_count": len(state.contract.attribute_candidates),
            "rules_count": len(state.contract.parsing_rules),
        }

    stats = {
        "products_total": len(state.products),
        "repaired": state.repaired_count,
        "failed_pages": len(state.failed_pages),
    }

    result = ExtractionResult(
        document=DocumentInfo(
            source_file=state.source_file,
            page_count=len(state.pages),
            extracted_at=now_iso(),
            model="gemini-3-pro-preview"
        ),
        products=state.products,
        extraction_report=ExtractionReport(
            page_map=page_map_simple,
            contract_summary=contract_summary,
            stats=stats
        )
    )

    # Save to disk
    out_doc_dir = os.path.join(state.out_dir, state.doc_id)
    ensure_dir(out_doc_dir)
    out_path = os.path.join(out_doc_dir, "result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(result.model_dump_json(indent=2, exclude_none=True))

    return result


# ============================================================
# 7) LANGGRAPH WIRING
# ============================================================

def should_repair(state: DocState) -> str:
    if state.repair_attempts >= state.max_repair_attempts:
        return "done"
    if state.invalid_products and len(state.invalid_products) > 0:
        return "repair"
    return "done"


def build_graph():
    graph = StateGraph(DocState)

    graph.add_node("ingest_pdf", ingest_pdf_node)
    graph.add_node("classify_pages", classify_pages_node)
    graph.add_node("build_contract", build_contract_node)
    graph.add_node("extract_products", extract_products_node)
    graph.add_node("normalize_merge", normalize_merge_node)
    graph.add_node("validate_products", validate_products_node)
    graph.add_node("repair_invalid", repair_invalid_node)

    # Final output node returns ExtractionResult (not DocState)
    graph.add_node("finalize_output", finalize_output_node)

    graph.set_entry_point("ingest_pdf")

    graph.add_edge("ingest_pdf", "classify_pages")
    graph.add_edge("classify_pages", "build_contract")
    graph.add_edge("build_contract", "extract_products")
    graph.add_edge("extract_products", "normalize_merge")
    graph.add_edge("normalize_merge", "validate_products")

    graph.add_conditional_edges(
        "validate_products",
        should_repair,
        {
            "repair": "repair_invalid",
            "done": "finalize_output"
        }
    )

    graph.add_edge("repair_invalid", "validate_products")
    graph.add_edge("finalize_output", END)

    return graph.compile()


# ============================================================
# 8) RUNNER
# ============================================================

def run(pdf_path: str, out_dir: str = "./outputs") -> Dict[str, Any]:
    doc_id = str(uuid.uuid4())[:8]
    state = DocState(
        pdf_path=pdf_path,
        source_file=os.path.basename(pdf_path),
        out_dir=out_dir,
        doc_id=doc_id,
    )

    app = build_graph()
    result = app.invoke(state)

    # `result` is ExtractionResult from finalize_output_node
    return json.loads(result.model_dump_json(exclude_none=True))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path", help="Path to PDF file")
    parser.add_argument("--out", default="./outputs")
    args = parser.parse_args()

    out = run(args.pdf_path, out_dir=args.out)
    print(json.dumps(out, indent=2))
