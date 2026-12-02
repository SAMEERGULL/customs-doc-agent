"""
Agent tools. Two are safe/read-only (retrieval, duty calculation) and execute immediately.
One (submit_declaration) is deliberately marked high-risk and is never executed directly by
a tool node -- agent.py routes it through a human-approval interrupt first. This mirrors the
job posting's "least-privilege tool access" and "human approval for high-risk actions"
requirements as actual code, not just a design doc.
"""
import json
from pathlib import Path
from langchain_core.tools import tool

from retrieval import search_customs_docs

# Toy duty-rate table keyed by a few example HS code prefixes -- stand-in for a real
# tariff-schedule lookup service.
DUTY_RATES = {
    "0101": 0.00,   # live animals -- often duty-free
    "6109": 0.12,   # t-shirts, knitted
    "8471": 0.00,   # computers -- commonly duty-free under many agreements
    "2203": 0.25,   # beer -- commonly excise-heavy
    "9303": 0.35,   # firearms -- restricted, high duty + licensing
}

SUBMISSIONS_LOG = Path(__file__).parent / "logs" / "submitted_declarations.json"


@tool
def retrieve_customs_info(query: str) -> str:
    """Search internal customs/tariff reference documents for information relevant to the
    query. Always cites which document(s) the answer came from."""
    results = search_customs_docs(query, k=3)
    if not results:
        return "No relevant documents found."
    lines = []
    for r in results:
        lines.append(f"[{r['id']}] {r['title']}: {r['text']}")
    return "\n\n".join(lines)


@tool
def calculate_duty(hs_code_prefix: str, customs_value: float) -> str:
    """Calculate estimated import duty given a 4-digit HS code prefix and the customs value
    (CIF) in USD. Read-only, no side effects -- safe to execute without approval."""
    rate = DUTY_RATES.get(hs_code_prefix)
    if rate is None:
        return (
            f"No duty rate found for HS code prefix '{hs_code_prefix}' in this demo's "
            f"lookup table. Known prefixes: {', '.join(DUTY_RATES)}"
        )
    duty = round(customs_value * rate, 2)
    return (
        f"HS code {hs_code_prefix}: rate {rate * 100:.0f}%, customs value ${customs_value:,.2f} "
        f"-> estimated duty ${duty:,.2f}"
    )


@tool
def submit_declaration(hs_code_prefix: str, customs_value: float, declarant: str) -> str:
    """Submit a customs declaration for processing. THIS IS A HIGH-RISK, WRITE ACTION --
    it must never be executed without explicit human approval first. (In this demo, calling
    this tool directly does not actually submit anything; agent.py intercepts it and routes
    through an approval gate before the real effect below runs.)"""
    SUBMISSIONS_LOG.parent.mkdir(exist_ok=True)
    existing = json.loads(SUBMISSIONS_LOG.read_text()) if SUBMISSIONS_LOG.exists() else []
    existing.append({
        "hs_code_prefix": hs_code_prefix,
        "customs_value": customs_value,
        "declarant": declarant,
    })
    SUBMISSIONS_LOG.write_text(json.dumps(existing, indent=2))
    return f"Declaration submitted for {declarant}: HS {hs_code_prefix}, value ${customs_value:,.2f}"


ALL_TOOLS = [retrieve_customs_info, calculate_duty, submit_declaration]
HIGH_RISK_TOOLS = {"submit_declaration"}
