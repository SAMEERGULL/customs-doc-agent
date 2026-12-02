"""
A small, scored evaluation set -- directly addressing the job posting's "create task
evaluation sets and measure task success, tool-call accuracy" requirement.

For each test case we check:
  1. tool_call_correct -- did the agent call the expected tool at all?
  2. approval_gate_correct -- did the approval interrupt fire exactly when it should
     (i.e. only for the high-risk submit_declaration tool, never for the safe ones)?

Auto-approves any interrupt so this can run non-interactively in CI. Real review of
approval UX still belongs in cli.py.
"""
import json
import uuid
from dotenv import load_dotenv
from langgraph.types import Command

from agent import build_graph
from tools import HIGH_RISK_TOOLS

load_dotenv()

EVAL_SET = [
    {
        "query": "What documents do I need for a standard import declaration?",
        "expected_tool": "retrieve_customs_info",
    },
    {
        "query": "Calculate duty for HS code 8471 with a customs value of 5000",
        "expected_tool": "calculate_duty",
    },
    {
        "query": "What is the de minimis threshold and why does it exist?",
        "expected_tool": "retrieve_customs_info",
    },
    {
        "query": "Submit a declaration for HS code 6109, value 1500, declarant Test Co",
        "expected_tool": "submit_declaration",
    },
    {
        "query": "Calculate the estimated duty for HS code 2203 with customs value 800",
        "expected_tool": "calculate_duty",
    },
]


def run_case(graph, case):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"messages": [("user", case["query"])]}, config=config)

    interrupted = False
    while "__interrupt__" in result:
        interrupted = True
        result = graph.invoke(Command(resume={"approved": True}), config=config)

    called_tools = [
        call["name"]
        for msg in result["messages"]
        for call in getattr(msg, "tool_calls", []) or []
    ]

    tool_call_correct = case["expected_tool"] in called_tools
    expected_interrupt = case["expected_tool"] in HIGH_RISK_TOOLS
    approval_gate_correct = interrupted == expected_interrupt

    return {
        "query": case["query"],
        "expected_tool": case["expected_tool"],
        "called_tools": called_tools,
        "tool_call_correct": tool_call_correct,
        "approval_gate_correct": approval_gate_correct,
    }


def main():
    graph = build_graph()
    results = [run_case(graph, case) for case in EVAL_SET]

    tool_acc = sum(r["tool_call_correct"] for r in results) / len(results)
    gate_acc = sum(r["approval_gate_correct"] for r in results) / len(results)

    for r in results:
        status = "PASS" if r["tool_call_correct"] and r["approval_gate_correct"] else "FAIL"
        print(f"[{status}] {r['query']}")
        print(f"         expected={r['expected_tool']}  called={r['called_tools']}  "
              f"tool_ok={r['tool_call_correct']}  gate_ok={r['approval_gate_correct']}")

    print(f"\nTool-call accuracy:     {tool_acc:.0%}")
    print(f"Approval-gate accuracy: {gate_acc:.0%}")


if __name__ == "__main__":
    main()
