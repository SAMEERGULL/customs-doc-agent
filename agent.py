"""
The agent graph: an LLM node that can call tools, and a tool-execution node that
intercepts any HIGH_RISK tool call and pauses the whole graph (via LangGraph's
interrupt()) until a human approves or rejects it. This is the actual mechanism behind
the "human approval for high-risk actions" and "least-privilege tool access"
requirements -- not just a comment in a README.

Usage: see cli.py for an interactive demo, or eval.py for the scored test set.
"""
import os
from langchain_core.messages import ToolMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver

from tools import ALL_TOOLS, HIGH_RISK_TOOLS

TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

SYSTEM_PROMPT = SystemMessage(content=(
    "You are a customs declaration assistant. Use retrieve_customs_info to answer "
    "questions about customs rules, always citing the [doc_id] your answer is based on. "
    "Use calculate_duty for any duty/tariff calculation. Only call submit_declaration "
    "when the user has explicitly confirmed they want to submit -- never submit "
    "speculatively or to 'demonstrate' the action."
))


def _get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "GROQ_API_KEY not set. Get a free key at https://console.groq.com/keys "
            "and put it in .env (see .env.example)."
        )
    # Groq deprecated llama-3.3-70b-versatile for free/developer-tier accounts on
    # 2026-08-16; openai/gpt-oss-120b is their recommended replacement. If this one
    # 404s in the future, check https://console.groq.com/docs/deprecations.
    return ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def call_model(state: MessagesState):
    llm = _get_llm().bind_tools(ALL_TOOLS)
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def execute_tools(state: MessagesState):
    last_message = state["messages"][-1]
    results = []
    for call in last_message.tool_calls:
        tool_fn = TOOLS_BY_NAME[call["name"]]
        if call["name"] in HIGH_RISK_TOOLS:
            decision = interrupt({
                "type": "approval_required",
                "tool": call["name"],
                "args": call["args"],
                "message": f"Agent wants to call HIGH-RISK tool '{call['name']}' with "
                           f"args {call['args']}. Approve?",
            })
            if decision.get("approved"):
                result = tool_fn.invoke(call["args"])
            else:
                reason = decision.get("reason", "no reason given")
                result = f"Action REJECTED by human reviewer. Reason: {reason}"
        else:
            result = tool_fn.invoke(call["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": results}


def _route(state: MessagesState):
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "execute_tools"
    return END


def build_graph():
    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("execute_tools", execute_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", _route, {"execute_tools": "execute_tools", END: END})
    g.add_edge("execute_tools", "agent")
    return g.compile(checkpointer=MemorySaver())
