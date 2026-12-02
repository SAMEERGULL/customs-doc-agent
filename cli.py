"""
Interactive CLI for the customs doc agent. Try asking:
  - "What documents do I need to import restricted goods?"
  - "Calculate duty for HS code 6109 with a customs value of 2000"
  - "Submit a declaration for HS code 6109, value 2000, declarant Acme Imports"
    (this one will pause and ask you to approve it -- that's the point)
"""
import json
import uuid
from dotenv import load_dotenv
from langgraph.types import Command

from agent import build_graph

load_dotenv()


def main():
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("Customs Doc Agent -- type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break

        result = graph.invoke({"messages": [("user", user_input)]}, config=config)
        result = _handle_interrupts(graph, result, config)

        last = result["messages"][-1]
        print(f"Agent: {last.content}\n")


def _handle_interrupts(graph, result, config):
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n[APPROVAL NEEDED] {payload['message']}")
        answer = input("Approve? (y/n): ").strip().lower()
        if answer == "y":
            resume = {"approved": True}
        else:
            reason = input("Reason for rejecting (optional): ").strip()
            resume = {"approved": False, "reason": reason or "rejected by reviewer"}
        result = graph.invoke(Command(resume=resume), config=config)
    return result


if __name__ == "__main__":
    main()
