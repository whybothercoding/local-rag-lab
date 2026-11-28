"""The pipeline: a straight line with one pause, for review. docs/architecture.mmd is generated from this module.

Stages live in entry, context, retrieval, generation and review.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from rag_lab.pipeline.context import contextualize_node
from rag_lab.pipeline.entry import chitchat_node, guardrail_input_node, router_node
from rag_lab.pipeline.generation import generate_node
from rag_lab.pipeline.retrieval import hybrid_retrieval_node
from rag_lab.pipeline.review import human_in_the_loop_node
from rag_lab.pipeline.state import GraphState, StateInput


def route_safety(state: StateInput) -> str:
    return "pass" if state.get("is_safe", True) else "fail"


def route_intent(state: StateInput) -> str:
    return state.get("intent", "rag")


builder = StateGraph(GraphState)
builder.add_node("guardrail", guardrail_input_node)
builder.add_node("contextualize", contextualize_node)
builder.add_node("router", router_node)
builder.add_node("chitchat", chitchat_node)
builder.add_node("retrieve", hybrid_retrieval_node)
builder.add_node("generate", generate_node)
builder.add_node("human_approval", human_in_the_loop_node)

builder.add_edge(START, "guardrail")
builder.add_conditional_edges("guardrail", route_safety, {"pass": "contextualize", "fail": END})
builder.add_edge("contextualize", "router")
builder.add_conditional_edges("router", route_intent, {"chitchat": "chitchat", "rag": "retrieve"})
builder.add_edge("chitchat", END)
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", "human_approval")
builder.add_edge("human_approval", END)

workflow = builder
