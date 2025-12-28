"""
LangGraph Agent with RAG capabilities.
"""
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from src.config import OPENROUTER_BASE_URL, OPENROUTER_API_KEY, LLM_MODEL
from agent.tools import RAG_TOOLS


class AgentState(TypedDict):
    """State of the RAG agent."""
    messages: Annotated[Sequence[BaseMessage], lambda x, y: list(x) + list(y)]


def create_llm():
    """Create LLM client configured for OpenRouter."""
    return ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "http://localhost",
            "X-Title": "Qdrant RAG Agent"
        }
    )


def should_continue(state: AgentState) -> str:
    """Determine if agent should continue or end."""
    messages = state["messages"]
    last_message = messages[-1]
    
    # If there are tool calls, continue to tool node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    
    # Otherwise, end
    return END


def call_model(state: AgentState) -> dict:
    """Call the LLM with current messages."""
    llm = create_llm()
    llm_with_tools = llm.bind_tools(RAG_TOOLS)
    
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}


def create_rag_agent():
    """
    Create a LangGraph RAG agent.
    
    Returns:
        Compiled LangGraph graph ready for invocation
    """
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(RAG_TOOLS))
    
    # Set entry point
    workflow.set_entry_point("agent")
    
    # Add edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )
    workflow.add_edge("tools", "agent")
    
    # Compile and return
    return workflow.compile()


class RAGAgent:
    """
    High-level RAG Agent interface.
    
    Example:
        agent = RAGAgent()
        response = agent.chat("What do you know about machine learning?")
        print(response)
    """
    
    def __init__(self):
        self.graph = create_rag_agent()
        self.conversation_history: list[BaseMessage] = []
    
    def chat(self, message: str) -> str:
        """
        Send a message to the agent and get a response.
        
        Args:
            message: User message
            
        Returns:
            Agent's response as string
        """
        # Add user message to history
        self.conversation_history.append(HumanMessage(content=message))
        
        # Invoke graph
        result = self.graph.invoke({
            "messages": self.conversation_history
        })
        
        # Get last AI message
        ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
        if ai_messages:
            last_response = ai_messages[-1]
            self.conversation_history.append(last_response)
            return last_response.content
        
        return "No response generated."
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
