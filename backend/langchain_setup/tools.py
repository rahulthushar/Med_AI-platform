from langchain_classic.tools import Tool

# import your existing functions
from agents.chat_agent import chat_agent
from agents.summary_agent import summary_agent
from rag_system import retrieve_context as retrieve


# 🔹 Chat Tool
def chat_tool_func(query):
    response = chat_agent(query)
    if isinstance(response, str) and response.strip():
        return response
    return "Medical chat tool could not generate a response for this query."


chat_tool = Tool(
    name="Medical Chat",
    func=chat_tool_func,
    description="Use for answering patient medical questions"
)


# 🔹 RAG Tool
def rag_tool_func(query):
    context = retrieve(query)
    if isinstance(context, str) and context.strip():
        return context
    return "No relevant medical context was found in the knowledge base for this query."


rag_tool = Tool(
    name="Medical Knowledge Retriever",
    func=rag_tool_func,
    description="Use to fetch medical information about symptoms or medicines"
)


# 🔹 Summary Tool
def summary_tool_func(text):
    result = str(summary_agent(text))
    if result.strip():
        return result
    return "Summary tool returned no content."


summary_tool = Tool(
    name="Summary Generator",
    func=summary_tool_func,
    description="Use to summarize doctor-patient conversations"
)


# 🔥 All tools list
tools = [chat_tool, rag_tool, summary_tool]
