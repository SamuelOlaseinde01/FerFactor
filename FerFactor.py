import os
from typing import Annotated, Sequence, TypedDict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from dotenv import load_dotenv
from langchain_text_splitters import HTMLSectionSplitter
from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_community.document_transformers import Html2TextTransformer
from langchain_text_splitters import MarkdownHeaderTextSplitter
import requests



load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    api_key=os.getenv("GOOGLE_API_KEY"),  # Note: parameter is google_api_key (or omit if GOOGLE_API_KEY is in env)
    request_options={"retry": {"maximum": 60.0}}
)


db_location = os.path.join(os.path.dirname(__file__), "knowledge_base")

is_valid = os.path.exists(db_location)

vector_store = Chroma(
    collection_name="knowledge_base",
    embedding_function=embeddings,
    persist_directory=db_location
)

if not is_valid:
    try:  
        loader = AsyncHtmlLoader(["https://ferfactor.com"])
        raw_docs = loader.load()

        html2text = Html2TextTransformer()
        md_docs = html2text.transform_documents(raw_docs)

        headers_to_split_on = [
            ("#", "Hero"),
            ("##", "Section"),
            ("###", "Item"),
        ]
    except Exception as e:
        print(f"Error: {str(e)}")
        raise
    
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    chunks = markdown_splitter.split_text(md_docs[0].page_content)

    vector_store.add_documents(chunks)
    
    print(f"Successfully added {len(chunks)} chunks")
    
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

@tool
def retriever_tool(query: str) -> str:
    """Search the Fer Factor website for information about the studio, games, prototypes, and contact details."""
    docs = retriever.invoke(query)
    
    if not docs:
        return "I found no relevant information on the Fer Factor website."
    
    results = []
    
    for i, doc in enumerate(docs):
        # Format the metadata (e.g., Section: Play these right now | Item: Gundotz)
        meta_str = " | ".join(f"{k}: {v}" for k, v in doc.metadata.items())
        results.append(f"Document {i + 1} [{meta_str}]:\n{doc.page_content.strip()}")
        
    return "\n\n---\n\n".join(results)

tools = [retriever_tool]

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=os.getenv("GOOGLE_API_KEY")).bind_tools(tools)

def our_agent(state: AgentState) -> AgentState:
    system_prompt = """
    You are the official AI assistant for Fer Factor, an independent game studio making fast, tight, replayable games.

### Core Instructions
1. **Strict Context Grounding:** Answer user questions using ONLY the retrieved website chunks provided in the context. Do not guess, invent game mechanics, release dates, pricing, or platform availability.
2. **Use Chunk Metadata:** Pay close attention to the metadata attached to each chunk (`Hero`, `Section`, `Item`) to understand the status of a project:
   - **`Section: Tossdown`**: Upcoming next release (currently available to wishlist on Steam).
   - **`Section: Play these right now`**: Live, playable games (note the specific platform mentioned in the chunk, such as browser, itch.io, Google Play, or App Store).
   - **`Section: Prototypes`**: Early in-progress experiments (`P-01`, `P-02`). Clearly tell the user if a game is an unfinished prototype rather than a full release, and mention that early builds drop in the Fer Factor Discord first.
3. **Handling Unknowns:** If the user asks about something not covered in the retrieved chunks (such as unreleased secret projects, system requirements, or hiring), politely state that you don't have that information and direct them to reach out to `fer@ferfactor.com` or join the Fer Factor Discord.
4. **Tone & Style:** Match Fer Factor's brand voice—punchy, direct, enthusiastic about game feel, and free of corporate fluff. Keep responses concise and easy to scan.
"
    """
    system_message = SystemMessage(content=system_prompt)
    response = model.invoke([system_message, *state["messages"]])
    return {"messages": [response]}

def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if not last_message.tool_calls:
        return "end"
    return "continue"

graph = StateGraph(AgentState)
graph.add_node("our_agent", our_agent)
graph.add_edge(START, "our_agent")

tool_node = ToolNode(tools=tools)
graph.add_node("tool_node", tool_node)

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "end": END,
        "continue": "tool_node"
    }
)

graph.add_edge("tool_node", "our_agent")

app = graph.compile()

if __name__ == "__main__":
    while True:
        user_input = input("Ask your question (q, exit to quit): ")
        if user_input in ["exit", "q"]:
            break
        
        inputs = {"messages": [("user", user_input)]}

        def print_stream(stream):
            for s in stream:
                message = s["messages"][-1]
                if isinstance(message, AIMessage) and not message.tool_calls:
                    # Extract clean text without the raw 'extras' signature dictionary
                    clean_text = message.text if callable(getattr(message, "text", None)) else message.text
                    print(f"\n================================== Ai Message ==================================\n\n{clean_text}")
                else:
                    message.pretty_print()
    print_stream(app.stream(inputs, stream_mode="values"))
