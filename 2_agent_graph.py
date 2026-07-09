import os
from typing import Literal
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.tools import create_retriever_tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# --- 1. SETUP TOOL & DATABASE ---
# Utilisation du modèle multilingue
embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# k=10 pour lire 10 morceaux de documents en un seul appel
retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
# Description stricte en français pour forcer des recherches en français
retriever_tool = create_retriever_tool(
    retriever,
    name="search_solar_docs",
    description="Recherche dans les manuels techniques solaires. IMPORTANT : Les documents sont en français. Tu DOIS générer tes mots-clés de recherche en français (ex: 'compteurs Eastron Solis broches RS485')."
)
tools = [retriever_tool]
tool_node = ToolNode(tools)

# --- 2. SETUP GROQ LLM ---
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)
llm_with_tools = llm.bind_tools(tools)


# --- 3. DEFINE GRAPH NODES & ROUTING ---
def call_model(state: MessagesState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    last_message = state['messages'][-1]
    if last_message.tool_calls:
        return "tools"
    return "__end__"


# --- 4. BUILD THE GRAPH ---
workflow = StateGraph(MessagesState)

workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "__end__": END})
workflow.add_edge("tools", "agent")

app = workflow.compile()

# --- 5. INTERACTIVE TERMINAL ---
if __name__ == "__main__":
    print("Groq LangGraph Agent is ready! (Type 'quit' to exit)")

    # Prompt système en français
    system_prompt = SystemMessage(
        content="Tu es un assistant technique expert. Utilise l'outil search_solar_docs pour répondre aux questions. Si tu ne trouves pas la réponse exacte après 1 ou 2 recherches, arrête-toi et dis à l'utilisateur que l'information n'est pas dans les manuels. Réponds toujours en français."
    )

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['quit', 'exit']:
            break

        inputs = {"messages": [system_prompt, HumanMessage(content=user_input)]}

        # Limite de sécurité
        config = {"recursion_limit": 10}

        try:
            for event in app.stream(inputs, config=config, stream_mode="values"):
                event["messages"][-1].pretty_print()
        except Exception as e:
            print(f"\n[System Safeguard Triggered]: L'agent a été arrêté pour prévenir une boucle infinie. ({e})")