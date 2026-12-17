from fastapi import FastAPI
from fastapi.responses import FileResponse
from pathlib import Path
from uuid import uuid4
from fastapi import HTTPException
import os
from dotenv import load_dotenv
load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Set GROQ_API_KEY in .env")

from langchain.chat_models import init_chat_model

# Any supported "provider:model" string works, for example "openai:gpt-4o-mini".
# Use a current model name from your provider's documentation.
MODEL_NAME = "groq:openai/gpt-oss-20b"

def get_model():
    return init_chat_model(MODEL_NAME)



from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Respond in a {tone} tone. Do not invent company policies."),
    ("human", "{question}"),
])

chain = prompt | get_model() | StrOutputParser()



from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

class Ticket(BaseModel):
    category: Literal["delivery", "refund", "billing", "other"]
    priority: Literal["low", "medium", "high"]
    department: str = Field(description="Team that should handle the ticket")

classify_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a support-ticket classifier. Never answer the customer's question. "
     "Always call the Ticket tool to classify the message, even if it is a simple "
     "product question (use category 'other' for those)."),
    ("human", "{text}"),
])

# The dict + RunnablePassthrough lets you still call classifier.invoke("some text")
classifier = (
    {"text": RunnablePassthrough()}
    | classify_prompt
    | get_model().with_structured_output(Ticket)
)



from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

POLICIES = [
    Document(page_content=(
        "Refund policy. Customers may request a refund within 30 days of delivery. "
        "If an order has not arrived 10 days after the order date, the customer may "
        "choose a full refund or a free replacement. Approved refunds are paid to the "
        "original payment method within 5 to 7 business days."),
        metadata={"source": "refund_policy"}),
    Document(page_content=(
        "Delivery policy. Standard delivery takes 3 to 7 business days. Customers receive "
        "a tracking number by email when an order ships. Delivery address changes are "
        "possible only before the order ships."),
        metadata={"source": "delivery_policy"}),
    Document(page_content=(
        "Billing policy. Duplicate charges and payment disputes are handled by the billing "
        "team and must be reviewed by a human agent before any money is returned."),
        metadata={"source": "billing_policy"}),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(POLICIES)

# The first run downloads a small embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = InMemoryVectorStore.from_documents(chunks, embeddings)
retriever = store.as_retriever(search_kwargs={"k": 2})

def format_docs(docs):
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in docs)



from langchain_core.runnables import RunnablePassthrough

rag_prompt = ChatPromptTemplate.from_template(
    "Answer using only the context below. If the answer is not in the context, "
    "say you do not know.\n\nContext:\n{context}\n\nQuestion: {question}"
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | get_model()
    | StrOutputParser()
)



from langchain.tools import tool
from langchain.agents import create_agent

ORDERS = {  # simulated order database
    "A1001": {"status": "shipped", "days_since_order": 12},
    "A1002": {"status": "delivered", "days_since_order": 3},
}

@tool
def get_order_status(order_id: str) -> str:
    """Look up the status of an order by its order ID."""
    order = ORDERS.get(order_id)
    return str(order) if order else "Order not found."

@tool
def search_policy(query: str) -> str:
    """Search the company policy documents for rules on refunds, delivery and billing."""
    return format_docs(retriever.invoke(query))

agent = create_agent(
    model=get_model(),
    tools=[get_order_status, search_policy],
    system_prompt=(
        "You are a customer support assistant. Use tools to check order data and "
        "policy before answering. Never invent policy. If unsure, say so."
    ),
)



from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class SupportState(TypedDict, total=False):
    question: str
    category: str
    context: str
    response: str

def classify(state: SupportState):
    return {"category": classifier.invoke(state["question"]).category}

def lookup_order(state: SupportState):
    return {"context": "Order A1001: shipped, 12 days since order date."}  # simulated

def retrieve_policy(state: SupportState):
    return {"context": format_docs(retriever.invoke(state["question"]))}

def escalate(state: SupportState):
    return {"response": "This looks like a billing issue. A specialist will review it."}

def ask_clarification(state: SupportState):
    return {"response": "Could you share a few more details so I can help?"}

answer_prompt = ChatPromptTemplate.from_template(
    "You are a support assistant. Use only this context.\n\n"
    "Context:\n{context}\n\nCustomer: {question}"
)
answer_chain = answer_prompt | get_model() | StrOutputParser()

def generate(state: SupportState):
    return {"response": answer_chain.invoke(
        {"context": state["context"], "question": state["question"]})}

def route(state: SupportState) -> str:
    return state["category"]

builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("lookup_order", lookup_order)
builder.add_node("retrieve_policy", retrieve_policy)
builder.add_node("escalate", escalate)
builder.add_node("ask_clarification", ask_clarification)
builder.add_node("generate", generate)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, {
    "delivery": "lookup_order",
    "refund": "retrieve_policy",
    "billing": "escalate",
    "other": "ask_clarification",
})
builder.add_edge("lookup_order", "generate")
builder.add_edge("retrieve_policy", "generate")
builder.add_edge("generate", END)
builder.add_edge("escalate", END)
builder.add_edge("ask_clarification", END)

graph = builder.compile()



from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

def human_review(state: SupportState):
    decision = interrupt({
        "question": state["question"],
        "ask": "Approve escalation to billing? (yes/no)",
    })
    if decision == "yes":
        return {"response": "Escalated to a billing specialist."}
    return {"response": "Request closed by reviewer."}

hitl_builder = StateGraph(SupportState)
for name, fn in [("classify", classify), ("lookup_order", lookup_order),
                 ("retrieve_policy", retrieve_policy), ("human_review", human_review),
                 ("ask_clarification", ask_clarification), ("generate", generate)]:
    hitl_builder.add_node(name, fn)

hitl_builder.add_edge(START, "classify")
hitl_builder.add_conditional_edges("classify", route, {
    "delivery": "lookup_order", "refund": "retrieve_policy",
    "billing": "human_review", "other": "ask_clarification",
})
hitl_builder.add_edge("lookup_order", "generate")
hitl_builder.add_edge("retrieve_policy", "generate")
hitl_builder.add_edge("generate", END)
hitl_builder.add_edge("human_review", END)
hitl_builder.add_edge("ask_clarification", END)

hitl_graph = hitl_builder.compile(checkpointer=InMemorySaver())


app = FastAPI(title="Customer Support API")

class ChatRequest(BaseModel):
    question: str = Field(min_length=1)

class ReviewRequest(BaseModel):
    thread_id: str
    decision: Literal["yes", "no"]

@app.get("/", response_class=FileResponse)
def root():
    return FileResponse(Path(__file__).resolve().parent / "index.html", media_type="text/html")

@app.get("/health")
def health():
    return {"status": "ready"}

@app.post("/chat")
def chat(request: ChatRequest):
    result = graph.invoke({"question": request.question})
    return {"category": result["category"], "response": result["response"]}

@app.post("/rag")
def rag(request: ChatRequest):
    return {"response": rag_chain.invoke(request.question)}

@app.post("/classify")
def classify_ticket(request: ChatRequest):
    return classifier.invoke(request.question).model_dump()

@app.post("/agent")
def run_agent(request: ChatRequest):
    result = agent.invoke({"messages": [{"role": "user", "content": request.question}]})
    return {"response": result["messages"][-1].content}

@app.post("/review/start")
def start_review(request: ChatRequest):
    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = hitl_graph.invoke({"question": request.question}, config)
    return review_result(result, thread_id)

def review_result(result, thread_id):
    return {"thread_id": thread_id, "category": result.get("category"),
            "response": result.get("response"),
            "interrupts": [item.value for item in result.get("__interrupt__", [])]}

@app.post("/review/resume")
def resume_review(request: ReviewRequest):
    config = {"configurable": {"thread_id": request.thread_id}}
    state = hitl_graph.get_state(config)
    if not any(task.interrupts for task in state.tasks):
        raise HTTPException(status_code=404, detail="No pending review")
    return review_result(hitl_graph.invoke(Command(resume=request.decision), config), request.thread_id)
