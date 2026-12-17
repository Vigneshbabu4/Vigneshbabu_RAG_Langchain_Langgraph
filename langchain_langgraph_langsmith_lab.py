# Generated from: langchain_langgraph_langsmith_lab.ipynb
# Converted at: 2026-12-16T08:50:34.956Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # LangChain, LangGraph and LangSmith: Hands-On Lab
# 
# One customer-support assistant that grows module by module:
# prompt chain → structured output → RAG → agent → LangGraph workflow → human approval → LangSmith evaluation.
# 
# **How to use this notebook:** run the cells top to bottom. Each module has a short concept note, a runnable lab, and tasks marked **Your turn**.
# 
# | Module | Topic |
# |---|---|
# | 0 | Setup and environment check |
# | 1 | Prompts, models and LCEL chains |
# | 2 | Messages and structured output |
# | 3 | Retrieval-Augmented Generation (RAG) |
# | 4 | Tools and agents |
# | 5 | LangGraph conditional workflow |
# | 6 | Persistence and human-in-the-loop |
# | 7 | LangSmith tracing and evaluation |
# | 8 | Capstone and quiz |
# 
# > The policies and orders in this lab are invented sample data, not real company information.


# ## Module 0: Setup
# 
# You need Python 3.10+, an API key for one LLM provider, and (for Module 7) a free LangSmith account.


%pip install -q -U langchain langchain-core langchain-groq langchain-text-splitters \
    langchain-huggingface sentence-transformers langgraph langsmith python-dotenv pydantic

import os, getpass
from dotenv import load_dotenv

load_dotenv()  # reads a .env file if you have one

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = getpass.getpass("Groq API key: ")

from langchain.chat_models import init_chat_model

# Any supported "provider:model" string works, for example "openai:gpt-4o-mini".
# Use a current model name from your provider's documentation.
MODEL_NAME = "groq:openai/gpt-oss-20b"

def get_model():
    return init_chat_model(MODEL_NAME)

print(get_model().invoke("Reply with the single word: ready").content)

# **Pass condition:** the cell prints a reply without errors. Do not continue until this works.


# ## Module 1: Why LangChain, Prompts and LCEL
# 
# **Think first:** GPT, Claude and Gemini already have APIs. Why would anyone need another framework?
# 
# A standalone model does not know the customer's order status, the refund policy, or whether the customer may request a refund. The application must supply that. LangChain standardises the glue: prompts, model calls, parsing, retrieval and tools. It is **not** an LLM, a vector database or a training framework, and it is not needed for a single prompt sent to a single model.
# 
# An LCEL chain connects components so the output of each becomes the input of the next:
# 
# `chain = prompt | model | parser`


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Respond in a {tone} tone. Do not invent company policies."),
    ("human", "{question}"),
])

chain = prompt | get_model() | StrOutputParser()

inputs = {
    "role": "customer support assistant",
    "tone": "professional and empathetic",
    "question": "My order has not arrived.",
}

# invoke: one input
print(chain.invoke(inputs))

# batch: several inputs at once
questions = ["Where is my parcel?", "Can I change my delivery address?"]
for answer in chain.batch([{**inputs, "question": q} for q in questions]):
    print(answer, "\n---")

# stream: print tokens as they arrive
for chunk in chain.stream(inputs):
    print(chunk, end="", flush=True)

# Inspect exactly what the model receives
print(prompt.invoke(inputs).to_messages())

# **Your turn**
# 
# 1. Compare `invoke`, `batch` and `stream`. What differs?
# 2. Change `tone` to "brief and formal" and rerun. The code did not change, only the input.
# 3. Change `MODEL_NAME` to a different provider and rerun the notebook from Module 0. Nothing else should change.
# 4. Which part of the chain would you replace to return JSON instead of text? *(Answer: the parser. See Module 2.)*


# ## Module 2: Messages and Structured Output
# 
# Chat models work with messages: `SystemMessage` (behaviour), `HumanMessage` (user), `AIMessage` (model), `ToolMessage` (tool result).
# 
# Applications need predictable data, not paragraphs. A schema guarantees **shape**, not **truth**: a perfectly valid ticket can still have the wrong category.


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

tests = [
    "My order has not arrived and I want my money back.",
    "I was charged twice for the same order.",
    "What colours does the jacket come in?",
]
for text in tests:
    print(text, "->", classifier.invoke(text).model_dump())

# **Your turn**
# 
# 1. Check each classification by hand. Which would you disagree with?
# 2. Add a category `"technical"` and a test message for it.
# 3. Change `priority` to an `int` and observe what changes.
# 4. The output passed validation. Does that prove it is correct? *(No. Correctness needs evaluation, Module 7.)*


# ## Module 3: Retrieval-Augmented Generation (RAG)
# 
# The model does not know our refund policy, so we hand it the right text at question time.
# 
# - **Phase 1, indexing (once):** load documents → split → embed → store in a vector store.
# - **Phase 2, answering (every question):** retrieve relevant chunks → build prompt → generate.
# 
# **RAG does not retrain the model.** It supplies information during inference.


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

print(f"{len(POLICIES)} documents -> {len(chunks)} chunks")

# Look at retrieval on its own first: retrieval quality decides answer quality
question = "My parcel is 12 days late, can I get my money back?"
for doc in retriever.invoke(question):
    print(doc.metadata["source"], "->", doc.page_content[:90], "...")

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

print(rag_chain.invoke(question))
print("---")
print(rag_chain.invoke("Do you offer gift wrapping?"))

# **Your turn**
# 
# 1. Why does the gift-wrapping question get "I do not know"? *(The prompt forbids guessing and the context has no answer.)*
# 2. Remove the "say you do not know" instruction and rerun. Discuss the risk of unsupported answers.
# 3. Change `chunk_size` to 80, rebuild the store, and compare answer quality.


# ## Module 4: Tools and Agents
# 
# A **tool** is a function the model may ask to call. A **chain** follows a fixed path; an **agent** lets the model choose actions in a loop.
# 
# **Safety point:** the model only *requests* a tool call. Your runtime executes it, so permissions and validation belong in your code.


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

result = agent.invoke({"messages": [
    {"role": "user", "content": "My order A1001 has not arrived. Am I eligible for a refund?"}
]})

for message in result["messages"]:
    message.pretty_print()

# **Your turn**
# 
# 1. In the output, find the `AIMessage` that requests a tool and the `ToolMessage` that returns the result. That is the agent loop.
# 2. Ask about order `A9999`. Does the agent handle the missing order sensibly?
# 3. Make a tool docstring vague and observe worse tool selection. Docstrings are the model's instructions.
# 4. Add a `create_refund_request` tool. Should the agent call it without human approval? *(This leads into Module 6.)*
# 
# > Older tutorials use `initialize_agent`, `LLMChain` and `ConversationChain`. Those are legacy APIs; this lab uses `create_agent` and runnable composition.


# ## Module 5: LangGraph Conditional Workflow
# 
# Not every message follows the same steps: delivery needs order data, refunds need policy, billing needs a human, unclear messages need clarification. That is a graph, not one fixed sequence.
# 
# | Term | Meaning | Example here |
# |---|---|---|
# | State | Shared information passed between nodes | question, category, context, response |
# | Node | A function that does work | `classify` |
# | Edge | What runs next | `lookup_order` → `generate` |
# | Conditional edge | Chooses the path from the state | route by `category` |
# | START / END | Entry and exit points | |
# 
# Graphs can contain **cycles**. Always add a stopping condition, otherwise a loop can call the model repeatedly and cost money.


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

# Print the graph as a Mermaid diagram (paste it into any Mermaid viewer)
print(graph.get_graph().draw_mermaid())

# Optional: render the picture inline (needs internet access to a Mermaid renderer)
try:
    from IPython.display import Image, display
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception as e:
    print("Inline rendering unavailable, use the Mermaid text above.", type(e).__name__)

for q in ["Where is my parcel?",
          "Can I get a refund for a late order?",
          "I was charged twice.",
          "Hello"]:
    out = graph.invoke({"question": q})
    print(f"{q!r} -> {out['category']} | {out['response'][:100]}")

# **Your turn**
# 
# 1. Compare the Mermaid diagram with the workflow you expected. Same shape?
# 2. Confirm each of the four questions takes a different path.
# 3. **Stretch (cycle):** add a `validate` node after `generate` that checks the answer is not empty. Add an `attempts: int` field to the state and a conditional edge that returns to `generate` when validation fails and `attempts < 2`, otherwise goes to `escalate`. The `attempts` counter is your stopping condition.


# ## Module 6: Persistence and Human-in-the-Loop
# 
# - A **checkpointer** saves a snapshot of state after each step.
# - A **thread ID** names one conversation so it can be paused and resumed.
# - An **interrupt** pauses the graph until a person responds. Use it for refunds, payments, publishing and database changes.
# 
# Persistence is not automatic: without a checkpointer nothing is saved, and `InMemorySaver` disappears when the kernel stops.
# 
# Here the `escalate` node is replaced by a node that pauses for a person.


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
config = {"configurable": {"thread_id": "ticket-42"}}

# Step 1: runs until the interrupt, then pauses
first = hitl_graph.invoke({"question": "I was charged twice for one order."}, config)
print("Paused with:", first["__interrupt__"])

# Step 2: a person decides, and the same thread resumes
final = hitl_graph.invoke(Command(resume="yes"), config)
print("Final response:", final["response"])

# **Your turn**
# 
# 1. Explain what was saved and where when the graph paused.
# 2. Start a new ticket with `thread_id` `"ticket-43"` and resume with `"no"`. Compare the response.
# 3. Resume a ticket using a thread ID that never ran. What happens, and why do thread IDs matter?
# 4. Which other nodes in a real system should require approval?


# ## Module 7: LangSmith Tracing and Evaluation
# 
# When the assistant gives a wrong answer, where did it fail? Possible causes: unclear prompt, wrong documents retrieved, wrong tool chosen, wrong tool result, ignored context, failed validation, wrong route.
# 
# - A **trace** is one end-to-end execution; a **run** is one step inside it.
# - **Tracing is not evaluation.** A trace shows what happened; an evaluation measures whether it was good.
# 
# Get a free API key from LangSmith, then run the next cell.


import os, getpass

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "support-assistant-lab"
if not os.environ.get("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_API_KEY"] = getpass.getpass("LangSmith API key: ")

from langsmith import traceable

@traceable(name="support_pipeline")
def handle_ticket(question: str) -> str:
    return graph.invoke({"question": question})["response"]

for q in ["Where is my parcel?", "Can I get a refund for a late order?", "Hello"]:
    print(handle_ticket(q))

# **Your turn (in the LangSmith web app, project `support-assistant-lab`)**
# 
# 1. Find the three traces.
# 2. For the refund question, open each run in order: classification, policy retrieval, generation. Which run took longest?
# 3. Open the retrieval run and read the chunks it returned. Were they the right ones?
# 4. Find the exact prompt the model received in the generation run.


# ### Offline evaluation
# 
# Build a dataset of inputs with reference answers, run the classifier on it, and score the results with an evaluator.


from langsmith import Client, evaluate

client = Client()
DATASET = "ticket-classification-lab"

examples = [
    ("My parcel has not arrived.", "delivery"),
    ("I want my money back for this order.", "refund"),
    ("You charged my card twice.", "billing"),
    ("Do you sell gift cards?", "other"),
    ("The tracking page has shown the same status for a week.", "delivery"),
    ("Please refund me, the item arrived broken.", "refund"),
]

if not client.has_dataset(dataset_name=DATASET):
    dataset = client.create_dataset(DATASET)
    client.create_examples(
        dataset_id=dataset.id,
        inputs=[{"question": q} for q, _ in examples],
        outputs=[{"category": c} for _, c in examples],
    )

def target(inputs: dict) -> dict:
    return {"category": classifier.invoke(inputs["question"]).category}

def category_match(outputs: dict, reference_outputs: dict) -> bool:
    return outputs["category"] == reference_outputs["category"]

results = evaluate(
    target,
    data=DATASET,
    evaluators=[category_match],
    experiment_prefix="baseline",
)

# > If `create_examples` reports an argument error, your installed `langsmith` version expects a slightly different signature. Check the SDK reference for your version and adjust the call; the dataset and evaluator logic stays the same.
# 
# **Your turn**
# 
# 1. Open the experiment in LangSmith. Which examples failed?
# 2. Edit the `Ticket` field descriptions in Module 2, rebuild `classifier`, rerun with `experiment_prefix="v2"`, and compare the two experiments.
# 3. Add three ambiguous examples and see whether accuracy drops.
# 4. This is **regression testing**. Explain in your own words why it matters before changing a prompt in production.


# ## Module 8: Capstone Project
# 
# Build a support assistant for a business of your choice (bank, clinic front desk, university helpdesk, retailer). Invent three short policy documents and a small fake data table.
# 
# | # | Requirement | Concept |
# |---|---|---|
# | 1 | A prompt template and a chain | LangChain, LCEL |
# | 2 | Structured classification with a Pydantic schema | Output parsers |
# | 3 | Retrieval over at least three policy documents | RAG |
# | 4 | At least two tools | Tools |
# | 5 | A LangGraph workflow with at least three routes | LangGraph |
# | 6 | One human approval step with a checkpointer | Human-in-the-loop |
# | 7 | Tracing on, plus a dataset of at least eight examples and one evaluator | LangSmith |
# 
# **Rubric (100 marks):** working end-to-end flow 30 · correct use of components 20 · safety and control (approval on consequential actions, stopping condition on loops) 15 · evaluation with a before/after experiment 20 · explanation of design choices and one limitation 15.


# ## Quick Quiz
# 
# Try to answer before opening the answers.
# 
# 1. Is LangChain an LLM?
# 2. What does `prompt | model | parser` mean?
# 3. Does schema validation prove an answer is correct?
# 4. Does RAG retrain the model?
# 5. Who executes a tool call, the model or the application?
# 6. When would you choose LangGraph over a simple chain?
# 7. What does a checkpointer do?
# 8. Why must loops have a stopping condition?
# 9. What is the difference between a trace and an evaluation?
# 10. Do you need all three tools in every project?
# 
# <details>
# <summary>Answers</summary>
# 
# 1. No. It is an application development framework that uses existing models.
# 2. An LCEL chain where each output becomes the next input.
# 3. No. It checks structure only.
# 4. No. It supplies information at inference time.
# 5. The application runtime. The model only requests it.
# 6. When you need branching, cycles, persistent state or human approval.
# 7. It saves state snapshots so a thread can be paused and resumed.
# 8. To prevent endless model calls, cost and latency.
# 9. A trace records what happened; an evaluation measures quality against criteria.
# 10. No. Choose based on the application's needs.
# 
# </details>


# ## Troubleshooting
# 
# | Symptom | Likely cause | Fix |
# |---|---|---|
# | Authentication error | Key missing | Rerun the Module 0 key cell |
# | `ModuleNotFoundError` | Install cell not run or kernel not restarted | Rerun the install cell, then restart the kernel |
# | Embedding model downloads slowly | First run fetches the model | Wait, or pre-download it in class |
# | Old tutorial code fails | Legacy API such as `initialize_agent` | Use `create_agent`; legacy chains live in `langchain-classic` |
# | No traces appear | Tracing off or wrong project | Check the three `LANGSMITH_*` variables |
# | Graph runs forever | Cycle without a stop rule | Add an attempt counter and an exit route |
# | `interrupt` raises an error | Graph compiled without a checkpointer | Compile with `checkpointer=InMemorySaver()` and pass a `thread_id` |
# | Different answers on each run | Model output varies | Expected; settings can reduce variation but not guarantee identical output |
# 
# **Closing idea:** LangChain builds the parts, LangGraph runs them with control, and LangSmith shows what to improve next. Start with the simplest design that works, then add each layer only when the application needs it.