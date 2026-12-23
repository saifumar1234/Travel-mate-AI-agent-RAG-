import os
from dotenv import load_dotenv
from rag import process_pdfs
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from guardrails import Guard, OnFailAction
from guardrails_ai.regex_match import RegexMatch

# Load environment variables
load_dotenv(
    dotenv_path=os.path.join(os.path.dirname(__file__), ".env")
)

# LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "TravelMate-AI"


# Groq AI Model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    api_key=os.getenv("GROQ_API_KEY")
)


# Function Calling Tool
@tool
def calculate_trip_days(start_day: int, end_day: int) -> int:
    """Calculate the total number of days in a trip."""
    return end_day - start_day + 1


# LangGraph Agent
travel_agent = create_react_agent(
    model=llm,
    tools=[calculate_trip_days]
)
# Guardrails Validation
travel_guard = Guard().use(
    RegexMatch(
        regex=r"(?s).+",
        match_type="fullmatch",
        on_fail=OnFailAction.EXCEPTION
    )
)


# Generate Travel Response
def get_travel_response(question, retriever=None):

    if retriever is not None:
        relevant_docs = retriever.invoke(question)

        context = "\n\n".join(
            [
                f"Source: {doc.metadata.get('source', 'Unknown PDF')}, "
                f"Page: {doc.metadata.get('page', 'Unknown')}\n"
                f"{doc.page_content}"
                for doc in relevant_docs
            ]
        )

        question = f"""
        Answer the user's question using the travel PDF context below.

        PDF CONTEXT:
        {context}

        USER QUESTION:
        {question}

        If the answer is not available in the PDFs, clearly say so.
        """

    response = travel_agent.invoke(
        {"messages": [{"role": "user", "content": question}]}
    )

    answer = response["messages"][-1].content

    validated_response = travel_guard.validate(answer)

    return validated_response.validated_output