import json
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _no_op_nest_asyncio_patch(loop=None):
    return None


def main():
    os.chdir(PROJECT_ROOT)
    load_dotenv(PROJECT_ROOT / ".env")

    import nest_asyncio

    # This CLI has no running loop; the patch breaks asyncio.timeout on Python 3.14.
    nest_asyncio.apply = _no_op_nest_asyncio_patch

    from datasets import Dataset
    from google import genai
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    from rag import EMBEDDING_MODEL, create_vector_store, retrieve_documents

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY in the environment or .env file.")

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt_template = (PROJECT_ROOT / "prompts" / "support_prompt.txt").read_text(
        encoding="utf-8"
    )
    cases = json.loads(
        (PROJECT_ROOT / "evaluation" / "dataset.json").read_text(encoding="utf-8")
    )

    vector_store = create_vector_store()
    client = genai.Client(api_key=api_key)
    rows = []

    for case in cases:
        documents = retrieve_documents(vector_store, case["question"])
        contexts = [
            f"Source: {Path(doc.metadata.get('source', 'Unknown')).name}\n"
            f"Content: {doc.page_content}"
            for doc in documents
        ]
        context = "\n\n".join(contexts)
        prompt = prompt_template.format(context=context, question=case["question"])
        response = client.models.generate_content(model=model_name, contents=prompt)
        if not response.text:
            raise RuntimeError(f"Gemini returned an empty answer for: {case['question']}")

        rows.append(
            {
                "question": case["question"],
                "answer": response.text,
                "contexts": contexts,
                "ground_truth": case["ground_truth"],
            }
        )

    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0,
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    )
    result = evaluate(
        dataset=Dataset.from_list(rows),
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=True,
    )
    print(result)
    print("\nPer-question scores:")
    print(result.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
