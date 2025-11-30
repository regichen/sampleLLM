import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate


def main():
    # 1. read .env file
    load_dotenv()

    # 2. Initialize a ChatOpenAI model
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.7,
    )

    # 3. Define the Prompt template
    template = """
You are a helpful assistant for a software engineering student.
Answer the following question in 3–5 sentences.

Question: {question}
"""
    prompt = PromptTemplate(
        input_variables=["question"],
        template=template,
    )

    # 4. use LangChain to combine llm + prompt into an LLMChain
    chain = LLMChain(
        llm=llm,
        prompt=prompt,
    )

    # 5. CLI loop
    print("=== Lab 11: Simple LLM App (LangChain) ===")
    print("Type 'exit', 'quit', or 'q' to end the program.\n")

    # 🔁 multi-turn loop
    while True:
        user_q = input("Your question:\n> ").strip()

        # Exit condition
        if user_q.lower() in ["exit", "quit", "q"]:
            print("\nGoodbye!")
            break

        # 6. Call chain.run() to get the answer
        answer = chain.run(question=user_q)

        # 7. Print the result
        print("\n--- Model Answer ---")
        print(answer)
        print("\n")


if __name__ == "__main__":
    main()
