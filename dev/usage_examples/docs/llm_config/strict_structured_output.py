from contextgem import DocumentLLM


llm = DocumentLLM(
    model="openai/gpt-6-luna",
    api_key="<your-openai-api-key>",
    # The provider is asked to return JSON that matches the schema of each
    # extraction, which ContextGem builds from the aspects and concepts
    strict_structured_output=True,
)
