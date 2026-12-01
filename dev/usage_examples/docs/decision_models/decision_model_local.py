from contextgem import DocumentDecisionModel


local_decision_model = DocumentDecisionModel(
    model="ollama/<model_name>",  # or "lm_studio/<model_name>"
    api_base="http://localhost:11434",  # Default Ollama endpoint
)

# Example - Using the Nimble decision model via Ollama (`ollama pull nimble`)
decision_model_ollama = DocumentDecisionModel(
    model="ollama/nimble",
    api_base="http://localhost:11434",
    # see DocumentDecisionModel API reference for all configuration options
)

# Example - Using the Kev 4B decision model via LM Studio
# (`lms get https://huggingface.co/ggml-org/Kev-4B-GGUF`)
decision_model_lm_studio = DocumentDecisionModel(
    model="lm_studio/kev-4b",
    api_base="http://localhost:1234",  # Default LM Studio endpoint
)
