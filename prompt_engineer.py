import csv
import os

import pandas as pd
import torch
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoModelForMultimodalLM,
)

MODELS = {
    "phi4": "microsoft/Phi-4-reasoning",
    "qwen3": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "gemma4": "google/gemma-4-31B-it",
}
input = "data/check.csv"

for model_name in ["qwen3", "gemma4", "phi4"]:
    MODEL_ID = MODELS[model_name]

    # Automatically select output filename
    output = f"trash_test/prompt_{model_name}.csv"

    print("=" * 60)
    print(f"Model : {MODEL_ID}")
    print(f"Input : {input}")
    print(f"Output: {output}")
    print("=" * 60)


    # ============================================================
    # Random seed
    # ============================================================

    torch.manual_seed(0)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.cuda.empty_cache()


    # ============================================================
    # Load model
    # ============================================================

    print("Loading model...")


    if model_name == "gemma4":

        # --------------------------------------------------------
        # Gemma 4
        # --------------------------------------------------------

        processor = AutoProcessor.from_pretrained(
            MODEL_ID
        )

        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            dtype="auto",
            device_map="auto",
        )

    else:

        # --------------------------------------------------------
        # Phi-4 / Qwen
        # --------------------------------------------------------

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="auto",
            torch_dtype="auto",
        )


    model.eval()

    print("Model loaded successfully.")


    # ============================================================
    # Load data
    # ============================================================

    df = pd.read_csv(input, index_col=0)
    print(f"Number of definitions: {len(df)}")


    # ============================================================
    # Prompt
    # ============================================================

    PROMPT_TEMPLATE = """
    Given the paragraph below, first identify the main topic of the text.
    Then, extract as much relevant information as possible and represent
    it as a JSON object.

    Each key-value pair represents one information unit.

    Rules:
    - The key represents the relationship or property expressed in the text.
    - The value represents the corresponding concept or entity.
    - Use only information explicitly stated in the provided text.
    - Do not use external knowledge.
    - Do not infer information that is not explicitly stated.
    - Do not use nested JSON objects.
    - Output only the JSON object.

    Text:
    "{natural_language_definition}"

    The answer is:
    """


    # ============================================================
    # System prompt
    # ============================================================

    SYSTEM_PROMPT = """
    You are an expert in ontology and information extraction.

    Analyze the provided definition carefully before producing the answer.

    Use ONLY information explicitly stated in the provided text.
    Do NOT use external knowledge.

    Prioritize precision over completeness when information is uncertain.

    Your final answer MUST be a valid JSON object.

    Do not include:
    - explanations
    - comments
    - reasoning
    - <think> tags
    - markdown code fences
    - any text outside the JSON object

    Each property must map to an array of concepts.

    For example:

    {
        "is": "pork loin",
        "has quality": ["raw", "boneless"],
        "output of": "butchery"
    }
    """


    # ============================================================
    # Demonstration examples
    # ============================================================

    EXAMPLES = [
        {
            "role": "user",
            "content": """
    Given the text:

    "A raw animal organ that is obtained from an animal during a
    butchery process".

    The answer is:
    """,
        },
        {
            "role": "assistant",
            "content": """
    {
        "is": "animal organ",
        "quality": "raw",
        "output of": "butchery"
    }
    """,
        },
        {
            "role": "user",
            "content": """
    Given the text:

    "A prepared hen egg product is a product predominantly made of
    hen egg that has been cooked and may only require defrosting or
    reheating for consumption".

    The answer is:
    """,
        },
        {
            "role": "assistant",
            "content": """
    {
        "ingredient": "hen egg",
        "is": "food (cooked)"
    }
    """,
        },
    ]


    # ============================================================
    # Create output directory
    # ============================================================

    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)


    # ============================================================
    # Process definitions
    # ============================================================

    with open(output, "a", encoding="utf-8") as f:
        csvwriter = csv.writer(f, delimiter="|")

        for label in tqdm(df.index.tolist(), desc=f"Processing with {model_name}"):
            natural_language_definition = df.loc[label, "def"]

            # ----------------------------------------------------
            # Create prompt
            # ----------------------------------------------------
            prompt = PROMPT_TEMPLATE.format(
                natural_language_definition=natural_language_definition
            )

            # ----------------------------------------------------
            # Create messages
            # ----------------------------------------------------
            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                }
            ]

            messages.extend(EXAMPLES)
            messages.append(
                {
                    "role": "user",
                    "content": prompt,
                }
            )

            # ====================================================
            # GEMMA 4
            # ====================================================
            if model_name == "gemma4":
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                    enable_thinking=False,
                ).to(model.device)

                input_len = inputs["input_ids"].shape[-1]

                with torch.no_grad():

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=1024,
                        do_sample=False,
                    )

                # Remove prompt tokens
                generated_tokens = outputs[0, input_len:]

                response = processor.decode(
                    generated_tokens,
                    skip_special_tokens=False,
                )

                # Parse Gemma response
                try:

                    parsed_response = processor.parse_response(
                        response,
                        prefix=inputs["input_ids"],
                    )

                    content = str(parsed_response).strip()

                except Exception:
                    content = response.strip()

            # ====================================================
            # PHI-4 / QWEN
            # ====================================================
            else:

                # ------------------------------------------------
                # Apply chat template
                # ------------------------------------------------

                inputs = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )

                inputs = inputs.to(model.device)

                # Number of tokens in prompt
                input_len = inputs["input_ids"].shape

                # ------------------------------------------------
                # Generate
                # ------------------------------------------------

                with torch.no_grad():
                    outputs = model.generate(
                        inputs,
                        max_new_tokens=4096,
                        do_sample=False,
                    )

                # ------------------------------------------------
                # Remove input/prompt tokens
                # ------------------------------------------------

                generated_tokens = outputs[0, input_len:]

                content = tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True,
                ).strip()


            # ====================================================
            # Clean output
            # ====================================================
            # Remove markdown JSON fences if the model produces them
            if content.startswith("```json"):
                content = content[len("```json"):].strip()
            elif content.startswith("```"):
                content = content[len("```"):].strip()
            if content.endswith("```"):
                content = content[:-3].strip()


            # ====================================================
            # Save result
            # ====================================================
            csvwriter.writerow([
                label,
                natural_language_definition,
                content,]
            )

            f.flush()

    print("=" * 60)
    print("Finished.")
    print(f"Results saved to: {output}")
    print("=" * 60)