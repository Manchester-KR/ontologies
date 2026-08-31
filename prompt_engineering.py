import argparse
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


# ============================================================
# Command-line arguments
# ============================================================

parser = argparse.ArgumentParser(
    description="Extract ontology information units from definitions."
)

parser.add_argument(
    "--model",
    type=str,
    choices=["phi4", "qwen3", "gemma4"],
    default="qwen3",
    help="Model to use.",
)

parser.add_argument(
    "--input",
    type=str,
    default="data/check.csv",
    help="Input CSV file.",
)

parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output CSV file.",
)

args = parser.parse_args()


# ============================================================
# Model configuration
# ============================================================

MODELS = {
    "phi4": "microsoft/Phi-4-reasoning",
    "qwen3": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "gemma4": "google/gemma-4-31B-it",
}

MODEL_ID = MODELS[args.model]


# Automatically select output filename
if args.output is None:
    args.output = f"trash_test/prompt_{args.model}.csv"


print("=" * 60)
print(f"Model : {MODEL_ID}")
print(f"Input : {args.input}")
print(f"Output: {args.output}")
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


if args.model == "gemma4":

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

df = pd.read_csv(args.input, index_col=0)
print(f"Number of definitions: {len(df)}")


# ============================================================
# Prompt
# ============================================================

PROMPT_TEMPLATE = """
Given the paragraph below, first identify the main topic of the text.
Then, extract as much relevant information as possible and represent it as a JSON object.

Text: "{natural_language_definition}"

The answer is:
"""


# ============================================================
# System prompt
# ============================================================

SYSTEM_PROMPT = """
You are an expert in ontology and information extraction.
Analyze the provided definition carefully before producing the answer.

Rules:
- Use only information explicitly stated in the provided text.
- The key represents the relationship or property expressed in the text.
- The value must be words in the text.
- DO NOT use boolean value
- DO NOT use external knowledge.
- DO NOT infer information that is not explicitly stated.
- Do NOT use nested JSON objects.
- Output only the JSON object.

Your final answer MUST be a VALID JSON object string.

DO NOT include:
- explanations
- comments
- reasoning
- </think> or <think> tags
- markdown code fences
- any text outside the JSON object

"""


# ============================================================
# Demonstration examples
# ============================================================

EXAMPLES = [
    {
        "role": "user",
        "content": """
Text:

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
    "has characteristic": "raw",
    "output of": "butchery"
}
""",
    },
    {
        "role": "user",
        "content": """
Text:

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
    "is": "product",
    "has characteristic": "cooked"
}
""",
    },
]


# ============================================================
# Create output directory
# ============================================================

output_dir = os.path.dirname(args.output)

if output_dir:
    os.makedirs(output_dir, exist_ok=True)


# ============================================================
# Process definitions
# ============================================================

with open(args.output, "a", encoding="utf-8") as f:
    csvwriter = csv.writer(f, delimiter="|")

    for label in tqdm(df.index.tolist(), desc=f"Processing with {args.model}"):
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
        if args.model == "gemma4":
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
                    max_new_tokens=4096,
                    do_sample=True,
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
        # QWEN3 - PHI4
        # ====================================================
        else: 
            # ------------------------------------------------
            # Apply chat template
            # ------------------------------------------------
            inputs = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                return_tensors="pt",
            )

            model_inputs = tokenizer([inputs], return_tensors="pt").to(model.device)

            # ------------------------------------------------
            # Generate
            # ------------------------------------------------
            with torch.no_grad():
                outputs = model.generate(
                    **model_inputs,
                    max_new_tokens=4096,
                    do_sample=True,
                )

            # ------------------------------------------------
            # Remove input/prompt tokens
            # ------------------------------------------------
            output_ids = outputs[0][len(model_inputs.input_ids[0]):].tolist() 

            content = tokenizer.decode(output_ids, skip_special_tokens=True)


        # ====================================================
        # Clean output
        # ====================================================
        # Remove markdown JSON fences if the model produces them
        end_think = content.rfind("</think>")

        if end_think > -1:
            # Everything after </think>
            content = content[end_think + len("</think>"):].strip()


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
print(f"Results saved to: {args.output}")
print("=" * 60)