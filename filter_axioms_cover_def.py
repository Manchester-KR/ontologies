import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from tqdm import tqdm
import csv

model_name = "Qwen/Qwen3-8B"

df = pd.read_csv("data/check.csv", index_col=0)
filter_df = pd.read_csv("filter/consist_def_cover_axiom.csv", index_col=0, sep='|')

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cuda"
)

prompts = [
"""
You are an expert on the FoodOn ontology, who are trying to improve the concept defintions using predefined axioms in the ontology. For the following input: 
(1) axiom definition that is verbalised from its formal equivalence axiom, and
(2) natural language definition defined by an annotation property
Define whether the natural language definition (2) is fully covered by the axiom (1) when defining the concep "{concept_uri}: {concept_label}". Please answer Yes or No only. 

Input:
(1) Axioms verbalisation: {axiom_definition}
(2) Natural language definition: {natural_language_definition}
""",
]

with open('filter/equal.csv', 'w') as fp:
    csvwriter = csv.writer(fp, delimiter='|')
    # writing the fields
    csvwriter.writerow(["label", "axioms", "def"])

with open('filter/def_cover_axiom.csv', 'w') as fp:
    csvwriter = csv.writer(fp, delimiter='|')
    # writing the fields
    csvwriter.writerow(["label", "axioms", "def"])


for label in tqdm(filter_df.index.to_list()):
    prompt_0 = prompts[0].format(
        concept_uri=df.loc[label, "uri"],
        concept_label=label,
        axiom_definition=df.loc[label, "axioms"],natural_language_definition=df.loc[label, "def"],
    )
    messages = [
        {"role": "user", "content": prompt_0}
    ]

    text_0 = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,  # faster
    )

    input_0 = tokenizer(
        text_0,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **input_0,
            max_new_tokens=12000,
            do_sample=True,
        )
    output_ids = generated_ids[0][len(input_0.input_ids[0]):].tolist() 

    # parsing thinking content
    try:
        # rindex finding 151668 (</think>)
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

    if ("yes" in content) or ("Yes" in content) or ("YES" in content):
        with open('filter/equal.csv', 'a') as fp:
            csvwriter = csv.writer(fp, delimiter='|')
            # writing the fields
            csvwriter.writerow([label, df.loc[label, "axioms"], df.loc[label, "def"]])
    else:
        with open('filter/def_cover_axiom.csv', 'a') as fp:
            csvwriter = csv.writer(fp, delimiter='|')
            # writing the fields
            csvwriter.writerow([label, df.loc[label, "axioms"], df.loc[label, "def"]])
    


# prompts = [

# """
# You are an expert on the FoodOn ontology, who are trying to improve the concept defintions using predefined axioms in the ontology. For the following input: 
# (1) axiom definition that is verbalised from its formal equivalence axiom, and
# (2) natural language definition defined by an annotation property
# Using your expert knowledge and by compare the axiom/definition with concept siblings in the FoodOn taxonomy, define whether the natural language definition (2) is fully covered by the axiom (1) when defining the concep "{concept_uri}: {concept_label}". Please answer Yes or No only. 

# Input:
# (1) Axioms verbalisation: {axiom_definition}
# (2) Natural language definition: {natural_language_definition}
# """,
# ]

# with open('filter_with_context/equal.csv', 'w') as fp:
#     csvwriter = csv.writer(fp, delimiter='|')
#     # writing the fields
#     csvwriter.writerow(["label", "axioms", "def"])

# with open('filter_with_context/def_cover_axiom.csv', 'w') as fp:
#     csvwriter = csv.writer(fp, delimiter='|')
#     # writing the fields
#     csvwriter.writerow(["label", "axioms", "def"])

# filter_df = pd.read_csv("filter_with_context/consist_def_cover_axiom.csv", index_col=0, sep='|')


# for label in tqdm(filter_df.index.to_list()):
#     prompt_0 = prompts[0].format(
#         concept_uri=df.loc[label, "uri"],
#         concept_label=label,
#         axiom_definition=df.loc[label, "axioms"],natural_language_definition=df.loc[label, "def"],
#     )
#     messages = [
#         {"role": "user", "content": prompt_0}
#     ]

#     text_0 = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#         enable_thinking=True,  # faster
#     )

#     input_0 = tokenizer(
#         text_0,
#         return_tensors="pt"
#     ).to(model.device)

#     with torch.inference_mode():
#         generated_ids = model.generate(
#             **input_0,
#             max_new_tokens=12000,
#             do_sample=True,
#         )
#     output_ids = generated_ids[0][len(input_0.input_ids[0]):].tolist() 

#     # parsing thinking content
#     try:
#         # rindex finding 151668 (</think>)
#         index = len(output_ids) - output_ids[::-1].index(151668)
#     except ValueError:
#         index = 0

#     thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
#     content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

#     if ("yes" in content) or ("Yes" in content) or ("YES" in content):
#         with open('filter_with_context/equal.csv', 'a') as fp:
#             csvwriter = csv.writer(fp, delimiter='|')
#             # writing the fields
#             csvwriter.writerow([label, df.loc[label, "axioms"], df.loc[label, "def"]])
#     else:
#         with open('filter_with_context/def_cover_axiom.csv', 'a') as fp:
#             csvwriter = csv.writer(fp, delimiter='|')
#             # writing the fields
#             csvwriter.writerow([label, df.loc[label, "axioms"], df.loc[label, "def"]])