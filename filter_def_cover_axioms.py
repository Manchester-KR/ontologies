import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from tqdm import tqdm
import csv

model_name = "Qwen/Qwen3-8B"

df = pd.read_csv("data/check.csv", index_col=0)

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cuda"
)

# prompts = ["""
# You are an expert on the FoodOn ontology, who are trying to improve the concept defintions using predefined axioms in the ontology. For the following input: 
# (1) axiom definition that is verbalised from its formal equivalence axiom, and
# (2) natural language definition defined by an annotation property
# Define whether the axioms (1) and the natural language definition (2) are defining the same concept "{concept_uri}: {concept_label}". Please answer Yes or No only. 

# Input:
# (1) Axioms verbalisation: {axiom_definition}
# (2) Natural language definition: {natural_language_definition}
# """,

# """
# You are an expert on the FoodOn ontology, who are trying to improve the concept defintions using predefined axioms in the ontology. For the following input: 
# (1) axiom definition that is verbalised from its formal equivalence axiom, and
# (2) natural language definition defined by an annotation property
# Define whether the axioms (1) is fully covered by the natural language definition (2) when defining the concep "{concept_uri}: {concept_label}". Please answer Yes or No only. 

# Input:
# (1) Axioms verbalisation: {axiom_definition}
# (2) Natural language definition: {natural_language_definition}
# """,
# ]

# with open('filter/axiom_def_not_consist.csv', 'w') as fp:
#     csvwriter = csv.writer(fp, delimiter='|')
#     # writing the fields
#     csvwriter.writerow(["label", "thinking_content"])

# with open('filter/consist_def_cover_axiom.csv', 'w') as fp:
#     csvwriter = csv.writer(fp, delimiter='|')
#     # writing the fields
#     csvwriter.writerow(["label", "manually_result"])


# for label in tqdm(df.index.to_list()):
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

#     prompt_1 = prompts[1].format(
#         concept_uri=df.loc[label, "uri"],
#         concept_label=label,
#         axiom_definition=df.loc[label, "axioms"],natural_language_definition=df.loc[label, "def"],
#     )
#     messages = [
#         {"role": "user", "content": prompt_1}
#     ]

#     text_1 = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#         enable_thinking=False,  # faster
#     )

#     input_1 = tokenizer(
#         text_1,
#         return_tensors="pt"
#     ).to(model.device)

#     flag = False
#     for i in range(10):
#         with torch.inference_mode():
#             generated_ids = model.generate(
#                 **input_0,
#                 max_new_tokens=12000,
#                 do_sample=True,
#             )
#         output_ids = generated_ids[0][len(input_0.input_ids[0]):].tolist() 

#         # parsing thinking content
#         try:
#             # rindex finding 151668 (</think>)
#             index = len(output_ids) - output_ids[::-1].index(151668)
#         except ValueError:
#             index = 0

#         thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
#         content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

#         # with torch.inference_mode():
#         #     generated_ids = model.generate(
#         #         **input_0,
#         #         max_new_tokens=12000,
#         #         do_sample=True,
#         #     )

#         # response = tokenizer.decode(
#         #     generated_ids[0][input_0.input_ids.shape[1]:],
#         #     skip_special_tokens=True
#         # )
    #     if ("yes" in content) or ("Yes" in content) or ("YES" in content):
    #         with torch.inference_mode():
    #             generated_ids = model.generate(
    #                 **input_1,
    #                 max_new_tokens=12000,
    #                 do_sample=True,
    #             )

    #         response = tokenizer.decode(
    #             generated_ids[0][input_1.input_ids.shape[1]:],
    #             skip_special_tokens=True
    #         )
    #         if ("yes" in response) or ("Yes" in response) or ("YES" in response):
    #             continue
    #         else:
    #             flag = True
    #             break
                
    #     else:
    #         with open('filter/axiom_def_not_consist.csv', 'a') as fp:
    #             csvwriter = csv.writer(fp, delimiter='|')
    #             # writing the fields
    #             csvwriter.writerow([label, thinking_content])
    #         flag = True
    #         break
    
    # if not flag:
    #     with open('filter/consist_def_cover_axiom.csv', 'a') as fp:
    #         csvwriter = csv.writer(fp, delimiter='|')
    #         # writing the fields
    #         csvwriter.writerow([label, ""])


prompts = ["""
You are an expert on the FoodOn ontology, who are trying to improve the concept defintions using predefined axioms in the ontology. For the following input: 
(1) axiom definition that is verbalised from its formal equivalence axiom, and
(2) natural language definition defined by an annotation property
Using your expert knowledge and by compare the axiom/definition with concept siblings in the FoodOn taxonomy, define whether the axioms (1) and the natural language definition (2) are defining the same concept "{concept_uri}: {concept_label}". Please answer Yes or No only. 

Input:
(1) Axioms verbalisation: {axiom_definition}
(2) Natural language definition: {natural_language_definition}
""",

"""
You are an expert on the FoodOn ontology, who are trying to improve the concept defintions using predefined axioms in the ontology. For the following input: 
(1) axiom definition that is verbalised from its formal equivalence axiom, and
(2) natural language definition defined by an annotation property
Using your expert knowledge and by compare the axiom/definition with concept siblings in the FoodOn taxonomy, define whether the axioms (1) is fully covered by the natural language definition (2) when defining the concep "{concept_uri}: {concept_label}". Please answer Yes or No only. 

Input:
(1) Axioms verbalisation: {axiom_definition}
(2) Natural language definition: {natural_language_definition}
""",
]

with open('filter_with_context/axiom_def_not_consist.csv', 'w') as fp:
    csvwriter = csv.writer(fp, delimiter='|')
    # writing the fields
    csvwriter.writerow(["label", "thinking_content"])

with open('filter_with_context/consist_def_cover_axiom.csv', 'w') as fp:
    csvwriter = csv.writer(fp, delimiter='|')
    # writing the fields
    csvwriter.writerow(["label", "manually_result"])

for label in tqdm(df.index.to_list()):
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

    prompt_1 = prompts[1].format(
        concept_uri=df.loc[label, "uri"],
        concept_label=label,
        axiom_definition=df.loc[label, "axioms"],natural_language_definition=df.loc[label, "def"],
    )
    messages = [
        {"role": "user", "content": prompt_1}
    ]

    text_1 = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,  # faster
    )

    input_1 = tokenizer(
        text_1,
        return_tensors="pt"
    ).to(model.device)

    flag = False
    for i in range(10):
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

        # with torch.inference_mode():
        #     generated_ids = model.generate(
        #         **input_0,
        #         max_new_tokens=12000,
        #         do_sample=True,
        #     )

        # response = tokenizer.decode(
        #     generated_ids[0][input_0.input_ids.shape[1]:],
        #     skip_special_tokens=True
        # )
        if ("yes" in content) or ("Yes" in content) or ("YES" in content):
            with torch.inference_mode():
                generated_ids = model.generate(
                    **input_1,
                    max_new_tokens=12000,
                    do_sample=True,
                )

            response = tokenizer.decode(
                generated_ids[0][input_1.input_ids.shape[1]:],
                skip_special_tokens=True
            )
            if ("yes" in response) or ("Yes" in response) or ("YES" in response):
                continue
            else:
                flag = True
                break
                
        else:
            with open('filter_with_context/axiom_def_not_consist.csv', 'a') as fp:
                csvwriter = csv.writer(fp, delimiter='|')
                # writing the fields
                csvwriter.writerow([label, thinking_content])
            flag = True
            break
    
    if not flag:
        with open('filter_with_context/consist_def_cover_axiom.csv', 'a') as fp:
            csvwriter = csv.writer(fp, delimiter='|')
            # writing the fields
            csvwriter.writerow([label, ""])