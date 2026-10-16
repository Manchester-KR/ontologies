import pandas as pd
import argparse
from tqdm import tqdm
from openpyxl import load_workbook
from chunking_mapping import InformationUnitEvaluator


def load_excel_as_information_units(
    file_path,
    sheet_name=0,
    index_column=0,
    key_column="Key",
    value_column="Value"
):
    """
    Load an Excel file containing merged cells and convert it into
    a pandas DataFrame indexed by the merged-cell value.

    Each row contains a key-value pair, and rows belonging to the
    same merged cell are grouped into a list of tuples.

    Example Excel:

        Concept     Key          Value
        Plant       has part     leaf
                    has part     root
                    has part     stem
        Animal      has part     head
                    has part     leg

    Result:

        [
            ("Plant",  [("has part", "leaf"),
                        ("has part", "root"),
                        ("has part", "stem")]),

            ("Animal", [("has part", "head"),
                        ("has part", "leg")])
        ]

    Parameters
    ----------
    file_path : str
        Path to the Excel file.

    sheet_name : str or int
        Excel sheet name or sheet index.

    index_column : int or str
        Column containing the merged cells.

    key_column : str
        Column containing the key.

    value_column : str
        Column containing the value.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by the merged-cell values, with one column
        containing lists of key-value pairs.
    """

    # =========================================================
    # 1. Load Excel with pandas
    # =========================================================

    df = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        header=0
    )

    # =========================================================
    # 2. Load workbook with openpyxl
    #
    #    pandas does not preserve merged-cell values in the
    #    rows covered by the merge.
    # =========================================================

    wb = load_workbook(
        file_path,
        data_only=True
    )

    # Get the worksheet
    if isinstance(sheet_name, int):
        ws = wb.worksheets[sheet_name]
    else:
        ws = wb[sheet_name]

    # =========================================================
    # 3. Determine the index column
    # =========================================================

    if isinstance(index_column, int):
        index_column_name = df.columns[index_column]
        excel_index_column = index_column + 1
    else:
        index_column_name = index_column
        excel_index_column = list(df.columns).index(index_column) + 1

    # =========================================================
    # 4. Fill merged cells
    # =========================================================

    for merged_range in ws.merged_cells.ranges:

        min_col, min_row, max_col, max_row = merged_range.bounds

        # Only process merged cells in the index column
        if min_col != excel_index_column:
            continue

        # Value is stored in the top-left cell of the merge
        merged_value = ws.cell(
            min_row,
            min_col
        ).value

        # Fill all rows covered by the merged cell
        for row in range(min_row, max_row + 1):

            # Convert Excel row to pandas row
            pandas_row = row - 2

            if 0 <= pandas_row < len(df):
                df.iloc[
                    pandas_row,
                    excel_index_column - 1
                ] = merged_value

    # =========================================================
    # 5. Forward-fill any remaining empty index cells
    #
    #    This handles cases where cells are visually grouped
    #    but are not technically merged.
    # =========================================================

    df[index_column_name] = (
        df[index_column_name]
        .ffill()
    )

    # =========================================================
    # 6. Remove rows without key/value
    # =========================================================

    df = df.dropna(
        subset=[key_column, value_column]
    )
    df[value_column] = df[value_column].map(
        lambda x: str(x).lower() if isinstance(x, bool) else str(x)
    )

    # =========================================================
    # 7. Convert key-value columns to tuples
    # =========================================================

    df["_key_value"] = list(
        zip(
            df[key_column],
            df[value_column]
        )
    )

    # =========================================================
    # 8. Group information units by the merged-cell index
    # =========================================================

    result = (
        df.groupby(index_column_name)["_key_value"]
        .apply(list)
        .to_frame(name="information_units")
    )

    # =========================================================
    # 9. Return DataFrame
    # =========================================================

    return result


# =============================================================
# Example usage
# =============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
    description="Evaluation information units from definitions."
)
    parser.add_argument(
        "--model_name",
        type=str,
        choices=["Phi4", "Qwen3", "gemma4"],
        default="Qwen3",
        help="Model to use.",
    )
    args = parser.parse_args()

    file_path = "data/example.xlsx"

    ground_truth = load_excel_as_information_units(
        file_path=file_path,
        sheet_name="RAG evalutation dataset",
        index_column=1,
        key_column="key",
        value_column="value"
    )

    llm = load_excel_as_information_units(
        file_path=file_path,
        sheet_name=args.model_name,
        index_column=0,
        key_column="information unit",
        value_column="value"
    )

    # --------------------------------------------------------
    # Evaluate every index
    # --------------------------------------------------------

    for tau in [0.8]:
        results = []
        evaluator = InformationUnitEvaluator(
                model_name="sentence-transformers/sentence-t5-xxl",
                threshold=tau
            )
        
        for index in tqdm(ground_truth.index):

            # Information units from A
            A = ground_truth.loc[index]

            # Check whether the same index exists in B
            if index in llm.index:
                B = llm.loc[index]

                # Calculate score
                scoring_score_r = evaluator.scoring_set_compare(A.iloc[0], B.iloc[0])["matched_count"] / len(A.iloc[0])
                scoring_score_p = evaluator.scoring_set_compare(B.iloc[0], A.iloc[0])["matched_count"] / len(B.iloc[0])

                exist_match_r = evaluator.existence_set_compare(A.iloc[0], B.iloc[0])["matched_count"]
                exist_match_p = evaluator.existence_set_compare(B.iloc[0], A.iloc[0])["matched_count"]
                exist_score_r = exist_match_r / len(A.iloc[0])
                exist_score_p = exist_match_p / len(B.iloc[0])

                status = "matched"

            else:
                # No corresponding index in B
                scoring_score_p = 0
                scoring_score_r = 0
                exist_score_p = 0
                exist_score_r = 0
                status = "missing_in_B"

            # Save result
            results.append({
                "index": index,
                "scoring_precision": scoring_score_p,
                "scoring_recall": scoring_score_r,
                "exist_precision": exist_score_p,
                "exist_recall": exist_score_r,
                "status": status
            })

        # --------------------------------------------------------
        # Convert results to DataFrame
        # --------------------------------------------------------

        results_df = pd.DataFrame(results)

        # --------------------------------------------------------
        # Save scores
        # --------------------------------------------------------
        output_file= f"trash_test/evaluation_scores_1_n_{args.model_name}_threshold_{tau}.csv"
        results_df.to_csv(
            output_file,
            index=False
        )

        # --------------------------------------------------------
        # Calculate average score
        # --------------------------------------------------------

        average_score_p = results_df["exist_precision"].mean()
        average_score_r = results_df["exist_recall"].mean()
        average_macro_f1 = 2.0 * average_score_p * average_score_r / (average_score_r + average_score_p)

        print(f"\nEvaluation results (p, r, f1) with existence mapping {tau}:")
        print(f"{average_score_p:.4f}, {average_score_r:.4f}, {average_macro_f1:.4f}")

        average_score_p = results_df["scoring_precision"].mean()
        average_score_r = results_df["scoring_recall"].mean()
        average_macro_f1 = 2.0 * average_score_p * average_score_r / (average_score_r + average_score_p)

        # --------------------------------------------------------
        # Print results
        # --------------------------------------------------------

        print(f"\nEvaluation results (p, r, f1) with 1-1 scoring mapping {tau}:")
        print(f"{average_score_p:.4f}, {average_score_r:.4f}, {average_macro_f1:.4f}")

