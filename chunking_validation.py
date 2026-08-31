from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class InformationUnitEvaluator:

    def __init__(
        self,
        model_name="sentence-transformers/all-mpnet-base-v2",
        threshold=0.7
    ):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold

    # ---------------------------------------------------------
    # Cosine similarity
    # ---------------------------------------------------------

    def _cosine_similarity(self, text1, text2):
        embeddings = self.model.encode(
            [text1, text2],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return float(
            cosine_similarity(
                embeddings[0].reshape(1, -1),
                embeddings[1].reshape(1, -1)
            )[0][0]
        )

    # ---------------------------------------------------------
    # Information Unit Comparison
    # ---------------------------------------------------------

    def unit_compare(self, k1, v1, k2, v2):

        # Concatenate key and value
        s1 = f"{k1} {v1}"
        s2 = f"{k2} {v2}"

        # Semantic similarity
        s_sem = self._cosine_similarity(s1, s2)

        # Key similarity
        s_k = self._cosine_similarity(k1, k2)

        # Value similarity
        s_v = self._cosine_similarity(v1, v2)

        # Representational similarity
        s_repr = (s_k + s_v) / 2

        # Decision
        if s_sem < self.threshold:
            decision = 0
        elif s_repr >= self.threshold:
            decision = 1
        else:
            decision = 0.5


        scoring = decision

        return {
            "s_sem": s_sem,
            "s_k": s_k,
            "s_v": s_v,
            "s_repr": s_repr,
            "decision": decision,
            "scoring": scoring,
        }

    # ---------------------------------------------------------
    # JSON Object Comparison
    # ---------------------------------------------------------

    def json_compare(self, A, B):

        # C <- copy(B)
        #
        # C is a list of unmatched information units.
        C = B.copy()

        # cnt <- 0
        cnt = 0

        matches = []
        comparisons = []

        # For each (k1, v1) in A
        for k1, v1 in A:

            selected_index = None
            selected_score = 0
            selected_result = None

            # For each (k2, v2) in C
            for index, (k2, v2) in enumerate(C):

                result = self.unit_compare(k1, v1, k2, v2)

                comparisons.append({
                    "key_A": k1,
                    "value_A": v1,
                    "key_B": k2,
                    "value_B": v2,
                    **result
                })

                decision = result["decision"]
                scoring = result["scoring"]

                # Select the best equivalent unit
                if (decision == 1 and scoring > selected_score):
                    selected_index = index
                    selected_score = scoring
                    selected_result = result

            # If a match was found
            if (selected_index is not None and selected_score >= self.threshold):
                # Delete the selected unit from C
                selected_key, selected_value = C.pop(selected_index)

                # Increase count
                cnt += 1

                matches.append({
                    "key_A": k1,
                    "value_A": v1,
                    "key_B": selected_key,
                    "value_B": selected_value,
                    **selected_result
                })

        # -----------------------------------------------------
        # Final score
        # -----------------------------------------------------

        if len(A) == 0:
            final_score = 0.0
        else:
            final_score = cnt / len(A)

        return {
            "score": final_score,
            "matched_count": cnt,
            "total_A": len(A),
            "unmatched_A": len(A) - cnt,
            "matches": matches,
            "remaining_B": C,
            "comparisons": comparisons
        }


# =============================================================
# Example
# =============================================================

if __name__ == "__main__":

    evaluator = InformationUnitEvaluator(
        model_name="sentence-transformers/sentence-t5-xxl",
        threshold=0.7
    )

    # JSON-like information units
    A = [
        ("has part", "leaf"),
        ("has part", "root")
    ]

    B = [
        ("contains", "foliage"),
        ("contains", "root")
    ]

    result = evaluator.json_compare(A, B)

    print("\nFinal score:")
    print(result["score"])

    print("\nMatched count:")
    print(result["matched_count"])

    print("\nMatches:")

    for match in result["matches"]:

        print(
            f"{match['key_A']} : {match['value_A']}"
            f"  <->  "
            f"{match['key_B']} : {match['value_B']}"
        )

        print(
            f"  Semantic similarity: "
            f"{match['s_sem']:.4f}"
        )

        print(
            f"  Key similarity:      "
            f"{match['s_k']:.4f}"
        )

        print(
            f"  Value similarity:    "
            f"{match['s_v']:.4f}"
        )

        print(
            f"  Representation:      "
            f"{match['s_repr']:.4f}"
        )

        print(
            f"  Decision:             "
            f"{match['decision']}"
        )

        print()

    print("Remaining B:")
    print(result["remaining_B"])