from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linear_sum_assignment
import numpy as np

def max_weight_bipartite_matching_flexible(weight_matrix):
    """
    Minimum-Cost Bipartite Matching 
    - Not perfect (not full pair compulsory)
    - Different size of bipartite
    - Allow negative weight
    """
    W = np.array(weight_matrix, dtype=float)
    n, m = W.shape
    
    # Adding dummy nodes to allow to nopairing 
    dummy_cols = np.zeros((n, n))
    W_extended = np.hstack((W, dummy_cols))
    
    # Use Hungarian (in SciPy) for maximize weighted sum
    row_ind, col_ind = linear_sum_assignment(W_extended, maximize=True)
    
    # Filter true and meaningful pair
    valid_matches = []
    total_weight = 0
    
    for r, c in zip(row_ind, col_ind):
        if c < m and W[r, c] > 0:  # remove dummy node and negative weighted edges
            valid_matches.append((r, c))
            total_weight += W[r, c]
                
    return valid_matches, total_weight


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


        scoring = s_sem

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
    def scoring_set_compare(self, A, B):
        weighted_matrix = np.zeros((len(A), len(B)))

        # For each (k1, v1) in A
        for idx, (k1, v1) in enumerate(A):
            # For each (k2, v2) in C
            for index, (k2, v2) in enumerate(B):
                result = self.unit_compare(k1, v1, k2, v2)
                weighted_matrix[idx][index] = result["scoring"]

        # Remove undesire value based on threshold
        weighted_matrix[weighted_matrix < self.threshold] = 0

        valid_matches, total_weight = max_weight_bipartite_matching_flexible(weighted_matrix)

        # -----------------------------------------------------
        # Final score
        # -----------------------------------------------------

        return {
            "matched_count": total_weight,
            "matches": valid_matches,
            "weighted_score": weighted_matrix
        }

    def existence_set_compare(self, A, B):
        weighted_matrix = np.zeros((len(A), len(B)))
        
        # For each (k1, v1) in A
        for idx, (k1, v1) in enumerate(A):
            # For each (k2, v2) in C
            for index, (k2, v2) in enumerate(B):
                result = self.unit_compare(k1, v1, k2, v2)
                weighted_matrix[idx][index] = result["scoring"]

        # turn to binary scoring
        weighted_matrix[weighted_matrix < self.threshold] = 0
        weighted_matrix[weighted_matrix >= self.threshold] = 1

        valid_matches, total_weight = max_weight_bipartite_matching_flexible(weighted_matrix)

        # -----------------------------------------------------
        # Final score
        # -----------------------------------------------------

        return {
            "matched_count": total_weight,
            "matches": valid_matches,
            "weighted_score": weighted_matrix
        }

# =============================================================
# Example
# =============================================================

if __name__ == "__main__":

    evaluator = InformationUnitEvaluator(
        model_name="sentence-transformers/sentence-t5-xxl",
        threshold=0.0
    )

    # JSON-like information units
    # A = [
    #     ("is", "preservation process"),
    #     ("method", "cooling and storage at low temperature or freezing"),
    #     ("purpose",	"prevent microbial or enzymatic spoilage")
    # ]

    # B = [
    #     ("preservation_method",	"cooling and storage at low temperature"),
    #     ("chilling_temperature", "0-5°C (32 to 41°F)"),
    #     ("freezing_temperature", "-18°C (0°F)"),
    #     ("purpose",	"to prevent or retard microbial or enzymatic spoilage")
    # ]

    A = [("main_topic",	"seed"),
        ("plant", "water chestnut plant"),
        ("scientific_name", "Eleocharis dulcis")]
    
    B = [("is", "seed"),
         ("derive from", "water chestnut (eleocharis dulcis)")
	]

    # A = [
    #     ("main_topic", "fiddlehead fern"),
    #     ("component", "frond"),
    #     ("condition", "furled"),
    #     ("age", "young"),
    # ]

    # B = [
    #     ("is", "frond"),
    #     ("has characteristic", "furled"),
    #     ("derive from", "(young) fiddlehead fern")
    # ]

    # A = [("is", "plant"),
    #     ("has characteristic", "herbaceous"),
    #     ("has characteristic", "woody"),
    #     ("has characteristic", "perennial"),
    #     ("in taxon", "dandelion (Asteraceae)")]
    # B = [("common_name", "Common chicory"),
    #     ("scientific_name", "Cichorium intybus"),
    #     ("plant_description", "somewhat woody, perennial herbaceous plant"),
    #     ("family", "Asteraceae"),
    #     ("flower_colors", "usually bright blue, rarely white or pink")]

    result = evaluator.existence_set_compare(A, B)


    print("\nMatched count:")
    print(result["matched_count"])
    print(result["matches"])
    print(result["weighted_score"])

    result = evaluator.scoring_set_compare(A, B)
   
    print("\nMatched count:")
    print(result["matched_count"])
    print(result["matches"])
    print(result["weighted_score"])

   
