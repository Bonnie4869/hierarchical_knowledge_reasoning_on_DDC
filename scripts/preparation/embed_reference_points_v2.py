# embed_reference_points.py
"""
Convert term-weight dictionaries in category_*.pkl files into three separate numeric vector matrices.
Supported embedding models: Word2Vec (bin/txt), GloVe (txt), FastText (bin/vec)
Outputs:
  - L1_reference.npy: Semantic L1 reference vectors (N, d)，N = the total number of DDC categories
  - L2_reference.npy: Semantic L2 reference vectors (N, d)
  - L3_reference.npy: Semantic L3 reference vectors (N, d)
  - reference_metadata.pkl: Category metadata (name, ddc_level)
  - reference_bows.pkl: Structured bags of words (for WMD/Sinkhorn)
      item = {"name", "ddc_level", "semantic": {1: L1 bag of words, 2: L2 bag of words, 3: L3 bag of words}}
      Convention: ddc_level in {1,2,3} denotes DDC levels DL1/DL2/DL3 (label granularity).
            semantic keys 1/2/3 denote semantic feature layers L1 (nouns), L2 (noun pairs), and L3 (triples).
            The classification and semantic layer axes are independent; do not confuse them.
"""

import os
import pickle
import numpy as np
import time
from typing import Dict, Union, Tuple, List, Optional

# ===== Configuration =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ZSL_DIR = os.path.join(BASE_DIR, "ZSL")

# ===== Embedding model configuration =====
# Use FastText .vec text format (recommended in the original configuration).
EMBEDDING_PATH = os.path.join(BASE_DIR, "wiki-news-300d-1M-subword.vec")
EMBEDDING_FORMAT = (
    "fasttext_vec"  # fasttext_vec, fasttext_bin, word2vec_bin, word2vec_txt, glove_txt
)

# ===== Input and output paths =====
LEVEL1_DIR = os.path.join(ZSL_DIR, "Category_features", "DDC", "level1")
LEVEL2_DIR = os.path.join(ZSL_DIR, "Category_features", "DDC", "level2")
LEVEL3_DIR = os.path.join(ZSL_DIR, "Category_features", "DDC", "level3")

OUTPUT_DIR = os.path.join(ZSL_DIR, "Reference_embeddings_v2")
L1_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "L1_reference.npy")
L2_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "L2_reference.npy")
L3_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "L3_reference.npy")
OUTPUT_META_PATH = os.path.join(OUTPUT_DIR, "reference_metadata.pkl")
OUTPUT_BOW_PATH = os.path.join(OUTPUT_DIR, "reference_bows.pkl")  # Path for saving bags of words


# ============================================================
# Part 1: Load word embeddings in different formats
# ============================================================


def load_embeddings(model_path: str, format_type: str):
    """
    Load the word embedding model
    Supported formats: fasttext_vec, fasttext_bin, word2vec_bin, word2vec_txt, glove_txt
    Returns: (model_data, format_type, vector_dim)
    """
    print(f"Loading word embeddings: {model_path}")
    print(f"Format: {format_type}")
    start_time = time.time()

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Embedding file not found: {model_path}")

    if format_type == "fasttext_vec":
        word_vectors, vector_dim = load_fasttext_vec(model_path)
        print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")
        return word_vectors, format_type, vector_dim

    elif format_type == "fasttext_bin":
        model, vector_dim = load_fasttext_bin(model_path)
        print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")
        return model, format_type, vector_dim

    elif format_type == "word2vec_bin":
        model, vector_dim = load_word2vec_bin(model_path)
        print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")
        return model, format_type, vector_dim

    elif format_type == "word2vec_txt":
        model, vector_dim = load_word2vec_txt(model_path)
        print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")
        return model, format_type, vector_dim

    elif format_type == "glove_txt":
        word_vectors, vector_dim = load_glove_txt(model_path)
        print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")
        return word_vectors, format_type, vector_dim

    else:
        raise ValueError(f"Unsupported format: {format_type}")


def load_fasttext_vec(vec_path: str):
    """
    Load FastText .vec text format
    Format: First line: "vocabulary_size dimension"; subsequent lines: "word space-separated_vector".
    Returns: (word_vectors_dict, vector_dim)
    """
    print("Loading FastText .vec format...")
    word_vectors = {}
    vector_dim = None
    start_time = time.time()

    with open(vec_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
        parts = first_line.split()

        if len(parts) == 2:
            vocab_size = int(parts[0])
            vector_dim = int(parts[1])
            print(f"  Vocabulary size: {vocab_size}, dimension: {vector_dim}")
        else:
            f.seek(0)
            vector_dim = None

        count = 0
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            word = parts[0]
            if vector_dim is None:
                vector_dim = len(parts) - 1
                print(f"  Automatically detected dimension: {vector_dim}")

            try:
                vec = np.array(
                    [float(x) for x in parts[1 : vector_dim + 1]], dtype=np.float32
                )
                if len(vec) == vector_dim:
                    word_vectors[word] = vec
                    count += 1
            except ValueError:
                continue

            if count % 100000 == 0:
                print(f"  Loaded {count} word vectors...")

    print(f"[OK] Loaded {len(word_vectors)} word vectors")
    print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")

    return word_vectors, vector_dim


def load_fasttext_bin(bin_path: str):
    """
    Load FastText .bin binary format
    Returns: (model, vector_dim)
    """
    print("Loading FastText .bin format...")
    try:
        import fasttext

        model = fasttext.load_model(bin_path)
        vector_dim = model.get_dimension()
        print(f"[OK] Loaded using fasttext; dimension: {vector_dim}")
        return model, vector_dim
    except:
        try:
            from gensim.models.fasttext import FastText as GensimFastText

            model = GensimFastText.load_fasttext_format(bin_path)
            vector_dim = model.wv.vector_size
            print(f"[OK] Loaded using gensim; dimension: {vector_dim}")
            return model, vector_dim
        except Exception as e:
            raise ImportError(f"Could not load .bin: {e}\nPlease install: pip install fasttext")


def load_word2vec_bin(bin_path: str):
    """Load Word2Vec .bin binary format (GoogleNews)"""
    print("Loading Word2Vec .bin format...")
    from gensim.models import KeyedVectors

    model = KeyedVectors.load_word2vec_format(bin_path, binary=True)
    vector_dim = model.vector_size
    print(f"[OK] Loaded; vocabulary size: {len(model.key_to_index)}; dimension: {vector_dim}")
    return model, vector_dim


def load_word2vec_txt(txt_path: str):
    """Load Word2Vec .txt text format"""
    print("Loading Word2Vec .txt format...")
    from gensim.models import KeyedVectors

    model = KeyedVectors.load_word2vec_format(txt_path, binary=False)
    vector_dim = model.vector_size
    print(f"[OK] Loaded; vocabulary size: {len(model.key_to_index)}; dimension: {vector_dim}")
    return model, vector_dim


def load_glove_txt(txt_path: str):
    """
    Load GloVe .txt format
    Format: Each line: "word space-separated_vector".
    Returns: (word_vectors_dict, vector_dim)
    """
    print("Loading GloVe .txt format...")
    word_vectors = {}
    vector_dim = None
    start_time = time.time()

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            word = parts[0]
            if vector_dim is None:
                vector_dim = len(parts) - 1
                print(f"  Detected dimension: {vector_dim}")

            try:
                vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                if len(vec) == vector_dim:
                    word_vectors[word] = vec
            except ValueError:
                continue

    print(f"[OK] Loaded {len(word_vectors)} word vectors")
    print(f"   Elapsed time: {time.time() - start_time:.2f} seconds")
    return word_vectors, vector_dim


# ============================================================
# Part 2: Unified interface for retrieving word vectors
# ============================================================


class EmbeddingWrapper:
    """Unified word vector retrieval interface"""

    def __init__(self, model_data, format_type: str, vector_dim: int):
        self.model_data = model_data
        self.format_type = format_type
        self.vector_dim = vector_dim
        self._cache = {}  # Cache previously retrieved word vectors

    def get_vector(self, word: str) -> np.ndarray:
        """Retrieve a word vector with fallback lookups."""
        # Check the cache
        if word in self._cache:
            return self._cache[word]

        word_lower = word.lower()
        if word_lower in self._cache:
            vec = self._cache[word_lower]
            self._cache[word] = vec
            return vec

        vec = self._get_vector_impl(word)
        self._cache[word] = vec
        return vec

    def _get_vector_impl(self, word: str) -> np.ndarray:
        """Underlying vector retrieval implementation"""
        # 1. Look up the original word
        vec = self._raw_get(word)
        if vec is not None and np.linalg.norm(vec) > 0:
            return vec

        # 2. Try lowercase
        vec = self._raw_get(word.lower())
        if vec is not None and np.linalg.norm(vec) > 0:
            return vec

        # 3. Try initial capitalization
        vec = self._raw_get(word.capitalize())
        if vec is not None and np.linalg.norm(vec) > 0:
            return vec

        # 4. Return a zero vector if no vector is found
        return np.zeros(self.vector_dim)

    def _raw_get(self, word: str) -> Optional[np.ndarray]:
        """Retrieve a vector from the underlying model"""
        if self.format_type in ["fasttext_vec", "glove_txt"]:
            # Dictionary backend
            return self.model_data.get(word)

        elif self.format_type == "fasttext_bin":
            # fasttext library
            try:
                return self.model_data.get_word_vector(word)
            except:
                return None

        elif self.format_type in ["word2vec_bin", "word2vec_txt"]:
            # gensim KeyedVectors
            try:
                return self.model_data[word]
            except:
                return None

        return None

    def get_vector_for_term(self, term: Union[str, Tuple[str, ...]]) -> np.ndarray:
        """Retrieve a word or phrase vector (average vectors for tuple components)."""
        if isinstance(term, str):
            return self.get_vector(term)
        elif isinstance(term, tuple):
            vectors = [self.get_vector(w) for w in term]
            valid_vecs = [v for v in vectors if np.linalg.norm(v) > 0]
            if valid_vecs:
                return np.mean(valid_vecs, axis=0)
            else:
                return np.zeros(self.vector_dim)
        else:
            return np.zeros(self.vector_dim)


# ============================================================
# Part 3: Convert category features
# ============================================================


def load_category_files(directory: str) -> Dict[str, Dict]:
    """Load all category_*.pkl files in the directory"""
    categories = {}

    if not os.path.exists(directory):
        print(f"Warning: directory does not exist: {directory}")
        return categories

    for filename in os.listdir(directory):
        if filename.startswith("category_") and filename.endswith(".pkl"):
            filepath = os.path.join(directory, filename)
            with open(filepath, "rb") as f:
                data = pickle.load(f)
            category_name = filename[len("category_") : -len(".pkl")]
            categories[category_name] = data

    return categories


def extract_bow_from_category(
    category_data: Dict,
) -> Dict[int, Dict[Union[str, Tuple[str, ...]], float]]:
    """
    Extract structured bags of words by semantic layer from category_data for WMD/Sinkhorn.

    DLk denotes a DDC classification level; L1/L2/L3 denote semantic feature layers.
    These axes are independent. This function returns three semantic bags for one DDC category.

    Returns: {
        1: {word(str): weight, ...},              # L1 semantic layer: nouns
        2: {(word_a, word_b): weight, ...},        # L2 semantic layer: noun pairs (preserve tuple keys)
        3: {(word_a, word_b, word_c): weight, ...} # L3 semantic layer: triples (preserve tuple keys)
    }
    - Do not join L2/L3 tuples into strings using "||". Preserve their structure;
      EmbeddingWrapper.get_vector_for_term averages component vectors. The query side
      uses the same structure to avoid inconsistencies in string joining and parsing.
    - Retain normalized category_features weights (approximately summing to 1 per semantic layer).
    """
    semantic_bows: Dict[int, Dict[Union[str, Tuple[str, ...]], float]] = {1: {}, 2: {}, 3: {}}
    features_map = category_data.get("category_features", {})
    for level in (1, 2, 3):
        for term, weight in features_map.get(level, {}).items():
            # Preserve string keys for L1 and tuple keys for L2/L3.
            if isinstance(term, (str, tuple)):
                semantic_bows[level][term] = float(weight)
    return semantic_bows


def category_to_three_vectors(
    category_data: Dict, embed_wrapper: EmbeddingWrapper
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert category_data into three separate vectors
    Returns: (L1_vector, L2_vector, L3_vector)
    """
    vector_dim = embed_wrapper.vector_dim
    L1_vector = np.zeros(vector_dim)
    L2_vector = np.zeros(vector_dim)
    L3_vector = np.zeros(vector_dim)

    # Level 1: Individual words
    for term, weight in category_data["category_features"].get(1, {}).items():
        vec = embed_wrapper.get_vector_for_term(term)
        L1_vector += vec * weight

    # Level 2: Word pairs
    for term, weight in category_data["category_features"].get(2, {}).items():
        vec = embed_wrapper.get_vector_for_term(term)
        L2_vector += vec * weight

    # Level 3: Triples
    for term, weight in category_data["category_features"].get(3, {}).items():
        vec = embed_wrapper.get_vector_for_term(term)
        L3_vector += vec * weight

    return L1_vector, L2_vector, L3_vector


def build_reference_embeddings(embed_wrapper: EmbeddingWrapper) -> tuple:
    """
    Build reference vectors for all categories
    Returns: (L1_matrix, L2_matrix, L3_matrix, metadata, bows)
    """
    print("\n" + "=" * 60)
    print("Building reference embeddings (three matrices and bags of words)")
    print(f"Vector dimension: {embed_wrapper.vector_dim}")
    print("=" * 60)

    # 1. Load all category files
    print("\n[1/4] Loading category files...")
    level1_cats = load_category_files(LEVEL1_DIR)
    level2_cats = load_category_files(LEVEL2_DIR)
    level3_cats = load_category_files(LEVEL3_DIR)

    print(f"  Level 1: {len(level1_cats)} categories")
    print(f"  Level 2: {len(level2_cats)} categories")
    print(f"  Level 3: {len(level3_cats)} categories")

    # 2. Merge all categories
    print("\n[2/4] Merging category lists...")
    all_categories = []
    all_metadata = []

    # Here 1/2/3 denote DDC levels DL1/DL2/DL3, not semantic layers L1/L2/L3.
    # Use ddc_level to distinguish them from semantic bag keys 1/2/3.
    for cat_name in sorted(level1_cats.keys()):
        all_categories.append((cat_name, level1_cats[cat_name], 1))
        all_metadata.append({"name": cat_name, "ddc_level": 1})

    for cat_name in sorted(level2_cats.keys()):
        all_categories.append((cat_name, level2_cats[cat_name], 2))
        all_metadata.append({"name": cat_name, "ddc_level": 2})

    for cat_name in sorted(level3_cats.keys()):
        all_categories.append((cat_name, level3_cats[cat_name], 3))
        all_metadata.append({"name": cat_name, "ddc_level": 3})

    print(f"  Total reference points: {len(all_categories)}")

    # 3. Convert vectors and extract bags of words
    print("\n[3/4] Converting category features into three vectors and extracting bags of words...")
    L1_list = []
    L2_list = []
    L3_list = []
    all_bows = []  # Store a bag of words for each category

    total = len(all_categories)
    for i, (cat_name, data, ddc_level) in enumerate(all_categories):
        # Generate three vectors
        L1_vec, L2_vec, L3_vec = category_to_three_vectors(data, embed_wrapper)
        L1_list.append(L1_vec)
        L2_list.append(L2_vec)
        L3_list.append(L3_vec)

        # Use self-describing bag entries rather than relying on implicit metadata ordering.
        #    Inner semantic map: {1: noun bag, 2: noun-pair bag, 3: triple bag}
        semantic = extract_bow_from_category(data)
        bow_item = {"name": cat_name, "ddc_level": ddc_level, "semantic": semantic}
        all_bows.append(bow_item)

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{total} categories")

    print(f"  Completed processing {total} categories")

    # 4. Stack the matrices
    print("\n[4/4] Stacking vectors into matrices...")
    L1_matrix = np.vstack(L1_list)
    L2_matrix = np.vstack(L2_list)
    L3_matrix = np.vstack(L3_list)

    print(f"  L1 matrix shape: {L1_matrix.shape}")
    print(f"  L2 matrix shape: {L2_matrix.shape}")
    print(f"  L3 matrix shape: {L3_matrix.shape}")
    print(f"  Number of bags of words: {len(all_bows)}")

    return L1_matrix, L2_matrix, L3_matrix, all_metadata, all_bows


def save_reference_embeddings(
    L1: np.ndarray, L2: np.ndarray, L3: np.ndarray, metadata: list, bows: list
):
    """Save the three reference matrices, metadata, and bags of words"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save the three matrices
    np.save(L1_OUTPUT_PATH, L1)
    np.save(L2_OUTPUT_PATH, L2)
    np.save(L3_OUTPUT_PATH, L3)

    print(f"\n[OK] L1 reference vectors saved to: {L1_OUTPUT_PATH}")
    print(f"[OK] L2 reference vectors saved to: {L2_OUTPUT_PATH}")
    print(f"[OK] L3 reference vectors saved to: {L3_OUTPUT_PATH}")

    # Save metadata
    with open(OUTPUT_META_PATH, "wb") as f:
        pickle.dump(metadata, f)
    print(f"[OK] Metadata saved to: {OUTPUT_META_PATH}")

    # Save bags of words
    with open(OUTPUT_BOW_PATH, "wb") as f:
        pickle.dump(bows, f)
    print(f"[OK] Bags of words saved to: {OUTPUT_BOW_PATH}")


# ============================================================
# Part 4: Main entry point and loading functions
# ============================================================


def main():
    """Main entry point"""
    start_time = time.time()

    try:
        # 1. Load the word embedding model
        model_data, format_type, vector_dim = load_embeddings(
            EMBEDDING_PATH, EMBEDDING_FORMAT
        )
        print(f"Vector dimension: {vector_dim}")

        # 2. Create the embedding wrapper
        embed_wrapper = EmbeddingWrapper(model_data, format_type, vector_dim)

        # 3. Build reference vectors and bags of words
        L1, L2, L3, metadata, bows = build_reference_embeddings(embed_wrapper)

        # 4. Save results
        save_reference_embeddings(L1, L2, L3, metadata, bows)

        # 5. Print statistics
        elapsed = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"[OK] All tasks completed!")
        print(f"   Total elapsed time: {elapsed:.2f} seconds")
        print(f"   Total reference points: {len(metadata)}")
        print(f"   Vector dimension: {vector_dim}")
        print(f"   Number of bags of words: {len(bows)}")
        print(f"   Embedding format: {EMBEDDING_FORMAT}")
        print(f"   Output directory: {OUTPUT_DIR}")
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERR] Error: {e}")
        import traceback

        traceback.print_exc()


def load_reference_embeddings():
    """Load the three saved reference matrices for evaluation."""
    if not all(
        [os.path.exists(p) for p in [L1_OUTPUT_PATH, L2_OUTPUT_PATH, L3_OUTPUT_PATH]]
    ):
        raise FileNotFoundError(
            "Reference vector files do not exist. Run embed_reference_points.py first."
        )

    L1 = np.load(L1_OUTPUT_PATH, allow_pickle=True)
    L2 = np.load(L2_OUTPUT_PATH, allow_pickle=True)
    L3 = np.load(L3_OUTPUT_PATH, allow_pickle=True)

    with open(OUTPUT_META_PATH, "rb") as f:
        metadata = pickle.load(f)

    return L1, L2, L3, metadata


def load_reference_with_bows():
    """Load reference matrices and bags of words for WMD/Sinkhorn."""
    L1, L2, L3, metadata = load_reference_embeddings()

    if not os.path.exists(OUTPUT_BOW_PATH):
        raise FileNotFoundError(f"Bag-of-words file does not exist: {OUTPUT_BOW_PATH}")

    with open(OUTPUT_BOW_PATH, "rb") as f:
        bows = pickle.load(f)

    # Bags must match the matrices and metadata one-to-one in row order.
    if len(bows) != len(metadata):
        raise ValueError(
            f"reference_bows.pkl({len(bows)} entries) and "
            f"reference_metadata.pkl({len(metadata)} entries) have different lengths"
        )

    return L1, L2, L3, metadata, bows


if __name__ == "__main__":
    main()
