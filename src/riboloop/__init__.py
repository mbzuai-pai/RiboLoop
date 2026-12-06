"""RiboLoop: K-elastic recurrent transformer for ncRNA representation learning."""

from __future__ import annotations

__version__ = "0.1.0"

from .configuration_riboloop import RiboLoopConfig  # noqa: E402
from .constants import (  # noqa: E402
    ACGU_IDS,
    BASE_IDS,
    CLS_IDX,
    EOS_IDX,
    MASK_IDX,
    PAD_IDX,
    TOKEN_TO_ID,
    UNK_IDX,
    VOCAB,
)
from .embeddings import (  # noqa: E402
    RiboLoopEmbeddingOutput,
    build_nucleotide_mask,
    extract_embeddings,
    mean_pool_embeddings,
)
from .modeling_fixed_sandwich import (  # noqa: E402
    FixedSandwichConfig,
    FixedSandwichForMaskedLM,
    FixedSandwichModel,
)
from .modeling_riboloop import (  # noqa: E402
    RiboLoopForMaskedLM,
    RiboLoopModel,
    RiboLoopOutput,
    RiboLoopPreTrainedModel,
)
from .tokenization_riboloop import RiboLoopTokenizer  # noqa: E402

__all__ = [
    "__version__",
    "VOCAB",
    "TOKEN_TO_ID",
    "PAD_IDX",
    "CLS_IDX",
    "EOS_IDX",
    "MASK_IDX",
    "UNK_IDX",
    "BASE_IDS",
    "ACGU_IDS",
    "RiboLoopEmbeddingOutput",
    "build_nucleotide_mask",
    "mean_pool_embeddings",
    "extract_embeddings",
    "RiboLoopTokenizer",
    "RiboLoopConfig",
    "RiboLoopModel",
    "RiboLoopForMaskedLM",
    "RiboLoopOutput",
    "RiboLoopPreTrainedModel",
    "FixedSandwichConfig",
    "FixedSandwichModel",
    "FixedSandwichForMaskedLM",
]
