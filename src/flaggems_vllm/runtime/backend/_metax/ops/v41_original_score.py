# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Short-context MQA on MetaX. Keep the single-row launch layout."""


def paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
    *,
    block_kv=None,
):
    from flaggems_vllm.ops.paged_mqa import paged_mqa_logits as score

    return score(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits,
        block_kv=block_kv,
        group_queries=False,
    )
