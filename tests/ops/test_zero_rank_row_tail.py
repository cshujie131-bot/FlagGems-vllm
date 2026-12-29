# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.mark.zero_rank_row_tail
@pytest.mark.parametrize("valid", [0, 1, 7, 8])
def test_zero_packet_tail(valid):
    from flaggems_vllm import zero_rank_row_tail

    packet = torch.full((8, 8, 3, 32), 7, dtype=torch.int32, device="cuda")
    assert zero_rank_row_tail(packet, valid) is packet
    assert bool((packet[:, :valid] == 7).all())
    assert bool((packet[:, valid:] == 0).all())
    with pytest.raises(ValueError):
        zero_rank_row_tail(packet, 9)
