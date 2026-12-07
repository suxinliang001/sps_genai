import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from app.llm_common import completion_mask, leave_one_out_advantages, trajectory_log_probs
from app.rl_format import format_passes, format_reward


def test_reward_rejects_empty_and_trivial_output():
    assert format_reward("") == 0
    assert not format_passes(".")
    assert not format_passes("Yes.")
    assert format_passes("Sure, here is an answer.")
    assert format_reward("Sure, here is an answer.") == 1.0
    assert not format_passes("Sure, this is\nan answer.")
    assert not format_passes("sure, here is an answer.")
    assert not format_passes("This is an answer.")
    assert format_reward("Sure! Here is an answer.") == pytest.approx(0.7)
    assert format_reward("Sure, ") == pytest.approx(0.5)


def test_eos_is_an_action_but_padding_after_it_is_not():
    tokens = torch.tensor([[3, 9, 9, 9], [1, 2, 3, 4], [9, 9, 9, 9]])
    assert completion_mask(tokens, 9).tolist() == [[True, True, False, False], [True]*4, [True, False, False, False]]


def test_group_baseline_does_not_mix_prompts():
    returns = torch.tensor([1.0, 0.0, 10.0, 8.0])
    assert leave_one_out_advantages(returns, 2).tolist() == [1.0, -1.0, 2.0, -2.0]
    assert leave_one_out_advantages(torch.ones(4), 4).tolist() == [0.0]*4
    with pytest.raises(ValueError):
        leave_one_out_advantages(returns, 3)


def test_replayed_actions_match_generation_policy_despite_left_padding():
    torch.manual_seed(7)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=13, n_positions=32, n_embd=16, n_layer=1, n_head=2,
        bos_token_id=12, eos_token_id=12, pad_token_id=12,
        attn_pdrop=0, resid_pdrop=0, embd_pdrop=0,
    )).eval()
    encoded = {"input_ids": torch.tensor([[12, 2, 3], [1, 2, 3]]),
               "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])}
    generated = model.generate(
        **encoded, max_new_tokens=4, do_sample=True, top_k=0, top_p=1.0,
        return_dict_in_generate=True, output_scores=True,
    )
    responses = generated.sequences[:, 3:]
    mask = completion_mask(responses, 12)
    actual = trajectory_log_probs(model, encoded, generated.sequences, responses, mask)
    expected_tokens = torch.stack(generated.scores, dim=1).log_softmax(-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    expected = (expected_tokens * mask).sum(1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    loss = -(leave_one_out_advantages(torch.tensor([1., 0.]), 2) * actual).mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
