import torch


def pack_tool_responses(
    prompts, sample_to_indices, sequences, result_masks, *, num_samples, max_length, pad_token_id, device, attention_dtype
):
    """Restore prompt-major order and pad only after each trajectory's real end.

    An observation can contain an EOS token, and a malformed request can
    terminate without one. Only the recorded lengths distinguish padding.
    """
    shape = (len(prompts) * num_samples, max_length)
    responses = torch.full(shape, pad_token_id, dtype=torch.long)
    loss_mask = torch.zeros_like(responses)
    lengths = []
    for prompt_idx, prompt in enumerate(prompts):
        indices = sample_to_indices[prompt_idx]
        if len(indices) != num_samples:
            raise ValueError(f"Expected {num_samples} rollouts for prompt {prompt_idx}, got {len(indices)}")
        start = len(prompt)
        for idx in indices:
            mask = result_masks[idx]
            if len(sequences[idx]) - start != len(mask):
                raise ValueError(f"Response and loss mask lengths differ for rollout {idx}")
            n = min(len(mask), max_length)
            row = len(lengths)
            responses[row, :n] = torch.as_tensor(sequences[idx][start : start + n], dtype=torch.long)
            loss_mask[row, :n] = torch.as_tensor(mask if n == len(mask) else mask[:n], dtype=torch.long)
            lengths.append(n)

    attention = torch.arange(max_length, device=device) < torch.tensor(lengths, device=device).unsqueeze(1)
    return responses.to(device), loss_mask.to(device), attention.to(attention_dtype)
