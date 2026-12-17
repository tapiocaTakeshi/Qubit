"""Exact local attention, repeatable inference, and memory-saving training."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from neuroquantum_layered import (
    LocalAttention, NeuroQuantum, NeuroQuantumAI, NeuroQuantumConfig, NeuroQuantumDecoder,
    NeuroQuantumTokenizer, QBNNLayer, next_token_probabilities,
)


@pytest.fixture(autouse=True)
def deterministic_cpu_tests():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(31)
        yield
    torch.set_num_threads(threads)


def dense_reference(q, k, v, window, mask=None):
    """Independent dense definition, including completely masked query rows."""
    positions = torch.arange(q.shape[-2], device=q.device)
    distance = positions[:, None] - positions[None, :]
    allowed = (distance >= 0) & (distance < window)
    if mask is not None:
        allowed = allowed & (mask != 0)
    scores = (q @ k.transpose(-2, -1)) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~allowed, float("-inf"))
    scores = scores.masked_fill(~allowed.any(dim=-1, keepdim=True), 0)
    weights = scores.softmax(dim=-1).masked_fill(~allowed, 0)
    return weights @ v


@pytest.mark.parametrize("length,window", [(1, 1), (3, 8), (4, 4), (11, 1), (13, 4)])
@pytest.mark.parametrize("mask_kind", ["none", "square", "padding", "per_head"])
def test_local_attention_matches_dense_outputs_and_gradients(length, window, mask_kind):
    attention = LocalAttention(8, 2, attention_window=window, dropout=0).double()
    q, k, v = [torch.randn(2, 2, length, 4, dtype=torch.float64, requires_grad=True)
               for _ in range(3)]
    mask = None
    if mask_kind == "square":
        mask = torch.rand(length, length) > 0.3
        mask[0] = False
    elif mask_kind == "padding":
        mask = torch.ones(2, 1, 1, length, dtype=torch.int64)
        mask[0, ..., :2] = 0
        mask[1, ..., -2:] = 0
    elif mask_kind == "per_head":
        mask = (torch.rand(2, 2, length, length) > 0.3).float()
        mask[1, 0] = 0
    expected = dense_reference(q, k, v, window, mask)
    actual = attention._local_attention(q, k, v, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    probe = torch.randn_like(actual)
    expected_grads = torch.autograd.grad((expected * probe).sum(), (q, k, v))
    actual_grads = torch.autograd.grad((actual * probe).sum(), (q, k, v))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-9, atol=1e-10)


def test_long_attention_only_computes_bounded_windows_and_keeps_no_dense_cache():
    window = 8
    attention = LocalAttention(16, 2, attention_window=window, dropout=0).eval()
    sdpa = F.scaled_dot_product_attention
    for length in (33, 34, 35):
        with patch.object(F, "scaled_dot_product_attention", wraps=sdpa) as calls:
            attention(torch.randn(1, length, 16))
        assert len(calls.call_args_list) > 1
        for call in calls.call_args_list:
            q, k, v = call.args[:3]
            assert q.shape[-2] <= window
            assert k.shape[-2] <= 2 * window - 1
            assert v.shape[-2] == k.shape[-2]
    assert not getattr(attention, "_window_mask_cache", {})


def test_short_attention_uses_native_causal_path_without_allocating_a_mask():
    attention = LocalAttention(16, 2, attention_window=16, dropout=0).eval()
    with patch.object(F, "scaled_dot_product_attention",
                      wraps=F.scaled_dot_product_attention) as calls:
        attention(torch.randn(2, 11, 16))
    assert calls.call_count == 1
    assert calls.call_args.kwargs.get("attn_mask") is None
    assert calls.call_args.kwargs.get("is_causal") is True


@pytest.mark.parametrize("use_core", [False, True])
def test_qbnn_inference_is_independent_of_prior_requests_and_checkpoint_counter(use_core):
    layer = QBNNLayer(8, 12, use_qbnn_layered=use_core)
    if use_core:
        assert layer.use_qbnn_layered, "Install requests to exercise the EQBNN backend"
    inputs = torch.randn(2, 7, 8)
    trained_output = layer(inputs)
    layer.eval()
    first = layer(inputs)
    layer(torch.randn_like(inputs))
    layer.call_count.fill_(37)  # Simulate restoring an old serving checkpoint.
    restored = copy.deepcopy(layer)
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(first, trained_output, rtol=0, atol=0)
    torch.testing.assert_close(layer(inputs), first, rtol=0, atol=0)
    torch.testing.assert_close(restored(inputs), first, rtol=0, atol=0)
    expected_lambda = layer.lambda_min + (layer.lambda_max - layer.lambda_min) * (
        0.7 * torch.sigmoid(layer.lambda_base).item() + 0.15
    )
    assert layer.get_quantum_info()["lambda_eff"] == pytest.approx(expected_lambda)


def tiny_model(checkpointing=False, dropout=0):
    return NeuroQuantum(NeuroQuantumConfig(
        vocab_size=32, embed_dim=16, hidden_dim=24, num_heads=2,
        num_layers=2, max_seq_len=32, attention_window=4,
        dropout=dropout, gradient_checkpointing=checkpointing,
    ))


def test_model_preserves_prefix_logits_and_uses_implicit_causality():
    model = tiny_model().eval()
    tokens = torch.randint(0, 32, (2, 11))
    with patch.object(model.transformer_blocks[0], "forward",
                      wraps=model.transformer_blocks[0].forward) as block:
        full = model(tokens)
    assert block.call_args.args[1] is None
    prefix = model(tokens[:, :7])
    torch.testing.assert_close(prefix, full[:, :7], rtol=1e-5, atol=1e-6)
    altered = tokens.clone()
    altered[:, 7:] = torch.randint(0, 32, (2, 4))
    torch.testing.assert_close(model(altered)[:, :7], prefix, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.forward_with_details(tokens)["logits"], full)


def test_checkpointing_reduces_saved_activations_and_preserves_dropout_gradients():
    eager = tiny_model(dropout=0.2).train()
    checkpointed = copy.deepcopy(eager)
    checkpointed.config.gradient_checkpointing = True
    tokens = torch.randint(0, 32, (2, 11))
    results = []
    for model in (eager, checkpointed):
        saved_sizes = []

        def pack(tensor):
            saved_sizes.append(tensor.numel())
            return tensor

        torch.manual_seed(99)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            logits = model(tokens)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), tokens[:, 1:].reshape(-1))
        loss.backward()
        grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
        results.append((logits, grads, sum(saved_sizes)))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1].keys() == results[1][1].keys()
    for name in results[0][1]:
        torch.testing.assert_close(results[0][1][name], results[1][1][name], rtol=1e-5, atol=1e-6)
    assert results[1][2] < results[0][2] / 2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a Runpod/CUDA GPU")
def test_cuda_mixed_precision_forward_and_backward(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("GPU does not support BF16")
    model = tiny_model(checkpointing=True, dropout=0.1).cuda().train()
    tokens = torch.randint(0, 32, (2, 11), device="cuda")
    with torch.autocast("cuda", dtype=dtype):
        logits = model(tokens)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), tokens[:, 1:].reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("window,prompt_length", [(1, 2), (4, 2), (4, 8), (16, 3), (4, 11), (4, 14)])
@pytest.mark.parametrize("mode", ["standard", "complete"])
def test_incremental_logits_match_full_window_at_every_position(window, prompt_length, mode):
    config = NeuroQuantumConfig(vocab_size=32, embed_dim=16, hidden_dim=24, num_heads=2,
                                num_layers=2, max_seq_len=11, attention_window=window,
                                qbnn_bloch_mode=mode)
    model = NeuroQuantum(config).eval()
    keys = set(model.state_dict())
    tokens = torch.randint(0, 32, (2, 17))
    decoder = NeuroQuantumDecoder(model)
    with torch.no_grad():
        for end in range(prompt_length, tokens.size(1) + 1):
            start = 0 if end == prompt_length else end - 1
            expected = model(tokens[:, max(0, end - config.max_seq_len):end])[:, -1]
            actual = decoder.step(tokens[:, start:end])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            for k, v in (decoder._kv_cache or {}).values():
                assert k.size(-2) == v.size(-2) <= window - 1
                assert k.untyped_storage().nbytes() <= 2 * window * 16 * k.element_size()
    assert decoder._kv_cache is None
    assert set(model.state_dict()) == keys


def test_decoders_are_request_local_and_only_project_new_positions():
    model = tiny_model().eval()
    a, b = torch.randint(0, 32, (2, 10)).split(1)
    first, second = NeuroQuantumDecoder(model), NeuroQuantumDecoder(model)
    with patch.object(model.token_embedding, "forward", wraps=model.token_embedding.forward) as embed, \
         patch.object(model.output_head, "forward", wraps=model.output_head.forward) as head:
        first.step(a[:, :8])
        second.step(b[:, :9])
        actual_a = first.step(a[:, 8:9])
        actual_b = second.step(b[:, 9:])
        assert [c.args[0].size(1) for c in embed.call_args_list] == [8, 9, 1, 1]
        assert [c.args[0].size(1) for c in head.call_args_list] == [1] * 4
    torch.testing.assert_close(actual_a, model(a[:, :9])[:, -1], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual_b, model(b)[:, -1], atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="one new token"):
        first.step(b)
    with pytest.raises(ValueError, match="eval"):
        NeuroQuantumDecoder(model.train()).step(a)


def test_decoder_recomputes_prefix_for_measurements_or_explicit_opt_out():
    model = tiny_model().eval()
    tokens = torch.randint(0, 32, (1, 7))
    for rate, enabled in [(0.6, True), (0.0, False)]:
        with model.measurement(rate):
            decoder = NeuroQuantumDecoder(model, use_cache=enabled)
            decoder.step(tokens[:, :-1])
            torch.manual_seed(27)
            actual = decoder.step(tokens[:, -1:])
            torch.manual_seed(27)
            expected = model(tokens)[:, -1]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            assert model.apqb_coherence().shape == (1, 7)


def test_sampling_penalizes_either_sign_and_preserves_hard_constraints():
    tokenizer = NeuroQuantumTokenizer(vocab_size=12)

    def probs(logits, generated, n=0, **kwargs):
        return next_token_probabilities(
            logits, generated, tokenizer, temperature=1, top_k=0, top_p=1,
            repetition_penalty=1.3, no_repeat_ngram_size=n, block_eos=True, **kwargs,
        )

    for sign in (-1, 1):
        logits = torch.full((12,), float(sign))
        for weighted in (True, False):
            p = probs(logits, [6], recency_weighted=weighted)
            assert 0 < p[6] < p[7]
            assert p[:6].sum() == 0
    assert probs(logits, [6, 7, 6], n=2)[7] == 0
    assert probs(logits, [6, 7], n=1)[6:8].sum() == 0
    assert probs(logits, [6, 7, 6], repeat_span_blocking=True)[7] == 0
    logits[7:] = torch.nan
    logits[8] = torch.inf
    assert probs(logits, [6], n=1)[6] == 1  # relax only repetition
    logits[6] = -torch.inf
    assert probs(logits, []) is None


def test_top_p_includes_crossing_token_after_top_k():
    logits = torch.full((12,), -torch.inf)
    logits[6:10] = torch.tensor([0.48, 0.27, 0.20, 0.05]).log()
    p = next_token_probabilities(
        logits, [], NeuroQuantumTokenizer(12), temperature=1, top_k=3, top_p=0.7,
        repetition_penalty=1, no_repeat_ngram_size=0,
    )
    torch.testing.assert_close(p[6:10], torch.tensor([0.64, 0.36, 0., 0.]))


def scripted_ai():
    ai = NeuroQuantumAI.__new__(NeuroQuantumAI)
    ai.model = tiny_model().eval()
    ai.tokenizer = NeuroQuantumTokenizer(32)
    ai.tokenizer._build_vocab_fallback(["量子です。質問: 回答\n"], min_freq=1)
    ai.max_seq_len, ai.device = 32, "cpu"
    ai.use_quantum_simulation = False
    ai._search_index = None
    return ai


def output_script(ai, text):
    ids = iter(ai.tokenizer.encode(text, add_special=False) + [ai.tokenizer.eof_id])

    def project(x):
        row = x.new_full((*x.shape[:-1], ai.model.config.vocab_size), -100.)
        row[..., next(ids)] = 100.
        return row

    return patch.object(ai.model.output_head, "forward", side_effect=project)


def test_long_rag_prompt_does_not_consume_or_leak_into_answer():
    ai = scripted_ai()
    ai.add_documents(["量子です。" * 20])
    with output_script(ai, "量子です。"):
        assert ai.generate_with_search("量子", max_length=4, top_k=1, mode="bm25") == "量子です"
    with output_script(ai, "量子です。"):
        assert ai.generate("量子", max_length=10, top_k=1) == "量子量子です。"
    with output_script(ai, "量子です。"):
        assert ai.generate("量子", max_length=10, top_k=1, return_full_text=False,
                           no_repeat_ngram_size=1) == "量子です。"


def test_handler_decodes_only_answer_and_honors_minimum_length():
    from handler import EndpointHandler
    ai = scripted_ai()
    handler = EndpointHandler.__new__(EndpointHandler)
    handler.model, handler.tokenizer, handler.device = ai.model, ai.tokenizer, ai.device
    handler.config = vars(ai.model.config)
    params = {"min_new_tokens": 1, "top_k": 1, "max_new_tokens": 10, "no_repeat_ngram_size": 1}
    with output_script(ai, "量子です。"), patch.object(
        ai.model.token_embedding, "forward", wraps=ai.model.token_embedding.forward
    ) as embed:
        result = handler._handle_inference({"prompt": "量子", "parameters": params})[0]
    assert result["generated_text"] == "量子です。"
    assert result["debug"]["generated_token_count"] == 5
    assert result["debug"]["debug_tokens"][-1]["is_eof"]
    assert [c.args[0].size(1) for c in embed.call_args_list[1:]] == [1] * 5


def test_greedy_inference_uses_latest_context_instead_of_fixed_512_padding():
    from inference import generate_text
    ai = scripted_ai()
    prompt = "量" * 520 + "子"
    with output_script(ai, "です。"), patch.object(
        ai.model.token_embedding, "forward", wraps=ai.model.token_embedding.forward
    ) as embed:
        assert generate_text(ai.model, ai.tokenizer, prompt, return_full_text=False) == "です。"
    assert embed.call_args_list[0].args[0].tolist() == [ai.tokenizer.encode(prompt, False)[-32:]]


def test_cli_loads_training_config_and_returns_only_completion(tmp_path, monkeypatch):
    from qubit_ai_cli.backend import load_backend
    config = NeuroQuantumConfig(vocab_size=32, embed_dim=16, hidden_dim=24, num_heads=2,
                                num_layers=2, max_seq_len=32, attention_window=3,
                                lambda_entangle=0.37, qbnn_bloch_mode="complete", qbnn_bloch_rank=4)
    model = NeuroQuantum(config).eval()
    ckpt, tok = tmp_path / "weight.pt", tmp_path / "tokenizer.model"
    torch.save({"model_state": model.state_dict(), "config": vars(config)}, ckpt)
    tok.touch()
    monkeypatch.setenv("QUBIT_CHECKPOINT", str(ckpt))
    monkeypatch.setenv("QUBIT_TOKENIZER", str(tok))
    with patch("inference.NeuroQuantumTokenizer") as tokenizer, patch("torch.cuda.is_available", return_value=False):
        tokenizer.return_value.__len__.return_value = 32
        backend = load_backend("neuroquantum-model")
    tokens = torch.randint(0, 32, (1, 9))
    torch.testing.assert_close(backend._model(tokens), model(tokens))
    with patch("inference.generate_text", return_value="回答です") as generate:
        assert backend.reply("質問です", []) == "回答です"
        assert generate.call_args.args[2] == "質問: 質問です\n回答:"
        assert generate.call_args.kwargs["return_full_text"] is False
