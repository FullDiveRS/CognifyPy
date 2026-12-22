"""ROUND 24 — the 44 llama.cpp-compatible addons on the merged code
capability: registry integrity, context/sampling/GGUF/server/agent-glue
behaviors, and WithCode() attachment. See FEATURES3 round 24."""

from cognify import MindBuilder
from cognify.capabilities.llama_addons import LlamaBundle


def llama_of(m):
    return [c for c in m.capabilities if getattr(c, "name", "") == "code"][0].addons.llama


def test_registry_has_44_unique_names():
    lb = LlamaBundle()
    assert len(lb.names) == 44
    assert len(set(lb.names)) == 44
    addons = lb.addons()
    assert len(addons) == 44 and all(addons[n] is not None for n in lb.names)


def test_withcode_attaches_the_bundle():
    lb = llama_of(MindBuilder("A").enable_code().build())
    assert len(lb.names) == 44


# ---- prompt / context ----

def test_context_budget_fits_and_overflows():
    lb = LlamaBundle()
    fits = lb.context_budget.budget("small prompt", 4096, 256)
    assert fits.fits and fits.prompt_tokens > 0
    over = lb.context_budget.budget("x" * 20000, 4096, 256)
    assert not over.fits and "raise --ctx-size" in over.verdict


def test_chat_template_shaper_llama3():
    out = LlamaBundle().chat_template_shaper.shape(
        [("system", "be terse"), ("user", "hi")], "llama3")
    assert out.startswith("<|start_header_id|>system")
    assert out.endswith("assistant<|end_header_id|>\n\n")


def test_prompt_trimmer_keeps_system_and_budget():
    keep = LlamaBundle().prompt_trimmer.trim(["a" * 100, "b" * 50, "c"], "sys", 60)
    assert keep[0] == "sys" and len(keep) >= 2


def test_stop_sequences_and_overflow_guard():
    lb = LlamaBundle()
    assert lb.stop_sequence_set.for_language("python")[0] == "\n```"
    ok, why = lb.context_overflow_guard.guard(3000, 500, 4096)
    assert ok and why == "ok"
    bad, why2 = lb.context_overflow_guard.guard(3900, 500, 4096)
    assert not bad and "cut 304" in why2


# ---- sampling ----

def test_sampling_profiles_by_mode():
    lb = LlamaBundle()
    code = lb.sampling_profile.profile("code")
    hot = lb.sampling_profile.profile("brainstorm")
    assert code.temp < 0.3 and hot.temp >= 1.0 and hot.top_k == 64


def test_repeat_penalty_max_tokens_seed_minp():
    lb = LlamaBundle()
    assert lb.repeat_penalty_tuner.for_task("class")[0] > 1.1
    assert lb.max_tokens_setter.for_task("script")[0] == 512
    assert lb.seed_picker.deterministic(3) == lb.seed_picker.deterministic(3)
    min_p, note = lb.min_p_tuner.from_temp(0.7)
    assert 0.02 <= min_p <= 0.12


def test_mirostat_streaming_logit_bias():
    lb = LlamaBundle()
    assert lb.mirostat_tuner.for_length(2000)[0] == 2
    assert lb.mirostat_tuner.for_length(200)[0] == 0
    assert "SSE" in lb.streaming_hint.for_n_predict(900)
    assert "```" in lb.logit_bias_spec.spec()


# ---- GGUF / model ----

def test_quant_and_ram_math():
    lb = LlamaBundle()
    quant, why = lb.gguf_quant_advisor.advise(7, 16)
    assert quant == "Q8_0"
    assert lb.gguf_quant_advisor.advise(7, 6)[0] == "Q4_K_M"
    need, fits, verdict = lb.ram_budget_check.check(7, "Q4_K_M", 8)
    assert fits and "fits in 8 GB" in verdict
    need2, fits2, _ = lb.ram_budget_check.check(70, "Q8_0", 32)
    assert not fits2


def test_gpu_layers_threads_batch_ctx_validator():
    lb = LlamaBundle()
    layers, note = lb.gpu_layer_planner.plan(32, 8, 7)
    assert 0 < layers <= 32 and "offload" in note
    threads, _ = lb.thread_planner.plan(8)
    assert threads == 8
    assert lb.batch_size_advisor.for_prompt(3000)[0] == 2048
    ok, v = lb.context_window_validator.validate(4096, 8192)
    assert ok and "known-good" in v
    bad, v2 = lb.context_window_validator.validate(65536, 32768)
    assert not bad and "RoPE" in v2


# ---- server ops ----

def test_health_probe_and_endpoints():
    lb = LlamaBundle()
    assert lb.server_health_probe.interpret("ok")[0]
    assert not lb.server_health_probe.interpret("error: loading")[0]
    eps = lb.endpoint_catalog.endpoints()
    assert "POST /completion" in eps and "GET /health" in eps


def test_request_builders_are_valid_json():
    import json as _j
    lb = LlamaBundle()
    body = _j.loads(lb.completion_request_builder.build("hi", 0.2, 128))
    assert body["n_predict"] == 128 and body["stream"] is False
    chat = _j.loads(lb.chat_request_builder.build("be terse", "hello"))
    assert chat["messages"][0]["role"] == "system"
    emb = _j.loads(lb.embedding_request_spec.spec("text"))
    assert emb == {"input": "text"}


def test_launch_command_port_flags_keepalive_slots():
    lb = LlamaBundle()
    cmd = lb.launch_command_builder.build("model.gguf", 4096, 32, 8, 8099)
    assert "--ctx-size 4096" in cmd and "--port 8099" in cmd
    port = lb.port_picker.pick([8081, 8082, 8083])
    assert port == 8084
    assert len(lb.startup_flag_reference.flags()) == 9
    assert lb.keep_alive_tuner.for_usage("service")[0] == "-1"
    assert lb.parallel_slot_advisor.for_users(4)[0] == 4


# ---- code-agent glue ----

def test_fence_extractor_patch_note_greedy():
    lb = LlamaBundle()
    code, lang = lb.fence_extractor.extract("sure:\n```python\nx = 1\n```")
    assert code.strip() == "x = 1" and lang == "python"
    assert lb.completion_to_patch.patch_note("a\nb", "a\nb\nc") == "patch: 2 → 3 lines (+1)"
    temp, seed, note = lb.greedy_mode_advisor.for_task("function")
    assert temp == 0.0 and "argmax" in note


def test_ctx_reserve_hallucination_gate():
    lb = LlamaBundle()
    prompt_budget, reserve, note = lb.ctx_reserve_policy.reserve(4096, "script")
    assert reserve == 640 and prompt_budget == 3456
    notes = lb.hallucination_gate.gate("x = openfy('f')\nprint(len(x))\n")
    assert any("openfy" in n for n in notes)
    assert not any("print" in n or "len" in n for n in notes)


def test_retry_ledger_local_first_model_card_smoke():
    lb = LlamaBundle()
    t, s, _ = lb.retry_sampler.next_attempt(2)
    assert t > 0.5 and s != 424242
    lb.token_spend_ledger.record(1, 100, 50)
    lb.token_spend_ledger.record(2, 200, 80)
    assert lb.token_spend_ledger.total == 430 and "cycle 2" in lb.token_spend_ledger.report()
    local, v = lb.local_first_policy.route("write a function", 500, 4096)
    assert local and "stays local" in v
    card = lb.model_card_note.note("llama3-8b", "Q4_K_M", 8192, 4.9)
    assert card.startswith("model card:")
    assert "/health" in lb.smoke_test_script.script(9090) and "9090" in lb.smoke_test_script.script(9090)
